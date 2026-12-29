#include "io/process/process_capture.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"

#include <array>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <fcntl.h>
#include <list>
#include <mutex>
#include <poll.h>
#include <spawn.h>
#include <stdexcept>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <thread>
#include <utility>
#include <vector>

extern char **environ;

namespace vulformer::process_io {
namespace {
// Own one native descriptor; destruction never retries Linux close(EINTR).
class Descriptor final {
public:
  explicit Descriptor(int value = -1) : value_(value) {}
  ~Descriptor() { close(); }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  Descriptor(Descriptor &&other) noexcept : value_(std::exchange(other.value_, -1)) {}
  int get() const { return value_; }
  void close() { if (value_ >= 0) { ::close(value_); value_ = -1; } }
private:
  int value_;
};

// Translate native setup failures while scoped owners retire prior resources.
void checked(int error, const char *operation) {
  if (error) throw std::system_error(error, std::generic_category(), operation);
}

// Eventfd wakeups carry no caller state. An already-full counter is already
// readable; a callback never waits for a worker or takes a project mutex.
class Wakeup final {
public:
  Wakeup() : descriptor_(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) {
    checked(descriptor_.get() < 0 ? errno : 0, "capture wakeup");
  }
  int get() const { return descriptor_.get(); }
  void signal() const noexcept {
    const std::uint64_t value = 1;
    ssize_t size;
    do { size = ::write(get(), &value, sizeof(value)); } while (size < 0 && errno == EINTR);
    if (size < 0 && errno != EAGAIN)
      process_fatal_invariant("process capture wakeup write failed");
  }
  void consume() const {
    std::uint64_t value;
    ssize_t size;
    do { size = ::read(get(), &value, sizeof(value)); } while (size < 0 && errno == EINTR);
    checked(size < 0 && errno != EAGAIN ? errno : 0, "capture wakeup read");
  }
private:
  const Descriptor descriptor_;
};

// Own the spawn configuration until posix_spawn consumes it.
class SpawnSetup final {
public:
  SpawnSetup() {
    checked(posix_spawn_file_actions_init(&actions_), "capture actions");
    const auto error = posix_spawnattr_init(&attributes_);
    if (error) posix_spawn_file_actions_destroy(&actions_);
    checked(error, "capture attributes");
  }
  ~SpawnSetup() {
    posix_spawn_file_actions_destroy(&actions_);
    posix_spawnattr_destroy(&attributes_);
  }
  SpawnSetup(const SpawnSetup &) = delete;
  SpawnSetup &operator=(const SpawnSetup &) = delete;
  auto *actions() { return &actions_; }
  auto *attributes() { return &attributes_; }
private:
  posix_spawn_file_actions_t actions_;
  posix_spawnattr_t attributes_;
};

// Reap the direct child on all exits. Only an incomplete operation kills its
// group; normal completion may deliberately leave background work running.
class Child final {
public:
  explicit Child(pid_t pid) : pid_(pid) {}
  Child(const Child &) = delete;
  Child &operator=(const Child &) = delete;
  ~Child() {
    if (!retired_) {
      ::kill(-pid_, SIGKILL);
      while (::waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {}
    }
  }
  int reap() {
    int status;
    while (::waitpid(pid_, &status, 0) < 0) {
      if (errno != EINTR) checked(errno, "capture waitpid");
    }
    retired_ = true;
    return status;
  }
private:
  const pid_t pid_;
  bool retired_ = false;
};

// Drain currently available bytes without waiting for a descendant writer.
template<class Sink>
void drain(int descriptor, Sink &&sink, bool &open, bool through_available = false) {
  std::array<char, 8192> bytes;
  int remaining = static_cast<int>(bytes.size());
  if (through_available)
    checked(::ioctl(descriptor, FIONREAD, &remaining) < 0 ? errno : 0, "capture buffered stream extent");
  while (open && remaining > 0) {
    const auto size = ::read(descriptor, bytes.data(), std::min(bytes.size(), static_cast<std::size_t>(remaining)));
    if (size > 0) {
      sink(std::string_view(bytes.data(), static_cast<std::size_t>(size)));
      remaining -= static_cast<int>(size);
      if (!through_available) break; // Revisit cancellation between stream chunks.
    }
    else if (size == 0) open = false;
    else if (errno == EINTR) continue;
    else if (errno == EAGAIN || errno == EWOULDBLOCK) break;
    else checked(errno, "capture read");
  }
}

// Once the direct child exits and its buffered result is frozen, HUP means no
// writer remains. Otherwise the session must keep the reader for descendants.
void close_finished_stream(Descriptor &descriptor) {
  pollfd event{descriptor.get(), POLLIN, 0};
  int ready;
  do { ready = ::poll(&event, 1, 0); } while (ready < 0 && errno == EINTR);
  checked(ready < 0 ? errno : 0, "capture stream retirement");
  if (event.revents & POLLHUP) descriptor.close();
}

// Own only two late stream readers, never a process/model/result. The session's
// single worker exclusively reads/closes these descriptors after handoff.
class BackgroundStreams final {
public:
  BackgroundStreams(Descriptor output, Descriptor error)
      : output_(std::move(output)), error_(std::move(error)) {}
  void append_events(std::vector<pollfd> &events) const {
    events.push_back({output_.get(), POLLIN, 0});
    events.push_back({error_.get(), POLLIN, 0});
  }
  void consume(std::span<const pollfd, 2> events) {
    const auto discard = [](std::string_view) {};
    for (auto [descriptor, event] : {std::pair(&output_, events[0]), std::pair(&error_, events[1])}) {
      if (descriptor->get() < 0 || !event.revents) continue;
      bool open = true;
      drain(descriptor->get(), discard, open);
      if (!open) descriptor->close();
    }
  }
  bool finished() const { return output_.get() < 0 && error_.get() < 0; }
private:
  Descriptor output_, error_;
};
} // namespace

// Incoming ownership moves through one constant-work mailbox. The worker's
// active list and all poll/read/close work are private to that worker.
class CaptureHost::Impl final {
public:
  void adopt(Descriptor output, Descriptor error) {
    if (output.get() < 0 && error.get() < 0) return;
    std::list<BackgroundStreams> incoming;
    incoming.emplace_back(std::move(output), std::move(error));
    // Thread creation and allocation occur outside the mailbox mutex. There
    // is one lazily created reader for the session, not one per command.
    std::call_once(start_, [&] {
      reader_ = std::jthread([this](std::stop_token stop) {
        try { run(stop); }
        catch (...) { process_fatal_current_exception("background process stream reader", {}); }
      });
    });
    {
      // O(1) list splice; no allocation, IO, spawn or completion wait inside.
      std::lock_guard lock(mutex_);
      incoming_.splice(incoming_.end(), incoming);
    }
    wake_.signal();
  }
private:
  // Drain wake BEFORE taking the inbox. A later publication either joins this
  // snapshot or leaves a readable wakeup, so it cannot be lost before poll.
  void run(std::stop_token stop) {
    std::stop_callback retire(stop, [&] { wake_.signal(); });
    std::list<BackgroundStreams> active;
    while (!stop.stop_requested()) {
      wake_.consume();
      {
        // O(1) ownership splice. Descriptor retirement remains outside lock.
        std::lock_guard lock(mutex_);
        active.splice(active.end(), incoming_);
      }
      std::vector<pollfd> events{{wake_.get(), POLLIN, 0}};
      for (const auto &streams : active) streams.append_events(events);
      int ready;
      do { ready = ::poll(events.data(), events.size(), -1); } while (ready < 0 && errno == EINTR);
      checked(ready < 0 ? errno : 0, "background process stream poll");
      if (stop.stop_requested()) break;
      std::size_t index = 1;
      // O(B) metadata/read work for B live pairs, with one fair bounded chunk
      // per ready stream. No host lock or caller's already-frozen result here.
      for (auto &streams : active) {
        streams.consume(std::span<const pollfd, 2>(events.data() + index, 2));
        index += 2;
      }
      active.remove_if([](const auto &streams) { return streams.finished(); });
    }
  }
  const Wakeup wake_;
  std::mutex mutex_;
  std::list<BackgroundStreams> incoming_;
  std::once_flag start_;
  // Destroy first: stop and join while wake/inbox are still alive. Destruction
  // closes leftover readers; it does not wait for descendant job completion.
  std::jthread reader_;
};

CaptureHost::CaptureHost() : state_(std::make_unique<Impl>()) {}
CaptureHost::~CaptureHost() = default;

// Native mechanics only: no shell parsing, text decoding or model framing.
CaptureResult CaptureHost::capture(std::span<const std::string> arguments,
                      const std::filesystem::path &directory, std::chrono::milliseconds termination_grace,
                      std::stop_token stop,
                      std::span<const std::string> overrides,
                      const CaptureObserver &observer) const {
  const auto grace = checked::try_narrow<int>(termination_grace.count());
  if (!grace || grace.value() < 0)
    throw std::invalid_argument("process cancellation grace is outside native poll extent");
  if (arguments.empty() || arguments.front().empty())
    throw std::invalid_argument("capture requires a nonempty executable");
  for (const auto &argument : arguments)
    if (argument.find('\0') != argument.npos)
      throw std::invalid_argument("process argument contains NUL");
  if (directory.native().find('\0') != directory.native().npos)
    throw std::invalid_argument("process directory contains NUL");
  if (stop.stop_requested()) return {{}, {}, 0, {}, {}, {}, true};

  std::vector<std::string> environment;
  for (const auto &entry : overrides)
    if (entry.find('\0') != entry.npos || entry.find('=') == entry.npos || entry.front() == '=')
      throw std::invalid_argument("invalid process environment override");
  for (auto **entry = environ; *entry; ++entry) {
    bool overridden = false;
    const std::string_view current(*entry);
    for (const auto &replacement : overrides)
      if (current.substr(0, current.find('=')) ==
          std::string_view(replacement).substr(0, replacement.find('='))) overridden = true;
    if (!overridden) environment.emplace_back(current);
  }
  environment.insert(environment.end(), overrides.begin(), overrides.end());
  std::vector<char *> argv, envp;
  for (const auto &value : arguments) argv.push_back(const_cast<char *>(value.c_str()));
  for (auto &value : environment) envp.push_back(value.data());
  argv.push_back(nullptr); envp.push_back(nullptr);

  // Node/libuv child stdio exposes connected local sockets, observable even
  // through ordinary shell file-type tests. Keep the same endpoint owners and
  // raw read/completion machinery rather than substituting FIFO descriptors.
  int output_pair[2], error_pair[2];
  checked(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, output_pair) < 0 ? errno : 0,
      "capture stdout socket pair");
  Descriptor output_read(output_pair[0]), output_write(output_pair[1]);
  checked(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, error_pair) < 0 ? errno : 0,
      "capture stderr socket pair");
  Descriptor error_read(error_pair[0]), error_write(error_pair[1]);
  SpawnSetup setup;
  checked(posix_spawn_file_actions_addopen(setup.actions(), STDIN_FILENO, "/dev/null", O_RDONLY, 0), "capture stdin");
  checked(posix_spawn_file_actions_adddup2(setup.actions(), output_write.get(), STDOUT_FILENO), "capture stdout");
  checked(posix_spawn_file_actions_adddup2(setup.actions(), error_write.get(), STDERR_FILENO), "capture stderr");
  checked(posix_spawn_file_actions_addchdir_np(setup.actions(), directory.c_str()), "capture cwd");
  checked(posix_spawnattr_setflags(setup.attributes(), POSIX_SPAWN_SETSID), "capture session");
  pid_t pid = 0;
  const auto spawned = posix_spawnp(&pid, argv.front(), setup.actions(), setup.attributes(), argv.data(), envp.data());
  if (spawned) return {{}, {}, 0, 1, {}, {spawned, std::generic_category()}, false};
  Child child(pid);
  output_write.close(); error_write.close();
  const int pid_fd = static_cast<int>(::syscall(SYS_pidfd_open, pid, 0));
  checked(pid_fd < 0 ? errno : 0, "capture pidfd");
  Descriptor completion(pid_fd);
  const Wakeup wake;
  // Callback retirement precedes descriptor destruction; it only wakes this
  // operation. Signal delivery and child ownership stay on this worker.
  std::stop_callback callback(stop, [&] { wake.signal(); });
  for (const auto fd : {output_read.get(), error_read.get()})
    checked(::fcntl(fd, F_SETFL, O_NONBLOCK) < 0 ? errno : 0, "capture nonblocking stream");
  std::string output, error;
  const auto append_output = [&](std::string_view bytes) {
    output.append(bytes);
    if (observer) observer(CaptureStream::StandardOutput, bytes);
  };
  const auto append_error = [&](std::string_view bytes) {
    error.append(bytes);
    if (observer) observer(CaptureStream::StandardError, bytes);
  };
  bool output_open = true, error_open = true, terminating = false, killed = false;
  auto kill_at = std::chrono::steady_clock::time_point::max();
  while (true) {
    std::array<pollfd, 4> events{{{completion.get(), POLLIN, 0},
        {output_open ? output_read.get() : -1, POLLIN, 0},
        {error_open ? error_read.get() : -1, POLLIN, 0},
        {terminating ? -1 : wake.get(), POLLIN, 0}}};
    const int timeout = terminating && !killed ? grace.value() : -1;
    if (::poll(events.data(), events.size(), timeout) < 0) {
      if (errno == EINTR) continue;
      checked(errno, "capture poll");
    }
    drain(output_read.get(), append_output, output_open);
    drain(error_read.get(), append_error, error_open);
    if (events[0].revents) {
      drain(output_read.get(), append_output, output_open, true);
      drain(error_read.get(), append_error, error_open, true);
      break;
    }
    if (!terminating && stop.stop_requested()) {
      ::kill(-pid, SIGTERM);
      terminating = true;
      kill_at = std::chrono::steady_clock::now() + termination_grace;
    }
    if (terminating && !killed && std::chrono::steady_clock::now() >= kill_at) {
      ::kill(-pid, SIGKILL);
      killed = true;
    }
  }
  const auto status = child.reap();
  close_finished_stream(output_read); close_finished_stream(error_read);
  state_->adopt(std::move(output_read), std::move(error_read));
  return {std::move(output), std::move(error), pid,
      WIFEXITED(status) ? std::optional(WEXITSTATUS(status)) : std::nullopt,
      WIFSIGNALED(status) ? std::optional(WTERMSIG(status)) : std::nullopt,
      {}, stop.stop_requested()};
}
} // namespace vulformer::process_io
