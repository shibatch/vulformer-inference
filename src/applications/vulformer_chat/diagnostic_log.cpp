#include "diagnostic_log.hpp"
#include "core/checked/checked.hpp"
#include "core/diagnostic_record.hpp"
#include "core/process_fatal.hpp"
#include "core/diagnostic_exception.hpp"
#include "diagnostic_archive.hpp"

#include <httplib.h>
#ifdef VULFORMER_ENABLE_VULKAN
#include <vulkan/vulkan.hpp>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <signal.h>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <cstring>
#include <exception>
#include <typeinfo>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace vulformer::web_chat {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

constexpr auto startup_bytes = 4 * DiagnosticLogOptions::bytes_per_mib;
constexpr auto system_bytes = DiagnosticLogOptions::bytes_per_mib;
constexpr std::size_t termination_bytes = 4096;
constexpr std::string_view omitted_record =
    "[diagnostic record exceeds the file budget]\n";

[[noreturn]] void io_error(std::string_view operation, const fs::path &path) {
  const int failure = errno;
  throw std::system_error(failure, std::generic_category(),
                          std::string(operation) + " '" + path.string() + "'");
}

class File {
public:
  File(const fs::path &path, int flags)
      : descriptor_(::open(path.c_str(),
                           flags | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600)) {
    if (descriptor_ < 0)
      io_error("cannot open diagnostic file", path);
    struct stat info{};
    if (::fstat(descriptor_, &info) != 0 || !S_ISREG(info.st_mode)) {
      ::close(descriptor_);
      throw std::runtime_error("expected a regular diagnostic file at " +
                               path.string());
    }
  }
  static File single(const std::string &path) {
    if (path == "-") {
      const int fd = ::fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
      if (fd < 0)
        io_error("cannot duplicate stdout for --log", path);
      return File(fd);
    }
    File file(path, O_WRONLY | O_CREAT);
    if (::flock(file.descriptor(), LOCK_EX | LOCK_NB) != 0)
      io_error(errno == EWOULDBLOCK ? "another process is using --log file"
                                   : "cannot lock --log file", path);
    if (::ftruncate(file.descriptor(), 0) != 0)
      io_error("cannot truncate --log file", path);
    return file;
  }

  static File temporary(const fs::path &root) {
    auto path = (root / ".download-XXXXXX").string();
    const int fd = ::mkostemp(path.data(), O_CLOEXEC);
    if (fd < 0)
      io_error("cannot create temporary diagnostic archive", root);
    File file(fd);
    // Keep only the descriptor so even an interrupted transfer leaves no ZIP.
    if (::unlink(path.c_str()) != 0)
      io_error("cannot unlink temporary diagnostic archive", root);
    return file;
  }

  File(File &&other) noexcept
      : descriptor_(std::exchange(other.descriptor_, -1)) {}
  File &operator=(const File &) = delete;
  ~File() {
    if (descriptor_ >= 0)
      ::close(descriptor_);
  }

  int descriptor() const { return descriptor_; }

  void write(std::string_view data, std::uint64_t &size, const fs::path &path) {
    while (!data.empty()) {
      const auto written = ::write(descriptor_, data.data(), data.size());
      if (written < 0 && errno == EINTR)
        continue;
      if (written <= 0) {
        if (written == 0)
          errno = EIO;
        io_error("cannot write diagnostic file", path);
      }
      size += static_cast<std::size_t>(written);
      data.remove_prefix(static_cast<std::size_t>(written));
    }
  }

  std::uint64_t size() const {
    struct stat info{};
    if (::fstat(descriptor_, &info) != 0)
      throw std::system_error(errno, std::generic_category(),
                              "cannot size diagnostic file");
    return static_cast<std::uint64_t>(info.st_size);
  }

private:
  explicit File(int fd) : descriptor_(fd) {}
  int descriptor_;
};

// Older versions marked a run as running before model initialization. Their
// caught startup failure was written to startup.log; after readiness this
// same record went to runtime.log. Only read the bounded tail of the former.
bool reported_legacy_startup_failure(const fs::path &run) {
  const auto path = run / "startup.log";
  if (!fs::is_regular_file(fs::symlink_status(path)))
    return false;
  File file(path, O_RDONLY);
  std::array<char, DiagnosticLog::startup_failure_record.size()> tail;
  const auto size = file.size();
  if (size < tail.size())
    return false;
  ssize_t count;
  do {
    count = ::pread(file.descriptor(), tail.data(), tail.size(),
                    static_cast<off_t>(size - tail.size()));
  } while (count < 0 && errno == EINTR);
  if (count < 0)
    io_error("cannot read diagnostic startup result", path);
  return count == static_cast<ssize_t>(tail.size()) &&
         std::string_view(tail.data(), tail.size()) ==
             DiagnosticLog::startup_failure_record;
}

// Fatal diagnostics use pre-opened descriptors and bounded stack buffers.
// No store/rotation lock, JSON construction or backtrace is needed.
class TerminationRecord {
public:
  explicit TerminationRecord(int descriptor) : descriptor_(descriptor) {}
  void append(std::string_view text) noexcept {
    text = text.substr(0, remaining_);
    while (!text.empty()) {
      const auto bytes = ::write(descriptor_, text.data(), text.size());
      if (bytes < 0 && errno == EINTR)
        continue;
      if (bytes <= 0)
        return;
      remaining_ -= static_cast<std::size_t>(bytes);
      text.remove_prefix(static_cast<std::size_t>(bytes));
    }
  }
  void number(std::uint64_t value) noexcept {
    char text[32];
    const int n = std::snprintf(text, sizeof(text), "%llu",
                                static_cast<unsigned long long>(value));
    if (n > 0) append({text, static_cast<std::size_t>(n)});
  }
private:
  int descriptor_;
  std::size_t remaining_ = termination_bytes;
};

std::string runtime_name(std::uint64_t rotation) {
  return rotation == 0 ? "runtime.log"
                       : "runtime.log." + std::to_string(rotation);
}

bool is_export_file(std::string_view name) {
  if (name == "startup.log" || name == "system.json" || name == "runtime.log" ||
      name == "termination.log")
    return true;
  constexpr std::string_view runtime_prefix = "runtime.log.";
  if (!name.starts_with(runtime_prefix))
    return false;
  name.remove_prefix(runtime_prefix.size());
  return !name.empty() &&
         name.find_first_not_of("0123456789") == std::string_view::npos;
}

std::string utc_timestamp() {
  const auto now = std::time(nullptr);
  std::tm utc{};
  char value[32]{};
  if (!::gmtime_r(&now, &utc) ||
      std::strftime(value, sizeof(value), "%Y-%m-%dT%H:%M:%SZ", &utc) == 0)
    return {};
  return value;
}

struct Archive {
  std::vector<File> files;
  std::vector<DiagnosticArchiveEntry> entries;
  std::once_flag prepared;
  std::optional<File> compressed;
  std::size_t length = 0;

  void prepare(const fs::path &root) {
    std::call_once(prepared, [&] {
      auto output = File::temporary(root);
      length = write_diagnostic_archive(entries, output.descriptor());
      compressed.emplace(std::move(output));
      entries.clear();
      files.clear();
    });
  }

  bool send(std::size_t offset, std::size_t count, httplib::DataSink &sink) const {
    if (offset > length || count > length - offset)
      return false;
    std::array<char, 64 * 1024> buffer;
    while (count) {
      const auto read = ::pread(compressed->descriptor(), buffer.data(),
                                std::min(buffer.size(), count),
                                static_cast<off_t>(offset));
      if (read < 0 && errno == EINTR)
        continue;
      if (read <= 0 || !sink.write(buffer.data(), static_cast<std::size_t>(read)))
        return false;
      offset += read;
      count -= read;
    }
    return true;
  }
};

void diagnostic_problem(httplib::Response &response, int status,
                        std::string_view code, std::string_view message) {
  response.status = status;
  response.set_header("Cache-Control", "no-store");
  response.set_content(
      Json{{"error", {{"code", code}, {"message", message}}}}.dump(),
      "application/json; charset=utf-8");
}
} // namespace

class DiagnosticLog::Impl {
public:
  explicit Impl(const DiagnosticLogOptions &options)
      : options_(options), root_(options.directory),
        current_(root_ / "current"), previous_(root_ / "previous-crash"),
        runtime_path_(options.file ? fs::path(*options.file) : current_ / "runtime.log") {
    if (options.file) {
      if (!root_.empty())
        throw std::invalid_argument("select one diagnostic destination");
      runtime_.emplace(File::single(*options.file));
      return;
    }
    const auto budget =
        checked::try_multiply(options_.file_bytes, options_.file_count);
    if (!budget || budget.value() > static_cast<std::uint64_t>(
                                        std::numeric_limits<off_t>::max()) -
                                        startup_bytes - system_bytes - termination_bytes)
      throw std::invalid_argument(
          "the --log-max-size and --log-max-files budget is too large");
    budget_ = budget.value() + startup_bytes + system_bytes + termination_bytes;
    fs::create_directories(root_);
    lock_.emplace(root_ / ".lock", O_WRONLY | O_CREAT);
    if (::flock(lock_->descriptor(), LOCK_EX | LOCK_NB) != 0)
      io_error("cannot acquire exclusive --log-dir lock", root_);

    const auto owner = root_ / ".vulformer-log-directory";
    const auto retiring = root_ / ".retiring-crash";
    if (!fs::exists(owner)) {
      for (const auto &path : {current_, previous_, retiring})
        if (fs::exists(fs::symlink_status(path)))
          throw std::runtime_error("--log-dir already contains " +
                                   path.filename().string() +
                                   " and has no Vulformer directory marker");
      File marker(owner, O_WRONLY | O_CREAT | O_EXCL);
    }
    for (const auto &path : {owner, current_, previous_, retiring})
      if (fs::is_symlink(fs::symlink_status(path)))
        throw std::runtime_error("--log-dir contains a symbolic link at " +
                                 path.string());

    // Recover either side of a directory rename interrupted by process loss.
    // The retained run is never deleted until the replacement is in place.
    const bool retained = fs::exists(previous_) || fs::exists(retiring);
    const bool running = fs::exists(current_ / ".running");
    // Preserve the only startup crash when there is no older evidence. A
    // failed restart must not displace an archived run, even during recovery
    // from an interrupted rename of that archive to retiring.
    const bool starting = fs::exists(current_ / ".starting") ||
        (running && retained && reported_legacy_startup_failure(current_));
    if ((running && !starting) || (starting && !retained)) {
      if (fs::exists(previous_)) {
        fs::remove_all(retiring);
        fs::rename(previous_, retiring);
      }
      fs::rename(current_, previous_);
    } else {
      fs::remove_all(current_);
      if (!fs::exists(previous_) && fs::exists(retiring))
        fs::rename(retiring, previous_);
    }
    fs::remove_all(retiring);
    has_previous_ = fs::exists(previous_);
    previous_bytes_ = run_bytes(previous_);

    fs::create_directory(current_);
    File marker(current_ / ".starting", O_WRONLY | O_CREAT | O_EXCL);
    termination_.emplace(current_ / "termination.log", O_WRONLY | O_CREAT | O_EXCL);
    startup_.emplace(current_ / "startup.log", O_WRONLY | O_CREAT | O_EXCL);
    runtime_.emplace(runtime_path_, O_WRONLY | O_CREAT | O_EXCL);
    system_ = {{"schema", "vulformer.diagnostic-system.v1"},
               {"started_at", utc_timestamp()},
               {"file_bytes", options_.file_bytes},
               {"file_count", options_.file_count}};
    write_system();
  }

  // Serializes line writes and rollover under the same lock. The work
  // scales with record bytes and, on rollover, the retained files renamed.
  // File writes and renames can block; the browser's Status read is try-only.
  void write(std::string_view record) noexcept {
    std::lock_guard guard(mutex_);
    if (failed_)
      return;
    try {
      if (options_.file) {
        runtime_->write(record, runtime_size_, runtime_path_);
        return;
      }
      while (!record.empty()) {
        const auto newline = record.find('\n');
        const auto length =
            newline == std::string_view::npos ? record.size() : newline + 1;
        const auto line = record.substr(0, length);
        write_line(line);
        record.remove_prefix(length);
      }
    } catch (const std::exception &error) {
      fail(error);
    }
  }

  // Serialize and replace the bounded startup object under the writer lock.
  // The work and write size scale with the current metadata document.
  void system_field(std::string_view key, Json value) noexcept {
    std::lock_guard guard(mutex_);
    if (failed_)
      return;
    try {
      // These fields have no equivalent CHAT_* or LOCAL_PLACEMENT record.
      if (key == "model" || key == "gguf_file_type") {
        const auto line = "CHAT_SYSTEM " + Json{{std::string(key), value}}.dump() + "\n";
        if (options_.file)
          runtime_->write(line, runtime_size_, runtime_path_);
        else
          write_line(line);
      }
      if (options_.file)
        return;
      system_[std::string(key)] = std::move(value);
      write_system();
    } catch (const std::exception &error) {
      fail(error);
    }
  }

  // Change destinations only after the final ready record has been written.
  void mark_ready() noexcept {
    if (options_.file)
      return;
    std::lock_guard guard(mutex_);
    std::error_code error;
    fs::rename(current_ / ".starting", current_ / ".running", error);
    if (error)
      fail(std::system_error(error, "cannot mark diagnostic run ready"));
    startup_.reset();
  }

  // The app calls this after HTTP, model and request owners have drained.
  void mark_clean() noexcept {
    if (options_.file)
      return;
    std::lock_guard guard(mutex_);
    std::error_code error;
    fs::remove(current_ / ".running", error);
    if (!error)
      fs::remove(current_ / ".starting", error);
    if (error)
      fail(std::system_error(error, "cannot clear the diagnostic run marker"));
  }

  std::optional<StorageSnapshot> try_storage_snapshot() const {
    if (options_.file)
      return std::nullopt;
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock)
      return std::nullopt;
    return StorageSnapshot{!failed_, has_previous_,
                           startup_size_ + system_size_ + runtime_size_ +
                               rotated_bytes_,
                           budget_, previous_bytes_};
  }

  void mount(httplib::Server &server) {
    if (options_.file)
      return;
    server.Get(
        R"(/vulformer/v1/diagnostic-bundle/(current|previous-crash))",
        [this](const httplib::Request &request, httplib::Response &response) {
          const bool previous = request.matches[1] == "previous-crash";
          std::shared_ptr<Archive> archive;
          try {
            archive = capture(previous);
            if (archive)
              archive->prepare(root_);
          } catch (const std::exception &) {
            diagnostic_problem(response, 500, "DIAGNOSTIC_BUNDLE_UNAVAILABLE",
                               "Could not prepare the retained diagnostic archive");
            return;
          }
          if (!archive) {
            diagnostic_problem(response, 404, "DIAGNOSTIC_RUN_NOT_FOUND",
                               "The selected diagnostic run is unavailable");
            return;
          }
          const auto length = archive->length;
          response.set_header("Accept-Ranges", "none");
          // Each request takes a snapshot of the open run. A later request
          // can refer to different files and cannot resume the same archive.
          if (!request.ranges.empty()) {
            response.set_header("Content-Range", "bytes */" + std::to_string(length));
            diagnostic_problem(response, 416, "DIAGNOSTIC_RANGE_UNAVAILABLE",
                               "Request the complete diagnostic archive");
            return;
          }
          response.set_header("Cache-Control", "no-store");
          response.set_header(
              "Content-Disposition",
              previous ? "attachment; filename=vulformer-previous-crash.zip"
                       : "attachment; filename=vulformer-diagnostics.zip");
          response.set_content_provider(
              length, "application/zip",
              [archive](std::size_t offset, std::size_t count,
                                httplib::DataSink &sink) {
                return archive->send(offset, count, sink);
              });
        });
  }

  static void dispatch(std::string_view record) noexcept {
    if (auto *owner = active_.load(std::memory_order_acquire))
      owner->write(record);
  }

  static void dispatch_system(std::string_view key,
                              std::string_view encoded) noexcept {
    if (auto *owner = active_.load(std::memory_order_acquire)) {
      try {
        owner->system_field(key, Json::parse(encoded));
      } catch (...) {
        emit_diagnostic_record("diagnostic system field unavailable\n");
      }
    }
  }

  // First fatal owner wins, including when std::terminate follows an explicit
  // invariant report. The report stays open until process stop or detach.
  static void record_termination(const char *owner,
                                 std::span<const ProcessFatalContextValue> context,
                                 SourceLocation location) noexcept {
    auto *self = active_.load(std::memory_order_acquire);
    if (!self || self->termination_recorded_.test_and_set(std::memory_order_relaxed))
      return;
    TerminationRecord report(self->fatal_descriptor());
    report.append("std::terminate\n");
    if (owner) {
      report.append("Vulformer process-fatal invariant: ");
      report.append(owner);
      report.append(" at ");
      report.append(location.file_name());
      report.append(":");
      report.number(location.line());
      report.append(" in ");
      report.append(location.function_name());
      report.append("\n");
      for (const auto &entry : context) {
        report.append(entry.name);
        report.append("=");
        report.number(entry.value);
        report.append("\n");
      }
    }
    const auto exception = std::current_exception();
    if (!exception) {
      report.append("no active exception\n");
      return;
    }
    try {
      std::rethrow_exception(exception);
    } catch (const std::exception &e) {
      report.append("exception_type=");
      report.append(typeid(e).name());
      report.append("\n");
      if (const auto *error = dynamic_cast<const std::system_error *>(&e)) {
        const auto code = error->code();
        const auto &category = code.category();
        const std::string_view name = category.name();
        const bool vulkan = name == "vk::Result";
        const bool standard = &category == &std::generic_category() ||
                              &category == &std::system_category();
        char detail[128];
        const int n = std::snprintf(detail, sizeof(detail), "error_category=%s result=%d\n",
                                    standard || vulkan ? category.name() : "other", code.value());
        if (n > 0) report.append({detail, static_cast<std::size_t>(n)});
        if (standard || vulkan) {
          try {
            // System error descriptions use the numeric code. Vulkan-Hpp
            // prefixes these with the API operation. Export the matching
            // literal, never unclassified text supplied to an exception.
            std::string description;
            if (standard)
              description = code.message();
#ifdef VULFORMER_ENABLE_VULKAN
            else
              description = vk::to_string(static_cast<vk::Result>(code.value()));
#endif
            if (!description.empty()) {
              report.append("reason=");
              if (vulkan) {
                constexpr std::string_view operations[] = {
                    "vk::Device::mapMemory", "vk::Device::allocateMemory",
                    "vk::Device::bindBufferMemory", "vk::Device::createBuffer",
                    "vk::Device::allocateCommandBuffers", "vk::Device::createComputePipeline",
                    "vk::Device::waitForFences", "vk::Device::waitIdle",
                    "vk::Queue::submit", "vk::Queue::submit2", "vk::Queue::waitIdle",
                    "vk::CommandBuffer::begin", "vk::CommandBuffer::end"};
                const std::string_view message(e.what());
                for (const auto op : operations) {
                  if (message.starts_with(op) && message.substr(op.size()).starts_with(": ") &&
                      message.substr(op.size() + 2) == description) {
                    report.append(op);
                    report.append(": ");
                    break;
                  }
                }
              }
              report.append(description);
              report.append("\n");
            }
          } catch (...) {
            // The numeric category and code have already been written.
          }
        }
      } else if (const auto reason = diagnostic_reason::reviewed_runtime_reason(
                     {e.what(), ::strnlen(e.what(), termination_bytes)}); !reason.empty()) {
        report.append("reason=");
        report.append(reason);
        report.append("\n");
      } else if (dynamic_cast<const std::bad_alloc *>(&e)) {
        report.append("reason=memory allocation failed\n");
      }
    } catch (...) {
      report.append("non-standard exception\n");
    }
  }

  [[noreturn]] static void terminate_with_report() noexcept {
    record_termination(nullptr, {}, SourceLocation::current());
    const auto prior = prior_terminate_.load(std::memory_order_acquire);
    if (prior && prior != terminate_with_report)
      prior();
    std::abort();
  }

  static void record_segfault(int signal, siginfo_t *info, void *context) noexcept {
    // Only the pre-opened descriptor and fixed diagnostic text are used here.
    // A fault may interrupt an allocator or a thread holding the log mutex.
    const int fd = signal_log_fd_.load(std::memory_order_relaxed);
    if (fd >= 0) {
      TerminationRecord report(fd);
      if (info && info->si_code == SEGV_MAPERR)
        report.append("SIGSEGV: address not mapped\n");
      else if (info && info->si_code == SEGV_ACCERR)
        report.append("SIGSEGV: invalid access permissions\n");
      else
        report.append("SIGSEGV\n");
    }
    ::sigaction(SIGSEGV, &prior_segv_, nullptr);
    if (prior_segv_.sa_handler != SIG_DFL && prior_segv_.sa_handler != SIG_IGN) {
      if (prior_segv_.sa_flags & SA_SIGINFO)
        prior_segv_.sa_sigaction(signal, info, context);
      else
        prior_segv_.sa_handler(signal);
      return;
    }
    // Let a synchronous fault recur with its original machine context.
    if (!info || info->si_code <= 0)
      ::raise(signal);
  }

  int fatal_descriptor() const noexcept {
    return options_.file ? runtime_->descriptor() : termination_->descriptor();
  }

  void attach() noexcept {
    active_.store(this, std::memory_order_release);
    diagnostic_record_sink.store(dispatch, std::memory_order_release);
    diagnostic_system_sink.store(dispatch_system, std::memory_order_release);
    prior_terminate_.store(std::get_terminate(), std::memory_order_release);
    std::set_terminate(terminate_with_report);
    struct sigaction action{};
    action.sa_sigaction = record_segfault;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK;
    ::sigemptyset(&action.sa_mask);
    signal_log_fd_.store(fatal_descriptor(), std::memory_order_relaxed);
    segv_installed_ = ::sigaction(SIGSEGV, &action, &prior_segv_) == 0;
    process_fatal_record_sink.store(record_termination, std::memory_order_release);
  }

  ~Impl() {
    if (active_.load(std::memory_order_relaxed) == this) {
      if (segv_installed_) {
        struct sigaction current{};
        if (::sigaction(SIGSEGV, nullptr, &current) == 0 &&
            (current.sa_flags & SA_SIGINFO) && current.sa_sigaction == record_segfault)
          ::sigaction(SIGSEGV, &prior_segv_, nullptr);
      }
      signal_log_fd_.store(-1, std::memory_order_relaxed);
      diagnostic_system_sink.store(nullptr, std::memory_order_release);
      if (std::get_terminate() == terminate_with_report)
        std::set_terminate(prior_terminate_.load(std::memory_order_acquire));
      process_fatal_record_sink.store(nullptr, std::memory_order_release);
      diagnostic_record_sink.store(nullptr, std::memory_order_release);
      active_.store(nullptr, std::memory_order_release);
    }
  }

private:
  // Writers hold the mutex for the record bytes and the rename sequence.
  // On first capture, archive readers hold it while opening and sizing each
  // retained file. A shared capture is constant-time. Compression and network
  // writes run with no store lock.
  std::shared_ptr<Archive> capture(bool previous) {
    std::lock_guard guard(mutex_);
    auto &pinned = previous ? previous_archive_ : current_archive_;
    if (auto existing = pinned.lock())
      return existing;
    const auto &directory = previous ? previous_ : current_;
    if (!fs::exists(directory))
      return {};
    auto result = std::make_shared<Archive>();
    for (const auto &entry : fs::directory_iterator(directory)) {
      const auto name = entry.path().filename().string();
      if (!is_export_file(name) || !fs::is_regular_file(entry.symlink_status()))
        continue;
      auto &file = result->files.emplace_back(entry.path(), O_RDONLY);
      result->entries.push_back({name, file.descriptor(), file.size()});
    }
    pinned = result;
    return result;
  }

  static std::uint64_t run_bytes(const fs::path &directory) {
    std::uint64_t size = 0;
    if (fs::exists(directory))
      for (const auto &entry : fs::directory_iterator(directory))
        if (is_export_file(entry.path().filename().string()) &&
            fs::is_regular_file(entry.symlink_status())) {
          const auto next = checked::try_add(size, entry.file_size());
          if (!next)
            throw std::overflow_error(
                "diagnostic run size is not representable");
          size = next.value();
        }
    return size;
  }

  void rotate() {
    runtime_.reset();
    if (rotated_sizes_.size() == options_.file_count - 1) {
      fs::remove(current_ / runtime_name(rotated_sizes_.size()));
      if (!rotated_sizes_.empty()) {
        rotated_bytes_ -= rotated_sizes_.back();
        rotated_sizes_.pop_back();
      }
    }
    if (options_.file_count > 1) {
      for (auto index = rotated_sizes_.size() + 1; index > 0; --index)
        fs::rename(current_ / runtime_name(index - 1),
                   current_ / runtime_name(index));
      rotated_sizes_.push_front(runtime_size_);
      rotated_bytes_ += runtime_size_;
    }
    runtime_.emplace(runtime_path_, O_WRONLY | O_CREAT | O_EXCL);
    runtime_size_ = 0;
  }

  void write_line(std::string_view line) {
    if (startup_) {
      if (line.size() <= startup_bytes - startup_size_)
        startup_->write(line, startup_size_, current_ / "startup.log");
      else if (omitted_record.size() <= startup_bytes - startup_size_)
        startup_->write(omitted_record, startup_size_,
                        current_ / "startup.log");
      return;
    }
    if (line.size() > options_.file_bytes)
      line = omitted_record.substr(
          0, static_cast<std::size_t>(options_.file_bytes));
    if (line.size() > options_.file_bytes - runtime_size_)
      rotate();
    runtime_->write(line, runtime_size_, runtime_path_);
  }

  void write_system() {
    auto encoded = system_.dump(2, ' ', false, Json::error_handler_t::replace);
    encoded.push_back('\n');
    if (encoded.size() > system_bytes)
      throw std::runtime_error(
          "diagnostic startup metadata exceeds the system.json budget");
    const auto temporary = current_ / ".system.json.tmp";
    File file(temporary, O_WRONLY | O_CREAT | O_TRUNC);
    std::uint64_t written = 0;
    file.write(encoded, written, temporary);
    fs::rename(temporary, current_ / "system.json");
    system_size_ = written;
  }

  void fail(const std::exception &error) noexcept {
    if (!failed_)
      std::fprintf(stderr, "vulformer diagnostic logging stopped: %s\n",
                   error.what());
    failed_ = true;
  }

  static inline std::atomic<Impl *> active_{nullptr};
  static inline std::atomic<std::terminate_handler> prior_terminate_{nullptr};
  static_assert(std::atomic<int>::is_always_lock_free);
  static inline std::atomic<int> signal_log_fd_{-1};
  static inline struct sigaction prior_segv_{};
  bool segv_installed_ = false;
  std::atomic_flag termination_recorded_{};
  const DiagnosticLogOptions options_;
  const fs::path root_, current_, previous_, runtime_path_;
  mutable std::mutex mutex_;
  std::optional<File> lock_, startup_, runtime_, termination_;
  Json system_;
  std::uint64_t budget_ = 0;
  std::uint64_t previous_bytes_ = 0;
  std::uint64_t startup_size_ = 0;
  std::uint64_t runtime_size_ = 0;
  std::uint64_t system_size_ = 0;
  std::uint64_t rotated_bytes_ = 0;
  std::deque<std::uint64_t> rotated_sizes_;
  bool has_previous_ = false;
  bool failed_ = false;
  std::weak_ptr<Archive> current_archive_, previous_archive_;
};

DiagnosticLog::DiagnosticLog(const DiagnosticLogOptions &options)
    : impl_(std::make_unique<Impl>(options)) {
  impl_->attach();
}
DiagnosticLog::~DiagnosticLog() = default;
void DiagnosticLog::system_field(std::string_view key, Json value) noexcept {
  impl_->system_field(key, std::move(value));
}
void DiagnosticLog::mark_ready() noexcept { impl_->mark_ready(); }
void DiagnosticLog::mark_clean() noexcept { impl_->mark_clean(); }
std::optional<DiagnosticLog::StorageSnapshot>
DiagnosticLog::try_storage_snapshot() const {
  return impl_->try_storage_snapshot();
}
void DiagnosticLog::mount(httplib::Server &server) { impl_->mount(server); }

} // namespace vulformer::web_chat
