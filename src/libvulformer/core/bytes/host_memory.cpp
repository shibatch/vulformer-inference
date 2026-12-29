#include "core/bytes/host_memory.hpp"

#ifdef __linux__
#include "core/diagnostic_record.hpp"

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#endif

namespace vulformer::bytes {
namespace {

void zero_retired_bytes(std::span<std::byte> bytes) noexcept {
  if (bytes.empty())
    return;
#ifdef __linux__
  ::explicit_bzero(bytes.data(), bytes.size());
#else
  volatile std::byte *const data = bytes.data();
  for (std::size_t index = 0; index < bytes.size(); ++index)
    data[index] = std::byte{};
#endif
}

#if defined(__linux__) && defined(__GLIBC__)
// A trim walks the process allocator, so do it at most once per GiB of
// completed large releases and never on the inference worker that freed them.
class HostTrimWorker {
public:
  HostTrimWorker() : thread_([this] { run(); }) {}
  ~HostTrimWorker() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_one();
    thread_.join();
  }

  void released(std::size_t bytes) noexcept {
    std::lock_guard lock(mutex_);
    if (bytes >= threshold_bytes - released_bytes_)
      released_bytes_ = threshold_bytes;
    else
      released_bytes_ += bytes;
    if (released_bytes_ == threshold_bytes && !pending_) {
      pending_ = true;
      ready_.notify_one();
    }
  }

private:
  void run() noexcept {
    std::unique_lock lock(mutex_);
    for (;;) {
      ready_.wait(lock, [this] { return pending_ || stopping_; });
      if (stopping_)
        return;
      pending_ = false;
      released_bytes_ = 0;
      lock.unlock();
      (void)::malloc_trim(0);
      lock.lock();
    }
  }

  static constexpr std::size_t threshold_bytes = std::size_t{1} << 30;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::size_t released_bytes_ = 0;
  bool pending_ = false;
  bool stopping_ = false;
  std::thread thread_;
};
#endif

} // namespace

void reclaim_large_host_allocation(std::span<std::byte> allocation) noexcept {
  constexpr std::size_t minimum_bytes = 1024 * 1024;
  if (allocation.size() < minimum_bytes)
    return;
#ifdef __linux__
  static const auto page_size = ::sysconf(_SC_PAGESIZE);
  if (page_size > 0) {
    const auto page = static_cast<std::size_t>(page_size);
    const auto address = reinterpret_cast<std::uintptr_t>(allocation.data());
    const auto prefix = (page - address % page) % page;
    if (prefix < allocation.size()) {
      const auto remaining = allocation.size() - prefix;
      const auto length = remaining - remaining % page;
      if (length) {
        // Only pages wholly inside the allocation are private to this owner.
        if (::madvise(allocation.data() + prefix, length, MADV_DONTNEED) == 0) {
          zero_retired_bytes(allocation.first(prefix));
          zero_retired_bytes(allocation.subspan(prefix + length));
          return;
        }
        const auto error = errno;
        static std::atomic_flag reported;
        if (!reported.test_and_set(std::memory_order_relaxed))
          emit_diagnostic_printf("HOST_MEMORY_RECLAIM severity=warning "
                                 "replacement=zero_fill bytes=%zu errno=%d\n",
                                 allocation.size(), error);
      }
    }
  }
#endif
  zero_retired_bytes(allocation);
}

void trim_after_large_host_release(std::size_t released_bytes) noexcept {
#if defined(__linux__) && defined(__GLIBC__)
  if (released_bytes < 1024 * 1024)
    return;
  try {
    static HostTrimWorker worker;
    worker.released(released_bytes);
  } catch (...) {
    // Allocator maintenance must not turn a successful release into failure.
  }
#else
  (void)released_bytes;
#endif
}

} // namespace vulformer::bytes
