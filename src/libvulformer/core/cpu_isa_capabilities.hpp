#pragma once

#include <atomic>

namespace vulformer {

// One immutable host ISA observation shared by storage codecs and compute
// providers. Compiler CPU discovery includes OS support for vector state.
class CpuIsaCapabilities {
public:
  static const CpuIsaCapabilities &host() noexcept {
    static const auto capabilities = [] {
#if (defined(__i386__) || defined(__x86_64__)) &&                              \
    (defined(__GNUC__) || defined(__clang__))
      __builtin_cpu_init();
      return CpuIsaCapabilities{bool(__builtin_cpu_supports("avx512f")),
                                bool(__builtin_cpu_supports("avx512bw")),
                                bool(__builtin_cpu_supports("avx512vnni"))};
#else
      return CpuIsaCapabilities{false, false, false};
#endif
    }();
    return capabilities;
  }
  // Executable-start instruction ceiling, set before loading any model or
  // preparing work. Monotonic: later callers cannot re-enable prepared kernels.
  // Keep the actual host capability observation independent of this ceiling.
  static void disable_avx512() noexcept {
    avx512_disabled_.store(true, std::memory_order_relaxed);
  }
  static CpuIsaCapabilities execution() noexcept {
    const auto &available = host();
    return avx512_disabled_.load(std::memory_order_relaxed)
               ? CpuIsaCapabilities{false, false, false}
               : available;
  }
  bool avx512f() const noexcept { return avx512f_; }
  bool avx512bw() const noexcept { return avx512bw_; }
  bool avx512vnni() const noexcept { return avx512vnni_; }

private:
  inline static std::atomic<bool> avx512_disabled_{false};
  constexpr CpuIsaCapabilities(bool f, bool bw, bool vnni) noexcept
      : avx512f_(f), avx512bw_(bw), avx512vnni_(vnni) {}
  const bool avx512f_, avx512bw_, avx512vnni_;
};

} // namespace vulformer
