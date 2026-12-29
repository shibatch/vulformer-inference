#pragma once

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>

namespace vulformer {

// Startup metadata for the actual source owners, separate from worker width,
// per-source blocking claims and GPU memory. No source is registered here.
class PagedServiceRunnableSources {
public:
  static PagedServiceRunnableSources for_service() noexcept {
    return PagedServiceRunnableSources(primary_work_sources +
                                       group_completion_sources);
  }
  // The first semantic unit may execute on CPU while later units use a local
  // GPU group. Count that already selected group independently of the root;
  // the direct primary is an alternative, not an additional group member.
  template <class Backend, class SecondaryCommands>
  static PagedServiceRunnableSources
  for_service(std::optional<bool> primary_secondary_commands,
              std::span<const Backend> selected_backends,
              SecondaryCommands &&secondary_commands) {
    auto sources = for_service();
    if (!selected_backends.empty()) {
      for (const auto &backend : selected_backends)
        sources.include_backend(secondary_commands(backend));
    } else if (primary_secondary_commands) {
      sources.include_backend(*primary_secondary_commands);
    }
    return sources;
  }
  // A reduced adapter declares its per-device completion executors only;
  // physical and member outcomes share each executor. Native primary/group
  // and optional recording sources remain separately accounted roles.
  static PagedServiceRunnableSources
  for_device_completions(std::size_t count) noexcept {
    return PagedServiceRunnableSources(count);
  }
  void include_backend(bool secondary_phase_commands) {
    const auto extra = backend_completion_sources +
                       (secondary_phase_commands ? phase_recording_sources : 0);
    const auto total = checked::try_add(required_, extra);
    if (!total)
      throw std::overflow_error(
          "paged service Runnable source inventory overflows");
    required_ = total.value();
  }
  std::size_t required() const noexcept { return required_; }
  // Preserve a caller's wider inventory. Only unpublished startup config is
  // changed; a live runtime or externally shared service is never resized.
  CpuAsyncExecutionRuntimeConfig
  configure(CpuAsyncExecutionRuntimeConfig config) const noexcept {
    config.max_runnable_sources =
        std::max(config.max_runnable_sources, required_);
    return config;
  }

private:
  static constexpr std::size_t primary_work_sources = 1;
  static constexpr std::size_t group_completion_sources = 1;
  static constexpr std::size_t backend_completion_sources = 1;
  static constexpr std::size_t phase_recording_sources = 1;
  explicit PagedServiceRunnableSources(std::size_t required) noexcept
      : required_(required) {}
  std::size_t required_;
};

} // namespace vulformer
