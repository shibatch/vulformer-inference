#pragma once

#include <optional>

namespace vulformer {

// Observes the homogeneous physical prefix of an already selected logical
// preview. The coordinator supplies immutable provider/preparation facts and
// retains eligibility, row selection and resource admission. An unmatched
// member stays ready; this owner never waits or changes its logical identity.
// Each observation is O(1), without allocation or synchronization. Native
// preparation observes submitted-pre adoption before backend eligibility and
// attention provider afterward; preserving that order protects existing post
// work from a fresh peer's later capacity refusal.
class PagedServicePhysicalPrefix {
public:
  bool observe_submitted_pre(bool submitted) noexcept {
    return observe(submitted_pre_, submitted, true);
  }
  // Finalization has no attention-provider boundary. It may retain the latest
  // descriptive value without imposing an attention compatibility condition.
  bool observe_cpu_attention(bool cpu, bool require_uniform = true) noexcept {
    return observe(cpu_attention_, cpu, require_uniform);
  }
  const std::optional<bool> &submitted_pre() const noexcept {
    return submitted_pre_;
  }
  const std::optional<bool> &cpu_attention() const noexcept {
    return cpu_attention_;
  }

private:
  static bool observe(std::optional<bool> &selected, bool value,
                      bool require_uniform) noexcept {
    if (require_uniform && selected && *selected != value)
      return false;
    selected = value;
    return true;
  }
  std::optional<bool> submitted_pre_;
  std::optional<bool> cpu_attention_;
};

} // namespace vulformer
