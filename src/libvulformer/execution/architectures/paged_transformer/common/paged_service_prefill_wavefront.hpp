#pragma once

#include <cstddef>

namespace vulformer {

// The coordinator's view of A's current unit. on_first_device refers to
// the backend request slot that B would need to begin its own traversal.
struct PagedServicePrefillHead {
  std::size_t unit_index;
  bool on_first_device;
  bool physical_claim_in_flight;
  bool returns_logits_to_first_device;
  bool first_device_handoff_completed;
};

enum class PagedServiceSuccessorEntrance { Ready, AwaitingHandoff, SlotBusy };

inline PagedServiceSuccessorEntrance
paged_service_prefill_successor_entrance(const PagedServicePrefillHead &head,
                                         std::size_t model_layers) noexcept {
  // A's output epilogue can return to its first GPU. Protect that slot even
  // before epilogue submission if a live plan still needs its logits.
  if (head.returns_logits_to_first_device ||
      (head.physical_claim_in_flight && head.on_first_device))
    return PagedServiceSuccessorEntrance::SlotBusy;
  if (head.unit_index == 0 ||
      (head.unit_index <= model_layers && head.on_first_device) ||
      !head.first_device_handoff_completed)
    return PagedServiceSuccessorEntrance::AwaitingHandoff;
  return PagedServiceSuccessorEntrance::Ready;
}

inline bool paged_service_prefill_head_waits_for_first_device(
    std::size_t head_next_unit, bool head_handoff_completed,
    bool head_next_unit_on_first_device,
    bool successor_live_on_first_device) noexcept {
  // Prepared B has no physical slot. Only a live B's first span can block A
  // when A returns to the first GPU. No other request depends on that slot.
  return head_next_unit > 1 && head_handoff_completed &&
         head_next_unit_on_first_device && successor_live_on_first_device;
}

} // namespace vulformer
