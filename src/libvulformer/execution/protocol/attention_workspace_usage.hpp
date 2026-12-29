#pragma once

#include <cstddef>

namespace vulformer {
// Per-device simultaneous shared attention allocation. Byte counts are exact;
// legacy reference-page counts serve only the compatible C-report prefix.
// Peak belongs to the interval consumed explicitly by the periodic reporter.
struct AttentionWorkspaceUsage {
  std::size_t legacy_current_reference_slots = 0;
  std::size_t legacy_peak_reference_slots = 0;
  std::size_t current_bytes = 0, peak_bytes = 0;
};
} // namespace vulformer
