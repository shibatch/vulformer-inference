#pragma once

namespace vulformer {

// Existing CPU consumers publish contributions either as experts finish in
// ascending ID order or after all selected slots have completed. This is a
// numerical policy: Float32 cancellation makes those orders observable.
enum class CpuExpertContributionOrder { ExpertId, SelectedSlot };

} // namespace vulformer
