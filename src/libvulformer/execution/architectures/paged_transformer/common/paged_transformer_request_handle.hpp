#pragma once

#include "execution/protocol/model_execution_task_identity.hpp"
#include <cstdint>

namespace vulformer {

// Exact service request generation, also retained by read-only observations.
struct PagedTransformerMultiRequestHandle {
  ModelExecutionRequestId request_id;
  std::uint64_t request_epoch = 0;
};

} // namespace vulformer
