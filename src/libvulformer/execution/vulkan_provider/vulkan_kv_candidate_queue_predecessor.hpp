#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "request_runtime.hpp"

#include <cstdint>

namespace vulformer {

// Proves that one exact physical candidate copy was already submitted to the
// selected runtime's ordered compute queue. It grants no publication right;
// the writer must still settle its own fence before making the candidate
// logically visible.
struct VulkanKvCandidateQueuePredecessor {
  RequestId request;
  std::uint64_t transaction = 0;
  int layer = -1;
  std::uint64_t runtime_identity = 0;
  std::uint64_t device_identity = 0;
};

} // namespace vulformer

#endif
