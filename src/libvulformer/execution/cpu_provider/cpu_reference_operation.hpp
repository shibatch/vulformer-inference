#pragma once

#include "execution/protocol/model_execution_protocol.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace vulformer {

// Test-only reference execution policy is intentionally outside the E00
// immutable protocol and E01 restricted-coroutine owners.
class CpuReferenceExecutionError : public std::runtime_error {
public:
  explicit CpuReferenceExecutionError(const std::string &message)
      : std::runtime_error(message) {}
};

class CpuReferenceExecutor {
public:
  static CpuReferenceResult execute(const CpuReferenceRequest &request) {
    if (request.input < 0)
      throw CpuReferenceExecutionError("Input cannot be negative");
    if (request.input > (std::numeric_limits<int>::max() - 1) / 2)
      throw CpuReferenceExecutionError(
          "Input is too large (would overflow output * 2 + 1)");
    return CpuReferenceResult{request.input * 2 + 1};
  }
};

} // namespace vulformer
