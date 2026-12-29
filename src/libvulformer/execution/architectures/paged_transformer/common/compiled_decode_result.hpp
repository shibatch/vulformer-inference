#pragma once

#include "execution/physical_operation/compiled_program_completion.hpp"
#include "tensor_handle.hpp"
#include <cstdint>
#include <vector>

namespace vulformer {

// Own the selected tokens and exact completion receipt of one whole-token
// invocation. No physical command, workspace, KV transaction or execution lock
// crosses this boundary. The service's existing one-shot phase separately
// authorizes coordinator publication after checking this receipt and requests.
struct CompiledDecodeResult {
  std::vector<std::int64_t> tokens;
  CompiledProgramSubmissionIdentity submission;
  CompiledProgramCompletionAuthority completion;
  std::vector<TensorHandle> host_logits;

  bool has_exact_completion() const noexcept {
    return completion.settles(submission);
  }
};

} // namespace vulformer
