#include "compiled_program_completion.hpp"
#include "core/process_fatal.hpp"
#include <stdexcept>
#include <utility>

namespace vulformer {

// A live issuer and its nonzero invocation are required before submission.
CompiledProgramSubmissionIdentity::CompiledProgramSubmissionIdentity(
    std::shared_ptr<const void> issuer, std::uint64_t invocation)
    : issuer_(std::move(issuer)), invocation_(invocation) {
  if (!is_valid())
    throw std::invalid_argument(
        "compiled program submission identity is missing");
}

CompiledProgramCompletionAuthority::CompiledProgramCompletionAuthority(
    CompiledProgramSubmissionIdentity submission) noexcept
    : submission_(std::move(submission)) {}

// Exact association deliberately carries no queue-prefix ordering assumption.
bool CompiledProgramCompletionAuthority::settles(
    const CompiledProgramSubmissionIdentity &submission) const noexcept {
  return submission_.is_valid() && submission.is_valid() &&
         submission_ == submission;
}

// Project a physically proven invocation without retaining its resource graph.
CompiledProgramCompletionAuthority
CompiledProgramCompletionIssuer::completed_invocation(
    CompiledProgramSubmissionIdentity submission) noexcept {
  if (!submission.is_valid())
    process_fatal_invariant("compiled program completion identity is missing");
  return CompiledProgramCompletionAuthority(std::move(submission));
}

} // namespace vulformer
