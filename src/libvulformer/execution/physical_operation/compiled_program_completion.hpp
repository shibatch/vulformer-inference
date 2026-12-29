#pragma once

#include <cstdint>
#include <memory>

namespace vulformer {

// Identifies one invocation within a retained issuer. No ordering is exposed:
// completion of another invocation never implies this invocation completed.
// The anchor retains only the issuer, not commands or their borrowed resources.
class CompiledProgramSubmissionIdentity {
public:
  CompiledProgramSubmissionIdentity() noexcept = default;
  CompiledProgramSubmissionIdentity(std::shared_ptr<const void> issuer,
                                    std::uint64_t invocation);
  bool is_valid() const noexcept { return issuer_ && invocation_ != 0; }
  bool operator==(const CompiledProgramSubmissionIdentity &) const noexcept =
      default;

private:
  std::shared_ptr<const void> issuer_;
  std::uint64_t invocation_ = 0;
};

class CompiledProgramCompletionIssuer;

// Provider-neutral settlement evidence for one exact invocation. Only a
// physical completion issuer may construct it after proving physical coverage.
class CompiledProgramCompletionAuthority {
public:
  CompiledProgramCompletionAuthority() noexcept = default;
  bool
  settles(const CompiledProgramSubmissionIdentity &submission) const noexcept;

private:
  explicit CompiledProgramCompletionAuthority(
      CompiledProgramSubmissionIdentity submission) noexcept;
  CompiledProgramSubmissionIdentity submission_;
  friend class CompiledProgramCompletionIssuer;
};

// Physical adapters retain their own completion proof and use this capability
// only after that proof covers the exact submission being projected.
class CompiledProgramCompletionIssuer {
protected:
  static CompiledProgramCompletionAuthority
  completed_invocation(CompiledProgramSubmissionIdentity submission) noexcept;
};

} // namespace vulformer
