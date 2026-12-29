#pragma once

#include "compiled_decode_result.hpp"
#include "execution/protocol/model_execution_protocol.hpp"
#include "kv/request_paged_kv_state.hpp"

#include <array>
#include <climits>
#include <memory>
#include <optional>
#include <span>
#include <utility>

namespace vulformer {

// One request's next token interval, independent of its service scheduler.
// The internal unit-zero identity only names the retained embedding root;
// actual scheduler claims stay with the claiming service.
struct CompiledDecodeStep {
  RequestId request;
  std::uint64_t request_epoch = 0;
  int logical_token_begin = 0;
  int required_kv_tokens = 0;
  ModelExecutionUnitIdentity unit_identity;

  CompiledDecodeStep() = default;
  CompiledDecodeStep(ModelExecutionRequestId id, std::uint64_t epoch,
                     int position)
      : request{id.raw_id()}, request_epoch(epoch),
        logical_token_begin(position),
        required_kv_tokens(position >= 0 && position < INT_MAX ? position + 1
                                                               : 0),
        unit_identity{id, 0} {}
};

// Retains one canonical KV state through admission and execution: its physical
// reservation is lowered by the provider, and its transaction owns the
// candidate. Publication is absent during read-only admission and borrows the
// batch-owned candidate only while its worker executes; commit remains with the
// coordinator.
struct CompiledDecodeMember {
  CompiledDecodeStep unit;
  std::int64_t token = 0;
  std::shared_ptr<RequestPagedKvState> paged;
  RequestPagedKvCompiledStepPublication *publication = nullptr;
  // Borrow the same batch-owned transaction for canonical CPU layer grants.
  RequestPagedKvStepTransaction *transaction = nullptr;
  // Final logits are copied only for requests whose output policy needs the
  // host sampler or observer. The retained Transformer program is unchanged.
  bool host_sampling = false;
  // The physical provider pins an admitted recording through handoff to its
  // pending invocation. The batch's first member owns that shared reference;
  // unsuccessful selection clears it with the existing member vector. It is
  // not a new workspace allocation or a change to the recorded command.
  std::shared_ptr<const void> recording_owner;
};

// A value snapshot of one retained program's request membership. It exposes
// no slot pointers or mutable program storage across the provider lock.
struct CompiledDecodeCohortMembership {
  struct Request {
    ModelExecutionRequestId id;
    std::uint64_t epoch = 0;
  };
  std::array<Request, 32> requests{};
  std::size_t size = 0;
};

// Owns an admitted physical invocation until its exact covering completion.
// The service retains its batch/KV publications; this owner never commits or
// discards a request transaction. Destruction before complete is invalid.
class CompiledDecodePendingInvocation {
public:
  virtual ~CompiledDecodePendingInvocation() = default;
  // Available immediately after physical submission. The caller pairs this
  // exact identity with the completion returned after the covering wait.
  virtual CompiledProgramSubmissionIdentity
  submission_identity() const noexcept = 0;
  virtual CompiledDecodeResult complete() = 0;
};

// Borrows the current physical owner's retained whole-token programs. It owns
// no service lifecycle or executor: admission supplies canonical membership,
// and execution returns one exact pending invocation before KV settlement.
// The caller retains the concrete provider through the entire unlocked claim.
// Physical bindings are lowered only by that provider; this interface does not
// make CPU-only reservations a supported compiled program.
class CompiledDecodeProgramProvider {
public:
  // Begin one admitted member's KV candidate in the selected physical owner.
  // The caller retains both returned handles through physical completion and
  // coordinator settlement; the provider alone chooses the physical start.
  virtual std::pair<RequestPagedKvStepTransaction,
                    RequestPagedKvCompiledStepPublication>
  begin_compiled_decode_kv_step(const CompiledDecodeMember &member) = 0;
  // A deferred embedding is a temporary predecessor, distinct from a
  // rejected program. Report it from the same locked decision so a concurrent
  // worker cannot clear the pointer before the selector classifies the miss.
  virtual bool prepare_direct_compiled_decode_cohort(
      std::span<CompiledDecodeMember> members,
      bool *pending_embedding = nullptr) const = 0;
  virtual std::optional<CompiledDecodeCohortMembership>
  direct_compiled_decode_cohort_membership(
      std::span<const CompiledDecodeMember> members) const = 0;
  virtual bool has_compiled_decode_program() const noexcept = 0;
  virtual std::unique_ptr<CompiledDecodePendingInvocation>
  try_begin_direct_compiled_decode_cohort(
      std::span<CompiledDecodeMember> members) = 0;

protected:
  virtual ~CompiledDecodeProgramProvider() = default;
};

} // namespace vulformer
