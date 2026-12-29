#include "core/source_location.hpp"
#include "scheduler/serving_scheduler_core.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "model_utils.hpp"
#include <algorithm>
#include <atomic>
#include <exception>
#include <iterator>
#include <limits>
#include <ostream>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace vulformer {

using serving_value_detail::unknown_enum;

bool fit_draft_verification_rows(std::span<std::size_t> rows,
                                 std::size_t budget) {
  if (std::ranges::any_of(rows, [](auto count) { return count == 0; }))
    throw std::invalid_argument("verification member has no input row");
  if (budget < rows.size())
    return false;
  if (rows.empty())
    return true;

  // Raise a common draft waterline until the remaining budget cannot reach
  // the next requested length. Compare by division before multiplying, so
  // even SIZE_MAX requests/budgets cannot overflow an aggregate sum.
  std::vector<std::size_t> ordered(rows.begin(), rows.end());
  std::sort(ordered.begin(), ordered.end());
  auto remaining = budget - rows.size();
  auto active = rows.size();
  std::size_t level = 0;
  for (const auto count : ordered) {
    const auto delta = count - 1 - level;
    if (delta > remaining / active) {
      level += remaining / active;
      remaining %= active;
      // The inverse of shortening the first canonical longest member is
      // assigning the remaining high-waterline rows in reverse order.
      for (auto it = rows.rbegin(); it != rows.rend(); ++it) {
        const bool extra = *it > level + 1 && remaining != 0;
        *it = std::min(*it, level + 1 + std::size_t(extra));
        remaining -= extra;
      }
      return true;
    }
    remaining -= delta * active;
    level = count - 1;
    --active;
  }
  return true;
}

namespace {
std::atomic<bool> check_cohort_plans{false};
// Roles are stable across completion callbacks; callback readiness must not
// continuously remove/reinsert an existing selected member's row quota.
bool gpu_cohort_role_active(const ServingRequestState &state) {
  return !state.continuation_paused &&
         (state.phase == ServingRequestPhase::Prefilling ||
          state.phase == ServingRequestPhase::Decoding);
}
// On a real inventory/role change, a settled final unit has no next entrance
// until its controller accepts continuation. Do not newly select that peer as
// an input dependency. Intermediate transitions still own a live traversal.
bool gpu_cohort_continuation_pending(const ServingRequestState &state) {
  return state.current_job &&
         state.current_job->lifecycle == ServingJobLifecycle::AwaitingController &&
         (state.current_job->compiled_decode_result_pending ||
          (state.settled_operation &&
           state.current_job->current_layer + 1 == state.current_job->unit_count()));
}
[[noreturn]] void scheduler_invariant_fault(
    const vulformer::SourceLocation location = vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("serving scheduler invariant", location);
}

void validate_token_metadata(ServingJobKind kind, int begin, int count,
                             int required, const char *owner) {
  if (begin < 0 || count <= 0 || required < 0 ||
      checked_token_add(begin, count) != required) {
    throw std::runtime_error(std::string(owner) +
                             " validation failed: invalid token metadata");
  }
  if (kind == ServingJobKind::DecodeStep && count != 1)
    throw std::runtime_error(std::string(owner) +
                             " validation failed: decode count must be one");
  if (kind == ServingJobKind::DraftVerification && count < 2)
    throw std::runtime_error(std::string(owner) +
                             " validation failed: verification needs multiple inputs");
}

bool same_operation(const ServingOperation &a, const ServingOperation &b) {
  return a.operation == b.operation && a.job == b.job &&
         a.request == b.request && a.request_epoch == b.request_epoch &&
         a.model_instance == b.model_instance && a.job_kind == b.job_kind &&
         a.yielded_kind == b.yielded_kind &&
         a.execution_domain == b.execution_domain &&
         a.layer_index == b.layer_index && a.unit_identity == b.unit_identity &&
         a.unit_kind == b.unit_kind &&
         a.model_layer_index == b.model_layer_index &&
         a.unit_sequence == b.unit_sequence &&
         a.model_layer_count == b.model_layer_count &&
         a.model_operation == b.model_operation &&
         a.logical_token_begin == b.logical_token_begin &&
         a.token_count == b.token_count &&
         a.required_kv_tokens == b.required_kv_tokens;
}

bool same_operation_job(const ServingOperation &operation,
                        const ServingJob &job) {
  return operation.job == job.job && operation.request == job.request &&
         operation.request_epoch == job.request_epoch &&
         operation.model_instance == job.model_instance &&
         operation.job_kind == job.kind &&
         operation.layer_index == job.current_layer &&
         operation.unit_identity == job.unit_identity() &&
         operation.logical_token_begin == job.logical_token_begin &&
         operation.token_count == job.token_count &&
         operation.required_kv_tokens == job.required_kv_tokens;
}

bool same_unit(const ServingUnitStart &unit, const ServingJob &job) {
  return unit.request == job.request &&
         unit.request_epoch == job.request_epoch && unit.job == job.job &&
         unit.job_kind == job.kind &&
         unit.model_instance == job.model_instance &&
         unit.logical_token_begin == job.logical_token_begin &&
         unit.token_count == job.token_count &&
         unit.required_kv_tokens == job.required_kv_tokens &&
         unit.layer_index == job.current_layer &&
         unit.unit_identity == job.unit_identity() &&
         unit.unit_sequence == job.unit_sequence &&
         unit.model_layer_count == job.layer_count &&
         (job.unit_sequence == ServingUnitSequenceKind::LayerOnlyCompatibility
              ? unit.unit_kind == ModelExecutionUnitKind::Layer &&
                    unit.model_layer_index ==
                        std::optional<std::uint64_t>(job.current_layer)
              : true);
}

} // namespace

bool ServingOperation::matches_planned_binding(
    const ServingOperation &bound) const noexcept {
  if (model_operation.is_valid())
    return *this == bound;
  // A prepared plan can know the yielded kind before the coroutine-owned
  // model-operation identity is bound. Increment is the sole placeholder
  // whose yielded kind is also filled at claim time. Keep every other field
  // fixed, including an already known yielded kind.
  auto expected = *this;
  expected.model_operation = bound.model_operation;
  if (yielded_kind == ServingYieldedOperationKind::Increment)
    expected.yielded_kind = bound.yielded_kind;
  return expected == bound;
}

void ServingRequestSpec::validate() const {
  request.validate();
  if (!model_instance.is_valid() || prompt_tokens < 0 || max_new_tokens < 0 ||
      layer_count <= 0) {
    throw std::runtime_error("ServingRequestSpec validation failed");
  }
  if (retained_prefix_tokens < 0 ||
      (retained_prefix_tokens && retained_prefix_tokens >= prompt_tokens))
    throw std::invalid_argument("invalid retained scheduler prefix");
  if (prefill_images && (retained_prefix_tokens ||
                         prefill_images->prompt_tokens() != prompt_tokens))
    throw std::invalid_argument("invalid scheduler image prefill");
  if (defer_initial_prefill && prompt_tokens == 0)
    throw std::invalid_argument("deferred prefill requires a prompt suffix");
  checked_token_add(prompt_tokens, max_new_tokens);
  switch (unit_sequence) {
  case ServingUnitSequenceKind::LayerOnlyCompatibility:
  case ServingUnitSequenceKind::CanonicalModel:
    break;
  default:
    throw std::runtime_error("invalid serving unit sequence kind");
  }
  switch (kv_release_owner) {
  case ServingKvReleaseOwner::Scheduler:
  case ServingKvReleaseOwner::RequestState:
    break;
  default:
    throw std::runtime_error("invalid serving KV release owner");
  }
  switch (completion_control) {
  case ServingCompletionControl::Automatic:
  case ServingCompletionControl::ExternallyFinalized:
    break;
  default:
    throw std::runtime_error("invalid serving completion control");
  }
}
int ServingRequestSpec::maximum_kv_tokens() const {
  return checked_token_add(prompt_tokens, max_new_tokens);
}

void validate_serving_request_phase(ServingRequestPhase value) {
  switch (value) {
  case ServingRequestPhase::Prefilling:
  case ServingRequestPhase::Decoding:
  case ServingRequestPhase::Finished:
  case ServingRequestPhase::Cancelled:
    return;
  }
  unknown_enum<ServingRequestPhase>("ServingRequestPhase");
}
void validate_serving_successful_finish_kind(
    ServingSuccessfulFinishKind value) {
  switch (value) {
  case ServingSuccessfulFinishKind::None:
  case ServingSuccessfulFinishKind::NaturalLimit:
  case ServingSuccessfulFinishKind::External:
    return;
  }
  unknown_enum<ServingSuccessfulFinishKind>("ServingSuccessfulFinishKind");
}
const char *serving_request_phase_name(ServingRequestPhase value) {
  switch (value) {
  case ServingRequestPhase::Prefilling:
    return "Prefilling";
  case ServingRequestPhase::Decoding:
    return "Decoding";
  case ServingRequestPhase::Finished:
    return "Finished";
  case ServingRequestPhase::Cancelled:
    return "Cancelled";
  }
  return "Unknown";
}

const char *serving_job_kind_name(ServingJobKind value) {
  switch (value) {
  case ServingJobKind::PrefillChunk:
    return "PrefillChunk";
  case ServingJobKind::DecodeStep:
    return "DecodeStep";
  case ServingJobKind::DraftVerification:
    return "DraftVerification";
  }
  return "Unknown";
}
void validate_serving_yielded_operation_kind(
    ServingYieldedOperationKind value) {
  switch (value) {
  case ServingYieldedOperationKind::TestModel:
  case ServingYieldedOperationKind::CpuReference:
  case ServingYieldedOperationKind::Increment:
  case ServingYieldedOperationKind::Gemma4Embedding:
  case ServingYieldedOperationKind::Gemma4PleConditioning:
  case ServingYieldedOperationKind::Gemma4PagedAttentionEnvelope:
  case ServingYieldedOperationKind::DenseFfn:
  case ServingYieldedOperationKind::Gemma4Ple:
  case ServingYieldedOperationKind::Gemma4Finalization:
  case ServingYieldedOperationKind::DenseTransformerUnit:
  case ServingYieldedOperationKind::MixtralUnit:
  case ServingYieldedOperationKind::Qwen3MoeUnit:
  case ServingYieldedOperationKind::Gemma4MoeUnit:
  case ServingYieldedOperationKind::GptOssM17Unit:
  case ServingYieldedOperationKind::DeepSeekV2Unit:
  case ServingYieldedOperationKind::DeepSeekV3Unit:
    return;
  }
  unknown_enum<ServingYieldedOperationKind>("ServingYieldedOperationKind");
}
const char *
serving_yielded_operation_kind_name(ServingYieldedOperationKind value) {
  switch (value) {
  case ServingYieldedOperationKind::TestModel:
    return "TestModel";
  case ServingYieldedOperationKind::CpuReference:
    return "CpuReference";
  case ServingYieldedOperationKind::Increment:
    return "Increment";
  case ServingYieldedOperationKind::Gemma4Embedding:
    return "Gemma4Embedding";
  case ServingYieldedOperationKind::Gemma4PleConditioning:
    return "Gemma4PleConditioning";
  case ServingYieldedOperationKind::Gemma4PagedAttentionEnvelope:
    return "Gemma4PagedAttentionEnvelope";
  case ServingYieldedOperationKind::DenseFfn:
    return "DenseFfn";
  case ServingYieldedOperationKind::Gemma4Ple:
    return "Gemma4Ple";
  case ServingYieldedOperationKind::Gemma4Finalization:
    return "Gemma4Finalization";
  case ServingYieldedOperationKind::DenseTransformerUnit:
    return "DenseTransformerUnit";
  case ServingYieldedOperationKind::MixtralUnit:
    return "MixtralUnit";
  case ServingYieldedOperationKind::Qwen3MoeUnit:
    return "Qwen3MoeUnit";
  case ServingYieldedOperationKind::Gemma4MoeUnit:
    return "Gemma4MoeUnit";
  case ServingYieldedOperationKind::GptOssM17Unit:
    return "GptOssM17Unit";
  case ServingYieldedOperationKind::DeepSeekV2Unit:
    return "DeepSeekV2Unit";
  case ServingYieldedOperationKind::DeepSeekV3Unit:
    return "DeepSeekV3Unit";
  }
  return "Unknown";
}
ServingYieldedOperationKind
to_serving_yielded_operation_kind(OperationKind value) {
  switch (value) {
  case OperationKind::TestModel:
    return ServingYieldedOperationKind::TestModel;
  case OperationKind::CpuReference:
    return ServingYieldedOperationKind::CpuReference;
  case OperationKind::Increment:
    return ServingYieldedOperationKind::Increment;
  case OperationKind::Gemma4PagedAttentionEnvelope:
    return ServingYieldedOperationKind::Gemma4PagedAttentionEnvelope;
  case OperationKind::DenseFfn:
    return ServingYieldedOperationKind::DenseFfn;
  case OperationKind::Gemma4Ple:
    return ServingYieldedOperationKind::Gemma4Ple;
  case OperationKind::Gemma4Embedding:
    return ServingYieldedOperationKind::Gemma4Embedding;
  case OperationKind::Gemma4PleConditioning:
    return ServingYieldedOperationKind::Gemma4PleConditioning;
  case OperationKind::Gemma4Finalization:
    return ServingYieldedOperationKind::Gemma4Finalization;
  case OperationKind::DenseTransformerUnit:
    return ServingYieldedOperationKind::DenseTransformerUnit;
  case OperationKind::MixtralUnit:
    return ServingYieldedOperationKind::MixtralUnit;
  case OperationKind::Qwen3MoeUnit:
    return ServingYieldedOperationKind::Qwen3MoeUnit;
  case OperationKind::Gemma4MoeUnit:
    return ServingYieldedOperationKind::Gemma4MoeUnit;
  case OperationKind::GptOssM17Unit:
    return ServingYieldedOperationKind::GptOssM17Unit;
  case OperationKind::DeepSeekV2Unit:
    return ServingYieldedOperationKind::DeepSeekV2Unit;
  case OperationKind::DeepSeekV3Unit:
    return ServingYieldedOperationKind::DeepSeekV3Unit;
  case OperationKind::DeepSeekV2Layer:
    throw std::runtime_error(
        "R10.1A DeepSeek V2 operation has no serving scheduler route");
  case OperationKind::DeepSeekV3Layer:
    throw std::runtime_error(
        "R10.2A DeepSeek V3 evidence operation is not a serving unit");
  case OperationKind::Gemma4AttentionEnvelope:
  case OperationKind::GptOssFullAttention:
  case OperationKind::GptOssSlidingAttention:
  case OperationKind::GptOssPagedAttention:
  case OperationKind::RoutedExperts:
  case OperationKind::EmbeddingLookup:
  case OperationKind::DensePrimitive:
  case OperationKind::PagedCachedAttention:
    throw std::runtime_error(
        "prepared layer-region operation is not serving-integrated");
  }
  throw std::runtime_error("unknown M2.2 operation kind");
}

const char *serving_execution_domain_name(ServingExecutionDomain value) {
  switch (value) {
  case ServingExecutionDomain::Cpu:
    return "Cpu";
  case ServingExecutionDomain::Device:
    return "Device";
  }
  return "Unknown";
}
void validate_serving_job_lifecycle(ServingJobLifecycle value) {
  switch (value) {
  case ServingJobLifecycle::AwaitingUnitStart:
  case ServingJobLifecycle::AwaitingController:
  case ServingJobLifecycle::OperationReady:
  case ServingJobLifecycle::OperationRunning:
    return;
  }
  unknown_enum<ServingJobLifecycle>("ServingJobLifecycle");
}
const char *serving_job_lifecycle_name(ServingJobLifecycle value) {
  switch (value) {
  case ServingJobLifecycle::AwaitingUnitStart:
    return "AwaitingUnitStart";
  case ServingJobLifecycle::AwaitingController:
    return "AwaitingController";
  case ServingJobLifecycle::OperationReady:
    return "OperationReady";
  case ServingJobLifecycle::OperationRunning:
    return "OperationRunning";
  }
  return "Unknown";
}

void DeviceRoundCompatibilityKey::validate() const {
  if (!model_instance.is_valid())
    throw std::runtime_error("compatibility model instance is invalid");
  validate_serving_job_kind(job_kind);
  validate_serving_yielded_operation_kind(yielded_kind);
  validate_serving_execution_domain(execution_domain);
  if (execution_domain != ServingExecutionDomain::Device) {
    throw std::runtime_error("device compatibility key has non-device domain");
  }
}

void ServingJob::validate() const {
  job.validate();
  request.validate();
  validate_serving_job_kind(kind);
  validate_serving_job_lifecycle(lifecycle);
  if (!request_epoch || !model_instance.is_valid() || current_layer < 0 ||
      layer_count <= 0 || current_layer >= unit_count())
    throw std::runtime_error("ServingJob validation failed");
  if (compiled_decode_result_pending &&
      (kind != ServingJobKind::DecodeStep || current_layer != 0 ||
       lifecycle != ServingJobLifecycle::AwaitingController))
    throw std::runtime_error("ServingJob invalid compiled result owner");
  validate_token_metadata(kind, logical_token_begin, token_count,
                          required_kv_tokens, "ServingJob");
  if (!unit_identity().is_valid())
    throw std::runtime_error("ServingJob invalid unit identity");
}
int ServingJob::logical_token_end() const {
  return checked_token_add(logical_token_begin, token_count);
}
int ServingJob::unit_count() const {
  switch (unit_sequence) {
  case ServingUnitSequenceKind::CanonicalModel:
    return ModelExecutionUnitSequence(ModelExecutionRequestId(request.value),
                                      static_cast<std::uint64_t>(layer_count))
        .unit_count();
  case ServingUnitSequenceKind::LayerOnlyCompatibility:
    return layer_count;
  }
  throw std::runtime_error("invalid serving unit sequence kind");
}

void ServingUnitStart::validate() const {
  request.validate();
  job.validate();
  validate_serving_job_kind(job_kind);
  if (!request_epoch || !model_instance.is_valid() || layer_index < 0 ||
      !unit_identity.is_valid() ||
      unit_identity.request_id.raw_id() != request.value) {
    throw std::runtime_error("ServingUnitStart validation failed");
  }
  if (model_layer_index) {
    const auto layer = checked::try_narrow<int>(*model_layer_index);
    if (!layer || layer.value() == std::numeric_limits<int>::max())
      throw std::runtime_error("ServingUnitStart layer index overflow");
  }
  switch (unit_sequence) {
  case ServingUnitSequenceKind::CanonicalModel: {
    if ((unit_kind == ModelExecutionUnitKind::Layer) !=
        model_layer_index.has_value())
      throw std::runtime_error("ServingUnitStart canonical kind mismatch");
    const auto descriptor =
        ModelExecutionUnitSequence(ModelExecutionRequestId(request.value),
                                   model_layer_count)
            .unit_at(layer_index);
    if (descriptor.identity() != unit_identity ||
        descriptor.kind() != unit_kind ||
        descriptor.layer_index() != model_layer_index)
      throw std::runtime_error(
          "ServingUnitStart canonical descriptor mismatch");
    break;
  }
  case ServingUnitSequenceKind::LayerOnlyCompatibility:
    if (unit_kind != ModelExecutionUnitKind::Layer ||
        (model_layer_index &&
         *model_layer_index != static_cast<std::uint64_t>(layer_index)) ||
        unit_identity !=
            make_layer_unit_identity(ModelExecutionRequestId(request.value),
                                     static_cast<std::uint64_t>(layer_index)))
      throw std::runtime_error(
          "ServingUnitStart compatibility descriptor mismatch");
    break;
  default:
    throw std::runtime_error("invalid serving unit sequence kind");
  }
  validate_token_metadata(job_kind, logical_token_begin, token_count,
                          required_kv_tokens, "ServingUnitStart");
}

void ServingOperation::validate() const {
  operation.validate();
  job.validate();
  request.validate();
  validate_serving_job_kind(job_kind);
  validate_serving_yielded_operation_kind(yielded_kind);
  validate_serving_execution_domain(execution_domain);
  if (!request_epoch || !model_instance.is_valid() || layer_index < 0 ||
      !unit_identity.is_valid() || !model_operation.is_valid() ||
      unit_identity.request_id.raw_id() != request.value) {
    throw std::runtime_error("ServingOperation validation failed");
  }
  switch (unit_sequence) {
  case ServingUnitSequenceKind::CanonicalModel: {
    if ((unit_kind == ModelExecutionUnitKind::Layer) !=
        model_layer_index.has_value())
      throw std::runtime_error("ServingOperation canonical kind mismatch");
    const auto descriptor =
        ModelExecutionUnitSequence(ModelExecutionRequestId(request.value),
                                   model_layer_count)
            .unit_at(layer_index);
    if (descriptor.identity() != unit_identity ||
        descriptor.kind() != unit_kind ||
        descriptor.layer_index() != model_layer_index)
      throw std::runtime_error(
          "ServingOperation canonical descriptor mismatch");
    break;
  }
  case ServingUnitSequenceKind::LayerOnlyCompatibility:
    if (unit_kind != ModelExecutionUnitKind::Layer ||
        (model_layer_index &&
         *model_layer_index != static_cast<std::uint64_t>(layer_index)) ||
        unit_identity !=
            make_layer_unit_identity(ModelExecutionRequestId(request.value),
                                     static_cast<std::uint64_t>(layer_index)))
      throw std::runtime_error(
          "ServingOperation compatibility descriptor mismatch");
    break;
  default:
    throw std::runtime_error("invalid serving unit sequence kind");
  }
  validate_token_metadata(job_kind, logical_token_begin, token_count,
                          required_kv_tokens, "ServingOperation");
}
const ServingPrefillSuccessor *
ServingRequestState::find_successor(ServingJobId id) const noexcept {
  const auto found = std::ranges::find_if(prefill_successors, [&](const auto &successor) {
    return successor.job && successor.job->job == id;
  });
  return found == prefill_successors.end() ? nullptr : &*found;
}

ServingPrefillSuccessor *
ServingRequestState::find_successor(ServingJobId id) noexcept {
  return const_cast<ServingPrefillSuccessor *>(std::as_const(*this).find_successor(id));
}

const ServingJob *ServingRequestState::first_successor_job() const noexcept {
  if (prefill_successors.empty() || !prefill_successors.front().job)
    return nullptr;
  return &*prefill_successors.front().job;
}

const ServingJob *ServingRequestState::tail_job() const noexcept {
  if (!prefill_successors.empty() && prefill_successors.back().job)
    return &*prefill_successors.back().job;
  return current_job ? &*current_job : nullptr;
}

const ServingJob *ServingRequestState::find_job(ServingJobId id) const noexcept {
  if (current_job && current_job->job == id)
    return &*current_job;
  const auto *successor = find_successor(id);
  return successor ? &*successor->job : nullptr;
}

ServingJob *ServingRequestState::find_job(ServingJobId id) noexcept {
  return const_cast<ServingJob *>(std::as_const(*this).find_job(id));
}

void ServingRequestState::validate() const {
  spec.validate();
  prefill.validate();
  validate_serving_request_phase(phase);
  validate_serving_successful_finish_kind(successful_finish_kind);
  if (prefill.request != spec.request ||
      prefill.prompt_token_count != spec.prompt_tokens ||
      prefill.images != spec.prefill_images || !request_epoch ||
      generated_tokens < 0 || generated_tokens > spec.max_new_tokens ||
      committed_kv_tokens != checked_token_add(prefill.committed_prompt_tokens,
                                               generated_tokens)) {
    throw std::runtime_error("ServingRequestState validation failed");
  }
  const bool terminal = phase == ServingRequestPhase::Finished ||
                        phase == ServingRequestPhase::Cancelled;
  if (terminal) {
    if (current_job || current_operation || blocked_on_kv_capacity ||
        continuation_paused || ready_sequence) {
      throw std::runtime_error("terminal request retains scheduler work");
    }
    if (phase == ServingRequestPhase::Finished) {
      if (settled_operation)
        throw std::runtime_error(
            "finished request retains settled operation authority");
      if (!prefill.complete()) {
        throw std::runtime_error("finished request has incomplete prefill");
      }
      if ((successful_finish_kind ==
               ServingSuccessfulFinishKind::NaturalLimit &&
           generated_tokens != spec.max_new_tokens) ||
          (successful_finish_kind == ServingSuccessfulFinishKind::External &&
           generated_tokens >= spec.max_new_tokens) ||
          successful_finish_kind == ServingSuccessfulFinishKind::None)
        throw std::runtime_error("finished request has invalid provenance");
    } else if (successful_finish_kind != ServingSuccessfulFinishKind::None) {
      throw std::runtime_error(
          "cancelled request has successful finish provenance");
    }
    if (settled_operation) {
      settled_operation->validate();
      if (settled_operation->request != spec.request ||
          settled_operation->request_epoch + 1 != request_epoch)
        throw std::runtime_error(
            "cancelled request has foreign settled operation authority");
    }
    for (const auto &successor : prefill_successors) {
      if (phase != ServingRequestPhase::Cancelled || successor.job ||
          successor.operation || !successor.settled_operation)
        throw std::runtime_error("terminal request retains successor work");
      const auto &operation = *successor.settled_operation;
      operation.validate();
      if (operation.request != spec.request ||
          operation.request_epoch + 1 != request_epoch)
        throw std::runtime_error("terminal request has foreign successor settlement");
    }
    return;
  }
  if (successful_finish_kind != ServingSuccessfulFinishKind::None)
    throw std::runtime_error("active request has successful finish provenance");
  if (phase == ServingRequestPhase::Prefilling &&
      (prefill.complete() || generated_tokens != 0))
    throw std::runtime_error("invalid prefilling state");
  if (phase == ServingRequestPhase::Decoding &&
      (!prefill.complete() || generated_tokens > spec.max_new_tokens ||
       (generated_tokens == spec.max_new_tokens &&
        spec.completion_control !=
            ServingCompletionControl::ExternallyFinalized)))
    throw std::runtime_error("invalid decoding state");
  if (pending_verification_rows != 0 &&
      (phase != ServingRequestPhase::Decoding || current_job ||
       pending_verification_rows < 2 ||
       pending_verification_rows > spec.max_new_tokens - generated_tokens ||
       spec.completion_control != ServingCompletionControl::ExternallyFinalized))
    throw std::runtime_error("invalid pending draft verification extent");
  if (!current_job) {
    if (!prefill_successors.empty() || current_operation ||
        settled_operation || ready_sequence)
      throw std::runtime_error("operation without job");
    if (continuation_paused && phase != ServingRequestPhase::Prefilling &&
        generated_tokens >= spec.max_new_tokens)
      throw std::runtime_error("paused request has no remaining work");
    return;
  }
  const auto &job = *current_job;
  job.validate();
  auto predecessor_end = job.logical_token_end();
  for (const auto &successor : prefill_successors) {
    if (!successor.job)
      throw std::runtime_error("successor operation without job");
    const auto &successor_job = *successor.job;
    successor_job.validate();
    if (phase != ServingRequestPhase::Prefilling ||
        job.kind != ServingJobKind::PrefillChunk ||
        successor_job.kind != ServingJobKind::PrefillChunk ||
        successor_job.lifecycle == ServingJobLifecycle::AwaitingUnitStart ||
        successor_job.request != spec.request ||
        successor_job.request_epoch != request_epoch ||
        successor_job.model_instance != spec.model_instance ||
        successor_job.unit_sequence != spec.unit_sequence ||
        successor_job.layer_count != spec.layer_count ||
        successor_job.logical_token_begin != predecessor_end ||
        successor_job.logical_token_end() > prefill.prompt_token_count)
      throw std::runtime_error("prefill successor job/request mismatch");
    predecessor_end = successor_job.logical_token_end();
    const bool running = successor_job.lifecycle == ServingJobLifecycle::OperationRunning;
    if (successor_job.lifecycle == ServingJobLifecycle::OperationReady ||
        bool(successor.operation) != running ||
        (running && successor.settled_operation) ||
        (successor.settled_operation &&
         successor_job.lifecycle != ServingJobLifecycle::AwaitingController))
      throw std::runtime_error("prefill successor lifecycle mismatch");
    for (const auto *operation : {&successor.operation, &successor.settled_operation}) {
      if (!*operation)
        continue;
      (*operation)->validate();
      if (!same_operation_job(**operation, successor_job))
        throw std::runtime_error("prefill successor operation mismatch");
    }
  }
  if (blocked_on_kv_capacity || continuation_paused ||
      job.request != spec.request || job.request_epoch != request_epoch ||
      job.model_instance != spec.model_instance ||
      job.unit_sequence != spec.unit_sequence ||
      job.layer_count != spec.layer_count ||
      job.current_layer >= job.unit_count()) {
    throw std::runtime_error("job/request mismatch");
  }
  if ((job.kind == ServingJobKind::PrefillChunk &&
       phase != ServingRequestPhase::Prefilling) ||
      (job.kind != ServingJobKind::PrefillChunk &&
       phase != ServingRequestPhase::Decoding)) {
    throw std::runtime_error("job/phase mismatch");
  }
  if (job.kind == ServingJobKind::PrefillChunk) {
    if (job.logical_token_begin != prefill.committed_prompt_tokens) {
      throw std::runtime_error(
          "prefill job begin does not match committed prompt progress");
    }
    if (job.logical_token_end() > prefill.prompt_token_count) {
      throw std::runtime_error("prefill job extends beyond prompt");
    }
  } else if (job.logical_token_begin != committed_kv_tokens) {
    throw std::runtime_error(
        "decode job begin does not match committed KV progress");
  }
  const bool has_op = current_operation.has_value();
  if ((job.lifecycle == ServingJobLifecycle::OperationReady ||
       job.lifecycle == ServingJobLifecycle::OperationRunning) != has_op)
    throw std::runtime_error("lifecycle/operation mismatch");
  if (job.lifecycle == ServingJobLifecycle::AwaitingUnitStart ||
      job.lifecycle == ServingJobLifecycle::AwaitingController) {
    if (ready_sequence)
      throw std::runtime_error("non-ready lifecycle has ready sequence");
    if (settled_operation) {
      settled_operation->validate();
      if (job.lifecycle != ServingJobLifecycle::AwaitingController ||
          !same_operation_job(*settled_operation, job))
        throw std::runtime_error(
            "request has misplaced settled operation authority");
    }
    return;
  }
  if (settled_operation)
    throw std::runtime_error("running or ready request retains settlement");
  const auto &op = *current_operation;
  op.validate();
  if (op.request != job.request || op.job != job.job ||
      op.request_epoch != job.request_epoch ||
      op.model_instance != job.model_instance || op.job_kind != job.kind ||
      op.layer_index != job.current_layer ||
      op.unit_identity != job.unit_identity())
    throw std::runtime_error("operation/job mismatch");
  if (op.logical_token_begin != job.logical_token_begin ||
      op.token_count != job.token_count ||
      op.required_kv_tokens != job.required_kv_tokens) {
    throw std::runtime_error("operation token metadata does not match job");
  }
  if (job.lifecycle == ServingJobLifecycle::OperationRunning && ready_sequence)
    throw std::runtime_error("running operation has ready sequence");
  if (job.lifecycle == ServingJobLifecycle::OperationReady &&
      ((op.execution_domain == ServingExecutionDomain::Device) !=
       (ready_sequence != 0)))
    throw std::runtime_error("ready sequence/domain mismatch");
}

void ServingSchedulerCore::abort_current_job(const ServingUnitStart &unit) {
  unit.validate();
  auto it = active_requests_.find(unit.request);
  if (it == active_requests_.end() || !it->second.current_job ||
      !same_unit(unit, *it->second.current_job) ||
      it->second.current_operation || std::ranges::any_of(it->second.prefill_successors, [](const auto &successor) {
        return successor.operation || successor.settled_operation ||
               successor.job->current_layer != 0;
      }) ||
      it->second.current_job->lifecycle !=
          ServingJobLifecycle::AwaitingController)
    throw std::runtime_error("job abort identity mismatch");
  ServingRequestState next = it->second;
  next.current_operation.reset();
  next.current_job.reset();
  next.prefill_successors.clear();
  next.ready_sequence = 0;
  next.validate();
  validate_request_ready_membership(unit.request, it->second);
  [&]() noexcept {
    it->second.settled_operation.reset();
    unit_start_queue_.push_back_reserved(unit.request);
    it->second = std::move(next);
  }();
}

void ServingSchedulerCore::abort_current_job(
    const ServingUnitStart &unit, const ServingOperation &ready_operation) {
  unit.validate();
  ready_operation.validate();
  auto it = active_requests_.find(unit.request);
  if (it == active_requests_.end() || !it->second.current_job ||
      !it->second.current_operation || std::ranges::any_of(it->second.prefill_successors, [](const auto &successor) {
        return successor.operation || successor.settled_operation ||
               successor.job->current_layer != 0;
      }) ||
      !same_unit(unit, *it->second.current_job) ||
      it->second.current_job->lifecycle !=
          ServingJobLifecycle::OperationReady ||
      !same_operation(*it->second.current_operation, ready_operation))
    throw std::runtime_error("job abort operation identity mismatch");
  ServingRequestState next = it->second;
  next.current_operation.reset();
  next.current_job.reset();
  next.prefill_successors.clear();
  next.ready_sequence = 0;
  next.validate();
  validate_request_ready_membership(unit.request, it->second);
  remove_ready_membership(unit.request);
  [&]() noexcept {
    it->second.settled_operation.reset();
    unit_start_queue_.push_back_reserved(unit.request);
    it->second = std::move(next);
  }();
}

void validate_serving_scheduler_poll_status(ServingSchedulerPollStatus value) {
  switch (value) {
  case ServingSchedulerPollStatus::UnitStartReady:
  case ServingSchedulerPollStatus::OperationReady:
  case ServingSchedulerPollStatus::CapacityBlocked:
  case ServingSchedulerPollStatus::WaitingForController:
  case ServingSchedulerPollStatus::WaitingForCompletion:
  case ServingSchedulerPollStatus::Idle:
    return;
  }
  unknown_enum<ServingSchedulerPollStatus>("ServingSchedulerPollStatus");
}
const char *
serving_scheduler_poll_status_name(ServingSchedulerPollStatus value) {
  switch (value) {
  case ServingSchedulerPollStatus::UnitStartReady:
    return "UnitStartReady";
  case ServingSchedulerPollStatus::OperationReady:
    return "OperationReady";
  case ServingSchedulerPollStatus::CapacityBlocked:
    return "CapacityBlocked";
  case ServingSchedulerPollStatus::WaitingForController:
    return "WaitingForController";
  case ServingSchedulerPollStatus::WaitingForCompletion:
    return "WaitingForCompletion";
  case ServingSchedulerPollStatus::Idle:
    return "Idle";
  }
  return "Unknown";
}
void validate_serving_completion_disposition(
    ServingCompletionDisposition value) {
  switch (value) {
  case ServingCompletionDisposition::Applied:
  case ServingCompletionDisposition::RejectedStale:
    return;
  }
  unknown_enum<ServingCompletionDisposition>("ServingCompletionDisposition");
}
const char *
serving_completion_disposition_name(ServingCompletionDisposition value) {
  return value == ServingCompletionDisposition::Applied ? "Applied"
                                                        : "RejectedStale";
}
void ServingDeviceRoundLimits::validate() const {
  if (max_jobs <= 0 || max_packed_rows <= 0 || !minimum_prefill_cohorts)
    throw std::runtime_error("invalid device round limits");
}
int ServingDeviceRoundMember::packed_row_end() const {
  return checked_token_add(packed_row_begin, packed_row_count);
}
void ServingDeviceRoundMember::validate() const {
  operation.validate();
  if (operation.execution_domain != ServingExecutionDomain::Device ||
      packed_row_begin < 0 || packed_row_count <= 0)
    throw std::runtime_error("invalid device round member");
  const int expected_rows = operation.job_kind == ServingJobKind::DecodeStep
                                ? 1
                                : operation.token_count;
  if (packed_row_count != expected_rows) {
    throw std::runtime_error(
        "device round member row count does not match operation");
  }
  packed_row_end();
}
void ServingDeviceRound::validate() const {
  compatibility_key.validate();
  if (layer_index < 0 || total_packed_rows <= 0 || members.empty())
    throw std::runtime_error("invalid device round");
  int cursor = 0;
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto &member = members[index];
    member.validate();
    const auto duplicate = std::any_of(
        members.begin(), members.begin() + index, [&](const auto &prior) {
          return prior.operation.operation == member.operation.operation ||
                 prior.operation.request == member.operation.request ||
                 prior.operation.job == member.operation.job;
        });
    if (member.packed_row_begin != cursor ||
        member.operation.layer_index != layer_index ||
        member.operation.compatibility_key() != compatibility_key || duplicate)
      throw std::runtime_error("inconsistent device round");
    cursor = member.packed_row_end();
  }
  if (cursor != total_packed_rows)
    throw std::runtime_error("device round row total mismatch");
}
void ServingCpuRound::validate() const {
  if (layer_index < 0 || total_packed_rows <= 0 || members.empty())
    throw std::runtime_error("invalid CPU round");
  int cursor = 0;
  const auto compatibility_key = members.front().operation.compatibility_key();
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto &member = members[index];
    member.operation.validate();
    const auto duplicate = std::any_of(
        members.begin(), members.begin() + index, [&](const auto &prior) {
          return prior.operation.request == member.operation.request;
        });
    if (member.operation.execution_domain != ServingExecutionDomain::Cpu ||
        member.operation.layer_index != layer_index ||
        !member.operation.compatibility_key().same_physical_operation(
            compatibility_key) ||
        member.packed_row_begin != cursor || member.packed_row_count <= 0 ||
        duplicate)
      throw std::runtime_error("inconsistent CPU round");
    cursor = member.packed_row_end();
  }
  if (cursor != total_packed_rows)
    throw std::runtime_error("CPU round row total mismatch");
}
void validate_serving_device_round_poll_status(
    ServingDeviceRoundPollStatus value) {
  switch (value) {
  case ServingDeviceRoundPollStatus::RoundReady:
  case ServingDeviceRoundPollStatus::NoReadyWork:
  case ServingDeviceRoundPollStatus::InvalidLimits:
  case ServingDeviceRoundPollStatus::HeadJobOversized:
    return;
  }
  unknown_enum<ServingDeviceRoundPollStatus>("ServingDeviceRoundPollStatus");
}
const char *
serving_device_round_poll_status_name(ServingDeviceRoundPollStatus value) {
  switch (value) {
  case ServingDeviceRoundPollStatus::RoundReady:
    return "RoundReady";
  case ServingDeviceRoundPollStatus::NoReadyWork:
    return "NoReadyWork";
  case ServingDeviceRoundPollStatus::InvalidLimits:
    return "InvalidLimits";
  case ServingDeviceRoundPollStatus::HeadJobOversized:
    return "HeadJobOversized";
  }
  return "Unknown";
}

ServingSchedulerCore::ServingSchedulerCore(
    PrefillChunkPlannerConfig config,
    ServingTokenReservationAuthority &reservation)
    : prefill_config_(config), reservation_(reservation) {
  prefill_config_.validate();
}

void ServingSchedulerCore::submit(ServingRequestSpec spec) {
  submit_batch(std::span<const ServingRequestSpec>(&spec, 1));
}

void ServingSchedulerCore::set_prefill_pipeline_depth(std::size_t depth) {
  if (!depth || !active_requests_.empty() || !terminal_requests_.empty())
    throw std::logic_error("prefill pipeline depth must be set before admission");
  prefill_pipeline_depth_ = depth;
}

void ServingSchedulerCore::reserve_request_capacity(
    std::size_t request_capacity) {
  if (request_capacity < active_requests_.size())
    throw std::length_error("scheduler request capacity is below live use");
  unit_start_queue_.reserve(request_capacity);
  unit_start_allocation_scratch_.reserve(request_capacity);
  unit_start_partition_order_.reserve(request_capacity);
  unit_start_cohorts_.reserve(request_capacity);
  gpu_cohort_rows_.reserve(request_capacity);
  checked_gpu_cohort_rows_.reserve(request_capacity);
  previous_entrance_.reserve(request_capacity);
  cpu_ready_queue_.reserve(request_capacity);
  device_ready_validation_scratch_.reserve(request_capacity);
}

ServingPreparedRequestBatch ServingSchedulerCore::prepare_submit_batch(
    std::span<const ServingRequestSpec> specs) const {
  static_assert(std::is_nothrow_move_constructible_v<ServingRequestState>);
  static_assert(std::is_nothrow_move_assignable_v<ServingRequestState>);
  static_assert(std::is_nothrow_move_assignable_v<ServingOperation>);
  if (specs.empty())
    throw std::invalid_argument("scheduler submission batch is empty");
  ServingPreparedRequestBatch prepared;
  prepared.unit_starts_.reserve(specs.size());
  for (const auto &spec : specs) {
    spec.validate();
    if (prepared.active_.count(spec.request) ||
        prepared.terminal_.count(spec.request))
      throw std::runtime_error("duplicate request id");
    ServingRequestState state;
    state.spec = spec;
    state.prefill = {spec.request, spec.prompt_tokens,
                     spec.retained_prefix_tokens, spec.prefill_images};
    state.committed_kv_tokens = spec.retained_prefix_tokens;
    state.continuation_paused = spec.defer_initial_prefill;
    state.phase = spec.prompt_tokens ? ServingRequestPhase::Prefilling
                  : spec.max_new_tokens ||
                          spec.completion_control ==
                              ServingCompletionControl::ExternallyFinalized
                      ? ServingRequestPhase::Decoding
                      : ServingRequestPhase::Finished;
    if (state.phase == ServingRequestPhase::Finished)
      state.successful_finish_kind = ServingSuccessfulFinishKind::NaturalLimit;
    state.validate();
    const bool terminal = state.phase == ServingRequestPhase::Finished;
    if (terminal) {
      prepared.terminal_.emplace(spec.request, std::move(state));
    } else {
      prepared.active_.emplace(spec.request, std::move(state));
      if (!spec.defer_initial_prefill &&
          (spec.prompt_tokens || spec.max_new_tokens))
        prepared.unit_starts_.push_back(spec.request);
    }
  }
  prepared.live_ = true;
  return prepared;
}

void ServingSchedulerCore::commit_prepared_submit_batch(
    ServingPreparedRequestBatch prepared) {
  if (!prepared.live_)
    throw std::invalid_argument("scheduler prepared batch is not live");
  for (const auto &[request, state] : prepared.active_) {
    const bool active_duplicate = active_requests_.count(request);
    const bool terminal_duplicate = terminal_requests_.count(request);
    if (active_duplicate && terminal_duplicate)
      scheduler_invariant_fault();
    if (active_duplicate || terminal_duplicate)
      throw std::runtime_error("duplicate request id");
    const auto maximum_kv_tokens = state.spec.maximum_kv_tokens();
    if (maximum_kv_tokens > 0 &&
        reservation_.empty_request_capacity_status(maximum_kv_tokens) ==
            ServingTokenReservationStatus::PermanentCapacityExceeded)
      throw std::runtime_error(
          "request requires " + std::to_string(maximum_kv_tokens) +
          " tokens but the per-request reservation capacity is " +
          std::to_string(reservation_.maximum_request_token_capacity()));
  }
  for (const auto &[request, state] : prepared.terminal_) {
    const bool active_duplicate = active_requests_.count(request);
    const bool terminal_duplicate = terminal_requests_.count(request);
    if (active_duplicate && terminal_duplicate)
      scheduler_invariant_fault();
    if (active_duplicate || terminal_duplicate)
      throw std::runtime_error("duplicate request id");
    const auto maximum_kv_tokens = state.spec.maximum_kv_tokens();
    if (maximum_kv_tokens > 0 &&
        reservation_.empty_request_capacity_status(maximum_kv_tokens) ==
            ServingTokenReservationStatus::PermanentCapacityExceeded)
      throw std::runtime_error(
          "request requires " + std::to_string(maximum_kv_tokens) +
          " tokens but the per-request reservation capacity is " +
          std::to_string(reservation_.maximum_request_token_capacity()));
  }
  const auto unit_capacity =
      checked::try_add(active_requests_.size(), prepared.unit_starts_.size());
  const auto active_capacity =
      checked::try_add(active_requests_.size(), prepared.active_.size());
  if (!unit_capacity || !active_capacity)
    throw std::length_error("scheduler request capacity exhausted");
  if (unit_capacity.value() > unit_start_queue_.capacity() ||
      active_capacity.value() > cpu_ready_queue_.capacity())
    throw std::length_error(
        "scheduler prepared batch exceeds reserved capacity");
  [&]() noexcept {
    while (!prepared.terminal_.empty()) {
      auto node = prepared.terminal_.extract(prepared.terminal_.begin());
      if (!terminal_requests_.insert(std::move(node)).inserted)
        scheduler_invariant_fault();
    }
    while (!prepared.active_.empty()) {
      auto node = prepared.active_.extract(prepared.active_.begin());
      if (!active_requests_.insert(std::move(node)).inserted)
        scheduler_invariant_fault();
    }
    for (const auto request : prepared.unit_starts_)
      unit_start_queue_.push_back_reserved(request);
    prepared.live_ = false;
  }();
}

// Prepare every map node and queue element before publishing any member. This
// is the scheduler's strong-exception-safe admission boundary for direct
// single-owner callers; concurrent services use the explicit prepared commit.
void ServingSchedulerCore::submit_batch(
    std::span<const ServingRequestSpec> specs) {
  auto prepared = prepare_submit_batch(specs);
  const auto required =
      checked::try_add(active_requests_.size(), prepared.active_.size());
  if (!required)
    throw std::length_error("scheduler request capacity exhausted");
  reserve_request_capacity(required.value());
  commit_prepared_submit_batch(std::move(prepared));
}

void ServingSchedulerCore::remove_ready_membership(RequestId request) noexcept {
  auto erase_id = [request](auto &queue) {
    queue.erase(std::remove(queue.begin(), queue.end(), request), queue.end());
  };
  erase_id(unit_start_queue_);
  erase_id(cpu_ready_queue_);
  for (auto layer = device_ready_queues_.begin();
       layer != device_ready_queues_.end();) {
    for (auto bucket = layer->second.begin(); bucket != layer->second.end();) {
      erase_id(bucket->second);
      if (bucket->second.empty())
        bucket = layer->second.erase(bucket);
      else
        ++bucket;
    }
    if (layer->second.empty())
      layer = device_ready_queues_.erase(layer);
    else
      ++layer;
  }
}

void ServingSchedulerCore::validate_request_ready_membership(
    RequestId request, const ServingRequestState &state) const {
  const auto unit_count =
      std::count(unit_start_queue_.begin(), unit_start_queue_.end(), request);
  const auto cpu_count =
      std::count(cpu_ready_queue_.begin(), cpu_ready_queue_.end(), request);
  int device_count = 0;
  bool exact_device_membership = false;
  for (const auto &[layer, buckets] : device_ready_queues_)
    for (const auto &[key, queue] : buckets)
      for (auto member : queue)
        if (member == request) {
          ++device_count;
          if (state.current_operation &&
              layer == state.current_operation->layer_index &&
              key.model_instance == state.current_operation->model_instance &&
              key.job_kind == state.current_operation->job_kind &&
              key.yielded_kind == state.current_operation->yielded_kind &&
              key.execution_domain == state.current_operation->execution_domain)
            exact_device_membership = true;
        }
  const auto total = unit_count + cpu_count + device_count;
  bool valid = false;
  if (!state.current_job) {
    const bool needs_unit_start =
        state.phase == ServingRequestPhase::Prefilling ||
        state.generated_tokens < state.spec.max_new_tokens;
    valid = state.continuation_paused ? needs_unit_start && total == 0
            : needs_unit_start        ? unit_count == 1 && total == 1
                                      : total == 0;
  } else {
    switch (state.current_job->lifecycle) {
    case ServingJobLifecycle::AwaitingUnitStart:
      valid = unit_count == 1 && total == 1;
      break;
    case ServingJobLifecycle::AwaitingController:
    case ServingJobLifecycle::OperationRunning:
      valid = total == 0;
      break;
    case ServingJobLifecycle::OperationReady:
      valid =
          state.current_operation &&
          (state.current_operation->execution_domain ==
                   ServingExecutionDomain::Cpu
               ? cpu_count == 1 && total == 1
               : device_count == 1 && exact_device_membership && total == 1);
      break;
    }
  }
  if (!valid)
    scheduler_invariant_fault();
}

bool ServingSchedulerCore::cancel(RequestId request) {
  request.validate();
  auto it = active_requests_.find(request);
  if (it == active_requests_.end()) {
    if (terminal_requests_.count(request))
      return false;
    throw std::runtime_error("unknown request id");
  }
  const auto next_epoch =
      checked::try_add(it->second.request_epoch, std::uint64_t{1});
  if (!next_epoch)
    throw std::runtime_error("request epoch exhausted");
  try {
    it->second.validate();
  } catch (...) {
    scheduler_invariant_fault();
  }
  validate_request_ready_membership(request, it->second);
  if (it->second.current_operation) {
    if (it->second.settled_operation)
      scheduler_invariant_fault();
  }
  ServingRequestState terminal = it->second;
  if (terminal.current_operation)
    terminal.settled_operation = terminal.current_operation;
  for (auto &successor : terminal.prefill_successors) {
    if (successor.operation)
      successor.settled_operation = std::move(successor.operation);
    successor.operation.reset();
    successor.job.reset();
  }
  std::erase_if(terminal.prefill_successors, [](const auto &successor) {
    return !successor.settled_operation;
  });
  terminal.request_epoch = next_epoch.value();
  terminal.phase = ServingRequestPhase::Cancelled;
  terminal.pending_verification_rows = 0;
  terminal.blocked_on_kv_capacity = false;
  terminal.continuation_paused = false;
  terminal.ready_sequence = 0;
  terminal.current_operation.reset();
  terminal.current_job.reset();
  terminal.validate();
  if (terminal_requests_.count(request))
    scheduler_invariant_fault();
  // Admission can be cancelled before the first unit reserves logical
  // capacity, including when its first reservation is blocked by a peer.
  const bool release_kv =
      terminal.spec.kv_release_owner == ServingKvReleaseOwner::Scheduler &&
      reservation_.has_token_reservation(request);
  [&]() noexcept {
    if (release_kv)
      reservation_.release_tokens(request);
    if (std::ranges::any_of(pending_gpu_cohorts_, [&](const auto &cohort) {
          return std::ranges::any_of(cohort.members, [&](const auto &member) {
            return member.request == request;
          });
        }))
      retire_gpu_cohort_plan();
    remove_ready_membership(request);
    auto node = active_requests_.extract(it);
    if (node.empty())
      scheduler_invariant_fault();
    node.mapped() = std::move(terminal);
    if (!terminal_requests_.insert(std::move(node)).inserted)
      scheduler_invariant_fault();
  }();
  return true;
}

ServingSchedulerPollStatus ServingSchedulerCore::waiting_status() const {
  if (active_requests_.empty())
    return ServingSchedulerPollStatus::Idle;
  for (const auto &[id, state] : active_requests_)
    if (state.blocked_on_kv_capacity)
      return ServingSchedulerPollStatus::CapacityBlocked;
  for (const auto &[id, state] : active_requests_)
    if (state.current_job &&
        state.current_job->lifecycle == ServingJobLifecycle::AwaitingController)
      return ServingSchedulerPollStatus::WaitingForController;
  return ServingSchedulerPollStatus::WaitingForCompletion;
}

ServingUnitStart
ServingSchedulerCore::make_unit_start(const ServingJob &job) const {
  ModelExecutionUnitKind kind = ModelExecutionUnitKind::Layer;
  std::optional<std::uint64_t> model_layer =
      static_cast<std::uint64_t>(job.current_layer);
  if (job.unit_sequence == ServingUnitSequenceKind::CanonicalModel) {
    const auto descriptor =
        ModelExecutionUnitSequence(ModelExecutionRequestId(job.request.value),
                                   job.layer_count)
            .unit_at(job.current_layer);
    kind = descriptor.kind();
    model_layer = descriptor.layer_index();
  }
  ServingUnitStart unit{job.request,
                        job.request_epoch,
                        job.job,
                        job.kind,
                        job.model_instance,
                        job.logical_token_begin,
                        job.token_count,
                        job.required_kv_tokens,
                        job.current_layer,
                        job.unit_identity(),
                        kind,
                        model_layer,
                        job.unit_sequence,
                        job.layer_count};
  unit.validate();
  return unit;
}

// Construct and authorize exactly one selected FIFO identity. Shared by the
// singleton and bounded-row polls so capacity failure and publication have one
// transition. Erasing a non-head selection preserves the age of skipped work.
ServingUnitStartPollResult
ServingSchedulerCore::try_start_queued_unit(RequestId id,
                                            int prefill_row_limit,
                                            UnitStartPreflight preflight,
                                            void *preflight_context) {
  const auto queued =
      std::find(unit_start_queue_.begin(), unit_start_queue_.end(), id);
  if (queued == unit_start_queue_.end() || prefill_row_limit <= 0)
    throw std::logic_error("invalid selected unit-start identity or row limit");
  const auto erase_queued = [&]() noexcept {
    if (queued == unit_start_queue_.begin())
      unit_start_queue_.pop_front();
    else
      unit_start_queue_.erase(queued, std::next(queued));
  };
  auto it = active_requests_.find(id);
  if (it == active_requests_.end() || terminal_requests_.count(id))
    scheduler_invariant_fault();
  auto &state = it->second;
  if (state.current_job) {
    if (state.current_job->lifecycle != ServingJobLifecycle::AwaitingUnitStart)
      scheduler_invariant_fault();
    ServingRequestState next = state;
    next.current_job->lifecycle = ServingJobLifecycle::AwaitingController;
    auto unit = make_unit_start(*next.current_job);
    try {
      next.validate();
    } catch (...) {
      scheduler_invariant_fault();
    }
    [&]() noexcept {
      erase_queued();
      state = std::move(next);
    }();
    return {ServingSchedulerPollStatus::UnitStartReady, unit};
  }
  const bool prefill = state.phase == ServingRequestPhase::Prefilling;
  const auto frontier = prefill ? state.prefill.committed_prompt_tokens : state.committed_kv_tokens;
  const auto planned = planned_gpu_start(id, frontier);
  if (!planned && (gpu_cohort_plan_.generation ||
                   (!prefill && gpu_decode_inputs_pending_)))
    return {waiting_status(), std::nullopt};

  ServingJobKind kind;
  int begin;
  int token_count;
  int required;
  if (prefill) {
    const int rows = planned ? planned->member->rows : prefill_row_limit;
    auto chunk = plan_next_prefill_chunk(
        state.prefill,
        {std::min(rows, prefill_config_.max_chunk_tokens)});
    if (!chunk)
      scheduler_invariant_fault();
    kind = ServingJobKind::PrefillChunk;
    begin = chunk->logical_token_begin;
    token_count = chunk->token_count;
    required = chunk->logical_token_end();
  } else if (state.phase == ServingRequestPhase::Decoding) {
    const int verification_rows = planned
        ? (planned->member->kind == ServingJobKind::DraftVerification
               ? planned->member->rows : 0)
        : state.pending_verification_rows;
    if (verification_rows > prefill_row_limit)
      return {waiting_status(), std::nullopt};
    kind = verification_rows ? ServingJobKind::DraftVerification
                             : ServingJobKind::DecodeStep;
    begin = state.committed_kv_tokens;
    token_count = verification_rows ? verification_rows : 1;
    required = checked_token_add(begin, token_count);
  } else
    scheduler_invariant_fault();
  const auto next_job_id = checked::try_add(next_job_id_, std::uint64_t{1});
  if (!next_job_id)
    throw std::runtime_error("job id exhausted");
  ServingRequestState next = state;
  next.pending_verification_rows = 0;
  next.blocked_on_kv_capacity = false;
  ServingJob job{{next_job_id_},
                 id,
                 state.request_epoch,
                 state.spec.model_instance,
                 kind,
                 ServingJobLifecycle::AwaitingController,
                 0,
                 begin,
                 token_count,
                 required};
  job.unit_sequence = state.spec.unit_sequence;
  job.layer_count = state.spec.layer_count;
  if (planned) {
    if (planned->member->epoch != state.request_epoch ||
        planned->member->kind != kind || planned->member->rows != token_count)
      scheduler_invariant_fault();
    job.gpu_entrance = planned->entrance;
  } else if (job.unit_sequence == ServingUnitSequenceKind::CanonicalModel) {
    job.gpu_entrance = gpu_resident_planned_cohort(id);
  }
  job.validate();
  next.current_job = job;
  try {
    next.validate();
  } catch (...) {
    scheduler_invariant_fault();
  }
  auto unit = make_unit_start(job);
  // Preview the exact range before its job, FIFO entry or token grant changes.
  // Resumed units above already own their original authorization.
  if (preflight && !preflight(preflight_context, unit))
    return {waiting_status(), std::nullopt};

  const auto reservation =
      reservation_.has_token_reservation(id)
          ? reservation_.ensure_token_capacity(id, required)
          : reservation_.reserve_initial_tokens(id, required);
  if (reservation == ServingTokenReservationStatus::TransientCapacityExceeded) {
    [&]() noexcept {
      erase_queued();
      unit_start_queue_.push_back_reserved(id);
      state.blocked_on_kv_capacity = true;
    }();
    return {ServingSchedulerPollStatus::CapacityBlocked, std::nullopt};
  }
  if (reservation == ServingTokenReservationStatus::PermanentCapacityExceeded)
    scheduler_invariant_fault();
  [&]() noexcept {
    erase_queued();
    state = std::move(next);
    next_job_id_ = next_job_id.value();
  }();
  return {ServingSchedulerPollStatus::UnitStartReady, unit};
}

ServingUnitStartPollResult ServingSchedulerCore::poll_next_unit_start() {
  const std::size_t count = unit_start_queue_.size();
  for (std::size_t scan = 0; scan < count; ++scan) {
    const auto request = unit_start_queue_.front();
    // A verification extent was already funded by the caller at the decode
    // boundary. The independent prefill chunk ceiling only slices prompts.
    const auto limit = std::max(prefill_config_.max_chunk_tokens,
                                active_requests_.at(request).pending_verification_rows);
    auto result = try_start_queued_unit(request, limit);
    if (result.unit_start)
      return result;
  }
  return {waiting_status(), std::nullopt};
}

std::optional<ServingUnitStart>
ServingSchedulerCore::poll_authorized_unit_start() {
  for (const auto request : unit_start_queue_) {
    const auto &job = active_requests_.at(request).current_job;
    if (job)
      return try_start_queued_unit(request, job->token_count).unit_start;
  }
  return std::nullopt;
}

bool ServingSchedulerCore::has_authorized_work() const noexcept {
  return std::ranges::any_of(active_requests_, [](const auto &entry) {
    return entry.second.current_job.has_value();
  });
}

std::optional<std::uint64_t> ServingSchedulerCore::first_authorized_unit(ServingJobId overlap) const {
  // O(requests + authorized successors), coordinator-owned, no allocation.
  // The oldest prompt range need not be the earliest pipeline stage.
  std::optional<std::uint64_t> first;
  const auto observe = [&](const std::optional<ServingJob> &job) {
    if (job && job->job != overlap) {
      const auto unit = job->unit_identity().unit_index;
      if (!first || unit < *first)
        first = unit;
    }
  };
  for (const auto &[_, state] : active_requests_) {
    observe(state.current_job);
    for (const auto &successor : state.prefill_successors)
      observe(successor.job);
    if (first == 0)
      break;
  }
  return first;
}

bool ServingSchedulerCore::has_queued_draft_start() const {
  return std::ranges::any_of(unit_start_queue_, [&](RequestId id) {
    const auto &state = active_requests_.at(id);
    if (const auto &job = state.current_job)
      return job->kind == ServingJobKind::DraftVerification &&
             job->current_layer == 0;
    return state.pending_verification_rows != 0;
  });
}

void ServingSchedulerCore::requeue_unstarted_unit(
    const ServingUnitStart &unit) noexcept {
  const auto found = active_requests_.find(unit.request);
  if (found == active_requests_.end())
    scheduler_invariant_fault();
  auto &state = found->second;
  if (!state.current_job || !same_unit(unit, *state.current_job) ||
      state.current_job->lifecycle != ServingJobLifecycle::AwaitingController ||
      state.current_job->current_layer != 0 || state.current_operation ||
      state.settled_operation || !state.prefill_successors.empty() || state.continuation_paused)
    scheduler_invariant_fault();
  validate_request_ready_membership(unit.request, state);
  if (unit.job_kind == ServingJobKind::DraftVerification)
    state.pending_verification_rows = unit.token_count;
  state.current_job.reset();
  unit_start_queue_.push_back_reserved(unit.request);
}

bool ServingSchedulerCore::try_set_prefill_chunk_limit(
    PrefillChunkPlannerConfig config, ServingJobId admitted_successor) {
  config.validate();
  // A pre-admitted successor may now be the head, but no old head or
  // other unentered job may have its row authority changed here.
  for (const auto &[_, state] : active_requests_) {
    if (!state.current_job)
      continue;
    const auto &job = *state.current_job;
    if (job.job != admitted_successor || job.kind != ServingJobKind::PrefillChunk ||
        job.token_count > config.max_chunk_tokens || !state.prefill_successors.empty())
      return false;
  }
  if (config.max_chunk_tokens != prefill_config_.max_chunk_tokens) {
    retire_gpu_cohort_plan();
    clear_gpu_resident_cohort_rows();
  }
  prefill_config_ = config;
  return true;
}

void ServingSchedulerCore::set_cohort_plan_checks_enabled(bool enabled) noexcept {
  check_cohort_plans.store(enabled, std::memory_order_relaxed);
}

bool ServingSchedulerCore::cohort_plan_checks_enabled() noexcept {
  return check_cohort_plans.load(std::memory_order_relaxed);
}

// Read-only O(N log N + B) formatting for N roles and B output bytes, on the
// coordinator. No native call or GPU wait; stream formatting may allocate.
// Include unselected roles so a missing input and a stale plan are distinct.
void ServingSchedulerCore::append_cohort_plan_diagnostics(std::ostream &out) const {
  out << " gpu_row_plan={enabled=" << gpu_cohort_rows_enabled_
      << " physical_rows=" << gpu_cohort_limits_.max_packed_rows
      << " member_limit=" << gpu_cohort_limits_.max_jobs
      << " gpu_only=" << gpu_cohort_gpu_only_
      << " cpu_return_members=" << gpu_cohort_cpu_returns_.members
      << " cpu_return_rows=" << gpu_cohort_cpu_returns_.rows
      << " minimum_prefill_cohorts="
      << gpu_cohort_limits_.minimum_prefill_cohorts;
  for (const auto request : unit_start_queue_)
    out << " unit_start={request=" << request.value << "}";
  for (const auto &member : gpu_cohort_rows_) {
    out << " member={request=" << member.request.value
        << " role=" << serving_request_phase_name(member.phase)
        << " selected=" << (member.rows != 0) << " quota=" << member.rows
        << " cohort=" << member.cohort;
    const auto found = active_requests_.find(member.request);
    if (found != active_requests_.end())
      out << " live_role=" << serving_request_phase_name(found->second.phase)
          << " continuation_pending="
          << gpu_cohort_continuation_pending(found->second)
          << " compiled_result_pending="
          << (found->second.current_job &&
              found->second.current_job->compiled_decode_result_pending);
    else
      out << " live_role=absent";
    out << "}";
  }
  // Stall diagnostics only, one lookup per pending entrance member.
  for (const auto &cohort : pending_gpu_cohorts_) {
    out << " pending_entrance={plan=" << cohort.entrance.plan
        << " cohort=" << cohort.entrance.cohort
        << " awaiting_prefill=" << cohort.awaiting_prefill;
    for (const auto &member : cohort.members) {
      out << " member={request=" << member.request.value << " epoch=" << member.epoch
          << " kind=" << static_cast<int>(member.kind) << " rows=" << member.rows
          << " begin=" << member.token_begin
          << " latest=" << member.latest_token_begin.value_or(member.token_begin);
      const auto found = active_requests_.find(member.request);
      if (found != active_requests_.end() && found->second.current_job) {
        const auto &job = *found->second.current_job;
        out << " job_plan=" << job.gpu_entrance.plan << " job_cohort=" << job.gpu_entrance.cohort
            << " job_begin=" << job.logical_token_begin << " job_rows=" << job.token_count;
      } else {
        out << " job=absent";
      }
      out << "}";
    }
    out << "}";
  }
  out << "}";
}

void ServingSchedulerCore::check_prefill_entrance_fill(
    const ServingCpuRound &round, const ServingDeviceRoundLimits &limits,
    const ServingOperation &candidate) const {
  const auto unused = limits.max_packed_rows - round.total_packed_rows;
  if (!cohort_plan_checks_enabled() ||
      candidate.job_kind != ServingJobKind::PrefillChunk ||
      candidate.token_count > unused ||
      round.members.size() >= static_cast<std::size_t>(limits.max_jobs) ||
      !is_exact_ready_operation(candidate) ||
      std::ranges::any_of(round.members, [&](const auto &member) {
        return same_operation(member.operation, candidate);
      }))
    return;
  const ProcessFatalContextValue detail[]{
      {"request", candidate.request.value},
      {"candidate_rows", static_cast<std::uint64_t>(candidate.token_count)},
      {"unused_rows", static_cast<std::uint64_t>(unused)},
      {"used_rows", static_cast<std::uint64_t>(round.total_packed_rows)}};
  process_fatal_invariant_with_context("cohort-plan leaves room for a ready prefill", detail);
}

// Compare materialized rows with the same live job that authorized their token
// range. Basic rows cost O(M*log(N)) for M members/N requests; the optional
// alternation scan uses the helper's scope below. Coordinator metadata only,
// with no allocation, native call or wait. Output-only units may use fewer rows.
void ServingSchedulerCore::check_physical_cohort_plan(
    const ServingCpuRound &round, bool previous_entrance_plan,
    std::span<const ServingUnitStart> entrance_window,
    std::span<const RequestId> unavailable_members) const {
  if (!cohort_plan_checks_enabled())
    return;
  const bool embedding = !round.members.empty() &&
                         round.members.front().operation.unit_kind ==
                             ModelExecutionUnitKind::Embedding;
  const auto entrance = embedding
      ? authorized_gpu_entrance(round.members.front().operation) : ServingGpuEntrance{};
  if (embedding) {
    const auto pending = std::ranges::find(pending_gpu_cohorts_, entrance, &PendingGpuCohort::entrance);
    if (pending != pending_gpu_cohorts_.end() && pending->awaiting_prefill)
      process_fatal_invariant("cohort-plan decode entered before its prefill was assigned");
    // A retired plan supplies no current row budget. Already authorized
    // work can drain under its own grant while new plan publication is closed.
    if (pending != pending_gpu_cohorts_.end() &&
        !separate_cpu_kv_cohorts_ &&
        separate_gpu_prefill_entrances_ && gpu_cohort_gpu_only_ &&
        !gpu_plan_cpu_returns_.members && !gpu_plan_cpu_returns_.rows &&
        round.members.front().operation.job_kind != ServingJobKind::PrefillChunk &&
        std::ranges::none_of(round.members, [](const auto &member) {
          return member.operation.job_kind == ServingJobKind::PrefillChunk;
        }) && round.total_packed_rows < static_cast<int>(gpu_plan_rows_) &&
        round.members.size() < gpu_plan_member_limit_) {
      const auto prompts = std::ranges::count_if(active_requests_, [](const auto &entry) {
        const auto &state = entry.second;
        return gpu_cohort_role_active(state) && !state.blocked_on_kv_capacity &&
            state.phase == ServingRequestPhase::Prefilling;
      });
      if (prompts >= 2) {
        const auto &state = active_requests_.at(round.members.front().operation.request);
        const auto *job = state.find_job(round.members.front().operation.job);
        const ProcessFatalContextValue detail[]{
            {"request", round.members.front().operation.request.value},
            {"job", round.members.front().operation.job.value},
            {"entrance_plan", entrance.plan}, {"entrance_cohort", entrance.cohort},
            {"current_plan", gpu_cohort_plan_.generation},
            {"pending_found", pending != pending_gpu_cohorts_.end()},
            {"pending_members", pending != pending_gpu_cohorts_.end() ? pending->members.size() : 0},
            {"entered", job && job->gpu_entrance_entered},
            {"active_prefills", static_cast<std::uint64_t>(prompts)},
            {"rows", static_cast<std::uint64_t>(round.total_packed_rows)},
            {"plan_rows", gpu_plan_rows_}};
        process_fatal_invariant_with_context(
            "cohort-plan decode omitted its required prefill at handoff", detail);
      }
    }
  }
  if (embedding && round.members.size() > 1 &&
      (separate_gpu_prefill_entrances_ || entrance || previous_entrance_plan ||
       gpu_cohort_rows_enabled_ || gpu_cohort_plan_.generation)) {
    const auto prefill = std::ranges::find_if(round.members, [](const auto &member) {
      return member.operation.job_kind == ServingJobKind::PrefillChunk;
    });
    const auto planned = pending_gpu_cohort_members(entrance);
    const bool mixed = !planned.empty() &&
        planned.front().kind != ServingJobKind::PrefillChunk &&
        planned.back().kind == ServingJobKind::PrefillChunk;
    if (prefill != round.members.end() && (!mixed ||
        std::any_of(std::next(prefill), round.members.end(), [](const auto &member) {
          return member.operation.job_kind == ServingJobKind::PrefillChunk;
        }))) {
      const ProcessFatalContextValue detail[]{
          {"request", prefill->operation.request.value},
          {"first_request", round.members.front().operation.request.value},
          {"members", round.members.size()},
          {"plan", gpu_cohort_plan_.generation},
          {"entrance_plan", entrance.plan},
          {"entrance_cohort", entrance.cohort}};
      process_fatal_invariant_with_context(
          "cohort-plan unauthorized mixed prefill entrance", detail);
    }
  }
  if (embedding && (separate_gpu_prefill_entrances_ || gpu_cohort_plan_.generation ||
      (gpu_cohort_rows_enabled_ && gpu_cohort_has_distinct_entrances_))) {
    const ServingOperation *repeated = nullptr;
    for (const auto &member : round.members) {
      const auto &operation = member.operation;
      if (operation.job_kind == ServingJobKind::PrefillChunk &&
          was_in_previous_entrance(operation.request, operation.request_epoch)) {
        repeated = &operation;
        break;
      }
    }
    if (repeated) {
      if (const auto *alternative = ready_independent_prefill_entrance(
              authorized_gpu_entrance(*repeated), entrance_window, unavailable_members,
              round.members)) {
        const auto other_entrance = authorized_gpu_entrance(*alternative);
        const ProcessFatalContextValue detail[]{
            {"request", repeated->request.value}, {"job", repeated->job.value},
            {"selected_plan", entrance.plan}, {"selected_cohort", entrance.cohort},
            {"available_request", alternative->request.value},
            {"available_job", alternative->job.value},
            {"available_plan", other_entrance.plan},
            {"available_cohort", other_entrance.cohort},
            {"current_plan", gpu_cohort_plan_.generation},
            {"entrance_window_members", entrance_window.size()},
            {"unavailable_members", unavailable_members.size()},
            {"selected_members", round.members.size()},
            {"first_request", round.members.front().operation.request.value},
            {"alternative_selected", std::ranges::any_of(round.members,
                [&](const auto &member) {
                  return member.operation.request == alternative->request &&
                         member.operation.job == alternative->job;
                })}};
        process_fatal_invariant_with_context(
            "cohort-plan repeats prefill with an independently ready entrance", detail);
      }
    }
  }
  if (!previous_entrance_plan && embedding && !entrance &&
      gpu_resident_mixed_single_cohort_plan() &&
      std::ranges::all_of(round.members, [&](const auto &member) {
        return member.operation.token_count <= gpu_cohort_rows_for(member.operation.request);
      })) {
    const auto expected = unassigned_gpu_cohort_member_count();
    if (round.members.size() != expected) {
      const ProcessFatalContextValue detail[]{
          {"request", round.members.front().operation.request.value},
          {"planned_members", expected},
          {"actual_members", round.members.size()},
          {"actual_rows", static_cast<std::uint64_t>(round.total_packed_rows)}};
      process_fatal_invariant_with_context("cohort-plan GPU entrance split from unchanged plan", detail);
    }
  }
  int row_end = 0;
  for (const auto &member : round.members) {
    const auto &operation = member.operation;
    const auto found = active_requests_.find(operation.request);
    const ServingJob *job = nullptr;
    if (found != active_requests_.end()) {
      job = found->second.find_job(operation.job);
    }
    const bool output_only =
        operation.unit_sequence == ServingUnitSequenceKind::CanonicalModel &&
        operation.unit_identity.unit_index >
            static_cast<std::uint64_t>(operation.model_layer_count);
    if (!job || job->request_epoch != operation.request_epoch ||
        job->kind != operation.job_kind ||
        job->logical_token_begin != operation.logical_token_begin ||
        job->token_count != operation.token_count ||
        (!output_only && member.packed_row_count != job->token_count) ||
        member.packed_row_begin != row_end) {
      const ProcessFatalContextValue detail[]{
          {"request", operation.request.value}, {"job", operation.job.value},
          {"unit", operation.unit_identity.unit_index},
          {"expected_rows", static_cast<std::uint64_t>(job ? job->token_count : 0)},
          {"actual_rows", static_cast<std::uint64_t>(member.packed_row_count)},
          {"expected_row_begin", static_cast<std::uint64_t>(row_end)},
          {"actual_row_begin", static_cast<std::uint64_t>(member.packed_row_begin)}};
      process_fatal_invariant_with_context("cohort-plan physical member mismatch", detail);
    }
    if (embedding && job->gpu_entrance != entrance) {
      const ProcessFatalContextValue detail[]{
          {"request", operation.request.value}, {"job", operation.job.value},
          {"authorized_plan", job->gpu_entrance.plan},
          {"authorized_cohort", job->gpu_entrance.cohort},
          {"selected_plan", entrance.plan}, {"selected_cohort", entrance.cohort}};
      process_fatal_invariant_with_context("cohort-plan mixed different authorized entrances", detail);
    }
    row_end = checked_token_add(row_end, member.packed_row_count);
  }
  if (row_end != round.total_packed_rows) {
    const ProcessFatalContextValue detail[]{
        {"expected_rows", static_cast<std::uint64_t>(row_end)},
        {"actual_rows", static_cast<std::uint64_t>(round.total_packed_rows)}};
    process_fatal_invariant_with_context("cohort-plan physical total mismatch", detail);
  }
}

// A selected entrance must remain represented while its semantic controller
// runs. Check inventory coverage, not a second version of the allocator.
// O(N*(F+W+A)) for requests, fixed/frozen starts and current row entries.
void ServingSchedulerCore::check_collected_entrance_rows(
    const ServingDeviceRoundLimits &limits,
    std::span<const ServingUnitStart> fixed_starts,
    std::span<const ServingUnitStart> frozen_window, bool for_successors) const {
  if (!cohort_plan_checks_enabled())
    return;
  for (const auto &[request, state] : active_requests_) {
    if (!state.current_job || state.current_job->current_layer != 0 ||
        state.current_job->lifecycle != ServingJobLifecycle::AwaitingController ||
        state.continuation_paused || state.blocked_on_kv_capacity ||
        (for_successors && (!state.prefill_successors.empty() ||
            prefill_successor_candidate(state, limits.max_packed_rows))))
      continue;
    const auto &job = *state.current_job;
    if (job.token_count > limits.max_packed_rows)
      continue;
    if (!frozen_window.empty() &&
        std::none_of(frozen_window.begin(), frozen_window.end(),
                     [&](const auto &unit) {
                       return unit.request == request && unit.job == job.job;
                     }))
      continue;
    const auto fixed = std::count_if(fixed_starts.begin(), fixed_starts.end(),
        [&](const auto &unit) {
          return unit.request == request && unit.job == job.job &&
                 unit.token_count == job.token_count;
        });
    const auto collected = std::count_if(unit_start_allocation_scratch_.begin(),
        unit_start_allocation_scratch_.end(), [&](const auto &entry) {
          return entry.request() == request && entry.rows() == job.token_count;
        });
    if (fixed + collected != 1) {
      const ProcessFatalContextValue detail[]{
          {"request", request.value}, {"job", job.job.value},
          {"expected_rows", static_cast<std::uint64_t>(job.token_count)},
          {"fixed_matches", static_cast<std::uint64_t>(fixed)},
          {"collected_matches", static_cast<std::uint64_t>(collected)}};
      process_fatal_invariant_with_context("cohort-plan missing or duplicated entrance", detail);
    }
  }
}

// Begin a coordinator snapshot: O(L) existing counters, no allocation.
void ServingCpuReturnRowBudget::clear() noexcept {
  std::fill(ready_requests_by_layer_.begin(), ready_requests_by_layer_.end(), 0);
  maximum_ = 0;
}

// Add one request's ready layers, deduplicating its K chunk owners in O(K^2).
// No provider query or wait; the serving caller has at most two live chunks.
void ServingCpuReturnRowBudget::observe_ready_request(
    std::span<const std::size_t> layers) noexcept {
  for (std::size_t i = 0; i < layers.size(); ++i) {
    if (layers[i] >= ready_requests_by_layer_.size())
      process_fatal_invariant("CPU return row budget layer out of range");
    if (std::find(layers.begin(), layers.begin() + i, layers[i]) !=
        layers.begin() + i)
      continue;
    maximum_ = std::max(maximum_, ++ready_requests_by_layer_[layers[i]]);
  }
}

// An already selected ordinary decode has a known following position.
// A verification's next input position is known only after target acceptance.
static bool decode_has_selected_predecessor(const ServingRequestState &state) noexcept {
  const auto &job = state.current_job;
  return job && (job->gpu_entrance || job->gpu_entrance_entered || job->current_layer ||
                 job->lifecycle == ServingJobLifecycle::OperationRunning);
}

static std::optional<ServingPlannedCohortMember>
next_planned_decode(const ServingRequestState &state) {
  const auto &job = state.current_job;
  const bool selected = decode_has_selected_predecessor(state);
  if (selected && job->kind == ServingJobKind::DraftVerification)
    return std::nullopt;
  const int begin = selected ? job->logical_token_end() : state.committed_kv_tokens;
  const int rows = job && !selected ? job->token_count
                                    : std::max(1, state.pending_verification_rows);
  const int end = checked_token_add(state.prefill.committed_prompt_tokens,
                                    state.spec.max_new_tokens);
  if (rows > end - begin)
    return std::nullopt;
  return ServingPlannedCohortMember{
      state.spec.request, state.request_epoch,
      rows == 1 ? ServingJobKind::DecodeStep : ServingJobKind::DraftVerification,
      begin, rows};
}

static bool decode_entrance_awaits_input(const ServingRequestState &state) noexcept {
  return decode_has_selected_predecessor(state) || gpu_cohort_continuation_pending(state);
}

static std::optional<ServingPlannedCohortMember>
ready_decode_entrance(const ServingRequestState &state, int row_budget,
    const ServingSchedulerCore::DecodeVerificationRows &preferred_rows) {
  if (row_budget <= 0 || decode_entrance_awaits_input(state))
    return {};
  auto member = next_planned_decode(state);
  if (!member)
    return {};
  if (state.current_job)
    return member->rows <= row_budget ? member : std::nullopt;
  const int limit = checked_token_add(state.prefill.committed_prompt_tokens,
                                      state.spec.max_new_tokens);
  const int rows = preferred_rows &&
      state.spec.completion_control == ServingCompletionControl::ExternallyFinalized
      ? preferred_rows(state.spec.request) : member->rows;
  member->rows = std::min({rows, row_budget, limit - member->token_begin});
  member->kind = member->rows == 1 ? ServingJobKind::DecodeStep : ServingJobKind::DraftVerification;
  return member;
}

struct DecodeEntranceCandidate {
  ServingPlannedCohortMember member;
  int minimum_rows;
  std::uint64_t last_entrance;
};

static auto decode_entrance_priority(const DecodeEntranceCandidate &candidate) noexcept {
  return std::tuple(candidate.last_entrance, candidate.member.request);
}

static std::size_t fit_decode_entrance_count(
    std::span<const DecodeEntranceCandidate> candidates,
    std::size_t target, int available_rows) {
  target = std::min(target, candidates.size());
  if (!target || std::ranges::all_of(candidates, [=](const auto &candidate) {
        return static_cast<std::size_t>(candidate.minimum_rows) <=
            static_cast<std::size_t>(available_rows) / target;
      }))
    return target;
  std::vector<int> minimum_rows;
  minimum_rows.reserve(candidates.size());
  for (const auto &candidate : candidates)
    minimum_rows.push_back(candidate.minimum_rows);
  std::ranges::sort(minimum_rows);
  std::size_t count = 0;
  for (const auto rows : minimum_rows) {
    if (count == target || rows > available_rows)
      break;
    available_rows -= rows;
    ++count;
  }
  return count;
}

static std::vector<ServingPlannedCohortMember> select_decode_entrance(
    std::vector<DecodeEntranceCandidate> &candidates,
    std::size_t target, int available_rows) {
  const auto row_budget = available_rows;
  target = fit_decode_entrance_count(candidates, target, available_rows);
  std::ranges::sort(candidates, [&](const auto &left, const auto &right) {
    return decode_entrance_priority(left) <
        decode_entrance_priority(right);
  });
  if (!target)
    return {};
  const auto widest = std::ranges::max(candidates, {},
      &DecodeEntranceCandidate::minimum_rows).minimum_rows;
  std::vector<std::size_t> by_minimum_rows;
  if (static_cast<std::size_t>(available_rows) / target <
      static_cast<std::size_t>(widest)) {
    by_minimum_rows.resize(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i)
      by_minimum_rows[i] = i;
    std::ranges::sort(by_minimum_rows, {}, [&](std::size_t index) {
      return candidates[index].minimum_rows;
    });
  }
  std::vector<const DecodeEntranceCandidate *> chosen;
  chosen.reserve(target);
  for (std::size_t i = 0; i < candidates.size() && chosen.size() < target; ++i) {
    const auto &candidate = candidates[i];
    const int remaining = available_rows - candidate.minimum_rows;
    if (remaining < 0)
      continue;
    auto need = target - chosen.size() - 1;
    if (need && !by_minimum_rows.empty() && static_cast<std::size_t>(widest) >
                    static_cast<std::size_t>(remaining) / need) {
      int spare = remaining;
      for (const auto index : by_minimum_rows) {
        if (index <= i)
          continue;
        const int rows = candidates[index].minimum_rows;
        if (rows > spare)
          break;
        spare -= rows;
        if (--need == 0)
          break;
      }
      if (need)
        continue;
    }
    chosen.push_back(&candidate);
    available_rows = remaining;
  }
  if (chosen.size() != target)
    process_fatal_invariant("cohort-plan lost a funded decode member during selection");
  std::ranges::sort(chosen, std::less<>{}, [](const auto *candidate) {
    return candidate->member.request;
  });
  std::vector<ServingPlannedCohortMember> members;
  std::vector<std::size_t> mutable_indices;
  std::vector<std::size_t> mutable_rows;
  members.reserve(chosen.size());
  int fixed_rows = 0;
  for (const auto *candidate : chosen) {
    if (candidate->minimum_rows == candidate->member.rows)
      fixed_rows += candidate->member.rows;
    else {
      mutable_indices.push_back(members.size());
      mutable_rows.push_back(candidate->member.rows);
    }
    members.push_back(candidate->member);
  }
  if (!fit_draft_verification_rows(mutable_rows, row_budget - fixed_rows))
    process_fatal_invariant("cohort-plan funded decode rows do not fit");
  for (std::size_t i = 0; i < mutable_rows.size(); ++i) {
    auto &member = members[mutable_indices[i]];
    member.rows = static_cast<int>(mutable_rows[i]);
    member.kind = member.rows == 1 ? ServingJobKind::DecodeStep : ServingJobKind::DraftVerification;
  }
  return members;
}

// Select one bounded entrance at a time. A decode-only window may use the
// capacity of every GPU stage, rather than stopping at one cohort's budget.
static std::vector<std::vector<ServingPlannedCohortMember>>
select_decode_device_groups(std::vector<DecodeEntranceCandidate> candidates,
                            std::size_t gpu_stages, std::size_t member_budget,
                            int row_budget) {
  std::vector<std::vector<ServingPlannedCohortMember>> groups;
  if (!gpu_stages || !member_budget || row_budget <= 0)
    return groups;
  groups.reserve(std::min(gpu_stages, candidates.size()));
  for (std::size_t index = 0; index < gpu_stages && !candidates.empty(); ++index) {
    const auto remaining = gpu_stages - index;
    const auto target = std::min(member_budget,
        (candidates.size() + remaining - 1) / remaining);
    auto selected = select_decode_entrance(candidates, target, row_budget);
    if (selected.empty())
      break;
    for (const auto &member : selected)
      std::erase_if(candidates, [&](const auto &candidate) {
        return candidate.member.request == member.request;
      });
    groups.push_back(std::move(selected));
  }
  return groups;
}

// A CPU-backed history has the existing head and one successor. Charge
// ranges already authorized before the new window's first candidate.
static std::size_t available_prefill_chunk_places(
    const ServingRequestState &state, std::span<const RequestId> cpu_kv_requests) {
  if (!std::binary_search(cpu_kv_requests.begin(), cpu_kv_requests.end(), state.spec.request))
    return std::numeric_limits<std::size_t>::max();
  const auto live = std::size_t(state.current_job.has_value()) + state.prefill_successors.size();
  return live < serving_cpu_kv_prefill_chunk_limit ? serving_cpu_kv_prefill_chunk_limit - live : 0;
}

// A retired entrance leaves an authorized embedding range intact. Reuse
// that range before considering a successor. Coordinator-owned metadata only.
static const ServingJob *unbound_prefill_entrance(const ServingRequestState &state) {
  const auto *job = state.tail_job();
  return job && job->kind == ServingJobKind::PrefillChunk &&
      !job->gpu_entrance && !job->gpu_entrance_entered && job->current_layer == 0
      ? job : nullptr;
}

// Project the coordinator's ordinary row allocations for Status. The counts
// are the allocated rows. A final prefill chunk may use fewer of its rows.
ServingGpuCohortPlan ServingSchedulerCore::observe_gpu_cohort_row_plan() const {
  if (!gpu_cohort_rows_enabled_)
    return {};
  ServingGpuCohortPlan observation;
  for (const auto &member : gpu_cohort_rows_) {
    if (!member.rows)
      continue;
    const auto found = active_requests_.find(member.request);
    if (found == active_requests_.end() || found->second.phase != member.phase)
      return {};
    const auto &state = found->second;
    const bool decode = member.phase == ServingRequestPhase::Decoding;
    if (observation.groups.size() <= member.cohort)
      observation.groups.resize(member.cohort + 1);
    const auto next = decode ? next_planned_decode(state) : std::nullopt;
    const auto kind = !decode ? ServingJobKind::PrefillChunk
                    : member.rows == 1 ? ServingJobKind::DecodeStep
                                       : ServingJobKind::DraftVerification;
    observation.groups[member.cohort].push_back(
        {member.request, state.request_epoch, kind,
         next ? next->token_begin
              : decode ? state.committed_kv_tokens : state.prefill.committed_prompt_tokens,
         member.rows});
  }
  if (!observation.groups.empty())
    observation.generation = gpu_cohort_plan_generation_;
  return observation;
}

std::optional<int> ServingSchedulerCore::frozen_decode_rows(
    RequestId request) const noexcept {
  const auto found = active_requests_.find(request);
  if (found == active_requests_.end() ||
      found->second.phase != ServingRequestPhase::Decoding)
    return std::nullopt;
  const auto planned = planned_gpu_start(request, found->second.committed_kv_tokens);
  return planned ? std::optional(planned->member->rows) : std::nullopt;
}

bool ServingSchedulerCore::next_decode_entrance_is_frozen(
    RequestId request) const noexcept {
  return frozen_decode_rows(request).has_value();
}

static int exact_decode_rows(const ServingRequestState &state) noexcept {
  if (state.phase != ServingRequestPhase::Decoding)
    return 0;
  return state.current_job ? state.current_job->token_count
                           : std::max(1, state.pending_verification_rows);
}

std::size_t ServingSchedulerCore::additional_verification_rows() const noexcept {
  std::size_t result = 0;
  for (const auto &[request, state] : active_requests_) {
    auto rows = exact_decode_rows(state);
    // Separate waves reuse scratch. Retain the largest pending extent for
    // this request rather than summing both turns or forgetting wave two.
    for (const auto &cohort : pending_gpu_cohorts_)
      for (const auto &member : cohort.members)
        if (member.request == request && member.kind != ServingJobKind::PrefillChunk)
          rows = std::max(rows, member.rows);
    result = checked_add(result, static_cast<std::size_t>(std::max(0, rows - 1)));
  }
  return result;
}

std::size_t ServingSchedulerCore::widest_verification_job() const noexcept {
  std::size_t rows = 0;
  for (const auto &[_, state] : active_requests_) {
    const auto width = exact_decode_rows(state);
    if (width > 1)
      rows = std::max(rows, static_cast<std::size_t>(width));
  }
  return rows;
}

// Only uncreated entrances participate in this decision. A live job or a
// published finite-window member retains its exact range through all layers.
// Requests exceeding the physical member/row ceiling still use the ordinary
// multiple-cohort packing; no draft receives space by deferring a peer.
void ServingSchedulerCore::plan_pending_verification_rows(std::size_t budget,
                                                           std::size_t members) {
  if (!budget || !members)
    return; // No GPU input can be selected alongside the ready CPU returns.
  std::vector<ServingRequestState *> pending;
  std::vector<std::size_t> rows;
  for (auto &[id, state] : active_requests_) {
    if (state.phase != ServingRequestPhase::Decoding ||
        state.continuation_paused || state.blocked_on_kv_capacity ||
        state.current_job || next_decode_entrance_is_frozen(id))
      continue;
    pending.push_back(&state);
    rows.push_back(std::max(1, state.pending_verification_rows));
  }
  // Respect the ordinary mandatory member/row grouping. Each physical
  // cohort reuses the same scratch, so separate future groups must not
  // consume each other's row reserve.
  const auto group_size = std::min(budget, members);
  for (std::size_t first = 0; first < rows.size(); first += group_size) {
    const auto group = std::span(rows).subspan(first,
        std::min(group_size, rows.size() - first));
    if (!fit_draft_verification_rows(group, budget))
      process_fatal_invariant("verification mandatory row arithmetic");
  }
  for (std::size_t i = 0; i < pending.size(); ++i)
    pending[i]->pending_verification_rows = rows[i] > 1
        ? static_cast<int>(rows[i]) : 0;
}

static bool decode_cohort_has_prefill(std::span<const ServingPlannedCohortMember> group) {
  return !group.empty() &&
         group.front().kind != ServingJobKind::PrefillChunk &&
         group.back().kind == ServingJobKind::PrefillChunk;
}

bool ServingSchedulerCore::has_active_decode(RequestId id) const noexcept {
  const auto found = active_requests_.find(id);
  return found != active_requests_.end() && gpu_cohort_role_active(found->second) &&
         found->second.phase == ServingRequestPhase::Decoding;
}

// Coordinator metadata only. Build a complete finite window before publishing
// any ranges. Existing jobs provide the exact frontier for later prefill and
// are never resized to fit a new window.
void ServingSchedulerCore::prepare_gpu_cohort_plan(
    const ServingDeviceRoundLimits &limits, std::size_t gpu_stages,
    ServingExternalRowReservation cpu_returns, std::span<const RequestId> cpu_kv_requests,
    std::optional<std::size_t> verification_row_budget,
    const DecodeVerificationRows &preferred_verification_rows,
    std::span<const RequestId> placement_waiting_requests) {
  gpu_plan_member_limit_ = static_cast<std::size_t>(limits.max_jobs);
  const auto cpu_kv = [&](RequestId request) {
    return separate_cpu_kv_cohorts_ &&
        std::binary_search(cpu_kv_requests.begin(), cpu_kv_requests.end(), request);
  };
  if (gpu_cohort_plan_.generation) {
    // A stop, backpressure or an exclusive placement owner can remove
    // an input from the pending entrance. Release the unentered bindings.
    // Physical cohorts that entered keep their exact membership.
    bool entrance_unavailable = false;
    for (const auto &cohort : pending_gpu_cohorts_) {
      if (separate_cpu_kv_cohorts_ && std::ranges::any_of(cohort.members, [&](const auto &member) {
            return member.cpu_kv != cpu_kv(member.request);
          })) {
        entrance_unavailable = true;
        break;
      }
      if (cohort.members.front().kind == ServingJobKind::PrefillChunk)
        continue;
      if (!separate_cpu_kv_cohorts_ && decode_cohort_has_prefill(cohort.members) &&
          (!gpu_cohort_gpu_only_ || !cpu_kv_requests.empty() ||
           cpu_returns.members || cpu_returns.rows)) {
        entrance_unavailable = true;
        break;
      }
      for (const auto &member : cohort.members) {
        const auto state = active_requests_.find(member.request);
        const bool prefill = member.kind == ServingJobKind::PrefillChunk;
        entrance_unavailable |= state == active_requests_.end() ||
            state->second.request_epoch != member.epoch ||
            state->second.phase != (prefill ? ServingRequestPhase::Prefilling
                                            : ServingRequestPhase::Decoding) ||
            state->second.continuation_paused || state->second.blocked_on_kv_capacity ||
            std::binary_search(placement_waiting_requests.begin(),
                               placement_waiting_requests.end(), member.request) ||
            (!prefill && state->second.generated_tokens == state->second.spec.max_new_tokens);
      }
    }
    if (gpu_plan_rows_ != static_cast<std::size_t>(limits.max_packed_rows) ||
        pending_gpu_cohorts_.empty() || entrance_unavailable)
      retire_gpu_cohort_plan();
  }
  const auto rows = static_cast<std::size_t>(limits.max_packed_rows);
  const auto members = static_cast<std::size_t>(limits.max_jobs);
  // CPU attention results share the CPU decode entrance when one exists.
  // Its input can still be in flight. Use active roles, not ready jobs.
  const bool cpu_decode = separate_cpu_kv_cohorts_ &&
      std::ranges::any_of(cpu_kv_requests, [&](RequestId id) { return has_active_decode(id); });
  const auto gpu_returns = cpu_decode ? ServingExternalRowReservation{} : cpu_returns;
  const auto member_budget = [&](bool cpu) {
    const auto reserved = cpu ? cpu_returns : gpu_returns;
    return members - std::min(members, reserved.members);
  };
  const auto row_budget = [&](bool cpu) {
    if (!member_budget(cpu))
      return 0;
    const auto reserved = cpu ? cpu_returns : gpu_returns;
    const auto available = std::min(rows, verification_row_budget.value_or(rows));
    if (!separate_cpu_kv_cohorts_)
      return static_cast<int>(std::min(available, rows - std::min(rows, reserved.rows)));
    return static_cast<int>(available - std::min(available, reserved.rows));
  };
  const auto decode_members = member_budget(false);
  std::vector<PrefillCohortSource> prefills;
  std::vector<DecodeEntranceCandidate> decodes;
  const bool decode_pending = !separate_cpu_kv_cohorts_ && has_unentered_gpu_decode_cohort();
  std::array<bool, 2> entrance_pending{};
  std::array<bool, 2> decode_input_pending{};
  if (separate_cpu_kv_cohorts_)
    for (const auto &cohort : pending_gpu_cohorts_)
      if (cohort.members.front().kind != ServingJobKind::PrefillChunk)
        entrance_pending[cohort.members.front().cpu_kv] = true;
  std::size_t active_prefills = 0;
  for (const auto &[id, state] : active_requests_) {
    if (!gpu_cohort_role_active(state) || state.blocked_on_kv_capacity ||
        state.spec.unit_sequence != ServingUnitSequenceKind::CanonicalModel)
      continue;
    if (state.phase == ServingRequestPhase::Prefilling) {
      if (!cpu_kv(id))
        ++active_prefills;
      auto progress = state.prefill;
      const auto *tail = state.tail_job();
      // A local CPU attention return can hold the only device's prompt
      // entrance. Its successor cannot be a dependency of ready GPU decode.
      if (gpu_stages == 1 && tail &&
          std::binary_search(cpu_kv_requests.begin(), cpu_kv_requests.end(), id))
        continue;
      const auto *unbound = unbound_prefill_entrance(state);
      if (tail)
        progress.committed_prompt_tokens = unbound
            ? unbound->logical_token_begin : tail->logical_token_end();
      const auto places = available_prefill_chunk_places(state, cpu_kv_requests);
      if (places && !progress.complete() && !planned_gpu_start(id, progress.committed_prompt_tokens))
        prefills.push_back({std::move(progress), tail != nullptr && !unbound, places,
                            was_in_previous_entrance(id, state.request_epoch)});
    } else if (!std::binary_search(placement_waiting_requests.begin(),
                                   placement_waiting_requests.end(), id)) {
      const bool cpu = cpu_kv(id);
      decode_input_pending[cpu] |= decode_entrance_awaits_input(state);
      if (!decode_pending && !entrance_pending[cpu])
        if (auto entrance = ready_decode_entrance(state, row_budget(cpu), preferred_verification_rows)) {
          entrance->cpu_kv = cpu;
          decodes.push_back({*entrance, state.current_job ? entrance->rows : 1,
                             state.last_decode_entrance});
        }
    }
  }
  // An eligible predecessor owns its next input until settlement. Block
  // unplanned singleton starts, but publish other residency classes and
  // independent prompts immediately. Existing grants keep their membership.
  // A still-running decode cannot hold an otherwise ready decode-only group.
  // Mixed cohorts may wait for the predecessor so that their decode rows are
  // grouped before prompt rows are committed.
  const bool hold_for_mixed_decode = active_prefills >= 2;
  gpu_decode_inputs_pending_ = hold_for_mixed_decode &&
      (decode_input_pending[0] || decode_input_pending[1]);
  const auto carried = pending_gpu_cohorts_.size();
  ServingGpuCohortPlan next;
  if (hold_for_mixed_decode)
    std::erase_if(decodes, [&](const auto &candidate) {
      return decode_input_pending[candidate.member.cpu_kv];
    });
  if (!decodes.empty()) {
    const bool cpu = std::ranges::min_element(decodes, {}, [&](const auto &candidate) {
      return decode_entrance_priority(candidate);
    })->member.cpu_kv;
    if (separate_cpu_kv_cohorts_)
      std::erase_if(decodes, [&](const auto &candidate) {
        return candidate.member.cpu_kv != cpu;
      });
    // An opt-in decode-only policy pipelines independent requests across
    // physical GPUs. Keep every request's complete draft rows together.
    const bool spread = spread_decode_only_cohorts_ && gpu_decode_only_ &&
        gpu_cohort_gpu_only_ &&
        !cpu && !carried && gpu_stages > 1;
    if (spread) {
      next.groups = select_decode_device_groups(std::move(decodes), gpu_stages,
          member_budget(false), row_budget(false));
    } else {
      auto selected = select_decode_entrance(decodes, member_budget(cpu), row_budget(cpu));
      if (!selected.empty())
        next.groups.push_back(std::move(selected));
    }
  }
  const auto prefill_limit = std::min(limits.max_packed_rows, prefill_config_.max_chunk_tokens);
  std::optional<PrefillChunk> mixed;
  const auto prefill_member = [&](const PrefillChunk &chunk) {
    return ServingPlannedCohortMember{chunk.request,
        active_requests_.at(chunk.request).request_epoch,
        ServingJobKind::PrefillChunk, chunk.logical_token_begin, chunk.token_count,
        {}, cpu_kv(chunk.request)};
  };
  const bool permits_mixed = separate_cpu_kv_cohorts_
      ? !next.groups.empty() && !next.groups.front().front().cpu_kv
      : gpu_cohort_gpu_only_ && cpu_kv_requests.empty() &&
          !cpu_returns.members && !cpu_returns.rows;
  const auto mixed_member_limit = separate_cpu_kv_cohorts_ ? decode_members : members;
  if (separate_gpu_prefill_entrances_ && permits_mixed &&
      active_prefills >= 2 && !next.groups.empty() &&
      next.groups.front().size() < mixed_member_limit) {
    auto &group = next.groups.front();
    int remaining = limits.max_packed_rows - (separate_cpu_kv_cohorts_
        ? static_cast<int>(std::min(rows, gpu_returns.rows)) : 0);
    for (const auto &member : group)
      remaining -= member.rows;
    const int fill_limit = std::min(remaining, prefill_limit);
    bool mixed_repeats = false;
    if (fill_limit > 0) {
      for (const auto &source : prefills) {
        const auto request = source.progress.request;
        if (cpu_kv(request) || source.progress.image_rows_at_frontier() > fill_limit ||
            std::binary_search(placement_waiting_requests.begin(),
                               placement_waiting_requests.end(), request) ||
            (source.follows_active_chunk &&
             (!prefill_successor_is_eligible(active_requests_.at(request)) ||
              !active_requests_.at(request).tail_job()->gpu_entrance_entered)))
          continue;
        const auto *unbound = unbound_prefill_entrance(active_requests_.at(request));
        if (unbound && unbound->token_count > fill_limit)
          continue;
        auto candidate = plan_next_prefill_chunk(
            source.progress, {unbound ? unbound->token_count : fill_limit});
        if (candidate && (!mixed || candidate->token_count > mixed->token_count ||
            (candidate->token_count == mixed->token_count && mixed_repeats &&
             !source.in_previous_entrance))) {
          mixed = std::move(candidate);
          mixed_repeats = source.in_previous_entrance;
        }
        if (mixed && mixed->token_count == fill_limit && !mixed_repeats)
          break;
      }
    }
    if (mixed)
      group.push_back(prefill_member(*mixed));
  }
  for (const auto &source : prefills) {
    const auto &progress = source.progress;
    if ((mixed && progress.request == mixed->request) ||
        progress.image_rows_at_frontier() > prefill_limit)
      continue;
    const auto *unbound = unbound_prefill_entrance(active_requests_.at(progress.request));
    if (unbound && unbound->token_count > prefill_limit)
      continue;
    const auto chunk = plan_next_prefill_chunk(
        progress, {unbound ? unbound->token_count : prefill_limit});
    if (chunk)
      next.groups.push_back({prefill_member(*chunk)});
  }
  if (next.groups.empty()) {
    complete_pending_decode_prefill(limits, placement_waiting_requests, cpu_kv_requests, gpu_returns);
    return;
  }
  // Group zero is the head of this publication. The inputs and grants are
  // still coordinator-owned and can be checked together before any start.
  next.generation = checked_add(gpu_cohort_plan_generation_, std::uint64_t{1});
  const bool cpu_head = next.groups.front().front().cpu_kv;
  check_gpu_cohort_plan_publication(next, limits, gpu_stages, cpu_kv_requests,
      preferred_verification_rows, carried, row_budget(cpu_head), member_budget(cpu_head),
      placement_waiting_requests, cpu_returns);
  ServingGpuCohortPlan observation{next.generation, {}, carried};
  observation.groups.reserve(carried + next.groups.size());
  for (const auto &cohort : pending_gpu_cohorts_)
    observation.groups.push_back(cohort.members);
  for (const auto &group : next.groups)
    observation.groups.push_back(group);
  pending_gpu_cohorts_.reserve(observation.groups.size());
  for (const auto &group : next.groups) {
    if (group.front().kind == ServingJobKind::PrefillChunk)
      break;
    for (const auto &member : group) {
      auto &state = active_requests_.at(member.request);
      if (member.kind != ServingJobKind::PrefillChunk && !state.current_job)
        state.pending_verification_rows = member.rows > 1 ? member.rows : 0;
    }
  }
  gpu_cohort_plan_generation_ = next.generation;
  gpu_plan_rows_ = static_cast<std::size_t>(limits.max_packed_rows);
  gpu_plan_cpu_returns_ = cpu_returns;
  gpu_cohort_plan_ = std::move(observation);
  for (std::size_t index = 0; index < next.groups.size(); ++index) {
    const auto &cohort = pending_gpu_cohorts_.emplace_back(
        PendingGpuCohort{{next.generation, index}, std::move(next.groups[index])});
    const auto &group = cohort.members;
    for (const auto &member : group) {
      auto &state = active_requests_.at(member.request);
      ServingJob *job = nullptr;
      if (member.kind == ServingJobKind::PrefillChunk) {
        if (const auto *unbound = unbound_prefill_entrance(state))
          job = state.find_job(unbound->job);
      } else if (state.current_job) {
        job = &*state.current_job;
      }
      if (job && !job->gpu_entrance && job->logical_token_begin == member.token_begin &&
          job->token_count == member.rows && job->kind == member.kind)
        job->gpu_entrance = cohort.entrance;
    }
  }
  complete_pending_decode_prefill(limits, placement_waiting_requests, cpu_kv_requests, gpu_returns);
}

// O(M log N) coordinator metadata for M selected members and N requests.
// Read the exact published prefix, without acquiring a resource or waiting.
int ServingSchedulerCore::confirmed_decode_prefix_spare_rows(
    const PendingGpuCohort &cohort, int row_limit, std::size_t member_limit) const {
  if (cohort.members.empty() || cohort.members.front().kind == ServingJobKind::PrefillChunk ||
      decode_cohort_has_prefill(cohort.members) || cohort.members.size() >= member_limit)
    return 0;
  int remaining = row_limit;
  for (const auto &member : cohort.members) {
    const auto &state = active_requests_.at(member.request);
    remaining -= member.rows;
    if (state.current_job) {
      const auto &job = *state.current_job;
      if (job.gpu_entrance != cohort.entrance || job.gpu_entrance_entered ||
          job.current_layer != 0 || job.kind != member.kind ||
          job.logical_token_begin != member.token_begin || job.token_count != member.rows)
        return 0;
    } else if (decode_entrance_awaits_input(state) ||
               member.token_begin != state.committed_kv_tokens) {
      return 0;
    }
  }
  return std::max(0, remaining);
}

// Complete a confirmed decode prefix before layer-zero handoff. Independent
// prompts retain parallel preparation. Only unentered prompt entrances may
// join, and an existing job keeps its exact range. O(N + C*(M log N + C*(log N + S)))
// coordinator metadata for C entrances, M decode members, N requests and S
// bounded prompt successors per request.
// No worker wait, driver operation or new lock is involved.
void ServingSchedulerCore::complete_pending_decode_prefill(
    const ServingDeviceRoundLimits &limits,
    std::span<const RequestId> placement_waiting_requests,
    std::span<const RequestId> cpu_kv_requests,
    ServingExternalRowReservation cpu_returns) {
  const auto job_at = [](auto &state, int token_begin) {
    auto *current = state.current_job ? &*state.current_job : nullptr;
    if (current && current->logical_token_begin == token_begin)
      return current;
    for (auto &successor : state.prefill_successors)
      if (successor.job && successor.job->logical_token_begin == token_begin)
        return &*successor.job;
    return decltype(current){};
  };
  const auto active_prefills = std::ranges::count_if(active_requests_, [&](const auto &entry) {
    const auto &[id, state] = entry;
    return gpu_cohort_role_active(state) && !state.blocked_on_kv_capacity &&
        state.phase == ServingRequestPhase::Prefilling &&
        (!separate_cpu_kv_cohorts_ ||
         !std::binary_search(cpu_kv_requests.begin(), cpu_kv_requests.end(), id));
  });
  const bool fill_enabled = separate_gpu_prefill_entrances_ && active_prefills >= 2 &&
      (separate_cpu_kv_cohorts_ || (gpu_cohort_gpu_only_ &&
       !cpu_returns.members && !cpu_returns.rows));
  const auto members = static_cast<std::size_t>(limits.max_jobs);
  const auto rows = static_cast<std::size_t>(limits.max_packed_rows);
  const auto member_limit = members - std::min(members, cpu_returns.members);
  const auto row_limit = static_cast<int>(rows - std::min(rows, cpu_returns.rows));
  for (std::size_t index = 0; index < pending_gpu_cohorts_.size(); ++index) {
    auto &decode = pending_gpu_cohorts_[index];
    decode.awaiting_prefill = false;
    if (decode.members.front().kind == ServingJobKind::PrefillChunk ||
        decode.members.front().cpu_kv || decode_cohort_has_prefill(decode.members) ||
        !fill_enabled || decode.members.size() >= member_limit)
      continue;
    int remaining = row_limit;
    for (const auto &member : decode.members)
      remaining -= member.rows;
    if (remaining <= 0)
      continue;
    // With two active prefills in this residency class, leave the
    // decode entrance unpublished until one can supply its spare rows.
    decode.awaiting_prefill = true;
    if (!confirmed_decode_prefix_spare_rows(decode, row_limit, member_limit))
      continue;
    std::optional<std::size_t> selected;
    std::optional<ServingPlannedCohortMember> fill;
    const int maximum = std::min(remaining, prefill_config_.max_chunk_tokens);
    for (std::size_t candidate = 0; candidate < pending_gpu_cohorts_.size(); ++candidate) {
      const auto &prompt = pending_gpu_cohorts_[candidate];
      if (prompt.members.size() != 1 ||
          prompt.members.front().kind != ServingJobKind::PrefillChunk)
        continue;
      const auto &member = prompt.members.front();
      const auto &state = active_requests_.at(member.request);
      if (member.cpu_kv || !gpu_cohort_role_active(state) || state.blocked_on_kv_capacity ||
          std::binary_search(placement_waiting_requests.begin(),
                             placement_waiting_requests.end(), member.request))
        continue;
      const auto *job = job_at(state, member.token_begin);
      if (job && (job->gpu_entrance != prompt.entrance || job->gpu_entrance_entered ||
                  job->current_layer != 0 || job->logical_token_begin != member.token_begin ||
                  job->token_count != member.rows || job->token_count > maximum))
        continue;
      auto progress = state.prefill;
      std::optional<PrefillChunk> chunk;
      if (member.token_begin == progress.committed_prompt_tokens) {
        chunk = plan_next_prefill_chunk(progress, {job ? job->token_count : maximum});
      } else if (!job) {
        // This pending entrance has not authorized its successor yet. Use
        // the same successor policy as initial mixed planning, not the
        // unrelated head job's range or committed frontier.
        const auto *tail = state.tail_job();
        if (tail && tail->gpu_entrance_entered)
          chunk = prefill_successor_candidate(state, maximum);
      } else {
        const auto predecessor_entered = [&](const ServingJob &previous) {
          return previous.logical_token_end() == member.token_begin &&
                 previous.gpu_entrance_entered;
        };
        const bool entered = (state.current_job && predecessor_entered(*state.current_job)) ||
            std::ranges::any_of(state.prefill_successors, [&](const auto &previous) {
              return previous.job && predecessor_entered(*previous.job);
            });
        if (entered) {
          progress.committed_prompt_tokens = member.token_begin;
          chunk = plan_next_prefill_chunk(progress, {job->token_count});
        }
      }
      if (!chunk || chunk->logical_token_begin != member.token_begin)
        continue;
      if (!fill || chunk->token_count > fill->rows ||
          (chunk->token_count == fill->rows &&
           was_in_previous_entrance(fill->request, fill->epoch) &&
           !was_in_previous_entrance(member.request, member.epoch))) {
        selected = candidate;
        fill = member;
        fill->rows = chunk->token_count;
      }
    }
    if (!fill)
      continue;
    const auto previous_decode = decode.entrance;
    auto joined = decode.members;
    joined.push_back(*fill);
    const auto generation = checked_add(gpu_cohort_plan_generation_, std::uint64_t{1});
    const ServingGpuEntrance entrance{generation, 0};
    pending_gpu_cohorts_.erase(pending_gpu_cohorts_.begin() + *selected);
    auto prefix = std::ranges::find(pending_gpu_cohorts_, previous_decode, &PendingGpuCohort::entrance);
    if (prefix == pending_gpu_cohorts_.end())
      process_fatal_invariant("pending mixed entrance lost its decode prefix");
    prefix->members = std::move(joined);
    prefix->entrance = entrance;
    prefix->awaiting_prefill = false;
    for (const auto &member : prefix->members) {
      auto &state = active_requests_.at(member.request);
      // An unstarted successor has no job to rebind. Its entered head
      // keeps its original traversal authority.
      if (auto *job = job_at(state, member.token_begin)) {
        if (job->gpu_entrance_entered || job->kind != member.kind || job->token_count != member.rows)
          process_fatal_invariant("mixed entrance rebind changed an authorized job");
        job->gpu_entrance = entrance;
      }
    }
    ServingGpuCohortPlan observation{generation, {}, pending_gpu_cohorts_.size() - 1};
    for (const auto &cohort : pending_gpu_cohorts_)
      if (cohort.entrance != entrance)
        observation.groups.push_back(cohort.members);
    observation.groups.push_back(prefix->members);
    if (separate_cpu_kv_cohorts_)
      check_gpu_cohort_plan_publication(observation, limits, 0, cpu_kv_requests);
    gpu_cohort_plan_generation_ = generation;
    gpu_cohort_plan_ = std::move(observation);
    return;
  }
}

void ServingSchedulerCore::check_gpu_cohort_plan_publication(
    const ServingGpuCohortPlan &plan, const ServingDeviceRoundLimits &limits,
    std::size_t gpu_stages, std::span<const RequestId> cpu_kv_requests,
    const DecodeVerificationRows &preferred_verification_rows,
    std::size_t carried_cohorts, int decode_row_budget,
    std::optional<std::size_t> decode_member_budget,
    std::span<const RequestId> placement_waiting_requests,
    ServingExternalRowReservation cpu_returns) const {
  if (spread_decode_only_cohorts_ && gpu_decode_only_ && gpu_cohort_gpu_only_ &&
      gpu_stages > 1 &&
      !carried_cohorts && !plan.groups.empty() &&
      !plan.groups.front().empty() && !plan.groups.front().front().cpu_kv) {
    if (!cohort_plan_checks_enabled())
      return;
    std::vector<DecodeEntranceCandidate> eligible;
    for (const auto &[id, state] : active_requests_) {
      if (!gpu_cohort_role_active(state) || state.blocked_on_kv_capacity ||
          state.spec.unit_sequence != ServingUnitSequenceKind::CanonicalModel ||
          state.phase != ServingRequestPhase::Decoding ||
          std::binary_search(cpu_kv_requests.begin(), cpu_kv_requests.end(), id) ||
          std::binary_search(placement_waiting_requests.begin(),
                             placement_waiting_requests.end(), id) ||
          decode_entrance_awaits_input(state))
        continue;
      if (auto member = ready_decode_entrance(state, decode_row_budget,
                                              preferred_verification_rows))
        eligible.push_back({*member, state.current_job ? member->rows : 1,
                            state.last_decode_entrance});
    }
    auto expected = select_decode_device_groups(std::move(eligible), gpu_stages,
        decode_member_budget.value_or(limits.max_jobs), decode_row_budget);
    if (plan.groups.size() != expected.size())
      process_fatal_invariant("decode-only device spread has the wrong cohort count");
    for (std::size_t index = 0; index < expected.size(); ++index) {
      const auto &group = plan.groups[index];
      if (group.size() != expected[index].size())
        process_fatal_invariant("decode-only device spread has the wrong member count");
      int rows = 0;
      for (std::size_t member_index = 0; member_index < group.size(); ++member_index) {
        const auto &member = group[member_index];
        if (member != expected[index][member_index] || member.cpu_kv ||
            member.rows <= 0 || member.rows > limits.max_packed_rows - rows)
          process_fatal_invariant("decode-only device spread changed a decode member");
        rows += member.rows;
      }
    }
    return;
  }
  if (separate_cpu_kv_cohorts_) {
    bool published_decode = false;
    for (const auto &group : plan.groups) {
      if (group.empty())
        process_fatal_invariant("empty residency-separated cohort");
      const bool cpu = group.front().cpu_kv;
      std::size_t prompts = 0;
      int rows = 0;
      for (const auto &member : group) {
        if (member.cpu_kv != cpu ||
            member.cpu_kv != std::binary_search(
                cpu_kv_requests.begin(), cpu_kv_requests.end(), member.request))
          process_fatal_invariant("cohort-plan mixes active CPU and GPU KV");
        prompts += member.kind == ServingJobKind::PrefillChunk;
        if (member.rows <= 0 || member.rows > limits.max_packed_rows - rows)
          process_fatal_invariant("residency-separated cohort exceeds its row budget");
        rows += member.rows;
      }
      if (group.size() > static_cast<std::size_t>(limits.max_jobs) ||
          prompts > 1 || (cpu && prompts && group.size() != 1))
        process_fatal_invariant("cohort-plan invalid residency-separated prefill");
      // A late prefill attachment (zero stages) observes grants already
      // frozen under an earlier inventory. Only audit fresh decisions here.
      if (!gpu_stages || !cohort_plan_checks_enabled() || prompts == group.size())
        continue;
      if (published_decode || &group != &plan.groups.front() ||
          (prompts && !decode_cohort_has_prefill(group)))
        process_fatal_invariant("cohort-plan split residency decode entrance");
      published_decode = true;
      const auto available = decode_member_budget.value_or(limits.max_jobs);
      const int budget = decode_member_budget ? decode_row_budget : limits.max_packed_rows;
      const auto count = group.size() - prompts;
      if (budget < 0 || budget > limits.max_packed_rows ||
          rows - (prompts ? group.back().rows : 0) > budget)
        process_fatal_invariant("cohort-plan exceeds residency decode budget");
      std::vector<DecodeEntranceCandidate> eligible;
      for (const auto &[id, state] : active_requests_) {
        if (!gpu_cohort_role_active(state) || state.blocked_on_kv_capacity ||
            state.spec.unit_sequence != ServingUnitSequenceKind::CanonicalModel ||
            state.phase != ServingRequestPhase::Decoding ||
            std::binary_search(placement_waiting_requests.begin(),
                               placement_waiting_requests.end(), id) ||
            std::binary_search(cpu_kv_requests.begin(), cpu_kv_requests.end(), id) != cpu)
          continue;
        if (decode_entrance_awaits_input(state))
          continue;
        // A draft preference cannot change the mandatory membership cost.
        if (auto member = ready_decode_entrance(state, budget, {}))
          eligible.push_back({*member, state.current_job ? member->rows : 1,
                              state.last_decode_entrance});
      }
      if (fit_decode_entrance_count(eligible, available, budget) != count)
        process_fatal_invariant("cohort-plan avoidable residency decode split");
      std::size_t selected = 0;
      for (const auto &candidate : eligible)
        if (selected < count && group[selected].request == candidate.member.request &&
            group[selected].epoch == candidate.member.epoch &&
            group[selected].token_begin == candidate.member.token_begin &&
            group[selected].rows >= candidate.minimum_rows)
          ++selected;
      if (selected != count)
        process_fatal_invariant("cohort-plan invalid residency decode membership");
    }
    return;
  }
  if (!cohort_plan_checks_enabled())
    return;
  const auto decode_limit = decode_member_budget ? decode_row_budget : limits.max_packed_rows;
  const auto member_limit = decode_member_budget.value_or(limits.max_jobs);
  if (decode_limit < 0 || decode_limit > limits.max_packed_rows ||
      member_limit > static_cast<std::size_t>(limits.max_jobs))
    process_fatal_invariant("cohort-plan decode budget exceeds the physical limit");

  std::size_t active_decodes = 0, active_prefills = 0;
  bool decode_input_pending = false;
  const auto prefill_limit = std::min(prefill_config_.max_chunk_tokens, limits.max_packed_rows);
  const bool decode_pending = carried_cohorts && has_unentered_gpu_decode_cohort();
  std::vector<DecodeEntranceCandidate> decodes;
  std::vector<PrefillCohortSource> prefills;
  for (const auto &[id, state] : active_requests_) {
    if (!gpu_cohort_role_active(state) || state.blocked_on_kv_capacity ||
        state.spec.unit_sequence != ServingUnitSequenceKind::CanonicalModel)
      continue;
    if (state.phase == ServingRequestPhase::Prefilling) {
      if (!separate_cpu_kv_cohorts_ ||
          !std::binary_search(cpu_kv_requests.begin(), cpu_kv_requests.end(), id))
        ++active_prefills;
      auto progress = state.prefill;
      const auto *tail = state.tail_job();
      if (gpu_stages == 1 && tail &&
          std::binary_search(cpu_kv_requests.begin(), cpu_kv_requests.end(), id))
        continue;
      const auto *unbound = unbound_prefill_entrance(state);
      if (tail)
        progress.committed_prompt_tokens = unbound
            ? unbound->logical_token_begin : tail->logical_token_end();
      const auto places = available_prefill_chunk_places(state, cpu_kv_requests);
      if (places && !progress.complete() &&
          (!carried_cohorts || !planned_gpu_start(id, progress.committed_prompt_tokens)) &&
          progress.image_rows_at_frontier() <= prefill_limit)
        prefills.push_back({std::move(progress), tail != nullptr && !unbound, places,
                            was_in_previous_entrance(id, state.request_epoch)});
    } else if (!std::binary_search(placement_waiting_requests.begin(),
                                   placement_waiting_requests.end(), id)) {
      ++active_decodes;
      decode_input_pending |= decode_entrance_awaits_input(state);
      if (!decode_pending)
        if (const auto decode = ready_decode_entrance(state, decode_limit, preferred_verification_rows))
          decodes.push_back({*decode, state.current_job ? decode->rows : 1,
                             state.last_decode_entrance});
    }
  }
  const auto expected_members = active_prefills >= 2 && decode_input_pending ? 0 :
      fit_decode_entrance_count(decodes, member_limit, decode_limit);
  bool found_decode = false;
  std::size_t next_prompt = 0;
  std::optional<RequestId> mixed;
  const auto skip_mixed_prefill = [&] {
    if (mixed && next_prompt < prefills.size() &&
        prefills[next_prompt].progress.request == *mixed)
      ++next_prompt;
  };
  const auto validate_prefill = [&](const ServingPlannedCohortMember &member,
                                    const std::optional<PrefillChunk> &expected) {
    const auto *unbound = unbound_prefill_entrance(active_requests_.at(member.request));
    if ((unbound && (member.token_begin != unbound->logical_token_begin ||
                     member.rows != unbound->token_count)) ||
        !expected || expected->request != member.request ||
        active_requests_.at(member.request).request_epoch != member.epoch ||
        member.latest_token_begin || expected->logical_token_begin != member.token_begin ||
        expected->token_count != member.rows)
      process_fatal_invariant("cohort-plan prefill frontier differs");
  };
  for (const auto &group : plan.groups) {
    if (group.empty())
      process_fatal_invariant("cohort-plan empty entrance");
    if (group.front().kind == ServingJobKind::PrefillChunk) {
      skip_mixed_prefill();
      if (group.size() != 1 || next_prompt >= prefills.size())
        process_fatal_invariant("cohort-plan invalid prefill placement");
      const auto &source = prefills[next_prompt++];
      const auto *unbound = unbound_prefill_entrance(active_requests_.at(source.progress.request));
      validate_prefill(group.front(), plan_next_prefill_chunk(
          source.progress, {unbound ? unbound->token_count : prefill_limit}));
      continue;
    }
    const bool has_mixed_prefill = decode_cohort_has_prefill(group);
    const auto decode_group = std::span(group).first(group.size() - has_mixed_prefill);
    if (found_decode || decode_pending || next_prompt || decode_group.size() != expected_members) {
      const ProcessFatalContextValue detail[]{
          {"plan", plan.generation}, {"expected_members", expected_members},
          {"actual_members", decode_group.size()}, {"active_decodes", active_decodes},
          {"ready_decodes", decodes.size()}, {"decode_pending", decode_pending},
          {"available_rows", static_cast<std::uint64_t>(decode_limit)},
          {"available_members", member_limit}};
      process_fatal_invariant_with_context("cohort-plan decode entrance count differs", detail);
    }
    found_decode = true;
    std::vector<const DecodeEntranceCandidate *> selected;
    std::vector<std::size_t> mutable_rows;
    int minimum_total = 0;
    int fixed_rows = 0;
    const ServingPlannedCohortMember *previous = nullptr;
    for (const auto &member : decode_group) {
      const auto found = std::ranges::lower_bound(decodes, member.request, std::less<>{},
          [](const auto &candidate) { return candidate.member.request; });
      if (found == decodes.end() || found->member.request != member.request ||
          (previous && !(previous->request < member.request)) ||
          member.epoch != found->member.epoch || member.token_begin != found->member.token_begin ||
          member.latest_token_begin || member.rows < found->minimum_rows ||
          member.rows > found->member.rows ||
          member.kind != (member.rows == 1 ? ServingJobKind::DecodeStep : ServingJobKind::DraftVerification))
        process_fatal_invariant("cohort-plan decode member, rows or frontier differs");
      previous = &member;
      selected.push_back(&*found);
      if (found->minimum_rows > decode_limit - minimum_total)
        process_fatal_invariant("cohort-plan exceeds mandatory decode rows");
      minimum_total += found->minimum_rows;
      if (found->minimum_rows == found->member.rows)
        fixed_rows += found->member.rows;
      else
        mutable_rows.push_back(found->member.rows);
    }
    if (minimum_total > decode_limit ||
        !fit_draft_verification_rows(mutable_rows, decode_limit - fixed_rows))
      process_fatal_invariant("cohort-plan exceeds funded decode rows");
    std::size_t adjustable = 0;
    int remaining = limits.max_packed_rows;
    for (std::size_t i = 0; i < decode_group.size(); ++i) {
      const auto &candidate = *selected[i];
      if (candidate.minimum_rows != candidate.member.rows &&
          decode_group[i].rows != static_cast<int>(mutable_rows[adjustable++]))
        process_fatal_invariant("cohort-plan decode verification fitting differs");
      remaining -= decode_group[i].rows;
    }
    const int fill_limit = std::min(remaining, prefill_limit);
    const bool can_mix = separate_gpu_prefill_entrances_ && gpu_cohort_gpu_only_ &&
        cpu_kv_requests.empty() && !cpu_returns.members && !cpu_returns.rows &&
        active_prefills >= 2 && fill_limit > 0 &&
        decode_group.size() < static_cast<std::size_t>(limits.max_jobs);
    const auto can_fill = [&](const PrefillCohortSource &source) {
      const auto request = source.progress.request;
      const auto *unbound = unbound_prefill_entrance(active_requests_.at(request));
      return (!unbound || unbound->token_count <= fill_limit) &&
          source.progress.image_rows_at_frontier() <= fill_limit &&
          !std::binary_search(placement_waiting_requests.begin(),
                              placement_waiting_requests.end(), request) &&
          (!source.follows_active_chunk ||
           (prefill_successor_is_eligible(active_requests_.at(request)) &&
            active_requests_.at(request).tail_job()->gpu_entrance_entered));
    };
    // Audit the available frontiers, including successors of running chunks.
    // Any one legal nonempty prefill range satisfies the mixed entrance rule.
    if (!has_mixed_prefill && can_mix && std::ranges::any_of(prefills, can_fill))
      process_fatal_invariant("cohort-plan decode entrance omits an eligible prefill");
    if (has_mixed_prefill) {
      const auto &member = group.back();
      const auto source = std::ranges::find_if(prefills, [&](const auto &candidate) {
        return candidate.progress.request == member.request;
      });
      if (!can_mix || member.rows <= 0 || member.rows > fill_limit ||
          source == prefills.end() || !can_fill(*source) ||
          source->progress.image_rows_at_frontier() > member.rows)
        process_fatal_invariant("cohort-plan invalid mixed prefill capacity");
      validate_prefill(member, plan_next_prefill_chunk(source->progress, {member.rows}));
      mixed = member.request;
    }
    for (const auto &candidate : decodes) {
      if (std::ranges::find(selected, &candidate) != selected.end())
        continue;
      for (const auto *member : selected) {
        if (candidate.minimum_rows > decode_limit - (minimum_total - member->minimum_rows) ||
            decode_entrance_priority(candidate) >= decode_entrance_priority(*member))
          continue;
        const ProcessFatalContextValue detail[]{
            {"plan", plan.generation}, {"eligible_request", candidate.member.request.value},
            {"selected_request", member->member.request.value},
            {"eligible_previous_entrance", candidate.last_entrance},
            {"selected_previous_entrance", member->last_entrance}};
        process_fatal_invariant_with_context("cohort-plan bypasses a higher-priority decode", detail);
      }
    }
  }
  skip_mixed_prefill();
  if (found_decode != (expected_members != 0) || next_prompt != prefills.size()) {
    const ProcessFatalContextValue detail[]{
        {"found_decode", found_decode}, {"expected_members", expected_members},
        {"planned_prefills", next_prompt}, {"eligible_prefills", prefills.size()},
        {"active_prefills", active_prefills}, {"decode_input_pending", decode_input_pending},
        {"hold_for_mixed_decode", gpu_decode_inputs_pending_}};
    process_fatal_invariant_with_context("cohort-plan omits an eligible entrance", detail);
  }
}

void ServingSchedulerCore::retire_gpu_cohort_plan() noexcept {
  // Release unentered mixed and decode bindings without changing their
  // authorized token ranges. Entered cohorts keep their identity through all
  // layers. O(M*(log N + S)) for M pending members, N live requests and up
  // to S authorized successors per request, without allocation or a wait.
  for (const auto &cohort : pending_gpu_cohorts_) {
    if (cohort.members.front().kind == ServingJobKind::PrefillChunk)
      continue;
    for (const auto &member : cohort.members) {
      const auto request = active_requests_.find(member.request);
      if (request == active_requests_.end() || request->second.request_epoch != member.epoch)
        continue;
      auto &state = request->second;
      const auto is_unentered = [&](const ServingJob &job) {
        return job.gpu_entrance == cohort.entrance &&
            !job.gpu_entrance_entered && job.current_layer == 0;
      };
      if (state.current_job && is_unentered(*state.current_job) &&
          (member.kind == ServingJobKind::PrefillChunk ||
           state.current_job->lifecycle != ServingJobLifecycle::OperationRunning))
        state.current_job->gpu_entrance = {};
      // A wavefront successor may own its scheduler operation before the
      // coordinator hands the cohort to physical execution.
      if (member.kind == ServingJobKind::PrefillChunk)
        for (auto &successor : state.prefill_successors)
          if (successor.job && is_unentered(*successor.job))
            successor.job->gpu_entrance = {};
    }
  }
  gpu_cohort_plan_.generation = 0;
  gpu_cohort_plan_.groups.clear();
  pending_gpu_cohorts_.clear();
}

std::span<const ServingPlannedCohortMember>
ServingSchedulerCore::pending_gpu_cohort_members(ServingGpuEntrance entrance) const noexcept {
  if (!entrance)
    return {};
  const auto cohort = std::ranges::find(pending_gpu_cohorts_, entrance, &PendingGpuCohort::entrance);
  return cohort == pending_gpu_cohorts_.end() ? std::span<const ServingPlannedCohortMember>{}
                                             : std::span(cohort->members);
}

bool ServingSchedulerCore::has_unentered_gpu_decode_cohort() const noexcept {
  return std::ranges::any_of(pending_gpu_cohorts_, [](const auto &cohort) {
    return cohort.members.front().kind != ServingJobKind::PrefillChunk;
  });
}

std::optional<ServingSchedulerCore::PlannedGpuStart>
ServingSchedulerCore::planned_gpu_start(RequestId request, int token_begin) const noexcept {
  for (const auto &cohort : pending_gpu_cohorts_) {
    for (const auto &member : cohort.members) {
      if (member.request != request)
        continue;
      const bool decode = member.kind != ServingJobKind::PrefillChunk;
      if (member.matches_token_begin(token_begin))
        return PlannedGpuStart{cohort.entrance, &member};
      // Speculative acceptance can make the two future start intervals
      // overlap. Only the first unentered decode can use this frontier.
      if (decode && member.latest_token_begin)
        return {};
    }
  }
  return std::nullopt;
}

// One role-based entrance plan with a completed CPU-return reservation.
// GPU readiness/position do not change quotas. A role/reservation change uses
// the same bounded distributor as ordinary ready windows. O(N) on a hit;
// no resource acquisition or CPU/provider wait.
void ServingSchedulerCore::prepare_gpu_resident_cohort_rows(
    const ServingDeviceRoundLimits &limits, bool enabled,
    ServingExternalRowReservation cpu_returns, bool gpu_only, std::size_t gpu_stages,
    std::span<const RequestId> cpu_kv_requests,
    std::optional<std::size_t> verification_row_budget,
    const DecodeVerificationRows &preferred_verification_rows,
    std::span<const RequestId> placement_waiting_requests) {
  gpu_cohort_gpu_only_ = gpu_only;
  const bool decode_only = std::ranges::none_of(active_requests_, [](const auto &entry) {
    return entry.second.phase == ServingRequestPhase::Prefilling;
  });
  const bool policy_changed = gpu_decode_only_ != decode_only;
  // A deferred initial prefill switches decode grouping without appearing
  // in the active quota inventory. Compare successive quota observations
  // only within one grouping policy. Published entrances stay untouched.
  if (policy_changed)
    checked_gpu_cohort_rows_.clear();
  gpu_decode_only_ = decode_only;
  gpu_decode_inputs_pending_ = false;
  if (!enabled) {
    retire_gpu_cohort_plan();
    clear_gpu_resident_cohort_rows();
    return;
  }
  limits.validate();
  if (gpu_stages) {
    prepare_gpu_cohort_plan(limits, gpu_stages, cpu_returns, cpu_kv_requests,
                            verification_row_budget, preferred_verification_rows,
                            placement_waiting_requests);
    if (gpu_cohort_plan_.generation) {
      if (gpu_cohort_rows_enabled_)
        clear_gpu_resident_cohort_rows();
      return;
    }
  } else if (gpu_cohort_plan_.generation) {
    retire_gpu_cohort_plan();
  }
  if (verification_row_budget && separate_cpu_kv_cohorts_)
    *verification_row_budget -= std::min(*verification_row_budget, cpu_returns.rows);
  if (verification_row_budget && cpu_returns.members < std::size_t(limits.max_jobs))
    plan_pending_verification_rows(
        std::min(*verification_row_budget, std::size_t(limits.max_packed_rows) -
            std::min(std::size_t(limits.max_packed_rows), cpu_returns.rows)),
        std::size_t(limits.max_jobs) - cpu_returns.members);
  bool same = !policy_changed && gpu_cohort_cpu_returns_.members == cpu_returns.members &&
              gpu_cohort_cpu_returns_.rows == cpu_returns.rows &&
              gpu_cohort_rows_enabled_ &&
              gpu_cohort_limits_.max_jobs == limits.max_jobs &&
              gpu_cohort_limits_.max_packed_rows == limits.max_packed_rows &&
              gpu_cohort_limits_.minimum_prefill_cohorts ==
                  limits.minimum_prefill_cohorts;
  std::size_t index = 0;
  for (const auto &[id, state] : active_requests_) {
    if (!gpu_cohort_role_active(state))
      continue;
    same = same && index < gpu_cohort_rows_.size() &&
           gpu_cohort_rows_[index].request == id &&
           gpu_cohort_rows_[index].phase == state.phase &&
           gpu_cohort_rows_[index].fixed_image_rows ==
               state.prefill.image_rows_at_frontier() &&
           gpu_cohort_rows_[index].exact_decode_rows == exact_decode_rows(state) &&
           // A previously unselected callback waiter may now join; an already
           // selected member keeps its quota while completing its callback.
           (gpu_cohort_rows_[index].rows != 0 ||
            gpu_cohort_continuation_pending(state));
    ++index;
  }
  same = same && index == gpu_cohort_rows_.size();
  if (!same) {
    const auto generation = checked::try_add(gpu_cohort_plan_generation_, std::uint64_t{1});
    if (!generation)
      scheduler_invariant_fault();
    gpu_cohort_plan_generation_ = generation.value();
    unit_start_allocation_scratch_.clear();
    gpu_cohort_rows_.clear();
    gpu_cohort_decode_members_ = 0;
    gpu_cohort_plan_has_prefill_ = false;
    for (const auto &[id, state] : active_requests_) {
      if (!gpu_cohort_role_active(state))
        continue;
      const int image_rows = state.prefill.image_rows_at_frontier();
      const int decode_rows = exact_decode_rows(state);
      if (gpu_cohort_continuation_pending(state)) {
        gpu_cohort_rows_.push_back({id, state.phase, 0, image_rows, 0, decode_rows});
        continue;
      }
      gpu_cohort_plan_has_prefill_ |= state.phase == ServingRequestPhase::Prefilling;
      if (image_rows) {
        unit_start_allocation_scratch_.emplace_back(id, image_rows, image_rows);
        gpu_cohort_rows_.push_back({id, state.phase, image_rows, image_rows});
        continue;
      }
      // Use the immutable phase-start suffix and configured chunk ceiling.
      // Live remaining tokens only clamp an invocation's tail; using them in
      // this plan would change quotas after every committed chunk.
      const int maximum = state.phase == ServingRequestPhase::Prefilling
          ? plan_next_prefill_chunk(
                PrefillProgress{id, state.spec.prompt_tokens,
                                state.spec.retained_prefix_tokens},
                {std::min(limits.max_packed_rows,
                          prefill_config_.max_chunk_tokens)})->token_count
          : decode_rows;
      const int minimum = std::max(1, decode_rows);
      gpu_cohort_decode_members_ += decode_rows != 0;
      unit_start_allocation_scratch_.emplace_back(id, minimum, maximum,
                                                   decode_rows != 0);
      gpu_cohort_rows_.push_back({id, state.phase, minimum, 0, 0, decode_rows});
    }
    distribute_unit_start_rows(limits, {}, cpu_returns, true);
    std::size_t allocation = 0;
    gpu_cohort_has_distinct_entrances_ = false;
    for (auto &member : gpu_cohort_rows_) {
      if (!member.rows)
        continue;
      const auto &entry = unit_start_allocation_scratch_[allocation++];
      member.rows = entry.rows();
      member.cohort = entry.cohort();
      gpu_cohort_has_distinct_entrances_ |= member.cohort != 0;
    }
    gpu_cohort_limits_ = limits;
    gpu_cohort_cpu_returns_ = cpu_returns;
    gpu_cohort_rows_enabled_ = true;
  }
  check_gpu_resident_cohort_rows();
}

bool ServingSchedulerCore::active_decodes_fit_one_cohort(
    const ServingDeviceRoundLimits &limits) const noexcept {
  auto remaining_members = limits.max_jobs;
  auto remaining_rows = limits.max_packed_rows;
  if (gpu_cohort_rows_enabled_) {
    for (const auto &member : gpu_cohort_rows_)
      if (member.phase == ServingRequestPhase::Decoding && member.rows &&
          (--remaining_members < 0 || (remaining_rows -= member.rows) < 0))
        return false;
    return true;
  }
  // The drain can suspend a plan while already authorized rows stay live.
  for (const auto &[_, state] : active_requests_) {
    if (!gpu_cohort_role_active(state))
      continue;
    const int rows = exact_decode_rows(state);
    if (rows && (--remaining_members < 0 || (remaining_rows -= rows) < 0))
      return false;
  }
  return true;
}

ServingGpuEntrance ServingSchedulerCore::gpu_resident_planned_cohort(
    RequestId request) const noexcept {
  // A single feasible entrance has no partition to preserve. Its
  // requests can be granted together when the physical cohort is selected.
  if (!gpu_cohort_rows_enabled_ || !gpu_cohort_gpu_only_ ||
      !gpu_cohort_plan_has_prefill_ || !gpu_cohort_has_distinct_entrances_)
    return {};
  const auto member = std::lower_bound(
      gpu_cohort_rows_.begin(), gpu_cohort_rows_.end(), request,
      [](const auto &entry, RequestId id) { return entry.request < id; });
  if (member == gpu_cohort_rows_.end() || member->request != request || !member->rows ||
      (separate_gpu_prefill_entrances_ && member->phase == ServingRequestPhase::Prefilling))
    return {};
  return {gpu_cohort_plan_generation_, member->cohort};
}

ServingGpuEntrance ServingSchedulerCore::authorized_gpu_entrance(
    RequestId request, std::uint64_t epoch, ServingJobId job) const noexcept {
  const auto found = active_requests_.find(request);
  if (found == active_requests_.end() || found->second.request_epoch != epoch)
    return {};
  const auto &state = found->second;
  if (state.current_job && state.current_job->job == job)
    return state.current_job->gpu_entrance;
  if (const auto *successor = state.find_successor(job))
    return successor->job->gpu_entrance;
  return {};
}

std::span<const ServingPlannedCohortMember> ServingSchedulerCore::planned_gpu_entrance(
    const ServingOperation &operation) const noexcept {
  return pending_gpu_cohort_members(authorized_gpu_entrance(operation));
}

// Staging ends as soon as a worker takes a start. Its exact job survives
// preparation, including when another member parks for scoped KV growth.
// Check the scheduler's persistent grants in O(M log N) for M draft peers.
bool ServingSchedulerCore::draft_peers_authorized(const ServingUnitStart &unit) const noexcept {
  const auto entrance = authorized_gpu_entrance(unit);
  for (const auto &member : pending_gpu_cohort_members(entrance)) {
    if (member.kind != ServingJobKind::DraftVerification)
      continue;
    const auto found = active_requests_.find(member.request);
    if (found == active_requests_.end())
      return false;
    const auto &job = found->second.current_job;
    if (!job || job->gpu_entrance != entrance || job->request_epoch != member.epoch ||
        job->kind != member.kind || !member.matches_token_begin(job->logical_token_begin) ||
        job->token_count != member.rows)
      return false;
  }
  return true;
}

std::optional<ServingOperation> ServingSchedulerCore::ready_planned_decode_entrance() const {
  // Keep the oldest ready repeat only if no independent entrance can run.
  std::optional<ServingOperation> repeat;
  for (const auto &cohort : pending_gpu_cohorts_) {
    if (cohort.members.front().kind == ServingJobKind::PrefillChunk)
      continue;
    const auto found = active_requests_.find(cohort.members.front().request);
    if (found == active_requests_.end() || !found->second.current_operation)
      continue;
    const auto &operation = *found->second.current_operation;
    if (operation.unit_kind == ModelExecutionUnitKind::Embedding &&
        authorized_gpu_entrance(operation) == cohort.entrance &&
        is_exact_ready_operation(operation) && gpu_resident_entrance_ready(operation)) {
      const bool mixed = decode_cohort_has_prefill(cohort.members);
      if (mixed ? !gpu_entrance_repeats_prefill(operation)
                : std::ranges::none_of(cohort.members, [&](const auto &member) {
                    return was_in_previous_entrance(member.request, member.epoch);
                  }))
        return operation;
      if (!repeat)
        repeat = operation;
    }
  }
  return repeat && has_ready_independent_prefill_entrance() ? std::nullopt : repeat;
}

bool ServingSchedulerCore::decode_entrance_must_be_offered(
    std::size_t gpu_stages) const noexcept {
  return gpu_stages && prefill_entrances_while_decode_ready_ >= gpu_stages;
}

// The service supplies the frozen, ready decode observed before selection.
// A rejected exact claim leaves the allowance intact. Continuation and
// maintenance claims do not consume a new entrance opportunity.
void ServingSchedulerCore::record_decode_entrance_opportunity(
    const ServingCpuRound &round, std::size_t gpu_stages,
    const std::optional<ServingOperation> &ready_decode,
    const std::optional<ServingOperation> &refused_decode) {
  if (!gpu_stages || round.members.empty() ||
      round.members.front().operation.unit_kind != ModelExecutionUnitKind::Embedding)
    return;
  if (std::ranges::any_of(round.members, [](const auto &member) {
        return member.operation.job_kind != ServingJobKind::PrefillChunk;
      })) {
    prefill_entrances_while_decode_ready_ = 0;
    return;
  }
  if (!ready_decode || (refused_decode && *refused_decode == *ready_decode))
    return;
  if (decode_entrance_must_be_offered(gpu_stages)) {
    if (cohort_plan_checks_enabled()) {
      const ProcessFatalContextValue detail[]{
          {"decode_request", ready_decode->request.value},
          {"decode_job", ready_decode->job.value},
          {"prefill_request", round.members.front().operation.request.value},
          {"prefill_entrances", prefill_entrances_while_decode_ready_},
          {"gpu_stages", gpu_stages}};
      process_fatal_invariant_with_context(
          "cohort-plan bypasses a ready decode entrance", detail);
    }
    return;
  }
  ++prefill_entrances_while_decode_ready_;
}

int ServingSchedulerCore::gpu_cohort_rows_for(RequestId request) const {
  const auto found = std::lower_bound(gpu_cohort_rows_.begin(),
      gpu_cohort_rows_.end(), request,
      [](const auto &entry, RequestId id) { return entry.request < id; });
  if (found == gpu_cohort_rows_.end() || found->request != request) {
    const ProcessFatalContextValue detail[]{
        {"request", request.value}, {"planned_requests", gpu_cohort_rows_.size()},
        {"plan_enabled", gpu_cohort_rows_enabled_},
        {"gpu_only", gpu_cohort_gpu_only_}};
    process_fatal_invariant_with_context(
        "GPU cohort row plan has no active member", detail);
  }
  return found->rows;
}

std::size_t ServingSchedulerCore::gpu_cohort_member_count() const noexcept {
  return std::count_if(gpu_cohort_rows_.begin(), gpu_cohort_rows_.end(),
                       [](const auto &member) { return member.rows != 0; });
}

std::size_t ServingSchedulerCore::unassigned_gpu_cohort_member_count() const noexcept {
  return std::ranges::count_if(gpu_cohort_rows_, [&](const auto &member) {
    const auto found = active_requests_.find(member.request);
    return member.rows && found != active_requests_.end() &&
           (!found->second.current_job || !found->second.current_job->gpu_entrance);
  });
}

void ServingSchedulerCore::record_gpu_cohort_entrance(const ServingCpuRound &round) {
  if (round.members.empty() ||
      round.members.front().operation.unit_kind != ModelExecutionUnitKind::Embedding)
    return;
  const auto entrance = authorized_gpu_entrance(round.members.front().operation);
  const auto cohort = std::ranges::find(pending_gpu_cohorts_, entrance, &PendingGpuCohort::entrance);
  if (cohort != pending_gpu_cohorts_.end()) {
    if (cohort->awaiting_prefill)
      process_fatal_invariant("GPU decode handoff is missing its prefill");
    if (!std::ranges::equal(cohort->members, round.members, [](const auto &plan, const auto &actual) {
          const auto &op = actual.operation;
          return plan.request == op.request && plan.epoch == op.request_epoch &&
                 plan.kind == op.job_kind && plan.matches_token_begin(op.logical_token_begin) &&
                 plan.rows == actual.packed_row_count;
        })) {
      const ProcessFatalContextValue detail[]{
          {"plan", entrance.plan}, {"cohort", entrance.cohort},
          {"expected_members", cohort->members.size()}, {"actual_members", round.members.size()},
          {"expected_first_request", cohort->members.front().request.value},
          {"actual_first_request", round.members.front().operation.request.value}};
      process_fatal_invariant_with_context(
          "selected GPU entrance differs from its published plan", detail);
    }
    pending_gpu_cohorts_.erase(cohort);
  }
  gpu_entrance_sequence_ = checked_add(gpu_entrance_sequence_, std::uint64_t{1});
  for (const auto &member : round.members) {
    const auto &operation = member.operation;
    auto &state = active_requests_.at(operation.request);
    auto *job = state.find_job(operation.job);
    if (!job)
      process_fatal_invariant("GPU cohort entrance has no owning job");
    if (gpu_cohort_plan_.generation && job->gpu_entrance_entered &&
        job->gpu_entrance.plan == gpu_cohort_plan_.generation)
      process_fatal_invariant("planned GPU cohort entered twice");
    job->gpu_entrance_entered = true;
    if (operation.job_kind != ServingJobKind::PrefillChunk) {
      state.last_decode_entrance = gpu_entrance_sequence_;
      prefill_entrances_while_decode_ready_ = 0;
    }
  }
  previous_entrance_.clear();
  for (const auto &member : round.members)
    previous_entrance_.push_back(
        {member.operation.request.value, member.operation.request_epoch});
  std::ranges::sort(previous_entrance_);
}

bool ServingSchedulerCore::was_in_previous_entrance(
    RequestId request, std::uint64_t epoch) const noexcept {
  return std::ranges::binary_search(
      previous_entrance_, PrefillEntranceMember{request.value, epoch});
}

// An entrance is one immutable group, even when its leader is fresh. Current
// lookahead supplies not-yet-created peers; older live authorizations preserve
// their group identity after plan retirement. Coordinator-owned metadata only,
// O(P) for the current plan, or O(E*(log R + S)) for E preceding members,
// R requests and S live jobs after retirement; no allocation or wait.
bool ServingSchedulerCore::gpu_entrance_repeats_prefill(
    const ServingOperation &operation) const noexcept {
  if (operation.unit_kind != ModelExecutionUnitKind::Embedding)
    return false;
  if (operation.job_kind == ServingJobKind::PrefillChunk &&
      was_in_previous_entrance(operation.request, operation.request_epoch))
    return true;
  const auto entrance = authorized_gpu_entrance(operation);
  if (!entrance)
    return false;
  if (const auto members = planned_gpu_entrance(operation); !members.empty())
    return std::ranges::any_of(members, [&](const auto &member) {
        return member.kind == ServingJobKind::PrefillChunk &&
            was_in_previous_entrance(member.request, member.epoch);
      });
  for (const auto &previous : previous_entrance_) {
    const auto found = active_requests_.find(RequestId{previous.request});
    if (found == active_requests_.end() || found->second.request_epoch != previous.epoch)
      continue;
    const auto &state = found->second;
    const auto repeats = [&](const auto &job) {
      return job && job->kind == ServingJobKind::PrefillChunk &&
          job->gpu_entrance == entrance;
    };
    if (repeats(state.current_job) ||
        std::ranges::any_of(state.prefill_successors,
            [&](const auto &successor) { return repeats(successor.job); }))
      return true;
  }
  return false;
}

const ServingOperation *
ServingSchedulerCore::ready_independent_prefill_entrance(
    ServingGpuEntrance excluded,
    std::span<const ServingUnitStart> entrance_window,
    std::span<const RequestId> unavailable_members,
    std::span<const ServingDeviceRoundMember> selected_members) const noexcept {
  // Scan heads rather than only the ordinary ready FIFO. A promoted successor
  // can already own its semantic claim without having entered a GPU cohort.
  // For N heads, W window starts, E excluded IDs, M selected members and P
  // planned peers and S live jobs, O(N * (W + E + M + P log N + E*(log N + S)));
  // no provider query or wait.
  // A member already included in the physical group is not another entrance,
  // including old authorizations with no finite-plan identity.
  for (const auto &[request, state] : active_requests_) {
    const auto &operation = state.current_operation;
    const auto &job = state.current_job;
    const bool ready = job &&
        (job->lifecycle == ServingJobLifecycle::OperationReady ||
         (job->lifecycle == ServingJobLifecycle::OperationRunning &&
          !job->gpu_entrance_entered));
    // A frozen multi-cohort window admits only its exact starts. Inputs
    // published later cannot retroactively invalidate that choice. Use the
    // physical selector's existing capacity exclusions in the same turn.
    if (ready && operation &&
        std::ranges::none_of(selected_members, [&](const auto &member) {
          return member.operation.request == request;
        }) &&
        std::ranges::find(unavailable_members, request) == unavailable_members.end() &&
        (entrance_window.empty() || std::ranges::any_of(entrance_window,
            [&](const auto &unit) { return same_unit(unit, *job); })) &&
        operation->unit_kind == ModelExecutionUnitKind::Embedding &&
        operation->job_kind == ServingJobKind::PrefillChunk &&
        !gpu_entrance_repeats_prefill(*operation) &&
        (!excluded || authorized_gpu_entrance(*operation) != excluded) &&
        gpu_resident_entrance_ready(*operation))
      return &*operation;
  }
  return nullptr;
}

bool ServingSchedulerCore::has_ready_independent_prefill_entrance() const noexcept {
  return ready_independent_prefill_entrance() != nullptr;
}

bool ServingSchedulerCore::gpu_resident_mixed_single_cohort_plan() const noexcept {
  if (separate_gpu_prefill_entrances_ || gpu_cohort_plan_.generation ||
      !gpu_cohort_rows_enabled_ || !gpu_cohort_gpu_only_ ||
      gpu_cohort_has_distinct_entrances_ ||
      gpu_cohort_member_count() > static_cast<std::size_t>(gpu_cohort_limits_.max_jobs))
    return false;
  bool prefill = false, decode = false;
  std::size_t rows = 0;
  for (const auto &member : gpu_cohort_rows_) {
    if (!member.rows)
      continue;
    prefill |= member.phase == ServingRequestPhase::Prefilling;
    decode |= member.phase == ServingRequestPhase::Decoding;
    rows += member.rows;
  }
  return prefill && decode &&
         rows <= static_cast<std::size_t>(gpu_cohort_limits_.max_packed_rows);
}

// A single planned GPU mixed group is not replaced by a smaller ready subset.
// This is a coordinator readiness query: O(N log N), no acquisition or wait.
// A later role plan cannot create a dependency for an older authorization.
bool ServingSchedulerCore::has_decode_prefix_waiting_for_prefill() const noexcept {
  return std::ranges::any_of(pending_gpu_cohorts_, [](const auto &cohort) {
    return cohort.awaiting_prefill;
  });
}

bool ServingSchedulerCore::gpu_resident_entrance_ready(
    const ServingOperation &operation) const {
  if (operation.unit_kind != ModelExecutionUnitKind::Embedding)
    return true;
  // A prefill can be ready while a planned decode peer still needs its
  // preceding output. Test the whole immutable entrance before treating this
  // request as an executable alternative. Coordinator metadata only, O(M log N).
  const auto entrance = authorized_gpu_entrance(operation);
  const auto planned = pending_gpu_cohort_members(entrance);
  if (!planned.empty()) {
    const auto pending = std::ranges::find(pending_gpu_cohorts_, entrance, &PendingGpuCohort::entrance);
    if (pending != pending_gpu_cohorts_.end() && pending->awaiting_prefill)
      return false;
    for (const auto &member : planned) {
      if (member.request == operation.request)
        continue;
      const auto found = active_requests_.find(member.request);
      if (found == active_requests_.end())
        return false;
      const auto &state = found->second;
      if (!state.current_operation ||
          !(state.current_job->lifecycle == ServingJobLifecycle::OperationReady ||
            (state.current_job->lifecycle == ServingJobLifecycle::OperationRunning &&
             !state.current_job->gpu_entrance_entered)))
        return false;
      const auto &peer = *state.current_operation;
      if (peer.unit_kind != ModelExecutionUnitKind::Embedding ||
          peer.request_epoch != member.epoch || peer.job_kind != member.kind ||
          !member.matches_token_begin(peer.logical_token_begin) ||
          peer.token_count != member.rows ||
          authorized_gpu_entrance(peer) != authorized_gpu_entrance(operation))
        return false;
    }
    return true;
  }
  if (!gpu_resident_mixed_single_cohort_plan() ||
      authorized_gpu_entrance(operation) ||
      operation.token_count > gpu_cohort_rows_for(operation.request))
    return true;
  for (const auto &member : gpu_cohort_rows_) {
    if (!member.rows)
      continue;
    const auto found = active_requests_.find(member.request);
    if (found == active_requests_.end())
      return false;
    const auto &state = found->second;
    if (state.current_job && state.current_job->gpu_entrance)
      continue;
    if (!state.current_job || !state.current_operation ||
        state.current_job->lifecycle != ServingJobLifecycle::OperationReady ||
        state.current_job->token_count > member.rows ||
        state.current_operation->unit_kind != ModelExecutionUnitKind::Embedding)
      return false;
  }
  return true;
}

void ServingSchedulerCore::clear_gpu_resident_cohort_rows() noexcept {
  gpu_cohort_decode_members_ = 0;
  gpu_cohort_rows_enabled_ = false;
  gpu_cohort_plan_has_prefill_ = false;
  gpu_cohort_has_distinct_entrances_ = false;
  gpu_cohort_rows_.clear();
  checked_gpu_cohort_rows_.clear();
}

// Optional independent previous-plan observation. O(N), bounded storage; only
// role/membership/limit or grouping policy changes permit different plans.
void ServingSchedulerCore::check_gpu_resident_cohort_rows() {
  if (!cohort_plan_checks_enabled())
    return;
  auto planned = gpu_cohort_rows_.begin();
  for (const auto &[id, state] : active_requests_) {
    if (!gpu_cohort_role_active(state))
      continue;
    if (planned == gpu_cohort_rows_.end() || planned->request != id ||
        planned->phase != state.phase ||
        (!planned->rows && !gpu_cohort_continuation_pending(state))) {
      const ProcessFatalContextValue detail[]{
          {"request", id.value}, {"epoch", state.request_epoch},
          {"role", static_cast<std::uint64_t>(state.phase)}};
      process_fatal_invariant_with_context("cohort-plan omits an active row quota", detail);
    }
    ++planned;
  }
  if (planned != gpu_cohort_rows_.end())
    process_fatal_invariant("cohort-plan contains an inactive row quota");
  const bool same_limits =
      checked_gpu_cohort_cpu_returns_.members == gpu_cohort_cpu_returns_.members &&
      checked_gpu_cohort_cpu_returns_.rows == gpu_cohort_cpu_returns_.rows &&
      checked_gpu_cohort_limits_.max_jobs == gpu_cohort_limits_.max_jobs &&
      checked_gpu_cohort_limits_.max_packed_rows == gpu_cohort_limits_.max_packed_rows &&
      checked_gpu_cohort_limits_.minimum_prefill_cohorts ==
          gpu_cohort_limits_.minimum_prefill_cohorts;
  const bool same_roles = checked_gpu_cohort_rows_.size() == gpu_cohort_rows_.size() &&
      std::equal(gpu_cohort_rows_.begin(), gpu_cohort_rows_.end(),
          checked_gpu_cohort_rows_.begin(), [](const auto &a, const auto &b) {
            return a.request == b.request && a.phase == b.phase &&
                   a.fixed_image_rows == b.fixed_image_rows &&
                   a.exact_decode_rows == b.exact_decode_rows &&
                   (a.rows != 0) == (b.rows != 0);
          });
  if (same_limits && same_roles)
    for (std::size_t i = 0; i < gpu_cohort_rows_.size(); ++i)
      if (gpu_cohort_rows_[i].rows != checked_gpu_cohort_rows_[i].rows ||
          gpu_cohort_rows_[i].cohort != checked_gpu_cohort_rows_[i].cohort) {
        const ProcessFatalContextValue detail[]{
            {"request", gpu_cohort_rows_[i].request.value},
            {"previous_rows", static_cast<std::uint64_t>(checked_gpu_cohort_rows_[i].rows)},
            {"actual_rows", static_cast<std::uint64_t>(gpu_cohort_rows_[i].rows)},
            {"previous_cohort", checked_gpu_cohort_rows_[i].cohort},
            {"actual_cohort", gpu_cohort_rows_[i].cohort}};
        process_fatal_invariant_with_context("cohort-plan changed with unchanged GPU request roles", detail);
      }
  checked_gpu_cohort_rows_.assign(gpu_cohort_rows_.begin(), gpu_cohort_rows_.end());
  checked_gpu_cohort_limits_ = gpu_cohort_limits_;
  checked_gpu_cohort_cpu_returns_ = gpu_cohort_cpu_returns_;
}

// Collect one ready window without changing a queue, job or KV grant. Return
// the queued starts that the caller may authorize. Already claimed entrances
// and published ready operations contribute their fixed rows to the same budget.
std::size_t ServingSchedulerCore::collect_queued_unit_rows(
    const ServingDeviceRoundLimits &limits, std::size_t maximum_proposals,
    bool for_successors,
    std::span<const ServingUnitStart> frozen_window) {
  // FIFO age chooses the finite ready window. Authorized jobs retain their
  // exact range; only a newly planned prefill may receive additional rows.
  for (const auto request : unit_start_queue_) {
    if (unit_start_allocation_scratch_.size() ==
        maximum_proposals)
      break;
    const auto &state = active_requests_.at(request);
    // A frozen formation window owns model entrances. Later units are
    // already authorized by their traversal and may be needed to release
    // the placement or workspace that the frozen entrance is waiting for.
    if (!frozen_window.empty() &&
        (!state.current_job ||
         (state.current_job->current_layer == 0 &&
          std::none_of(frozen_window.begin(), frozen_window.end(),
                       [&](const ServingUnitStart &member) {
                         return member.request == request &&
                                member.logical_token_begin ==
                                    state.current_job->logical_token_begin;
                       }))))
      continue;
    // A's next layer is a predecessor dependency in this future window;
    // represent this request once by its B candidate or authorized B job.
    if (for_successors &&
        (!state.prefill_successors.empty() ||
         prefill_successor_candidate(state, limits.max_packed_rows)))
      continue;
    int rows = std::max(1, state.pending_verification_rows);
    int maximum = rows;
    if (rows > limits.max_packed_rows)
      continue;
    if (!state.current_job && (gpu_cohort_plan_.generation ||
        (state.phase == ServingRequestPhase::Decoding && gpu_decode_inputs_pending_))) {
      const auto frontier = state.phase == ServingRequestPhase::Prefilling
          ? state.prefill.committed_prompt_tokens : state.committed_kv_tokens;
      const auto planned = planned_gpu_start(request, frontier);
      if (planned)
        rows = maximum = planned->member->rows;
      else
        continue;
    } else if (state.current_job) {
      rows = maximum = state.current_job->token_count;
      if (rows > limits.max_packed_rows)
        continue;
    } else if (state.phase == ServingRequestPhase::Prefilling) {
      const int image_rows = state.prefill.image_rows_at_frontier();
      if (image_rows > limits.max_packed_rows)
        continue;
      if (image_rows)
        rows = image_rows;
      maximum = std::min(limits.max_packed_rows,
                         plan_next_prefill_chunk(state.prefill, prefill_config_)
                             .value()
                             .token_count);
    }
    unit_start_allocation_scratch_.emplace_back(request, rows, maximum);
  }
  const auto queued_proposals = unit_start_allocation_scratch_.size();
  for (const auto &[request, state] : active_requests_) {
    if (!frozen_window.empty() &&
        (!state.current_job ||
         std::none_of(frozen_window.begin(), frozen_window.end(),
                      [&](const ServingUnitStart &member) {
                        return member.request == request &&
                               member.logical_token_begin ==
                                   state.current_job->logical_token_begin;
                      })))
      continue;
    // Polling transfers an initial start to its semantic planner before an
    // operation is published. Its rows are already authorized during that
    // interval; omitting them lets another poll spend the same physical row.
    // Later-layer controller transitions are not new model entrances.
    const bool preparing_entrance =
        state.current_job && state.current_job->current_layer == 0 &&
        state.current_job->lifecycle == ServingJobLifecycle::AwaitingController;
    const bool published_ready =
        state.current_job && state.current_operation &&
        state.current_job->lifecycle == ServingJobLifecycle::OperationReady;
    if ((!preparing_entrance && !published_ready) ||
        state.continuation_paused || state.blocked_on_kv_capacity ||
        (for_successors &&
         (!state.prefill_successors.empty() ||
          prefill_successor_candidate(state, limits.max_packed_rows))) ||
        std::any_of(unit_start_allocation_scratch_.begin(),
                    unit_start_allocation_scratch_.end(),
                    [&](const auto &entry) { return entry.request() == request; }))
      continue;
    if (state.current_job->token_count > limits.max_packed_rows)
      continue;
    if (unit_start_allocation_scratch_.size() ==
        unit_start_allocation_scratch_.capacity())
      scheduler_invariant_fault();
    unit_start_allocation_scratch_.emplace_back(
        request, state.current_job->token_count,
        state.current_job->token_count);
  }
  return queued_proposals;
}

// Assign whole requests to physical row budgets before sharing spare rows.
// Existing jobs retain their exact ranges. The partition only determines
// widths, so an unavailable peer cannot hold a ready cohort's progress.
void ServingSchedulerCore::distribute_unit_start_rows(
    const ServingDeviceRoundLimits &limits,
    std::span<const ServingUnitStart> fixed_starts,
    ServingExternalRowReservation external, bool forming_gpu_plan) {
  if (gpu_cohort_rows_enabled_ && !forming_gpu_plan) {
    for (auto &entry : unit_start_allocation_scratch_) {
      if (!entry.remaining())
        continue; // Already authorized ranges are immutable, including pauses.
      const int share = gpu_cohort_rows_for(entry.request());
      entry.add_up_to(std::max(0, share - entry.rows()));
      if (cohort_plan_checks_enabled() && entry.remaining() &&
          entry.rows() != share) {
        const ProcessFatalContextValue detail[]{
            {"request", entry.request().value},
            {"planned_rows", static_cast<std::uint64_t>(share)},
            {"actual_rows", static_cast<std::uint64_t>(entry.rows())}};
        process_fatal_invariant_with_context("cohort-plan GPU row quota mismatch", detail);
      }
    }
    return;
  }
  if (external.rows < external.members)
    scheduler_invariant_fault();
  std::size_t minimum_rows = external.rows;
  for (const auto &unit : fixed_starts) {
    unit.validate();
    minimum_rows = checked_add(minimum_rows,
                               static_cast<std::size_t>(unit.token_count));
  }
  for (const auto &entry : unit_start_allocation_scratch_)
    minimum_rows = checked_add(minimum_rows,
                               static_cast<std::size_t>(entry.rows()));
  const auto selected = checked_add(
      checked_add(fixed_starts.size(), unit_start_allocation_scratch_.size()),
      external.members);
  const auto rows_per_cohort = static_cast<std::size_t>(limits.max_packed_rows);
  const auto members_per_cohort =
      std::min(rows_per_cohort, static_cast<std::size_t>(limits.max_jobs));
  const auto flexible_prefills = static_cast<std::size_t>(std::count_if(
      unit_start_allocation_scratch_.begin(), unit_start_allocation_scratch_.end(),
      [](const auto &entry) { return entry.remaining() > 0; }));
  const auto planned_cohorts = std::max({
      checked_ceil_div(selected, members_per_cohort),
      checked_ceil_div(minimum_rows, rows_per_cohort),
      std::min(flexible_prefills, limits.minimum_prefill_cohorts)});
  if (forming_gpu_plan) {
    // Each prompt owns its entire entrance. Only new decodes share
    // capacity with completed CPU returns.
    std::size_t group = 0;
    std::size_t decode_rows = 0, decode_members = 0;
    for (auto &entry : unit_start_allocation_scratch_) {
      if (!entry.decode())
        continue;
      if (decode_members && (
          decode_members + external.members >= members_per_cohort ||
          decode_rows + external.rows + entry.rows() > rows_per_cohort)) {
        ++group;
        decode_rows = decode_members = 0;
      }
      entry.assign_cohort(group);
      ++decode_members;
      decode_rows += entry.rows();
    }
    if (decode_members)
      ++group;
    for (auto &entry : unit_start_allocation_scratch_) {
      if (!entry.decode()) {
        entry.assign_cohort(group++);
        entry.add_up_to(entry.remaining());
      }
    }
    return;
  }
  if (!flexible_prefills && (!forming_gpu_plan || planned_cohorts == 1))
    return;
  const auto allocate_spare_rows = [&](std::size_t cohort, std::size_t spare_rows) {
    while (spare_rows) {
      const auto hungry = static_cast<std::size_t>(std::count_if(
          unit_start_allocation_scratch_.begin(), unit_start_allocation_scratch_.end(),
          [cohort](const auto &entry) {
            return entry.cohort() == cohort && entry.remaining() > 0;
          }));
      if (!hungry)
        break;
      const auto share = spare_rows / hungry;
      if (!share) {
        // Stable request IDs break ties without changing start FIFO order.
        std::optional<RequestId> previous;
        while (spare_rows) {
          UnitStartRowAllocation *next = nullptr;
          for (auto &entry : unit_start_allocation_scratch_)
            if (entry.cohort() == cohort && entry.remaining() &&
                (!previous || *previous < entry.request()) &&
                (!next || entry.request() < next->request()))
              next = &entry;
          if (!next)
            scheduler_invariant_fault();
          spare_rows -= next->add_up_to(1);
          previous = next->request();
        }
        break;
      }
      for (auto &entry : unit_start_allocation_scratch_)
        if (entry.cohort() == cohort && entry.remaining())
          spare_rows -= entry.add_up_to(static_cast<int>(
              std::min(share, static_cast<std::size_t>(entry.remaining()))));
    }
  };
  if (planned_cohorts == 1) {
    allocate_spare_rows(0, rows_per_cohort - minimum_rows);
    return;
  }

  unit_start_cohorts_.assign(planned_cohorts, {});
  const auto admit = [&](std::size_t rows, bool flexible_prefill = false,
                         bool pack_first = false) {
    rows = std::min(rows, rows_per_cohort);
    std::optional<std::size_t> selected_cohort;
    for (std::size_t index = 0; index < unit_start_cohorts_.size(); ++index) {
      const auto &candidate = unit_start_cohorts_[index];
      if (candidate.members >= members_per_cohort ||
          rows > rows_per_cohort - candidate.rows)
        continue;
      if (pack_first) {
        selected_cohort = index;
        break;
      }
      const auto order = [&](const UnitStartCohort &cohort) {
        return std::tuple{flexible_prefill ? cohort.flexible_prefills : 0,
                          cohort.members, cohort.rows};
      };
      if (!selected_cohort ||
          order(candidate) < order(unit_start_cohorts_[*selected_cohort]))
        selected_cohort = index;
    }
    // Frozen starts can require more groups than the aggregate lower bound.
    if (!selected_cohort) {
      selected_cohort = unit_start_cohorts_.size();
      unit_start_cohorts_.emplace_back();
    }
    auto &cohort = unit_start_cohorts_[*selected_cohort];
    cohort.rows += rows;
    ++cohort.members;
    cohort.flexible_prefills += flexible_prefill;
    return *selected_cohort;
  };
  for (const auto &unit : fixed_starts)
    admit(static_cast<std::size_t>(unit.token_count));
  unit_start_partition_order_.clear();
  // Pack the canonical decode roles together before distributing independent
  // prefills across the available devices. A one-row prefill still follows
  // the prefill role. Only capacity can spill decode rows into another group.
  const bool pack_decodes =
      forming_gpu_plan && gpu_cohort_decode_members_ <= members_per_cohort;
  for (auto &entry : unit_start_allocation_scratch_) {
    if (pack_decodes && entry.decode())
      entry.assign_cohort(admit(static_cast<std::size_t>(entry.rows()), false, true));
    else
      unit_start_partition_order_.push_back(&entry);
  }
  std::sort(unit_start_partition_order_.begin(), unit_start_partition_order_.end(),
            [](const auto *left, const auto *right) {
              if (left->rows() != right->rows())
                return left->rows() > right->rows();
              if ((left->remaining() == 0) != (right->remaining() == 0))
                return left->remaining() == 0;
              return left->request() < right->request();
            });
  for (auto *entry : unit_start_partition_order_) {
    const bool prefill = forming_gpu_plan ? !entry->decode() : entry->remaining() > 0;
    entry->assign_cohort(admit(static_cast<std::size_t>(entry->rows()), prefill));
  }
  // CPU continuations currently reserve one row per member. If a caller
  // reports additional rows, charge them to otherwise free row capacity.
  for (std::size_t member = 0; member < external.members; ++member)
    admit(1);
  auto extra_reserved = external.rows - external.members;
  for (std::size_t index = 0; index < unit_start_cohorts_.size(); ++index) {
    const auto spare = rows_per_cohort - unit_start_cohorts_[index].rows;
    const auto reserved = std::min(spare, extra_reserved);
    extra_reserved -= reserved;
    allocate_spare_rows(index, spare - reserved);
  }
}

// Allocate the complete bounded ready window before any new KV authorization.
// Physical cohorts later consume these immutable starts independently: a shared
// planning budget neither joins their completion nor waits for an absent peer.
std::size_t ServingSchedulerCore::poll_next_unit_starts_into(
    const ServingDeviceRoundLimits &limits,
    std::vector<ServingUnitStart> &starts,
    ServingExternalRowReservation external,
    std::span<const ServingUnitStart> frozen_window,
    UnitStartPreflight preflight, void *preflight_context) {
  limits.validate();
  const auto initial_size = starts.size();
  if (initial_size == starts.capacity() || unit_start_queue_.empty())
    return 0;
  unit_start_allocation_scratch_.clear();
  const auto queued_proposals = collect_queued_unit_rows(
      limits, starts.capacity() - initial_size, false, frozen_window);
  unit_start_allocation_scratch_.erase(
      std::remove_if(unit_start_allocation_scratch_.begin() + queued_proposals,
                     unit_start_allocation_scratch_.end(),
                     [&](const auto &entry) {
                       return std::any_of(starts.begin(), starts.end(),
                                          [&](const auto &unit) {
                                            return unit.request == entry.request();
                                          });
                     }),
      unit_start_allocation_scratch_.end());
  check_collected_entrance_rows(limits, starts, frozen_window, false);
  if (!gpu_cohort_plan_.generation)
    distribute_unit_start_rows(limits, starts, external);
  for (std::size_t index = 0; index < queued_proposals; ++index) {
    const auto &entry = unit_start_allocation_scratch_[index];
    auto result = try_start_queued_unit(entry.request(), entry.rows(),
                                        preflight, preflight_context);
    if (result.unit_start)
      starts.push_back(*result.unit_start);
    // Capacity-blocked work rotates through the canonical transition. Its
    // failure cannot consume an independently fitting ready peer's start.
  }
  return starts.size() - initial_size;
}

// Eligibility is shared by speculative row proposals and the authoritative
// successor transition. An unfinished predecessor is not itself a wait here.
bool ServingSchedulerCore::prefill_successor_is_eligible(
    const ServingRequestState &state) const {
  return state.current_job && state.prefill_successors.size() + 1 < prefill_pipeline_depth_ &&
         !state.prefill.images &&
         state.phase == ServingRequestPhase::Prefilling &&
         state.current_job->kind == ServingJobKind::PrefillChunk &&
         !state.blocked_on_kv_capacity && !state.continuation_paused &&
         reservation_.has_token_reservation(state.spec.request);
}

// The next prompt range starts after A's authorized end even before A becomes
// externally committed. The existing chunk planner owns clamping and positions.
std::optional<PrefillChunk> ServingSchedulerCore::prefill_successor_candidate(
    const ServingRequestState &state, int maximum_rows) const {
  if (!prefill_successor_is_eligible(state))
    return std::nullopt;
  auto ahead = state.prefill;
  ahead.committed_prompt_tokens = state.tail_job()->logical_token_end();
  return plan_next_prefill_chunk(
      ahead, {std::min(maximum_rows, prefill_config_.max_chunk_tokens)});
}

// This query is coordinator-local scratch work, not a second queue or an
// authorization. Every request contributes once, including an immutable B
// already selected by an earlier query/transition in the same live window.
std::optional<int> ServingSchedulerCore::plan_prefill_successor_rows(
    RequestId request, const ServingDeviceRoundLimits &limits,
    std::span<const ServingUnitStart> staged_starts,
    ServingExternalRowReservation external) {
  limits.validate();
  const auto target = active_requests_.find(request);
  if (target == active_requests_.end() || terminal_requests_.count(request))
    throw std::runtime_error("prefill successor request is not active");
  if (!prefill_successor_candidate(target->second, limits.max_packed_rows))
    return std::nullopt;
  if (gpu_cohort_plan_.generation) {
    const auto planned = planned_gpu_start(request, target->second.tail_job()->logical_token_end());
    return planned ? std::optional(planned->member->rows) : std::nullopt;
  }
  unit_start_allocation_scratch_.clear();
  if (staged_starts.size() > unit_start_allocation_scratch_.capacity())
    throw std::length_error("prefill successor staged window exceeds capacity");
  // Staged units can be later layers of A. In this future window that
  // request is represented by B, not excluded altogether or charged twice.
  // Independently staged jobs remain immutable entries in the same scratch.
  for (const auto &unit : staged_starts) {
    unit.validate();
    const auto &state = active_requests_.at(unit.request);
    if (!state.prefill_successors.empty() ||
        prefill_successor_candidate(state, limits.max_packed_rows))
      continue;
    unit_start_allocation_scratch_.emplace_back(
        unit.request, unit.token_count, unit.token_count);
  }
  collect_queued_unit_rows(limits, unit_start_allocation_scratch_.capacity(), true);
  for (const auto &[id, state] : active_requests_) {
    const auto chunk = prefill_successor_candidate(state, limits.max_packed_rows);
    // Published ready operations have left the unit-start FIFO. They still
    // contribute immutable rows, whereas running providers are dependencies
    // and must not reserve a share for work that is not ready yet.
    const bool ready_current =
        !chunk && state.prefill_successors.empty() && state.current_job &&
        state.current_job->lifecycle == ServingJobLifecycle::OperationReady &&
        !state.continuation_paused && !state.blocked_on_kv_capacity;
    if (!chunk && state.prefill_successors.empty() && !ready_current)
      continue;
    if (std::any_of(unit_start_allocation_scratch_.begin(),
                    unit_start_allocation_scratch_.end(),
                    [&](const auto &entry) { return entry.request() == id; }))
      continue;
    if (unit_start_allocation_scratch_.size() ==
        unit_start_allocation_scratch_.capacity())
      break;
    const auto fixed_rows = !state.prefill_successors.empty()
                                ? state.tail_job()->token_count
                                : ready_current ? state.current_job->token_count : 0;
    if (fixed_rows > limits.max_packed_rows)
      continue;
    unit_start_allocation_scratch_.emplace_back(
        id, fixed_rows ? fixed_rows : 1,
        fixed_rows ? fixed_rows : chunk->token_count);
  }
  check_collected_entrance_rows(limits, {}, {}, true);
  distribute_unit_start_rows(limits, {}, external);
  for (const auto &entry : unit_start_allocation_scratch_)
    if (entry.request() == request)
      return entry.rows();
  return std::nullopt;
}

std::optional<ServingUnitStart>
ServingSchedulerCore::try_prepare_prefill_successor(
    RequestId request, int prefill_row_limit, UnitStartPreflight preflight,
    void *preflight_context) {
  const auto it = active_requests_.find(request);
  if (it == active_requests_.end() || terminal_requests_.count(request))
    throw std::runtime_error("prefill successor request is not active");
  const auto &state = it->second;
  if (!prefill_successor_is_eligible(state))
    throw std::logic_error("prefill successor cannot be prepared now");
  if (prefill_row_limit < 0)
    throw std::invalid_argument("prefill successor row limit is negative");
  const auto planned = planned_gpu_start(request, state.tail_job()->logical_token_end());
  if (gpu_cohort_plan_.generation && !planned)
    return std::nullopt;
  const int rows = planned ? planned->member->rows :
      prefill_row_limit ? prefill_row_limit : prefill_config_.max_chunk_tokens;
  const auto chunk = prefill_successor_candidate(state, rows);
  if (!chunk)
    return std::nullopt;
  if (cohort_plan_checks_enabled() && !separate_cpu_kv_cohorts_ &&
      planned && state.tail_job()->gpu_entrance_entered && gpu_cohort_gpu_only_ && !gpu_plan_cpu_returns_.members && !gpu_plan_cpu_returns_.rows &&
      pending_gpu_cohort_members(planned->entrance).front().kind == ServingJobKind::PrefillChunk) {
    for (const auto &prefix : pending_gpu_cohorts_) {
      if (!prefix.awaiting_prefill)
        continue;
      const auto spare = confirmed_decode_prefix_spare_rows(
          prefix, static_cast<int>(gpu_plan_rows_), gpu_plan_member_limit_);
      const auto eligible = spare ? prefill_successor_candidate(state, spare) : std::nullopt;
      if (!eligible || eligible->logical_token_begin != chunk->logical_token_begin)
        continue;
      const ProcessFatalContextValue context[]{
          {"request", request.value}, {"prefill_begin", static_cast<std::uint64_t>(chunk->logical_token_begin)},
          {"prefill_rows", static_cast<std::uint64_t>(chunk->token_count)},
          {"decode_plan", prefix.entrance.plan}, {"spare_rows", static_cast<std::uint64_t>(spare)}};
      process_fatal_invariant_with_context(
          "cohort-plan successor bypassed a confirmed decode prefix", context);
    }
  }
  const auto next_job_id = checked::try_add(next_job_id_, std::uint64_t{1});
  if (!next_job_id)
    throw std::runtime_error("job id exhausted");
  ServingJob job{{next_job_id_},
                 request,
                 state.request_epoch,
                 state.spec.model_instance,
                 ServingJobKind::PrefillChunk,
                 ServingJobLifecycle::AwaitingController,
                 0,
                 chunk->logical_token_begin,
                 chunk->token_count,
                 chunk->logical_token_end()};
  job.unit_sequence = state.spec.unit_sequence;
  job.layer_count = state.spec.layer_count;
  if (planned) {
    if (planned->member->epoch != state.request_epoch ||
        planned->member->kind != job.kind || planned->member->rows != job.token_count)
      scheduler_invariant_fault();
    job.gpu_entrance = planned->entrance;
  } else if (job.unit_sequence == ServingUnitSequenceKind::CanonicalModel) {
    job.gpu_entrance = gpu_resident_planned_cohort(request);
  }
  job.validate();
  ServingRequestState next = state;
  next.prefill_successors.push_back({job, {}, {}});
  next.validate();
  auto unit = make_unit_start(job);
  const auto capacity =
      reservation_.try_ensure_ahead_token_capacity(request, chunk->logical_token_end());
  if (capacity == ServingTokenReservationStatus::TransientCapacityExceeded)
    return std::nullopt;
  if (capacity == ServingTokenReservationStatus::PermanentCapacityExceeded)
    throw std::runtime_error("prefill successor exceeds KV token capacity");
  if (preflight && !preflight(preflight_context, unit))
    return std::nullopt;
  it->second = std::move(next);
  next_job_id_ = next_job_id.value();
  return unit;
}

void ServingSchedulerCore::abandon_prefill_successor(
    const ServingUnitStart &unit) {
  unit.validate();
  const auto it = active_requests_.find(unit.request);
  if (it == active_requests_.end() || it->second.prefill_successors.empty())
    throw std::runtime_error("prefill successor abandon identity mismatch");
  auto &state = it->second;
  const auto &tail = state.prefill_successors.back();
  if (!same_unit(unit, *tail.job) || tail.operation || tail.settled_operation ||
      tail.job->current_layer != 0 ||
      tail.job->lifecycle != ServingJobLifecycle::AwaitingController)
    throw std::runtime_error("prefill successor abandon identity mismatch");
  state.prefill_successors.pop_back();
  state.validate();
}

ServingUnitStart ServingSchedulerCore::withdraw_unsubmitted_prefill(
    const ServingOperation &operation) noexcept {
  const auto found = active_requests_.find(operation.request);
  if (found == active_requests_.end())
    scheduler_invariant_fault();
  auto &state = found->second;
  auto *successor = state.find_successor(operation.job);
  auto &job = successor ? successor->job : state.current_job;
  auto &published = successor ? successor->operation : state.current_operation;
  auto &settled = successor ? successor->settled_operation : state.settled_operation;
  if (!job || !published || settled || !same_operation(*published, operation) ||
      job->kind != ServingJobKind::PrefillChunk ||
      job->unit_sequence != ServingUnitSequenceKind::CanonicalModel ||
      job->current_layer > 1 ||
      operation.execution_domain != ServingExecutionDomain::Cpu)
    scheduler_invariant_fault();
  if (job->lifecycle == ServingJobLifecycle::OperationReady && !successor) {
    const auto queued = std::find(cpu_ready_queue_.begin(), cpu_ready_queue_.end(),
                                  operation.request);
    if (queued == cpu_ready_queue_.end())
      scheduler_invariant_fault();
    cpu_ready_queue_.erase(queued);
  } else if (job->lifecycle != ServingJobLifecycle::OperationRunning) {
    scheduler_invariant_fault();
  }
  published.reset();
  job->current_layer = 0;
  job->lifecycle = ServingJobLifecycle::AwaitingController;
  if (!successor)
    state.ready_sequence = 0;
  state.validate();
  return make_unit_start(*job);
}

namespace {
ServingOperation make_serving_operation(const ServingUnitStart &unit,
                                        const PendingModelOperation &pending,
                                        ServingExecutionDomain domain,
                                        std::uint64_t operation_id) {
  unit.validate();
  validate_serving_execution_domain(domain);
  if (!pending.sequence.is_valid() || !pending.unit_identity.is_valid() ||
      pending.unit_identity != unit.unit_identity ||
      pending.unit_identity.request_id.raw_id() != unit.request.value)
    throw std::runtime_error("publication model identity mismatch");
  ServingOperation op{{operation_id},
                      unit.job,
                      unit.request,
                      unit.request_epoch,
                      unit.model_instance,
                      unit.job_kind,
                      to_serving_yielded_operation_kind(pending.kind),
                      domain,
                      unit.layer_index,
                      unit.unit_identity,
                      pending.sequence,
                      unit.logical_token_begin,
                      unit.token_count,
                      unit.required_kv_tokens,
                      unit.unit_kind,
                      unit.model_layer_index,
                      unit.unit_sequence,
                      unit.model_layer_count};
  op.validate();
  return op;
}
} // namespace

ServingOperation ServingSchedulerCore::publish_current_unit_operation(
    const ServingUnitStart &unit, const PendingModelOperation &pending,
    ServingExecutionDomain domain) {
  unit.validate();
  validate_serving_execution_domain(domain);
  auto it = active_requests_.find(unit.request);
  if (it == active_requests_.end())
    throw std::runtime_error("publication request is not active");
  const auto &state = it->second;
  if (!state.current_job || !same_unit(unit, *state.current_job) ||
      state.current_job->lifecycle != ServingJobLifecycle::AwaitingController ||
      state.current_operation)
    throw std::runtime_error("publication unit/lifecycle mismatch");
  try {
    state.validate();
  } catch (...) {
    scheduler_invariant_fault();
  }
  if (terminal_requests_.count(unit.request))
    scheduler_invariant_fault();
  validate_request_ready_membership(unit.request, state);
  if (next_operation_id_ == std::numeric_limits<uint64_t>::max())
    throw std::runtime_error("operation id exhausted");
  if (domain == ServingExecutionDomain::Device &&
      next_ready_sequence_ == std::numeric_limits<uint64_t>::max())
    throw std::runtime_error("device ready sequence exhausted");
  auto op = make_serving_operation(unit, pending, domain, next_operation_id_);
  const auto compatibility = op.compatibility_key();
  ServingRequestState next = state;
  next.settled_operation.reset();
  next.current_job->lifecycle = ServingJobLifecycle::OperationReady;
  next.current_operation = op;
  if (domain == ServingExecutionDomain::Device)
    next.ready_sequence = next_ready_sequence_;
  next.validate();

  std::map<int, std::map<DeviceRoundCompatibilityKey, std::vector<RequestId>>>
      prepared_layer;
  std::map<DeviceRoundCompatibilityKey, std::vector<RequestId>> prepared_bucket;
  if (domain == ServingExecutionDomain::Cpu) {
    if (cpu_ready_queue_.size() == cpu_ready_queue_.capacity())
      scheduler_invariant_fault();
  } else {
    auto layer_it = device_ready_queues_.find(unit.layer_index);
    if (layer_it == device_ready_queues_.end()) {
      auto &queue = prepared_layer[unit.layer_index][compatibility];
      queue.reserve(1);
    } else {
      auto bucket_it = layer_it->second.find(compatibility);
      if (bucket_it == layer_it->second.end()) {
        auto &queue = prepared_bucket[compatibility];
        queue.reserve(1);
      } else {
        if (bucket_it->second.size() == bucket_it->second.max_size())
          throw std::length_error("Device ready queue capacity exhausted");
        bucket_it->second.reserve(bucket_it->second.size() + 1);
      }
    }
  }
  [&]() noexcept {
    if (domain == ServingExecutionDomain::Cpu) {
      cpu_ready_queue_.push_back(unit.request);
    } else {
      auto layer_it = device_ready_queues_.find(unit.layer_index);
      if (layer_it == device_ready_queues_.end()) {
        auto node = prepared_layer.extract(unit.layer_index);
        auto inserted = device_ready_queues_.insert(std::move(node));
        if (!inserted.inserted)
          scheduler_invariant_fault();
        layer_it = inserted.position;
      }
      auto bucket_it = layer_it->second.find(compatibility);
      if (bucket_it == layer_it->second.end()) {
        auto node = prepared_bucket.extract(compatibility);
        auto inserted = layer_it->second.insert(std::move(node));
        if (!inserted.inserted)
          scheduler_invariant_fault();
        bucket_it = inserted.position;
      }
      bucket_it->second.push_back(unit.request);
    }
    it->second = std::move(next);
    ++next_operation_id_;
    if (domain == ServingExecutionDomain::Device)
      ++next_ready_sequence_;
  }();
  return op;
}

ServingOperation ServingSchedulerCore::start_prefill_successor_operation(
    const ServingUnitStart &unit, const PendingModelOperation &pending,
    ServingExecutionDomain domain) {
  unit.validate();
  const auto it = active_requests_.find(unit.request);
  const auto *expected = it == active_requests_.end()
      ? nullptr : it->second.find_successor(unit.job);
  if (!expected || terminal_requests_.count(unit.request) ||
      !it->second.current_job || !same_unit(unit, *expected->job) ||
      expected->job->lifecycle != ServingJobLifecycle::AwaitingController ||
      expected->operation || expected->settled_operation ||
      expected->job->current_layer + 1 >= expected->job->unit_count())
    throw std::runtime_error("prefill successor operation is not ready");
  if (next_operation_id_ == std::numeric_limits<std::uint64_t>::max())
    throw std::runtime_error("operation id exhausted");
  auto op = make_serving_operation(unit, pending, domain, next_operation_id_);
  ServingRequestState next = it->second;
  auto &successor = *next.find_successor(unit.job);
  successor.job->lifecycle = ServingJobLifecycle::OperationRunning;
  successor.operation = op;
  next.validate();
  validate_request_ready_membership(unit.request, it->second);
  it->second = std::move(next);
  ++next_operation_id_;
  return op;
}

ServingUnitStart ServingSchedulerCore::advance_prefill_successor_unit(
    const ServingUnitStart &completed_unit) {
  completed_unit.validate();
  const auto it = active_requests_.find(completed_unit.request);
  const auto *expected = it == active_requests_.end()
      ? nullptr : it->second.find_successor(completed_unit.job);
  if (!expected || !same_unit(completed_unit, *expected->job) ||
      expected->job->lifecycle != ServingJobLifecycle::AwaitingController ||
      expected->operation || !expected->settled_operation ||
      expected->job->current_layer + 1 >= expected->job->unit_count())
    throw std::runtime_error("prefill successor unit cannot advance");
  ServingRequestState next = it->second;
  auto &successor = *next.find_successor(completed_unit.job);
  successor.settled_operation.reset();
  ++successor.job->current_layer;
  next.validate();
  auto unit = make_unit_start(*successor.job);
  it->second = std::move(next);
  return unit;
}

ServingSchedulerPollResult ServingSchedulerCore::poll_next_cpu_operation() {
  auto round = poll_next_cpu_round({1, std::numeric_limits<int>::max()});
  if (round.status != ServingDeviceRoundPollStatus::RoundReady)
    return {waiting_status(), std::nullopt};
  return {ServingSchedulerPollStatus::OperationReady,
          round.round->members.front().operation};
}

std::optional<ServingOperation>
ServingSchedulerCore::try_claim_exact_cpu_operation(
    const ServingOperation &expected) {
  expected.validate();
  const auto found = active_requests_.find(expected.request);
  if (found == active_requests_.end() ||
      terminal_requests_.count(expected.request) ||
      !found->second.current_job || !found->second.current_operation ||
      found->second.current_job->lifecycle !=
          ServingJobLifecycle::OperationReady ||
      found->second.current_operation->execution_domain !=
          ServingExecutionDomain::Cpu ||
      !same_operation(*found->second.current_operation, expected))
    return std::nullopt;
  const auto queued = std::find(cpu_ready_queue_.begin(),
                                cpu_ready_queue_.end(), expected.request);
  if (queued == cpu_ready_queue_.end() ||
      std::find(std::next(queued), cpu_ready_queue_.end(), expected.request) !=
          cpu_ready_queue_.end())
    scheduler_invariant_fault();
  const auto claimed = *found->second.current_operation;
  found->second.current_job->lifecycle = ServingJobLifecycle::OperationRunning;
  found->second.ready_sequence = 0;
  cpu_ready_queue_.erase(queued);
  return claimed;
}

void ServingSchedulerCore::requeue_claimed_exact_cpu_operation(
    const ServingOperation &expected) noexcept {
  const auto found = active_requests_.find(expected.request);
  if (found == active_requests_.end() ||
      terminal_requests_.count(expected.request) ||
      !found->second.current_job || !found->second.current_operation ||
      found->second.current_job->lifecycle !=
          ServingJobLifecycle::OperationRunning ||
      found->second.current_operation->execution_domain !=
          ServingExecutionDomain::Cpu ||
      !same_operation(*found->second.current_operation, expected) ||
      cpu_ready_queue_.size() == cpu_ready_queue_.capacity() ||
      std::find(cpu_ready_queue_.begin(), cpu_ready_queue_.end(),
                expected.request) != cpu_ready_queue_.end())
    scheduler_invariant_fault();
  found->second.current_job->lifecycle = ServingJobLifecycle::OperationReady;
  cpu_ready_queue_.push_back(expected.request);
}

std::optional<ServingOperation>
ServingSchedulerCore::next_cpu_ready_operation(
    std::span<const RequestId> unavailable) const {
  for (const auto id : cpu_ready_queue_) {
    const auto it = active_requests_.find(id);
    if (it == active_requests_.end() || terminal_requests_.count(id) ||
        !it->second.current_job || !it->second.current_operation ||
        it->second.current_job->lifecycle != ServingJobLifecycle::OperationReady ||
        it->second.current_operation->execution_domain != ServingExecutionDomain::Cpu)
      scheduler_invariant_fault();
    if (std::find(unavailable.begin(), unavailable.end(), id) == unavailable.end())
      return *it->second.current_operation;
  }
  return std::nullopt;
}

// Inspect only published operation readiness; a matching prompt or an active
// callback is not a reason to withhold independent GPU work.
bool ServingSchedulerCore::has_cpu_ready_unit(
    ServingJobKind role, std::optional<std::uint64_t> unit_index) const {
  return std::any_of(
      cpu_ready_queue_.begin(), cpu_ready_queue_.end(), [&](RequestId request) {
        const auto &state = active_requests_.at(request);
        return state.current_operation &&
               state.current_operation->job_kind == role &&
               (!unit_index ||
                state.current_operation->unit_identity.unit_index == *unit_index);
      });
}

ServingCpuRoundPollResult ServingSchedulerCore::poll_next_cpu_round(
    const ServingDeviceRoundLimits &limits) {
  ServingCpuRound round;
  if (limits.max_jobs > 0)
    round.members.reserve(std::min(cpu_ready_queue_.size(),
                                   static_cast<std::size_t>(limits.max_jobs)));
  const auto status = poll_next_cpu_round_into(limits, round);
  if (status != ServingDeviceRoundPollStatus::RoundReady)
    return {status, std::nullopt};
  return {status, std::move(round)};
}

ServingDeviceRoundPollStatus ServingSchedulerCore::poll_next_cpu_round_into(
    const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
    bool require_uniform_rows, ServingJobPacking packing) {
  return poll_cpu_round_into(limits, round, CpuRoundSelectionPolicy::FifoHead,
                             CpuRoundCompleteness::Any, require_uniform_rows,
                             true, packing);
}

ServingDeviceRoundPollStatus
ServingSchedulerCore::poll_stage_maximal_cpu_round_into(
    const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
    bool require_uniform_rows, ServingJobPacking packing) {
  return poll_cpu_round_into(
      limits, round, CpuRoundSelectionPolicy::LargestUsefulCohort,
      CpuRoundCompleteness::Any, require_uniform_rows, true, packing);
}

ServingDeviceRoundPollStatus
ServingSchedulerCore::preview_stage_maximal_cpu_round_into(
    const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
    bool require_uniform_rows, ServingJobPacking packing) {
  return poll_cpu_round_into(
      limits, round, CpuRoundSelectionPolicy::LargestUsefulCohort,
      CpuRoundCompleteness::Any, require_uniform_rows, false, packing);
}

ServingDeviceRoundPollStatus
ServingSchedulerCore::poll_stage_maximal_cpu_round_for_members_into(
    const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
    std::span<const RequestId> members, std::optional<std::size_t> unit_index,
    bool require_uniform_rows, ServingJobPacking packing,
    std::span<const ServingUnitStart> exact_starts) {
  if (members.empty())
    return ServingDeviceRoundPollStatus::InvalidLimits;
  return poll_cpu_round_into(
      limits, round, CpuRoundSelectionPolicy::LargestUsefulCohort,
      CpuRoundCompleteness::Any, require_uniform_rows, true, packing, members,
      unit_index, exact_starts);
}

ServingDeviceRoundPollStatus
ServingSchedulerCore::preview_stage_maximal_cpu_round_for_members_into(
    const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
    std::span<const RequestId> members, std::optional<std::size_t> unit_index,
    bool require_uniform_rows, ServingJobPacking packing,
    std::span<const ServingUnitStart> exact_starts) {
  if (members.empty())
    return ServingDeviceRoundPollStatus::InvalidLimits;
  return poll_cpu_round_into(
      limits, round, CpuRoundSelectionPolicy::LargestUsefulCohort,
      CpuRoundCompleteness::Any, require_uniform_rows, false, packing, members,
      unit_index, exact_starts);
}

ServingDeviceRoundPollStatus
ServingSchedulerCore::poll_saturated_stage_maximal_cpu_round_into(
    const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
    bool require_uniform_rows, ServingJobPacking packing) {
  return poll_cpu_round_into(
      limits, round, CpuRoundSelectionPolicy::LargestUsefulCohort,
      CpuRoundCompleteness::SaturatedOnly, require_uniform_rows, true, packing);
}

ServingDeviceRoundPollStatus ServingSchedulerCore::preview_cpu_round_into(
    const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
    bool saturated_only, bool require_uniform_rows, ServingJobPacking packing) {
  return poll_cpu_round_into(
      limits, round,
      saturated_only ? CpuRoundSelectionPolicy::LargestUsefulCohort
                     : CpuRoundSelectionPolicy::FifoHead,
      saturated_only ? CpuRoundCompleteness::SaturatedOnly
                     : CpuRoundCompleteness::Any,
      require_uniform_rows, false, packing);
}

// Select and optionally detach one CPU-ready cohort without publishing a
// partial claim. The WAVE policy compares complete bounded bucket payloads;
// the legacy policy retains FIFO-head compatibility for existing callers.
ServingDeviceRoundPollStatus ServingSchedulerCore::poll_cpu_round_into(
    const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
    CpuRoundSelectionPolicy policy, CpuRoundCompleteness completeness,
    bool require_uniform_rows, bool detach, ServingJobPacking packing,
    std::span<const RequestId> authorized_members,
    std::optional<std::size_t> authorized_unit,
    std::span<const ServingUnitStart> exact_starts) {
  try {
    limits.validate();
  } catch (...) {
    return ServingDeviceRoundPollStatus::InvalidLimits;
  }
  const auto compatible = [&](const auto &left, const auto &right) {
    return packing == ServingJobPacking::TokenRows
               ? left.same_physical_operation(right)
               : left == right;
  };
  if (cpu_ready_queue_.empty())
    return ServingDeviceRoundPollStatus::NoReadyWork;
  const auto required_capacity = std::min(
      cpu_ready_queue_.size(), static_cast<std::size_t>(limits.max_jobs));
  if (!round.members.empty() || round.members.capacity() < required_capacity)
    return ServingDeviceRoundPollStatus::InvalidLimits;
  const auto validate = [&](RequestId id) -> const ServingRequestState & {
    const auto it = active_requests_.find(id);
    if (it == active_requests_.end() || terminal_requests_.count(id) ||
        !it->second.current_job || !it->second.current_operation ||
        it->second.current_job->lifecycle !=
            ServingJobLifecycle::OperationReady ||
        it->second.current_operation->execution_domain !=
            ServingExecutionDomain::Cpu)
      scheduler_invariant_fault();
    return it->second;
  };
  const auto authorized = [&](RequestId id,
                              const ServingRequestState &state) noexcept {
    return (authorized_members.empty() ||
            std::find(authorized_members.begin(), authorized_members.end(), id) !=
                authorized_members.end()) &&
           (!authorized_unit ||
            state.current_operation->unit_identity.unit_index == *authorized_unit) &&
            (exact_starts.empty() ||
             std::any_of(exact_starts.begin(), exact_starts.end(),
                         [&](const ServingUnitStart &start) {
                           return start.request == id &&
                                  start.logical_token_begin ==
                                      state.current_operation
                                          ->logical_token_begin;
                         }));
  };
  for (auto it = cpu_ready_queue_.begin(); it != cpu_ready_queue_.end(); ++it)
    if (std::find(cpu_ready_queue_.begin(), it, *it) != it)
      scheduler_invariant_fault();
  const auto member_rows = [](const ServingRequestState &state) noexcept {
    return state.current_operation->job_kind == ServingJobKind::DecodeStep
               ? 1
               : state.current_operation->token_count;
  };
  const bool planned_entrances = packing == ServingJobPacking::TokenRows &&
      (gpu_cohort_plan_.generation || (gpu_cohort_rows_enabled_ && gpu_cohort_gpu_only_ &&
                                      gpu_cohort_has_distinct_entrances_));
  const bool prefer_alternating_entrances =
      packing == ServingJobPacking::TokenRows &&
      (separate_gpu_prefill_entrances_ || gpu_cohort_rows_enabled_ ||
       gpu_cohort_plan_.generation) && !previous_entrance_.empty();
  const auto entrance_cohort = [&](const ServingRequestState &state) {
    if (packing != ServingJobPacking::TokenRows ||
        state.current_operation->unit_kind != ModelExecutionUnitKind::Embedding)
      return ServingGpuEntrance{};
    return state.current_job->gpu_entrance;
  };
  // LargestUsefulCohort can choose an entrance even when the FIFO head
  // belongs to a later layer. Partition each candidate during scoring and
  // materialization. An immutable entrance already owns its partition.
  using EntranceBucket = std::pair<std::optional<RequestId>, bool>;
  const auto split_entrance = [&](const ServingRequestState &state) -> EntranceBucket {
    if (packing != ServingJobPacking::TokenRows ||
        state.current_operation->unit_kind != ModelExecutionUnitKind::Embedding)
      return {};
    const auto entrance = entrance_cohort(state);
    if (entrance && (!separate_cpu_kv_cohorts_ ||
                     !pending_gpu_cohort_members(entrance).empty()))
      return {};
    const bool prefill = state.current_operation->job_kind == ServingJobKind::PrefillChunk;
    if (separate_cpu_kv_cohorts_) {
      const auto cpu = std::binary_search(limits.cpu_kv_entrances.begin(),
                                          limits.cpu_kv_entrances.end(), state.spec.request);
      return {prefill ? state.spec.request : RequestId{}, cpu};
    }
    if (separate_gpu_prefill_entrances_ && prefill)
      return {state.spec.request, false};
    if (!gpu_cohort_rows_enabled_ && !gpu_cohort_plan_.generation)
      return {};
    return {prefill ? state.spec.request : RequestId{}, false};
  };
  // Estimates and materialization must choose the same member set. Preserve
  // FIFO whenever rows are uniform or the entire bucket fits. If heterogeneous
  // TokenRows overflow, anchor the oldest fitting member and fill its remaining
  // slots with widest fitting ranges; [1,1,3,3] then becomes [1,3] twice at M4.
  // All ranges are already authorized. No missing member is awaited or resized.
  bool incomplete_planned_bucket = false;
  const auto mixed_entrance_members =
      packing == ServingJobPacking::TokenRows && exact_starts.empty() &&
              gpu_resident_mixed_single_cohort_plan()
          ? unassigned_gpu_cohort_member_count() : std::size_t{0};
  const auto select_members = [&](const DeviceRoundCompatibilityKey &bucket_key,
                                  int bucket_layer, int uniform_rows,
                                  ServingGpuEntrance cohort,
                                  EntranceBucket split_bucket,
                                  ServingCpuRound *output) {
    const auto pending = std::ranges::find(pending_gpu_cohorts_, cohort, &PendingGpuCohort::entrance);
    if (pending != pending_gpu_cohorts_.end() && pending->awaiting_prefill) {
      incomplete_planned_bucket = true;
      return std::tuple{0, std::size_t{0}, false, false};
    }
    const auto fits_bucket = [&](std::size_t index) {
      const auto &state = validate(cpu_ready_queue_[index]);
      return authorized(cpu_ready_queue_[index], state) &&
             state.current_operation->layer_index == bucket_layer &&
             compatible(state.current_operation->compatibility_key(), bucket_key) &&
             entrance_cohort(state) == cohort &&
             split_entrance(state) == split_bucket &&
             (!require_uniform_rows || member_rows(state) == uniform_rows) &&
             member_rows(state) <= limits.max_packed_rows;
    };
    std::optional<std::size_t> anchor;
    int total_rows = 0;
    std::size_t total_members = 0;
    bool all_fit = true;
    for (std::size_t index = 0; index < cpu_ready_queue_.size(); ++index) {
      if (!fits_bucket(index))
        continue;
      const auto count = member_rows(validate(cpu_ready_queue_[index]));
      if (!anchor)
        anchor = index;
      ++total_members;
      if (count > limits.max_packed_rows - total_rows)
        all_fit = false;
      else if (all_fit)
        total_rows += count;
      if (total_members > static_cast<std::size_t>(limits.max_jobs))
        all_fit = false;
    }
    int rows = 0;
    std::size_t members = 0, selected_independent = 0;
    bool has_prefill = false, prompt_closed = false, repeats_prefill = false;
    bool current_mixed_entrance = mixed_entrance_members && !cohort;
    const auto take = [&](std::size_t index) {
      const auto &state = validate(cpu_ready_queue_[index]);
      const auto count = member_rows(state);
      current_mixed_entrance = current_mixed_entrance &&
          state.current_operation->unit_kind == ModelExecutionUnitKind::Embedding &&
          count <= gpu_cohort_rows_for(state.current_operation->request);
      if (packing == ServingJobPacking::TokenRows &&
          state.current_operation->unit_kind == ModelExecutionUnitKind::Embedding &&
          state.current_operation->job_kind == ServingJobKind::PrefillChunk) {
        prompt_closed = has_prefill || state.current_operation->logical_token_begin + count <
            state.prefill.prompt_token_count;
        has_prefill = true;
        const bool repeated = prefer_alternating_entrances &&
            was_in_previous_entrance(state.current_operation->request,
                                             state.current_operation->request_epoch);
        repeats_prefill |= repeated;
        selected_independent += !repeated;
      }
      if (output)
        output->members.push_back({*state.current_operation, rows, count});
      rows += count;
      ++members;
    };
    if (const auto expected = pending_gpu_cohort_members(cohort); !expected.empty()) {
      if (!all_fit || total_members != expected.size()) {
        incomplete_planned_bucket = true;
        return std::tuple{0, std::size_t{0}, false, false};
      }
      for (const auto &member : expected) {
        auto queued = std::find(cpu_ready_queue_.begin(), cpu_ready_queue_.end(), member.request);
        if (queued == cpu_ready_queue_.end())
          scheduler_invariant_fault();
        const auto index = static_cast<std::size_t>(std::distance(cpu_ready_queue_.begin(), queued));
        if (!fits_bucket(index))
          scheduler_invariant_fault();
        const auto &op = *validate(*queued).current_operation;
        if (op.request_epoch != member.epoch || !member.matches_token_begin(op.logical_token_begin) ||
            op.job_kind != member.kind || member_rows(validate(*queued)) != member.rows)
          scheduler_invariant_fault();
        take(index);
      }
      return std::tuple{rows, members, has_prefill, repeats_prefill};
    }
    // Only an unassigned entrance may be formed here. Published groups and
    // the single mixed plan above keep their exact membership. Preserve the
    // FIFO/widest-fit order of decode and independent prefills together: a
    // younger decode must not strand an older full-width prefill. Repeated
    // prefills follow only if every eligible independent peer was included.
    // B+A must not leave C outside and claim there was no disjoint bucket.
    // Both passes use the same mechanism for estimates and materialization,
    // without scratch or changes to an already authorized token range.
    const bool prioritize_independent = prefer_alternating_entrances && !cohort &&
        !mixed_entrance_members &&
        anchor && validate(cpu_ready_queue_[*anchor]).current_operation->unit_kind ==
                      ModelExecutionUnitKind::Embedding;
    // A short prompt can donate its remaining rows to a longer prompt.
    // Worker completion order can put that continuation first and close the
    // bucket prematurely. Visit a complete mixed entrance in plan order:
    // decode, finishing prompt, then continuation. Keep FIFO within a class.
    const bool ordered_mixed = current_mixed_entrance && all_fit &&
        total_members == mixed_entrance_members && anchor &&
        validate(cpu_ready_queue_[*anchor]).current_operation->unit_kind ==
            ModelExecutionUnitKind::Embedding;
    const auto priority = [&](std::size_t index) {
      const auto &op = *validate(cpu_ready_queue_[index]).current_operation;
      if (op.job_kind != ServingJobKind::PrefillChunk)
        return 0;
      if (ordered_mixed)
        return op.logical_token_begin + op.token_count ==
            validate(cpu_ready_queue_[index]).prefill.prompt_token_count ? 1 : 2;
      return was_in_previous_entrance(op.request, op.request_epoch) ? 1 : 0;
    };
    bool all_independent_selected = true;
    const int passes = ordered_mixed ? 3 : prioritize_independent ? 2 : 1;
    for (int pass = 0; pass < passes; ++pass) {
      if (pass == 1 && !all_independent_selected)
        break;
      const auto fits_pass = [&](std::size_t index) {
        return !(prompt_closed && (gpu_cohort_rows_enabled_ || gpu_cohort_plan_.generation) &&
                 validate(cpu_ready_queue_[index]).current_operation->job_kind ==
                     ServingJobKind::PrefillChunk) && fits_bucket(index) &&
            (passes == 1 || priority(index) == pass);
      };
      std::optional<std::size_t> pass_anchor;
      int pass_first_rows = 0, pass_total_rows = 0;
      std::size_t pass_members = 0, independent_members = 0;
      bool pass_heterogeneous = false, pass_all_fit = true;
      for (std::size_t index = 0; index < cpu_ready_queue_.size(); ++index) {
        if (!fits_pass(index))
          continue;
        const auto count = member_rows(validate(cpu_ready_queue_[index]));
        if (!pass_members)
          pass_first_rows = count;
        if (!pass_anchor && count <= limits.max_packed_rows - rows)
          pass_anchor = index;
        pass_heterogeneous |= count != pass_first_rows;
        ++pass_members;
        independent_members += validate(cpu_ready_queue_[index]).current_operation->job_kind ==
            ServingJobKind::PrefillChunk;
        if (count > limits.max_packed_rows - rows - pass_total_rows)
          pass_all_fit = false;
        else if (pass_all_fit)
          pass_total_rows += count;
        if (pass_members + members > static_cast<std::size_t>(limits.max_jobs))
          pass_all_fit = false;
      }
      const auto independent_before = selected_independent;
      const bool widest_fit = packing == ServingJobPacking::TokenRows &&
                              pass_heterogeneous && !pass_all_fit;
      if (!widest_fit) {
        for (std::size_t index = 0; index < cpu_ready_queue_.size(); ++index) {
          if (members == static_cast<std::size_t>(limits.max_jobs))
            break;
          if (fits_pass(index) &&
              member_rows(validate(cpu_ready_queue_[index])) <=
                  limits.max_packed_rows - rows)
            take(index);
        }
      } else if (pass_anchor && members < static_cast<std::size_t>(limits.max_jobs) &&
               member_rows(validate(cpu_ready_queue_[*pass_anchor])) <=
                   limits.max_packed_rows - rows) {
        take(*pass_anchor);
        std::optional<std::size_t> previous;
        int previous_rows = 0;
        while (members < static_cast<std::size_t>(limits.max_jobs) &&
               rows < limits.max_packed_rows) {
          std::optional<std::size_t> selected;
          int selected_count = 0;
          for (std::size_t index = 0; index < cpu_ready_queue_.size(); ++index) {
            if (index == *pass_anchor || !fits_pass(index))
              continue;
            const auto count = member_rows(validate(cpu_ready_queue_[index]));
            // Descending width/FIFO rank avoids selection scratch. Remaining
            // capacity only shrinks, so a previously rejected wider range can
            // never become fitting after a later selection.
            if ((previous && (count > previous_rows ||
                              (count == previous_rows && index <= *previous))) ||
                count > limits.max_packed_rows - rows)
              continue;
            if (!selected || count > selected_count) {
              selected = index;
              selected_count = count;
            }
          }
          if (!selected)
            break;
          take(*selected);
          previous = selected;
          previous_rows = selected_count;
        }
      }
      if (prioritize_independent && pass == 0)
        all_independent_selected = selected_independent - independent_before == independent_members;
    }
    // The oldest ready operation can belong to an earlier entrance or to
    // a later model layer. Enforce the current plan on each candidate before
    // comparing buckets, so an unrelated operation cannot qualify a subset.
    if (current_mixed_entrance && members && members != mixed_entrance_members) {
      incomplete_planned_bucket = true;
      if (output)
        output->members.clear();
      return std::tuple{0, std::size_t{0}, false, false};
    }
    if (output && !cohort && !has_prefill && packing == ServingJobPacking::TokenRows &&
        !output->members.empty() && cohort_plan_checks_enabled() &&
        output->members.front().operation.unit_kind == ModelExecutionUnitKind::Embedding &&
        rows < limits.max_packed_rows &&
        members < static_cast<std::size_t>(limits.max_jobs)) {
      output->total_packed_rows = rows;
      for (std::size_t index = 0; index < cpu_ready_queue_.size(); ++index)
        if (fits_bucket(index) && (!prioritize_independent ||
            all_independent_selected || priority(index) != 1))
          check_prefill_entrance_fill(*output, limits,
                                      *validate(cpu_ready_queue_[index]).current_operation);
    }
    return std::tuple{rows, members, has_prefill, repeats_prefill};
  };
  const auto head_it = std::find_if(
      cpu_ready_queue_.begin(), cpu_ready_queue_.end(), [&](RequestId id) {
        return authorized(id, validate(id));
      });
  if (head_it == cpu_ready_queue_.end())
    return ServingDeviceRoundPollStatus::NoReadyWork;
  const auto &head = validate(*head_it);
  const ServingRequestState *selected = &head;
  if (policy == CpuRoundSelectionPolicy::LargestUsefulCohort) {
    struct Candidate {
      const ServingRequestState *state = nullptr;
      int rows = 0;
      std::size_t members = 0;
      ServingGpuEntrance entrance;
    };
    Candidate best, best_without_repeats;
    Candidate best_prefill, best_disjoint_prefill;
    Candidate best_planned_decode, fresh_decode;
    const auto consider = [&](Candidate candidate, Candidate &current) {
      if (candidate.entrance && current.entrance.plan == candidate.entrance.plan &&
          !pending_gpu_cohort_members(candidate.entrance).empty()) {
        if (candidate.entrance.cohort < current.entrance.cohort)
          current = candidate;
        return;
      }
      if (!current.state || candidate.rows > current.rows ||
          (candidate.rows == current.rows &&
           (candidate.members > current.members ||
            (candidate.members == current.members &&
             candidate.state->ready_sequence < current.state->ready_sequence))))
        current = candidate;
    };
    bool fitting_bucket = false, independent_prefill_ready = false;
    for (std::size_t candidate_index = 0;
         candidate_index < cpu_ready_queue_.size(); ++candidate_index) {
      const auto &candidate = validate(cpu_ready_queue_[candidate_index]);
      if (!authorized(cpu_ready_queue_[candidate_index], candidate))
        continue;
      const auto candidate_key =
          candidate.current_operation->compatibility_key();
      const auto candidate_layer = candidate.current_operation->layer_index;
      const auto candidate_cohort = entrance_cohort(candidate);
      bool first_in_bucket = true;
      for (std::size_t prior = 0; prior < candidate_index; ++prior) {
        const auto &earlier = validate(cpu_ready_queue_[prior]);
        if (!authorized(cpu_ready_queue_[prior], earlier))
          continue;
        if (earlier.current_operation->layer_index == candidate_layer &&
            entrance_cohort(earlier) == candidate_cohort &&
            split_entrance(earlier) == split_entrance(candidate) &&
            compatible(earlier.current_operation->compatibility_key(),
                       candidate_key) &&
            (!require_uniform_rows ||
             member_rows(earlier) == member_rows(candidate))) {
          first_in_bucket = false;
          break;
        }
      }
      if (!first_in_bucket)
        continue;
      const auto [candidate_rows, candidate_members, has_prefill, repeats_prefill] =
          select_members(candidate_key, candidate_layer, member_rows(candidate),
                         candidate_cohort, split_entrance(candidate), nullptr);
      if (!candidate_members)
        continue;
      fitting_bucket = true;
      // Fullness is an opportunistic probe, not permission to repeat a
      // prefill ahead of a ready short peer. Preserve that peer's turn even
      // when only the later ordinary poll can materialize its partial group.
      independent_prefill_ready |=
          prefer_alternating_entrances && has_prefill && !repeats_prefill;
      if (completeness == CpuRoundCompleteness::SaturatedOnly &&
          candidate_members != static_cast<std::size_t>(limits.max_jobs) &&
          candidate_rows != limits.max_packed_rows)
        continue;
      const Candidate bucket{&candidate, candidate_rows, candidate_members, candidate_cohort};
      consider(bucket, best);
      const auto planned = pending_gpu_cohort_members(candidate_cohort);
      if (planned_entrances && !planned.empty() &&
          planned.front().kind != ServingJobKind::PrefillChunk) {
        consider(bucket, best_planned_decode);
        if (has_prefill ? !repeats_prefill
                        : std::ranges::none_of(planned, [&](const auto &member) {
                            return was_in_previous_entrance(member.request, member.epoch);
                          }))
          consider(bucket, fresh_decode);
      }
      if (planned_entrances && has_prefill) {
        consider(bucket, best_prefill);
        if (!repeats_prefill)
          consider(bucket, best_disjoint_prefill);
      }
      if (prefer_alternating_entrances && !repeats_prefill) {
        consider(bucket, best_without_repeats);
      }
    }
    if (!best.state)
      return fitting_bucket || incomplete_planned_bucket
          ? ServingDeviceRoundPollStatus::NoReadyWork
          : ServingDeviceRoundPollStatus::HeadJobOversized;
    // When another prefill entrance can run, exclude repeated entrances.
    // Already executing layers retain their usual row and age priority.
    selected = independent_prefill_ready ? best_without_repeats.state : best.state;
    if (!selected)
      return ServingDeviceRoundPollStatus::NoReadyWork;
    // Between new entrances, a ready prefill tail can have fewer rows than
    // a decode-only cohort. Prefer the actual prefill group and keep its
    // planned peers and widths. Already entered layer work has its own
    // selection turn, and an unpublished prefill adds no dependency.
    const auto *prefill = independent_prefill_ready
        ? best_disjoint_prefill.state : best_prefill.state;
    if (selected->current_operation->unit_kind == ModelExecutionUnitKind::Embedding) {
      // The decode prefix goes first once its exact inputs are ready. Ready
      // prefill remains eligible while any decode input is still missing.
      if (fresh_decode.state)
        selected = fresh_decode.state;
      else if (independent_prefill_ready && prefill)
        selected = prefill;
      else if (best_planned_decode.state)
        selected = best_planned_decode.state;
      else if (prefill)
        selected = prefill;
    }
  } else if (member_rows(head) > limits.max_packed_rows) {
    return ServingDeviceRoundPollStatus::HeadJobOversized;
  }
  round.layer_index = selected->current_operation->layer_index;
  round.total_packed_rows = std::get<0>(select_members(
      selected->current_operation->compatibility_key(), round.layer_index,
      member_rows(*selected), entrance_cohort(*selected), split_entrance(*selected), &round));
  if (round.members.empty() && incomplete_planned_bucket)
    return ServingDeviceRoundPollStatus::NoReadyWork;
  round.validate();
  if (detach)
    claim_cpu_round(round);
  return ServingDeviceRoundPollStatus::RoundReady;
}

// Revalidate every exact ready operation before making any member Running.
void ServingSchedulerCore::claim_cpu_round(
    const ServingCpuRound &round) noexcept {
  claim_cpu_round(round, nullptr);
}

// Validate the complete admitted cohort before changing ready authority. The
// preclaimed successor retains its existing running operation and must not
// remove a different current head of that request from the ready queue.
void ServingSchedulerCore::claim_cpu_round(
    const ServingCpuRound &round, const ServingOperation *preclaimed) noexcept {
  const auto already_claimed = [&](const auto &member) {
    return preclaimed && same_operation(member.operation, *preclaimed);
  };
  std::size_t preclaimed_members = 0;
  for (std::size_t index = 0; index < round.members.size(); ++index) {
    if (already_claimed(round.members[index])) {
      if (!is_exact_running_operation(round.members[index].operation))
        scheduler_invariant_fault();
      ++preclaimed_members;
      continue;
    }
    const auto id = round.members[index].operation.request;
    const auto found = active_requests_.find(id);
    if (found == active_requests_.end() || !found->second.current_job ||
        !found->second.current_operation ||
        found->second.current_job->lifecycle !=
            ServingJobLifecycle::OperationReady ||
        found->second.current_operation->execution_domain !=
            ServingExecutionDomain::Cpu)
      scheduler_invariant_fault();
    const auto &state = found->second;
    const auto queue_count =
        std::count(cpu_ready_queue_.begin(), cpu_ready_queue_.end(), id);
    if (queue_count != 1 || !same_operation(*state.current_operation,
                                            round.members[index].operation))
      scheduler_invariant_fault();
  }
  if (preclaimed && preclaimed_members != 1)
    scheduler_invariant_fault();
  [&]() noexcept {
    for (const auto &member : round.members) {
      if (already_claimed(member))
        continue;
      const auto id = member.operation.request;
      auto found = active_requests_.find(id);
      if (found == active_requests_.end())
        scheduler_invariant_fault();
      found->second.current_job->lifecycle =
          ServingJobLifecycle::OperationRunning;
      found->second.ready_sequence = 0;
    }
    const auto first_removed = std::remove_if(
        cpu_ready_queue_.begin(), cpu_ready_queue_.end(),
        [&](RequestId id) noexcept {
          return std::any_of(round.members.begin(), round.members.end(),
                             [&](const auto &member) {
                               return !already_claimed(member) &&
                                      member.operation.request == id;
                             });
        });
    cpu_ready_queue_.erase(first_removed, cpu_ready_queue_.end());
  }();
}

ServingPreparedCpuRequestPlan ServingSchedulerCore::prepare_cpu_request_plan(
    RequestId request,
    std::span<const PendingModelOperation> pending_operations) {
  return prepare_cpu_request_plan_impl(request, pending_operations,
                                       PreparedCpuRequestKind::InitialPrefill,
                                       0, false);
}

ServingPreparedCpuRequestPlan
ServingPreparedCpuRequestPlan::reserve_storage(std::size_t unit_count) {
  if (!unit_count)
    throw std::invalid_argument(
        "prepared CPU request storage requires at least one unit");
  ServingPreparedCpuRequestPlan plan;
  plan.units.reserve(unit_count);
  plan.operations.reserve(unit_count);
  return plan;
}

ServingPreparedCpuRequestPlan
ServingSchedulerCore::prepare_started_cpu_request_plan(
    const ServingUnitStart &first_unit,
    std::span<const PendingModelOperation> pending_operations) {
  first_unit.validate();
  return prepare_cpu_request_plan_impl(first_unit.request, pending_operations,
                                       PreparedCpuRequestKind::InitialPrefill,
                                       0, false, &first_unit);
}

ServingPreparedCpuRequestPlan
ServingSchedulerCore::prepare_started_cpu_request_plan(
    const ServingUnitStart &first_unit,
    std::span<const PendingModelOperation> pending_operations,
    ServingPreparedCpuRequestPlan storage) {
  first_unit.validate();
  return prepare_cpu_request_plan_impl(first_unit.request, pending_operations,
                                       PreparedCpuRequestKind::InitialPrefill,
                                       0, false, &first_unit, &storage);
}

ServingPreparedCpuRequestPlan
ServingSchedulerCore::prepare_started_prefill_successor_plan(
    const ServingUnitStart &first_unit,
    std::span<const PendingModelOperation> pending_operations,
    ServingPreparedCpuRequestPlan storage) {
  first_unit.validate();
  const auto found = active_requests_.find(first_unit.request);
  const auto *successor = found == active_requests_.end()
      ? nullptr : found->second.find_successor(first_unit.job);
  const auto *planned_job = successor ? &*successor->job
      : found != active_requests_.end() && found->second.current_job
        ? &*found->second.current_job : nullptr;
  if (found == active_requests_.end() ||
      terminal_requests_.count(first_unit.request) || !planned_job ||
      !same_unit(first_unit, *planned_job) ||
      planned_job->lifecycle != ServingJobLifecycle::AwaitingController ||
      (successor ? bool(successor->operation) : bool(found->second.current_operation)) ||
      first_unit.job_kind != ServingJobKind::PrefillChunk ||
      found->second.spec.unit_sequence !=
          ServingUnitSequenceKind::CanonicalModel ||
      first_unit.layer_index != 0 ||
      std::count(unit_start_queue_.begin(), unit_start_queue_.end(),
                 first_unit.request) != 0)
    throw std::invalid_argument(
        "successor semantic plan requires its exact unpublished first unit");
  auto &state = found->second;
  const auto unit_count = static_cast<std::size_t>(state.spec.layer_count + 2);
  if (pending_operations.size() != unit_count ||
      unit_count > std::numeric_limits<uint64_t>::max() - next_operation_id_ ||
      !storage.units.empty() || !storage.operations.empty() ||
      storage.next_unit != 0 || storage.request.value != 0 ||
      storage.request_epoch != 0 || storage.first_operation_id != 0 ||
      storage.operations_deferred || storage.first_unit_already_started ||
      storage.units.capacity() < unit_count ||
      storage.operations.capacity() < unit_count)
    throw std::invalid_argument("invalid successor semantic plan storage");
  storage.request = first_unit.request;
  storage.request_epoch = state.request_epoch;
  storage.job = *planned_job;
  storage.first_operation_id = next_operation_id_;
  storage.first_unit_already_started = true;
  for (std::size_t index = 0; index < unit_count; ++index) {
    storage.job.current_layer = static_cast<int>(index);
    auto unit = make_unit_start(storage.job);
    const auto &pending = pending_operations[index];
    if (!pending.sequence.is_valid() || !pending.unit_identity.is_valid() ||
        pending.unit_identity != unit.unit_identity)
      throw std::invalid_argument(
          "successor semantic plan model identity mismatch");
    storage.units.push_back(unit);
    storage.operations.push_back(
        make_serving_operation(unit, pending, ServingExecutionDomain::Cpu,
                               next_operation_id_ + index));
  }
  storage.job.current_layer = 0;
  next_operation_id_ += unit_count;
  return storage;
}

ServingPreparedCpuUnitClaim
ServingSchedulerCore::claim_prepared_prefill_successor_unit(
    ServingPreparedCpuRequestPlan &plan) {
  if (!plan.first_unit_already_started || plan.operations_deferred ||
      plan.next_unit >= plan.units.size() ||
      plan.operations.size() != plan.units.size())
    throw std::logic_error("successor semantic plan is exhausted");
  const auto found = active_requests_.find(plan.request);
  if (found == active_requests_.end() ||
      terminal_requests_.count(plan.request) ||
      found->second.request_epoch != plan.request_epoch)
    throw std::logic_error("successor semantic plan request is not live");
  auto &state = found->second;
  const auto index = plan.next_unit;
  const auto &unit = plan.units[index];
  const auto &operation = plan.operations[index];
  if (unit.job != plan.job.job ||
      operation.operation !=
          ServingOperationId{plan.first_operation_id + index} ||
      operation.execution_domain != ServingExecutionDomain::Cpu ||
      operation.unit_identity != unit.unit_identity)
    scheduler_invariant_fault();
  auto queued = std::find(unit_start_queue_.begin(), unit_start_queue_.end(),
                          plan.request);
  if (auto *successor = state.find_successor(unit.job)) {
    if (queued != unit_start_queue_.end() ||
        !same_unit(unit, *successor->job) ||
        successor->job->lifecycle != ServingJobLifecycle::AwaitingController ||
        successor->operation || successor->settled_operation ||
        successor->job->current_layer + 1 >= successor->job->unit_count())
      throw std::logic_error("successor semantic layer is not ready");
    successor->job->lifecycle = ServingJobLifecycle::OperationRunning;
    successor->operation = operation;
    state.validate();
    ++plan.next_unit;
    return {&unit, &*successor->operation, unit.token_count};
  }
  if (!state.current_job || !same_unit(unit, *state.current_job) ||
      state.current_operation ||
      (state.current_job->lifecycle !=
           ServingJobLifecycle::AwaitingController &&
       state.current_job->lifecycle != ServingJobLifecycle::AwaitingUnitStart))
    throw std::logic_error("promoted successor semantic layer is not ready");
  if (state.current_job->lifecycle == ServingJobLifecycle::AwaitingUnitStart) {
    if (queued == unit_start_queue_.end())
      scheduler_invariant_fault();
    unit_start_queue_.erase(queued, queued + 1);
  } else if (queued != unit_start_queue_.end()) {
    scheduler_invariant_fault();
  }
  state.settled_operation.reset();
  state.current_job->lifecycle = ServingJobLifecycle::OperationRunning;
  state.current_operation = operation;
  state.validate();
  ++plan.next_unit;
  return {&unit, &*state.current_operation, unit.token_count};
}

ServingPreparedCpuRequestPlan
ServingSchedulerCore::prepare_cpu_request_plan(RequestId request) {
  return prepare_cpu_request_plan_impl(
      request, {}, PreparedCpuRequestKind::InitialPrefill, 0, true);
}

ServingPreparedCpuRequestPlan
ServingSchedulerCore::prepare_resumed_cpu_decode_request_plan(
    RequestId request, int committed_kv_tokens,
    std::span<const PendingModelOperation> pending_operations) {
  return prepare_cpu_request_plan_impl(request, pending_operations,
                                       PreparedCpuRequestKind::ResumedDecode,
                                       committed_kv_tokens, false);
}

ServingPreparedCpuRequestPlan
ServingSchedulerCore::prepare_resumed_cpu_decode_request_plan(
    RequestId request, int committed_kv_tokens) {
  return prepare_cpu_request_plan_impl(request, {},
                                       PreparedCpuRequestKind::ResumedDecode,
                                       committed_kv_tokens, true);
}

ServingPreparedCpuRequestPlan
ServingSchedulerCore::prepare_resumed_cpu_prefill_request_plan(
    RequestId request, int committed_kv_tokens,
    std::span<const PendingModelOperation> pending_operations) {
  return prepare_cpu_request_plan_impl(request, pending_operations,
                                       PreparedCpuRequestKind::ResumedPrefill,
                                       committed_kv_tokens, false);
}

ServingPreparedCpuRequestPlan
ServingSchedulerCore::prepare_resumed_cpu_prefill_request_plan(
    RequestId request, int committed_kv_tokens) {
  return prepare_cpu_request_plan_impl(request, {},
                                       PreparedCpuRequestKind::ResumedPrefill,
                                       committed_kv_tokens, true);
}

ServingPreparedCpuRequestPlan
ServingSchedulerCore::prepare_cpu_request_plan_impl(
    RequestId request,
    std::span<const PendingModelOperation> pending_operations,
    PreparedCpuRequestKind kind, int committed_kv_tokens, bool defer_operations,
    const ServingUnitStart *started_unit,
    ServingPreparedCpuRequestPlan *storage) {
  request.validate();
  auto found = active_requests_.find(request);
  if (found == active_requests_.end() || terminal_requests_.count(request) ||
      found->second.current_operation ||
      found->second.spec.unit_sequence !=
          ServingUnitSequenceKind::CanonicalModel)
    throw std::invalid_argument(
        "CPU request plan requires a canonical request without an operation");
  auto &state = found->second;
  const auto queued =
      std::count(unit_start_queue_.begin(), unit_start_queue_.end(), request);
  if (started_unit) {
    if (queued != 0 || !state.current_job ||
        state.current_job->lifecycle !=
            ServingJobLifecycle::AwaitingController ||
        !same_unit(*started_unit, *state.current_job) ||
        state.current_job->current_layer != 0)
      throw std::invalid_argument(
          "started CPU request plan requires its exact first unit");
  } else if (queued != 1 || state.current_job) {
    throw std::invalid_argument(
        "CPU request plan requires one untouched canonical request");
  }
  const auto unit_count = static_cast<std::size_t>(state.spec.layer_count + 2);
  if ((!defer_operations && pending_operations.size() != unit_count) ||
      (defer_operations && !pending_operations.empty()) ||
      unit_count > std::numeric_limits<uint64_t>::max() - next_operation_id_ ||
      (!started_unit && next_job_id_ == std::numeric_limits<uint64_t>::max()))
    throw std::invalid_argument("invalid prepared CPU request unit count");
  ServingJobKind job_kind = ServingJobKind::PrefillChunk;
  int logical_token_begin = 0;
  int token_count = 0;
  int required_kv_tokens = 0;
  if (started_unit) {
    job_kind = state.current_job->kind;
    logical_token_begin = state.current_job->logical_token_begin;
    token_count = state.current_job->token_count;
    required_kv_tokens = state.current_job->required_kv_tokens;
  } else if (kind == PreparedCpuRequestKind::ResumedDecode) {
    if (committed_kv_tokens <= 0 ||
        state.phase != ServingRequestPhase::Prefilling ||
        state.spec.prompt_tokens != committed_kv_tokens ||
        state.spec.max_new_tokens < 1 ||
        state.prefill.committed_prompt_tokens != 0)
      throw std::invalid_argument(
          "resumed CPU decode requires exact externally committed prompt");
    job_kind = ServingJobKind::DecodeStep;
    logical_token_begin = committed_kv_tokens;
    token_count = 1;
    required_kv_tokens = checked_token_add(committed_kv_tokens, 1);
  } else {
    auto progress = state.prefill;
    if (kind == PreparedCpuRequestKind::ResumedPrefill) {
      if (committed_kv_tokens <= 0 ||
          committed_kv_tokens >= state.spec.prompt_tokens ||
          state.phase != ServingRequestPhase::Prefilling ||
          state.prefill.committed_prompt_tokens != 0)
        throw std::invalid_argument(
            "resumed CPU prefill requires an exact committed prefix");
      progress.committed_prompt_tokens = committed_kv_tokens;
    }
    const auto chunk = plan_next_prefill_chunk(progress, prefill_config_);
    if (!chunk || chunk->token_count != state.spec.prompt_tokens -
                                            progress.committed_prompt_tokens)
      throw std::invalid_argument(
          "prepared CPU request requires one complete prefill chunk");
    logical_token_begin = chunk->logical_token_begin;
    token_count = chunk->token_count;
    required_kv_tokens = chunk->logical_token_end();
  }
  ServingPreparedCpuRequestPlan local_plan;
  auto &plan = storage ? *storage : local_plan;
  if (!plan.units.empty() || !plan.operations.empty() || plan.next_unit != 0 ||
      plan.request.value != 0 || plan.request_epoch != 0 ||
      plan.first_operation_id != 0 || plan.operations_deferred ||
      plan.first_unit_already_started ||
      (storage && (plan.units.capacity() < unit_count ||
                   plan.operations.capacity() < unit_count)))
    throw std::invalid_argument(
        "prepared CPU request storage is not empty or is undersized");
  plan.request = request;
  plan.request_epoch = state.request_epoch;
  if (started_unit) {
    plan.job = *state.current_job;
  } else {
    plan.job = {{next_job_id_},
                request,
                state.request_epoch,
                state.spec.model_instance,
                job_kind,
                ServingJobLifecycle::AwaitingUnitStart,
                0,
                logical_token_begin,
                token_count,
                required_kv_tokens};
    plan.job.unit_sequence = state.spec.unit_sequence;
    plan.job.layer_count = state.spec.layer_count;
  }
  plan.job.validate();
  if (!storage) {
    plan.units.reserve(unit_count);
    plan.operations.reserve(unit_count);
  }
  plan.first_operation_id = next_operation_id_;
  plan.operations_deferred = defer_operations;
  plan.first_unit_already_started = started_unit != nullptr;
  for (std::size_t index = 0; index < unit_count; ++index) {
    plan.job.current_layer = static_cast<int>(index);
    const auto unit = make_unit_start(plan.job);
    plan.units.push_back(unit);
    const PendingModelOperation *pending =
        defer_operations ? nullptr : &pending_operations[index];
    if (pending &&
        (!pending->sequence.is_valid() || !pending->unit_identity.is_valid() ||
         pending->unit_identity != unit.unit_identity))
      throw std::invalid_argument(
          "prepared CPU request model identity mismatch");
    ServingOperation operation{
        {next_operation_id_ + index},
        unit.job,
        unit.request,
        unit.request_epoch,
        unit.model_instance,
        unit.job_kind,
        pending ? to_serving_yielded_operation_kind(pending->kind)
                : ServingYieldedOperationKind::Increment,
        ServingExecutionDomain::Cpu,
        unit.layer_index,
        unit.unit_identity,
        pending ? pending->sequence : ModelOperationIdentity{},
        unit.logical_token_begin,
        unit.token_count,
        unit.required_kv_tokens,
        unit.unit_kind,
        unit.model_layer_index,
        unit.unit_sequence,
        unit.model_layer_count};
    if (pending)
      operation.validate();
    plan.operations.push_back(std::move(operation));
  }
  plan.job.current_layer = 0;
  if (!unit_start_queue_.capacity() || !cpu_ready_queue_.capacity())
    scheduler_invariant_fault();
  if (!started_unit) {
    const auto reservation =
        reservation_.has_token_reservation(request)
            ? reservation_.ensure_token_capacity(request, required_kv_tokens)
            : reservation_.reserve_initial_tokens(request, required_kv_tokens);
    if (reservation == ServingTokenReservationStatus::PermanentCapacityExceeded)
      scheduler_invariant_fault();
    if (reservation == ServingTokenReservationStatus::TransientCapacityExceeded)
      throw std::runtime_error(
          "prepared CPU request requires " +
          std::to_string(required_kv_tokens) +
          " tokens but live reservations occupy the per-request authority of " +
          std::to_string(reservation_.maximum_request_token_capacity()) +
          " tokens");
    if (kind == PreparedCpuRequestKind::ResumedDecode) {
      state.prefill.committed_prompt_tokens = state.spec.prompt_tokens;
      state.phase = ServingRequestPhase::Decoding;
      state.committed_kv_tokens = committed_kv_tokens;
    } else if (kind == PreparedCpuRequestKind::ResumedPrefill) {
      // This scheduler instance represents only the current chunk; retained
      // request KV already owns the preceding committed prefix.
      state.prefill.committed_prompt_tokens = committed_kv_tokens;
      state.committed_kv_tokens = committed_kv_tokens;
    }
    next_job_id_ += 1;
  }
  next_operation_id_ += unit_count;
  return storage ? std::move(*storage) : std::move(local_plan);
}

ServingPreparedCpuUnitClaim ServingSchedulerCore::claim_prepared_cpu_unit(
    ServingPreparedCpuRequestPlan &plan) {
  return claim_prepared_cpu_unit_impl(plan, nullptr);
}

ServingPreparedCpuUnitClaim ServingSchedulerCore::claim_prepared_cpu_unit(
    ServingPreparedCpuRequestPlan &plan,
    const PendingModelOperation &pending_operation) {
  return claim_prepared_cpu_unit_impl(plan, &pending_operation);
}

ServingPreparedCpuUnitClaim ServingSchedulerCore::publish_prepared_cpu_unit(
    ServingPreparedCpuRequestPlan &plan) {
  if (cpu_ready_queue_.size() == cpu_ready_queue_.capacity())
    scheduler_invariant_fault();
  auto claim = claim_prepared_cpu_unit_impl(plan, nullptr);
  auto found = active_requests_.find(plan.request);
  if (found == active_requests_.end() || !found->second.current_job ||
      !found->second.current_operation || !claim.operation ||
      found->second.current_job->lifecycle !=
          ServingJobLifecycle::OperationRunning ||
      !same_operation(*found->second.current_operation, *claim.operation))
    scheduler_invariant_fault();
  found->second.current_job->lifecycle = ServingJobLifecycle::OperationReady;
  cpu_ready_queue_.push_back(plan.request);
  return claim;
}

ServingPreparedCpuUnitClaim ServingSchedulerCore::claim_prepared_cpu_unit_impl(
    ServingPreparedCpuRequestPlan &plan,
    const PendingModelOperation *pending_operation) {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::SchedulerClaim);
  if (plan.next_unit >= plan.units.size() ||
      (plan.operations_deferred
           ? (pending_operation == nullptr ||
              plan.operations.size() != plan.units.size())
           : (pending_operation != nullptr ||
              plan.units.size() != plan.operations.size())))
    throw std::logic_error("prepared CPU request plan is exhausted");
  auto found = active_requests_.find(plan.request);
  if (found == active_requests_.end() || terminal_requests_.count(plan.request))
    scheduler_invariant_fault();
  auto &state = found->second;
  const auto index = plan.next_unit;
  const auto &unit = plan.units[index];
  if (plan.operations_deferred) {
    const auto &pending = *pending_operation;
    if (!pending.sequence.is_valid() || !pending.unit_identity.is_valid() ||
        pending.unit_identity != unit.unit_identity)
      throw std::invalid_argument(
          "prepared CPU request model identity mismatch");
    auto &operation = plan.operations[index];
    if (operation.operation !=
            ServingOperationId{plan.first_operation_id + index} ||
        operation.unit_identity != unit.unit_identity ||
        operation.model_operation.is_valid())
      scheduler_invariant_fault();
    operation.yielded_kind = to_serving_yielded_operation_kind(pending.kind);
    operation.model_operation = pending.sequence;
    operation.validate();
  }
  const auto queued = std::find(unit_start_queue_.begin(),
                                unit_start_queue_.end(), plan.request);
  const bool adopt_started_unit = plan.first_unit_already_started && index == 0;
  if (state.current_operation ||
      (adopt_started_unit
           ? (queued != unit_start_queue_.end() || !state.current_job ||
              state.current_job->lifecycle !=
                  ServingJobLifecycle::AwaitingController ||
              !same_unit(unit, *state.current_job))
           : queued == unit_start_queue_.end()))
    scheduler_invariant_fault();
  if (index == 0) {
    if (!adopt_started_unit) {
      if (state.current_job)
        scheduler_invariant_fault();
      state.current_job = std::move(plan.job);
    }
  } else if (!state.current_job ||
             state.current_job->lifecycle !=
                 ServingJobLifecycle::AwaitingUnitStart ||
             state.current_job->current_layer != static_cast<int>(index)) {
    scheduler_invariant_fault();
  }
  if (!adopt_started_unit) {
    auto after_queued = queued;
    ++after_queued;
    unit_start_queue_.erase(queued, after_queued);
  }
  state.current_job->lifecycle = ServingJobLifecycle::OperationRunning;
  state.current_operation = std::move(plan.operations[index]);
  state.blocked_on_kv_capacity = false;
  state.ready_sequence = 0;
  ++plan.next_unit;
  return {&unit, &*state.current_operation,
          state.current_operation->job_kind == ServingJobKind::DecodeStep
              ? 1
              : state.current_operation->token_count};
}

void ServingSchedulerCore::complete_prepared_cpu_unit(
    ServingPreparedCpuRequestPlan &plan,
    const ServingOperation &operation) noexcept {
  auto found = active_requests_.find(plan.request);
  if (found == active_requests_.end() || !found->second.current_job ||
      !found->second.current_operation || !found->second.prefill_successors.empty() ||
      found->second.current_job->lifecycle !=
          ServingJobLifecycle::OperationRunning ||
      !same_operation(*found->second.current_operation, operation) ||
      plan.next_unit == 0 || plan.next_unit > plan.units.size())
    scheduler_invariant_fault();
  auto &state = found->second;
  const auto completed = plan.next_unit - 1;
  state.current_operation.reset();
  state.ready_sequence = 0;
  if (completed + 1 < plan.units.size()) {
    ++state.current_job->current_layer;
    state.current_job->lifecycle = ServingJobLifecycle::AwaitingUnitStart;
    unit_start_queue_.push_back(plan.request);
    return;
  }
  if (state.current_job->kind == ServingJobKind::PrefillChunk) {
    const PrefillChunk chunk{plan.request,
                             state.current_job->logical_token_begin,
                             state.current_job->token_count};
    state.prefill = commit_prefill_chunk(state.prefill, chunk);
    state.committed_kv_tokens = state.prefill.committed_prompt_tokens;
    if (!state.prefill.complete())
      scheduler_invariant_fault();
    state.phase = state.spec.max_new_tokens ||
                          state.spec.completion_control ==
                              ServingCompletionControl::ExternallyFinalized
                      ? ServingRequestPhase::Decoding
                      : ServingRequestPhase::Finished;
  } else {
    if (state.current_job->kind != ServingJobKind::DecodeStep ||
        state.generated_tokens >= state.spec.max_new_tokens)
      scheduler_invariant_fault();
    ++state.generated_tokens;
    ++state.committed_kv_tokens;
    state.phase = state.generated_tokens == state.spec.max_new_tokens &&
                          state.spec.completion_control ==
                              ServingCompletionControl::Automatic
                      ? ServingRequestPhase::Finished
                      : ServingRequestPhase::Decoding;
  }
  state.current_job.reset();
}

const ServingUnitStart &
ServingSchedulerCore::advance_compiled_evaluation_to_unit(
    ServingPreparedCpuRequestPlan &plan, const ServingUnitStart &completed_unit,
    std::size_t last_unit_index) noexcept {
  auto found = active_requests_.find(plan.request);
  if (found == active_requests_.end() || terminal_requests_.count(plan.request))
    process_fatal_invariant("serving scheduler compiled evaluation request");
  if (plan.next_unit < 2 || plan.next_unit >= plan.units.size() ||
      last_unit_index < plan.next_unit || last_unit_index >= plan.units.size())
    process_fatal_invariant("serving scheduler compiled evaluation cursor");
  auto &state = found->second;
  // A prepared successor can complete its upstream GPU span while the
  // predecessor still owns current_operation on another device. Select the
  // exact job here; if A already committed, the same B job has been promoted
  // to current and uses this identical transition without a stale caller flag.
  auto *successor = state.find_successor(completed_unit.job);
  auto &job = successor ? successor->job : state.current_job;
  auto &operation = successor ? successor->operation : state.current_operation;
  auto &settled = successor ? successor->settled_operation : state.settled_operation;
  if (!job)
    process_fatal_invariant("serving scheduler compiled evaluation job");
  if (operation)
    process_fatal_invariant("serving scheduler compiled evaluation operation");
  if (job->lifecycle != ServingJobLifecycle::AwaitingController)
    process_fatal_invariant("serving scheduler compiled evaluation lifecycle");
  if (!same_unit(completed_unit, *job))
    process_fatal_invariant("serving scheduler compiled evaluation unit");
  if (successor &&
      (!settled || last_unit_index + 1 >= plan.units.size() ||
       plan.operations_deferred || plan.operations.size() != plan.units.size()))
    process_fatal_invariant("serving scheduler compiled successor boundary");
  if (completed_unit.unit_identity !=
      plan.units[plan.next_unit - 1].unit_identity)
    process_fatal_invariant("serving scheduler compiled evaluation plan unit");

  const auto &endpoint = plan.units[last_unit_index];
  if (endpoint.request != completed_unit.request ||
      endpoint.request_epoch != completed_unit.request_epoch ||
      endpoint.job != completed_unit.job ||
      endpoint.job_kind != completed_unit.job_kind ||
      endpoint.required_kv_tokens != completed_unit.required_kv_tokens)
    process_fatal_invariant("serving scheduler compiled evaluation endpoint");
  // The covering program consumes the first layer's settled operation and
  // every covered unit atomically. No intermediate operation remains a
  // cancellation or completion authority after this transition.
  // Early successor advancement requires the settled endpoint's exact
  // pre-reserved operation. The covering span executed that unit even though
  // it was not separately claimed. Retain it until ordinary successor advance
  // consumes it; never retain the first layer's now-mismatched settlement.
  if (successor)
    settled = plan.operations[last_unit_index];
  else
    settled.reset();
  job->current_layer = static_cast<int>(last_unit_index);
  plan.next_unit = last_unit_index + 1;
  try {
    state.validate();
  } catch (...) {
    process_fatal_invariant("serving scheduler compiled decode state");
  }
  return endpoint;
}

const ServingUnitStart &
ServingSchedulerCore::advance_compiled_evaluation_to_final_unit(
    ServingPreparedCpuRequestPlan &plan,
    const ServingUnitStart &completed_unit) noexcept {
  if (plan.units.empty())
    process_fatal_invariant("serving scheduler compiled evaluation plan");
  return advance_compiled_evaluation_to_unit(plan, completed_unit,
                                             plan.units.size() - 1);
}

// One exact current-job validation for physical-result observation and final
// output commit. O(log N + log T) for active/terminal identities; no allocation,
// provider call or peer wait. Complete retains its existing queue audit.
ServingRequestState &ServingSchedulerCore::require_compiled_decode_result_owner(
    const ServingUnitStart &first_unit) noexcept {
  auto found = active_requests_.find(first_unit.request);
  if (found == active_requests_.end() ||
      terminal_requests_.count(first_unit.request))
    process_fatal_invariant("serving scheduler direct decode request");
  auto &state = found->second;
  if (!state.current_job || state.current_operation ||
      state.current_job->lifecycle != ServingJobLifecycle::AwaitingController ||
      state.current_job->kind != ServingJobKind::DecodeStep ||
      state.current_job->current_layer != 0 ||
      !same_unit(first_unit, *state.current_job) ||
      first_unit.token_count != 1 ||
      state.spec.completion_control !=
          ServingCompletionControl::ExternallyFinalized ||
      state.generated_tokens >= state.spec.max_new_tokens)
    process_fatal_invariant("serving scheduler direct decode state");
  return state;
}

void ServingSchedulerCore::mark_compiled_decode_entered(
    const ServingUnitStart &first_unit, bool first_member) noexcept {
  auto &state = require_compiled_decode_result_owner(first_unit);
  auto &job = *state.current_job;
  if (job.gpu_entrance_entered)
    process_fatal_invariant("direct decode reused a GPU entrance");
  const auto cohort = std::ranges::find(pending_gpu_cohorts_, job.gpu_entrance,
                                        &PendingGpuCohort::entrance);
  if (cohort != pending_gpu_cohorts_.end()) {
    if (cohort->awaiting_prefill)
      process_fatal_invariant("direct decode handoff is missing its prefill");
    const auto &members = cohort->members;
    if (members.size() != 1 || members.front().request != first_unit.request ||
        members.front().epoch != first_unit.request_epoch ||
        members.front().kind != ServingJobKind::DecodeStep ||
        members.front().rows != 1 ||
        !members.front().matches_token_begin(first_unit.logical_token_begin))
      process_fatal_invariant("direct decode differs from its planned singleton");
    pending_gpu_cohorts_.erase(cohort);
  }
  if (first_member) {
    gpu_entrance_sequence_ = checked_add(gpu_entrance_sequence_, std::uint64_t{1});
    previous_entrance_.clear();
  }
  state.last_decode_entrance = gpu_entrance_sequence_;
  prefill_entrances_while_decode_ready_ = 0;
  const PrefillEntranceMember member{first_unit.request.value, first_unit.request_epoch};
  previous_entrance_.insert(std::ranges::lower_bound(previous_entrance_, member), member);
  job.gpu_entrance_entered = true;
}

// Publish physical completion without exposing a next token before output ACK.
// The existing role-plan comparison still preserves previously selected quotas.
void ServingSchedulerCore::mark_compiled_decode_result_pending(
    const ServingUnitStart &first_unit) noexcept {
  auto &state = require_compiled_decode_result_owner(first_unit);
  if (state.current_job->compiled_decode_result_pending)
    process_fatal_invariant("duplicate compiled decode physical completion");
  state.current_job->compiled_decode_result_pending = true;
}

void ServingSchedulerCore::complete_compiled_decode_job(
    const ServingUnitStart &first_unit, bool pause_continuation) noexcept {
  auto &state = require_compiled_decode_result_owner(first_unit);
  validate_request_ready_membership(first_unit.request, state);
  state.settled_operation.reset();
  state.generated_tokens = checked_token_add(state.generated_tokens, 1);
  state.committed_kv_tokens = first_unit.required_kv_tokens;
  state.phase = state.generated_tokens == state.spec.max_new_tokens &&
                        state.spec.completion_control ==
                            ServingCompletionControl::Automatic
                    ? ServingRequestPhase::Finished
                    : ServingRequestPhase::Decoding;
  state.current_job.reset();
  state.ready_sequence = 0;
  if (state.phase == ServingRequestPhase::Decoding &&
      state.generated_tokens < state.spec.max_new_tokens) {
    state.continuation_paused = pause_continuation;
    if (!pause_continuation)
      unit_start_queue_.push_back_reserved(first_unit.request);
  }
  try {
    state.validate();
  } catch (...) {
    process_fatal_invariant("serving scheduler direct decode result");
  }
}

void ServingSchedulerCore::cancel_prepared_cpu_request_in_place(
    ServingPreparedCpuRequestPlan &plan) noexcept {
  auto found = active_requests_.find(plan.request);
  if (found == active_requests_.end() ||
      terminal_requests_.count(plan.request) || plan.next_unit == 0 ||
      plan.next_unit >= plan.units.size() ||
      found->second.request_epoch != plan.request_epoch ||
      !found->second.current_job || found->second.current_operation ||
      !found->second.prefill_successors.empty() ||
      found->second.current_job->lifecycle !=
          ServingJobLifecycle::AwaitingUnitStart)
    scheduler_invariant_fault();
  const auto next_unit = checked::try_narrow<int>(plan.next_unit);
  const auto next_epoch =
      checked::try_add(found->second.request_epoch, std::uint64_t{1});
  if (!next_unit ||
      found->second.current_job->current_layer != next_unit.value() ||
      found->second.spec.kv_release_owner !=
          ServingKvReleaseOwner::RequestState ||
      !next_epoch)
    scheduler_invariant_fault();
  remove_ready_membership(plan.request);
  found->second.request_epoch = next_epoch.value();
  found->second.phase = ServingRequestPhase::Cancelled;
  found->second.blocked_on_kv_capacity = false;
  found->second.ready_sequence = 0;
  found->second.current_job.reset();
  auto node = active_requests_.extract(found);
  if (node.empty() || !terminal_requests_.insert(std::move(node)).inserted)
    scheduler_invariant_fault();
}

void ServingSchedulerCore::finish_request_in_place(
    RequestId request, uint64_t request_epoch) noexcept {
  auto found = active_requests_.find(request);
  if (found == active_requests_.end() ||
      found->second.request_epoch != request_epoch ||
      found->second.current_job || !found->second.prefill_successors.empty() ||
      found->second.current_operation || terminal_requests_.count(request) ||
      found->second.spec.kv_release_owner !=
          ServingKvReleaseOwner::RequestState)
    scheduler_invariant_fault();
  remove_ready_membership(request);
  found->second.phase = ServingRequestPhase::Finished;
  found->second.successful_finish_kind =
      found->second.generated_tokens == found->second.spec.max_new_tokens
          ? ServingSuccessfulFinishKind::NaturalLimit
          : ServingSuccessfulFinishKind::External;
  found->second.blocked_on_kv_capacity = false;
  found->second.ready_sequence = 0;
  auto node = active_requests_.extract(found);
  if (node.empty() || !terminal_requests_.insert(std::move(node)).inserted)
    scheduler_invariant_fault();
}

const ServingRequestState &ServingSchedulerCore::validate_device_ready(
    int layer, const DeviceRoundCompatibilityKey &key, RequestId id) const {
  auto it = active_requests_.find(id);
  if (it == active_requests_.end() || terminal_requests_.count(id) ||
      !it->second.current_job || !it->second.current_operation ||
      it->second.current_job->lifecycle !=
          ServingJobLifecycle::OperationReady ||
      it->second.current_operation->execution_domain !=
          ServingExecutionDomain::Device ||
      it->second.current_operation->layer_index != layer ||
      it->second.current_operation->compatibility_key() != key ||
      !it->second.ready_sequence)
    throw std::runtime_error("invalid device ready queue entry");
  return it->second;
}

ServingDeviceRoundPollResult ServingSchedulerCore::poll_next_device_round(
    const ServingDeviceRoundLimits &limits) {
  ServingDeviceRound round;
  if (limits.max_jobs > 0)
    round.members.reserve(static_cast<std::size_t>(limits.max_jobs));
  const auto status = poll_next_device_round_into(limits, round);
  if (status != ServingDeviceRoundPollStatus::RoundReady)
    return {status, std::nullopt};
  return {status, std::move(round)};
}

ServingDeviceRoundPollStatus ServingSchedulerCore::poll_next_device_round_into(
    const ServingDeviceRoundLimits &limits, ServingDeviceRound &round) {
  return poll_device_round_into(limits, round, false);
}

ServingDeviceRoundPollStatus
ServingSchedulerCore::poll_saturated_stage_maximal_device_round_into(
    const ServingDeviceRoundLimits &limits, ServingDeviceRound &round) {
  return poll_device_round_into(limits, round, true);
}

// Validate the complete ready population before selecting one device bucket.
// Saturation is checked before any request is detached or made running.
ServingDeviceRoundPollStatus ServingSchedulerCore::poll_device_round_into(
    const ServingDeviceRoundLimits &limits, ServingDeviceRound &round,
    bool saturated_only) {
  try {
    limits.validate();
  } catch (...) {
    return ServingDeviceRoundPollStatus::InvalidLimits;
  }
  if (device_ready_queues_.empty())
    return ServingDeviceRoundPollStatus::NoReadyWork;
  const auto validate_ready =
      [&](int layer, const DeviceRoundCompatibilityKey &key,
          RequestId request) -> const ServingRequestState & {
    try {
      return validate_device_ready(layer, key, request);
    } catch (...) {
      scheduler_invariant_fault();
    }
  };
  int selected_layer = -1;
  DeviceRoundCompatibilityKey selected_key;
  uint64_t oldest = std::numeric_limits<uint64_t>::max();
  bool found_saturated = false;
  device_ready_validation_scratch_.clear();
  for (const auto &[layer, buckets] : device_ready_queues_)
    for (const auto &[key, queue] : buckets) {
      if (queue.empty())
        scheduler_invariant_fault();
      for (auto id : queue) {
        (void)validate_ready(layer, key, id);
        if (device_ready_validation_scratch_.size() ==
            device_ready_validation_scratch_.capacity())
          scheduler_invariant_fault();
        device_ready_validation_scratch_.push_back(id);
      }
      const auto &state = validate_ready(layer, key, queue.front());
      bool eligible = true;
      if (saturated_only) {
        int rows = 0;
        std::size_t members = 0;
        for (const auto id : queue) {
          if (members == static_cast<std::size_t>(limits.max_jobs))
            break;
          const auto &candidate = validate_ready(layer, key, id);
          const int member_rows =
              candidate.current_operation->job_kind ==
                      ServingJobKind::DecodeStep
                  ? 1
                  : candidate.current_operation->token_count;
          if (member_rows > limits.max_packed_rows - rows)
            break;
          rows += member_rows;
          ++members;
        }
        eligible = members == static_cast<std::size_t>(limits.max_jobs) ||
                   rows == limits.max_packed_rows;
        found_saturated = found_saturated || eligible;
      }
      if (eligible && state.ready_sequence < oldest) {
        oldest = state.ready_sequence;
        selected_layer = layer;
        selected_key = key;
      }
    }
  std::sort(
      device_ready_validation_scratch_.begin(),
      device_ready_validation_scratch_.end(),
      [](RequestId left, RequestId right) { return left.value < right.value; });
  if (std::adjacent_find(device_ready_validation_scratch_.begin(),
                         device_ready_validation_scratch_.end()) !=
      device_ready_validation_scratch_.end())
    scheduler_invariant_fault();
  if (saturated_only && !found_saturated)
    return ServingDeviceRoundPollStatus::NoReadyWork;
  if (selected_layer < 0)
    scheduler_invariant_fault();
  auto layer_it = device_ready_queues_.find(selected_layer);
  if (layer_it == device_ready_queues_.end())
    scheduler_invariant_fault();
  auto bucket_it = layer_it->second.find(selected_key);
  if (bucket_it == layer_it->second.end() || bucket_it->second.empty())
    scheduler_invariant_fault();
  const auto snapshot_count = bucket_it->second.size();
  const auto &head =
      validate_ready(selected_layer, selected_key, bucket_it->second.front());
  const int head_rows =
      head.current_operation->job_kind == ServingJobKind::DecodeStep
          ? 1
          : head.current_operation->token_count;
  if (head_rows > limits.max_packed_rows)
    return ServingDeviceRoundPollStatus::HeadJobOversized;
  const auto required_capacity =
      std::min(snapshot_count, static_cast<std::size_t>(limits.max_jobs));
  if (!round.members.empty() || round.members.capacity() < required_capacity)
    return ServingDeviceRoundPollStatus::InvalidLimits;

  int rows = 0;
  for (std::size_t index = 0;
       index < snapshot_count &&
       static_cast<int>(round.members.size()) < limits.max_jobs;
       ++index) {
    const auto id = bucket_it->second[index];
    const auto &state = validate_ready(selected_layer, selected_key, id);
    const int member_rows =
        state.current_operation->job_kind == ServingJobKind::DecodeStep
            ? 1
            : state.current_operation->token_count;
    if (checked_token_add(rows, member_rows) > limits.max_packed_rows)
      break;
    auto operation = *state.current_operation;
    round.members.push_back({operation, rows, member_rows});
    rows += member_rows;
  }
  round.layer_index = selected_layer;
  round.total_packed_rows = rows;
  round.compatibility_key = selected_key;
  round.validate();

  if (bucket_it->second.size() < round.members.size())
    scheduler_invariant_fault();
  for (std::size_t index = 0; index < round.members.size(); ++index) {
    if (bucket_it->second[index] != round.members[index].operation.request)
      scheduler_invariant_fault();
    const auto &state = validate_ready(selected_layer, selected_key,
                                       round.members[index].operation.request);
    if (!same_operation(*state.current_operation,
                        round.members[index].operation))
      scheduler_invariant_fault();
  }
  [&]() noexcept {
    for (const auto &member : round.members) {
      const auto id = member.operation.request;
      auto found = active_requests_.find(id);
      if (found == active_requests_.end())
        scheduler_invariant_fault();
      found->second.current_job->lifecycle =
          ServingJobLifecycle::OperationRunning;
      found->second.ready_sequence = 0;
    }
    bucket_it->second.erase(
        bucket_it->second.begin(),
        bucket_it->second.begin() +
            static_cast<std::ptrdiff_t>(round.members.size()));
    if (bucket_it->second.empty())
      layer_it->second.erase(bucket_it);
    if (layer_it->second.empty())
      device_ready_queues_.erase(layer_it);
  }();
  return ServingDeviceRoundPollStatus::RoundReady;
}

ServingSchedulerPollResult ServingSchedulerCore::poll_next_device_operation() {
  auto result = poll_next_device_round({1, std::numeric_limits<int>::max()});
  if (result.status != ServingDeviceRoundPollStatus::RoundReady)
    return {waiting_status(), std::nullopt};
  return {ServingSchedulerPollStatus::OperationReady,
          result.round->members.front().operation};
}

ServingCompletionDisposition
ServingSchedulerCore::complete_operation(const ServingOperation &operation) {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::SchedulerSettlement);
  try {
    operation.validate();
  } catch (...) {
    scheduler_invariant_fault();
  }
  const auto retired = retired_cancelled_operations_.find(operation.operation);
  if (retired != retired_cancelled_operations_.end()) {
    if (!same_operation(retired->second, operation))
      scheduler_invariant_fault();
    return ServingCompletionDisposition::RejectedStale;
  }
  auto it = active_requests_.find(operation.request);
  if (it != active_requests_.end() &&
      terminal_requests_.count(operation.request))
    scheduler_invariant_fault();
  if (it == active_requests_.end()) {
    const auto terminal = terminal_requests_.find(operation.request);
    if (terminal != terminal_requests_.end() &&
        terminal->second.phase == ServingRequestPhase::Cancelled &&
        ((terminal->second.settled_operation &&
          same_operation(*terminal->second.settled_operation, operation)) ||
         std::ranges::any_of(terminal->second.prefill_successors, [&](const auto &successor) {
           return successor.settled_operation &&
                  same_operation(*successor.settled_operation, operation);
         })))
      return ServingCompletionDisposition::RejectedStale;
    scheduler_invariant_fault();
  }
  if (auto *successor = it->second.find_successor(operation.job)) {
    if (successor->job->lifecycle != ServingJobLifecycle::OperationRunning ||
        !successor->operation || successor->settled_operation ||
        !same_operation(*successor->operation, operation))
      scheduler_invariant_fault();
    successor->settled_operation = operation;
    successor->operation.reset();
    successor->job->lifecycle = ServingJobLifecycle::AwaitingController;
    return ServingCompletionDisposition::Applied;
  }
  if (!it->second.current_job || !it->second.current_operation ||
      it->second.current_job->lifecycle !=
          ServingJobLifecycle::OperationRunning ||
      !same_operation(*it->second.current_operation, operation))
    scheduler_invariant_fault();
  if (it->second.settled_operation)
    scheduler_invariant_fault();
  [&]() noexcept {
    it->second.settled_operation = operation;
    it->second.current_operation.reset();
    it->second.current_job->lifecycle = ServingJobLifecycle::AwaitingController;
    it->second.ready_sequence = 0;
  }();
  return ServingCompletionDisposition::Applied;
}

bool ServingSchedulerCore::is_exact_unit_awaiting_controller(
    const ServingUnitStart &unit) const {
  try {
    unit.validate();
  } catch (const std::runtime_error &) {
    return false;
  }
  const auto it = active_requests_.find(unit.request);
  return it != active_requests_.end() && it->second.current_job &&
         !it->second.current_operation &&
         it->second.current_job->lifecycle ==
             ServingJobLifecycle::AwaitingController &&
         same_unit(unit, *it->second.current_job);
}

bool ServingSchedulerCore::is_exact_ready_operation(
    const ServingOperation &operation) const {
  try {
    operation.validate();
  } catch (const std::runtime_error &) {
    return false;
  }
  const auto it = active_requests_.find(operation.request);
  return it != active_requests_.end() && it->second.current_job &&
         it->second.current_operation &&
         it->second.current_job->lifecycle ==
             ServingJobLifecycle::OperationReady &&
         same_operation(*it->second.current_operation, operation);
}

bool ServingSchedulerCore::is_exact_running_operation(
    const ServingOperation &operation) const {
  try {
    operation.validate();
  } catch (const std::runtime_error &) {
    return false;
  }
  const auto it = active_requests_.find(operation.request);
  if (it == active_requests_.end())
    return false;
  const auto &state = it->second;
  const auto *successor = state.find_successor(operation.job);
  const auto &running = successor ? successor->operation : state.current_operation;
  const auto &job = successor ? successor->job : state.current_job;
  return running && job && job->lifecycle == ServingJobLifecycle::OperationRunning &&
         same_operation(*running, operation);
}

void ServingSchedulerCore::complete_current_unit(const ServingUnitStart &unit) {
  complete_current_unit_impl(unit, false);
}

void ServingSchedulerCore::complete_current_unit_and_pause(
    const ServingUnitStart &unit) {
  complete_current_unit_impl(unit, true);
}

void ServingSchedulerCore::complete_draft_verification(
    const ServingUnitStart &unit, int accepted_inputs,
    bool pause_continuation) {
  complete_current_unit_impl(unit, pause_continuation, accepted_inputs);
}

void ServingSchedulerCore::complete_current_unit_impl(
    const ServingUnitStart &unit, bool pause_continuation,
    std::optional<int> accepted_inputs) {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::SchedulerSettlement);
  try {
    unit.validate();
  } catch (...) {
    scheduler_invariant_fault();
  }
  auto it = active_requests_.find(unit.request);
  if (it == active_requests_.end() || !it->second.current_job ||
      !same_unit(unit, *it->second.current_job) ||
      it->second.current_job->lifecycle !=
          ServingJobLifecycle::AwaitingController ||
      it->second.current_operation)
    scheduler_invariant_fault();
  try {
    it->second.validate();
  } catch (...) {
    scheduler_invariant_fault();
  }
  if (terminal_requests_.count(unit.request))
    scheduler_invariant_fault();
  validate_request_ready_membership(unit.request, it->second);
  if (it->second.settled_operation &&
      !same_operation_job(*it->second.settled_operation,
                          *it->second.current_job))
    scheduler_invariant_fault();
  ServingRequestState next = it->second;
  next.settled_operation.reset();
  if (next.current_job->current_layer + 1 < next.current_job->unit_count()) {
    if (pause_continuation || accepted_inputs)
      scheduler_invariant_fault();
    ++next.current_job->current_layer;
    next.current_job->lifecycle = ServingJobLifecycle::AwaitingUnitStart;
    next.validate();
    [&]() noexcept {
      unit_start_queue_.push_back_reserved(unit.request);
      it->second = std::move(next);
    }();
    return;
  }
  if (next.current_job->kind == ServingJobKind::PrefillChunk) {
    if (accepted_inputs)
      scheduler_invariant_fault();
    PrefillChunk chunk{unit.request, unit.logical_token_begin,
                       unit.token_count};
    chunk.validate();
    next.prefill = commit_prefill_chunk(next.prefill, chunk);
    next.committed_kv_tokens = next.prefill.committed_prompt_tokens;
    if (next.prefill.complete())
      next.phase = next.spec.max_new_tokens ||
                           next.spec.completion_control ==
                               ServingCompletionControl::ExternallyFinalized
                       ? ServingRequestPhase::Decoding
                       : ServingRequestPhase::Finished;
  } else {
    const bool verification = unit.job_kind == ServingJobKind::DraftVerification;
    if (verification != accepted_inputs.has_value() ||
        (accepted_inputs &&
         (*accepted_inputs < 1 || *accepted_inputs > unit.token_count)))
      scheduler_invariant_fault();
    const int accepted = accepted_inputs.value_or(1);
    next.generated_tokens = checked_token_add(next.generated_tokens, accepted);
    next.committed_kv_tokens = checked_token_add(unit.logical_token_begin, accepted);
    if (next.generated_tokens == next.spec.max_new_tokens &&
        next.spec.completion_control == ServingCompletionControl::Automatic)
      next.phase = ServingRequestPhase::Finished;
  }
  next.current_job.reset();
  next.current_operation.reset();
  next.ready_sequence = 0;
  if (!next.prefill_successors.empty()) {
    if (pause_continuation || next.phase != ServingRequestPhase::Prefilling)
      scheduler_invariant_fault();
    auto &successor = next.prefill_successors.front();
    next.current_job = std::move(successor.job);
    next.current_operation = std::move(successor.operation);
    next.settled_operation = std::move(successor.settled_operation);
    next.prefill_successors.erase(next.prefill_successors.begin());
    next.validate();
    it->second = std::move(next);
    return;
  }
  if (next.phase == ServingRequestPhase::Finished)
    next.successful_finish_kind = ServingSuccessfulFinishKind::NaturalLimit;
  next.validate();
  if (next.phase == ServingRequestPhase::Finished) {
    if (terminal_requests_.count(unit.request))
      scheduler_invariant_fault();
    const bool release_kv =
        next.spec.kv_release_owner == ServingKvReleaseOwner::Scheduler;
    [&]() noexcept {
      if (release_kv)
        reservation_.release_tokens(unit.request);
      auto node = active_requests_.extract(it);
      if (node.empty())
        scheduler_invariant_fault();
      node.mapped() = std::move(next);
      if (!terminal_requests_.insert(std::move(node)).inserted)
        scheduler_invariant_fault();
    }();
  } else if (next.phase == ServingRequestPhase::Prefilling ||
             next.generated_tokens < next.spec.max_new_tokens) {
    next.continuation_paused = pause_continuation;
    next.validate();
    if (pause_continuation) {
      [&]() noexcept { it->second = std::move(next); }();
      return;
    }
    [&]() noexcept {
      unit_start_queue_.push_back_reserved(unit.request);
      it->second = std::move(next);
    }();
  } else {
    [&]() noexcept { it->second = std::move(next); }();
  }
}

// Coordinator-only O(Q) queue removal, allocation-free. A selected unit keeps
// its original authority; maintenance may only withdraw a jobless continuation.
bool ServingSchedulerCore::try_pause_unstarted_request(
    RequestId request, uint64_t request_epoch) noexcept {
  try {
    auto it = active_requests_.find(request);
    if (it == active_requests_.end() ||
        it->second.request_epoch != request_epoch || it->second.current_job ||
        it->second.current_operation)
      return false;
    auto &state = it->second;
    state.validate();
    validate_request_ready_membership(request, state);
    if (state.continuation_paused)
      return true;
    auto queued = std::find(unit_start_queue_.begin(), unit_start_queue_.end(),
                            request);
    if (queued == unit_start_queue_.end())
      return false; // External finalization has no next traversal to withdraw.
    unit_start_queue_.erase(queued, queued + 1);
    state.continuation_paused = true;
    return true;
  } catch (...) {
    scheduler_invariant_fault();
  }
}

void ServingSchedulerCore::resume_paused_request(
    RequestId request, uint64_t request_epoch) noexcept {
  try {
    request.validate();
    auto it = active_requests_.find(request);
    if (it == active_requests_.end() ||
        it->second.request_epoch != request_epoch ||
        !it->second.continuation_paused || it->second.current_job ||
        it->second.current_operation)
      process_fatal_invariant("serving scheduler paused request resume");
    it->second.validate();
    validate_request_ready_membership(request, it->second);
    [&]() noexcept {
      it->second.continuation_paused = false;
      unit_start_queue_.push_back_reserved(request);
    }();
  } catch (...) {
    scheduler_invariant_fault();
  }
}

void ServingSchedulerCore::resume_with_draft_verification(
    RequestId request, std::uint64_t request_epoch, int rows) noexcept {
  const auto it = active_requests_.find(request);
  if (it == active_requests_.end() || it->second.request_epoch != request_epoch)
    process_fatal_invariant("serving draft verification request identity");
  auto &state = it->second;
  if (state.phase != ServingRequestPhase::Decoding ||
      state.pending_verification_rows || rows < 2 ||
      rows > state.spec.max_new_tokens - state.generated_tokens ||
      state.spec.completion_control != ServingCompletionControl::ExternallyFinalized)
    process_fatal_invariant("serving draft verification extent");
  state.pending_verification_rows = rows;
  resume_paused_request(request, request_epoch);
}

void ServingSchedulerCore::finish_request(RequestId request,
                                          uint64_t request_epoch) {
  request.validate();
  auto it = active_requests_.find(request);
  if (it == active_requests_.end() || it->second.request_epoch != request_epoch)
    throw std::runtime_error("early finish request identity mismatch");
  const auto &current = it->second;
  if (current.current_job || current.current_operation ||
      current.phase == ServingRequestPhase::Finished ||
      current.phase == ServingRequestPhase::Cancelled)
    throw std::runtime_error("early finish requires a settled job boundary");
  validate_request_ready_membership(request, current);
  ServingRequestState terminal = current;
  terminal.phase = ServingRequestPhase::Finished;
  terminal.pending_verification_rows = 0;
  terminal.successful_finish_kind =
      terminal.generated_tokens == terminal.spec.max_new_tokens
          ? ServingSuccessfulFinishKind::NaturalLimit
          : ServingSuccessfulFinishKind::External;
  terminal.blocked_on_kv_capacity = false;
  terminal.continuation_paused = false;
  terminal.ready_sequence = 0;
  terminal.validate();
  if (terminal_requests_.count(request))
    scheduler_invariant_fault();
  const bool release_kv =
      terminal.spec.kv_release_owner == ServingKvReleaseOwner::Scheduler;
  [&]() noexcept {
    it->second.settled_operation.reset();
    remove_ready_membership(request);
    if (release_kv)
      reservation_.release_tokens(request);
    auto node = active_requests_.extract(it);
    if (node.empty())
      scheduler_invariant_fault();
    node.mapped() = std::move(terminal);
    if (!terminal_requests_.insert(std::move(node)).inserted)
      scheduler_invariant_fault();
  }();
}

bool ServingSchedulerCore::has_active_request(RequestId id) const {
  return active_requests_.count(id);
}
bool ServingSchedulerCore::has_terminal_request(RequestId id) const {
  return terminal_requests_.count(id);
}
const ServingRequestState &
ServingSchedulerCore::request_state(RequestId id) const {
  auto active = active_requests_.find(id);
  if (active != active_requests_.end())
    return active->second;
  auto terminal = terminal_requests_.find(id);
  if (terminal != terminal_requests_.end())
    return terminal->second;
  throw std::runtime_error("unknown request id");
}
std::optional<ServingRequestState>
ServingSchedulerCore::take_terminal_request(RequestId id) {
  static_assert(std::is_nothrow_move_constructible_v<ServingRequestState>);
  auto it = terminal_requests_.find(id);
  if (it == terminal_requests_.end())
    return std::nullopt;
  std::map<ServingOperationId, ServingOperation> prepared_retired;
  if (it->second.phase == ServingRequestPhase::Cancelled) {
    const auto prepare = [&](const std::optional<ServingOperation> &settled) {
      if (!settled)
        return;
      if (retired_cancelled_operations_.count(settled->operation) ||
          !prepared_retired.emplace(settled->operation, *settled).second)
        scheduler_invariant_fault();
    };
    prepare(it->second.settled_operation);
    for (const auto &successor : it->second.prefill_successors)
      prepare(successor.settled_operation);
  } else if (it->second.settled_operation ||
             !it->second.prefill_successors.empty()) {
    scheduler_invariant_fault();
  }
  auto node = terminal_requests_.extract(it);
  if (node.empty())
    scheduler_invariant_fault();
  while (!prepared_retired.empty()) {
    auto retired = prepared_retired.extract(prepared_retired.begin());
    if (!retired_cancelled_operations_.insert(std::move(retired)).inserted)
      scheduler_invariant_fault();
  }
  return std::optional<ServingRequestState>(std::move(node.mapped()));
}
bool ServingSchedulerCore::idle() const { return active_requests_.empty(); }
int ServingSchedulerCore::active_request_count() const {
  return static_cast<int>(active_requests_.size());
}
int ServingSchedulerCore::terminal_request_count() const {
  return static_cast<int>(terminal_requests_.size());
}
int ServingSchedulerCore::device_ready_queue_size() const {
  int count = 0;
  for (const auto &[layer, buckets] : device_ready_queues_)
    for (const auto &[key, queue] : buckets)
      count += queue.size();
  return count;
}

void ServingSchedulerCore::validate() const {
  prefill_config_.validate();
  std::set<RequestId> unit, cpu, device;
  for (auto id : unit_start_queue_)
    if (!unit.insert(id).second)
      throw std::runtime_error("duplicate unit-start membership");
  for (auto id : cpu_ready_queue_)
    if (!cpu.insert(id).second)
      throw std::runtime_error("duplicate CPU membership");
  for (const auto &[layer, buckets] : device_ready_queues_)
    for (const auto &[key, queue] : buckets) {
      key.validate();
      if (queue.empty())
        throw std::runtime_error("empty device bucket");
      for (auto id : queue) {
        validate_device_ready(layer, key, id);
        if (!device.insert(id).second)
          throw std::runtime_error("duplicate device membership");
      }
    }
  int owned_allocation_units = 0;
  for (const auto &[id, state] : active_requests_) {
    state.validate();
    if (id != state.spec.request || terminal_requests_.count(id))
      throw std::runtime_error("active map mismatch");
    const bool in_unit = unit.count(id), in_cpu = cpu.count(id),
               in_device = device.count(id);
    if (static_cast<int>(in_unit) + static_cast<int>(in_cpu) +
            static_cast<int>(in_device) >
        1)
      throw std::runtime_error("request has multiple queue memberships");
    if (!state.current_job) {
      const bool needs_unit_start =
          state.phase == ServingRequestPhase::Prefilling ||
          state.generated_tokens < state.spec.max_new_tokens;
      if (in_unit != (needs_unit_start && !state.continuation_paused))
        throw std::runtime_error("jobless active unit-start mismatch");
    } else
      switch (state.current_job->lifecycle) {
      case ServingJobLifecycle::AwaitingUnitStart:
        if (!in_unit)
          throw std::runtime_error("unit-start lifecycle missing queue");
        break;
      case ServingJobLifecycle::AwaitingController:
        if (in_unit || in_cpu || in_device)
          throw std::runtime_error("controller lifecycle is queued");
        break;
      case ServingJobLifecycle::OperationReady:
        if (state.current_operation->execution_domain ==
                    ServingExecutionDomain::Cpu
                ? !in_cpu
                : !in_device)
          throw std::runtime_error("ready operation missing queue");
        break;
      case ServingJobLifecycle::OperationRunning:
        if (in_unit || in_cpu || in_device)
          throw std::runtime_error("running operation is queued");
        break;
      }
    const bool reserved = reservation_.has_token_reservation(id);
    // Admission may publish an already owned prefix before the first suffix
    // job claims a logical reservation. No scheduler-issued work can bypass it.
    const bool admitted_prefix_only =
        !state.current_job && state.phase == ServingRequestPhase::Prefilling &&
        state.committed_kv_tokens == state.spec.retained_prefix_tokens;
    if ((state.current_job || (state.committed_kv_tokens && !admitted_prefix_only)) &&
        !reserved)
      throw std::runtime_error("request missing token reservation");
    if (reserved && state.current_job &&
        state.current_job->required_kv_tokens >
            reservation_.reserved_token_capacity(id))
      throw std::runtime_error("job exceeds token reservation");
    if (reserved && !state.prefill_successors.empty() &&
        state.tail_job()->required_kv_tokens >
            reservation_.reserved_token_capacity(id))
      throw std::runtime_error("successor exceeds token reservation");
    const int request_units = reservation_.request_allocation_units(id);
    if (request_units >
        std::numeric_limits<int>::max() - owned_allocation_units)
      throw std::runtime_error("active request allocation count overflow");
    owned_allocation_units += request_units;
  }
  if (owned_allocation_units != reservation_.used_allocation_units())
    throw std::runtime_error("reservation authority has orphan ownership");
  for (const auto &[id, state] : terminal_requests_) {
    state.validate();
    if (id != state.spec.request || reservation_.has_token_reservation(id))
      throw std::runtime_error("terminal map mismatch");
  }
  if (retired_cancelled_operations_.size() >= next_operation_id_)
    throw std::runtime_error("retired cancellation authority count mismatch");
  if (idle() &&
      (!unit_start_queue_.empty() || !cpu_ready_queue_.empty() ||
       !device_ready_queues_.empty() || reservation_.used_allocation_units()))
    throw std::runtime_error("idle core retains resources");
}

} // namespace vulformer
