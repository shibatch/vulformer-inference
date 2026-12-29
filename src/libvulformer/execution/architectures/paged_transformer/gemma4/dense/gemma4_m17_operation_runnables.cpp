#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_m17_operation_runnables.hpp"
#include "core/process_fatal.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"

#include "execution/architectures/paged_transformer/common/cpu_float32_dense_ffn.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_embedding_finalization.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_layer_regions.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_paged_attention.hpp"
#include "execution/cpu_provider/cpu_float32_gemma4_ple_conditioning.hpp"

#include <stdexcept>

namespace vulformer {
namespace {

Gemma4M17OperationAttribution
make_attribution(const PendingModelOperation &op) {
  Gemma4M17OperationAttribution result{op.kind, 1};
  switch (op.kind) {
  case OperationKind::Gemma4PagedAttentionEnvelope:
    if (!std::get<Gemma4PagedAttentionEnvelopeRequest>(op.payload).prepared)
      throw std::invalid_argument("Gemma 4 M17 paged attention is absent");
    break;
  case OperationKind::DenseFfn:
    if (!std::get<DenseFfnRequest>(op.payload).prepared)
      throw std::invalid_argument("Gemma 4 M17 dense FFN is absent");
    break;
  case OperationKind::Gemma4Ple:
    if (!std::get<Gemma4PleRequest>(op.payload).prepared)
      throw std::invalid_argument("Gemma 4 M17 PLE is absent");
    break;
  case OperationKind::Gemma4PleConditioning:
    if (!std::get<Gemma4PleConditioningRequest>(op.payload).prepared)
      throw std::invalid_argument("Gemma 4 M17 PLE conditioning is absent");
    break;
  case OperationKind::Gemma4Finalization:
    if (!std::get<Gemma4FinalizationRequest>(op.payload).prepared)
      throw std::invalid_argument("Gemma 4 M17 finalization is absent");
    break;
  case OperationKind::Gemma4Embedding:
    if (!std::get<Gemma4EmbeddingRequest>(op.payload).prepared)
      throw std::invalid_argument("Gemma 4 M17 embedding is absent");
    break;
  default:
    throw std::invalid_argument("operation is outside dense Gemma 4 M17.5");
  }
  return result;
}

bool result_matches_authorized_output(
    const PendingModelOperation &operation,
    const ModelOperationResultPayload &result) {
  const TensorHandle *authorized = nullptr;
  const TensorHandle *actual = nullptr;
  switch (operation.kind) {
  case OperationKind::Gemma4Embedding: {
    const auto &request = std::get<Gemma4EmbeddingRequest>(operation.payload);
    const auto *value = std::get_if<Gemma4EmbeddingResult>(&result);
    if (!request.prepared || !value)
      return false;
    authorized = &request.prepared->output().tensor();
    actual = &value->output;
    break;
  }
  case OperationKind::Gemma4PleConditioning: {
    const auto &request =
        std::get<Gemma4PleConditioningRequest>(operation.payload);
    const auto *value = std::get_if<Gemma4PleConditioningResult>(&result);
    if (!request.prepared || !value)
      return false;
    authorized = &request.prepared->output().tensor();
    actual = &value->output;
    break;
  }
  case OperationKind::Gemma4PagedAttentionEnvelope: {
    const auto &request =
        std::get<Gemma4PagedAttentionEnvelopeRequest>(operation.payload);
    const auto *value =
        std::get_if<Gemma4PagedAttentionEnvelopeResult>(&result);
    if (!request.prepared || !value)
      return false;
    authorized = &request.prepared->output().tensor();
    actual = &value->output;
    break;
  }
  case OperationKind::DenseFfn: {
    const auto &request = std::get<DenseFfnRequest>(operation.payload);
    const auto *value = std::get_if<DenseFfnResult>(&result);
    if (!request.prepared || !value)
      return false;
    authorized = &request.prepared->output().tensor();
    actual = &value->output;
    break;
  }
  case OperationKind::Gemma4Ple: {
    const auto &request = std::get<Gemma4PleRequest>(operation.payload);
    const auto *value = std::get_if<Gemma4PleResult>(&result);
    if (!request.prepared || !value)
      return false;
    authorized = &request.prepared->output().tensor();
    actual = &value->output;
    break;
  }
  case OperationKind::Gemma4Finalization: {
    const auto &request =
        std::get<Gemma4FinalizationRequest>(operation.payload);
    const auto *value = std::get_if<Gemma4FinalizationResult>(&result);
    if (!request.prepared || !value)
      return false;
    authorized = &request.prepared->output().tensor();
    actual = &value->output;
    break;
  }
  default:
    return false;
  }
  return same_model_execution_tensor_view(*authorized, *actual);
}

} // namespace

namespace detail {

class Gemma4M17OperationExecution {
public:
  PendingModelOperation operation;
  Gemma4M17OperationAttribution attribution;
  ModelOperationResultPayload result;
  bool result_ready = false;

  void execute() {
    if (result_ready)
      return;
    switch (operation.kind) {
    case OperationKind::Gemma4Embedding: {
      const auto &request = std::get<Gemma4EmbeddingRequest>(operation.payload);
      if (!request.prepared)
        ::vulformer::process_fatal_invariant("gemma4 m17 operation runnables invariant");
      CpuFloat32Gemma4EmbeddingExecutor{}.execute(*request.prepared);
      result = Gemma4EmbeddingResult{request.prepared->output().tensor()};
      break;
    }
    case OperationKind::Gemma4PleConditioning: {
      const auto &request =
          std::get<Gemma4PleConditioningRequest>(operation.payload);
      if (!request.prepared)
        ::vulformer::process_fatal_invariant("gemma4 m17 operation runnables invariant");
      CpuFloat32Gemma4PleConditioningExecutor{}.execute(*request.prepared);
      result = Gemma4PleConditioningResult{request.prepared->output().tensor()};
      break;
    }
    case OperationKind::Gemma4PagedAttentionEnvelope: {
      const auto &request =
          std::get<Gemma4PagedAttentionEnvelopeRequest>(operation.payload);
      if (!request.prepared)
        ::vulformer::process_fatal_invariant("gemma4 m17 operation runnables invariant");
      CpuFloat32Gemma4PagedAttentionEnvelopeExecutor{}.execute(
          *request.prepared);
      result = Gemma4PagedAttentionEnvelopeResult{
          request.prepared->output().tensor()};
      break;
    }
    case OperationKind::DenseFfn: {
      const auto &request = std::get<DenseFfnRequest>(operation.payload);
      if (!request.prepared)
        ::vulformer::process_fatal_invariant("gemma4 m17 operation runnables invariant");
      CpuFloat32DenseFfnExecutor{}.execute(*request.prepared);
      result = DenseFfnResult{request.prepared->output().tensor()};
      break;
    }
    case OperationKind::Gemma4Ple: {
      const auto &request = std::get<Gemma4PleRequest>(operation.payload);
      if (!request.prepared)
        ::vulformer::process_fatal_invariant("gemma4 m17 operation runnables invariant");
      CpuFloat32Gemma4PleExecutor{}.execute(*request.prepared);
      result = Gemma4PleResult{request.prepared->output().tensor()};
      break;
    }
    case OperationKind::Gemma4Finalization: {
      const auto &request =
          std::get<Gemma4FinalizationRequest>(operation.payload);
      if (!request.prepared)
        ::vulformer::process_fatal_invariant("gemma4 m17 operation runnables invariant");
      CpuFloat32Gemma4FinalizationExecutor{}.execute(*request.prepared);
      result = Gemma4FinalizationResult{request.prepared->output().tensor()};
      break;
    }
    default:
      ::vulformer::process_fatal_invariant("gemma4 m17 operation runnables invariant");
    }
  }
};

} // namespace detail

Gemma4M17OperationPublication::Gemma4M17OperationPublication(
    CpuExecutionGroupInstance instance,
    std::shared_ptr<detail::Gemma4M17OperationExecution> execution) noexcept
    : instance_(std::move(instance)), execution_(std::move(execution)) {}

void Gemma4M17OperationPublication::publish_and_acknowledge(
    CpuAsyncExecutionRuntime &runtime, const CpuCompletionRecord &completion,
    Gemma4M17PublishedOperation &published) noexcept {
  if (consumed_ || !execution_)
    ::vulformer::process_fatal_invariant("gemma4 m17 operation runnables invariant");
  CpuProviderSettlement::claim(runtime, completion, instance_)
      .publish_and_acknowledge([&] {
        published = {execution_->operation.sequence,
                     std::move(execution_->result), execution_->attribution};
      });
  consumed_ = true;
  execution_.reset();
  instance_ = {};
}

void Gemma4M17OperationPublication::publish_and_acknowledge(
    CpuExecutionProducer &producer, const CpuCompletionRecord &completion,
    Gemma4M17PublishedOperation &published) noexcept {
  if (consumed_ || !execution_)
    ::vulformer::process_fatal_invariant("gemma4 m17 operation runnables invariant");
  CpuProviderSettlement::claim(producer, completion, instance_)
      .publish_and_acknowledge([&] {
        published = {execution_->operation.sequence,
                     std::move(execution_->result), execution_->attribution};
      });
  consumed_ = true;
  execution_.reset();
  instance_ = {};
}

Gemma4M17OperationSubmission
Gemma4M17OperationSubmission::prepare(CpuExecutionGroupIdentity identity,
                                      PendingModelOperation operation) {
  if (identity.value == 0)
    throw std::invalid_argument("Gemma 4 M17 group identity is zero");
  const auto attribution = make_attribution(operation);
  auto execution = std::make_shared<detail::Gemma4M17OperationExecution>();
  execution->attribution = attribution;
  execution->operation = std::move(operation);
  CpuExecutionGroupPreparation preparation;
  preparation.identity = identity;
  preparation.ready_capacity = 1;
  preparation.joins = {{1, std::nullopt}};
  preparation.runnables = {{0, 0, true, [execution] {
                              execution->execute();
                              return;
                            }}};
  auto group = CpuExecutionGroup::prepare(std::move(preparation));
  auto publication = Gemma4M17OperationPublication(group.instance(), execution);
  return {std::move(group), std::move(publication), execution->attribution};
}

Gemma4M17OperationSubmission
Gemma4M17OperationSubmission::prepare_validated_result(
    CpuExecutionGroupIdentity identity, PendingModelOperation operation,
    ModelOperationResultPayload result) {
  if (identity.value == 0)
    throw std::invalid_argument("Gemma 4 M17 group identity is zero");
  const auto attribution = make_attribution(operation);
  if (!result_matches_authorized_output(operation, result))
    throw std::invalid_argument(
        "Gemma 4 M17 result does not match the authorized operation output");
  auto execution = std::make_shared<detail::Gemma4M17OperationExecution>();
  execution->attribution = attribution;
  execution->operation = std::move(operation);
  execution->result = std::move(result);
  execution->result_ready = true;
  CpuExecutionGroupPreparation preparation;
  preparation.identity = identity;
  preparation.ready_capacity = 1;
  preparation.joins = {{1, std::nullopt}};
  preparation.runnables = {{0, 0, true, [execution] {
                              execution->execute();
                              return;
                            }}};
  auto group = CpuExecutionGroup::prepare(std::move(preparation));
  auto publication = Gemma4M17OperationPublication(group.instance(), execution);
  return {std::move(group), std::move(publication), execution->attribution};
}

Gemma4M17OperationSubmission::Gemma4M17OperationSubmission(
    CpuExecutionGroup group, Gemma4M17OperationPublication publication,
    Gemma4M17OperationAttribution attribution) noexcept
    : group_(std::move(group)), publication_(std::move(publication)),
      attribution_(attribution) {}

CpuExecutionGroup &Gemma4M17OperationSubmission::group() noexcept {
  return group_;
}
Gemma4M17OperationPublication
Gemma4M17OperationSubmission::take_publication() noexcept {
  return std::move(publication_);
}
const Gemma4M17OperationAttribution &
Gemma4M17OperationSubmission::attribution() const noexcept {
  return attribution_;
}

} // namespace vulformer
