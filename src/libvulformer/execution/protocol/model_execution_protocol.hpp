#pragma once

#include "execution/protocol/model_execution_task_identity.hpp"
#include "core/process_fatal.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "execution/protocol/provider_progress_notifier.hpp"

#include <coroutine>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>

namespace vulformer {

enum class OperationKind;

template <OperationKind Kind> struct TypedModelOperation;

struct ModelExecutionTaskPromise; // Forward declare

enum class ModelExecutionTaskState {
  Empty,     // empty or moved-from
  Suspended, // suspended and resumable
  Waiting,   // waiting for an external operation
  Resuming,  // accepted completion is resuming the coroutine
  Success,   // completed successfully
  Cancelled  // completed via cancellation
};

class ProviderInstanceIdentity {
public:
  ProviderInstanceIdentity() noexcept = default;
  explicit ProviderInstanceIdentity(std::uint64_t value) noexcept
      : value_(value) {}
  bool is_valid() const noexcept { return value_ != 0; }
  std::uint64_t value() const noexcept { return value_; }
  bool operator==(const ProviderInstanceIdentity &) const noexcept = default;

private:
  std::uint64_t value_ = 0;
};

class ProviderReadinessGeneration {
public:
  ProviderReadinessGeneration() noexcept = default;
  explicit ProviderReadinessGeneration(std::uint64_t value) noexcept
      : value_(value) {}
  bool is_valid() const noexcept { return value_ != 0; }
  std::uint64_t value() const noexcept { return value_; }
  bool operator==(const ProviderReadinessGeneration &) const noexcept = default;

private:
  std::uint64_t value_ = 0;
};

class ProviderRouteSlot {
public:
  ProviderRouteSlot() noexcept = default;
  explicit ProviderRouteSlot(std::size_t value) noexcept : value_(value) {}
  bool is_valid() const noexcept { return value_ != 0; }
  std::size_t value() const noexcept { return value_; }
  std::size_t index() const noexcept {
    if (!is_valid())
      ::vulformer::process_fatal_invariant("model execution protocol invariant");
    return value_ - 1;
  }
  bool operator==(const ProviderRouteSlot &) const noexcept = default;

private:
  std::size_t value_ = 0;
};

enum class ProviderCompletionDisposition { Completed, Cancelled };

inline bool is_valid_provider_completion_disposition(
    ProviderCompletionDisposition disposition) noexcept {
  switch (disposition) {
  case ProviderCompletionDisposition::Completed:
  case ProviderCompletionDisposition::Cancelled:
    return true;
  }
  return false;
}

struct ProviderSubmissionIdentity {
  ProviderInstanceIdentity provider;
  ModelExecutionRequestId request;
  std::uint64_t request_epoch = 0;
  ProviderRouteSlot slot;

  bool is_valid() const noexcept {
    return provider.is_valid() && request.is_valid() && request_epoch != 0 &&
           slot.is_valid();
  }
  bool operator==(const ProviderSubmissionIdentity &) const noexcept = default;
};

struct ProviderReadyRoute {
  ProviderInstanceIdentity provider;
  ProviderReadinessGeneration generation;
  ModelExecutionRequestId request;
  std::uint64_t request_epoch = 0;
  ProviderCompletionDisposition disposition =
      ProviderCompletionDisposition::Completed;
  ProviderRouteSlot slot;

  bool is_valid() const noexcept {
    return provider.is_valid() && generation.is_valid() && request.is_valid() &&
           request_epoch != 0 &&
           is_valid_provider_completion_disposition(disposition) &&
           slot.is_valid();
  }
  bool operator==(const ProviderReadyRoute &) const noexcept = default;
};

#define VULFORMER_MODEL_OPERATION_CONTRACTS(X)                                 \
  X(TestModel, TestModelRequest, TestModelOperationResult,                     \
    "TestModelOperationResult")                                                \
  X(CpuReference, CpuReferenceRequest, CpuReferenceResult,                     \
    "CpuReferenceResult")                                                      \
  X(Increment, IncrementRequest, IncrementResult, "IncrementResult")           \
  X(Gemma4AttentionEnvelope, Gemma4AttentionEnvelopeRequest,                   \
    Gemma4AttentionEnvelopeResult, "Gemma4AttentionEnvelopeResult")            \
  X(Gemma4PagedAttentionEnvelope, Gemma4PagedAttentionEnvelopeRequest,         \
    Gemma4PagedAttentionEnvelopeResult, "Gemma4PagedAttentionEnvelopeResult")  \
  X(DenseFfn, DenseFfnRequest, DenseFfnResult, "DenseFfnResult")               \
  X(Gemma4Ple, Gemma4PleRequest, Gemma4PleResult, "Gemma4PleResult")           \
  X(Gemma4Embedding, Gemma4EmbeddingRequest, Gemma4EmbeddingResult,            \
    "Gemma4EmbeddingResult")                                                   \
  X(Gemma4PleConditioning, Gemma4PleConditioningRequest,                       \
    Gemma4PleConditioningResult, "Gemma4PleConditioningResult")                \
  X(Gemma4Finalization, Gemma4FinalizationRequest, Gemma4FinalizationResult,   \
    "Gemma4FinalizationResult")                                                \
  X(GptOssFullAttention, GptOssFullAttentionRequest,                           \
    GptOssFullAttentionResult, "GptOssFullAttentionResult")                    \
  X(GptOssSlidingAttention, GptOssSlidingAttentionRequest,                     \
    GptOssSlidingAttentionResult, "GptOssSlidingAttentionResult")              \
  X(GptOssPagedAttention, GptOssPagedAttentionRequest,                         \
    GptOssPagedAttentionResult, "GptOssPagedAttentionResult")                  \
  X(RoutedExperts, RoutedExpertsRequest, RoutedExpertsResult,                  \
    "RoutedExpertsResult")                                                     \
  X(EmbeddingLookup, EmbeddingLookupRequest, EmbeddingLookupResult,            \
    "EmbeddingLookupResult")                                                   \
  X(DensePrimitive, DensePrimitiveRequest, DensePrimitiveResult,               \
    "DensePrimitiveResult")                                                    \
  X(PagedCachedAttention, PagedCachedAttentionRequest,                         \
    PagedCachedAttentionResult, "PagedCachedAttentionResult")                  \
  X(DenseTransformerUnit, DenseTransformerUnitRequest,                         \
    DenseTransformerUnitResult, "DenseTransformerUnitResult")                  \
  X(MixtralUnit, MixtralUnitRequest, MixtralUnitResult, "MixtralUnitResult")   \
  X(Qwen3MoeUnit, Qwen3MoeUnitRequest, Qwen3MoeUnitResult,                     \
    "Qwen3MoeUnitResult")                                                      \
  X(Gemma4MoeUnit, Gemma4MoeUnitRequest, Gemma4MoeUnitResult,                  \
    "Gemma4MoeUnitResult")                                                     \
  X(GptOssM17Unit, GptOssM17UnitRequest, GptOssM17UnitResult,                  \
    "GptOssM17UnitResult")                                                     \
  X(DeepSeekV2Unit, DeepSeekV2UnitRequest, DeepSeekV2UnitResult,               \
    "DeepSeekV2UnitResult")                                                    \
  X(DeepSeekV3Unit, DeepSeekV3UnitRequest, DeepSeekV3UnitResult,               \
    "DeepSeekV3UnitResult")                                                    \
  X(DeepSeekV2Layer, DeepSeekV2LayerRequest, DeepSeekV2LayerResult,            \
    "DeepSeekV2LayerResult")                                                   \
  X(DeepSeekV3Layer, DeepSeekV3LayerRequest, DeepSeekV3LayerResult,            \
    "DeepSeekV3LayerResult")                                                   \
  X(SiglipVisionStage, SiglipVisionStageRequest, SiglipVisionStageResult,       \
    "SiglipVisionStageResult")

enum class OperationKind {
#define VULFORMER_OPERATION_ENUM(kind, request, result, name) kind,
  VULFORMER_MODEL_OPERATION_CONTRACTS(VULFORMER_OPERATION_ENUM)
#undef VULFORMER_OPERATION_ENUM
};

inline constexpr std::size_t operation_kind_count =
#define VULFORMER_OPERATION_COUNT(kind, request, result, name) +1
    0 VULFORMER_MODEL_OPERATION_CONTRACTS(VULFORMER_OPERATION_COUNT);
#undef VULFORMER_OPERATION_COUNT

class PreparedCpuFloat32Gemma4AttentionEnvelope;
class PreparedCpuFloat32Gemma4PagedAttentionEnvelope;
class PreparedCpuFloat32DenseFfn;
class PreparedCpuFloat32Gemma4Ple;
class PreparedCpuFloat32Gemma4Embedding;
class PreparedCpuFloat32Gemma4PleConditioning;
class PreparedCpuFloat32Gemma4Finalization;
class PreparedCpuFloat32GptOssAttention;
class PreparedCpuFloat32GptOssSlidingAttention;
class PreparedCpuFloat32RoutedExperts;
class PreparedCpuFloat32EmbeddingLookup;
class PreparedCpuFloat32RmsNorm;
class PreparedCpuFloat32ResidualAdd;
class PreparedCpuFloat32LinearProjection;
class PreparedCpuFloat32PagedCachedAttention;
class PreparedDenseTransformerUnit;
class PreparedMixtralUnit;
class PreparedQwen3MoeUnit;
class PreparedGemma4MoeUnit;
class PreparedGptOssM17Unit;
class PreparedDeepSeekV2Unit;
class PreparedDeepSeekV3Unit;
class PreparedCpuFloat32DeepSeekV2Layer;
class PreparedCpuFloat32DeepSeekV3Layer;
class PreparedSiglipVisionStage;

template <typename Prepared, OperationKind Kind>
struct PreparedTensorOperationRequest {
  std::shared_ptr<const Prepared> prepared;
  const TensorHandle *authorized_output = nullptr;

  PreparedTensorOperationRequest() = default;
  PreparedTensorOperationRequest(std::shared_ptr<const Prepared> prepared_value)
      : prepared(std::move(prepared_value)),
        authorized_output(prepared ? &prepared->output().tensor() : nullptr) {}

  bool operator==(const PreparedTensorOperationRequest &other) const noexcept {
    return prepared == other.prepared;
  }
};

using Gemma4AttentionEnvelopeRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32Gemma4AttentionEnvelope,
                                   OperationKind::Gemma4AttentionEnvelope>;
using DenseFfnRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32DenseFfn,
                                   OperationKind::DenseFfn>;
using Gemma4PleRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32Gemma4Ple,
                                   OperationKind::Gemma4Ple>;
struct Gemma4AttentionEnvelopeResult {
  TensorHandle output;
};
using Gemma4PagedAttentionEnvelopeRequest = PreparedTensorOperationRequest<
    PreparedCpuFloat32Gemma4PagedAttentionEnvelope,
    OperationKind::Gemma4PagedAttentionEnvelope>;
struct Gemma4PagedAttentionEnvelopeResult {
  TensorHandle output;
};
struct DenseFfnResult {
  TensorHandle output;
};
struct Gemma4PleResult {
  TensorHandle output;
};
using Gemma4EmbeddingRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32Gemma4Embedding,
                                   OperationKind::Gemma4Embedding>;
using Gemma4PleConditioningRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32Gemma4PleConditioning,
                                   OperationKind::Gemma4PleConditioning>;
using Gemma4FinalizationRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32Gemma4Finalization,
                                   OperationKind::Gemma4Finalization>;
struct Gemma4EmbeddingResult {
  TensorHandle output;
};
struct Gemma4PleConditioningResult {
  TensorHandle output;
};
struct Gemma4FinalizationResult {
  TensorHandle output;
};
using GptOssFullAttentionRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32GptOssAttention,
                                   OperationKind::GptOssFullAttention>;
struct GptOssFullAttentionResult {
  TensorHandle output;
};
using GptOssSlidingAttentionRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32GptOssSlidingAttention,
                                   OperationKind::GptOssSlidingAttention>;
struct GptOssSlidingAttentionResult {
  TensorHandle output;
};
using GptOssPagedAttentionRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32GptOssSlidingAttention,
                                   OperationKind::GptOssPagedAttention>;
struct GptOssPagedAttentionResult {
  TensorHandle output;
};
using RoutedExpertsRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32RoutedExperts,
                                   OperationKind::RoutedExperts>;
struct RoutedExpertsResult {
  TensorHandle output;
};
using EmbeddingLookupRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32EmbeddingLookup,
                                   OperationKind::EmbeddingLookup>;
struct EmbeddingLookupResult {
  TensorHandle output;
};
struct DensePrimitiveRequest {
  using Prepared =
      std::variant<std::shared_ptr<const PreparedCpuFloat32RmsNorm>,
                   std::shared_ptr<const PreparedCpuFloat32ResidualAdd>,
                   std::shared_ptr<const PreparedCpuFloat32LinearProjection>>;
  Prepared prepared;
  TensorHandle authorized_output;
  DensePrimitiveRequest() = default;
  template <typename PreparedValue>
  explicit DensePrimitiveRequest(PreparedValue prepared_value)
      : prepared(std::move(prepared_value)),
        authorized_output(std::visit(
            [](const auto &value) {
              return value ? value->output().tensor() : TensorHandle{};
            },
            prepared)) {}
  bool operator==(const DensePrimitiveRequest &other) const noexcept {
    return prepared == other.prepared;
  }
  TensorHandle output() const { return authorized_output; }
};
struct DensePrimitiveResult {
  TensorHandle output;
};
using PagedCachedAttentionRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32PagedCachedAttention,
                                   OperationKind::PagedCachedAttention>;
struct PagedCachedAttentionResult {
  TensorHandle output;
};
using DenseTransformerUnitRequest =
    PreparedTensorOperationRequest<PreparedDenseTransformerUnit,
                                   OperationKind::DenseTransformerUnit>;
struct DenseTransformerUnitResult {
  TensorHandle output;
  std::optional<std::int64_t> selected_token;
  // The constrained decode owner has already retired every later physical
  // layer and final GPU selection for this token. E02, scheduler, and KV
  // authority still settle in their canonical service owner.
  bool aggregate_decode_completed = false;
  // The covering GPU command also completed the inclusive local device
  // span. The first unit still owns E02; the coordinator commits the covered
  // semantic units before handing this endpoint activation to the next owner.
  struct CoveredLocalSpan {
    std::size_t last_unit_index;
    TensorHandle output;
    bool activation_downloaded = false;
  };
  std::optional<CoveredLocalSpan> covered_local_span;
};
using MixtralUnitRequest =
    PreparedTensorOperationRequest<PreparedMixtralUnit,
                                   OperationKind::MixtralUnit>;
struct MixtralUnitResult {
  TensorHandle output;
};
using Qwen3MoeUnitRequest =
    PreparedTensorOperationRequest<PreparedQwen3MoeUnit,
                                   OperationKind::Qwen3MoeUnit>;
struct Qwen3MoeUnitResult {
  TensorHandle output;
};
using Gemma4MoeUnitRequest =
    PreparedTensorOperationRequest<PreparedGemma4MoeUnit,
                                   OperationKind::Gemma4MoeUnit>;
struct Gemma4MoeUnitResult {
  TensorHandle output;
  // Present after a GPU finalization or complete decode selected this token.
  std::optional<std::int64_t> compiled_token;
  // Physical completion is independent of whether host policy selects a token.
  // Semantic settlement and KV publication still belong to the coordinator.
  bool aggregate_decode_completed = false;
};
using GptOssM17UnitRequest =
    PreparedTensorOperationRequest<PreparedGptOssM17Unit,
                                   OperationKind::GptOssM17Unit>;
struct GptOssM17UnitResult {
  TensorHandle output;
};
using DeepSeekV2UnitRequest =
    PreparedTensorOperationRequest<PreparedDeepSeekV2Unit,
                                   OperationKind::DeepSeekV2Unit>;
struct DeepSeekV2UnitResult {
  TensorHandle output;
};
using DeepSeekV3UnitRequest =
    PreparedTensorOperationRequest<PreparedDeepSeekV3Unit,
                                   OperationKind::DeepSeekV3Unit>;
struct DeepSeekV3UnitResult {
  TensorHandle output;
};
using DeepSeekV2LayerRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32DeepSeekV2Layer,
                                   OperationKind::DeepSeekV2Layer>;
struct DeepSeekV2LayerResult {
  TensorHandle output;
};
using DeepSeekV3LayerRequest =
    PreparedTensorOperationRequest<PreparedCpuFloat32DeepSeekV3Layer,
                                   OperationKind::DeepSeekV3Layer>;
struct DeepSeekV3LayerResult {
  TensorHandle output;
};
using SiglipVisionStageRequest =
    PreparedTensorOperationRequest<PreparedSiglipVisionStage,
                                   OperationKind::SiglipVisionStage>;
struct SiglipVisionStageResult {
  TensorHandle output;
};

class ModelExecutionCancelled : public std::exception {
public:
  const char *what() const noexcept override {
    return "Model execution cancelled";
  }
};

struct TestModelOperationResult {
  std::int32_t output = 0;

  bool operator==(const TestModelOperationResult &other) const noexcept {
    return output == other.output;
  }
};

struct TestModelRequest {
  std::int32_t input = 0;
  std::int32_t scale = 0;

  bool operator==(const TestModelRequest &other) const noexcept {
    return input == other.input && scale == other.scale;
  }
};

struct CpuReferenceRequest {
  int input = 0;

  bool operator==(const CpuReferenceRequest &other) const noexcept {
    return input == other.input;
  }
};

struct CpuReferenceResult {
  int output = 0;
  CpuReferenceResult() = default;
  explicit CpuReferenceResult(int out) : output(out) {}

  bool operator==(const CpuReferenceResult &other) const noexcept {
    return output == other.output;
  }
};

struct IncrementRequest {
  int input = 0;

  bool operator==(const IncrementRequest &other) const noexcept {
    return input == other.input;
  }
};

struct IncrementResult {
  int output = 0;
  IncrementResult() = default;
  explicit IncrementResult(int out) : output(out) {}

  bool operator==(const IncrementResult &other) const noexcept {
    return output == other.output;
  }
};

// --- Operation Traits ---

template <OperationKind Kind> struct ModelOperationTraits;

#define VULFORMER_DECLARE_OPERATION_TRAITS(kind_value, request, result,        \
                                           diagnostic)                         \
  template <> struct ModelOperationTraits<OperationKind::kind_value> {         \
    using request_type = request;                                              \
    using result_type = result;                                                \
    static constexpr const char *name() { return diagnostic; }                 \
    static constexpr OperationKind kind() {                                    \
      return OperationKind::kind_value;                                        \
    }                                                                          \
    static void validate_result(const request_type &, const result_type &);    \
  };
VULFORMER_MODEL_OPERATION_CONTRACTS(VULFORMER_DECLARE_OPERATION_TRAITS)
#undef VULFORMER_DECLARE_OPERATION_TRAITS

inline const char *get_diagnostic_result_name(OperationKind kind) {
  switch (kind) {
#define VULFORMER_DIAGNOSTIC_CASE(kind_value, request, result, diagnostic)     \
  case OperationKind::kind_value:                                              \
    return ModelOperationTraits<OperationKind::kind_value>::name();
    VULFORMER_MODEL_OPERATION_CONTRACTS(VULFORMER_DIAGNOSTIC_CASE)
#undef VULFORMER_DIAGNOSTIC_CASE
  }
  return "UnknownResult";
}

template <typename T> struct ResultToOperationKind;

#define VULFORMER_DECLARE_RESULT_KIND(kind_value, request, result, diagnostic) \
  template <> struct ResultToOperationKind<result> {                           \
    static constexpr OperationKind kind = OperationKind::kind_value;           \
  };
VULFORMER_MODEL_OPERATION_CONTRACTS(VULFORMER_DECLARE_RESULT_KIND)
#undef VULFORMER_DECLARE_RESULT_KIND

template <typename Result>
concept SupportedModelOperationResult =
    requires { ResultToOperationKind<std::remove_cvref_t<Result>>::kind; };

// --- ModelOperationIdentity Definition ---

class ModelOperationIdentity {
public:
  ModelOperationIdentity() noexcept = default;

  bool operator==(const ModelOperationIdentity &other) const noexcept {
    return sequence_ == other.sequence_ && anchor_ == other.anchor_;
  }
  bool operator!=(const ModelOperationIdentity &other) const noexcept {
    return !(*this == other);
  }

  bool is_valid() const noexcept { return anchor_ != nullptr; }

private:
  std::shared_ptr<char> anchor_ = nullptr;
  std::uint64_t sequence_ = 0;

  template <OperationKind Kind> friend struct TypedModelOperation;
  friend class ModelExecutionTask;

  template <OperationKind Kind>
  friend void publish_operation_common(ModelExecutionTaskPromise &promise,
                                       const TypedModelOperation<Kind> &op);
};

// --- Pending Operation Representation ---

using ModelOperationRequestPayload = std::variant<
    std::monostate, TestModelRequest, CpuReferenceRequest, IncrementRequest,
    Gemma4AttentionEnvelopeRequest, Gemma4PagedAttentionEnvelopeRequest,
    DenseFfnRequest, Gemma4PleRequest, Gemma4EmbeddingRequest,
    Gemma4PleConditioningRequest, Gemma4FinalizationRequest,
    GptOssFullAttentionRequest, GptOssSlidingAttentionRequest,
    GptOssPagedAttentionRequest, RoutedExpertsRequest, EmbeddingLookupRequest,
    DensePrimitiveRequest, PagedCachedAttentionRequest,
    DenseTransformerUnitRequest,
    MixtralUnitRequest, Qwen3MoeUnitRequest, Gemma4MoeUnitRequest,
    GptOssM17UnitRequest, DeepSeekV2UnitRequest, DeepSeekV3UnitRequest,
    DeepSeekV2LayerRequest, DeepSeekV3LayerRequest, SiglipVisionStageRequest>;

using ModelOperationResultPayload =
    std::variant<std::monostate, TestModelOperationResult, CpuReferenceResult,
                 IncrementResult, Gemma4AttentionEnvelopeResult,
                 Gemma4PagedAttentionEnvelopeResult, DenseFfnResult,
                 Gemma4PleResult, Gemma4EmbeddingResult,
                 Gemma4PleConditioningResult, Gemma4FinalizationResult,
                 GptOssFullAttentionResult, GptOssSlidingAttentionResult,
                 GptOssPagedAttentionResult, RoutedExpertsResult,
                 EmbeddingLookupResult, DensePrimitiveResult,
                 PagedCachedAttentionResult, DenseTransformerUnitResult,
                 MixtralUnitResult,
                 Qwen3MoeUnitResult, Gemma4MoeUnitResult, GptOssM17UnitResult,
                 DeepSeekV2UnitResult, DeepSeekV3UnitResult,
                 DeepSeekV2LayerResult, DeepSeekV3LayerResult,
                 SiglipVisionStageResult>;

struct PendingModelOperation {
  ModelOperationIdentity sequence;
  ModelExecutionUnitIdentity unit_identity;
  OperationKind kind = OperationKind::TestModel;
  ModelOperationRequestPayload payload;
};

class ModelExecutionTask;

} // namespace vulformer
