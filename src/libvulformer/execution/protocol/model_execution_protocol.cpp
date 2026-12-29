#include "execution/protocol/model_execution_protocol.hpp"

#include <stdexcept>

namespace vulformer {

void ModelOperationTraits<OperationKind::TestModel>::validate_result(
    const request_type &, const result_type &) {}
void ModelOperationTraits<OperationKind::CpuReference>::validate_result(
    const request_type &, const result_type &) {}
void ModelOperationTraits<OperationKind::Increment>::validate_result(
    const request_type &, const result_type &) {}

#define VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(kind_value, diagnostic)      \
  void ModelOperationTraits<OperationKind::kind_value>::validate_result(       \
      const request_type &request, const result_type &result) {                \
    if (!request.prepared || !request.authorized_output ||                     \
        !same_model_execution_tensor_view(result.output,                       \
                                          *request.authorized_output))         \
      throw std::runtime_error(diagnostic);                                    \
  }
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    Gemma4AttentionEnvelope, "Gemma 4 attention result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    Gemma4PagedAttentionEnvelope,
    "Gemma 4 paged attention result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(DenseFfn,
                                          "dense FFN result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(Gemma4Ple,
                                          "Gemma 4 PLE result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    Gemma4Embedding, "Gemma 4 embedding result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    Gemma4PleConditioning, "Gemma 4 PLE conditioning result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    Gemma4Finalization, "Gemma 4 finalization result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    GptOssFullAttention, "GPT-OSS attention result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    GptOssSlidingAttention, "GPT-OSS sliding attention result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    GptOssPagedAttention, "GPT-OSS paged attention result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(RoutedExperts,
                                          "routed-expert result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    EmbeddingLookup, "embedding-lookup result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    PagedCachedAttention, "paged cached attention result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    DenseTransformerUnit, "dense Transformer unit result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(MixtralUnit,
                                          "Mixtral unit result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    Qwen3MoeUnit, "Qwen 3 MoE unit result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    Gemma4MoeUnit, "Gemma 4 MoE unit result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    GptOssM17Unit, "GPT-OSS M17 unit result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    DeepSeekV2Unit, "DeepSeek V2 unit result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    DeepSeekV3Unit, "DeepSeek V3 unit result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    DeepSeekV2Layer, "DeepSeek V2 layer result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    DeepSeekV3Layer, "DeepSeek V3 layer result view mismatch")
VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION(
    SiglipVisionStage, "SigLIP vision stage result view mismatch")
#undef VULFORMER_DEFINE_TENSOR_RESULT_VALIDATION

void ModelOperationTraits<OperationKind::DensePrimitive>::validate_result(
    const request_type &request, const result_type &result) {
  const bool has_prepared = std::visit(
      [](const auto &prepared) { return static_cast<bool>(prepared); },
      request.prepared);
  if (!has_prepared || !same_model_execution_tensor_view(
                           result.output, request.authorized_output))
    throw std::runtime_error("dense primitive result view mismatch");
}

} // namespace vulformer
