#include "transformer_vulkan_execution_profile.hpp"

#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"
#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"

namespace vulformer {
namespace {
// The physical profile must retain its caller's package root as well as source
// bindings. Check both ingress authorities before any semantic preparation.
ModelInstanceAuthority
validate_profile_ingress(ModelInstanceAuthority model_instance,
                         const std::shared_ptr<const void> &lifetime_owner) {
  if (!model_instance.is_valid())
    throw std::invalid_argument(
        "Transformer Vulkan profile model authority is absent");
  if (!lifetime_owner)
    throw std::invalid_argument(
        "Transformer Vulkan profile lifetime owner is absent");
  return model_instance;
}
} // namespace

// Compile no physical resources here. The shared description validates source
// facts first; this adapter then resolves the declared Vulkan composition.
TransformerVulkanExecutionProfile::TransformerVulkanExecutionProfile(
    ModelInstanceAuthority model_instance, TransformerExecutionConfig config,
    TransformerGlobalParameters global,
    std::vector<TransformerLayerParameters> layers,
    std::shared_ptr<const void> lifetime_owner,
    std::shared_ptr<const PackedGgufModelPackage> packed_source,
    std::shared_ptr<const TransformerPackedExpertAuthority>
        packed_expert_authority,
    TransformerVulkanEvaluationComposition evaluation_composition,
    std::shared_ptr<const Qwen4MoeModelPackage> qwen4)
    : description_(validate_profile_ingress(model_instance, lifetime_owner),
                   std::move(config), std::move(global), std::move(layers),
                   std::move(packed_source),
                   std::move(packed_expert_authority), qwen4.get()),
      lifetime_owner_(std::move(lifetime_owner)),
      evaluation_composition_(evaluation_composition),
      qwen4_(std::move(qwen4)) {
  if ((qwen4_ ? qwen4_->streams : 0) != this->config().parallel_residual_streams ||
      (qwen4_ && (qwen4_->layers.size() != this->config().layer_count ||
                  this->config().activation_storage != ActivationStorageMode::Float32 ||
                  evaluation_composition !=
                      TransformerVulkanEvaluationComposition::PerLayer)))
    throw std::invalid_argument("Invalid Vulkan parallel residual stream execution profile");
  // Float32 recurrent and dense extended-rotary kernels consume source
  // semantics directly. Reject the remaining representation/MLA combinations
  // before resource publication; never reinterpret recurrence as paged KV.
  const char *unimplemented =
      description_.config().gated_delta &&
              description_.config().activation_storage != ActivationStorageMode::Float32
          ? "reduced-storage gated delta attention"
      : description_.config().mla_attention &&
              (description_.config().attention_query_gate ||
               !description_.config().rope_long_inverse_frequencies.empty() ||
               description_.config().rotary_split_half_span)
          ? "MLA query gates or extended rotary pairing"
          : nullptr;
  if (unimplemented)
    throw std::invalid_argument(std::string("Vulkan ") + unimplemented + " is not implemented");
  if (evaluation_composition !=
          TransformerVulkanEvaluationComposition::PerLayer &&
      ((description_.config().has_routed_experts() &&
        (evaluation_composition !=
         TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort)) ||
       (description_.config().ple_enabled &&
        evaluation_composition !=
            TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort)))
    throw std::invalid_argument(
        "ordered Vulkan evaluation profile is incompatible");
}

TransformerVulkanExecutionProfile::~TransformerVulkanExecutionProfile() =
    default;

ModelInstanceAuthority
TransformerVulkanExecutionProfile::model_instance() const noexcept {
  return description_.model_instance();
}

const TransformerExecutionConfig &
TransformerVulkanExecutionProfile::config() const noexcept {
  return description_.config();
}

const TransformerExecutionConfig &
TransformerVulkanExecutionProfile::layer_config(std::size_t layer) const {
  return description_.layer_config(layer);
}

const TransformerGlobalParameters &
TransformerVulkanExecutionProfile::global() const noexcept {
  return description_.global();
}

const TransformerLayerParameters &
TransformerVulkanExecutionProfile::layer(std::size_t index) const {
  return description_.layer(index);
}

bool TransformerVulkanExecutionProfile::has_packed_weights() const noexcept {
  return description_.has_packed_weights();
}

bool TransformerVulkanExecutionProfile::has_packed_projection_weights()
    const noexcept {
  return description_.has_packed_projection_weights();
}

bool TransformerVulkanExecutionProfile::has_bf16_weights() const noexcept {
  return description_.has_bf16_weights();
}

const std::shared_ptr<const PackedGgufModelPackage> &
TransformerVulkanExecutionProfile::packed_source() const noexcept {
  return description_.packed_source();
}

const std::shared_ptr<const TransformerPackedExpertAuthority> &
TransformerVulkanExecutionProfile::packed_expert_authority() const noexcept {
  return description_.packed_expert_authority();
}

const std::shared_ptr<const void> &
TransformerVulkanExecutionProfile::lifetime_owner() const noexcept {
  return lifetime_owner_;
}

bool TransformerVulkanExecutionProfile::supports_ordered_evaluation(
    std::size_t request_slots) const noexcept {
  return request_slots == 1 && description_.has_packed_projection_weights() &&
         evaluation_composition_ !=
             TransformerVulkanEvaluationComposition::PerLayer;
}

bool TransformerVulkanExecutionProfile::supports_decode_cohort_evaluation(
    std::size_t request_count, std::size_t rows) const noexcept {
  return !decode_cohort_failure(request_count, rows);
}

bool TransformerVulkanExecutionProfile::supports_cyclic_decode_workspace(
    std::size_t rows) const noexcept {
  if (supports_decode_cohort_evaluation(1, rows))
    return true;
  const auto &config = description_.config();
  // Layer-scoped attention execution uses the same workspace geometry without
  // requiring an evaluation-wide command. Keep that recording policy separate
  // from the resource plan needed by retained pre/post phases.
  if (evaluation_composition_ == TransformerVulkanEvaluationComposition::PerLayer)
    return rows > 0 && rows <= config.maximum_sequence_length;
  return rows > 0 && rows <= config.maximum_sequence_length &&
         evaluation_composition_ ==
             TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort &&
         config.combines_dense_and_routed_experts() &&
         !description_.packed_expert_authority();
}

std::optional<const char *>
TransformerVulkanExecutionProfile::decode_cohort_failure(
    std::size_t request_count, std::size_t rows) const noexcept {
  const auto &c = description_.config();
  if (request_count < 1 || request_count > 32 || !rows ||
      rows > c.maximum_sequence_length ||
      evaluation_composition_ !=
          TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort)
    return "profile geometry unsupported";
  const bool packed_hybrid = c.combines_dense_and_routed_experts() &&
                             description_.packed_expert_authority();
  if (c.combines_dense_and_routed_experts() && !packed_hybrid)
    return "unpacked hybrid routed experts unsupported";
  if (c.has_routed_experts() && !packed_hybrid &&
      c.routing_transform != TransformerRoutingTransform::Direct)
    return "transformed routing unsupported";
  if (c.has_routed_experts() && !packed_hybrid &&
      (c.pre_feedforward_norm || c.post_feedforward_norm ||
       c.post_attention_norm_before_residual || c.layer_output_scalar ||
       c.ple_enabled))
    return "extended routed continuation unsupported";
  // The hybrid compiler implements normalized and direct shared branches. Other
  // valid semantic combinations keep their ordinary executor until their
  // complete program is represented; they must not reserve unused graphs.
  const bool hybrid_supported =
      !c.combines_dense_and_routed_experts() ||
      (description_.packed_expert_authority() &&
       ((c.routing_transform == TransformerRoutingTransform::Direct &&
         !c.pre_feedforward_norm && !c.post_feedforward_norm &&
         !c.post_attention_norm_before_residual && !c.gelu_activation &&
         !c.one_plus_rms_norm) ||
        (c.routing_transform ==
             TransformerRoutingTransform::NormalizedResidualWithScales &&
         c.pre_feedforward_norm && c.post_feedforward_norm &&
         c.post_attention_norm_before_residual && c.gelu_activation &&
         !c.one_plus_rms_norm)));
  if (!hybrid_supported)
    return "profile geometry unsupported";
  return std::nullopt;
}

bool transformer_vulkan_packed_embedding_supported(
    const TransformerVulkanExecutionProfile &profile) noexcept {
  const auto &embedding = profile.global().token_embedding;
  if (!embedding.is_packed())
    return true;
  return packed_gguf_vulkan_weight_provider_supported(
      embedding.packed_binding().physical_format(),
      PackedGgufTensorRole::TokenEmbedding);
}

bool transformer_vulkan_packed_weights_supported(
    const TransformerVulkanExecutionProfile &profile) noexcept {
  const auto supported = [](const TransformerWeightParameter &weight,
                            PackedGgufTensorRole role) {
    return !weight.is_packed() ||
           packed_gguf_vulkan_weight_provider_supported(
               weight.packed_binding().physical_format(), role);
  };
  if (!supported(profile.global().token_embedding,
                 PackedGgufTensorRole::TokenEmbedding) ||
      !supported(profile.global().lm_head,
                 PackedGgufTensorRole::OutputProjection))
    return false;
  for (std::size_t layer = 0; layer < profile.config().layer_count; ++layer) {
    const auto &parameters = profile.layer(layer);
    if (parameters.mla_attention &&
        parameters.mla_attention->query_ingress_weight &&
        !supported(*parameters.mla_attention->query_ingress_weight,
                   PackedGgufTensorRole::AttentionProjection))
      return false;
    if (parameters.gated_delta)
      for (const auto &[role, source] : parameters.gated_delta->projections())
        if (source && !supported(*source, PackedGgufTensorRole::AttentionProjection))
          return false;
    if (!supported(parameters.query_weight,
                   PackedGgufTensorRole::AttentionProjection) ||
        (!profile.config().uses_resident_kv(layer) &&
         (!supported(parameters.key_weight,
                     PackedGgufTensorRole::AttentionProjection) ||
          (parameters.value_weight &&
           !supported(*parameters.value_weight,
                      PackedGgufTensorRole::AttentionProjection)))) ||
        !supported(parameters.output_weight,
                   PackedGgufTensorRole::AttentionProjection) ||
        !supported(parameters.gate_weight,
                   PackedGgufTensorRole::FfnProjection) ||
        !supported(parameters.up_weight, PackedGgufTensorRole::FfnProjection) ||
        !supported(parameters.down_weight, PackedGgufTensorRole::FfnProjection))
      return false;
  }
  return true;
}

} // namespace vulformer
