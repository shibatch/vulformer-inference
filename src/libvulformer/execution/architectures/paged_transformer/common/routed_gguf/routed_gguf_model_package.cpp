#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"
#include "execution/architectures/paged_transformer/common/routed_gguf/routed_gguf_model_package.hpp"

#include "execution/model_instance/packed_gguf_model_package.hpp"
#include "gguf_model.hpp"
#include "model/gguf/gguf_tokenizer.hpp"

#include <stdexcept>
#include <utility>

namespace vulformer {

// Resolve source-declared roles into the shared profile once. The execution
// model retains original packed planes and source lifetime; this binding owns
// neither expanded weights nor an architecture-specific execution lifecycle.
RoutedGgufModelPackage::RoutedGgufModelPackage(
    std::shared_ptr<const PackedGgufModelPackage> packed) {
  if (!packed || !packed->model_config().expert_count ||
      (packed->model_config().architecture != "qwen2moe" &&
       packed->model_config().architecture != "qwen3moe" &&
       packed->model_config().architecture != "llama"))
    throw std::invalid_argument("routed GGUF source is absent or incompatible");
  const auto &source = packed->model_config();
  identity_ = {packed->capability().model_id,
               packed->capability().source_identity,
               issue_model_instance_authority()};
  config_.vocabulary_size = source.vocabulary_size;
  config_.hidden_width = source.embedding_length;
  config_.intermediate_width = source.expert_feed_forward_length;
  config_.dense_intermediate_width = source.shared_expert_feed_forward_length;
  config_.layer_count = source.layer_count;
  config_.maximum_sequence_length = source.context_length;
  config_.query_head_count = source.head_count;
  config_.kv_head_count = source.kv_head_count;
  config_.head_dimension = source.head_dimension;
  config_.rms_norm_epsilon = source.rms_norm_epsilon;
  config_.rope_theta = source.rope_frequency_base;
  config_.tied_embeddings = source.tied_embeddings;
  config_.rotary_dimension = source.head_dimension;
  config_.rope_scaling_factor = source.rope_scaling_factor;
  config_.rope_type = source.rope_type;
  config_.rope_inverse_frequencies = source.rope_inverse_frequencies;
  config_.split_half_rope = source.split_half_rope;
  config_.uses_rope = TransformerLayerSchedule::from_binary_values(
      source.uses_rope, source.layer_count);
  config_.activation = "silu";
  config_.qk_norm = source.qk_norm;
  config_.attention_bias = source.query_key_value_bias;
  config_.output_bias = source.output_bias;
  config_.feed_forward_composition =
      source.shared_expert_feed_forward_length
          ? TransformerFeedForwardComposition::DenseAndRoutedExperts
          : TransformerFeedForwardComposition::RoutedExpertsOnly;
  config_.expert_count = source.expert_count;
  config_.active_expert_count = source.active_expert_count;
  config_.normalize_topk_probabilities = source.normalize_topk_probabilities;
  config_.routed_scaling_factor = source.routed_scaling_factor;
  config_.shared_expert_gate = source.shared_expert_gate;
  config_.routing_transform = TransformerRoutingTransform::Direct;
  config_.routed_activation = TransformerRoutedActivation::SiluMultiply;

  auto loaded = load_dense_transformer_packed_representation(packed);
  execution_ = std::make_shared<const DenseTransformerExecutionModel>(
      identity_.model_instance, config_, std::move(loaded.global),
      std::move(loaded.layers), std::move(loaded.packed_source),
      std::move(loaded.semantic_owner),
      std::move(loaded.packed_expert_authority));
  static_cast<TransformerExecutionConfig &>(config_) = execution_->config();
}

// Tokenizer admission uses the same retained source as the model. Publish the
// assets only after exact production vocabulary/EOS checks have succeeded.
RoutedGgufProductionAssets
load_routed_gguf_production_assets(const std::string &path) {
  auto packed = load_q1_2_packed_gguf_model_package(path);
  auto package = std::make_shared<const RoutedGgufModelPackage>(packed);
  GGUFModel reader;
  reader.load(packed->storage_view(), packed->capability().source_identity);
  auto tokenizer = std::make_shared<GGUFTokenizer>(
      reader, GGUFTokenizer::Admission::ExactProduction);
  const auto vocabulary = tokenizer->get_vocab_size();
  const auto eos = tokenizer->get_eos_id();
  if (vocabulary <= 0 ||
      static_cast<std::size_t>(vocabulary) !=
          package->config().vocabulary_size ||
      eos < 0 || eos >= vocabulary || !tokenizer->is_eos(eos))
    throw std::invalid_argument("invalid routed GGUF tokenizer metadata");
  const auto source_identity = packed->capability().source_identity;
  return {std::move(package),
          std::move(tokenizer),
          {source_identity, source_identity}};
}

// Keep package identity and borrowed source views alive through the existing
// whole-token GPU program; no separate routed service or resource owner arises.
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_routed_gguf_for_common_vulkan(
    std::shared_ptr<const RoutedGgufModelPackage> package) {
  if (!package)
    throw std::invalid_argument("routed GGUF Vulkan package is absent");
  if (!package->packed_source()->capability()
           .complete_vulkan_packed_execution_available)
    throw std::invalid_argument(
        "routed GGUF Vulkan provider cannot execute every packed source; "
        "common-palette experts require a grouped atlas");
  return adapt_dense_transformer_execution_for_common_vulkan(
      package->execution_model(),
      std::shared_ptr<const void>(package, package.get()),
      TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort);
}

} // namespace vulformer
