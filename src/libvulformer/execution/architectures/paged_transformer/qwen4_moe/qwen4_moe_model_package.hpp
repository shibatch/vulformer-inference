#pragma once

#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_cpu_indexer.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_mtp_input.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_ple_embedding.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_ple_layer.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_residual_mix.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer {

struct Qwen4MoePlePackage {
  Qwen4PleEmbedding embedding;
  Qwen4PleParameters layer;
  std::size_t dilation;
};

struct Qwen4MoeLayerPackage {
  TransformerLayerParameters transformer;
  TransformerRetainedExpertAuthority::Layer experts;
  Qwen4ResidualMixParameters attention_mix;
  Qwen4ResidualMixParameters feed_forward_mix;
  std::optional<Qwen4IndexerParameters> indexer;
  std::optional<Qwen4MoePlePackage> ple;
};

struct Qwen4MoeMtpPackage {
  Qwen4MtpInputParameters input;
  Qwen4MoeLayerPackage layer;
  Qwen4ResidualMixParameters head_mix;
  float rope_theta;
};

// Retains checkpoint bindings before execution-provider preparation. The
// gated residual streams and sparse selection are explicit model semantics.
struct Qwen4MoeModelPackage {
  TransformerExecutionConfig transformer;
  std::size_t streams;
  std::size_t mix_rank;
  TransformerWeightParameter token_embedding;
  TransformerWeightParameter lm_head;
  Qwen4ResidualMixParameters head_mix;
  std::vector<Qwen4MoeLayerPackage> layers;
  std::optional<Qwen4MoeMtpPackage> mtp;
  std::string source_identity;
  std::string model_id;
  std::optional<Qwen4MtpInputParameters> draft_input;
  std::shared_ptr<const PackedGgufModelPackage> gguf_source;
  std::size_t gguf_backbone_tensor_count = 0;

  // The residual projection treats each stream as a GEMM row.
  std::size_t packed_draft_stream_count() const noexcept {
    if (!draft_input)
      return 0;
    const auto &projection = draft_input->projection;
    const auto *split = std::get_if<Qwen4SplitMtpProjection>(&projection);
    const auto &residual = split ? split->residual : std::get<TransformerWeightParameter>(projection);
    return residual.is_packed() ? streams : 0;
  }

  // These model-specific roots sit alongside the ordinary Transformer
  // weights. Residency and converted-input capacity use the same inventory.
  template <typename Weight, typename Binding>
  void visit_auxiliary_head(Weight weight, Binding binding) const {
    visit_mix("head.mix.", head_mix, weight, binding);
    if (!draft_input)
      return;
    binding("draft.input.", "token_norm", draft_input->token_norm);
    binding("draft.input.", "residual_norm", draft_input->residual_norm);
    if (const auto *split = std::get_if<Qwen4SplitMtpProjection>(&draft_input->projection)) {
      weight("draft.input.", "token", split->token);
      weight("draft.input.", "residual", split->residual);
    } else {
      weight("draft.input.", "joined", std::get<TransformerWeightParameter>(draft_input->projection));
    }
  }

  template <typename Weight, typename Binding>
  void visit_auxiliary_layer(std::size_t layer, Weight weight, Binding binding) const {
    const auto &parameters = layers.at(layer);
    visit_mix("attention_mix.", parameters.attention_mix, weight, binding);
    visit_mix("feed_forward_mix.", parameters.feed_forward_mix, weight, binding);
    if (parameters.ple) {
      const auto &ple = parameters.ple->layer;
      weight("qwen4_ple.", "key", ple.key);
      weight("qwen4_ple.", "value", ple.value);
      binding("qwen4_ple.", "key_norm", ple.key_norm);
      binding("qwen4_ple.", "query_norm", ple.query_norm);
      binding("qwen4_ple.", "convolution_norm", ple.convolution_norm);
      binding("qwen4_ple.", "convolution", ple.convolution);
    }
    if (parameters.indexer) {
      const auto &indexer = *parameters.indexer;
      weight("indexer.", "query", indexer.query_projection);
      if (indexer.key_projection)
        weight("indexer.", "key", *indexer.key_projection);
      binding("indexer.", "query_norm", indexer.query_norm);
      binding("indexer.", "key_norm", indexer.key_norm);
    }
  }

private:
  template <typename Weight, typename Binding>
  static void visit_mix(std::string_view prefix, const Qwen4ResidualMixParameters &mix,
                        Weight &weight, Binding &binding) {
    binding(prefix, "norm", mix.normalization);
    weight(prefix, "down", mix.down);
    weight(prefix, "up", mix.up);
    if (mix.injection)
      weight(prefix, "injection", *mix.injection);
  }
};

Qwen4MoeModelPackage load_qwen4_moe_hf_model_package(const std::string &directory);
Qwen4MoeModelPackage load_qwen4_moe_gguf_model_package(const std::string &path);

std::shared_ptr<const DenseTransformerExecutionModel>
prepare_qwen4_moe_execution_model(ModelInstanceAuthority model_instance,
                                  Qwen4MoeModelPackage package);

std::shared_ptr<const DenseTransformerExecutionModel>
prepare_qwen4_mtp_execution_model(const DenseTransformerExecutionModel &target);

} // namespace vulformer
