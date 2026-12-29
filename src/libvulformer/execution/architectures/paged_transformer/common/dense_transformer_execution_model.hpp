#pragma once

#include "attention/causal_group_selection.hpp"
#include "execution/architectures/paged_transformer/common/transformer_execution_description.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"

#include "execution/model_instance/model_source_identity.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class HFModel;

namespace vulformer {

struct Qwen4MoeModelPackage;

// Immutable architecture-neutral representation for Transformer profiles whose
// complete-layer geometry and parameter roles have a common execution owner.
// Family schema, tokenizer policy, diagnostics, and model identity remain above.
class DenseTransformerExecutionModel final {
public:
  DenseTransformerExecutionModel(
      ModelInstanceAuthority model_instance, TransformerExecutionConfig config,
      TransformerGlobalParameters global,
      std::vector<TransformerLayerParameters> layers,
      std::shared_ptr<const PackedGgufModelPackage> packed_source = {},
      std::shared_ptr<const void> semantic_owner = {},
      std::shared_ptr<const TransformerPackedExpertAuthority>
          packed_expert_authority = {},
      ActivationStorageMode activation_storage =
          ActivationStorageMode::Float32,
      std::shared_ptr<const Qwen4MoeModelPackage> qwen4 = {});
  ~DenseTransformerExecutionModel();
  DenseTransformerExecutionModel(const DenseTransformerExecutionModel &) =
      delete;
  DenseTransformerExecutionModel &
  operator=(const DenseTransformerExecutionModel &) = delete;

  ModelInstanceAuthority model_instance() const noexcept;
  const TransformerExecutionConfig &config() const noexcept;
  const TransformerGlobalParameters &global() const noexcept;
  const TransformerLayerParameters &layer(std::size_t index) const;
  bool has_packed_weights() const noexcept;
  bool has_bf16_weights() const noexcept;
  ActivationStorageMode activation_storage() const noexcept;
  const std::shared_ptr<const PackedGgufModelPackage> &
  packed_source() const noexcept;
  const std::shared_ptr<const void> &semantic_owner() const noexcept;
  const std::shared_ptr<const TransformerPackedExpertAuthority> &
  packed_expert_authority() const noexcept;
  const Qwen4MoeModelPackage *qwen4() const noexcept;
  std::optional<CausalGroupSelection> attention_selected_groups(std::size_t layer) const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

struct DenseTransformerLoadedRepresentation {
  TransformerGlobalParameters global;
  std::vector<TransformerLayerParameters> layers;
  std::shared_ptr<const PackedGgufModelPackage> packed_source;
  std::shared_ptr<const void> semantic_owner;
  std::shared_ptr<const TransformerPackedExpertAuthority>
      packed_expert_authority;
  std::string model_source_identity;
};

enum class DenseTransformerRepresentationErrorKind {
  MissingTensor,
  UnsupportedTensor,
  TensorShapeOverflow,
  UnreadableTensor,
  TensorByteExtentMismatch,
  TensorConversionFailed,
  UnsupportedAttentionGeometry,
};

// Neutral representation loading reports structured causes. Family loaders
// own the public diagnostic vocabulary and translate these causes before they
// publish a concrete package.
class DenseTransformerRepresentationError final : public std::runtime_error {
public:
  DenseTransformerRepresentationError(
      DenseTransformerRepresentationErrorKind kind, std::string tensor = {});

  DenseTransformerRepresentationErrorKind kind() const noexcept;
  const std::string &tensor() const noexcept;

private:
  DenseTransformerRepresentationErrorKind kind_;
  std::string tensor_;
};

// Common checked HF tensor factories. Family adapters select names/shapes;
// representation conversion and retained source bytes stay with this owner.
ModelExecutionTensorBinding load_transformer_hf_parameter(
    HFModel &reader, const std::string &name,
    const std::vector<std::int64_t> &shape);
TransformerWeightParameter load_transformer_hf_weight(
    HFModel &reader, const std::string &name,
    const std::vector<std::int64_t> &shape);

// Expert-major tensors retain one source root and expose matrix planes without
// duplicating payloads or converting BF16 into a different representation.
std::vector<TransformerWeightParameter> load_transformer_hf_expert_weights(
    HFModel &reader, const std::string &name,
    const std::vector<std::int64_t> &shape);

TransformerRetainedExpertAuthority::Layer load_transformer_hf_routed_experts(
    HFModel &reader, const std::string &prefix, std::size_t expert_count,
    std::size_t hidden_width, std::size_t intermediate_width);

ModelExecutionTensorBinding resolve_transformer_gguf_decay_log(
    const ModelExecutionTensorBinding &negative_decay);

DenseTransformerLoadedRepresentation
load_dense_transformer_packed_representation(
    std::shared_ptr<const PackedGgufModelPackage> packed);

DenseTransformerLoadedRepresentation load_dense_transformer_hf_representation(
    const std::string &model_directory,
    const TransformerExecutionConfig &config);

} // namespace vulformer
