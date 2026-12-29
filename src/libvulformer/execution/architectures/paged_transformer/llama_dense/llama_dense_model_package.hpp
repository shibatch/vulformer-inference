#pragma once

#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"

#include <memory>
#include <string>

class Tokenizer;

namespace vulformer {

struct LlamaDenseModelIdentity {
  std::string model_id;
  std::string revision;
  ModelInstanceAuthority model_instance;
};

struct LlamaDenseResolvedConfig final : TransformerExecutionConfig {};

class LlamaDenseModelPackage final {
public:
  LlamaDenseModelPackage(
      LlamaDenseModelIdentity identity, LlamaDenseResolvedConfig config,
      TransformerGlobalParameters global,
      std::vector<TransformerLayerParameters> layers,
      std::shared_ptr<const PackedGgufModelPackage> packed_source = {},
      std::shared_ptr<const void> semantic_owner = {},
      std::shared_ptr<const TransformerPackedExpertAuthority>
          packed_expert_authority = {},
      ActivationStorageMode activation_storage =
          ActivationStorageMode::Float32);
  ~LlamaDenseModelPackage();
  LlamaDenseModelPackage(const LlamaDenseModelPackage &) = delete;
  LlamaDenseModelPackage &operator=(const LlamaDenseModelPackage &) = delete;

  const LlamaDenseModelIdentity &identity() const noexcept;
  const LlamaDenseResolvedConfig &config() const noexcept;
  const TransformerGlobalParameters &global() const noexcept;
  const TransformerLayerParameters &layer(std::size_t index) const;
  bool has_packed_weights() const noexcept;
  bool has_bf16_weights() const noexcept;
  const std::shared_ptr<const PackedGgufModelPackage> &
  packed_source() const noexcept;
  const std::shared_ptr<const void> &semantic_owner() const noexcept;
  const std::shared_ptr<const TransformerPackedExpertAuthority> &
  packed_expert_authority() const noexcept;
  const std::shared_ptr<const DenseTransformerExecutionModel> &
  execution_model() const noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

struct LlamaDenseProductionAssets {
  std::shared_ptr<const LlamaDenseModelPackage> package;
  std::shared_ptr<Tokenizer> tokenizer;
  LoadedModelSourceIdentity source_identity;
};

std::shared_ptr<const LlamaDenseModelPackage>
load_r4_1_llama_dense_model_package(const std::string &gguf_path);
LlamaDenseProductionAssets
load_r4_2_llama_dense_production_assets(const std::string &gguf_path);
LlamaDenseProductionAssets
load_q3_2_llama_dense_production_assets(const std::string &gguf_path);
LlamaDenseProductionAssets
load_hf_llama_dense_production_assets(const std::string &model_directory);

// Rebinds the complete dense Llama CPU graph to one internal activation mode;
// public selection remains unavailable until the all-family DTYPE3 boundary.
std::shared_ptr<const LlamaDenseModelPackage>
make_llama_dense_activation_storage_package(
    const LlamaDenseModelPackage &source, ActivationStorageMode mode);

} // namespace vulformer
