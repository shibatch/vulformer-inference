#pragma once

#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"

#include <memory>
#include <string>

class Tokenizer;

namespace vulformer {

struct SmolLM3ModelIdentity {
  std::string model_id;
  std::string revision;
  ModelInstanceAuthority model_instance;
};

struct SmolLM3ResolvedConfig final : TransformerExecutionConfig {};

class SmolLM3ModelPackage final {
public:
  SmolLM3ModelPackage(
      SmolLM3ModelIdentity identity, SmolLM3ResolvedConfig config,
      TransformerGlobalParameters global,
      std::vector<TransformerLayerParameters> layers,
      std::shared_ptr<const PackedGgufModelPackage> packed_source = {},
      std::shared_ptr<const void> semantic_owner = {},
      std::shared_ptr<const TransformerPackedExpertAuthority>
          packed_expert_authority = {},
      ActivationStorageMode activation_storage =
          ActivationStorageMode::Float32);
  ~SmolLM3ModelPackage();
  SmolLM3ModelPackage(const SmolLM3ModelPackage &) = delete;
  SmolLM3ModelPackage &operator=(const SmolLM3ModelPackage &) = delete;

  const SmolLM3ModelIdentity &identity() const noexcept;
  const SmolLM3ResolvedConfig &config() const noexcept;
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

struct SmolLM3ProductionAssets {
  std::shared_ptr<const SmolLM3ModelPackage> package;
  std::shared_ptr<Tokenizer> tokenizer;
  LoadedModelSourceIdentity source_identity;
};

SmolLM3ProductionAssets
load_smollm3_gguf_production_assets(const std::string &gguf_path);
SmolLM3ProductionAssets
load_smollm3_hf_production_assets(const std::string &model_directory);

// Rebinds the immutable SmolLM3 representation to a selected common CPU
// activation-storage mode while retaining every source lifetime.
std::shared_ptr<const SmolLM3ModelPackage>
make_smollm3_activation_storage_package(const SmolLM3ModelPackage &source,
                                        ActivationStorageMode mode);

} // namespace vulformer
