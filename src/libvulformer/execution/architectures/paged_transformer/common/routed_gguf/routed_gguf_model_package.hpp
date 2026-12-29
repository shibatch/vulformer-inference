#pragma once

#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"

#include <memory>
#include <string>

class Tokenizer;

namespace vulformer {

class TransformerVulkanExecutionProfile;

struct RoutedGgufModelIdentity {
  std::string model_id;
  std::string revision;
  ModelInstanceAuthority model_instance;
};

struct RoutedGgufResolvedConfig final : TransformerExecutionConfig {};

// Binds resolved routed GGUF semantics to one retained common execution model.
// Source schema, routing arithmetic, tensor storage and service progression
// remain with their canonical owners.
class RoutedGgufModelPackage final {
public:
  explicit RoutedGgufModelPackage(
      std::shared_ptr<const PackedGgufModelPackage> packed);

  const RoutedGgufModelIdentity &identity() const noexcept { return identity_; }
  const RoutedGgufResolvedConfig &config() const noexcept { return config_; }
  const TransformerGlobalParameters &global() const noexcept {
    return execution_->global();
  }
  const TransformerLayerParameters &layer(std::size_t index) const {
    return execution_->layer(index);
  }
  const std::shared_ptr<const PackedGgufModelPackage> &
  packed_source() const noexcept {
    return execution_->packed_source();
  }
  ActivationStorageMode activation_storage() const noexcept {
    return execution_->activation_storage();
  }
  const std::shared_ptr<const DenseTransformerExecutionModel> &
  execution_model() const noexcept {
    return execution_;
  }

private:
  RoutedGgufModelIdentity identity_;
  RoutedGgufResolvedConfig config_;
  std::shared_ptr<const DenseTransformerExecutionModel> execution_;
};

struct RoutedGgufProductionAssets {
  std::shared_ptr<const RoutedGgufModelPackage> package;
  std::shared_ptr<Tokenizer> tokenizer;
  LoadedModelSourceIdentity source_identity;
};

RoutedGgufProductionAssets
load_routed_gguf_production_assets(const std::string &path);

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_routed_gguf_for_common_vulkan(
    std::shared_ptr<const RoutedGgufModelPackage> package);

} // namespace vulformer
