#pragma once

#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_model_package.hpp"
#include "execution/model_instance/mxfp4_weight_binding.hpp"
#include "model/gpt_oss/gpt_oss_mxfp4_packed_model_package.hpp"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vulformer {

struct GptOssDerivedFloat32Placement {
  std::string tensor_name;
  const GptOssSafetensorsTensorDescriptor *source = nullptr;
  ModelExecutionTensorBinding binding;
  const void *source_storage_identity = nullptr;
  const void *derived_storage_identity = nullptr;
  std::string conversion_revision;
};

struct GptOssPackedCpuExpertLayer {
  std::vector<Mxfp4WeightBinding> mlp1;
  std::vector<Mxfp4WeightBinding> mlp2;
};

class GptOssPackedCpuModelAuthority final
    : public TransformerPackedExpertAuthority {
public:
  GptOssPackedCpuModelAuthority(
      std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
      std::vector<GptOssDerivedFloat32Placement> derived_placements,
      std::map<std::string, std::size_t> derived_indices,
      std::vector<GptOssPackedCpuExpertLayer> layers,
      std::vector<int> logical_to_physical, std::size_t derived_float_count,
      bool official_authority,
      std::map<std::string, TransformerWeightParameter> retained_weights = {},
      std::weak_ptr<const PackedGgufModelPackage> gguf_source = {});
  const std::shared_ptr<const GptOssMxfp4PackedModelPackage> &
  package() const noexcept;
  const std::vector<GptOssDerivedFloat32Placement> &
  derived_placements() const noexcept;
  const GptOssDerivedFloat32Placement &
  derived_placement(const std::string &name) const;
  const GptOssPackedCpuExpertLayer &layer(std::size_t index) const;
  TransformerPackedExpertLayerView
  expert_layer(std::size_t index) const override;
  std::span<const int> logical_to_physical() const noexcept;
  std::size_t derived_float_count() const noexcept;
  std::size_t derived_bytes() const noexcept;
  bool official_authority() const noexcept;
  // Resolves original compact weights for common CPU and Vulkan providers.
  const TransformerWeightParameter *retained_weight(const std::string &name) const;
  std::shared_ptr<const PackedGgufModelPackage> gguf_source() const noexcept;

private:
  std::shared_ptr<const GptOssMxfp4PackedModelPackage> package_;
  std::vector<GptOssDerivedFloat32Placement> derived_placements_;
  std::map<std::string, std::size_t> derived_indices_;
  std::vector<GptOssPackedCpuExpertLayer> layers_;
  std::vector<int> logical_to_physical_;
  std::size_t derived_float_count_ = 0;
  bool official_authority_ = false;
  std::map<std::string, TransformerWeightParameter> retained_weights_;
  std::weak_ptr<const PackedGgufModelPackage> gguf_source_;
};

// Binds a validated GGUF source to the existing GPT-OSS execution package.
std::shared_ptr<const GptOssModelPackage> make_gpt_oss_packed_gguf_model(
    std::shared_ptr<const PackedGgufModelPackage> source,
    GptOssModelIdentity identity);

std::shared_ptr<const GptOssModelPackage> make_a3_gpt_oss_packed_cpu_model(
    std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
    const nlohmann::json &config, GptOssModelIdentity identity);

// Private recurring-test entry point. It accepts only the frozen Q2.3 parser
// authority and never changes public production selection.
std::shared_ptr<const GptOssModelPackage>
make_a3_gpt_oss_packed_cpu_model_for_testing(
    std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
    const nlohmann::json &config, GptOssModelIdentity identity);

} // namespace vulformer
