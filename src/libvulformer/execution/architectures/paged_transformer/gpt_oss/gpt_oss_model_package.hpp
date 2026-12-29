#pragma once

#include "execution/architectures/paged_transformer/gpt_oss/cpu_float32_gpt_oss_attention.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/cpu_float32_gpt_oss_sliding_attention.hpp"
#include "execution/architectures/paged_transformer/routed_experts/cpu_float32_routed_experts.hpp"
#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "model/gpt_oss/gpt_oss_config.hpp"
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace vulformer {

struct GptOssModelIdentity {
  std::string model_id, revision;
  ModelInstanceAuthority model_instance;
};

struct GptOssGlobalParameters {
  ModelExecutionTensorBinding token_embedding, final_norm_weight, lm_head;
};

struct GptOssLayerParameters {
  ModelExecutionTensorBinding input_norm_weight, post_attention_norm_weight;
  CpuFloat32GptOssAttentionParameters attention;
  CpuFloat32RoutedExpertsParameters mlp;
};

class GptOssPackedCpuModelAuthority;
class TransformerVulkanExecutionProfile;
class DenseTransformerExecutionModel;
struct TransformerExecutionConfig;

// Canonical packed physical geometry includes Q output and interleaved gate/up;
// these widths can exceed hidden width even for an ordinary valid model.
struct GptOssPhysicalGemmGeometry {
  std::size_t maximum_k;
  std::size_t maximum_n;
  std::size_t workspace_floats_per_row;
};

GptOssPhysicalGemmGeometry
gpt_oss_physical_gemm_geometry(const GptOssResolvedConfig &config);

class GptOssModelPackage {
public:
  GptOssModelPackage(GptOssModelIdentity identity, const nlohmann::json &config,
                     CpuFloat32GptOssAttentionParameters layer1_attention);
  GptOssModelPackage(GptOssModelIdentity identity, const nlohmann::json &config,
                     CpuFloat32GptOssAttentionParameters layer0_attention,
                     CpuFloat32GptOssAttentionParameters layer1_attention);
  GptOssModelPackage(GptOssModelIdentity identity, const nlohmann::json &config,
                     CpuFloat32GptOssAttentionParameters layer0_attention,
                     CpuFloat32GptOssAttentionParameters layer1_attention,
                     CpuFloat32RoutedExpertsParameters layer0_mlp);
  GptOssModelPackage(GptOssModelIdentity identity, const nlohmann::json &config,
                     GptOssGlobalParameters global,
                     std::vector<GptOssLayerParameters> layers);
  GptOssModelPackage(
      GptOssModelIdentity identity, GptOssResolvedConfig config,
      GptOssGlobalParameters global, std::vector<GptOssLayerParameters> layers,
      std::shared_ptr<const GptOssPackedCpuModelAuthority> packed_authority,
      ActivationStorageMode activation_storage =
          ActivationStorageMode::Float32);
  ~GptOssModelPackage();
  GptOssModelPackage(const GptOssModelPackage &) = delete;
  GptOssModelPackage &operator=(const GptOssModelPackage &) = delete;
  GptOssModelPackage(GptOssModelPackage &&) = delete;
  GptOssModelPackage &operator=(GptOssModelPackage &&) = delete;
  const GptOssModelIdentity &identity() const noexcept;
  const GptOssResolvedConfig &config() const noexcept;
  const CpuFloat32GptOssAttentionParameters &layer1_attention() const noexcept;
  const CpuFloat32GptOssAttentionParameters &layer0_attention() const;
  const CpuFloat32RoutedExpertsParameters &layer0_mlp() const;
  const GptOssGlobalParameters &global() const;
  const GptOssLayerParameters &layer(std::size_t index) const;
  const GptOssPackedCpuModelAuthority *packed_cpu_authority() const noexcept;
  // Returns the immutable retained-activation representation for this package.
  ActivationStorageMode activation_storage() const noexcept;

private:
  friend std::shared_ptr<const GptOssModelPackage>
  make_gpt_oss_activation_storage_package(const GptOssModelPackage &,
                                          ActivationStorageMode);
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Rebinds immutable GPT-OSS parameters to a fresh model and storage mode.
std::shared_ptr<const GptOssModelPackage>
make_gpt_oss_activation_storage_package(const GptOssModelPackage &source,
                                        ActivationStorageMode mode);

std::shared_ptr<const GptOssModelPackage>
load_r3_2_gpt_oss_model_package(const std::string &model_directory);
std::shared_ptr<const GptOssModelPackage>
load_r3_2_gpt_oss_model_package_from_loaded_payloads(
    std::string config_payload, std::string weights_payload);

// Resolve geometry without materializing scalar expert matrices.
TransformerExecutionConfig
common_gpt_oss_execution_config(const GptOssModelPackage &package);

// Source-only mapping preserves the package root and retained matrix roles.
// Physical CPU/GPU composition belongs to the selected execution owner.
std::shared_ptr<const DenseTransformerExecutionModel>
adapt_gpt_oss_for_common_execution(
    std::shared_ptr<const GptOssModelPackage> package);

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_gpt_oss_for_common_vulkan(
    std::shared_ptr<const GptOssModelPackage> package);

struct GptOssAttentionRequestTensors {
  ModelExecutionTensorBinding input, output;
  CpuFloat32GptOssAttentionWorkspace workspace;
};

class GptOssAttentionRequestPlan {
public:
  GptOssAttentionRequestPlan(std::shared_ptr<const GptOssModelPackage> model,
                             std::size_t rows,
                             GptOssAttentionRequestTensors tensors);
  ~GptOssAttentionRequestPlan();
  GptOssAttentionRequestPlan(const GptOssAttentionRequestPlan &) = delete;
  GptOssAttentionRequestPlan &
  operator=(const GptOssAttentionRequestPlan &) = delete;
  GptOssAttentionRequestPlan(GptOssAttentionRequestPlan &&) = delete;
  GptOssAttentionRequestPlan &operator=(GptOssAttentionRequestPlan &&) = delete;
  const GptOssModelPackage &model() const noexcept;
  std::size_t rows() const noexcept;
  const GptOssAttentionRequestTensors &tensors() const noexcept;
  ModelExecutionUnitTensorBindings bindings(ModelExecutionRequestId) const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

std::shared_ptr<const PreparedCpuFloat32GptOssAttention>
prepare_gpt_oss_full_attention(std::shared_ptr<const GptOssModelPackage> model,
                               const GptOssAttentionRequestPlan &request);

std::shared_ptr<const PreparedCpuFloat32GptOssSlidingAttention>
prepare_gpt_oss_sliding_attention(
    std::shared_ptr<const GptOssModelPackage> model,
    RequestPagedKvLayerAuthorization authorization,
    std::span<const int> cache_positions, ModelExecutionTensorBinding input,
    CpuFloat32GptOssSlidingAttentionWorkspace workspace,
    ModelExecutionTensorBinding output, int tile_tokens = 32);

std::shared_ptr<const PreparedCpuFloat32RoutedExperts>
prepare_gpt_oss_routed_experts(std::shared_ptr<const GptOssModelPackage> model,
                               std::size_t rows,
                               ModelExecutionTensorBinding input,
                               std::span<const int> mapping,
                               CpuFloat32RoutedExpertsWorkspace workspace,
                               ModelExecutionTensorBinding output);

std::shared_ptr<const PreparedCpuFloat32GptOssSlidingAttention>
prepare_gpt_oss_paged_attention(
    std::shared_ptr<const GptOssModelPackage> model, std::size_t layer,
    RequestPagedKvLayerAuthorization authorization,
    std::span<const int> cache_positions, ModelExecutionTensorBinding input,
    CpuFloat32GptOssSlidingAttentionWorkspace workspace,
    ModelExecutionTensorBinding output, int tile_tokens = 32
#ifdef VULFORMER_ENABLE_VULKAN
    , std::shared_ptr<VulkanKvRequestReservation> gpu_reservation = {},
    std::optional<RequestPagedKvLayerAuthorization> gpu_reader = {}
#endif
    );

std::shared_ptr<const PreparedCpuFloat32RoutedExperts>
prepare_gpt_oss_routed_experts(std::shared_ptr<const GptOssModelPackage> model,
                               std::size_t layer, std::size_t rows,
                               ModelExecutionTensorBinding input,
                               std::span<const int> mapping,
                               CpuFloat32RoutedExpertsWorkspace workspace,
                               ModelExecutionTensorBinding output);

} // namespace vulformer
