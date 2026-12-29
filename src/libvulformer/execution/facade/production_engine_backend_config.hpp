#pragma once

#include "execution/architectures/deepseek/deepseek_v2_model_package.hpp"
#include "execution/architectures/deepseek/deepseek_v3_multi_request_service.hpp"
#include "execution/architectures/paged_transformer/common/paged_transformer_multi_request_service.hpp"
#include "execution/architectures/paged_transformer/gemma3/gemma3_dense_model_package.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_model_package.hpp"
#include "execution/architectures/paged_transformer/gemma4/moe/gemma4_moe_multi_request_service.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_multi_request_service.hpp"
#include "execution/architectures/paged_transformer/llama_dense/llama_dense_service_binding.hpp"
#include "execution/architectures/paged_transformer/mixtral/mixtral_model_package.hpp"
#include "execution/architectures/paged_transformer/qwen2_moe/qwen2_moe_service_binding.hpp"
#include "execution/architectures/paged_transformer/qwen3_dense/qwen3_dense_model_package.hpp"
#include "execution/architectures/paged_transformer/qwen3_moe/qwen3_moe_model_package.hpp"
#include "execution/architectures/paged_transformer/qwen_hybrid/qwen_hybrid_model_package.hpp"
#include "execution/architectures/paged_transformer/smollm3/smollm3_service_binding.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/facade/execution_slot_idle_period.hpp"

#include <chrono>
#include <memory>
#include <optional>
#include <variant>

class Tokenizer;

namespace vulformer {

// Families sharing the complete-layer service have one configuration shape;
// the concrete package type retains schema and lifetime authority. The
// supplied policy shape preserves routed CPU component ceilings where needed.
template <class Package, class Limits = PagedTransformerMultiRequestLimits>
struct ProductionEngineDenseTransformerBackendConfig {
  std::shared_ptr<const Package> model;
  std::shared_ptr<CpuLayeredKvPageManager> page_manager;
  Limits limits;
  std::size_t prefill_chunk_tokens = 1;
  std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
  std::shared_ptr<const LocalExecutableVulkanBackendGroup> local_backends;
  bool local_gpu_kv = false;
  std::size_t local_gpu_kv_pool_pages = 0;
  std::shared_ptr<VulkanRuntime> gpu_kv_runtime;
  int gpu_kv_tokens_per_page = 0;
#endif
  // Empty retains uniform selection; the common service validates mixed owners.
  std::vector<KvPageResidencyTier> fixed_physical_layer_residency;
  std::shared_ptr<const KvLayerPlacementStrategy> kv_placement_strategy;
  std::shared_ptr<VulkanKvFixedBufferRegistry> gpu_kv_fixed_buffers;
  std::size_t kv_decode_headroom_tokens = kDefaultKvDecodeHeadroomTokens;
  std::optional<KvBlockFormat> kv_block_format;
};

using ProductionEngineGemma4BackendConfig =
    ProductionEngineDenseTransformerBackendConfig<Gemma4DenseModelPackage>;
using ProductionEngineLlamaDenseBackendConfig =
    ProductionEngineDenseTransformerBackendConfig<LlamaDenseModelPackage>;
using ProductionEngineSmolLM3BackendConfig =
    ProductionEngineDenseTransformerBackendConfig<SmolLM3ModelPackage>;
using ProductionEngineRoutedGgufBackendConfig =
    ProductionEngineDenseTransformerBackendConfig<RoutedGgufModelPackage>;
using ProductionEngineQwen2MoeBackendConfig =
    ProductionEngineRoutedGgufBackendConfig;

struct ProductionEngineQwen3DenseBackendConfig {
  std::shared_ptr<const Qwen3DenseModelPackage> model;
  std::shared_ptr<CpuLayeredKvPageManager> page_manager;
  PagedTransformerMultiRequestLimits limits = [] {
    PagedTransformerMultiRequestLimits result;
    result.max_provisional_float_elements = 128 * 1024;
    result.max_physical_workspace_float_elements = 128 * (691 + 1024);
    return result;
  }();
  std::size_t prefill_chunk_tokens = 1;
  std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
  std::shared_ptr<const LocalExecutableVulkanBackendGroup> local_backends;
  bool local_gpu_kv = false;
  std::size_t local_gpu_kv_pool_pages = 0;
  std::shared_ptr<VulkanRuntime> gpu_kv_runtime;
  int gpu_kv_tokens_per_page = 0;
#endif
  // Empty retains uniform selection; the common service validates mixed owners.
  std::vector<KvPageResidencyTier> fixed_physical_layer_residency;
  std::shared_ptr<const KvLayerPlacementStrategy> kv_placement_strategy;
  std::shared_ptr<VulkanKvFixedBufferRegistry> gpu_kv_fixed_buffers;
  std::size_t kv_decode_headroom_tokens = kDefaultKvDecodeHeadroomTokens;
  std::optional<KvBlockFormat> kv_block_format;
};

struct ProductionEngineGemma3DenseBackendConfig {
  std::shared_ptr<const Gemma3DenseModelPackage> model;
  std::shared_ptr<CpuLayeredKvPageManager> page_manager;
  PagedTransformerMultiRequestLimits limits = [] {
    PagedTransformerMultiRequestLimits result;
    result.max_provisional_float_elements = 128 * 1024;
    result.max_physical_workspace_float_elements = 128 * (512 + 1024);
    return result;
  }();
  std::size_t prefill_chunk_tokens = 1;
  std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
  std::shared_ptr<const LocalExecutableVulkanBackendGroup> local_backends;
  bool local_gpu_kv = false;
  std::size_t local_gpu_kv_pool_pages = 0;
  std::shared_ptr<VulkanRuntime> gpu_kv_runtime;
  int gpu_kv_tokens_per_page = 0;
#endif
  // Empty retains uniform selection; the common service validates mixed owners.
  std::vector<KvPageResidencyTier> fixed_physical_layer_residency;
  std::shared_ptr<const KvLayerPlacementStrategy> kv_placement_strategy;
  std::shared_ptr<VulkanKvFixedBufferRegistry> gpu_kv_fixed_buffers;
  std::size_t kv_decode_headroom_tokens = kDefaultKvDecodeHeadroomTokens;
  std::optional<KvBlockFormat> kv_block_format;
};

using ProductionEngineMixtralBackendConfig =
    ProductionEngineDenseTransformerBackendConfig<MixtralModelPackage,
                                                  PagedRoutedServiceLimits>;

struct ProductionEngineGemma4MoeBackendConfig {
  std::shared_ptr<const Gemma4MoeModelPackage> model;
  std::shared_ptr<CpuLayeredKvPageManager> page_manager;
  Gemma4MoeMultiRequestLimits limits;
  std::size_t prefill_chunk_tokens = 1;
  std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
  std::shared_ptr<const LocalExecutableVulkanBackendGroup> local_backends;
  bool local_gpu_kv = false;
  std::size_t local_gpu_kv_pool_pages = 0;
  std::shared_ptr<VulkanRuntime> gpu_kv_runtime;
  int gpu_kv_tokens_per_page = 0;
#endif
  // Empty retains uniform selection; the common service validates mixed owners.
  std::vector<KvPageResidencyTier> fixed_physical_layer_residency;
  std::shared_ptr<const KvLayerPlacementStrategy> kv_placement_strategy;
  std::shared_ptr<VulkanKvFixedBufferRegistry> gpu_kv_fixed_buffers;
  std::size_t kv_decode_headroom_tokens = kDefaultKvDecodeHeadroomTokens;
  std::optional<KvBlockFormat> kv_block_format;
};

using ProductionEngineQwen3MoeBackendConfig =
    ProductionEngineDenseTransformerBackendConfig<Qwen3MoeModelPackage,
                                                  PagedRoutedServiceLimits>;

using ProductionEngineQwenHybridBackendConfig =
    ProductionEngineDenseTransformerBackendConfig<QwenHybridModelPackage>;

using ProductionEngineQwen4MoeBackendConfig =
    ProductionEngineDenseTransformerBackendConfig<DenseTransformerExecutionModel>;

using ProductionEngineGptOssBackendConfig =
    ProductionEngineDenseTransformerBackendConfig<GptOssModelPackage,
                                                  PagedRoutedServiceLimits>;

using ProductionEngineDeepSeekV2BackendConfig =
    ProductionEngineDenseTransformerBackendConfig<DeepSeekV2ModelPackage>;

struct ProductionEngineDeepSeekV3BackendConfig {
  std::shared_ptr<const DeepSeekV3ModelPackage> model;
  DeepSeekV3MultiRequestLimits limits;
  std::size_t prefill_chunk_tokens = 1;
  std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime;
};

using ProductionEngineBackendConfig =
    std::variant<ProductionEngineGemma4BackendConfig,
                 ProductionEngineLlamaDenseBackendConfig,
                 ProductionEngineSmolLM3BackendConfig,
                 ProductionEngineRoutedGgufBackendConfig,
                 ProductionEngineQwen3DenseBackendConfig,
                 ProductionEngineGemma3DenseBackendConfig,
                 ProductionEngineMixtralBackendConfig,
                 ProductionEngineGemma4MoeBackendConfig,
                 ProductionEngineQwen3MoeBackendConfig,
                 ProductionEngineQwenHybridBackendConfig,
                 ProductionEngineQwen4MoeBackendConfig,
                 ProductionEngineGptOssBackendConfig,
                 ProductionEngineDeepSeekV2BackendConfig,
                 ProductionEngineDeepSeekV3BackendConfig>;

struct ProductionEngineConfig {
  ProductionEngineBackendConfig backend = ProductionEngineGemma4BackendConfig{};
  std::shared_ptr<Tokenizer> tokenizer;
  // Sum of the execution-workspace owners planned to be simultaneously live.
  // It excludes weights, KV, tokenizer/result storage, and driver allocations.
  std::size_t execution_workspace_bytes = 0;
  std::size_t physical_execution_rows = 0;
  std::chrono::milliseconds batch_wait_timeout{3000};
  // Request-owned prefill starts independently of admission cohort formation.
  bool immediate_prefill_start = false;
  // Terminal host records do not consume a bounded execution/result handoff.
  bool host_result_retention = false;
  bool dynamic_execution_slots = false;
  bool wait_for_occupied_execution_slots = false;
  std::chrono::seconds execution_slot_idle_interval =
      ExecutionSlotIdlePeriod::default_interval;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
  ComputationMode computation_mode = ComputationMode::Performance;
  CpuPackedGemmInputPolicy cpu_gemm_input =
      CpuPackedGemmInputPolicy::AutomaticQualified;
  struct TestOnlyFailureInjection {
    int request_preparation_failures = 0;
    bool hold_next_before_admission = false;
  } test_only;
};

} // namespace vulformer
