#pragma once

#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_complete_model_execution.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_semantic_program_internal.hpp"
#include "execution/cpu_provider/cpu_paged_cached_attention_runnables.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"
#include "execution/vulkan_provider/vulkan_expert_batch.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace vulformer::gpt_oss_detail {

class BoundCompletionRoute final : public PhysicalGemmCompletionRoute {
public:
  void bind(const ServingOperation &operation);
  void deliver(const PhysicalGemmCompletion &completion) noexcept override;

private:
  RequestId request_;
  ServingJobId job_;
  ModelExecutionUnitIdentity unit_;
  ServingOperationId operation_;
  std::uint64_t request_epoch_ = 0;
  bool bound_ = false;
  bool delivered_ = false;
};

struct PreparedPhysicalProjection {
  PhysicalGemmCompatibilityKey compatibility;
  std::shared_ptr<const PhysicalGemmBackendBinding> backend;
  std::shared_ptr<BoundCompletionRoute> route;
  PhysicalGemmDirectClaimPreparation direct_claim;
  CpuPhysicalBatcherRoundPreparation batcher_round;
  PhysicalStorageRange input;
  PhysicalStorageRange output;
};

PhysicalStorageRange physical_range(const ModelExecutionTensorBinding &binding);
PhysicalGemmOperation make_physical_operation(const ServingOperation &,
                                              std::size_t rows,
                                              PreparedPhysicalProjection &,
                                              std::size_t row_offset);
void prepare_expert_order(LayerPlan &,
                          std::span<VulkanExpertSelectedRow>) noexcept;
void scatter_weight_and_merge_experts(const LayerPlan &) noexcept;
void activate_expert_range(const LayerPlan &, std::size_t begin,
                           std::size_t end) noexcept;
void execute_physical_projection(PhysicalGemmReadyBuckets &,
                                 CpuPhysicalBatcher &, const ServingOperation &,
                                 std::size_t rows, PreparedPhysicalProjection &,
                                 GptOssCompleteModelExecutionResult &,
                                 GptOssM17SettlementStage,
                                 const GptOssM17BeforeSettlementHook &,
                                 std::size_t row_offset = 0);

} // namespace vulformer::gpt_oss_detail
