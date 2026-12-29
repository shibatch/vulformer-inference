#pragma once

#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/protocol/model_execution_task_identity.hpp"
#include "tensor_handle.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/transformer_vulkan_service_allocation.hpp"
#endif

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vulformer {

class CpuAsyncExecutionRuntime;
class CpuLayeredKvPageManager;
class DenseTransformerExecutionModel;
class RequestPagedKvState;
class TransformerRecurrentState;
#ifdef VULFORMER_ENABLE_VULKAN
class TransformerVulkanBackend;
class TransformerVulkanExecutionProfile;
class TransformerVulkanRecurrentStorage;
class VulkanKvFixedBufferRegistry;
class VulkanKvRequestReservation;
class VulkanInitializedBufferPool;
struct PagedTransformerMultiRequestLimits;
struct RequestPagedKvConfig;
struct TransformerVulkanServiceAllocation;
#endif

struct Qwen4MtpFeedback {
  std::size_t first;
  TensorHandle residual;
  // The final row may be waiting for the first token of the next claim.
  std::vector<std::int64_t> next_tokens;
};

// The parent request's planning worker exclusively owns these NextN histories.
// A feedback row pairs a committed target residual with its known next token.
class Qwen4MtpRequest final {
public:
  Qwen4MtpRequest(std::shared_ptr<const DenseTransformerExecutionModel> model,
                    std::shared_ptr<CpuLayeredKvPageManager> pages,
                    ModelExecutionRequestId request);
#ifdef VULFORMER_ENABLE_VULKAN
  Qwen4MtpRequest(std::shared_ptr<const DenseTransformerExecutionModel> model,
                 std::shared_ptr<RequestPagedKvState> paged,
                 std::shared_ptr<VulkanKvRequestReservation> reservation,
                 std::shared_ptr<TransformerRecurrentState> history,
                 std::shared_ptr<TransformerVulkanBackend> backend,
                 std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
                 ModelExecutionRequestId request);
#endif

  void rebind_execution(ModelExecutionRequestId request);

  std::vector<std::int64_t> advance(
      std::size_t first, const TensorHandle &target_residual,
      std::span<const std::int64_t> next_tokens, std::size_t proposals,
      std::size_t decodable_vocabulary, CpuAsyncExecutionRuntime &runtime,
      std::atomic<std::uint64_t> &next_group, CpuTransformerGemmPolicy policy);

private:
  std::shared_ptr<const DenseTransformerExecutionModel> model_;
  std::shared_ptr<RequestPagedKvState> paged_;
  std::shared_ptr<TransformerRecurrentState> recurrent_;
  ModelExecutionRequestId request_;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend> vulkan_;
  std::shared_ptr<CpuAsyncExecutionRuntime> runtime_;
  std::shared_ptr<VulkanKvRequestReservation> reservation_;
#endif
};

#ifdef VULFORMER_ENABLE_VULKAN
// Selected predictor backing and its physical charge travel together from
// the target placement forecast to construction on the finalization GPU.
struct Qwen4MtpVulkanPlan {
  struct Workspace;
  std::shared_ptr<const DenseTransformerExecutionModel> model;
  std::shared_ptr<const TransformerVulkanExecutionProfile> profile;
  std::shared_ptr<const TransformerVulkanServiceAllocation> allocation;
  std::shared_ptr<const Workspace> workspace;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> charge_by_heap{};
  std::uint64_t device_budget = 0;
  std::size_t requested_rows = 0;
  int request_pages = 0;
  int physical_pages = 0;
  bool cpu_kv = false;

  std::uint64_t additional_history_bytes(std::size_t slots, std::uint32_t heap) const;
};

class Qwen4MtpVulkanPlanner final {
public:
  Qwen4MtpVulkanPlanner(std::shared_ptr<const DenseTransformerExecutionModel> draft,
                        const TransformerVulkanServiceAllocation &target,
                        const PagedTransformerMultiRequestLimits &service,
                        std::size_t prefill_rows, int tokens_per_page);
  ~Qwen4MtpVulkanPlanner();

  std::shared_ptr<const Qwen4MtpVulkanPlan> select(
      TransformerVulkanServiceAllocation::KvMode target_mode,
      const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &available);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The predictor borrows the target's final GPU and owns its initialized
// execution and history inventory. Requests acquire leases from this owner.
class Qwen4MtpVulkanResources final {
public:
  Qwen4MtpVulkanResources(std::shared_ptr<const DenseTransformerExecutionModel> draft,
                        TransformerVulkanBackend &target,
                        const TransformerVulkanServiceAllocation &target_allocation,
                        const PagedTransformerMultiRequestLimits &service,
                        std::size_t prefill_rows,
                        std::shared_ptr<const Qwen4MtpVulkanPlan> selected = {});

  std::shared_ptr<Qwen4MtpRequest> acquire(
      ModelExecutionRequestId request, std::shared_ptr<CpuAsyncExecutionRuntime> runtime) const;
  const TransformerVulkanRecurrentStorage::Plan &recurrent_plan() const noexcept {
    return recurrent_->initial()->storage_plan();
  }
  const std::shared_ptr<VulkanInitializedBufferPool> &recurrent_pool() const noexcept {
    return recurrent_->initial()->pool();
  }
  TransformerVulkanRecurrentInventory &recurrent_inventory() noexcept {
    return *recurrent_;
  }
  std::size_t planning_capacity() const noexcept;
  bool uses_secondary_phase_commands() const noexcept;
  void release_runnable_sources() noexcept;

private:
  std::shared_ptr<const DenseTransformerExecutionModel> model_;
  std::shared_ptr<TransformerVulkanBackend> backend_;
  std::unique_ptr<TransformerVulkanRecurrentInventory> recurrent_;
  std::shared_ptr<VulkanKvFixedBufferRegistry> registry_;
  std::shared_ptr<CpuLayeredKvPageManager> cpu_pages_;
  std::shared_ptr<VulkanInitializedBufferPool> encoded_status_;
  std::shared_ptr<const RequestPagedKvConfig> geometry_;
  int request_pages_ = 0;
};
#endif

} // namespace vulformer
