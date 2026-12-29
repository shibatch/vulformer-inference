#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/placement/local_fixed_weight_assignment.hpp"
#include "execution/vulkan_provider/vulkan_kv_layer_movement.hpp"
#include "execution/vulkan_provider/vulkan_kv_page_storage.hpp"
#include "transformer_vulkan_recurrent_storage.hpp"

#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace vulformer {

struct PagedTransformerMultiRequestLimits;

// Resolve cold service resources once, independently of device allocation.
// Lower owners still define every buffer layout. This composition retains
// their selected plans and the exact runtime/semantic selection through the
// startup assessment and later construction; it owns no serving-time policy.
struct TransformerVulkanServiceAllocation {
  enum class KvMode { Cpu, FixedGpu, AdaptiveGpu };
  struct Selection {
    std::shared_ptr<VulkanRuntime> runtime;
    ModelInstanceAuthority model_instance;
    RequestPagedKvConfig geometry;
    std::vector<std::size_t> recurrent_layers;
    KvMode kv_mode = KvMode::Cpu;
    // Zero uses the physical-budget-first default. A native explicit primary
    // pool is constructed with the service, after all recurrent/fixed owners.
    std::size_t exact_kv_pages = 0;
    // True only when the selected weight owner will actually reload a
    // weight-role buffer. An ordinary local immutable-weight owner is false.
    bool reloadable_weights = false;
    bool operator==(const Selection &) const = default;
  };

  // Only dimensions consumed by this inventory, not a second service policy.
  // Shared resolution also caps the joint cached horizon at the model context.
  struct Dimensions {
    std::size_t active_requests = 0;
    std::size_t pending_requests = 0;
    std::size_t retained_histories = 0;
    std::size_t recurrent_states = 0;
    std::size_t maximum_cached_tokens = 0;
    std::size_t maximum_pages = 0;
    std::size_t attention_ranges = 0;
    bool idle_eviction = false;
    bool operator==(const Dimensions &) const = default;
    static Dimensions resolve(const TransformerExecutionConfig &config,
                              const PagedTransformerMultiRequestLimits &limits,
                              std::size_t prefill_rows, int tokens_per_page,
                              const Qwen4MoeModelPackage *qwen4);
  };

  struct EncodedStatus {
    VulkanInitializedBufferPool::BackingSpec backing;
    VulkanBufferAllocationRequirement allocation;
  };
  struct KvResources {
    std::shared_ptr<VulkanKvMovementStagingPool> movement;
    std::shared_ptr<VulkanKvMovementStagingPool> maintenance;
    std::shared_ptr<VulkanInitializedBufferPool> encoded_status;
  };

  struct AddedSlotResources {
    std::shared_ptr<VulkanInitializedBufferPool> encoded_status;
    std::shared_ptr<TransformerVulkanRecurrentStorage> recurrent;
  };
  // One growth transaction's selected layouts, before device allocation.
  // Actual construction and placement forecasting consume these same plans.
  struct AddedSlotPlan {
    std::optional<EncodedStatus> encoded_status;
    TransformerVulkanRecurrentStorage::Plan recurrent;
    std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> charge_by_heap() const;
    std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement>
    recurrent_workspace_requirements(
        std::size_t first_slot,
        VulkanKvWorkspacePurpose purpose = VulkanKvWorkspacePurpose::RecurrentHistory) const;
  };

  Selection selection;
  Dimensions dimensions;
  TransformerVulkanRecurrentStorage::Plan recurrent;
  std::optional<VulkanKvMovementStagingPool::Plan> movement;
  std::optional<VulkanKvMovementStagingPool::Plan> maintenance;
  std::optional<EncodedStatus> encoded_status;
  std::optional<VulkanKvCompactionScratch::Plan> compaction;

  bool owns_gpu_kv() const noexcept { return compaction.has_value(); }

  // These selectors mirror actual primary/local providers before construction.
  // Model KV geometry is supplied by its canonical owner; only physical
  // assignment and selected recurrent mathematical layers are projected here.
  static Selection primary_selection(
      std::shared_ptr<VulkanRuntime> runtime, ModelInstanceAuthority model,
      const TransformerExecutionConfig &config, RequestPagedKvConfig geometry,
      std::span<const FixedWeightPlace> dense_places, KvMode mode,
      bool reloadable_weights, const Qwen4MoeModelPackage *qwen4 = nullptr);
  static Selection local_selection(std::shared_ptr<VulkanRuntime> runtime,
                                   ModelInstanceAuthority model,
                                   const TransformerExecutionConfig &config,
                                   RequestPagedKvConfig geometry,
                                   const LocalFixedWeightAssignment &assignment,
                                   LocalDeviceHandle device, KvMode mode,
                                   bool cpu_layers_use_gpu_attention,
                                   const Qwen4MoeModelPackage *qwen4 = nullptr);

  static TransformerVulkanServiceAllocation
  resolve(Selection selection, const TransformerExecutionConfig &config,
          const PagedTransformerMultiRequestLimits &limits,
          std::size_t prefill_rows, const Qwen4MoeModelPackage *qwen4 = nullptr);
  // Encoded status is addressed by full physical-layer index, including on
  // local GPUs. Its definition must not use a compact local KV-layer count.
  static std::optional<EncodedStatus>
  resolve_encoded_status(const std::shared_ptr<VulkanRuntime> &runtime,
                         const RequestPagedKvConfig &geometry,
                         const PagedTransformerMultiRequestLimits &limits);

  // Recurrent storage on all GPUs precedes every KV registry. The caller
  // therefore constructs it separately before creating these remaining fixed
  // resources, then hands the scratch and table plans to the registry owner.
  KvResources create_kv_resources() const;
  AddedSlotPlan plan_added_slot_resources(std::size_t slots) const;
  // Automatic serving grows individual slots. Forecast their physical service
  // charges without creating buffers or changing the bootstrap inventory.
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
  forecast_added_slot_charge(std::size_t slots) const;
  AddedSlotResources create_added_slot_resources(std::size_t slots) const;
  AddedSlotResources create_added_slot_resources(AddedSlotPlan selected) const;
  // Shared GPU service consumes only coordinator-granted stable ranges;
  // absence of a required range is an invariant, never a raw-allocation retry.
  AddedSlotResources create_added_slot_resources_from_ranges(
      AddedSlotPlan selected,
      std::span<const VulkanInitializedBufferPool::RetainedBackingSpec> recurrent_ranges) const;
  // Optional cold checks compare real owning buffers, not logical subranges.
  // They neither scan requests nor participate in serving-time reservations.
  void check_recurrent_storage(
      const TransformerVulkanRecurrentStorage &storage) const;
  void check_kv_resources(const KvResources &resources) const;
  void check_registry(const VulkanKvFixedBufferRegistry &registry) const;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> fixed_charge_by_heap() const;
  // The backend registry protects its scratch and following table separately.
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
  external_registry_charge_by_heap() const;
};

} // namespace vulformer
#endif
