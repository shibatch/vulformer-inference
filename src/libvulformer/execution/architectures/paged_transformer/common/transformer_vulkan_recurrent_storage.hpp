#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "transformer_recurrent_state.hpp"
#include "vulkan_initialized_buffer_pool.hpp"

#include <atomic>
#include <memory>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

// Physical backing for request-owned history. The semantic state owner keeps
// tensor layout and range/commit rules; the existing pool keeps allocation,
// exact leases and last-reader notifications. This owner only declares the
// selected device inventory shared by preflight and cold construction.
class TransformerVulkanRecurrentStorage {
public:
  struct Plan {
    std::vector<std::size_t> logical_layers;
    std::shared_ptr<const TransformerRecurrentState::ArenaLayout> layout;
    std::size_t bytes_per_state = 0;
    std::size_t state_capacity = 0;
    std::vector<VulkanInitializedBufferPool::BackingSpec> backings;
    std::vector<VulkanBufferAllocationRequirement> allocations;
    std::shared_ptr<VulkanRuntime> runtime;
    std::uint64_t allocation_bytes_on_heap(std::uint32_t heap) const;
  };

  static Plan plan(const std::shared_ptr<VulkanRuntime> &runtime,
                   const TransformerExecutionConfig &config,
                   std::span<const std::size_t> logical_layers,
                   std::size_t state_capacity,
                   const Qwen4MoeModelPackage *qwen4 = nullptr,
                   std::size_t token_capacity = 0,
                   std::size_t verification_rows = 0);
  static Plan resize(const Plan &selected, std::size_t state_capacity);
  static std::shared_ptr<TransformerVulkanRecurrentStorage>
  create(std::shared_ptr<VulkanRuntime> runtime,
         const TransformerExecutionConfig &config,
         std::span<const std::size_t> logical_layers,
         std::size_t state_capacity);

  // Consume the exact selected layout/runtime without resolving geometry again.
  static std::shared_ptr<TransformerVulkanRecurrentStorage> create(Plan selected);

  // The coordinator owns these stable registry ranges. Import their exact
  // subleases instead of allocating a second device backing after admission.
  // The initialized pool retains every grant through its last history reader.
  static std::shared_ptr<TransformerVulkanRecurrentStorage> create_from_ranges(
      Plan selected,
      std::span<const VulkanInitializedBufferPool::RetainedBackingSpec> ranges);

  // No allocation, transfer or completion wait on the device. A miss leaves
  // unpublished work with its admission/coordinator owner. The first numeric
  // command initializes fresh history before reading retired bytes.
  std::optional<TransformerRecurrentState::Arena> try_acquire();
  // States occupy equal-sized aligned cells in these dedicated backings.
  bool has_available_state() const;
  const Plan &storage_plan() const noexcept { return plan_; }
  const std::shared_ptr<VulkanRuntime> &runtime() const noexcept {
    return runtime_;
  }
  const std::shared_ptr<VulkanInitializedBufferPool> &pool() const noexcept {
    return pool_;
  }

private:
  TransformerVulkanRecurrentStorage(std::shared_ptr<VulkanRuntime> runtime,
                                    Plan plan,
                                    std::shared_ptr<VulkanInitializedBufferPool> pool);
  std::shared_ptr<VulkanRuntime> runtime_;
  Plan plan_;
  std::shared_ptr<VulkanInitializedBufferPool> pool_;
};

// A single coordinator stages slot growth. Concurrent admissions retain the
// published list until their last iterator retires, including during rollback.
class TransformerVulkanRecurrentInventory {
public:
  using Storage = std::shared_ptr<TransformerVulkanRecurrentStorage>;
  using Snapshot = std::shared_ptr<const std::vector<Storage>>;

  explicit TransformerVulkanRecurrentInventory(Storage initial);
  const Storage &initial() const noexcept { return initial_; }
  bool has_available_state() const;
  std::optional<TransformerRecurrentState::Arena> try_acquire() const;
  Snapshot prepare_growth(Storage storage) const;
  void publish_growth(Snapshot next) noexcept;

private:
  Storage initial_;
  std::atomic<Snapshot> added_;
};

} // namespace vulformer

#endif
