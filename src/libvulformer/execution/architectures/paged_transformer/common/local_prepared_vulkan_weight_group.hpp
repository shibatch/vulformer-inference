#pragma once

#include "execution/architectures/paged_transformer/common/local_host_staged_activation_transfer.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/placement/local_fixed_weight_assignment.hpp"

#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace vulformer {

// A fixed set of device owners cannot fund the requested backend shape.
// Direct backend callers still receive a length error for the selected limit.
class LocalVulkanModelCapacityExceeded final : public std::length_error {
public:
  using std::length_error::length_error;
};

struct LocalVulkanWeightDevice {
  LocalDeviceHandle handle;
  std::shared_ptr<VulkanRuntime> runtime;
  std::size_t memory_limit_bytes = 0;
  std::shared_ptr<const TransformerVulkanServiceAllocation> service_allocation;
  // Already reserved on this GPU before target construction (e.g. MTP).
  std::size_t startup_auxiliary_device_bytes = 0;
};

struct LocalVulkanWeightAssessment {
  LocalDeviceHandle handle;
  std::size_t required_bytes = 0;
  std::size_t memory_limit_bytes = 0;
  std::size_t weight_bytes = 0;
  std::size_t execution_peak_bytes = 0;
  std::size_t construction_peak_bytes = 0;
  std::size_t shared_kv_workspace_roots = 0;
  // Shared-pool charge for the requested additional execution slots. Absence
  // means only the soft forecast is unrepresentable; the selected layout's
  // peaks above remain usable. An explicit placement floor prices that live
  // mode; zero retains actual initial-width assessment.
  std::optional<std::size_t> added_slot_device_heap_bytes = 0;
};

struct LocalPreparedVulkanWeightEntry {
  LocalDeviceHandle handle;
  std::shared_ptr<VulkanRuntime> runtime;
  std::size_t memory_limit_bytes = 0;
  TransformerVulkanDeviceMemoryRequirement requirement;
  TransformerVulkanPreparedWeightResidency weights;
};

// Direct M20.2 construction boundary. All selected device requirements are
// checked before the first immutable weight upload. It does not publish a
// multi-device service or own request/KV resources.
class LocalPreparedVulkanWeightGroup final {
public:
  // Uses the same read-only physical requirement projection as prepare(),
  // without uploading weights. Automatic placement may rebalance before the
  // first device allocation if a nominal byte split exceeds a real limit.
  // A nonzero placement_prefill_rows scores that funded live width with the
  // same retained inventory as width replacement. prepare() independently
  // checks the actual initial width before uploading weights.
  static std::vector<LocalVulkanWeightAssessment>
  assess(const TransformerVulkanExecutionProfile &profile,
         const LocalFixedWeightAssignment &assignment,
         std::span<const LocalVulkanWeightDevice> devices,
         const TransformerVulkanBackendLimits &geometry,
         std::size_t additional_slots = 0,
         std::size_t placement_prefill_rows = 0);
  // Price one device from a complete assignment without planning its peers.
  static LocalVulkanWeightAssessment
  assess_device(const TransformerVulkanExecutionProfile &profile,
                const LocalFixedWeightAssignment &assignment,
                std::span<const LocalVulkanWeightDevice> devices,
                const TransformerVulkanBackendLimits &geometry,
                LocalDeviceHandle device, std::size_t additional_slots = 0,
                std::size_t placement_prefill_rows = 0);
  static LocalPreparedVulkanWeightGroup
  prepare(std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
          const LocalFixedWeightAssignment &assignment,
          std::span<const LocalVulkanWeightDevice> devices,
          const TransformerVulkanBackendLimits &geometry,
          ComputationMode computation_mode = ComputationMode::Performance);

  std::span<const LocalPreparedVulkanWeightEntry> entries() const noexcept {
    return entries_;
  }
  const LocalPreparedVulkanWeightEntry &entry(LocalDeviceHandle handle) const;
  const std::shared_ptr<const LocalDeviceInventory> &
  inventory_owner() const noexcept {
    return inventory_;
  }
  const std::shared_ptr<const FixedWeightSourceManifest> &
  manifest_owner() const noexcept {
    return manifest_;
  }
  const std::shared_ptr<const TransformerVulkanExecutionProfile> &
  profile_owner() const noexcept {
    return profile_;
  }
  std::span<const LocalDeviceHandle> source_places() const noexcept {
    return source_places_;
  }

private:
  std::shared_ptr<const LocalDeviceInventory> inventory_;
  std::shared_ptr<const FixedWeightSourceManifest> manifest_;
  std::shared_ptr<const TransformerVulkanExecutionProfile> profile_;
  std::vector<LocalDeviceHandle> source_places_;
  std::vector<LocalPreparedVulkanWeightEntry> entries_;
};

struct LocalExecutableVulkanBackendEntry {
  LocalDeviceHandle handle;
  std::shared_ptr<VulkanRuntime> runtime;
  std::size_t memory_limit_bytes = 0;
  TransformerVulkanDeviceMemoryRequirement requirement;
  std::shared_ptr<TransformerVulkanBackend> backend;
};

struct LocalExecutablePeerPair {
  LocalDeviceHandle source;
  LocalDeviceHandle destination;
  LocalPeerTransferCapability capability;
};

// Uses the same all-device preflight as the immutable-weight-only group, then
// constructs executable owners directly. The two group types are alternatives:
// holding both would duplicate resident weights on every selected GPU.
class LocalExecutableVulkanBackendGroup final {
public:
  static LocalExecutableVulkanBackendGroup
  prepare(std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
          const LocalFixedWeightAssignment &assignment,
          std::span<const LocalVulkanWeightDevice> devices,
          const TransformerVulkanBackendLimits &geometry,
          ComputationMode computation_mode = ComputationMode::Performance,
          QuantizedVulkanConvertedInputPolicy converted_input_policy =
              QuantizedVulkanConvertedInputPolicy::QualityQualifiedInt16,
          std::size_t startup_prefill_rows = 0,
          TransformerVulkanGemmTuning tuning = {});

  std::span<const LocalExecutableVulkanBackendEntry> entries() const noexcept {
    return entries_;
  }
  std::span<const LocalExecutablePeerPair> peer_pairs() const noexcept {
    return peer_pairs_;
  }
  const LocalExecutableVulkanBackendEntry &
  entry(LocalDeviceHandle handle) const;
  // Startup assignment remains the source authority. The service coordinator
  // can publish an execution-only change under the shared stopped boundary.
  class LayerExecutionPlacement {
  private:
    const LocalExecutableVulkanBackendGroup *owner_ = nullptr;
    std::vector<LocalDeviceHandle> units_;
    std::vector<std::optional<LocalDeviceHandle>> preceding_gpu_;
    bool has_cpu_expert_ = false;
    friend class LocalExecutableVulkanBackendGroup;
  };
  void bind_weight_placement_gate(std::shared_ptr<QuiescentServiceGate> gate) const;
  std::shared_ptr<const LayerExecutionPlacement> prepare_layer_execution_placement(
      const QuiescentServiceGate::Exclusive &exclusive,
      std::span<const std::size_t> layers, FixedWeightPlace place) const;
  void publish_layer_execution_placement(
      const QuiescentServiceGate::Exclusive &exclusive,
      std::shared_ptr<const LayerExecutionPlacement> placement) const;
  LocalDeviceHandle device_for_unit(std::size_t unit_index) const;
  LocalDeviceHandle device_for_expert(std::size_t layer, std::size_t expert) const;
  bool has_cpu_expert(std::size_t layer) const;
  bool has_cpu_expert() const;
  std::shared_ptr<TransformerVulkanBackend>
  backend_for_unit(std::size_t unit_index) const;
  // A CPU weight region may use KV on a different GPU from its activation
  // owner. Resolve the exact runtime in the granted attention reservation.
  std::shared_ptr<TransformerVulkanBackend>
  backend_for_runtime(std::uint64_t runtime_identity) const;
  // A CPU-selected unit may still use resident attention on the preceding
  // GPU. Resolve that physical execution owner for slot-handoff decisions.
  std::shared_ptr<TransformerVulkanBackend>
  backend_for_unit_or_preceding_gpu(std::size_t unit_index) const;
  const LocalFixedWeightAssignment &assignment() const noexcept {
    return *assignment_;
  }
  const std::shared_ptr<const LocalDeviceInventory> &
  inventory_owner() const noexcept {
    return inventory_;
  }

private:
  std::shared_ptr<const LocalDeviceInventory> inventory_;
  std::shared_ptr<const LocalFixedWeightAssignment> assignment_;
  std::vector<LocalExecutableVulkanBackendEntry> entries_;
  std::vector<LocalExecutablePeerPair> peer_pairs_;
  struct WeightPlacementState;
  mutable std::shared_ptr<WeightPlacementState> weight_placement_;
  std::shared_ptr<const LayerExecutionPlacement> layer_execution_placement() const;
  bool has_cpu_expert(const LayerExecutionPlacement &placement,
                      std::size_t layer) const;
};

} // namespace vulformer
