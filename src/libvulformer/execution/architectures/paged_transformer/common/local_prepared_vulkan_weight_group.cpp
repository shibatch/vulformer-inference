#include "execution/architectures/paged_transformer/common/local_prepared_vulkan_weight_group.hpp"
#include "execution/vulkan_provider/vulkan_model_capacity.hpp"
#include "execution/vulkan_provider/quantized_vulkan_input_layout.hpp"
#include "transformer_vulkan_service_allocation.hpp"
#include "vulkan_runtime.hpp"

#include <algorithm>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace vulformer {

namespace {
struct PreparedPlan {
  LocalVulkanWeightDevice device;
  TransformerVulkanBackendLimits limits;
  TransformerVulkanDeviceMemoryRequirement requirement;
};

std::vector<PreparedPlan> preflight_local_vulkan_weight_devices(
    const TransformerVulkanExecutionProfile &profile,
    const LocalFixedWeightAssignment &assignment,
    std::span<const LocalVulkanWeightDevice> devices,
    const TransformerVulkanBackendLimits &geometry, bool enforce_limits,
    std::optional<LocalDeviceHandle> only_device = {},
    std::size_t placement_prefill_rows = 0) {
  // Validate weight placement independently of the physical KV owners.
  // Compact MLA composition with local multi-GPU KV is qualified separately.
  if (profile.config().layer_count != assignment.dense_layer_places().size())
    throw std::invalid_argument(
        "local prepared weights require one dense place per layer");
  assignment.validate_shared_kv_placement(profile.config().layer_kv_storage);
  if (profile.config().ple_enabled &&
      profile.config().activation_storage != ActivationStorageMode::Float32) {
    const auto embedding =
        assignment.place_for_resident_role("token_embedding");
    for (const auto place : assignment.dense_layer_places())
      if (place != embedding &&
          assignment.inventory().device(place).kind == LocalDeviceKind::Vulkan)
        throw std::invalid_argument(
            "local PLE transfer across GPUs requires Float32 activation");
  }
  for (std::size_t layer = 0; layer < profile.config().layer_count; ++layer) {
    const auto expected = profile.config().has_routed_experts(layer)
                              ? profile.config().expert_count
                              : 0;
    if (assignment.expert_places(layer).size() != expected)
      throw std::invalid_argument(
          "local routed expert assignment is incomplete");
    if (!expected || !profile.config().mla_attention ||
        !profile.packed_expert_authority())
      continue;
    const auto sources = profile.packed_expert_authority()->expert_layer(layer);
    if (sources.gguf_mlp1.empty())
      continue;
    if (sources.gguf_mlp1.size() != expected ||
        sources.gguf_mlp2.size() != expected ||
        (!sources.gguf_up.empty() && sources.gguf_up.size() != expected))
      throw std::invalid_argument(
          "local compact expert source count differs from placement");
    const auto &places = assignment.expert_places(layer);
    for (std::size_t expert = 0; expert < expected; ++expert) {
      const auto place = places[expert];
      if (place == assignment.dense_layer_places()[layer] ||
          assignment.inventory().device(place).kind != LocalDeviceKind::Vulkan)
        continue;
      const bool packed = sources.gguf_mlp1[expert].is_packed() &&
                          sources.gguf_mlp2[expert].is_packed() &&
                          (sources.gguf_up.empty() ||
                           sources.gguf_up[expert].is_packed());
      if (!packed)
        throw std::invalid_argument(
            "local remote GPU expert requires quantized GGUF projections");
    }
  }
  if (devices.size() != assignment.gpu_handles().size())
    throw std::invalid_argument("local GPU resource count differs from plan");
  std::vector<PreparedPlan> planned;
  planned.reserve(devices.size());
  for (const auto &device : devices) {
    if (only_device && device.handle != *only_device)
      continue;
    const auto &selected = assignment.inventory().device(device.handle);
    if (selected.kind != LocalDeviceKind::Vulkan || !device.runtime ||
        !device.memory_limit_bytes ||
        !device.runtime->place().is_local_only() ||
        !device.runtime->place().is_gpu() ||
        device.runtime->place().device_id < 0 ||
        device.memory_limit_bytes > selected.memory_capacity_bytes ||
        selected.id !=
            "vulkan:" + std::to_string(device.runtime->place().device_id) ||
        std::any_of(planned.begin(), planned.end(), [&](const auto &entry) {
          return entry.device.handle == device.handle;
        }))
      throw std::invalid_argument(
          "local GPU runtime differs from assigned physical device");
    const auto binary = assignment.binary_plan_for(device.handle);
    const auto plan = [&](const FixedWeightPlacementPlan *placement) {
      return plan_transformer_vulkan_backend(
          profile, geometry.request_slots, geometry.maximum_rows,
          geometry.maximum_batch_members, geometry.maximum_batch_rows,
          geometry.finalization_lanes, geometry.preparation_lanes,
          geometry.submitted_wave_window, geometry.partition_resident_buffers,
          placement ? &assignment.manifest() : nullptr, placement,
          geometry.kv_tokens_per_page, geometry.shared_core_banks,
          geometry.multislot_retained_prefill, geometry.unified_local_spans,
          device.runtime->capability_snapshot().model_resident_buffer_limit(),
          device.runtime->capability_snapshot().single_storage_buffer_limit(),
          geometry.kv_command_capacity_granularity_pages, geometry.output_demand,
          geometry.dynamic_execution_slots,
          geometry.serial_prefill_input_conversion,
          geometry.serial_tiled_prefill_input_conversion, 0,
          geometry.sampling_only_logits, geometry.maximum_sampled_logit_rows,
          geometry.qwen4_target_feedback_rows);
    };
    auto limits = plan(&binary);
    // Only the selected construction needs dormant layer layouts. Capacity
    // search trials price actual startup owners without realizing cold weights.
    if (enforce_limits && device.service_allocation &&
        device.service_allocation->selection.reloadable_weights &&
        TransformerVulkanColdWeightPlan::supports(profile.config())) {
      const auto places = assignment.dense_layer_places();
      for (std::size_t layer = 0; layer < places.size(); ++layer) {
        if (!profile.config().paged_attention_index(layer) ||
            assignment.inventory().device(places[layer]).kind != LocalDeviceKind::Cpu ||
            assignment.gpu_for_unit_or_preceding(layer + 1) != device.handle)
          continue;
        auto complete = plan(nullptr);
        limits.cold_weight_layout = std::make_shared<const TransformerVulkanColdWeightPlan>(
            TransformerVulkanColdWeightPlan{std::move(complete.arenas), complete.packed_cache});
        break;
      }
    }
    limits.gemm_command_cache_entries = geometry.gemm_command_cache_entries;
    limits.attention_command_cache_entries = geometry.attention_command_cache_entries;
    limits.multi_member_layer_composition =
        geometry.multi_member_layer_composition;
    limits.program_concurrency = geometry.program_concurrency;
    limits.independent_prefill_overlap = geometry.independent_prefill_overlap;
    limits.prefill_attention_row_batch = geometry.prefill_attention_row_batch;
    limits.prefill_compiled_parameter_bank =
        geometry.prefill_compiled_parameter_bank;
    limits.register_switchable_workspace = geometry.register_switchable_workspace;
    limits.weight_offload_pinned_layers = geometry.weight_offload_pinned_layers;
    // Only devices with a shared KV registry can rebind their shared
    // execution workspace during serving.
    if (placement_prefill_rows && placement_prefill_rows < limits.maximum_batch_rows &&
        (!enforce_limits || !device.service_allocation ||
         device.service_allocation->owns_gpu_kv())) {
      limits.fixed_weight_sources = assignment.manifest_owner();
      limits.fixed_weight_plan = std::make_shared<const FixedWeightPlacementPlan>(binary);
      const auto shape = TransformerPrefillWorkspaceShape::configured(
          std::min(placement_prefill_rows, limits.maximum_rows), placement_prefill_rows,
          limits.maximum_batch_members, limits.serial_prefill_input_conversion,
          limits.serial_tiled_prefill_input_conversion);
      limits = plan_transformer_vulkan_prefill_workspace_layout(profile, limits, shape, true);
    }
    // Resident arenas are always device-local. If their payload already
    // exceeds the selected limit, probing a buffer of that size can fail in
    // the driver before the placement search can try another assignment.
    const bool resident_over_limit =
        limits.resident_bytes > device.memory_limit_bytes;
    const auto requirement =
        resident_over_limit
            ? transformer_vulkan_device_memory_requirement(limits)
            : transformer_vulkan_device_memory_requirement(limits,
                                                           *device.runtime);
    // Every selected device is checked before the first weight upload. Direct
    // backend-only callers have no service inventory and retain that contract.
    const auto service_bytes = device.service_allocation
        ? device.service_allocation->fixed_charge_by_heap()[
              device.runtime->selected_device_local_heap_index()]
        : 0;
    const VulkanModelCapacity capacity(
        {checked::try_add(requirement.model_construction_peak_bytes,
                          device.startup_auxiliary_device_bytes).value(),
         checked::try_add(requirement.execution_peak_bytes,
                          device.startup_auxiliary_device_bytes).value()},
        service_bytes, device.memory_limit_bytes);
    if (enforce_limits && !capacity.fits())
      throw LocalVulkanModelCapacityExceeded(
          "local GPU resource requirement exceeds selected device limit: " +
          selected.id + " " + capacity.diagnostic() +
          " weights=" + std::to_string(limits.weight_resident_device_bytes) +
          " resident=" + std::to_string(limits.resident_bytes));
    if (enforce_limits && device.service_allocation &&
        device.service_allocation->owns_gpu_kv() &&
        !device.service_allocation->selection.exact_kv_pages) {
      auto available = device.runtime->available_device_heap_bytes();
      const auto heap = device.runtime->selected_device_local_heap_index();
      available[heap] = std::min(available[heap], capacity.remaining_bytes());
      using Layout = VulkanKvFixedBufferRegistry::KvBackingLayout;
      const auto roots = limits.shared_kv_workspace_roots(*device.runtime);
      const bool shared = limits.register_switchable_workspace ||
          limits.maximum_rows > kQuantizedVulkanMaximumPhysicalRows;
      const auto layout = shared ? Layout::SharedByteRanges : Layout::SeparateStreams;
      // Backend/service peaks fitting is insufficient: the remaining budget
      // must also fund the registry's smallest physical KV allocation.
      if (!VulkanKvFixedBufferRegistry::page_capacity_for_budget(
              device.runtime, device.service_allocation->selection.geometry,
              available, 1, {}, layout, roots))
        throw LocalVulkanModelCapacityExceeded(
            "local GPU has no initialized KV capacity: " + selected.id +
            " " + capacity.diagnostic());
    }
    const auto projection =
        FixedWeightResourceProjection{limits.weight_resident_device_bytes,
                                      requirement.model_construction_peak_bytes,
                                      requirement.execution_peak_bytes};
    limits.fixed_weight_sources = assignment.manifest_owner();
    limits.fixed_weight_plan = std::make_shared<FixedWeightPlacementPlan>(
        assignment.binary_plan_for(device.handle, projection));
    limits.fixed_weight_resident_places =
        std::make_shared<const std::vector<FixedWeightPlace>>(
            select_fixed_weight_resident_places(*limits.fixed_weight_sources,
                                                *limits.fixed_weight_plan));
    limits.selected_device_memory_limit_bytes = device.memory_limit_bytes;
    limits.service_allocation = device.service_allocation;
    planned.push_back({device, std::move(limits), requirement});
  }
  return planned;
}

// Keep the physical bootstrap assessment authoritative. An unrepresentable
// growth forecast cannot reject an otherwise valid initial backend.
LocalVulkanWeightAssessment assess_plan(
    const PreparedPlan &plan, const TransformerVulkanExecutionProfile &profile,
    std::size_t additional_slots) {
  LocalVulkanWeightAssessment result{
      plan.device.handle, plan.requirement.required_bytes,
      plan.device.memory_limit_bytes, plan.limits.weight_resident_device_bytes,
      plan.requirement.execution_peak_bytes,
      plan.requirement.model_construction_peak_bytes,
      plan.limits.shared_kv_workspace_roots(*plan.device.runtime)};
  try {
    result.added_slot_device_heap_bytes =
        transformer_vulkan_added_slot_device_heap_bytes(
            profile, plan.limits, *plan.device.runtime, additional_slots);
  } catch (const std::length_error &) {
    result.added_slot_device_heap_bytes.reset();
  } catch (const std::overflow_error &) {
    result.added_slot_device_heap_bytes.reset();
  }
  return result;
}
} // namespace

std::vector<LocalVulkanWeightAssessment> LocalPreparedVulkanWeightGroup::assess(
    const TransformerVulkanExecutionProfile &profile,
    const LocalFixedWeightAssignment &assignment,
    std::span<const LocalVulkanWeightDevice> devices,
    const TransformerVulkanBackendLimits &geometry,
    std::size_t additional_slots, std::size_t placement_prefill_rows) {
  const auto plans = preflight_local_vulkan_weight_devices(
      profile, assignment, devices, geometry, false, {}, placement_prefill_rows);
  std::vector<LocalVulkanWeightAssessment> result;
  result.reserve(plans.size());
  for (const auto &plan : plans)
    result.push_back(assess_plan(plan, profile, additional_slots));
  return result;
}

LocalVulkanWeightAssessment LocalPreparedVulkanWeightGroup::assess_device(
    const TransformerVulkanExecutionProfile &profile,
    const LocalFixedWeightAssignment &assignment,
    std::span<const LocalVulkanWeightDevice> devices,
    const TransformerVulkanBackendLimits &geometry, LocalDeviceHandle device,
    std::size_t additional_slots, std::size_t placement_prefill_rows) {
  const auto plans = preflight_local_vulkan_weight_devices(
      profile, assignment, devices, geometry, false, device, placement_prefill_rows);
  if (plans.size() != 1)
    throw std::invalid_argument("local capacity device is absent from assignment");
  const auto &plan = plans.front();
  return assess_plan(plan, profile, additional_slots);
}

LocalPreparedVulkanWeightGroup LocalPreparedVulkanWeightGroup::prepare(
    std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
    const LocalFixedWeightAssignment &assignment,
    std::span<const LocalVulkanWeightDevice> devices,
    const TransformerVulkanBackendLimits &geometry,
    ComputationMode computation_mode) {
  if (!profile)
    throw std::invalid_argument("local prepared profile is absent");
  auto planned = preflight_local_vulkan_weight_devices(*profile, assignment,
                                                       devices, geometry, true);
  LocalPreparedVulkanWeightGroup result;
  result.inventory_ = assignment.inventory_owner();
  result.manifest_ = assignment.manifest_owner();
  result.profile_ = profile;
  result.source_places_ = {assignment.source_places().begin(),
                           assignment.source_places().end()};
  result.entries_.reserve(planned.size());
  for (auto &entry : planned) {
    auto weights = TransformerVulkanBackend::prepare_immutable_weights(
        profile, std::move(entry.limits),
        static_cast<std::size_t>(entry.device.runtime->place().device_id),
        entry.device.runtime, computation_mode);
    weights.require_runtime(*entry.device.runtime);
    result.entries_.push_back({entry.device.handle, entry.device.runtime,
                               entry.device.memory_limit_bytes,
                               entry.requirement, std::move(weights)});
  }
  return result;
}

const LocalPreparedVulkanWeightEntry &
LocalPreparedVulkanWeightGroup::entry(LocalDeviceHandle handle) const {
  if (!inventory_ || inventory_->device(handle).kind != LocalDeviceKind::Vulkan)
    throw std::invalid_argument("local GPU resource handle is invalid");
  const auto found =
      std::find_if(entries_.begin(), entries_.end(),
                   [&](const auto &entry) { return entry.handle == handle; });
  if (found == entries_.end())
    throw std::invalid_argument("local GPU resource is absent");
  return *found;
}

LocalExecutableVulkanBackendGroup LocalExecutableVulkanBackendGroup::prepare(
    std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
    const LocalFixedWeightAssignment &assignment,
    std::span<const LocalVulkanWeightDevice> devices,
    const TransformerVulkanBackendLimits &geometry,
    ComputationMode computation_mode,
    QuantizedVulkanConvertedInputPolicy converted_input_policy,
    std::size_t startup_prefill_rows, TransformerVulkanGemmTuning tuning) {
  if (!profile)
    throw std::invalid_argument("local executable profile is absent");
  auto planned = preflight_local_vulkan_weight_devices(
      *profile, assignment, devices, geometry, true, {}, startup_prefill_rows);
  // Each runtime owns its timings and cache. All selected devices write the
  // same optional offline table, opened once after group preflight.
  if (!tuning.shared_table)
    tuning.shared_table = open_quantized_vulkan_tuning_table(
        tuning.save_path, tuning.load_path);
  LocalExecutableVulkanBackendGroup result;
  result.inventory_ = assignment.inventory_owner();
  result.assignment_ =
      std::make_shared<const LocalFixedWeightAssignment>(assignment);
  result.entries_.reserve(planned.size());
  for (auto &entry : planned) {
    auto backend =
        TransformerVulkanBackend::prepare_local_selected_dense_backend(
            profile, std::move(entry.limits),
            static_cast<std::size_t>(entry.device.runtime->place().device_id),
            entry.device.runtime, computation_mode, converted_input_policy,
            tuning);
    result.entries_.push_back({entry.device.handle, entry.device.runtime,
                               entry.device.memory_limit_bytes,
                               entry.requirement, std::move(backend)});
  }
  for (const auto &source : result.entries_)
    for (const auto &destination : result.entries_)
      if (source.handle != destination.handle)
        result.peer_pairs_.push_back(
            {source.handle, destination.handle,
             probe_local_peer_transfer(*source.runtime, *destination.runtime)});
  return result;
}

const LocalExecutableVulkanBackendEntry &
LocalExecutableVulkanBackendGroup::entry(LocalDeviceHandle handle) const {
  if (!inventory_ || inventory_->device(handle).kind != LocalDeviceKind::Vulkan)
    throw std::invalid_argument("local executable GPU handle is invalid");
  const auto found =
      std::find_if(entries_.begin(), entries_.end(),
                   [&](const auto &entry) { return entry.handle == handle; });
  if (found == entries_.end())
    throw std::invalid_argument("local executable GPU owner is absent");
  return *found;
}

struct LocalExecutableVulkanBackendGroup::WeightPlacementState {
  explicit WeightPlacementState(std::shared_ptr<QuiescentServiceGate> gate)
      : gate(std::move(gate)) {}
  std::shared_ptr<QuiescentServiceGate> gate;
  std::mutex mutex;
  std::shared_ptr<const LayerExecutionPlacement> placement;
};

std::shared_ptr<const LocalExecutableVulkanBackendGroup::LayerExecutionPlacement>
LocalExecutableVulkanBackendGroup::layer_execution_placement() const {
  if (!weight_placement_)
    return {};
  // Copy one shared reference. Route lookup happens outside the mutex.
  std::lock_guard lock(weight_placement_->mutex);
  return weight_placement_->placement;
}

LocalDeviceHandle LocalExecutableVulkanBackendGroup::device_for_unit(
    std::size_t unit_index) const {
  if (!assignment_)
    throw std::invalid_argument("local executable assignment is absent");
  if (const auto current = layer_execution_placement())
    return current->units_.at(unit_index);
  return assignment_->place_for_unit(unit_index);
}

LocalDeviceHandle LocalExecutableVulkanBackendGroup::device_for_expert(
    std::size_t layer, std::size_t expert) const {
  const auto places = assignment_->expert_places(layer);
  if (expert >= places.size())
    throw std::invalid_argument("local routed expert index is invalid");
  const auto original_layer = assignment_->place_for_unit(layer + 1);
  // Rules split and pin explicit expert placements. A complete layer move
  // carries only the experts that began in the same whole-layer group.
  return places[expert] == original_layer ? device_for_unit(layer + 1)
                                          : places[expert];
}

bool LocalExecutableVulkanBackendGroup::has_cpu_expert(
    const LayerExecutionPlacement &placement, std::size_t layer) const {
  const auto original_layer = assignment_->place_for_unit(layer + 1);
  const auto effective_layer = placement.units_.at(layer + 1);
  const auto on_cpu = [&](auto place) {
    if (place == original_layer)
      place = effective_layer;
    return inventory_->device(place).kind == LocalDeviceKind::Cpu;
  };
  return std::ranges::any_of(assignment_->expert_places(layer), on_cpu) ||
         std::ranges::any_of(assignment_->shared_expert_places(layer), on_cpu);
}

bool LocalExecutableVulkanBackendGroup::has_cpu_expert(std::size_t layer) const {
  if (const auto placement = layer_execution_placement())
    return has_cpu_expert(*placement, layer);
  const auto on_cpu = [&](auto place) {
    return inventory_->device(place).kind == LocalDeviceKind::Cpu;
  };
  return std::ranges::any_of(assignment_->expert_places(layer), on_cpu) ||
         std::ranges::any_of(assignment_->shared_expert_places(layer), on_cpu);
}

bool LocalExecutableVulkanBackendGroup::has_cpu_expert() const {
  if (const auto placement = layer_execution_placement())
    return placement->has_cpu_expert_;
  return assignment_->has_cpu_expert();
}

std::shared_ptr<TransformerVulkanBackend>
LocalExecutableVulkanBackendGroup::backend_for_unit(
    std::size_t unit_index) const {
  const auto handle = device_for_unit(unit_index);
  if (inventory_->device(handle).kind == LocalDeviceKind::Cpu)
    return {};
  return entry(handle).backend;
}

std::shared_ptr<TransformerVulkanBackend>
LocalExecutableVulkanBackendGroup::backend_for_runtime(
    std::uint64_t runtime_identity) const {
  const auto found = std::find_if(entries_.begin(), entries_.end(),
      [=](const auto &entry) {
        return entry.backend &&
               entry.backend->selected_runtime()->runtime_identity() == runtime_identity;
      });
  if (found == entries_.end())
    throw std::invalid_argument("local attention reservation has no backend owner");
  return found->backend;
}

std::shared_ptr<TransformerVulkanBackend>
LocalExecutableVulkanBackendGroup::backend_for_unit_or_preceding_gpu(
    std::size_t unit_index) const {
  if (!assignment_)
    throw std::invalid_argument("local executable assignment is absent");
  if (const auto current = layer_execution_placement()) {
    const auto handle = current->preceding_gpu_.at(unit_index);
    return handle ? entry(*handle).backend : nullptr;
  }
  const auto handle = assignment_->gpu_for_unit_or_preceding(unit_index);
  return handle ? entry(*handle).backend : nullptr;
}

void LocalExecutableVulkanBackendGroup::bind_weight_placement_gate(
    std::shared_ptr<QuiescentServiceGate> gate) const {
  if (!gate || weight_placement_)
    throw std::invalid_argument("local weight placement needs one service gate");
  weight_placement_ = std::make_shared<WeightPlacementState>(std::move(gate));
}

std::shared_ptr<const LocalExecutableVulkanBackendGroup::LayerExecutionPlacement>
LocalExecutableVulkanBackendGroup::prepare_layer_execution_placement(
    const QuiescentServiceGate::Exclusive &exclusive,
    std::span<const std::size_t> layers, FixedWeightPlace place) const {
  if (!weight_placement_ || !exclusive.binds(*weight_placement_->gate))
    throw std::invalid_argument("local layer placement needs its stopped service");
  auto result = std::make_shared<LayerExecutionPlacement>();
  result->owner_ = this;
  if (const auto current = layer_execution_placement())
    result->units_ = current->units_;
  else {
    const auto unit_count = assignment_->dense_layer_places().size() + 2;
    result->units_.reserve(unit_count);
    for (std::size_t unit = 0; unit < unit_count; ++unit)
      result->units_.push_back(assignment_->place_for_unit(unit));
  }
  const auto cpu = inventory_->select("cpu");
  for (const auto layer : layers) {
    const auto unit = layer + 1;
    const auto home = assignment_->gpu_for_unit_or_preceding(unit);
    if (!home)
      throw std::invalid_argument("local runtime weight placement needs a GPU home");
    result->units_.at(unit) = place == FixedWeightPlace::Cpu ? cpu : *home;
  }
  result->preceding_gpu_.reserve(result->units_.size());
  std::optional<LocalDeviceHandle> previous;
  for (const auto handle : result->units_) {
    if (inventory_->device(handle).kind == LocalDeviceKind::Vulkan)
      previous = handle;
    result->preceding_gpu_.push_back(previous);
  }
  for (std::size_t layer = 0; layer < assignment_->dense_layer_places().size();
       ++layer)
    if (has_cpu_expert(*result, layer)) {
      result->has_cpu_expert_ = true;
      break;
    }
  return result;
}

void LocalExecutableVulkanBackendGroup::publish_layer_execution_placement(
    const QuiescentServiceGate::Exclusive &exclusive,
    std::shared_ptr<const LayerExecutionPlacement> placement) const {
  if (!weight_placement_ || !exclusive.binds(*weight_placement_->gate) ||
      !placement || placement->owner_ != this)
    throw std::invalid_argument("local layer placement publication has another owner");
  // Swap the immutable route reference. The last previous owner may free
  // its two route arrays here. The per-layer expert inventory was scanned
  // before publication. No GPU work or callbacks under this mutex.
  std::lock_guard lock(weight_placement_->mutex);
  weight_placement_->placement = std::move(placement);
}

} // namespace vulformer
