#ifdef VULFORMER_ENABLE_VULKAN
#include "transformer_routed_workspace.hpp"
#include "core/checked/checked.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include "execution/vulkan_provider/quantized_vulkan_device_representation.hpp"
#include "vulkan_runtime.hpp"
#include <algorithm>
#include <stdexcept>

namespace vulformer {
namespace {
constexpr auto kRoutedStagingUsage = vk::BufferUsageFlagBits::eTransferSrc |
                                     vk::BufferUsageFlagBits::eTransferDst;
constexpr auto kRoutedStagingProperties =
    vk::MemoryPropertyFlagBits::eHostVisible |
    vk::MemoryPropertyFlagBits::eHostCoherent;
} // namespace

TransformerRoutedWorkspacePlan::TransformerRoutedWorkspacePlan(
    const TransformerExecutionConfig &config, bool packed_experts,
    std::size_t rows, std::size_t banks, bool concurrent_selected_cpu_expert) {
  if (!config.has_routed_experts())
    return;
  if (!rows || !banks)
    throw std::invalid_argument(
        "routed workspace requires live rows and banks");
  if (concurrent_selected_cpu_expert && !packed_experts)
    throw std::invalid_argument(
        "selected CPU expert requires packed routed workspace");
  banks_ = banks;
  const auto dense = config.widest_shared_feed_forward();
  const auto combined =
      checked::try_multiply(config.intermediate_width,
                            packed_experts ? std::size_t{2} : std::size_t{1});
  if (!combined)
    throw std::overflow_error("routed workspace projection width overflows");
  const auto input_width =
      std::max({config.hidden_width, config.intermediate_width, dense});
  const auto output_width =
      std::max({config.hidden_width, combined.value(), dense});
  const auto add = [&](TensorDType type, std::size_t width,
                       TensorMemoryKind memory, const char *label,
                       TensorHandle TransformerRoutedWorkspace::*destination) {
    const auto elements = checked::try_multiply(rows, width);
    if (!elements)
      throw std::overflow_error("routed workspace extent overflows");
    const auto extent = checked::try_narrow<std::int64_t>(elements.value());
    if (!extent)
      throw std::overflow_error("routed workspace extent overflows");
    resources_.push_back(
        {TensorDesc(type, {extent.value()}), memory, label, destination});
  };
  const auto activation = activation_tensor_dtype(config.activation_storage);
  add(activation, input_width, TensorMemoryKind::GpuDeviceLocal, "routed-input",
      &TransformerRoutedWorkspace::device_input);
  add(activation, output_width, TensorMemoryKind::GpuDeviceLocal,
      "routed-output", &TransformerRoutedWorkspace::device_output);
  if (activation != TensorDType::Float32) {
    add(TensorDType::Float32, input_width, TensorMemoryKind::GpuDeviceLocal,
        "routed-float32-input",
        &TransformerRoutedWorkspace::float32_device_input);
    add(TensorDType::Float32, output_width, TensorMemoryKind::GpuDeviceLocal,
        "routed-float32-output",
        &TransformerRoutedWorkspace::float32_device_output);
  }
  if (packed_experts) {
    // Dense hybrid projections remain resident; only expert projections use
    // the host bridge, so its ranges exclude the separate dense width.
    const auto host_input_width =
        std::max(config.hidden_width, config.intermediate_width);
    const auto host_output_width =
        std::max(config.hidden_width, combined.value());
    add(TensorDType::Float32, host_input_width, TensorMemoryKind::HostPageable,
        "routed-host-input", &TransformerRoutedWorkspace::packed_input);
    transfer_output_offset_elements_ = resources_.back().desc.element_count;
    add(TensorDType::Float32, host_output_width, TensorMemoryKind::HostPageable,
        "routed-host-output", &TransformerRoutedWorkspace::packed_output);
    const auto transfer_width =
        checked::try_add(host_input_width, host_output_width);
    if (!transfer_width)
      throw std::overflow_error("routed workspace transfer width overflows");
    add(TensorDType::Float32, transfer_width.value(),
        TensorMemoryKind::GpuStaging, "routed-transfer",
        &TransformerRoutedWorkspace::transfer_staging);
    if (concurrent_selected_cpu_expert) {
      // A selected CPU expert may remain live while GPU peers reuse the
      // ordinary per-slot bridge and packed physical-cohort banks. The same
      // resolved inventory owns both the capacity charge and realization.
      add(TensorDType::Float32, host_input_width,
          TensorMemoryKind::HostPageable, "selected-cpu-expert-input",
          &TransformerRoutedWorkspace::selected_cpu_input);
      add(TensorDType::Float32, host_output_width,
          TensorMemoryKind::HostPageable, "selected-cpu-expert-output",
          &TransformerRoutedWorkspace::selected_cpu_output);
    }
  }
}

void TransformerRoutedWorkspacePlan::append_device_layout(
    TensorArenaLayout &layout) const {
  for (std::size_t bank = 0; bank < banks_; ++bank)
    for (const auto &resource : resources_)
      if (resource.memory == TensorMemoryKind::GpuDeviceLocal)
        layout.append(resource.desc, kQuantizedVulkanResidentArenaAlignment);
}

std::size_t
TransformerRoutedWorkspacePlan::bytes(TensorMemoryKind memory) const {
  std::size_t total = 0;
  for (const auto &resource : resources_) {
    if (resource.memory != memory)
      continue;
    const auto next = checked::try_add(total, resource.desc.byte_size);
    if (!next)
      throw std::overflow_error("routed workspace capacity overflows");
    total = next.value();
  }
  const auto aggregate = checked::try_multiply(total, banks_);
  if (!aggregate)
    throw std::overflow_error("routed workspace bank capacity overflows");
  return aggregate.value();
}
std::size_t TransformerRoutedWorkspacePlan::host_bytes() const {
  return bytes(TensorMemoryKind::HostPageable);
}
std::size_t TransformerRoutedWorkspacePlan::staging_bytes() const {
  return bytes(TensorMemoryKind::GpuStaging);
}
std::size_t TransformerRoutedWorkspacePlan::selected_device_heap_staging_bytes(
    const VulkanRuntime &runtime) const {
  std::size_t one_bank = 0;
  for (const auto &resource : resources_) {
    if (resource.memory != TensorMemoryKind::GpuStaging)
      continue;
    const auto requirement = runtime.buffer_allocation_requirement(
        resource.desc.byte_size, kRoutedStagingUsage, kRoutedStagingProperties);
    if (requirement.heap_index != runtime.selected_device_local_heap_index())
      continue;
    const auto bytes = checked::try_narrow<std::size_t>(requirement.bytes);
    if (!bytes)
      throw std::overflow_error("routed staging heap charge overflows");
    const auto next = checked::try_add(one_bank, bytes.value());
    if (!next)
      throw std::overflow_error("routed staging heap charge overflows");
    one_bank = next.value();
  }
  const auto aggregate = checked::try_multiply(one_bank, banks_);
  if (!aggregate)
    throw std::overflow_error("routed staging bank heap charge overflows");
  return aggregate.value();
}
TransformerRoutedWorkspace
TransformerRoutedWorkspacePlan::allocate_bank(TensorArena &arena,
                                              VulkanRuntime &runtime) const {
  TransformerRoutedWorkspace result;
  result.transfer_output_offset_elements = transfer_output_offset_elements_;
  for (const auto &resource : resources_) {
    auto &destination = result.*resource.destination;
    if (resource.memory == TensorMemoryKind::GpuDeviceLocal) {
      destination =
          arena.allocate(resource.desc, kQuantizedVulkanResidentArenaAlignment,
                         resource.label);
    } else if (resource.memory == TensorMemoryKind::HostPageable) {
      destination = TensorHandle(
          resource.desc,
          TensorStorage::make_host(Place::local_cpu(), resource.memory,
                                   resource.desc.byte_size));
    } else {
      destination =
          TensorHandle(resource.desc,
                       TensorStorage::serving_storage(
                           runtime, resource.memory, resource.desc.byte_size,
                           kRoutedStagingUsage, kRoutedStagingProperties),
                       0, resource.desc.byte_size);
    }
  }
  return result;
}
} // namespace vulformer
#endif
