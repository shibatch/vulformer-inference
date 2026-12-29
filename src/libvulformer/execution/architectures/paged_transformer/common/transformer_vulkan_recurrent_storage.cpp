#include "transformer_vulkan_recurrent_storage.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"
#include "model_utils.hpp"
#include "tensor_slice_lowering.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace vulformer {
namespace {

void complete_recurrent_copies(
    std::span<const TransformerRecurrentState::DeviceCopy> copies) {
  struct DeviceBatch {
    std::shared_ptr<VulkanRuntime> runtime;
    std::vector<SingleGpuFloat32DeviceCopy> copies;
  };
  std::vector<DeviceBatch> batches;
  for (const auto &copy : copies) {
    auto source = tensor_handle_to_vulkan_buffer_range(copy.source);
    auto destination = tensor_handle_to_vulkan_buffer_range(copy.destination);
    const auto runtime = destination.buffer.runtime();
    const auto found = std::ranges::find(batches, runtime, &DeviceBatch::runtime);
    auto &batch = found == batches.end()
        ? batches.emplace_back(DeviceBatch{runtime, {}}) : *found;
    batch.copies.push_back({std::move(source), std::move(destination)});
  }
  std::vector<PreparedSingleGpuFloat32CopyBatch> prepared;
  prepared.reserve(batches.size());
  for (const auto &batch : batches)
    prepared.push_back(prepare_single_gpu_float32_copy_batch(batch.copies));
  for (auto &copy : prepared)
    copy.submit();
  for (auto &copy : prepared)
    CpuAsyncExecutionRuntime::blocking_wait_current(
        [] { return false; }, [&] { copy.complete(); });
}

} // namespace

std::uint64_t TransformerVulkanRecurrentStorage::Plan::allocation_bytes_on_heap(
    std::uint32_t heap) const {
  std::uint64_t result = 0;
  for (const auto &allocation : allocations)
    if (allocation.heap_index == heap) {
      const auto next = checked::try_add(result, allocation.bytes);
      if (!next)
        throw std::overflow_error("recurrent history heap charge overflows");
      result = next.value();
    }
  return result;
}

TransformerVulkanRecurrentStorage::Plan
TransformerVulkanRecurrentStorage::plan(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const TransformerExecutionConfig &config,
    std::span<const std::size_t> logical_layers, std::size_t state_capacity,
    const Qwen4MoeModelPackage *qwen4, std::size_t token_capacity,
    std::size_t verification_rows) {
  if (!runtime)
    throw std::invalid_argument("recurrent GPU storage requires a runtime");
  Plan result;
  result.runtime = runtime;
  if (logical_layers.empty())
    return result;
  result.logical_layers.assign(logical_layers.begin(), logical_layers.end());
  result.layout = std::make_shared<const TransformerRecurrentState::ArenaLayout>(
      TransformerRecurrentState::plan_arena(
          config, logical_layers, qwen4, token_capacity, verification_rows));
  result.bytes_per_state = result.layout->bytes;
  return resize(result, state_capacity);
}

TransformerVulkanRecurrentStorage::Plan
TransformerVulkanRecurrentStorage::resize(const Plan &selected,
                                         std::size_t state_capacity) {
  Plan result;
  result.runtime = selected.runtime;
  result.logical_layers = selected.logical_layers;
  result.layout = selected.layout;
  result.bytes_per_state = selected.bytes_per_state;
  const auto &runtime = result.runtime;
  if (!runtime)
    throw std::invalid_argument("recurrent GPU storage requires a runtime");
  if (result.logical_layers.empty())
    return result;
  if (!state_capacity || !result.bytes_per_state)
    throw std::invalid_argument("selected recurrent GPU storage has zero capacity");
  result.state_capacity = state_capacity;
  (void)checked_mul(state_capacity, result.bytes_per_state);
  // A single history must remain in one physical backing. Group as many as
  // the selected buffer limit permits, without reserving a buffer per state.
  const auto maximum_states = checked::try_narrow<std::size_t>(
      std::min<std::uint64_t>(state_capacity,
          runtime->capability_snapshot().model_resident_buffer_limit() /
              result.bytes_per_state));
  if (!maximum_states || !maximum_states.value())
    throw std::length_error(
        "one recurrent GPU history requires " +
        std::to_string(result.bytes_per_state) +
        " bytes, exceeding the buffer size limit " +
        std::to_string(runtime->capability_snapshot().model_resident_buffer_limit()) +
        " on '" + std::string(runtime->physical_device_name()) + "'");
  constexpr auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                         vk::BufferUsageFlagBits::eTransferSrc |
                         vk::BufferUsageFlagBits::eTransferDst;
  constexpr auto memory = vk::MemoryPropertyFlagBits::eDeviceLocal;
  for (auto remaining = state_capacity; remaining;) {
    const auto count = std::min(remaining, maximum_states.value());
    const auto bytes = checked_mul(count, result.bytes_per_state);
    result.backings.push_back({bytes, usage, memory});
    result.allocations.push_back(
        runtime->buffer_allocation_requirement(bytes, usage, memory));
    remaining -= count;
  }
  return result;
}

std::shared_ptr<TransformerVulkanRecurrentStorage>
TransformerVulkanRecurrentStorage::create(
    std::shared_ptr<VulkanRuntime> runtime,
    const TransformerExecutionConfig &config,
    std::span<const std::size_t> logical_layers, std::size_t state_capacity) {
  return create(plan(runtime, config, logical_layers, state_capacity));
}

std::shared_ptr<TransformerVulkanRecurrentStorage>
TransformerVulkanRecurrentStorage::create(Plan selected) {
  if (!selected.runtime)
    throw std::invalid_argument("recurrent storage plan has no runtime");
  auto runtime = selected.runtime;
  auto pool = selected.backings.empty()
      ? std::shared_ptr<VulkanInitializedBufferPool>{}
      : VulkanInitializedBufferPool::create(runtime, selected.backings);
  return std::shared_ptr<TransformerVulkanRecurrentStorage>(
      new TransformerVulkanRecurrentStorage(std::move(runtime),
                                            std::move(selected), std::move(pool)));
}

std::shared_ptr<TransformerVulkanRecurrentStorage>
TransformerVulkanRecurrentStorage::create_from_ranges(
    Plan selected,
    std::span<const VulkanInitializedBufferPool::RetainedBackingSpec> ranges) {
  if (!selected.runtime || ranges.size() != selected.backings.size())
    throw std::invalid_argument("recurrent storage grants differ from their plan");
  for (std::size_t index = 0; index < ranges.size(); ++index) {
    const auto &range = ranges[index];
    const auto &backing = selected.backings[index];
    if (range.size != backing.size || range.offset % alignof(float) ||
        (range.buffer.usage() & backing.usage) != backing.usage ||
        (range.buffer.memory_properties() & backing.properties) != backing.properties)
      throw std::invalid_argument("recurrent storage range has incompatible geometry");
  }
  auto runtime = selected.runtime;
  auto pool = ranges.empty()
      ? std::shared_ptr<VulkanInitializedBufferPool>{}
      : VulkanInitializedBufferPool::create_from_ranges(runtime, ranges);
  return std::shared_ptr<TransformerVulkanRecurrentStorage>(
      new TransformerVulkanRecurrentStorage(std::move(runtime),
                                            std::move(selected), std::move(pool)));
}

TransformerVulkanRecurrentStorage::TransformerVulkanRecurrentStorage(
    std::shared_ptr<VulkanRuntime> runtime, Plan plan,
    std::shared_ptr<VulkanInitializedBufferPool> pool)
    : runtime_(std::move(runtime)), plan_(std::move(plan)), pool_(std::move(pool)) {}

bool TransformerVulkanRecurrentStorage::has_available_state() const {
  return pool_ && pool_->snapshot().free_bytes >= plan_.bytes_per_state;
}

std::optional<TransformerRecurrentState::Arena>
TransformerVulkanRecurrentStorage::try_acquire() {
  if (!pool_)
    return {};
  // O(backings * free intervals) in the existing pool's short metadata locks;
  // tensor binding/vector construction runs after those locks are released.
  for (std::size_t backing = 0; backing < plan_.backings.size(); ++backing)
    if (auto lease = pool_->try_acquire(backing, plan_.bytes_per_state,
                                       alignof(float)))
      return TransformerRecurrentState::Arena{
          plan_.layout,
          TensorStorage::make_vulkan(runtime_->place(),
                                     TensorMemoryKind::GpuDeviceLocal,
                                     std::move(*lease)),
          complete_recurrent_copies};
  return {};
}

TransformerVulkanRecurrentInventory::TransformerVulkanRecurrentInventory(Storage initial)
    : initial_(std::move(initial)) {}

// Probe at most one pool per published storage. Capacity can change before admission.
bool TransformerVulkanRecurrentInventory::has_available_state() const {
  if (initial_->has_available_state())
    return true;
  const auto added = added_.load(std::memory_order_acquire);
  return added && std::ranges::any_of(*added, [](const auto &storage) {
    return storage->has_available_state();
  });
}

// Retain the snapshot across all pool attempts. Each pool grants its own lease.
std::optional<TransformerRecurrentState::Arena>
TransformerVulkanRecurrentInventory::try_acquire() const {
  if (auto arena = initial_->try_acquire())
    return arena;
  if (const auto added = added_.load(std::memory_order_acquire))
    for (const auto &storage : *added)
      if (auto arena = storage->try_acquire())
        return arena;
  return {};
}

// Copy O(added arenas) shared owners before the no-throw publication phase.
TransformerVulkanRecurrentInventory::Snapshot
TransformerVulkanRecurrentInventory::prepare_growth(Storage storage) const {
  const auto current = added_.load(std::memory_order_acquire);
  auto next = std::make_shared<std::vector<Storage>>();
  next->reserve(current ? current->size() + 1 : 1);
  if (current)
    next->insert(next->end(), current->begin(), current->end());
  next->push_back(std::move(storage));
  return next;
}

void TransformerVulkanRecurrentInventory::publish_growth(Snapshot next) noexcept {
  added_.store(std::move(next), std::memory_order_release);
}

} // namespace vulformer
#endif
