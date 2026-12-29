#include "execution/vulkan_provider/vulkan_invocation_operands.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/process_fatal.hpp"

#include "core/checked/checked.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace vulformer {

// Publish invocation addresses in queue order. The existing primary owner
// retains the destination and orders its consumers; this helper owns no data.
void record_vulkan_invocation_roots(
    vk::CommandBuffer command, const VulkanBufferSlice &packet,
    std::span<const std::byte> addresses) {
  const auto bytes = addresses.size_bytes();
  if (bytes != packet.size_bytes || !bytes || bytes % 4 ||
      packet.offset_bytes % 4)
    throw std::logic_error("invalid invocation root publication packet");
  // Prior compute readers finish before this packet is replaced;
  // subsequent secondaries see this invocation's own bank pointers.
  const vk::MemoryBarrier before(vk::AccessFlagBits::eShaderRead,
                                 vk::AccessFlagBits::eTransferWrite);
  command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                          vk::PipelineStageFlagBits::eTransfer, {}, before, {},
                          {});
  const auto *source =
      reinterpret_cast<const std::uint8_t *>(addresses.data());
  for (std::size_t offset = 0; offset < bytes;
       offset += std::min<std::size_t>(65536, bytes - offset)) {
    const auto chunk = std::min<std::size_t>(65536, bytes - offset);
    command.updateBuffer(packet.buffer.buffer(),
                         packet.offset_bytes + offset, chunk,
                         source + offset);
  }
  const vk::MemoryBarrier after(vk::AccessFlagBits::eTransferWrite,
                                vk::AccessFlagBits::eShaderRead);
  command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                          vk::PipelineStageFlagBits::eComputeShader, {}, after,
                          {}, {});
}

VulkanInvocationOperation::VulkanInvocationOperation(
    std::shared_ptr<VulkanRuntime> runtime, std::vector<std::size_t> bytes,
    std::vector<std::size_t> widths, std::vector<std::size_t> outputs,
    std::vector<VulkanBufferSlice> statics)
    : runtime_(std::move(runtime)), bytes_(std::move(bytes)),
      widths_(std::move(widths)), outputs_(std::move(outputs)),
      statics_(std::move(statics)) {
  if (!runtime_ || bytes_.empty() || bytes_.size() != widths_.size() ||
      std::any_of(bytes_.begin(), bytes_.end(),
                  [](auto value) { return !value; }) ||
      std::any_of(widths_.begin(), widths_.end(),
                  [](auto value) { return value != 2 && value != 4; }))
    throw std::logic_error("invalid immutable Vulkan invocation geometry");
  for (std::size_t i = 0; i < outputs_.size(); ++i)
    if (outputs_[i] >= bytes_.size() ||
        std::find(outputs_.begin(), outputs_.begin() + i, outputs_[i]) !=
            outputs_.begin() + i)
      throw std::logic_error(
          "invalid immutable Vulkan invocation output roles");
}

void VulkanInvocationOperation::validate(
    std::span<const VulkanBufferSlice> operands) const {
  if (operands.size() != bytes_.size())
    throw std::invalid_argument(
        "Float32 invocation operand count differs from operation");
  validate_operands(operands);
  // Cold raw preparation also validates these physical facts. Rebinding must
  // keep them when a typed validator only owns geometry and alias policy.
  for (std::size_t i = 0; i < operands.size(); ++i) {
    auto current = operands[i];
    if (current.size_bytes < bytes_[i] || current.buffer.runtime() != runtime_)
      throw std::invalid_argument("Vulkan invocation operand range or runtime "
                                  "differs from its operation");
    current.size_bytes = bytes_[i];
    validate_vulkan_operand_slice(current, runtime_->place(), bytes_[i],
                                  widths_[i],
                                  "invalid Vulkan invocation operand range");
  }
}
namespace {

// Keep shader-width rejection in its existing exception category.
std::uint32_t to_u32_offset(std::size_t value, const char *message) {
  const auto result = checked::try_narrow<std::uint32_t>(value);
  if (!result)
    throw std::invalid_argument(message);
  return result.value();
}
// Descriptor table lengths must remain nonzero as well as representable.
std::uint32_t to_u32(std::size_t value, const char *message) {
  if (!value)
    throw std::invalid_argument(message);
  return to_u32_offset(value, message);
}
// Translate canonical checked addition without changing range diagnostics.
std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *message) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}
// Translate canonical checked multiplication for the selected bank extent.
std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *message) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

} // namespace

// Validate the exact selected-width slice before descriptor or bank mutation.
void validate_vulkan_operand_slice(const VulkanBufferSlice &slice,
                                   const Place &place,
                                   std::size_t required_bytes,
                                   std::size_t element_bytes,
                                   const char *message) {
  if ((element_bytes != 2 && element_bytes != sizeof(float)) ||
      !slice.buffer.is_valid() || slice.place != place ||
      slice.buffer.place() != place ||
      !(slice.buffer.usage() & vk::BufferUsageFlagBits::eStorageBuffer) ||
      slice.offset_bytes % element_bytes != 0 ||
      slice.size_bytes != required_bytes ||
      slice.offset_bytes > slice.buffer.size() ||
      required_bytes > slice.buffer.size() - slice.offset_bytes)
    throw std::invalid_argument(message);
}

// Lower to one aligned storage descriptor plus an element-relative index.
VulkanOperandDescriptorBinding vulkan_operand_descriptor_binding(
    const VulkanBufferSlice &slice, std::size_t required_bytes,
    std::size_t element_bytes, const VulkanRuntime &runtime) {
  if (element_bytes != 2 && element_bytes != sizeof(float))
    throw std::invalid_argument("invalid activation descriptor element size");
  const auto alignment = std::max<std::size_t>(
      1, runtime.capability_snapshot().min_storage_buffer_offset_alignment);
  const auto descriptor_offset =
      slice.offset_bytes - slice.offset_bytes % alignment;
  const auto relative_offset = slice.offset_bytes - descriptor_offset;
  const auto range = checked::try_add(relative_offset, required_bytes);
  if (!range ||
      range.value() > runtime.capability_snapshot().single_storage_buffer_limit() ||
      descriptor_offset > slice.buffer.size() ||
      range.value() > slice.buffer.size() - descriptor_offset ||
      relative_offset % element_bytes != 0 ||
      relative_offset / element_bytes >
          std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("activation descriptor range exceeds device");
  return {{slice.buffer.buffer(), descriptor_offset, range.value()},
          {0, static_cast<std::uint32_t>(relative_offset / element_bytes)}};
}

// A legal descriptor window covers current offsets without turning them into
// recorded push constants. A new uncovered VkBuffer still needs a settled
// descriptor update and re-record; this function does not hide that boundary.
VulkanOperandDescriptorBinding
invocation_operand_window(const VulkanBufferSlice &slice, std::size_t bytes,
                          std::size_t element_bytes,
                          const VulkanRuntime &runtime) {
  const auto binding =
      vulkan_operand_descriptor_binding(slice, bytes, element_bytes, runtime);
  auto info = binding.info();
  auto offset = binding.element_offset();
  if (slice.offset_bytes / element_bytes <=
          std::numeric_limits<std::uint32_t>::max() &&
      slice.offset_bytes <=
          runtime.capability_snapshot().single_storage_buffer_limit() &&
      bytes <= runtime.capability_snapshot().single_storage_buffer_limit() -
                   slice.offset_bytes) {
    info.offset = 0;
    offset = to_u32_offset(slice.offset_bytes / element_bytes,
                           "invocation offset exceeds uint32");
  }
  info.range = std::min<vk::DeviceSize>(
      slice.buffer.size() - info.offset,
      runtime.capability_snapshot().single_storage_buffer_limit());
  return {info, {0, offset}};
}
VulkanBufferInvocationAddress fixed_storage_slice_address(
    const VulkanBufferSlice &slice,
    std::span<const vk::DescriptorBufferInfo> bindings,
    std::size_t element_bytes) {
  if (!element_bytes || slice.offset_bytes % element_bytes)
    throw std::invalid_argument("fixed storage slice is unaligned");
  const auto address = slice.buffer.invocation_address_for_slice(
      slice.offset_bytes, slice.size_bytes, element_bytes);
  if (address.first_word() >= bindings.size())
    throw std::invalid_argument("fixed storage slice is not enrolled");
  const auto &binding = bindings[address.first_word()];
  if (binding.buffer != slice.buffer.buffer() ||
      slice.offset_bytes < binding.offset ||
      slice.offset_bytes - binding.offset > binding.range ||
      slice.size_bytes >
          binding.range - (slice.offset_bytes - binding.offset))
    throw std::invalid_argument(
        "fixed storage slice binding changed: index=" +
        std::to_string(address.first_word()) +
        " same_buffer=" +
        std::to_string(binding.buffer == slice.buffer.buffer()) +
        " binding_offset=" + std::to_string(binding.offset) +
        " offset=" + std::to_string(slice.offset_bytes) +
        " bytes=" + std::to_string(slice.size_bytes) +
        " range=" + std::to_string(binding.range));
  return address;
}
// Tables retain physical buffers, while the bound invocation retains the
// current pool-range owners. Cached command metadata must not acquire another
// workspace lease for each table entry.
std::vector<VulkanBufferSlice>
normalize_invocation_windows(std::span<const VulkanBufferSlice> windows,
                             std::size_t element_bytes,
                             const std::shared_ptr<VulkanRuntime> &runtime) {
  std::vector<VulkanBufferSlice> normalized;
  normalized.reserve(windows.size());
  for (const auto &window : windows) {
    validate_vulkan_operand_slice(window, runtime->place(), window.size_bytes,
                                  element_bytes,
                                  "invalid invocation descriptor window");
    if (!window.size_bytes || window.buffer.runtime() != runtime)
      throw std::invalid_argument("invalid invocation descriptor window");
    const auto binding = vulkan_operand_descriptor_binding(
        window, window.size_bytes, element_bytes, *runtime);
    if (std::any_of(normalized.begin(), normalized.end(), [&](const auto &old) {
          return old.buffer.storage_identity() ==
                     window.buffer.storage_identity() &&
                 old.offset_bytes == binding.info().offset &&
                 old.size_bytes == binding.info().range;
        }))
      continue;
    normalized.push_back({runtime->place(), window.buffer,
                          static_cast<std::size_t>(binding.info().offset),
                          static_cast<std::size_t>(binding.info().range)});
  }
  return normalized;
}

// Physical window containment is shared by lookup and scalar descriptor reuse;
// current semantic authorization is validated by the caller, independently.
bool invocation_window_contains(const VulkanBufferSlice &window,
                                const VulkanBufferSlice &operand,
                                std::size_t required_bytes) noexcept {
  if (window.buffer.storage_identity() != operand.buffer.storage_identity() ||
      operand.offset_bytes < window.offset_bytes)
    return false;
  const auto relative = operand.offset_bytes - window.offset_bytes;
  return relative <= window.size_bytes &&
         required_bytes <= window.size_bytes - relative;
}

namespace {

// Pure table search shares the same physical containment rule as replay.
std::optional<VulkanBufferInvocationAddress>
find_invocation_window_address(std::span<const VulkanBufferSlice> windows,
                               const VulkanBufferSlice &operand,
                               std::size_t element_bytes) {
  for (std::size_t index = 0; index < windows.size(); ++index) {
    const auto &window = windows[index];
    if (!invocation_window_contains(window, operand, operand.size_bytes))
      continue;
    const auto relative = operand.offset_bytes - window.offset_bytes;
    return VulkanOperandDescriptorBinding(
               {window.buffer.buffer(), window.offset_bytes,
                window.size_bytes},
               {to_u32_offset(index,
                              "invocation descriptor index exceeds uint32"),
                to_u32_offset(relative / element_bytes,
                              "invocation offset exceeds uint32")})
        .address();
  }
  return std::nullopt;
}

} // namespace

InvocationWindowResolution
resolve_invocation_window(std::span<const VulkanBufferSlice> windows,
                          const VulkanBufferSlice &operand,
                          const VulkanOperandDescriptorBinding &binding,
                          std::size_t element_bytes) {
  if (const auto address =
          find_invocation_window_address(windows, operand, element_bytes))
    return {*address, std::nullopt};
  if (windows.empty())
    throw std::logic_error("invocation table has no replacement slot");
  return {binding.address(),
          VulkanBufferSlice{operand.place, operand.buffer,
                            static_cast<std::size_t>(binding.info().offset),
                            static_cast<std::size_t>(binding.info().range)}};
}

// Publish only into a validated, exclusively owned coherent frame. Preparation
// completes these writes before the covering queue submission, whose implicit
// host-to-device domain operation makes them visible; never mutate the frame
// while an earlier GPU invocation still owns its reader.
void write_invocation_addresses(
    const VulkanBufferSlice &bank,
    std::span<const VulkanBufferInvocationAddress> addresses) noexcept {
  static_assert(sizeof(VulkanBufferInvocationAddress) == 2 * sizeof(std::uint32_t));
  static_assert(std::is_trivially_copyable_v<VulkanBufferInvocationAddress>);
  auto *destination = bank.buffer.persistent_mapped_data() + bank.offset_bytes;
  std::memcpy(destination, addresses.data(), addresses.size_bytes());
}

void write_invocation_device_addresses(
    const VulkanBufferSlice &bank,
    std::span<const VulkanBufferSlice> operands) {
  static_assert(sizeof(vk::DeviceAddress) == 2 * sizeof(std::uint32_t));
  auto *destination = bank.buffer.persistent_mapped_data() + bank.offset_bytes;
  for (const auto &operand : operands) {
    const auto address = operand.buffer.device_address() + operand.offset_bytes;
    std::memcpy(destination, &address, sizeof(address));
    destination += sizeof(address);
  }
}

void write_invocation_scalar_words(const VulkanBufferSlice &bank,
                                   std::size_t pointer_slots,
                                   std::span<const std::uint32_t> words) noexcept {
  if (pointer_slots > bank.size_bytes / sizeof(vk::DeviceAddress))
    process_fatal_invariant("invocation scalar words exceed validated frame");
  const auto offset = pointer_slots * sizeof(vk::DeviceAddress);
  if (words.size_bytes() > bank.size_bytes - offset)
    process_fatal_invariant("invocation scalar words exceed validated frame");
  std::memcpy(bank.buffer.persistent_mapped_data() + bank.offset_bytes + offset,
              words.data(), words.size_bytes());
}

namespace {
// Both frames and indirect roots are exclusively owned coherent host writes.
// Only a descriptor-bound frame additionally needs descriptor alignment.
void validate_coherent_invocation_storage(
    const VulkanBufferSlice &bank,
    const std::shared_ptr<VulkanRuntime> &runtime, std::size_t required) {
  validate_vulkan_operand_slice(bank, runtime->place(), bank.size_bytes,
                                sizeof(std::uint32_t),
                                "invalid Float32 invocation argument bank");
  if (bank.size_bytes < required ||
      bank.size_bytes > runtime->capability_snapshot().single_storage_buffer_limit())
    throw std::invalid_argument("invalid Float32 invocation argument bank");
  if (bank.buffer.runtime() != runtime ||
      !bank.buffer.persistent_mapped_data() ||
      !(bank.buffer.memory_properties() &
        vk::MemoryPropertyFlagBits::eHostCoherent))
    throw std::invalid_argument("invalid Float32 invocation argument bank");
}
} // namespace

// Bank bytes and alignment follow actual port count and runtime limits.
void validate_invocation_argument_bank(
    const VulkanBufferSlice &bank,
    const std::shared_ptr<VulkanRuntime> &runtime, std::size_t operands) {
  validate_coherent_invocation_storage(
      bank, runtime,
      checked_multiply(operands, sizeof(VulkanBufferInvocationAddress),
                       "invocation argument size overflows"));
  if (bank.offset_bytes %
          std::max<std::size_t>(1, runtime->capability_snapshot()
                                       .min_storage_buffer_offset_alignment) !=
      0)
    throw std::invalid_argument("invalid Float32 invocation argument bank");
}

void validate_invocation_argument_root(
    const VulkanBufferSlice &root,
    const std::shared_ptr<VulkanRuntime> &runtime) {
  validate_coherent_invocation_storage(root, runtime,
                                       sizeof(VulkanBufferInvocationAddress));
}

// An optional two-port table inventory must cover both operand roles.
void VulkanInvocationDescriptorLayout::validate_request(
    const VulkanBufferSlice *bank,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows) {
  if ((!bank && (!input_windows.empty() || !output_windows.empty())) ||
      input_windows.empty() != output_windows.empty())
    throw std::invalid_argument(
        "invocation descriptor windows require a bank and both port tables");
}

VulkanInvocationDescriptorLayout::VulkanInvocationDescriptorLayout(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const VulkanBufferSlice &input, const VulkanBufferSlice &output,
    const VulkanBufferSlice &bank, VulkanActivationKernelBinding activation,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows,
    std::span<const vk::DescriptorBufferInfo> static_infos,
    std::span<const VulkanDeviceBuffer> static_buffers,
    std::optional<std::array<std::size_t, 2>> recorded_operands)
    : VulkanInvocationDescriptorLayout(
          runtime,
          std::array{
              VulkanInvocationOperand{input, activation.input_element_bytes,
                                      input_windows},
              VulkanInvocationOperand{output, activation.output_element_bytes,
                                      output_windows}},
          bank, static_infos, static_buffers,
          recorded_operands ? std::span<const std::size_t>(*recorded_operands)
                            : std::span<const std::size_t>{}) {}

bool vulkan_invocation_descriptors_fit(const VulkanRuntime &runtime,
                                      std::size_t count) noexcept {
  const auto &capability = runtime.capability_snapshot();
  return capability.storage_buffer_descriptor_count_fits(count);
}

// Resolve all physical windows, device limits, specialization and original
// descriptor ordinals from this single inventory before any GPU allocation.
VulkanInvocationDescriptorLayout::VulkanInvocationDescriptorLayout(
    const std::shared_ptr<VulkanRuntime> &runtime,
    std::span<const VulkanInvocationOperand> operands,
    const VulkanBufferSlice &bank,
    std::span<const vk::DescriptorBufferInfo> static_infos,
    std::span<const VulkanDeviceBuffer> static_buffers,
    std::span<const std::size_t> recorded_operands) {
  const auto count = operands.size();
  if (count < 2 || static_infos.size() != static_buffers.size() ||
      (!recorded_operands.empty() && recorded_operands.size() != count))
    throw std::logic_error("invocation descriptor inventory is invalid");
  validate_invocation_argument_bank(bank, runtime, count);
  const auto &capability = runtime->capability_snapshot();
  const auto fits = [&](std::size_t descriptors) {
    return vulkan_invocation_descriptors_fit(*runtime, descriptors);
  };
  const auto native_count = checked_add(
      count, static_infos.size(), "invocation descriptor count overflows");
  const auto bank_count = checked_add(native_count, std::size_t{1},
                                      "invocation descriptor count overflows");
  std::size_t table_count = static_infos.size() + 1;
  std::vector<VulkanOperandDescriptorBinding> bindings;
  bindings.reserve(count);
  addresses_.reserve(count);
  windows_.reserve(count);
  descriptors_.reserve(count);
  retained_.reserve(bank_count);
  const bool supplied_tables = !operands.front().windows.empty();
  for (std::size_t i = 0; i < count; ++i) {
    const auto &operand = operands[i];
    if (supplied_tables == operand.windows.empty())
      throw std::invalid_argument(
          "invocation descriptor windows require all operand tables");
    const auto binding =
        invocation_operand_window(operand.slice, operand.slice.size_bytes,
                                  operand.element_bytes, *runtime);
    bindings.push_back(binding);
    addresses_.push_back(binding.address());
    windows_.push_back(normalize_invocation_windows(
        operand.windows, operand.element_bytes, runtime));
    table_count = checked_add(table_count, windows_.back().size(),
                              "invocation table count overflows");
    descriptors_.push_back(i);
    retained_.push_back(operand.slice.buffer);
  }
  retained_.push_back(bank.buffer);
  if (supplied_tables && capability.storage_buffer_array_dynamic_indexing &&
      fits(table_count))
    mode_ = Mode::WindowTables;
  else if (fits(bank_count))
    mode_ = Mode::ScalarBank;
  else if (!fits(native_count))
    throw std::invalid_argument(
        "invocation descriptors exceed selected device limits");
  infos_.reserve(uses_windows()          ? table_count
                 : reads_argument_bank() ? bank_count
                                         : native_count);
  if (uses_windows()) {
    binding_counts_.reserve(bank_count);
    specialization_.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      auto &windows = windows_[i];
      const auto resolution = resolve_invocation_window(
          windows, operands[i].slice, bindings[i], operands[i].element_bytes);
      addresses_[i] = resolution.address;
      if (resolution.replacement)
        windows.front() = *resolution.replacement;
      descriptors_[i] = infos_.size();
      binding_counts_.push_back(
          to_u32(windows.size(), "invocation window count"));
      specialization_.emplace_back(
          to_u32_offset(i, "invocation specialization index"),
          binding_counts_.back());
      for (const auto &window : windows) {
        infos_.emplace_back(window.buffer.buffer(), window.offset_bytes,
                            window.size_bytes);
        retained_.push_back(window.buffer);
      }
    }
    binding_counts_.push_back(1);
  } else {
    for (auto &windows : windows_)
      windows.clear();
    if (reads_argument_bank()) {
      for (const auto &binding : bindings)
        infos_.push_back(binding.info());
    } else {
      infos_.resize(native_count);
      std::vector<bool> used(native_count);
      for (std::size_t i = 0; i < count; ++i) {
        const auto ordinal = recorded_operands.empty() ? static_infos.size() + i
                                                       : recorded_operands[i];
        if (ordinal >= native_count || used[ordinal])
          throw std::logic_error("invocation native descriptor ABI is invalid");
        used[ordinal] = true;
        descriptors_[i] = ordinal;
        infos_[ordinal] = bindings[i].info();
      }
      std::size_t fixed = 0;
      for (std::size_t i = 0; i < native_count; ++i)
        if (!used[i])
          infos_[i] = static_infos[fixed++];
    }
  }
  if (reads_argument_bank()) {
    argument_descriptor_ = infos_.size();
    infos_.emplace_back(bank.buffer.buffer(), bank.offset_bytes,
                        bank.size_bytes);
    infos_.insert(infos_.end(), static_infos.begin(), static_infos.end());
    if (uses_windows())
      binding_counts_.insert(binding_counts_.end(), static_infos.size(), 1);
  }
  retained_.insert(retained_.end(), static_buffers.begin(),
                   static_buffers.end());
}

void VulkanInvocationDescriptorLayout::use_fixed_storage_addresses(
    std::span<const VulkanInvocationOperand> operands,
    std::span<const vk::DescriptorBufferInfo> fixed_descriptors) {
  if (!reads_argument_bank() || fixed_descriptors.empty() ||
      operands.size() != addresses_.size())
    throw std::logic_error("fixed invocation address inventory is invalid");
  for (std::size_t i = 0; i < operands.size(); ++i)
    addresses_[i] = fixed_storage_slice_address(
        operands[i].slice, fixed_descriptors, operands[i].element_bytes);
}

// Preserve native shader bindings when adding only a bank descriptor. This
// permutes metadata, not live descriptor sets or current semantic ownership.
void VulkanInvocationDescriptorLayout::use_native_scalar_order(
    std::span<const std::size_t> recorded_operands,
    std::span<const std::array<std::size_t, 2>> aliases) {
  if (recorded_operands.size() != addresses_.size() || uses_windows())
    throw std::logic_error(
        "native scalar invocation descriptor ABI is invalid");
  if (!reads_argument_bank())
    return;
  const auto count = addresses_.size();
  const auto native_count = infos_.size() - 1;
  std::vector<vk::DescriptorBufferInfo> reordered(infos_.size());
  std::vector<bool> used(native_count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto ordinal = recorded_operands[i];
    if (ordinal >= native_count || used[ordinal])
      throw std::logic_error(
          "native scalar invocation descriptor ABI is invalid");
    used[ordinal] = true;
    reordered[ordinal] = infos_[i];
  }
  std::size_t fixed = count + 1;
  for (std::size_t i = 0; i < native_count; ++i)
    if (!used[i])
      reordered[i] = infos_[fixed++];
  for (const auto &alias : aliases) {
    if (alias[0] >= native_count || alias[1] >= count || used[alias[0]])
      throw std::logic_error("native invocation descriptor alias is invalid");
    used[alias[0]] = true;
    reordered[alias[0]] = reordered[recorded_operands[alias[1]]];
  }
  reordered[native_count] = infos_[count];
  argument_descriptor_ = native_count;
  infos_ = std::move(reordered);
  descriptors_.assign(recorded_operands.begin(), recorded_operands.end());
}

} // namespace vulformer

#endif
