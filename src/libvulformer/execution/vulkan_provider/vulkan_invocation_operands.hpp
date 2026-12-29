#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/vulkan_activation_storage.hpp"
#include "gemm_backend.hpp"
#include "vulkan_runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace vulformer {

// Record a current invocation's root publication before its GPU consumers.
// This is primary encoding, not a host write or a new resource owner.
void record_vulkan_invocation_roots(
    vk::CommandBuffer command, const VulkanBufferSlice &packet,
    std::span<const std::byte> addresses);

// Immutable operation metadata consumed by the existing retained physical
// owner. The typed provider keeps ordinary semantic validation; this contract
// owns no command, workspace, current range reader or invocation state.
class VulkanInvocationOperation {
public:
  virtual ~VulkanInvocationOperation() = default;
  void validate(std::span<const VulkanBufferSlice> operands) const;
  // Republish model operands after another invocation may have used this bank.
  // Current operands are published by the retained owner before this call.
  virtual void publish_model_arguments(const VulkanBufferSlice &) const {}
  const std::shared_ptr<VulkanRuntime> &runtime() const noexcept {
    return runtime_;
  }
  std::span<const std::size_t> required_bytes() const noexcept {
    return bytes_;
  }
  std::span<const std::size_t> element_bytes() const noexcept {
    return widths_;
  }
  std::span<const std::size_t> output_ports() const noexcept {
    return outputs_;
  }
  std::span<const VulkanBufferSlice> static_inputs() const noexcept {
    return statics_;
  }

protected:
  VulkanInvocationOperation(std::shared_ptr<VulkanRuntime> runtime,
                            std::vector<std::size_t> bytes,
                            std::vector<std::size_t> widths,
                            std::vector<std::size_t> outputs,
                            std::vector<VulkanBufferSlice> statics = {});

private:
  virtual void validate_operands(std::span<const VulkanBufferSlice>) const = 0;
  const std::shared_ptr<VulkanRuntime> runtime_;
  const std::vector<std::size_t> bytes_, widths_, outputs_;
  const std::vector<VulkanBufferSlice> statics_;
};

// Read-only physical binding value, not current semantic range authority.
// Element offsets use the caller's selected scalar width, not a float ABI.
class VulkanOperandDescriptorBinding final {
public:
  VulkanOperandDescriptorBinding(vk::DescriptorBufferInfo info,
                                 VulkanBufferInvocationAddress address)
      : info_(info), address_(address) {}
  const vk::DescriptorBufferInfo &info() const noexcept { return info_; }
  VulkanBufferInvocationAddress address() const noexcept { return address_; }
  std::uint32_t element_offset() const noexcept {
    return address_.second_word();
  }

private:
  vk::DescriptorBufferInfo info_;
  VulkanBufferInvocationAddress address_;
};

// Exact selected-width validation and aligned descriptor lowering are shared
// by operation preparation and current invocation resolution. Runtime/source
// authorization and operation-specific alias rules remain with the caller.
void validate_vulkan_operand_slice(const VulkanBufferSlice &slice,
                                   const Place &place,
                                   std::size_t required_bytes,
                                   std::size_t element_bytes,
                                   const char *message);
VulkanOperandDescriptorBinding vulkan_operand_descriptor_binding(
    const VulkanBufferSlice &slice, std::size_t required_bytes,
    std::size_t element_bytes, const VulkanRuntime &runtime);
VulkanOperandDescriptorBinding
invocation_operand_window(const VulkanBufferSlice &slice, std::size_t bytes,
                          std::size_t element_bytes,
                          const VulkanRuntime &runtime);
// Resolve one selected slice against the sealed physical inventory.
VulkanBufferInvocationAddress fixed_storage_slice_address(
    const VulkanBufferSlice &slice,
    std::span<const vk::DescriptorBufferInfo> bindings,
    std::size_t element_bytes);
std::vector<VulkanBufferSlice>
normalize_invocation_windows(std::span<const VulkanBufferSlice> windows,
                             std::size_t element_bytes,
                             const std::shared_ptr<VulkanRuntime> &runtime);
bool invocation_window_contains(const VulkanBufferSlice &window,
                                const VulkanBufferSlice &operand,
                                std::size_t required_bytes) noexcept;

// A valid new buffer can replace one table slot. Resolution is pure so the
// hot binder can stage both ports before any descriptor/argument mutation.
class InvocationWindowResolution final {
public:
  const VulkanBufferInvocationAddress address;
  const std::optional<VulkanBufferSlice> replacement;
};

InvocationWindowResolution
resolve_invocation_window(std::span<const VulkanBufferSlice> windows,
                          const VulkanBufferSlice &operand,
                          const VulkanOperandDescriptorBinding &binding,
                          std::size_t element_bytes);
void validate_invocation_argument_bank(
    const VulkanBufferSlice &bank,
    const std::shared_ptr<VulkanRuntime> &runtime, std::size_t operands = 2);
// A root is loaded through the sealed table, not bound as a new descriptor;
// its two words need scalar alignment, not descriptor-offset alignment.
void validate_invocation_argument_root(
    const VulkanBufferSlice &root,
    const std::shared_ptr<VulkanRuntime> &runtime);
// The caller has validated and exclusively owns this exact bank until its
// ordinary completion; writing addresses neither grants nor transfers a lease.
void write_invocation_addresses(
    const VulkanBufferSlice &bank,
    std::span<const VulkanBufferInvocationAddress> addresses) noexcept;

// BDA uses the same two-word frame slots as the descriptor/index migration
// ABI. Slice validation and reader ownership remain with the caller.
void write_invocation_device_addresses(
    const VulkanBufferSlice &bank,
    std::span<const VulkanBufferSlice> operands);
void write_invocation_scalar_words(const VulkanBufferSlice &bank,
                                   std::size_t pointer_slots,
                                   std::span<const std::uint32_t> words) noexcept;

// Shared feasibility query for resource plans made before physical operands
// are allocated. Construction applies this same predicate to its final layout.
bool vulkan_invocation_descriptors_fit(const VulkanRuntime &runtime,
                                      std::size_t count) noexcept;

// Immutable current operand declaration; selected layout owns normalized
// physical metadata, while the invocation retains its actual range authority.
class VulkanInvocationOperand final {
public:
  const VulkanBufferSlice slice;
  const std::size_t element_bytes;
  const std::span<const VulkanBufferSlice> windows;
};

// Resolves one actual descriptor inventory and owns physical metadata only.
// Scalar/native compatibility follows reported device limits; semantic range
// readers, command installation and submission stay with the operation owner.
class VulkanInvocationDescriptorLayout final {
public:
  enum class Mode { RecordedOffsets, ScalarBank, WindowTables };
  static void
  validate_request(const VulkanBufferSlice *bank,
                   std::span<const VulkanBufferSlice> input_windows,
                   std::span<const VulkanBufferSlice> output_windows);
  VulkanInvocationDescriptorLayout(
      const std::shared_ptr<VulkanRuntime> &runtime,
      const VulkanBufferSlice &input, const VulkanBufferSlice &output,
      const VulkanBufferSlice &bank, VulkanActivationKernelBinding activation,
      std::span<const VulkanBufferSlice> input_windows,
      std::span<const VulkanBufferSlice> output_windows,
      std::span<const vk::DescriptorBufferInfo> static_infos = {},
      std::span<const VulkanDeviceBuffer> static_buffers = {},
      std::optional<std::array<std::size_t, 2>> recorded_operands =
          std::nullopt);
  VulkanInvocationDescriptorLayout(
      const std::shared_ptr<VulkanRuntime> &runtime,
      std::span<const VulkanInvocationOperand> operands,
      const VulkanBufferSlice &bank,
      std::span<const vk::DescriptorBufferInfo> static_infos = {},
      std::span<const VulkanDeviceBuffer> static_buffers = {},
      std::span<const std::size_t> recorded_operands = {});
  // Scalar consumers may keep their existing binding ordinals and append the
  // bank after the native inventory. Array-table ordering is a separate ABI.
  // Aliases are {native descriptor ordinal, independent operand port}. They
  // share the resolved physical window without introducing another root/word.
  void use_native_scalar_order(
      std::span<const std::size_t> recorded_operands,
      std::span<const std::array<std::size_t, 2>> aliases = {});
  // After startup has sealed the physical table, publish its complete
  // addresses through the same invocation frame instead of window ordinals.
  void use_fixed_storage_addresses(
      std::span<const VulkanInvocationOperand> operands,
      std::span<const vk::DescriptorBufferInfo> fixed_descriptors);
  Mode mode() const noexcept { return mode_; }
  bool uses_windows() const noexcept { return mode_ == Mode::WindowTables; }
  bool reads_argument_bank() const noexcept {
    return mode_ != Mode::RecordedOffsets;
  }
  // Host-published metadata is not a GPU-written operand. Keep its binding
  // identity explicit even when operand windows share the same allocation.
  std::optional<std::size_t> argument_descriptor() const noexcept {
    return argument_descriptor_;
  }
  VulkanBufferInvocationAddress address(std::size_t port) const {
    return addresses_.at(port);
  }
  VulkanBufferInvocationAddress input_address() const noexcept {
    return addresses_[0];
  }
  VulkanBufferInvocationAddress output_address() const noexcept {
    return addresses_[1];
  }
  std::span<const vk::DescriptorBufferInfo> infos() const noexcept {
    return infos_;
  }
  std::span<const std::uint32_t> binding_counts() const noexcept {
    return binding_counts_;
  }
  std::span<const VulkanComputeSpecializationConstant>
  specialization() const noexcept {
    return specialization_;
  }
  // Move physical metadata into the existing prepared operation. These values
  // carry no live TensorStorage/workspace leases and allocate no GPU resources.
  std::vector<VulkanDeviceBuffer> take_retained_buffers() {
    return std::move(retained_);
  }

  std::span<const VulkanBufferInvocationAddress> addresses() const noexcept {
    return addresses_;
  }
  std::vector<std::vector<VulkanBufferSlice>> take_windows() {
    return std::move(windows_);
  }
  std::vector<std::size_t> take_descriptor_ordinals() {
    return std::move(descriptors_);
  }

private:
  Mode mode_ = Mode::RecordedOffsets;
  std::optional<std::size_t> argument_descriptor_;
  std::vector<VulkanBufferInvocationAddress> addresses_;
  std::vector<std::size_t> descriptors_;
  std::vector<std::vector<VulkanBufferSlice>> windows_;
  std::vector<VulkanDeviceBuffer> retained_;
  std::vector<vk::DescriptorBufferInfo> infos_;
  std::vector<std::uint32_t> binding_counts_;
  std::vector<VulkanComputeSpecializationConstant> specialization_;
};

} // namespace vulformer

#endif
