#ifdef VULFORMER_ENABLE_VULKAN

#include "vulkan_transfer_task_nodes.hpp"
#include "tensor_slice_lowering.hpp"
#include <stdexcept>
#include <utility>

namespace vulformer {

// --- HostToVulkanBufferTaskNode ---

HostToVulkanBufferTaskNode::HostToVulkanBufferTaskNode(
    const void* host_src,
    std::size_t byte_size,
    VulkanDeviceBuffer dst,
    std::size_t dst_offset,
    std::string label
) : host_src_(host_src),
    byte_size_(byte_size),
    dst_(std::move(dst)),
    dst_offset_(dst_offset),
    label_(std::move(label)) {

    if (!host_src_) {
        throw std::runtime_error("HostToVulkanBufferTaskNode: host_src is null");
    }
    if (byte_size_ == 0) {
        throw std::runtime_error("HostToVulkanBufferTaskNode: byte_size must be > 0");
    }
    if (!dst_.is_valid()) {
        throw std::runtime_error("HostToVulkanBufferTaskNode: dst buffer is invalid");
    }
    if (dst_offset_ > (std::size_t)dst_.size() || byte_size_ > (std::size_t)dst_.size() - dst_offset_) {
        throw std::runtime_error("HostToVulkanBufferTaskNode: offset + size exceeds GPU buffer size");
    }
}

void HostToVulkanBufferTaskNode::run(TaskExecutionContext&) {
    dst_.upload(host_src_, byte_size_, dst_offset_);
}

std::string_view HostToVulkanBufferTaskNode::debug_name() const {
    if (label_.empty()) {
        return "HostToVulkanBuffer";
    }
    return label_;
}

void HostToVulkanBufferTaskNode::set_pins(TensorHandle src_pin, TensorHandle dst_pin) {
    src_pin_ = std::move(src_pin);
    dst_pin_ = std::move(dst_pin);
}

// --- VulkanBufferToHostTaskNode ---

VulkanBufferToHostTaskNode::VulkanBufferToHostTaskNode(
    VulkanDeviceBuffer src,
    void* host_dst,
    std::size_t byte_size,
    std::size_t src_offset,
    std::string label
) : src_(std::move(src)),
    host_dst_(host_dst),
    byte_size_(byte_size),
    src_offset_(src_offset),
    label_(std::move(label)) {

    if (!src_.is_valid()) {
        throw std::runtime_error("VulkanBufferToHostTaskNode: src buffer is invalid");
    }
    if (!host_dst_) {
        throw std::runtime_error("VulkanBufferToHostTaskNode: host_dst is null");
    }
    if (byte_size_ == 0) {
        throw std::runtime_error("VulkanBufferToHostTaskNode: byte_size must be > 0");
    }
    if (src_offset_ > (std::size_t)src_.size() || byte_size_ > (std::size_t)src_.size() - src_offset_) {
        throw std::runtime_error("VulkanBufferToHostTaskNode: offset + size exceeds GPU buffer size");
    }
}

void VulkanBufferToHostTaskNode::run(TaskExecutionContext&) {
    src_.download(host_dst_, byte_size_, src_offset_);
}

std::string_view VulkanBufferToHostTaskNode::debug_name() const {
    if (label_.empty()) {
        return "VulkanBufferToHost";
    }
    return label_;
}

void VulkanBufferToHostTaskNode::set_pins(TensorHandle src_pin, TensorHandle dst_pin) {
    src_pin_ = std::move(src_pin);
    dst_pin_ = std::move(dst_pin);
}

std::unique_ptr<HostToVulkanBufferTaskNode> make_host_to_vulkan_transfer_task_from_tensor_handles(
    const TensorHandle& host_src,
    const TensorHandle& vulkan_dst,
    std::string label
) {
    if (!host_src.storage()->is_host_storage()) {
        throw std::runtime_error("make_host_to_vulkan_transfer_task: source must be host storage");
    }
    if (!vulkan_dst.storage()->is_vulkan_storage()) {
        throw std::runtime_error("make_host_to_vulkan_transfer_task: destination must be Vulkan storage");
    }
    if (host_src.desc().byte_size != vulkan_dst.desc().byte_size) {
        throw std::runtime_error("make_host_to_vulkan_transfer_task: byte size mismatch");
    }

    auto h_slice = tensor_handle_to_host_buffer_slice(host_src);
    const std::byte* src_ptr = static_cast<const std::byte*>(h_slice.data) + h_slice.offset_bytes;

    auto node = std::make_unique<HostToVulkanBufferTaskNode>(
        src_ptr, host_src.desc().byte_size,
        vulkan_dst.storage()->vulkan_buffer(),
        vulkan_dst.storage()->vulkan_base_offset_bytes() +
            vulkan_dst.offset_bytes(),
        std::move(label));
    node->set_pins(host_src, vulkan_dst);
    return node;
}

std::unique_ptr<VulkanBufferToHostTaskNode> make_vulkan_to_host_transfer_task_from_tensor_handles(
    const TensorHandle& vulkan_src,
    const TensorHandle& host_dst,
    std::string label
) {
    if (!vulkan_src.storage()->is_vulkan_storage()) {
        throw std::runtime_error("make_vulkan_to_host_transfer_task: source must be Vulkan storage");
    }
    if (!host_dst.storage()->is_host_storage()) {
        throw std::runtime_error("make_vulkan_to_host_transfer_task: destination must be host storage");
    }
    if (vulkan_src.desc().byte_size != host_dst.desc().byte_size) {
        throw std::runtime_error("make_vulkan_to_host_transfer_task: byte size mismatch");
    }

    auto h_slice = tensor_handle_to_host_buffer_slice(host_dst);
    std::byte* dst_ptr = static_cast<std::byte*>(h_slice.data) + h_slice.offset_bytes;

    auto node = std::make_unique<VulkanBufferToHostTaskNode>(
        vulkan_src.storage()->vulkan_buffer(), dst_ptr,
        vulkan_src.desc().byte_size,
        vulkan_src.storage()->vulkan_base_offset_bytes() +
            vulkan_src.offset_bytes(),
        std::move(label));
    node->set_pins(vulkan_src, host_dst);
    return node;
}

} // namespace vulformer

#endif // VULFORMER_ENABLE_VULKAN
