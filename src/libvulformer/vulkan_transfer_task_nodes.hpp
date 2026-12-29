#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "task_graph.hpp"
#include "vulkan_runtime.hpp"
#include "tensor_handle.hpp"
#include <string>
#include <cstddef>
#include <string_view>
#include <memory>

namespace vulformer {

/**
 * @brief Task node for CPU to GPU transfer.
 */
class HostToVulkanBufferTaskNode : public TaskGraphNode {
public:
    HostToVulkanBufferTaskNode(
        const void* host_src,
        std::size_t byte_size,
        VulkanDeviceBuffer dst,
        std::size_t dst_offset = 0,
        std::string label = {}
    );

    void run(TaskExecutionContext& ctx) override;
    std::string_view debug_name() const override;

    // Internal pin setter
    void set_pins(TensorHandle src_pin, TensorHandle dst_pin);

private:
    HostToVulkanBufferTaskNode(const HostToVulkanBufferTaskNode&) = delete;
    HostToVulkanBufferTaskNode& operator=(const HostToVulkanBufferTaskNode&) = delete;

    const void* host_src_;
    std::size_t byte_size_;
    VulkanDeviceBuffer dst_;
    std::size_t dst_offset_;
    std::string label_;

    // Optional TensorHandle pins for lifetime safety
    TensorHandle src_pin_;
    TensorHandle dst_pin_;
};

/**
 * @brief Task node for GPU to CPU transfer.
 */
class VulkanBufferToHostTaskNode : public TaskGraphNode {
public:
    VulkanBufferToHostTaskNode(
        VulkanDeviceBuffer src,
        void* host_dst,
        std::size_t byte_size,
        std::size_t src_offset = 0,
        std::string label = {}
    );

    void run(TaskExecutionContext& ctx) override;
    std::string_view debug_name() const override;

    // Internal pin setter
    void set_pins(TensorHandle src_pin, TensorHandle dst_pin);

private:
    VulkanBufferToHostTaskNode(const VulkanBufferToHostTaskNode&) = delete;
    VulkanBufferToHostTaskNode& operator=(const VulkanBufferToHostTaskNode&) = delete;

    VulkanDeviceBuffer src_;
    void* host_dst_;
    std::size_t byte_size_;
    std::size_t src_offset_;
    std::string label_;

    // Optional TensorHandle pins for lifetime safety
    TensorHandle src_pin_;
    TensorHandle dst_pin_;
};

/**
 * @brief Creates a HostToVulkanBufferTaskNode from TensorHandles.
 */
std::unique_ptr<HostToVulkanBufferTaskNode> make_host_to_vulkan_transfer_task_from_tensor_handles(
    const TensorHandle& host_src,
    const TensorHandle& vulkan_dst,
    std::string label = {}
);

/**
 * @brief Creates a VulkanBufferToHostTaskNode from TensorHandles.
 */
std::unique_ptr<VulkanBufferToHostTaskNode> make_vulkan_to_host_transfer_task_from_tensor_handles(
    const TensorHandle& vulkan_src,
    const TensorHandle& host_dst,
    std::string label = {}
);

} // namespace vulformer

#endif // VULFORMER_ENABLE_VULKAN
