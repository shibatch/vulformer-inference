#pragma once

#include "gemma4_mtp_assistant.hpp"
#include "vulkan_initialized_buffer_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace vulformer {

class VulkanRuntime;
class TransformerVulkanBackend;

// Optional, immutable device model weights and a synchronous staging lane.
// The caller supplies the remaining startup budget after mandatory service
// allocations. A capacity miss leaves the regular host assistant available.
struct Gemma4MtpVulkanProjectionAllocation {
  std::shared_ptr<Gemma4MtpProjectionExecutor> executor;
  std::uint64_t device_bytes = 0;
};

Gemma4MtpVulkanProjectionAllocation prepare_gemma4_mtp_vulkan_projections(
    const Gemma4MtpAssistant &assistant,
    const std::shared_ptr<VulkanRuntime> &runtime,
    std::uint64_t available_device_bytes,
    std::size_t workspace_rows = 1,
    std::shared_ptr<TransformerVulkanBackend> embedding_backend = {},
    std::size_t maximum_draft_depth = kGemma4MtpVerificationRows - 1,
    bool q10_kv = false);

// Startup-only binding after the target backend has been placed. No weights
// are copied: a colocated embedding can supply the device recurrence directly.
void bind_gemma4_mtp_projection_embedding(
    Gemma4MtpProjectionExecutor &executor,
    std::shared_ptr<TransformerVulkanBackend> embedding_backend);

struct Gemma4MtpVulkanWorkspaceRequirement {
  // Stable device range plus a separate mapped range held by the same plan.
  std::size_t bytes;
  std::size_t alignment;
  std::size_t staging_bytes;
};

// The slot transaction funds this range on the assistant's device. A new
// workspace gets its own program cache and shares the immutable matrices.
const VulkanRuntime &gemma4_mtp_projection_runtime(
    const Gemma4MtpProjectionExecutor &executor);
Gemma4MtpVulkanWorkspaceRequirement gemma4_mtp_projection_workspace_requirement(
    const Gemma4MtpProjectionExecutor &executor, std::size_t workspace_rows);
std::shared_ptr<Gemma4MtpProjectionExecutor> bind_gemma4_mtp_projection_workspace(
    const Gemma4MtpProjectionExecutor &executor, std::size_t workspace_rows,
    const VulkanInitializedBufferPool::RetainedBackingSpec &backing,
    VulkanInitializedBufferPool::Lease staging = {});

} // namespace vulformer
