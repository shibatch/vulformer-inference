#pragma once

#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"

#include "execution/architectures/paged_transformer/smollm3/smollm3_model_package.hpp"

#include <memory>

namespace vulformer {

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_smollm3_for_common_vulkan(
    std::shared_ptr<const SmolLM3ModelPackage> package);

} // namespace vulformer
