#pragma once

#include "deepseek_v2_model_package.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"

namespace vulformer {

// Resolve V2 semantics and the two cold MLA planes. The common backend owns
// every matrix, attention, workspace and completed-program execution stage.
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_deepseek_v2_for_common_vulkan(
    std::shared_ptr<const DeepSeekV2ModelPackage> package);

} // namespace vulformer
