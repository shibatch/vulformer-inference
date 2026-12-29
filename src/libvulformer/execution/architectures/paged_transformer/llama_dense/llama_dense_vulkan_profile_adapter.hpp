#pragma once

#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"

#include "execution/architectures/paged_transformer/llama_dense/llama_dense_model_package.hpp"

#include <memory>

namespace vulformer {

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_llama_dense_for_common_vulkan(
    std::shared_ptr<const LlamaDenseModelPackage> package);

} // namespace vulformer
