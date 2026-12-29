#pragma once

#include "execution/architectures/paged_transformer/common/routed_gguf/routed_gguf_model_package.hpp"

namespace vulformer {

// Preserve existing family source interfaces over the common immutable owner.
using Qwen2MoeModelIdentity = RoutedGgufModelIdentity;
using Qwen2MoeResolvedConfig = RoutedGgufResolvedConfig;
using Qwen2MoeModelPackage = RoutedGgufModelPackage;
using Qwen2MoeProductionAssets = RoutedGgufProductionAssets;

Qwen2MoeProductionAssets
load_qwen2_moe_gguf_production_assets(const std::string &path);

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_qwen2_moe_for_common_vulkan(
    std::shared_ptr<const Qwen2MoeModelPackage> package);

} // namespace vulformer
