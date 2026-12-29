#pragma once

#include <memory>

namespace vulformer {

class Gemma4DenseModelPackage;
class TransformerVulkanExecutionProfile;

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_gemma4_dense_for_common_vulkan(
    std::shared_ptr<const Gemma4DenseModelPackage> package);

} // namespace vulformer
