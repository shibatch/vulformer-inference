#include "deepseek_v2_vulkan_profile_adapter.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"

namespace vulformer {

// Add only selected-provider policy to the canonical source representation.
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_deepseek_v2_for_common_vulkan(
    std::shared_ptr<const DeepSeekV2ModelPackage> package) {
  if (!package)
    throw std::invalid_argument("DeepSeek V2 common Vulkan package is absent");
  return adapt_dense_transformer_execution_for_common_vulkan(
      adapt_deepseek_v2_for_common_execution(package), package,
      TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort);
}

} // namespace vulformer
