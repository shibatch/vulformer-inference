#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"
#include "execution/architectures/paged_transformer/smollm3/smollm3_vulkan_profile_adapter.hpp"

#include <stdexcept>
#include <utility>

namespace vulformer {

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_smollm3_for_common_vulkan(
    std::shared_ptr<const SmolLM3ModelPackage> package) {
  if (!package)
    throw std::invalid_argument("SmolLM3 Vulkan adapter package is absent");
  return adapt_dense_transformer_execution_for_common_vulkan(
      package->execution_model(),
      std::shared_ptr<const void>(package, package.get()),
      TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort);
}

} // namespace vulformer
