#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"
#include "execution/architectures/paged_transformer/llama_dense/llama_dense_vulkan_profile_adapter.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_llama_dense_for_common_vulkan(
    std::shared_ptr<const LlamaDenseModelPackage> package) {
  if (!package)
    throw std::invalid_argument("dense Llama Vulkan adapter package is absent");
  return adapt_dense_transformer_execution_for_common_vulkan(
      package->execution_model(),
      std::shared_ptr<const void>(package, package.get()),
      TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort);
}

} // namespace vulformer
