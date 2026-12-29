#include "gemma4_dense_vulkan_profile_adapter.hpp"
#include "gemma4_dense_execution_adapter.hpp"

#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"

namespace vulformer {

// Family policy resolves neutral source roles; the common adapter adds only
// the selected GPU composition while preserving the original package identity.
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_gemma4_dense_for_common_vulkan(
    std::shared_ptr<const Gemma4DenseModelPackage> package) {
  auto model = adapt_gemma4_dense_for_common_execution(package);
  return adapt_dense_transformer_execution_for_common_vulkan(
      std::move(model), std::shared_ptr<const void>(package, package.get()),
      TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort);
}

} // namespace vulformer
