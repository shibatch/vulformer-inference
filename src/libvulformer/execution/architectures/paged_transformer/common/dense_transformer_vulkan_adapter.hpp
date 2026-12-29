#pragma once

#include "dense_transformer_execution_model.hpp"
#include "transformer_vulkan_execution_profile.hpp"

namespace vulformer {

// Bind resolved semantics to the same common semantic-unit/service owner.
// The immutable profile retains source policy and parameter lifetimes; this
// construction introduces neither another execution owner nor another loader.
std::shared_ptr<const DenseTransformerExecutionModel>
bind_transformer_execution_profile(
    std::shared_ptr<const TransformerVulkanExecutionProfile> profile);

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_dense_transformer_execution_for_common_vulkan(
    std::shared_ptr<const DenseTransformerExecutionModel> model,
    std::shared_ptr<const void> lifetime_owner,
    TransformerVulkanEvaluationComposition evaluation_composition);

} // namespace vulformer
