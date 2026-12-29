#pragma once

#include "execution/architectures/paged_transformer/common/paged_transformer_multi_request_service.hpp"
#include "execution/architectures/paged_transformer/smollm3/smollm3_model_package.hpp"

namespace vulformer {

using SmolLM3ServiceBinding =
    PagedTransformerMultiRequestBinding<SmolLM3ModelPackage>;

} // namespace vulformer
