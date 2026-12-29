#pragma once

#include "execution/architectures/paged_transformer/common/paged_transformer_multi_request_service.hpp"
#include "execution/architectures/paged_transformer/llama_dense/llama_dense_model_package.hpp"

namespace vulformer {

using LlamaDenseServiceBinding =
    PagedTransformerMultiRequestBinding<LlamaDenseModelPackage>;

} // namespace vulformer
