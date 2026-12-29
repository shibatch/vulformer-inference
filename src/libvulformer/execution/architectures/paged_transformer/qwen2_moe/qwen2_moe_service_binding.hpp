#pragma once

#include "execution/architectures/paged_transformer/common/paged_transformer_multi_request_service.hpp"
#include "execution/architectures/paged_transformer/qwen2_moe/qwen2_moe_model_package.hpp"

namespace vulformer {

using Qwen2MoeServiceBinding =
    PagedTransformerMultiRequestBinding<Qwen2MoeModelPackage>;

} // namespace vulformer
