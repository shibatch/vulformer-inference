#pragma once

#include "execution/architectures/paged_transformer/llama_dense/llama_dense_model_package.hpp"

#include <nlohmann/json_fwd.hpp>

namespace vulformer {

LlamaDenseResolvedConfig
resolve_hf_llama_dense_config(const nlohmann::json &source);

} // namespace vulformer
