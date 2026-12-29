#pragma once

#include "execution/model_instance/model_source_identity.hpp"
#include "execution/architectures/paged_transformer/qwen3_dense/qwen3_dense_model_package.hpp"

#include <memory>
#include <string>

class Tokenizer;

namespace vulformer {

struct Qwen3DenseProductionAssets {
  std::shared_ptr<const Qwen3DenseModelPackage> model;
  std::shared_ptr<Tokenizer> tokenizer;
  LoadedModelSourceIdentity source_identity;
};

Qwen3DenseProductionAssets
load_r5_2_qwen3_dense_production_assets(const std::string &model_directory);
Qwen3DenseProductionAssets
load_dense_qwen_hf_production_assets(const std::string &model_directory);

Qwen3DenseProductionAssets
load_qwen3_dense_gguf_production_assets(const std::string &gguf_path);
Qwen3DenseProductionAssets
load_dense_qwen_gguf_production_assets(const std::string &gguf_path);

} // namespace vulformer
