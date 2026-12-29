#pragma once

#include "execution/architectures/paged_transformer/gemma3/gemma3_dense_model_package.hpp"
#include "execution/model_instance/model_source_identity.hpp"

#include <memory>
#include <string>

class Tokenizer;

namespace vulformer {

struct Gemma3DenseProductionAssets {
  std::shared_ptr<const Gemma3DenseModelPackage> model;
  std::shared_ptr<Tokenizer> tokenizer;
  LoadedModelSourceIdentity source_identity;
};

Gemma3DenseProductionAssets
load_r6_2_gemma3_dense_production_assets(const std::string &model_directory);

Gemma3DenseProductionAssets
load_gemma3_dense_gguf_production_assets(const std::string &gguf_path);

Gemma3DenseProductionAssets
load_gemma2_dense_gguf_production_assets(const std::string &gguf_path);

Gemma3DenseProductionAssets
load_gemma2_dense_hf_production_assets(const std::string &model_directory);

} // namespace vulformer
