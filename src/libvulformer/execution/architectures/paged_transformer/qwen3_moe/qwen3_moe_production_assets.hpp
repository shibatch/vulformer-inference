#pragma once

#include "execution/model_instance/model_source_identity.hpp"
#include "execution/architectures/paged_transformer/qwen3_moe/qwen3_moe_model_package.hpp"

#include <memory>
#include <string>

class Tokenizer;

namespace vulformer {

struct Qwen3MoeProductionAssets {
  std::shared_ptr<const Qwen3MoeModelPackage> model;
  std::shared_ptr<Tokenizer> tokenizer;
  LoadedModelSourceIdentity source_identity;
};

Qwen3MoeProductionAssets
load_r7_2_qwen3_moe_production_assets(const std::string &model_directory);

} // namespace vulformer
