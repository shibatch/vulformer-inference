#pragma once

#include "execution/architectures/paged_transformer/gemma4/moe/gemma4_moe_model_package.hpp"
#include "execution/model_instance/model_source_identity.hpp"

#include <memory>
#include <string>

class Tokenizer;

namespace vulformer {

struct Gemma4MoeProductionAssets {
  std::shared_ptr<const Gemma4MoeModelPackage> model;
  std::shared_ptr<Tokenizer> tokenizer;
  LoadedModelSourceIdentity source_identity;
};

Gemma4MoeProductionAssets
load_r8_2_gemma4_moe_production_assets(const std::string &model_directory);

} // namespace vulformer
