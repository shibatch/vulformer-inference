#pragma once

#include "execution/architectures/paged_transformer/mixtral/mixtral_model_package.hpp"
#include "execution/model_instance/model_source_identity.hpp"

#include <memory>
#include <string>

class Tokenizer;

namespace vulformer {

struct MixtralProductionAssets {
  std::shared_ptr<const MixtralModelPackage> model;
  std::shared_ptr<Tokenizer> tokenizer;
  LoadedModelSourceIdentity source_identity;
};

MixtralProductionAssets
load_r6_4_mixtral_production_assets(const std::string &model_directory);

MixtralProductionAssets
load_llama_moe_gguf_production_assets(const std::string &gguf_path);

} // namespace vulformer
