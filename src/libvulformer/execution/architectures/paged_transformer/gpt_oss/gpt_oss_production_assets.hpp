#pragma once

#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_model_package.hpp"
#include "execution/model_instance/model_source_identity.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

class Tokenizer;

namespace vulformer {

enum class GptOssWeightSource { TopLevelTiny, OriginalOfficial };

GptOssWeightSource select_gpt_oss_weight_source(
    bool top_level_is_regular, bool original_is_regular,
    std::uintmax_t original_size);

struct GptOssProductionAssets {
  std::shared_ptr<const GptOssModelPackage> model;
  std::shared_ptr<Tokenizer> tokenizer;
  LoadedModelSourceIdentity source_identity;
};

GptOssProductionAssets load_r3_2_gpt_oss_production_assets(
    const std::string &model_directory,
    std::function<void()> after_load_for_testing = {});

} // namespace vulformer
