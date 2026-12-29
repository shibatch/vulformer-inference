#pragma once

#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_model_package.hpp"

#include <memory>
#include <string>

class Tokenizer;

namespace vulformer {

enum class Gemma4DenseLoadStatus {
  Supported,
  NotGemma4Hf,
  UnsupportedGemma4,
  Malformed
};

struct Gemma4DenseLoadResult {
  Gemma4DenseLoadStatus status = Gemma4DenseLoadStatus::Malformed;
  std::shared_ptr<const Gemma4DenseModelPackage> package;
  std::string reason;
  std::size_t maximum_sequence_length = 0;
};

Gemma4DenseLoadResult
classify_production_gemma4_dense_model(const std::string &directory);
Gemma4DenseLoadResult
load_production_gemma4_dense_model_package(const std::string &directory);

class PackedGgufModelPackage;
struct Gemma4DenseGgufProductionAssets {
  std::shared_ptr<const Gemma4DenseModelPackage> package;
  std::shared_ptr<Tokenizer> tokenizer;
  std::string source_identity;
  std::shared_ptr<const PackedGgufModelPackage> packed_source;
};

Gemma4DenseGgufProductionAssets
load_production_gemma4_dense_gguf(const std::string &path);

} // namespace vulformer
