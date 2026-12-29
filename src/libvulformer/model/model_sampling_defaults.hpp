#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

namespace vulformer::gguf {
class Document;
}

namespace vulformer {

// Only settings actually attached to a model are present. The shared
// request/server/model resolver does not infer defaults from missing fields.
struct BasicSamplingOverrides {
  std::optional<float> temperature;
  std::optional<float> top_p;
  std::optional<int> top_k;
  std::optional<std::uint64_t> seed;
};

// Read only recognized model-attached basic sampling keys. An absent key is
// not inferred from a tokenizer, architecture, or another sampling field.
BasicSamplingOverrides
read_hf_sampling_defaults(const std::filesystem::path &model_directory);
BasicSamplingOverrides read_gguf_sampling_defaults(const gguf::Document &model);

} // namespace vulformer
