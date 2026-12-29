#pragma once

#include "format/gguf/gguf_document.hpp"

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::gguf {

// A regular GGUF file or a canonical numbered split set. Each file remains
// individually mapped, and the tensor inventory identifies the exact shard.
class DocumentSet final {
public:
  struct Tensor {
    const Document::TensorInfo &info;
    bytes::ImmutableByteView payload;
  };

  explicit DocumentSet(const std::filesystem::path &first_file);

  const Document &primary() const noexcept { return shards_.front(); }
  std::span<const Document> documents() const noexcept { return shards_; }
  std::size_t shard_count() const noexcept { return shards_.size(); }
  std::optional<Tensor> find_tensor(std::string_view name) const;

private:
  std::vector<Document> shards_;
  std::map<std::string, std::size_t, std::less<>> tensor_shards_;
};

} // namespace vulformer::gguf
