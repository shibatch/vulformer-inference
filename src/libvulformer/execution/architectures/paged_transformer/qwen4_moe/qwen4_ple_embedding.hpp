#pragma once

#include "core/bytes/byte_range.hpp"
#include "execution/model_instance/packed_gguf_weight_binding.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

class HFModel;

namespace vulformer {

namespace gguf { class DocumentSet; }

// Owns only mapped model bytes and lookup geometry. The serving path supplies
// each sequence's preceding tokens and owns the destination staging buffer.
class Qwen4PleEmbedding final {
public:
  static Qwen4PleEmbedding from_hf(HFModel &source, std::size_t layer);
  static Qwen4PleEmbedding from_gguf(const gguf::DocumentSet &source);

  std::size_t width() const noexcept { return heads_.size() * row_width_; }
  std::size_t preceding_tokens() const noexcept { return multipliers_.size() - 1; }

  // History is oldest first. Only the suffix within preceding_tokens() is
  // inspected. A previous EOS masks preceding history, including across calls.
  void gather(std::span<const std::int64_t> history,
              std::span<const std::int64_t> tokens,
              std::span<float> destination) const;

private:
  struct Head {
    std::size_t offset;
    std::size_t rows;
  };
  struct Shard {
    std::size_t first_row;
    std::size_t rows;
    bytes::ImmutableByteView data;
  };

  Qwen4PleEmbedding(std::uint64_t vocabulary, std::int64_t eos,
                    std::size_t heads_per_order,
                    std::vector<std::uint64_t> multipliers,
                    std::vector<Head> heads, std::size_t row_width,
                    std::size_t scalar_bytes,
                    std::optional<PackedGgufWeightFormat> packed_format,
                    std::vector<Shard> shards);

  void copy_row(std::size_t index, std::span<float> destination) const;

  std::uint64_t vocabulary_;
  std::int64_t eos_;
  std::size_t heads_per_order_;
  std::vector<std::uint64_t> multipliers_;
  std::vector<Head> heads_;
  std::size_t row_width_;
  std::size_t row_bytes_;
  std::size_t block_values_;
  std::optional<PackedGgufWeightFormat> packed_format_;
  std::vector<Shard> shards_;
};

} // namespace vulformer
