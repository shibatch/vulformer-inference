#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_ple_embedding.hpp"

#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"
#include "format/gguf/gguf_document_set.hpp"
#include "io/file/file_io.hpp"
#include "model/hf/hf_config_utils.hpp"
#include "model/hf/hf_model.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace vulformer {
namespace {

template <class T> T little_endian(const std::uint8_t *source) {
  static_assert(std::endian::native == std::endian::little);
  T value;
  std::memcpy(&value, source, sizeof(value));
  return value;
}

std::size_t size_value(std::uint64_t value) {
  const auto size = checked::try_narrow<std::size_t>(value);
  if (!size)
    throw std::invalid_argument("Qwen 4 PLE extent exceeds addressable size");
  return size.value();
}

std::size_t multiply_size(std::size_t left, std::size_t right) {
  const auto product = checked::try_multiply(left, right);
  if (!product)
    throw std::invalid_argument("Qwen 4 PLE extent overflows");
  return product.value();
}

std::size_t add_size(std::size_t left, std::size_t right) {
  const auto sum = checked::try_add(left, right);
  if (!sum)
    throw std::invalid_argument("Qwen 4 PLE row offset overflows");
  return sum.value();
}

std::vector<std::uint64_t> hf_ple_vector(HFModel &source,
                                        const std::string &name,
                                        std::size_t count) {
  HFModel::TensorInfo info;
  std::vector<std::uint8_t> bytes;
  if (!source.get_tensor_info(name, info) || info.dtype != "I64" ||
      info.shape.size() != 1 || info.shape.front() != count ||
      !source.read_tensor_data(name, bytes) ||
      bytes.size() != multiply_size(count, sizeof(std::int64_t)))
    throw std::invalid_argument("Invalid Qwen 4 PLE vector " + name);
  std::vector<std::uint64_t> values;
  values.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    const auto value = little_endian<std::int64_t>(bytes.data() + index * sizeof(std::int64_t));
    if (value < 0)
      throw std::invalid_argument("Negative entry in Qwen 4 PLE vector " + name);
    values.push_back(static_cast<std::uint64_t>(value));
  }
  return values;
}

std::uint64_t gguf_integer(const gguf::Document::MetadataValue &value) {
  return std::visit([](const auto &item) -> std::uint64_t {
    using T = std::decay_t<decltype(item)>;
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
      const auto number = checked::try_narrow<std::uint64_t>(item);
      if (number)
        return number.value();
    }
    throw std::invalid_argument("Invalid Qwen 4 PLE GGUF integer");
  }, value.value);
}

std::vector<std::uint64_t> gguf_ple_vector(const gguf::Document &source,
                                          const std::string &key,
                                          std::size_t count) {
  const auto *items =
      source.get_metadata_value<std::vector<gguf::Document::MetadataValue>>(key);
  if (!items || items->size() != count)
    throw std::invalid_argument("Invalid Qwen 4 PLE GGUF vector " + key);
  std::vector<std::uint64_t> values;
  values.reserve(count);
  for (const auto &item : *items)
    values.push_back(gguf_integer(item));
  return values;
}

std::size_t head_count(std::size_t order, std::size_t heads_per_order) {
  if (order < 2 || heads_per_order == 0)
    throw std::invalid_argument("Invalid Qwen 4 PLE n-gram geometry");
  return multiply_size(order - 1, heads_per_order);
}

} // namespace

Qwen4PleEmbedding::Qwen4PleEmbedding(
    std::uint64_t vocabulary, std::int64_t eos, std::size_t heads_per_order,
    std::vector<std::uint64_t> multipliers, std::vector<Head> heads,
    std::size_t row_width, std::size_t scalar_bytes,
    std::optional<PackedGgufWeightFormat> packed_format, std::vector<Shard> shards)
    : vocabulary_(vocabulary), eos_(eos), heads_per_order_(heads_per_order),
      multipliers_(std::move(multipliers)), heads_(std::move(heads)),
      row_width_(row_width), row_bytes_(0), block_values_(1),
      packed_format_(packed_format), shards_(std::move(shards)) {
  constexpr auto kMaximumMixed = std::numeric_limits<std::int64_t>::max();
  if (vocabulary_ == 0 || eos_ < 0 || static_cast<std::uint64_t>(eos_) >= vocabulary_ ||
      row_width_ == 0 || shards_.empty() || multipliers_.size() < 2)
    throw std::invalid_argument("Invalid Qwen 4 PLE table geometry");
  if (std::any_of(multipliers_.begin(), multipliers_.end(),
                  [&](auto multiplier) {
                    return multiplier == 0 || multiplier > kMaximumMixed / vocabulary_;
                  }))
    throw std::invalid_argument("Invalid Qwen 4 PLE multiplier");
  multiply_size(heads_.size(), row_width_);

  if (packed_format_) {
    const auto geometry = require_direct_packed_weight_geometry(*packed_format_);
    block_values_ = size_value(geometry.block_values);
    scalar_bytes = size_value(geometry.block_bytes);
  }
  if (!scalar_bytes || row_width_ % block_values_ != 0)
    throw std::invalid_argument("Invalid Qwen 4 PLE row format");
  row_bytes_ = multiply_size(row_width_ / block_values_, scalar_bytes);

  std::size_t table_rows = 0;
  for (const auto &shard : shards_) {
    if (shard.rows == 0 || shard.first_row != table_rows ||
        shard.data.bytes().size() != multiply_size(shard.rows, row_bytes_))
      throw std::invalid_argument("Invalid Qwen 4 PLE shard extent");
    table_rows = add_size(table_rows, shard.rows);
  }
  std::size_t previous_end = 0;
  for (const auto &head : heads_) {
    const auto end = add_size(head.offset, head.rows);
    if (head.rows == 0 || head.offset < previous_end || end > table_rows)
      throw std::invalid_argument("Invalid Qwen 4 PLE head row range");
    previous_end = end;
  }
}

Qwen4PleEmbedding Qwen4PleEmbedding::from_hf(HFModel &source, std::size_t layer) {
  const auto &package = source.get_config();
  const auto type = hf_config_get_opt<std::string>(package, "model_type", "");
  const auto wrapped = type == "qwen4_moe";
  if (!wrapped && type != "qwen4_moe_text")
    throw std::invalid_argument("Expected a Qwen 4 MoE Hugging Face package");
  const auto &text = wrapped ? package.at("text_config") : package;
  const auto value = [&](const char *name) {
    const auto scalar = checked::try_narrow<std::size_t>(
        hf_config_get_required<std::int64_t>(text, name));
    if (!scalar)
      throw std::invalid_argument(std::string("Invalid Qwen 4 PLE field ") + name);
    return scalar.value();
  };
  const auto ple_layers = hf_config_get_opt_array(text, "ple_layer_ids");
  if (!ple_layers ||
      std::find(ple_layers->begin(), ple_layers->end(), add_size(layer, 1)) ==
          ple_layers->end())
    throw std::invalid_argument("Layer is outside the Qwen 4 PLE schedule");
  const auto prefix = std::string(wrapped ? "model.language_model.layers."
                                          : "model.layers.") +
                      std::to_string(layer) + ".ple.ple_embedding.";
  const auto order = value("ngram_size");
  const auto heads_per_order = value("heads_per_ngram");
  const auto count = head_count(order, heads_per_order);
  const auto width = value("ple_embed_dim");
  if (width == 0 || width % count != 0)
    throw std::invalid_argument("Invalid Qwen 4 PLE embedding width");
  const auto row_width = width / count;
  auto multipliers = hf_ple_vector(source, prefix + "layer_multipliers", order);
  const auto offsets = hf_ple_vector(source, prefix + "ngram_heads_offsets", count);
  const auto sizes = hf_ple_vector(source, prefix + "ngram_heads_vocab_sizes", count);
  std::vector<Head> heads;
  for (std::size_t index = 0; index < count; ++index)
    heads.push_back({size_value(offsets[index]), size_value(sizes[index])});
  const auto &eos_field = text.at("eos_token_id");
  const auto eos = (eos_field.is_array() ? eos_field.at(0) : eos_field).get<std::int64_t>();

  HFModel::TensorInfo info;
  const auto table_name = prefix + "ngram_embedding.";
  const bool unsharded = source.get_tensor_info(table_name + "weight", info);
  const auto shard_count = unsharded ? std::size_t{1} : value("split_ngram_parts");
  std::map<std::string, std::shared_ptr<const file_io::ReadOnlyMappedFile>> mappings;
  std::vector<Shard> shards;
  std::string dtype;
  std::size_t first_row = 0;
  for (std::size_t index = 0; index < shard_count; ++index) {
    const auto name = unsharded ? table_name + "weight"
                                : table_name + "shard_" + std::to_string(index) + ".weight";
    if (!source.get_tensor_info(name, info) || info.shape.size() != 2 ||
        info.shape[1] != row_width || info.offset_end < info.offset_begin ||
        (info.dtype != "F32" && info.dtype != "BF16" && info.dtype != "F16") ||
        (!dtype.empty() && dtype != info.dtype))
      throw std::invalid_argument("Invalid Qwen 4 PLE tensor " + name);
    dtype = info.dtype;
    auto &mapping = mappings[info.file_path];
    if (!mapping)
      mapping = std::make_shared<const file_io::ReadOnlyMappedFile>(info.file_path,
                                                                    "Qwen 4 PLE table");
    const auto range = bytes::try_byte_range(info.offset_begin,
                                             info.offset_end - info.offset_begin);
    if (!range)
      throw std::invalid_argument("Invalid Qwen 4 PLE tensor range " + name);
    const auto view = bytes::try_immutable_byte_view(mapping, mapping->bytes(), range.value());
    if (!view)
      throw std::invalid_argument("Invalid Qwen 4 PLE tensor range " + name);
    shards.push_back({first_row, info.shape[0], view.value()});
    first_row = add_size(first_row, info.shape[0]);
  }
  return Qwen4PleEmbedding(value("vocab_size"), eos, heads_per_order,
                           std::move(multipliers), std::move(heads), row_width,
                           dtype == "F32" ? sizeof(float) : sizeof(std::uint16_t),
                           dtype == "F16" ? std::optional(PackedGgufWeightFormat::F16)
                                          : std::nullopt,
                           std::move(shards));
}

Qwen4PleEmbedding Qwen4PleEmbedding::from_gguf(const gguf::DocumentSet &package) {
  const auto &source = package.primary();
  const auto *architecture = source.get_metadata_value<std::string>("general.architecture");
  if (!architecture || *architecture != "qwen4exp")
    throw std::invalid_argument("Expected a Qwen 4 GGUF package");
  const std::string prefix = *architecture + ".ple.";
  const auto value = [&](const char *name) {
    const auto &metadata = source.get_metadata();
    const auto entry = metadata.find(prefix + name);
    if (entry == metadata.end())
      throw std::invalid_argument("Missing Qwen 4 PLE GGUF key " + prefix + name);
    return size_value(gguf_integer(entry->second));
  };
  const auto order = value("ngram_size");
  const auto heads_per_order = value("heads_per_ngram");
  const auto count = head_count(order, heads_per_order);
  auto multipliers = gguf_ple_vector(source, prefix + "layer_multipliers", order);
  const auto offsets = gguf_ple_vector(source, prefix + "head_offsets", count);
  const auto sizes = gguf_ple_vector(source, prefix + "head_vocab_sizes", count);
  std::vector<Head> heads;
  for (std::size_t index = 0; index < count; ++index)
    heads.push_back({size_value(offsets[index]), size_value(sizes[index])});

  const auto table = package.find_tensor("per_layer_token_embd.weight");
  const auto tokens = package.find_tensor("token_embd.weight");
  if (!table || table->info.dims.size() != 2 || !tokens || tokens->info.dims.size() != 2)
    throw std::invalid_argument("Missing Qwen 4 PLE GGUF matrix");
  const auto &tensor = table->info;
  const auto geometry = gguf::Document::tensor_type_geometry(tensor.type);
  if (!geometry)
    throw std::invalid_argument("Unknown Qwen 4 PLE GGUF row format");
  std::optional<PackedGgufWeightFormat> packed;
  if (tensor.type != 0 && tensor.type != 30)
    packed = direct_packed_weight_format(geometry->physical_format);
  const auto eos = checked::try_narrow<std::int64_t>(value("eos_token_id"));
  if (!eos)
    throw std::invalid_argument("Invalid Qwen 4 PLE GGUF EOS token");
  return Qwen4PleEmbedding(
      tokens->info.dims[1], eos.value(), heads_per_order, std::move(multipliers),
      std::move(heads), size_value(tensor.dims[0]), size_value(geometry->block_bytes),
      packed, {{0, size_value(tensor.dims[1]), table->payload}});
}

void Qwen4PleEmbedding::copy_row(std::size_t index,
                                std::span<float> destination) const {
  const auto shard_end = std::upper_bound(
      shards_.begin(), shards_.end(), index,
      [](std::size_t row, const Shard &shard) { return row < shard.first_row; });
  const auto &shard = *std::prev(shard_end);
  const auto row = shard.data.bytes().subspan((index - shard.first_row) * row_bytes_,
                                              row_bytes_);
  if (packed_format_ == PackedGgufWeightFormat::F16) {
    for (std::size_t column = 0; column < row_width_; ++column)
      destination[column] = cpu_float16_to_float32(
          little_endian<std::uint16_t>(row.data() + column * sizeof(std::uint16_t)));
  } else if (packed_format_) {
    const auto encoded_block_bytes = row_bytes_ / (row_width_ / block_values_);
    for (std::size_t value = 0; value < row_width_; value += block_values_)
      decode_direct_packed_cpu_block(
          *packed_format_, row.subspan(value / block_values_ * encoded_block_bytes,
                                        encoded_block_bytes),
          destination.subspan(value, block_values_));
  } else if (row_bytes_ / row_width_ == sizeof(float)) {
    std::memcpy(destination.data(), row.data(), row_bytes_);
  } else {
    for (std::size_t column = 0; column < row_width_; ++column)
      destination[column] = cpu_bfloat16_to_float32(
          little_endian<std::uint16_t>(row.data() + column * sizeof(std::uint16_t)));
  }
}

void Qwen4PleEmbedding::gather(std::span<const std::int64_t> history,
                              std::span<const std::int64_t> tokens,
                              std::span<float> destination) const {
  if (destination.size() != multiply_size(tokens.size(), width()))
    throw std::invalid_argument("Invalid Qwen 4 PLE destination size");
  history = history.last(std::min(history.size(), preceding_tokens()));
  const auto valid_token = [&](std::int64_t token) {
    return token >= 0 && static_cast<std::uint64_t>(token) < vocabulary_;
  };
  if (!std::ranges::all_of(tokens, valid_token) || !std::ranges::all_of(history, valid_token))
    throw std::invalid_argument("Qwen 4 PLE token exceeds vocabulary");
  for (std::size_t position = 0; position < tokens.size(); ++position) {
    auto mixed = static_cast<std::uint64_t>(tokens[position]) * multipliers_.front();
    bool at_boundary = false;
    auto output = destination.subspan(position * width(), width());
    for (std::size_t lag = 1; lag < multipliers_.size(); ++lag) {
      std::int64_t predecessor = eos_;
      if (!at_boundary) {
        if (lag <= position)
          predecessor = tokens[position - lag];
        else if (lag - position <= history.size())
          predecessor = history[history.size() - (lag - position)];
        at_boundary = predecessor == eos_;
      }
      mixed ^= static_cast<std::uint64_t>(predecessor) * multipliers_[lag];
      const auto first = (lag - 1) * heads_per_order_;
      for (std::size_t index = first; index < first + heads_per_order_; ++index) {
        const auto &head = heads_[index];
        copy_row(head.offset + mixed % head.rows,
                  output.subspan(index * row_width_, row_width_));
      }
    }
  }
}

} // namespace vulformer
