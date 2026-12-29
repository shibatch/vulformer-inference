#include "execution/placement/fixed_weight_gguf_inventory.hpp"

#include <algorithm>
#include <charconv>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

namespace vulformer {
namespace {

std::optional<std::size_t> source_layer(std::string_view name,
                                        std::size_t layer_count) {
  if (!name.starts_with("blk."))
    return {};
  const auto digits = name.substr(4);
  std::size_t layer = 0;
  const auto [end, error] =
      std::from_chars(digits.data(), digits.data() + digits.size(), layer);
  if (error != std::errc{} || end == digits.data() ||
      end == digits.data() + digits.size() || *end != '.' ||
      layer >= layer_count)
    throw std::invalid_argument("GGUF placement tensor layer is invalid");
  return layer;
}

bool expert_source(std::string_view name) noexcept {
  return name.ends_with("_exps.weight") || name.ends_with("_exps.bias");
}

} // namespace

std::vector<FixedWeightUnit>
fixed_weight_gguf_inventory(std::span<const PackedGgufTensorDescriptor> tensors,
                            std::size_t layer_count, std::size_t expert_count,
                            const FixedWeightGgufProvider &cpu_provider,
                            const FixedWeightGgufProvider &gpu_provider) {
  if (tensors.empty() || !layer_count || !cpu_provider || !gpu_provider)
    throw std::invalid_argument("GGUF placement inventory input is incomplete");
  std::vector<FixedWeightUnit> result;
  std::uint64_t next_owner = 1;
  std::map<std::tuple<std::size_t, std::size_t, std::size_t>, std::uint64_t> source_owners;
  for (const auto &tensor : tensors) {
    if (tensor.name.empty())
      throw std::invalid_argument("GGUF placement tensor name is empty");
    const auto layer = source_layer(tensor.name, layer_count);
    const auto sliced = expert_source(tensor.name);
    if (sliced && (!layer || !expert_count))
      throw std::invalid_argument("GGUF placement expert source is invalid");
    const auto count = sliced ? expert_count : std::size_t{1};
    const bool palette =
        tensor.physical_format == "internal-four-bit-palette-v1";
    if (!palette && tensor.byte_size && tensor.byte_size % count)
      throw std::invalid_argument(
          "GGUF placement expert bytes are not divisible");
    // Palette metadata and codebooks vary with the complete tensor contents.
    // Each Vulkan expert source currently uploads that complete owner, so
    // charge its whole resident extent for every separately placed expert.
    // Only the original GGUF source range is divided into expert intervals.
    const auto slice_bytes = palette ? tensor.byte_size
                                     : tensor.byte_size / count;
    const auto source_bytes = tensor.source_byte_size
                                  ? tensor.source_byte_size
                                  : tensor.byte_size;
    if (source_bytes % count)
      throw std::invalid_argument(
          "GGUF placement expert source bytes are not divisible");
    const auto source_slice_bytes = source_bytes / count;
    const auto cpu = cpu_provider(tensor);
    const auto gpu = gpu_provider(tensor);
    for (std::size_t expert = 0; expert < count; ++expert) {
      const auto relative = expert * source_slice_bytes;
      if (tensor.source_offset >
          std::numeric_limits<std::size_t>::max() - relative)
        throw std::overflow_error("GGUF placement source range overflows");
      const auto offset = tensor.source_offset + relative;
      std::uint64_t owner = 0;
      if (source_slice_bytes) {
        const auto key = std::tuple{tensor.source_shard, offset, source_slice_bytes};
        if (const auto found = source_owners.find(key);
            found != source_owners.end())
          owner = found->second;
        else {
          if (next_owner == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error(
                "GGUF placement owner identity exhausted");
          owner = next_owner++;
          source_owners.emplace(key, owner);
        }
      } else {
        if (next_owner == std::numeric_limits<std::uint64_t>::max())
          throw std::overflow_error("GGUF placement owner identity exhausted");
        owner = next_owner++;
      }
      result.push_back(
          {tensor.name, owner, layer,
           sliced ? std::optional<std::size_t>{expert} : std::nullopt, cpu, gpu,
           source_slice_bytes ? std::optional<std::uint64_t>{offset}
                              : std::nullopt,
           source_slice_bytes ? std::optional<std::uint64_t>{source_slice_bytes}
                              : std::nullopt,
           slice_bytes ? std::optional<std::uint64_t>{slice_bytes}
                       : std::nullopt});
    }
  }
  return result;
}

void restore_gpt_oss_gguf_source_roles(
    std::span<FixedWeightResidentSourceRole> roles) {
  for (auto &role : roles) {
    if (role.generated || !role.layer)
      continue;
    const auto gguf_root = "blk." + std::to_string(*role.layer) + ".";
    const auto converted_root =
        "block." + std::to_string(*role.layer) + ".mlp.";
    std::vector<std::string> names;
    const auto append = [&](std::string name) {
      if (std::find(names.begin(), names.end(), name) == names.end())
        names.push_back(std::move(name));
    };
    const auto restore = [&](std::string_view name) {
      if (name == converted_root + "mlp1_weight.blocks" ||
          name == converted_root + "mlp1_weight.scales") {
        append(gguf_root + "ffn_gate_exps.weight");
        append(gguf_root + "ffn_up_exps.weight");
      } else if (name == converted_root + "mlp2_weight.blocks" ||
                 name == converted_root + "mlp2_weight.scales") {
        append(gguf_root + "ffn_down_exps.weight");
      } else if (!name.empty()) {
        append(std::string(name));
      }
    };
    restore(role.source_name);
    for (const auto &extra : role.additional_source_names)
      restore(extra);
    if (names.empty() && role.resident_role.ends_with(".mlp1_bias")) {
      append(gguf_root + "ffn_gate_exps.bias");
      append(gguf_root + "ffn_up_exps.bias");
    } else if (names.empty() && role.resident_role.ends_with(".mlp2_bias")) {
      append(gguf_root + "ffn_down_exps.bias");
    }
    if (!names.empty()) {
      role.source_name = std::move(names.front());
      role.additional_source_names.assign(
          std::make_move_iterator(names.begin() + 1),
          std::make_move_iterator(names.end()));
    }
  }
}

} // namespace vulformer
