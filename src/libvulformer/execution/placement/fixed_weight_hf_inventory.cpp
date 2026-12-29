#include "execution/placement/fixed_weight_hf_inventory.hpp"

#include <charconv>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace vulformer {
namespace {

std::optional<std::size_t> source_layer(std::string_view name,
                                        std::size_t layer_count) {
  const auto marker = name.find(".layers.");
  const auto begin =
      marker == std::string_view::npos
          ? (name.starts_with("layers.") ? std::size_t{7}
             : name.starts_with("block.") ? std::size_t{6}
                                           : std::string_view::npos)
          : marker + 8;
  if (begin == std::string_view::npos)
    return {};
  std::size_t layer = 0;
  const auto *first = name.data() + begin;
  const auto [end, error] =
      std::from_chars(first, name.data() + name.size(), layer);
  if (error != std::errc{} || end == first ||
      end == name.data() + name.size() || *end != '.' || layer >= layer_count)
    throw std::invalid_argument("HF placement tensor layer is invalid");
  return layer;
}

std::optional<std::size_t> named_expert(std::string_view name) {
  const auto marker = name.find(".experts.");
  if (marker == std::string_view::npos)
    return {};
  const auto *first = name.data() + marker + 9;
  std::size_t expert = 0;
  const auto [end, error] =
      std::from_chars(first, name.data() + name.size(), expert);
  if (error != std::errc{} || end == first ||
      end == name.data() + name.size() || *end != '.')
    return {};
  return expert;
}

bool gpt_oss_expert_axis(std::string_view name) {
  if (!name.starts_with("block."))
    return false;
  if (name.ends_with(".mlp.mlp1_bias") ||
      name.ends_with(".mlp.mlp2_bias"))
    return true;
  return (name.find(".mlp.mlp1_weight.") != std::string_view::npos ||
          name.find(".mlp.mlp2_weight.") != std::string_view::npos) &&
         (name.ends_with(".blocks") || name.ends_with(".scales"));
}

} // namespace

std::vector<FixedWeightUnit>
fixed_weight_hf_inventory(std::span<const HFModel::TensorInfo> tensors,
                          std::size_t layer_count,
                          const FixedWeightHfProvider &cpu_provider,
                          const FixedWeightHfProvider &gpu_provider) {
  if (tensors.empty() || !layer_count || !cpu_provider || !gpu_provider)
    throw std::invalid_argument("HF placement inventory input is incomplete");
  std::vector<FixedWeightUnit> result;
  std::uint64_t next_owner = 1;
  std::map<std::tuple<std::string, std::size_t, std::size_t>, std::uint64_t>
      source_owners;
  for (const auto &tensor : tensors) {
    if (tensor.name.empty())
      throw std::invalid_argument("HF placement tensor name is empty");
    const auto layer = source_layer(tensor.name, layer_count);
    const auto expert_marker = tensor.name.find(".experts.");
    const auto explicit_expert = named_expert(tensor.name);
    if (expert_marker != std::string::npos && !layer)
      throw std::invalid_argument("HF placement expert has no layer");
    // A nonnumeric .experts.<plane> name denotes a leading expert axis.
    const auto packed_experts =
        (expert_marker != std::string::npos && !explicit_expert) ||
        gpt_oss_expert_axis(tensor.name);
    // The leading axis may hold matrices, biases or per-expert scalars.
    if (packed_experts && (tensor.shape.empty() || !tensor.shape.front()))
      throw std::invalid_argument("HF packed expert shape is invalid");
    const auto count = packed_experts ? tensor.shape.front() : std::size_t{1};
    const auto source_bytes = tensor.offset_end > tensor.offset_begin
                                  ? tensor.offset_end - tensor.offset_begin
                                  : std::size_t{0};
    if (source_bytes && source_bytes % count)
      throw std::invalid_argument(
          "HF placement expert bytes are not divisible");
    const auto slice_bytes = source_bytes / count;
    const auto cpu = cpu_provider(tensor);
    const auto gpu = gpu_provider(tensor);
    for (std::size_t index = 0; index < count; ++index) {
      const auto offset = tensor.offset_begin + index * slice_bytes;
      std::uint64_t owner = 0;
      if (!tensor.file_path.empty() && slice_bytes) {
        const auto key = std::tuple{tensor.file_path, offset, slice_bytes};
        if (const auto found = source_owners.find(key);
            found != source_owners.end())
          owner = found->second;
        else {
          if (next_owner == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("HF placement owner identity exhausted");
          owner = next_owner++;
          source_owners.emplace(key, owner);
        }
      } else {
        if (next_owner == std::numeric_limits<std::uint64_t>::max())
          throw std::overflow_error("HF placement owner identity exhausted");
        owner = next_owner++;
      }
      result.push_back(
          {tensor.name, owner, layer,
           packed_experts ? std::optional<std::size_t>{index} : explicit_expert,
           cpu, gpu,
           slice_bytes ? std::optional<std::uint64_t>{offset} : std::nullopt,
           slice_bytes ? std::optional<std::uint64_t>{slice_bytes}
                       : std::nullopt});
    }
  }
  return result;
}

} // namespace vulformer
