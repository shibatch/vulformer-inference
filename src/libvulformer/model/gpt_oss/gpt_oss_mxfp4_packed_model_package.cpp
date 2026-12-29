#include "model/gpt_oss/gpt_oss_mxfp4_packed_model_package.hpp"
#include "core/bytes/little_endian.hpp"
#include "core/checked/checked.hpp"
#include "core/digest/sha256.hpp"
#include "core/identity/stable_identity.hpp"
#include "io/file/file_io.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string_view>

namespace vulformer {

struct GptOssMxfp4InternalProfile {
  std::uint64_t file_size;
  std::size_t layers;
  std::size_t experts;
  std::size_t blocks_per_row;
  std::size_t values_per_block;
  std::size_t block_bytes;
  std::size_t mlp1_output;
  std::size_t mlp2_output;
  std::vector<GptOssSafetensorsTensorDescriptor> bf16;
  bool official;
};

namespace {

constexpr std::uint64_t kOfficialFileSize = 13761300984ULL;
constexpr std::uint64_t kOfficialHeaderLength = 36208;
constexpr std::string_view kOfficialCapabilityId =
    "safetensors-gpt-oss-20b-mxfp4-v1";
constexpr std::string_view kOfficialRevision =
    "d666cf3b67006cf8227666739edf25164aaffdeb";
constexpr std::string_view kFrozenProfileMismatch =
    "Q1.3 frozen profile does not match the production capability";

[[noreturn]] void frozen_profile_mismatch() {
  throw std::invalid_argument(std::string(kFrozenProfileMismatch));
}

void require_json_value(const nlohmann::json &object, std::string_view key,
                        const nlohmann::json &expected) {
  if (!object.is_object())
    frozen_profile_mismatch();
  const auto found = object.find(std::string(key));
  if (found == object.end() || *found != expected)
    frozen_profile_mismatch();
}

const nlohmann::json &find_unique_named_entry(const nlohmann::json &entries,
                                              std::string_view key,
                                              std::string_view value) {
  if (!entries.is_array())
    frozen_profile_mismatch();
  const nlohmann::json *result = nullptr;
  for (const auto &entry : entries) {
    if (!entry.is_object())
      frozen_profile_mismatch();
    const auto found = entry.find(std::string(key));
    if (found != entry.end() && found->is_string() &&
        found->get_ref<const std::string &>() == value) {
      if (result)
        frozen_profile_mismatch();
      result = &entry;
    }
  }
  if (!result)
    frozen_profile_mismatch();
  return *result;
}

void verify_frozen_inventory_group(const nlohmann::json &groups,
                                   std::string_view name_rule,
                                   std::uint64_t count,
                                   const nlohmann::json &shape_rules,
                                   std::string_view physical_format) {
  const auto &group = find_unique_named_entry(groups, "name_rule", name_rule);
  require_json_value(group, "count", count);
  require_json_value(group, "shape_rules", shape_rules);
  require_json_value(group, "physical_format_id", std::string(physical_format));
}

std::uint64_t checked_multiply(std::uint64_t a, std::uint64_t b,
                               std::string_view diagnostic) {
  const auto result = checked::try_multiply(a, b);
  if (!result)
    throw std::invalid_argument(std::string(diagnostic));
  return result.value();
}

std::string logical_dtype(std::string_view name, std::string_view dtype) {
  if (name.ends_with(".blocks"))
    return dtype == "U8" ? "FP4" : "invalid";
  if (name.ends_with(".scales"))
    return dtype == "U8" ? "UE8" : "invalid";
  return dtype == "BF16" ? "BF16" : "invalid";
}

std::string inventory_identity(
    const std::vector<GptOssSafetensorsTensorDescriptor> &tensors) {
  std::map<std::string, const GptOssSafetensorsTensorDescriptor *> ordered;
  for (const auto &tensor : tensors)
    ordered.emplace(tensor.name, &tensor);
  std::string canonical;
  bool first = true;
  for (const auto &[name, tensor] : ordered) {
    if (!first)
      canonical.push_back('\n');
    first = false;
    canonical += name + "|" + tensor->dtype + "|";
    for (std::size_t i = 0; i < tensor->shape.size(); ++i) {
      if (i)
        canonical.push_back(',');
      canonical += std::to_string(tensor->shape[i]);
    }
    canonical += "|" + std::to_string(tensor->data_offset) + ":" +
                 std::to_string(tensor->data_offset + tensor->byte_size) + "|" +
                 tensor->logical_dtype;
  }
  return digest::lowercase_hex(digest::sha256(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t *>(canonical.data()),
      canonical.size())));
}

std::string dtype_identity(
    const std::vector<GptOssSafetensorsTensorDescriptor> &tensors) {
  std::map<std::string, std::string> ordered;
  for (const auto &tensor : tensors)
    ordered.emplace(tensor.name,
                    tensor.dtype + ":" + tensor.logical_dtype);
  std::string canonical;
  for (const auto &[name, dtype] : ordered)
    canonical += name + "|" + dtype + "\n";
  return digest::lowercase_hex(digest::sha256(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t *>(canonical.data()),
      canonical.size())));
}

std::vector<GptOssSafetensorsTensorDescriptor>
parse_tensors(std::span<const std::uint8_t> bytes,
              const GptOssMxfp4InternalProfile &,
              std::string &header_digest, std::size_t &header_size_bytes) {
  safetensors::ParseOptions options;
  constexpr std::array<std::string_view, 2> allowed_dtypes{"U8", "BF16"};
  options.allowed_dtypes = allowed_dtypes;
  options.reject_duplicate_json_keys = true;
  options.require_exact_tensor_fields = true;
  options.require_nonempty_tensor_name = true;
  options.require_nonempty_shape = true;
  options.require_unsigned_array_values = true;
  options.reject_zero_dimensions = true;
  options.require_positive_tensor_extent = true;
  options.require_contiguous_complete_payload = true;
  options.require_nonempty_inventory = true;
  safetensors::ParsedContainer parsed;
  try {
    parsed = safetensors::parse_container(bytes, options);
  } catch (const safetensors::Error &error) {
    using enum safetensors::ErrorCode;
    const auto diagnostic = [&]() -> std::string_view {
      switch (error.code()) {
      case LengthFieldTruncated:
        return "Q1.3 Safetensors length field is truncated";
      case HeaderLengthInvalid:
        return "Q1.3 Safetensors header length is invalid";
      case HeaderOffsetOverflow:
        return "Q1.3 Safetensors header offset overflows";
      case HeaderTruncated:
        return "Q1.3 Safetensors header is truncated";
      case JsonDepthInvalid:
        return "Q1.3 Safetensors JSON depth is invalid";
      case DuplicateJsonKey:
        return "Q1.3 Safetensors duplicate JSON object key";
      case JsonMalformed:
        return "Q1.3 Safetensors header JSON is malformed";
      case RootNotObject:
        return "Q1.3 Safetensors root is not an object";
      case MetadataInvalid:
        return "Q1.3 Safetensors metadata entry is invalid";
      case MetadataValueNotString:
        return "Q1.3 Safetensors metadata value is not a string";
      case TensorEntryInvalid:
        return "Q1.3 Safetensors tensor entry is invalid";
      case DtypeUnsupported:
        return "Q1.3 Safetensors dtype is unsupported";
      case ShapeInvalid:
      case ShapeValueInvalid:
        return "Q1.3 Safetensors shape is invalid";
      case DataOffsetsInvalid:
      case DataOffsetValueInvalid:
        return "Q1.3 Safetensors data offsets are invalid";
      case ElementCountOverflow:
        return "Q1.3 Safetensors element count overflows";
      case TensorByteCountOverflow:
        return "Q1.3 Safetensors tensor byte count overflows";
      case TensorByteExtentMismatch:
        return "Q1.3 Safetensors tensor byte extent mismatch";
      case TensorOffsetOverflow:
        return "Q1.3 Safetensors tensor offset overflows";
      case TensorRangeOutsideFile:
        return "Q1.3 Safetensors tensor range is outside the file";
      case TensorRangesOverlap:
        return "Q1.3 Safetensors tensor ranges overlap";
      case PayloadGap:
        return "Q1.3 Safetensors data payload has an unowned gap";
      case PayloadExtentOverflow:
        return "Q1.3 Safetensors payload extent overflows";
      case PayloadNotFullyDescribed:
        return "Q1.3 Safetensors data payload is not fully described";
      case InventoryEmpty:
        return "Q1.3 Safetensors inventory is empty";
      case ViewOwnerInvalid:
      case ViewRangeInvalid:
        break;
      }
      return "Q1.3 Safetensors parser internal contract failed";
    }();
    throw std::invalid_argument(std::string(diagnostic));
  }
  const auto header_size = checked::try_narrow<std::size_t>(parsed.header_length);
  if (!header_size)
    throw std::invalid_argument("Q1.3 Safetensors header offset overflows");
  header_size_bytes = header_size.value();
  // Preserve the exact header digest for ordinary files, but never turn a
  // model-sized header into an implicit whole-payload verification pass.
  const auto header = bytes.subspan(8, header_size.value());
  if (header.size() < identity::kMaximumExactModelSourceComponentBytes)
    header_digest = digest::lowercase_hex(digest::sha256(header));
  else
    header_digest.clear();
  std::vector<GptOssSafetensorsTensorDescriptor> result;
  result.reserve(parsed.tensors.size());
  for (auto &tensor : parsed.tensors) {
    if (tensor.dtype != "U8" && tensor.dtype != "BF16")
      throw std::invalid_argument("Q1.3 Safetensors dtype is unsupported");
    const auto logical = logical_dtype(tensor.name, tensor.dtype);
    if (logical == "invalid")
      throw std::invalid_argument(
          "Q1.3 Safetensors tensor physical classification mismatch");
    const auto classification =
        tensor.name.ends_with(".blocks")
            ? GptOssSafetensorsPhysicalClass::Mxfp4Blocks
        : tensor.name.ends_with(".scales")
            ? GptOssSafetensorsPhysicalClass::Mxfp4Scales
            : GptOssSafetensorsPhysicalClass::Bf16;
    GptOssSafetensorsTensorDescriptor descriptor;
    static_cast<safetensors::TensorDescriptor &>(descriptor) =
        std::move(tensor);
    descriptor.logical_dtype = logical;
    descriptor.physical_format =
        classification == GptOssSafetensorsPhysicalClass::Bf16
            ? "bf16-le-v1"
            : "gpt-oss-mxfp4-v1";
    descriptor.classification = classification;
    result.push_back(std::move(descriptor));
  }
  return result;
}

GptOssSafetensorsTensorDescriptor
expected_bf16(std::string name, std::vector<std::uint64_t> shape) {
  GptOssSafetensorsTensorDescriptor result;
  result.name = std::move(name);
  result.dtype = "BF16";
  result.logical_dtype = "BF16";
  result.physical_format = "bf16-le-v1";
  result.classification = GptOssSafetensorsPhysicalClass::Bf16;
  result.shape = std::move(shape);
  return result;
}

std::vector<GptOssSafetensorsTensorDescriptor> official_bf16() {
  std::vector<GptOssSafetensorsTensorDescriptor> result;
  for (std::size_t layer = 0; layer < 24; ++layer) {
    const auto p = "block." + std::to_string(layer) + ".";
    result.push_back(expected_bf16(p + "attn.norm.scale", {2880}));
    result.push_back(expected_bf16(p + "attn.out.bias", {2880}));
    result.push_back(expected_bf16(p + "attn.out.weight", {2880, 4096}));
    result.push_back(expected_bf16(p + "attn.qkv.bias", {5120}));
    result.push_back(expected_bf16(p + "attn.qkv.weight", {5120, 2880}));
    result.push_back(expected_bf16(p + "attn.sinks", {64}));
    result.push_back(expected_bf16(p + "mlp.gate.bias", {32}));
    result.push_back(expected_bf16(p + "mlp.gate.weight", {32, 2880}));
    result.push_back(expected_bf16(p + "mlp.mlp1_bias", {32, 5760}));
    result.push_back(expected_bf16(p + "mlp.mlp2_bias", {32, 2880}));
    result.push_back(expected_bf16(p + "mlp.norm.scale", {2880}));
  }
  result.push_back(expected_bf16("embedding.weight", {201088, 2880}));
  result.push_back(expected_bf16("norm.scale", {2880}));
  result.push_back(expected_bf16("unembedding.weight", {201088, 2880}));
  return result;
}

GptOssMxfp4InternalProfile official_profile() {
  return {kOfficialFileSize,
          24,
          32,
          90,
          32,
          16,
          5760,
          2880,
          official_bf16(),
          true};
}

GptOssMxfp4InternalProfile test_profile(const GptOssMxfp4TestProfile &input) {
  if (!input.file_size || !input.layers || !input.experts ||
      !input.blocks_per_row || !input.values_per_block || !input.block_bytes ||
      !input.mlp1_output || !input.mlp2_output)
    throw std::invalid_argument("Q1.3 compact test profile is invalid");
  return {input.file_size,
          input.layers,
          input.experts,
          input.blocks_per_row,
          input.values_per_block,
          input.block_bytes,
          input.mlp1_output,
          input.mlp2_output,
          input.expected_bf16,
          false};
}

GptOssMxfp4InternalProfile
infer_profile(std::uint64_t file_size,
              const std::vector<GptOssSafetensorsTensorDescriptor> &tensors) {
  GptOssMxfp4InternalProfile result{};
  result.file_size = file_size;
  result.values_per_block = 32;
  result.block_bytes = 16;
  for (const auto &tensor : tensors) {
    if (tensor.classification == GptOssSafetensorsPhysicalClass::Bf16) {
      result.bf16.push_back(expected_bf16(tensor.name, tensor.shape));
      continue;
    }
    if (!tensor.name.starts_with("block.") ||
        !tensor.name.ends_with(".mlp.mlp1_weight.blocks"))
      continue;
    const auto number_begin = std::string_view(tensor.name).substr(6);
    const auto number_end = number_begin.find('.');
    std::size_t parsed = 0;
    const auto layer =
        std::stoull(std::string(number_begin.substr(0, number_end)), &parsed);
    if (parsed != number_end || tensor.shape.size() != 4 ||
        tensor.shape[3] != result.block_bytes)
      throw std::invalid_argument("Q1.3 packed expert geometry is invalid");
    result.layers =
        std::max(result.layers, static_cast<std::size_t>(layer + 1));
    if (!result.experts) {
      result.experts = tensor.shape[0];
      result.mlp1_output = tensor.shape[1];
      result.blocks_per_row = tensor.shape[2];
    } else if (result.experts != tensor.shape[0] ||
               result.mlp1_output != tensor.shape[1] ||
               result.blocks_per_row != tensor.shape[2]) {
      throw std::invalid_argument(
          "Q1.3 packed expert geometry is inconsistent");
    }
  }
  if (!result.layers || !result.experts || !result.mlp1_output ||
      !result.blocks_per_row)
    throw std::invalid_argument("Q1.3 packed expert inventory is incomplete");
  const auto mlp2_name = "block.0.mlp.mlp2_weight.blocks";
  const auto mlp2 =
      std::find_if(tensors.begin(), tensors.end(), [&](const auto &tensor) {
        return tensor.name == mlp2_name;
      });
  if (mlp2 == tensors.end() || mlp2->shape.size() != 4 ||
      mlp2->shape[0] != result.experts ||
      mlp2->shape[2] != result.blocks_per_row ||
      mlp2->shape[3] != result.block_bytes)
    throw std::invalid_argument("Q1.3 packed expert inventory is incomplete");
  result.mlp2_output = mlp2->shape[1];
  result.official = false;
  return result;
}

} // namespace

std::shared_ptr<const GptOssMxfp4PackedModelPackage>
load_q1_3_gpt_oss_mxfp4_packed_model_package_impl(
    const std::filesystem::path &path,
    const GptOssMxfp4InternalProfile &profile) {
  auto storage = std::make_shared<const file_io::ReadOnlyMappedFile>(
      path, "Q1.3 Safetensors source");
  const auto all_bytes = storage->bytes();
  if (profile.file_size && all_bytes.size() != profile.file_size)
    throw std::invalid_argument("Q1.3 authenticated source size mismatch");

  std::string header_digest;
  std::size_t header_size_bytes = 0;
  auto tensors =
      parse_tensors(all_bytes, profile, header_digest, header_size_bytes);
  const bool inferred_profile = profile.layers == 0;
  const auto effective =
      profile.layers ? profile : infer_profile(all_bytes.size(), tensors);
  if (effective.official && tensors.size() != 363)
    throw std::invalid_argument(
        "Q1.3 official tensor inventory count mismatch");

  std::map<std::string, std::size_t> indices;
  for (std::size_t i = 0; i < tensors.size(); ++i)
    if (!indices.emplace(tensors[i].name, i).second)
      throw std::invalid_argument("Q1.3 duplicate tensor identity");

  std::vector<std::size_t> bf16_indices;
  bf16_indices.reserve(effective.bf16.size());
  for (const auto &expected : effective.bf16) {
    const auto found = indices.find(expected.name);
    if (found == indices.end())
      throw std::invalid_argument("Q1.3 retained BF16 tensor is missing: " +
                                  expected.name);
    const auto &actual = tensors[found->second];
    if (actual.classification != GptOssSafetensorsPhysicalClass::Bf16 ||
        actual.shape != expected.shape)
      throw std::invalid_argument("Q1.3 retained BF16 tensor mismatch: " +
                                  expected.name);
    bf16_indices.push_back(found->second);
  }

  std::vector<GptOssMxfp4ExpertWeightDescriptor> pairs;
  pairs.reserve(effective.layers * 2);
  std::set<std::string> expected_names;
  for (const auto &tensor : effective.bf16)
    expected_names.insert(tensor.name);
  for (std::size_t layer = 0; layer < effective.layers; ++layer) {
    for (const auto &[projection, output] :
         std::array<std::pair<std::string_view, std::size_t>, 2>{
             {{"mlp1_weight", effective.mlp1_output},
              {"mlp2_weight", effective.mlp2_output}}}) {
      const auto base =
          "block." + std::to_string(layer) + ".mlp." + std::string(projection);
      const auto block_name = base + ".blocks";
      const auto scale_name = base + ".scales";
      expected_names.insert(block_name);
      expected_names.insert(scale_name);
      const auto block_it = indices.find(block_name);
      const auto scale_it = indices.find(scale_name);
      if (block_it == indices.end() || scale_it == indices.end())
        throw std::invalid_argument("Q1.3 MXFP4 tensor partner is missing: " +
                                    base);
      const auto &blocks = tensors[block_it->second];
      const auto &scales = tensors[scale_it->second];
      const std::vector<std::uint64_t> expected_blocks{
          effective.experts, output, effective.blocks_per_row,
          effective.block_bytes};
      const std::vector<std::uint64_t> expected_scales{
          effective.experts, output, effective.blocks_per_row};
      if (blocks.classification !=
              GptOssSafetensorsPhysicalClass::Mxfp4Blocks ||
          scales.classification !=
              GptOssSafetensorsPhysicalClass::Mxfp4Scales ||
          blocks.shape != expected_blocks || scales.shape != expected_scales)
        throw std::invalid_argument("Q1.3 MXFP4 tensor pair mismatch: " + base);
      const auto logical_k =
          checked_multiply(effective.blocks_per_row, effective.values_per_block,
                           "Q1.3 MXFP4 logical K overflows");
      const auto block_stride =
          checked_multiply(effective.blocks_per_row, effective.block_bytes,
                           "Q1.3 MXFP4 block row stride overflows");
      const auto row_count = checked_multiply(
          effective.experts, output, "Q1.3 MXFP4 row count overflows");
      const auto represented_rows = checked::try_narrow<std::size_t>(row_count);
      const auto represented_logical_k =
          checked::try_narrow<std::size_t>(logical_k);
      const auto represented_block_stride =
          checked::try_narrow<std::size_t>(block_stride);
      if (!represented_rows || !represented_logical_k ||
          !represented_block_stride)
        throw std::invalid_argument("Q1.3 MXFP4 geometry is not representable");
      pairs.push_back(
          {base, layer, std::string(projection), effective.experts, output,
           {represented_rows.value(), represented_logical_k.value(),
            effective.blocks_per_row,
            effective.values_per_block, effective.block_bytes,
            represented_block_stride.value(), effective.blocks_per_row},
           "gpt-oss-mxfp4-v1", nullptr, nullptr});
    }
  }
  if (expected_names.size() != tensors.size())
    throw std::invalid_argument("Q1.3 tensor inventory has an extra entry");

  auto package = std::shared_ptr<GptOssMxfp4PackedModelPackage>(
      new GptOssMxfp4PackedModelPackage());
  package->storage_ = bytes::try_immutable_byte_view(
      std::static_pointer_cast<const void>(storage), all_bytes,
      bytes::try_byte_range(0, all_bytes.size()).value()).value();
  package->tensors_ = std::move(tensors);
  package->tensor_indices_ = std::move(indices);
  package->expert_weights_ = std::move(pairs);
  package->bf16_tensors_.reserve(bf16_indices.size());
  for (const auto index : bf16_indices)
    package->bf16_tensors_.push_back(&package->tensors_[index]);
  for (auto &pair : package->expert_weights_) {
    pair.blocks =
        &package->tensors_[package->tensor_indices_.at(pair.name + ".blocks")];
    pair.scales =
        &package->tensors_[package->tensor_indices_.at(pair.name + ".scales")];
    (void)package->physical_view(pair);
  }
  auto &cap = package->capability_;
  cap.capability_id = effective.official ? std::string(kOfficialCapabilityId)
                      : inferred_profile ? "safetensors-gpt-oss-mxfp4-v1"
                                         : "q1.3-compact-parser-test-only";
  cap.repository = effective.official ? "openai/gpt-oss-20b"
                   : inferred_profile ? ""
                                      : "test fixture";
  cap.source_revision = effective.official ? std::string(kOfficialRevision)
                        : inferred_profile ? ""
                                           : "test";
  cap.source_file = effective.official ? "original/model.safetensors"
                                       : path.filename().string();
  cap.header_sha256 = header_digest;
  cap.logical_dtype_identity_sha256 = dtype_identity(package->tensors_);
  cap.canonical_inventory_sha256 = inventory_identity(package->tensors_);
  cap.source_file_bytes = all_bytes.size();
  identity::LoadedSourceIdentityBuilder source_identity(
      "gpt-oss-mxfp4-structural-source-v1");
  if (!cap.header_sha256.empty()) {
    source_identity.record("header-sha256", cap.header_sha256);
  } else {
    source_identity.record_bounded_sample(
        "header", all_bytes.subspan(8, header_size_bytes));
  }
  source_identity.record("logical-dtypes", cap.logical_dtype_identity_sha256);
  source_identity.record("inventory", cap.canonical_inventory_sha256);
  source_identity.record("file-bytes", std::to_string(cap.source_file_bytes));
  source_identity.record_bounded_sample("retained-file", all_bytes);
  cap.source_identity = source_identity.finish();
  cap.tensor_count = package->tensors_.size();
  cap.mxfp4_pair_count = package->expert_weights_.size();
  cap.retained_bf16_tensor_count = package->bf16_tensors_.size();
  for (const auto &tensor : package->tensors_) {
    cap.data_payload_bytes += tensor.byte_size;
    if (tensor.classification == GptOssSafetensorsPhysicalClass::Mxfp4Blocks) {
      ++cap.mxfp4_block_tensor_count;
      cap.mxfp4_block_bytes += tensor.byte_size;
    } else if (tensor.classification ==
               GptOssSafetensorsPhysicalClass::Mxfp4Scales) {
      ++cap.mxfp4_scale_tensor_count;
      cap.mxfp4_scale_bytes += tensor.byte_size;
    } else {
      cap.retained_bf16_bytes += tensor.byte_size;
    }
  }
  cap.mxfp4_physical_bytes = cap.mxfp4_block_bytes + cap.mxfp4_scale_bytes;
  if (effective.official &&
      (cap.mxfp4_block_tensor_count != 48 ||
       cap.mxfp4_scale_tensor_count != 48 || cap.mxfp4_pair_count != 48 ||
       cap.retained_bf16_tensor_count != 267 ||
       cap.mxfp4_block_bytes != 9555148800ULL ||
       cap.mxfp4_scale_bytes != 597196800ULL ||
       cap.mxfp4_physical_bytes != 10152345600ULL ||
       cap.retained_bf16_bytes != 3608919168ULL ||
       cap.data_payload_bytes != 13761264768ULL))
    throw std::invalid_argument(
        "Q1.3 official physical inventory totals mismatch");
  return package;
}

const GptOssMxfp4CapabilitySnapshot &
GptOssMxfp4PackedModelPackage::capability() const noexcept {
  return capability_;
}

const std::vector<GptOssSafetensorsTensorDescriptor> &
GptOssMxfp4PackedModelPackage::tensors() const noexcept {
  return tensors_;
}

const std::vector<const GptOssSafetensorsTensorDescriptor *> &
GptOssMxfp4PackedModelPackage::bf16_tensors() const noexcept {
  return bf16_tensors_;
}

const std::vector<GptOssMxfp4ExpertWeightDescriptor> &
GptOssMxfp4PackedModelPackage::expert_weights() const noexcept {
  return expert_weights_;
}

const GptOssSafetensorsTensorDescriptor &
GptOssMxfp4PackedModelPackage::tensor(const std::string &name) const {
  return tensors_.at(tensor_indices_.at(name));
}

safetensors::ImmutableByteView GptOssMxfp4PackedModelPackage::bytes(
    const GptOssSafetensorsTensorDescriptor &tensor) const {
  const auto found = tensor_indices_.find(tensor.name);
  if (found == tensor_indices_.end() || &tensors_[found->second] != &tensor)
    throw std::invalid_argument(
        "Q1.3 tensor descriptor does not belong to this package");
  if (tensor.file_offset > storage_.bytes().size() ||
      tensor.byte_size > storage_.bytes().size() - tensor.file_offset)
    throw std::logic_error("Q1.3 authenticated tensor range escaped storage");
  return safetensors::make_immutable_view(
      storage_.owner(), storage_.bytes(), tensor);
}

mxfp4::PhysicalView GptOssMxfp4PackedModelPackage::physical_view(
    const GptOssMxfp4ExpertWeightDescriptor &weight) const {
  const auto found = std::find_if(
      expert_weights_.begin(), expert_weights_.end(),
      [&weight](const auto &candidate) { return &candidate == &weight; });
  if (found == expert_weights_.end() || !weight.blocks || !weight.scales)
    throw std::invalid_argument(
        "Q1.3 MXFP4 descriptor does not belong to this package");
  return mxfp4::make_physical_view(bytes(*weight.blocks), bytes(*weight.scales),
                                   weight.physical);
}

const void *GptOssMxfp4PackedModelPackage::storage_identity() const noexcept {
  return storage_.storage_identity();
}

std::shared_ptr<const GptOssMxfp4PackedModelPackage>
load_q1_3_gpt_oss_mxfp4_packed_model_package(
    const std::filesystem::path &path) {
  return load_q1_3_gpt_oss_mxfp4_packed_model_package_impl(
      path, GptOssMxfp4InternalProfile{});
}

void verify_q1_3_gpt_oss_frozen_profile(const std::filesystem::path &path) {
  const auto production = official_profile();
  nlohmann::json document;
  try {
    std::ifstream input(path);
    if (!input)
      frozen_profile_mismatch();
    input >> document;
  } catch (const std::invalid_argument &) {
    throw;
  } catch (...) {
    frozen_profile_mismatch();
  }

  if (!document.is_object() || !document.contains("profiles") ||
      !document.contains("physical_formats"))
    frozen_profile_mismatch();
  const auto &profile = find_unique_named_entry(
      document["profiles"], "capability_id", kOfficialCapabilityId);
  require_json_value(profile, "capability_id",
                     std::string(kOfficialCapabilityId));

  if (!profile.contains("checkpoint") ||
      !profile.contains("inventory_identity") ||
      !profile.contains("inventory_groups"))
    frozen_profile_mismatch();
  const auto &checkpoint = profile["checkpoint"];
  require_json_value(checkpoint, "size", production.file_size);
  require_json_value(checkpoint, "header_length", kOfficialHeaderLength);

  const auto &identity = profile["inventory_identity"];
  require_json_value(identity, "tensor_count",
                     production.layers * 4 + production.bf16.size());

  auto bf16_count = [&](bool layer_local) {
    return static_cast<std::uint64_t>(
        std::count_if(production.bf16.begin(), production.bf16.end(),
                      [&](const auto &tensor) {
                        return tensor.name.starts_with("block.") == layer_local;
                      }));
  };
  auto bf16_shape_rules = [&](std::initializer_list<std::string_view> names) {
    nlohmann::json rules = nlohmann::json::array();
    for (const auto name : names) {
      const auto found =
          std::find_if(production.bf16.begin(), production.bf16.end(),
                       [&](const auto &tensor) { return tensor.name == name; });
      if (found == production.bf16.end())
        frozen_profile_mismatch();
      rules.push_back(found->shape);
    }
    return rules;
  };
  const auto layer_bf16_count = bf16_count(true);
  const auto global_bf16_count = bf16_count(false);
  const auto layer_bf16_shapes = bf16_shape_rules(
      {"block.0.attn.norm.scale", "block.0.attn.out.weight",
       "block.0.attn.qkv.bias", "block.0.attn.qkv.weight", "block.0.attn.sinks",
       "block.0.mlp.gate.bias", "block.0.mlp.gate.weight",
       "block.0.mlp.mlp1_bias", "block.0.mlp.mlp2_bias"});
  const auto global_bf16_shapes =
      bf16_shape_rules({"embedding.weight", "norm.scale"});

  const auto &groups = profile["inventory_groups"];
  if (!groups.is_array() || groups.size() != 4)
    frozen_profile_mismatch();
  verify_frozen_inventory_group(
      groups, "block.{0..23}.mlp.{mlp1_weight,mlp2_weight}.blocks",
      production.layers * 2,
      nlohmann::json::array(
          {nlohmann::json::array({production.experts, production.mlp1_output,
                                  production.blocks_per_row,
                                  production.block_bytes}),
           nlohmann::json::array({production.experts, production.mlp2_output,
                                  production.blocks_per_row,
                                  production.block_bytes})}),
      "gpt-oss-mxfp4-v1");
  verify_frozen_inventory_group(
      groups, "block.{0..23}.mlp.{mlp1_weight,mlp2_weight}.scales",
      production.layers * 2,
      nlohmann::json::array(
          {nlohmann::json::array({production.experts, production.mlp1_output,
                                  production.blocks_per_row}),
           nlohmann::json::array({production.experts, production.mlp2_output,
                                  production.blocks_per_row})}),
      "gpt-oss-mxfp4-v1");
  verify_frozen_inventory_group(
      groups,
      "block.{0..23}.{attn.norm.scale,attn.out.bias,attn.out.weight,"
      "attn.qkv.bias,attn.qkv.weight,attn.sinks,mlp.gate.bias,"
      "mlp.gate.weight,mlp.mlp1_bias,mlp.mlp2_bias,mlp.norm.scale}",
      layer_bf16_count, layer_bf16_shapes, "bf16-le-v1");
  verify_frozen_inventory_group(
      groups, "{embedding.weight,norm.scale,unembedding.weight}",
      global_bf16_count, global_bf16_shapes, "bf16-le-v1");
  require_json_value(profile, "required_physical_formats",
                     nlohmann::json::array({"gpt-oss-mxfp4-v1", "bf16-le-v1"}));

  const auto &mxfp4 = find_unique_named_entry(document["physical_formats"],
                                              "id", "gpt-oss-mxfp4-v1");
  require_json_value(mxfp4, "container_dtype",
                     "Safetensors U8 pair with FP4/UE8 logical types");
  require_json_value(mxfp4, "block_values", production.values_per_block);
  require_json_value(mxfp4, "encoded_bytes", production.block_bytes + 1);
  const auto &bf16 =
      find_unique_named_entry(document["physical_formats"], "id", "bf16-le-v1");
  require_json_value(bf16, "container_dtype", "GGML BF16 or Safetensors BF16");
  require_json_value(bf16, "block_values", 1);
  require_json_value(bf16, "encoded_bytes", 2);
}

std::shared_ptr<const GptOssMxfp4PackedModelPackage>
load_q1_3_gpt_oss_mxfp4_packed_model_package_for_testing(
    const std::filesystem::path &path, const GptOssMxfp4TestProfile &profile) {
  return load_q1_3_gpt_oss_mxfp4_packed_model_package_impl(
      path, test_profile(profile));
}

} // namespace vulformer
