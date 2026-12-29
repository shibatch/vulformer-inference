#include "core/json/json_document.hpp"
#include "format/safetensors/safetensors.hpp"

#include "core/bytes/little_endian.hpp"
#include "core/checked/checked.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <utility>

#include <nlohmann/json.hpp>

namespace vulformer::safetensors {
namespace {

[[noreturn]] void fail(ErrorCode code, std::string diagnostic,
                       std::string tensor_name = {}, std::string dtype = {}) {
  throw Error(code, std::move(diagnostic), std::move(tensor_name),
              std::move(dtype));
}

std::uint64_t add(std::uint64_t left, std::uint64_t right, ErrorCode code,
                  std::string_view diagnostic) {
  const auto result = checked::try_add(left, right);
  if (!result)
    fail(code, std::string(diagnostic));
  return result.value();
}

std::uint64_t multiply(std::uint64_t left, std::uint64_t right, ErrorCode code,
                       std::string_view diagnostic,
                       std::string_view tensor_name) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    fail(code, std::string(diagnostic), std::string(tensor_name));
  return result.value();
}

std::vector<std::uint64_t> unsigned_array(const nlohmann::json &value,
                                          ErrorCode code, ErrorCode value_code,
                                          std::string_view diagnostic,
                                          std::string_view tensor_name,
                                          bool require_nonempty,
                                          bool require_unsigned_values) {
  if (!value.is_array() || (require_nonempty && value.empty()))
    fail(code, std::string(diagnostic), std::string(tensor_name));
  std::vector<std::uint64_t> result;
  result.reserve(value.size());
  for (const auto &entry : value) {
    if (require_unsigned_values) {
      if (!entry.is_number_unsigned())
        fail(value_code, std::string(diagnostic), std::string(tensor_name));
      result.push_back(entry.get<std::uint64_t>());
      continue;
    }
    try {
      result.push_back(entry.get<std::uint64_t>());
    } catch (const nlohmann::json::exception &error) {
      fail(value_code, error.what(), std::string(tensor_name));
    }
  }
  return result;
}

} // namespace

Error::Error(ErrorCode code, std::string diagnostic, std::string tensor_name,
             std::string dtype)
    : std::invalid_argument(std::move(diagnostic)), code_(code),
      tensor_name_(std::move(tensor_name)), dtype_(std::move(dtype)) {}

ErrorCode Error::code() const noexcept { return code_; }
const std::string &Error::tensor_name() const noexcept { return tensor_name_; }
const std::string &Error::dtype() const noexcept { return dtype_; }

std::size_t element_bytes(std::string_view dtype) {
  if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" || dtype == "F8_E5M2" ||
      dtype == "F8_E4M3FN" || dtype == "F8_E4M3FNUZ" || dtype == "F8_E5M2FNUZ")
    return 1;
  if (dtype == "U16" || dtype == "I16" || dtype == "F16" || dtype == "BF16")
    return 2;
  if (dtype == "U32" || dtype == "I32" || dtype == "F32")
    return 4;
  if (dtype == "U64" || dtype == "I64" || dtype == "F64")
    return 8;
  fail(ErrorCode::DtypeUnsupported, "unsupported safetensors dtype", {},
       std::string(dtype));
}

// Preserve format-specific diagnostics while the format-neutral JSON owner
// handles syntax and duplicate-key policy for every consumer.
nlohmann::json parse_json(std::string_view header, bool reject_duplicate_keys) {
  try {
    return json::read(header, reject_duplicate_keys);
  } catch (const json::ReadError &error) {
    const auto code = error.failure() == json::ReadFailure::DuplicateKey
        ? ErrorCode::DuplicateJsonKey
        : error.failure() == json::ReadFailure::NestingLimit
            ? ErrorCode::JsonDepthInvalid : ErrorCode::JsonMalformed;
    if (code == ErrorCode::DuplicateJsonKey)
      fail(code, "safetensors duplicate JSON object key");
    if (code == ErrorCode::JsonDepthInvalid)
      fail(code, "safetensors JSON depth is invalid");
    fail(code, error.what());
  }
}

std::vector<TensorDescriptor> parse_header(const nlohmann::json &root,
                                           std::uint64_t data_start,
                                           std::uint64_t file_size,
                                           const ParseOptions &options) {
  if (!root.is_object())
    fail(ErrorCode::RootNotObject, "safetensors root is not an object");
  std::vector<TensorDescriptor> result;
  result.reserve(root.size());
  std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
  for (const auto &[name, entry] : root.items()) {
    if (name == "__metadata__") {
      if (!entry.is_object())
        fail(ErrorCode::MetadataInvalid,
             "safetensors metadata entry is invalid");
      for (const auto &[metadata_name, metadata_value] : entry.items()) {
        (void)metadata_name;
        if (!metadata_value.is_string())
          fail(ErrorCode::MetadataValueNotString,
               "safetensors metadata value is not a string");
      }
      continue;
    }
    if ((options.require_nonempty_tensor_name && name.empty()) ||
        !entry.is_object() ||
        (options.require_exact_tensor_fields && entry.size() != 3) ||
        !entry.contains("dtype") || !entry.at("dtype").is_string() ||
        !entry.contains("shape") || !entry.at("shape").is_array() ||
        !entry.contains("data_offsets") || !entry.at("data_offsets").is_array())
      fail(ErrorCode::TensorEntryInvalid, "safetensors tensor entry is invalid",
           name);

    const auto dtype = entry.at("dtype").get<std::string>();
    if (!options.allowed_dtypes.empty() &&
        std::find(options.allowed_dtypes.begin(), options.allowed_dtypes.end(),
                  dtype) == options.allowed_dtypes.end())
      fail(ErrorCode::DtypeUnsupported, "safetensors dtype is unsupported",
           name, dtype);
    const auto width = [&] {
      try {
        return element_bytes(dtype);
      } catch (const Error &error) {
        if (error.code() == ErrorCode::DtypeUnsupported)
          fail(ErrorCode::DtypeUnsupported, "safetensors dtype is unsupported",
               name, dtype);
        throw;
      }
    }();
    auto shape = unsigned_array(
        entry.at("shape"), ErrorCode::ShapeInvalid,
        ErrorCode::ShapeValueInvalid, "safetensors shape is invalid", name,
        options.require_nonempty_shape, options.require_unsigned_array_values);
    if (options.reject_zero_dimensions &&
        std::find(shape.begin(), shape.end(), 0) != shape.end())
      fail(ErrorCode::ShapeInvalid, "safetensors shape is invalid", name);
    auto offsets =
        unsigned_array(entry.at("data_offsets"), ErrorCode::DataOffsetsInvalid,
                       ErrorCode::DataOffsetValueInvalid,
                       "safetensors data offsets are invalid", name, true,
                       options.require_unsigned_array_values);
    if (offsets.size() != 2 || offsets[0] > offsets[1] ||
        (options.require_positive_tensor_extent && offsets[0] == offsets[1]))
      fail(ErrorCode::DataOffsetsInvalid,
           "safetensors data offsets are invalid", name);

    std::uint64_t elements = 1;
    for (const auto dimension : shape)
      elements = multiply(elements, dimension, ErrorCode::ElementCountOverflow,
                          "safetensors element count overflows", name);
    const auto expected_bytes =
        multiply(elements, width, ErrorCode::TensorByteCountOverflow,
                 "safetensors tensor byte count overflows", name);
    if (offsets[1] - offsets[0] != expected_bytes)
      fail(ErrorCode::TensorByteExtentMismatch,
           "safetensors tensor byte extent mismatch", name);
    const auto file_start =
        add(data_start, offsets[0], ErrorCode::TensorOffsetOverflow,
            "safetensors tensor offset overflows");
    const auto file_end =
        add(data_start, offsets[1], ErrorCode::TensorOffsetOverflow,
            "safetensors tensor offset overflows");
    if (file_end > file_size)
      fail(ErrorCode::TensorRangeOutsideFile,
           "safetensors tensor range is outside the file", name);
    result.push_back({name, dtype, std::move(shape), offsets[0], file_start,
                      expected_bytes});
    ranges.emplace_back(offsets[0], offsets[1]);
  }
  if (options.require_nonempty_inventory && result.empty())
    fail(ErrorCode::InventoryEmpty, "safetensors inventory is empty");
  if (options.require_contiguous_complete_payload) {
    std::sort(ranges.begin(), ranges.end());
    std::uint64_t cursor = 0;
    for (const auto &[begin, end] : ranges) {
      if (begin != cursor)
        fail(begin < cursor ? ErrorCode::TensorRangesOverlap
                            : ErrorCode::PayloadGap,
             begin < cursor ? "safetensors tensor ranges overlap"
                            : "safetensors data payload has an unowned gap");
      cursor = end;
    }
    if (add(data_start, cursor, ErrorCode::PayloadExtentOverflow,
            "safetensors payload extent overflows") != file_size)
      fail(ErrorCode::PayloadNotFullyDescribed,
           "safetensors data payload is not fully described");
  }
  return result;
}

ParsedContainer parse_container(std::span<const std::uint8_t> bytes,
                                const ParseOptions &options) {
  const auto decoded = vulformer::bytes::try_load_little_u64(bytes);
  if (!decoded)
    fail(ErrorCode::LengthFieldTruncated,
         "safetensors length field is truncated");
  const auto header_length = decoded.value();
  if (header_length == 0)
    fail(ErrorCode::HeaderLengthInvalid,
         "safetensors header length is invalid");
  const auto data_start = add(8, header_length, ErrorCode::HeaderOffsetOverflow,
                              "safetensors header offset overflows");
  if (data_start > bytes.size())
    fail(ErrorCode::HeaderTruncated, "safetensors header is truncated");
  const auto represented_header =
      checked::try_narrow<std::size_t>(header_length);
  if (!represented_header)
    fail(ErrorCode::HeaderOffsetOverflow,
         "safetensors header offset overflows");
  const auto header = bytes.subspan(8, represented_header.value());
  const std::string_view header_text(
      reinterpret_cast<const char *>(header.data()), header.size());
  const auto root = parse_json(header_text, options.reject_duplicate_json_keys);
  return {header_length, data_start,
          parse_header(root, data_start, bytes.size(), options)};
}

ImmutableByteView
make_immutable_view(std::shared_ptr<const void> owner,
                    std::span<const std::uint8_t> complete_storage,
                    const TensorDescriptor &descriptor) {
  if (!owner)
    fail(ErrorCode::ViewOwnerInvalid,
         "safetensors immutable view owner is invalid", descriptor.name);
  const auto range =
      bytes::try_byte_range(descriptor.file_offset, descriptor.byte_size);
  if (!range)
    fail(ErrorCode::ViewRangeInvalid,
         "safetensors immutable view range is invalid", descriptor.name);
  auto view = bytes::try_immutable_byte_view(std::move(owner), complete_storage,
                                             range.value());
  if (!view)
    fail(ErrorCode::ViewRangeInvalid,
         "safetensors immutable view range is invalid", descriptor.name);
  return std::move(view).value();
}

} // namespace vulformer::safetensors
