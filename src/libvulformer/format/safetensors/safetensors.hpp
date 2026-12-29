#pragma once

#include "core/bytes/byte_range.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json_fwd.hpp>

namespace vulformer::safetensors {

enum class ErrorCode {
  LengthFieldTruncated,
  HeaderLengthInvalid,
  HeaderOffsetOverflow,
  HeaderTruncated,
  JsonDepthInvalid,
  DuplicateJsonKey,
  JsonMalformed,
  RootNotObject,
  MetadataInvalid,
  MetadataValueNotString,
  TensorEntryInvalid,
  DtypeUnsupported,
  ShapeInvalid,
  ShapeValueInvalid,
  DataOffsetsInvalid,
  DataOffsetValueInvalid,
  ElementCountOverflow,
  TensorByteCountOverflow,
  TensorByteExtentMismatch,
  TensorOffsetOverflow,
  TensorRangeOutsideFile,
  TensorRangesOverlap,
  PayloadGap,
  PayloadExtentOverflow,
  PayloadNotFullyDescribed,
  InventoryEmpty,
  ViewOwnerInvalid,
  ViewRangeInvalid,
};

class Error final : public std::invalid_argument {
public:
  Error(ErrorCode code, std::string diagnostic, std::string tensor_name = {},
        std::string dtype = {});

  ErrorCode code() const noexcept;
  const std::string &tensor_name() const noexcept;
  const std::string &dtype() const noexcept;

private:
  ErrorCode code_;
  std::string tensor_name_;
  std::string dtype_;
};

struct TensorDescriptor {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::uint64_t data_offset = 0;
  std::uint64_t file_offset = 0;
  std::uint64_t byte_size = 0;
};

struct ParseOptions {
  std::span<const std::string_view> allowed_dtypes;
  bool reject_duplicate_json_keys = false;
  bool require_exact_tensor_fields = false;
  bool require_nonempty_tensor_name = false;
  bool require_nonempty_shape = false;
  bool require_unsigned_array_values = true;
  bool reject_zero_dimensions = false;
  bool require_positive_tensor_extent = false;
  bool require_contiguous_complete_payload = false;
  bool require_nonempty_inventory = false;
};

struct ParsedContainer {
  std::uint64_t header_length = 0;
  std::uint64_t data_start = 0;
  std::vector<TensorDescriptor> tensors;
};

std::size_t element_bytes(std::string_view dtype);

nlohmann::json parse_json(std::string_view header, bool reject_duplicate_keys);

std::vector<TensorDescriptor> parse_header(const nlohmann::json &root,
                                           std::uint64_t data_start,
                                           std::uint64_t file_size,
                                           const ParseOptions &options = {});

ParsedContainer parse_container(std::span<const std::uint8_t> bytes,
                                const ParseOptions &options = {});

using ImmutableByteView = bytes::ImmutableByteView;

ImmutableByteView
make_immutable_view(std::shared_ptr<const void> owner,
                    std::span<const std::uint8_t> complete_storage,
                    const TensorDescriptor &descriptor);

} // namespace vulformer::safetensors
