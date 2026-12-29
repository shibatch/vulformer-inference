#pragma once

#include "core/bytes/byte_range.hpp"

#include <cstdint>
#include <iosfwd>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace vulformer::gguf {

class DocumentTestAccess;

struct TensorTypeGeometry {
  std::uint64_t block_values = 0;
  std::uint64_t block_bytes = 0;
  std::string_view physical_format;
  bool retained_floating = false;
};

class Document final {
public:
  enum class Type : std::uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
  };

  struct MetadataValue {
    Type type;
    std::variant<std::uint8_t, std::int8_t, std::uint16_t, std::int16_t,
                 std::uint32_t, std::int32_t, float, bool, std::string,
                 std::vector<MetadataValue>, std::uint64_t, std::int64_t,
                 double>
        value;

    bool operator==(const MetadataValue &) const = default;
  };

  struct TensorInfo {
    std::string name;
    std::uint32_t n_dims = 0;
    std::vector<std::uint64_t> dims;
    std::uint32_t type = 0;
    std::uint64_t offset = 0;
    std::uint64_t byte_size = 0;
    std::uint64_t absolute_offset = 0;

    bool operator==(const TensorInfo &) const = default;
  };

  bool load(const std::string &file_path);
  bool load_header(const std::string &file_path);
  bool load(std::shared_ptr<const std::vector<std::uint8_t>> file_bytes,
            std::string source_identity = {});
  bool load(bytes::ImmutableByteView file_bytes,
            std::string source_identity = {});

  const std::map<std::string, MetadataValue> &get_metadata() const noexcept {
    return metadata_;
  }
  const std::map<std::string, TensorInfo> &get_tensors() const noexcept {
    return tensors_;
  }
  std::uint64_t get_tensor_byte_size(const TensorInfo &info) const;
  bool read_tensor_data(const std::string &name,
                        std::vector<std::uint8_t> &data);
  bytes::ImmutableByteView retained_tensor_view(const TensorInfo &info) const;
  bool tensor_ranges_are_disjoint(
      std::span<const TensorInfo *const> tensors) const;
  std::uint64_t get_file_size() const noexcept { return file_size_; }
  std::uint64_t get_data_offset() const noexcept { return data_offset_; }
  std::uint64_t get_alignment() const noexcept { return alignment_; }
  const std::shared_ptr<const std::vector<std::uint8_t>> &
  get_file_bytes() const noexcept {
    return file_bytes_;
  }
  const bytes::ImmutableByteView &get_file_view() const noexcept {
    return file_view_;
  }

  static constexpr std::optional<TensorTypeGeometry>
  tensor_type_geometry(std::uint32_t type) noexcept {
    switch (type) {
    case 0: return TensorTypeGeometry{1, 4, "f32-le-v1", true};
    case 1: return TensorTypeGeometry{1, 2, "gguf-f16-le-v1", false};
    case 2: return TensorTypeGeometry{32, 18, "gguf-q4-0-b10079", false};
    case 3: return TensorTypeGeometry{32, 20, "gguf-q4-1-b10079", false};
    case 6: return TensorTypeGeometry{32, 22, "gguf-q5-0-b10079", false};
    case 7: return TensorTypeGeometry{32, 24, "gguf-q5-1-b10079", false};
    case 8: return TensorTypeGeometry{32, 34, "gguf-q8-0-b10079", false};
    case 9: return TensorTypeGeometry{32, 36, "gguf-q8-1-b10079", false};
    case 10: return TensorTypeGeometry{256, 84, "gguf-q2-k-b10079", false};
    case 11: return TensorTypeGeometry{256, 110, "gguf-q3-k-b10079", false};
    case 12: return TensorTypeGeometry{256, 144, "gguf-q4-k-b10079", false};
    case 13: return TensorTypeGeometry{256, 176, "gguf-q5-k-b10079", false};
    case 14: return TensorTypeGeometry{256, 210, "gguf-q6-k-b10079", false};
    case 15: return TensorTypeGeometry{256, 292, "gguf-q8-k-b10079", false};
    case 16: return TensorTypeGeometry{256, 66, "gguf-iq2-xxs", false};
    case 17: return TensorTypeGeometry{256, 74, "gguf-iq2-xs", false};
    case 18: return TensorTypeGeometry{256, 98, "gguf-iq3-xxs", false};
    case 19: return TensorTypeGeometry{256, 50, "gguf-iq1-s", false};
    case 20: return TensorTypeGeometry{32, 18, "gguf-iq4-nl", false};
    case 21: return TensorTypeGeometry{256, 110, "gguf-iq3-s", false};
    case 22: return TensorTypeGeometry{256, 82, "gguf-iq2-s", false};
    case 23: return TensorTypeGeometry{256, 136, "gguf-iq4-xs", false};
    case 24: return TensorTypeGeometry{1, 1, "gguf-i8", false};
    case 25: return TensorTypeGeometry{1, 2, "gguf-i16", false};
    case 26: return TensorTypeGeometry{1, 4, "gguf-i32", false};
    case 27: return TensorTypeGeometry{1, 8, "gguf-i64", false};
    case 28: return TensorTypeGeometry{1, 8, "gguf-f64", false};
    case 29: return TensorTypeGeometry{256, 56, "gguf-iq1-m", false};
    case 30: return TensorTypeGeometry{1, 2, "gguf-bf16-le-v1", false};
    case 34: return TensorTypeGeometry{256, 54, "gguf-tq1-0", false};
    case 35: return TensorTypeGeometry{256, 66, "gguf-tq2-0", false};
    case 39: return TensorTypeGeometry{32, 17, "gguf-iq4-nl-4-4", false};
    case 40: return TensorTypeGeometry{64, 36, "gguf-nvfp4", false};
    case 41: return TensorTypeGeometry{128, 18, "gguf-q1-0", false};
    case 42: return TensorTypeGeometry{64, 18, "gguf-q2-0", false};
    default: return std::nullopt;
    }
  }

  template <typename T>
  const T *get_metadata_value(const std::string &key) const {
    const auto found = metadata_.find(key);
    if (found == metadata_.end())
      return nullptr;
    return std::get_if<T>(&found->second.value);
  }

  std::int64_t get_int(const std::string &key,
                       std::int64_t default_value = 0) const {
    const auto found = metadata_.find(key);
    if (found == metadata_.end())
      return default_value;
    const auto &value = found->second.value;
    if (const auto *p = std::get_if<std::uint32_t>(&value))
      return *p;
    if (const auto *p = std::get_if<std::int32_t>(&value))
      return *p;
    if (const auto *p = std::get_if<std::uint64_t>(&value))
      return static_cast<std::int64_t>(*p);
    if (const auto *p = std::get_if<std::int64_t>(&value))
      return *p;
    if (const auto *p = std::get_if<std::uint8_t>(&value))
      return *p;
    if (const auto *p = std::get_if<std::int8_t>(&value))
      return *p;
    if (const auto *p = std::get_if<std::uint16_t>(&value))
      return *p;
    if (const auto *p = std::get_if<std::int16_t>(&value))
      return *p;
    return default_value;
  }

  float get_float(const std::string &key, float default_value = 0.0F) const {
    const auto found = metadata_.find(key);
    if (found == metadata_.end())
      return default_value;
    const auto &value = found->second.value;
    if (const auto *p = std::get_if<float>(&value))
      return *p;
    if (const auto *p = std::get_if<double>(&value))
      return static_cast<float>(*p);
    return default_value;
  }

  std::size_t get_array_size(const std::string &key) const {
    const auto found = metadata_.find(key);
    if (found == metadata_.end() || found->second.type != Type::ARRAY)
      return 0;
    return std::get<std::vector<MetadataValue>>(found->second.value).size();
  }

private:
  friend class DocumentTestAccess;

  bool parse(std::istream &input, std::uint64_t parsed_file_size,
             std::shared_ptr<const std::vector<std::uint8_t>> parsed_file_bytes,
             bytes::ImmutableByteView parsed_file_view,
             std::string source_identity);

  std::string source_identity_;
  std::uint32_t version_ = 0;
  std::map<std::string, MetadataValue> metadata_;
  std::map<std::string, TensorInfo> tensors_;
  std::uint64_t file_size_ = 0;
  std::uint64_t data_offset_ = 0;
  std::uint64_t alignment_ = 0;
  std::shared_ptr<const std::vector<std::uint8_t>> file_bytes_;
  bytes::ImmutableByteView file_view_;
};

} // namespace vulformer::gguf
