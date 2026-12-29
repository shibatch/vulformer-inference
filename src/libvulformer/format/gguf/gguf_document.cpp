#include "format/gguf/gguf_document.hpp"
#include "core/checked/checked.hpp"
#include "io/file/file_io.hpp"
#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <streambuf>
#include <stdexcept>
#include <type_traits>

namespace vulformer::gguf {
namespace {

constexpr std::uint32_t kMaxTensorDimensions = 4;
// MetadataValue owns arrays recursively. Keep serialized nesting within a
// conservative destruction/traversal stack budget; aggregate node count and
// byte size remain bounded only by the input and addressable storage.
constexpr std::size_t kMaximumSafeMetadataArrayDepth = 1024;

[[noreturn]] void malformed(const char *message) {
    throw std::invalid_argument(std::string("invalid GGUF header: ") + message);
}

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right,
                          const char *message) {
    const auto result = vulformer::checked::try_add(left, right);
    if (!result)
        malformed(message);
    return result.value();
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                               const char *message) {
    const auto result = vulformer::checked::try_multiply(left, right);
    if (!result)
        malformed(message);
    return result.value();
}

class GGUFHeaderReader {
public:
    GGUFHeaderReader(std::istream &stream, std::uint64_t size)
        : stream_(stream), size_(size) {}

    std::uint64_t offset() const noexcept { return offset_; }
    std::uint64_t size() const noexcept { return size_; }
    std::uint64_t remaining() const noexcept { return size_ - offset_; }

    template <typename T>
    T scalar(const char *truncated_message) {
        static_assert(std::is_trivially_copyable_v<T>);
        T value{};
        bytes(reinterpret_cast<char *>(&value), sizeof(value),
              truncated_message);
        return value;
    }

    std::string string() {
        const auto length = scalar<std::uint64_t>("truncated string length");
        if (length > remaining())
            malformed("string exceeds remaining file data");
        std::string value;
        if (length > value.max_size())
            malformed("string length exceeds addressable size");
        value.resize(static_cast<std::size_t>(length));
        if (length != 0)
            bytes(value.data(), length, "truncated string data");
        return value;
    }

private:
    void bytes(char *destination, std::uint64_t count,
               const char *truncated_message) {
        if (count > remaining())
            malformed(truncated_message);
        if (count > static_cast<std::uint64_t>(
                        std::numeric_limits<std::streamsize>::max()) ||
            count > std::numeric_limits<std::size_t>::max())
            malformed("single read exceeds stream implementation limit");
        const auto bytes =
            std::span(destination, static_cast<std::size_t>(count));
        if (vulformer::file_io::read_exact(
                vulformer::file_io::BorrowedSeekableInput(stream_),
                std::as_writable_bytes(bytes)) !=
            vulformer::file_io::FileReadFailure::None)
            throw std::ios_base::failure("failed to read GGUF file");
        offset_ += count;
    }

    std::istream &stream_;
    std::uint64_t size_;
    std::uint64_t offset_ = 0;
};

class ReadOnlyMemoryBuffer final : public std::streambuf {
public:
    explicit ReadOnlyMemoryBuffer(
        std::span<const std::uint8_t> bytes) noexcept {
        static char empty = 0;
        auto *begin = bytes.empty()
                          ? &empty
                          : reinterpret_cast<char *>(
                                const_cast<std::uint8_t *>(bytes.data()));
        setg(begin, begin, begin + bytes.size());
    }
};

bool valid_metadata_type(std::uint32_t raw) {
    return raw <= static_cast<std::uint32_t>(Document::Type::FLOAT64);
}

bool valid_tensor_type(std::uint32_t raw) {
    return Document::tensor_type_geometry(raw).has_value();
}

std::uint64_t validated_tensor_byte_size(const Document::TensorInfo &info) {
    const auto geometry = Document::tensor_type_geometry(info.type);
    if (!geometry)
        malformed("tensor type is invalid");
    if (info.dims.empty())
        malformed("tensor dimension count is invalid");
    const auto row_values = info.dims.front();
    if (row_values % geometry->block_values != 0)
        malformed("tensor row is not divisible by its type block size");
    std::uint64_t rows = 1;
    for (std::size_t dimension = 1; dimension < info.dims.size(); ++dimension)
        rows = checked_multiply(rows, info.dims[dimension],
                                "tensor row count overflows");
    const auto blocks_per_row = row_values / geometry->block_values;
    const auto row_bytes =
        checked_multiply(blocks_per_row, geometry->block_bytes,
                         "tensor row byte count overflows");
    return checked_multiply(rows, row_bytes, "tensor byte count overflows");
}

std::uint64_t minimum_value_size(Document::Type type) {
    switch (type) {
        case Document::Type::UINT8:
        case Document::Type::INT8:
        case Document::Type::BOOL:
            return 1;
        case Document::Type::UINT16:
        case Document::Type::INT16:
            return 2;
        case Document::Type::UINT32:
        case Document::Type::INT32:
        case Document::Type::FLOAT32:
            return 4;
        case Document::Type::UINT64:
        case Document::Type::INT64:
        case Document::Type::FLOAT64:
        case Document::Type::STRING:
            return 8;
        case Document::Type::ARRAY:
            return 12;
    }
    malformed("metadata type is invalid");
}

Document::MetadataValue read_scalar_value(GGUFHeaderReader &reader,
                                          Document::Type type) {
    Document::MetadataValue mv;
    mv.type = type;
    switch (type) {
        case Document::Type::UINT8:
            mv.value = reader.scalar<std::uint8_t>("truncated UINT8 metadata");
            break;
        case Document::Type::INT8:
            mv.value = reader.scalar<std::int8_t>("truncated INT8 metadata");
            break;
        case Document::Type::UINT16:
            mv.value =
                reader.scalar<std::uint16_t>("truncated UINT16 metadata");
            break;
        case Document::Type::INT16:
            mv.value = reader.scalar<std::int16_t>("truncated INT16 metadata");
            break;
        case Document::Type::UINT32:
            mv.value =
                reader.scalar<std::uint32_t>("truncated UINT32 metadata");
            break;
        case Document::Type::INT32:
            mv.value = reader.scalar<std::int32_t>("truncated INT32 metadata");
            break;
        case Document::Type::FLOAT32: {
            const auto v =
                reader.scalar<float>("truncated FLOAT32 metadata");
            if (!std::isfinite(v))
                malformed("FLOAT32 metadata is not finite");
            mv.value = v;
            break;
        }
        case Document::Type::UINT64:
            mv.value =
                reader.scalar<std::uint64_t>("truncated UINT64 metadata");
            break;
        case Document::Type::INT64:
            mv.value = reader.scalar<std::int64_t>("truncated INT64 metadata");
            break;
        case Document::Type::FLOAT64: {
            const auto v =
                reader.scalar<double>("truncated FLOAT64 metadata");
            if (!std::isfinite(v))
                malformed("FLOAT64 metadata is not finite");
            mv.value = v;
            break;
        }
        case Document::Type::BOOL: {
            const auto raw =
                reader.scalar<std::uint8_t>("truncated BOOL metadata");
            if (raw > 1)
                malformed("BOOL metadata is not zero or one");
            mv.value = raw != 0;
            break;
        }
        case Document::Type::STRING:
            mv.value = reader.string();
            break;
        case Document::Type::ARRAY:
            malformed("internal array parsing state is invalid");
    }
    return mv;
}

struct ArrayFrame {
    Document::Type element_type;
    std::uint64_t remaining;
    std::vector<Document::MetadataValue> values;
};

ArrayFrame read_array_frame(GGUFHeaderReader &reader) {
    const auto element_type_raw =
        reader.scalar<std::uint32_t>("truncated array element type");
    if (!valid_metadata_type(element_type_raw))
        malformed("array element type is invalid");
    const auto element_type =
        static_cast<Document::Type>(element_type_raw);
    const auto count = reader.scalar<std::uint64_t>("truncated array length");
    const auto minimum_bytes =
        checked_multiply(count, minimum_value_size(element_type),
                         "array byte count overflows");
    if (minimum_bytes > reader.remaining())
        malformed("array exceeds remaining file data");
    std::vector<Document::MetadataValue> values;
    if (count > values.max_size())
        malformed("array length exceeds addressable size");
    values.reserve(static_cast<std::size_t>(count));
    return {element_type, count, std::move(values)};
}

Document::MetadataValue read_value(GGUFHeaderReader &reader,
                                   Document::Type type) {
    if (type != Document::Type::ARRAY)
        return read_scalar_value(reader, type);

    std::vector<ArrayFrame> stack;
    stack.push_back(read_array_frame(reader));
    for (;;) {
        auto &frame = stack.back();
        if (frame.remaining == 0) {
            Document::MetadataValue completed;
            completed.type = Document::Type::ARRAY;
            completed.value = std::move(frame.values);
            stack.pop_back();
            if (stack.empty())
                return completed;
            stack.back().values.push_back(std::move(completed));
            --stack.back().remaining;
            continue;
        }
        if (frame.element_type == Document::Type::ARRAY) {
            if (stack.size() >= kMaximumSafeMetadataArrayDepth)
                malformed("metadata array nesting exceeds safe ownership depth");
            stack.push_back(read_array_frame(reader));
            continue;
        }
        frame.values.push_back(read_scalar_value(reader, frame.element_type));
        --frame.remaining;
    }
}

std::uint64_t metadata_alignment(
    const std::map<std::string, Document::MetadataValue> &metadata) {
    const auto found = metadata.find("general.alignment");
    if (found == metadata.end())
        return 32;
    const auto *value = std::get_if<std::uint32_t>(&found->second.value);
    if (!value)
        malformed("general.alignment is not UINT32");
    const auto alignment = static_cast<std::uint64_t>(*value);
    if (alignment == 0 || (alignment & (alignment - 1)) != 0)
        malformed("general.alignment is invalid");
    return alignment;
}

bool ranges_are_disjoint(std::vector<bytes::ByteRange> ranges) {
    std::sort(ranges.begin(), ranges.end(),
              [](const auto &left, const auto &right) {
                  return left.offset() < right.offset();
              });
    for (std::size_t index = 1; index < ranges.size(); ++index)
        if (bytes::ranges_overlap(ranges[index - 1], ranges[index]))
            return false;
    return true;
}

} // namespace

bool Document::load(const std::string& path) {
    if (std::filesystem::is_directory(path)) {
        throw std::invalid_argument(
            "Specified path is a directory, not a GGUF file: " + path);
    }
    const auto parsed_file_size_raw = std::filesystem::file_size(path);
    const auto parser_size =
        vulformer::checked::try_narrow<std::uint64_t>(parsed_file_size_raw);
    if (!parser_size)
        malformed("file size exceeds parser range");
    const auto parsed_file_size = parser_size.value();
    const auto addressable_size =
        vulformer::checked::try_narrow<std::size_t>(parsed_file_size);
    const auto stream_size =
        vulformer::checked::try_narrow<std::streamsize>(parsed_file_size);
    if (!addressable_size || !stream_size)
        malformed("file size exceeds addressable stream range");
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open())
        throw std::ios_base::failure("Failed to open GGUF file: " + path);
    auto mutable_bytes = std::make_shared<std::vector<std::uint8_t>>(
        addressable_size.value());
    if (vulformer::file_io::read_exact(
            vulformer::file_io::BorrowedSeekableInput(input),
            std::as_writable_bytes(std::span(*mutable_bytes))) !=
        vulformer::file_io::FileReadFailure::None)
        throw std::ios_base::failure("Failed to read GGUF file: " + path);
    return load(std::shared_ptr<const std::vector<std::uint8_t>>(
                    std::move(mutable_bytes)), path);
}

bool Document::load_header(const std::string& path) {
    if (std::filesystem::is_directory(path))
        throw std::invalid_argument(
            "Specified path is a directory, not a GGUF file: " + path);
    const auto file_size_raw = std::filesystem::file_size(path);
    const auto file_size =
        vulformer::checked::try_narrow<std::uint64_t>(file_size_raw);
    if (!file_size)
        malformed("file size exceeds parser range");
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open())
        throw std::ios_base::failure("Failed to open GGUF file: " + path);
    return parse(input, file_size.value(), {}, {}, path);
}

bool Document::load(
    std::shared_ptr<const std::vector<std::uint8_t>> parsed_file_bytes,
    std::string source_identity) {
    if (!parsed_file_bytes)
        throw std::invalid_argument("GGUF file byte owner is null");
    const auto parsed_file_size =
        vulformer::checked::try_narrow<std::uint64_t>(parsed_file_bytes->size());
    if (!parsed_file_size)
        malformed("file size exceeds parser range");
    const auto complete_range = bytes::try_byte_range(
        0, static_cast<std::uint64_t>(parsed_file_bytes->size()));
    if (!complete_range)
        malformed("file byte range exceeds parser range");
    auto view = bytes::try_immutable_byte_view(
        std::static_pointer_cast<const void>(parsed_file_bytes),
        std::span<const std::uint8_t>(*parsed_file_bytes),
        complete_range.value());
    if (!view)
        malformed("file byte owner is invalid");
    ReadOnlyMemoryBuffer buffer(view.value().bytes());
    std::istream input(&buffer);
    return parse(input, parsed_file_size.value(), std::move(parsed_file_bytes),
                 std::move(view).value(), std::move(source_identity));
}

bool Document::load(bytes::ImmutableByteView parsed_file_view,
                    std::string source_identity) {
    if (!parsed_file_view.owner())
        throw std::invalid_argument("GGUF file byte owner is null");
    const auto parsed_file_size = vulformer::checked::try_narrow<std::uint64_t>(
        parsed_file_view.bytes().size());
    if (!parsed_file_size)
        malformed("file size exceeds parser range");
    ReadOnlyMemoryBuffer buffer(parsed_file_view.bytes());
    std::istream input(&buffer);
    return parse(input, parsed_file_size.value(), {},
                 std::move(parsed_file_view), std::move(source_identity));
}

bool Document::parse(
    std::istream &input, std::uint64_t parsed_file_size,
    std::shared_ptr<const std::vector<std::uint8_t>> parsed_file_bytes,
    bytes::ImmutableByteView parsed_file_view,
    std::string source_identity) {
    GGUFHeaderReader reader(input, parsed_file_size);
    std::array<char, 4> magic{};
    for (auto &byte : magic)
        byte = reader.scalar<char>("truncated GGUF magic");
    if (std::memcmp(magic.data(), "GGUF", 4) != 0) {
        malformed("magic is invalid");
    }
    const auto parsed_version =
        reader.scalar<std::uint32_t>("truncated GGUF version");
    if (parsed_version != 2 && parsed_version != 3)
        malformed("version is unsupported");
    const auto tensor_count =
        reader.scalar<std::uint64_t>("truncated tensor count");
    const auto metadata_count =
        reader.scalar<std::uint64_t>("truncated metadata count");
    std::map<std::string, MetadataValue> parsed_metadata;
    if (metadata_count > reader.remaining() / 12 ||
        metadata_count > parsed_metadata.max_size())
        malformed("metadata count exceeds file or addressable range");
    for (std::uint64_t i = 0; i < metadata_count; ++i) {
        auto key = reader.string();
        const auto type_raw =
            reader.scalar<std::uint32_t>("truncated metadata type");
        if (!valid_metadata_type(type_raw))
            malformed("metadata type is invalid");
        auto value = read_value(reader, static_cast<Type>(type_raw));
        if (!parsed_metadata.emplace(std::move(key), std::move(value)).second)
            malformed("duplicate metadata key");
    }
    if (tensor_count > reader.remaining() / 24)
        malformed("tensor count exceeds remaining file data");
    std::map<std::string, TensorInfo> parsed_tensors;
    if (tensor_count > parsed_tensors.max_size())
        malformed("tensor count exceeds addressable range");
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        TensorInfo info;
        info.name = reader.string();
        info.n_dims =
            reader.scalar<std::uint32_t>("truncated tensor dimension count");
        if (info.n_dims == 0 || info.n_dims > kMaxTensorDimensions)
            malformed("tensor dimension count is invalid");
        const auto dimension_bytes =
            checked_multiply(info.n_dims, sizeof(std::uint64_t),
                             "tensor dimension byte count overflows");
        if (dimension_bytes > reader.remaining())
            malformed("tensor dimensions exceed remaining file data");
        info.dims.reserve(info.n_dims);
        std::uint64_t element_count = 1;
        for (std::uint32_t dimension = 0; dimension < info.n_dims;
             ++dimension) {
            const auto extent =
                reader.scalar<std::uint64_t>("truncated tensor dimensions");
            if (extent == 0)
                malformed("tensor dimension is zero");
            element_count =
                checked_multiply(element_count, extent,
                                 "tensor element count overflows");
            info.dims.push_back(extent);
        }
        if (!vulformer::checked::try_narrow<std::size_t>(element_count))
            malformed("tensor element count exceeds addressable size");
        info.type = reader.scalar<std::uint32_t>("truncated tensor type");
        if (!valid_tensor_type(info.type))
            malformed("tensor type is invalid");
        info.offset = reader.scalar<std::uint64_t>("truncated tensor offset");
        auto tensor_name = info.name;
        if (!parsed_tensors
                 .emplace(std::move(tensor_name), std::move(info))
                 .second)
            malformed("duplicate tensor name");
    }
    const auto alignment = metadata_alignment(parsed_metadata);
    const auto aligned_numerator =
        checked_add(reader.offset(), alignment - 1,
                    "aligned tensor data offset overflows");
    const auto parsed_data_offset =
        (aligned_numerator / alignment) * alignment;
    for (auto &[name, info] : parsed_tensors) {
        (void)name;
        if (info.offset % alignment != 0)
            malformed("tensor data offset is not aligned");
        const auto absolute =
            checked_add(parsed_data_offset, info.offset,
                        "tensor data offset overflows");
        const auto tensor_bytes = validated_tensor_byte_size(info);
        if (absolute > parsed_file_size ||
            tensor_bytes > parsed_file_size - absolute)
            malformed("tensor data exceeds file size");
        const auto range = bytes::try_byte_range(absolute, tensor_bytes);
        if (!range)
            malformed("tensor data range overflows");
        info.byte_size = tensor_bytes;
        info.absolute_offset = absolute;
    }

    source_identity_ = std::move(source_identity);
    version_ = parsed_version;
    metadata_ = std::move(parsed_metadata);
    tensors_ = std::move(parsed_tensors);
    file_size_ = parsed_file_size;
    data_offset_ = parsed_data_offset;
    alignment_ = alignment;
    file_bytes_ = std::move(parsed_file_bytes);
    file_view_ = std::move(parsed_file_view);
    return true;
}

bool Document::tensor_ranges_are_disjoint(
    std::span<const TensorInfo *const> tensors) const {
    std::vector<bytes::ByteRange> ranges;
    ranges.reserve(tensors.size());
    for (const auto *tensor : tensors) {
        if (!tensor)
            throw std::invalid_argument(
                "GGUF tensor range selection contains a null descriptor");
        const auto found = tensors_.find(tensor->name);
        if (found == tensors_.end() || &found->second != tensor)
            throw std::invalid_argument(
                "GGUF tensor range selection contains a foreign descriptor");
        const auto range =
            bytes::try_byte_range(tensor->absolute_offset, tensor->byte_size);
        if (!range)
            throw std::invalid_argument(
                "GGUF tensor range selection contains an invalid range");
        ranges.push_back(range.value());
    }
    return ranges_are_disjoint(std::move(ranges));
}

std::uint64_t Document::get_tensor_byte_size(const TensorInfo& info) const {
    return validated_tensor_byte_size(info);
}

bool Document::read_tensor_data(const std::string& name,
                                std::vector<std::uint8_t>& data) {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return false;
    const auto& info = it->second;
    switch(info.type) {
        case 0:
        case 1:
        case 30:
        case 2:
        case 3:
        case 6:
        case 7:
        case 8:
        case 9:
        case 10:
        case 11:
        case 12:
        case 13:
        case 14:
        case 15: break;
        case 20:
        case 23:
          break;
        default: return false;
    }
    const auto byte_count = validated_tensor_byte_size(info);
    const auto addressable_bytes =
        vulformer::checked::try_narrow<std::size_t>(byte_count);
    if (!addressable_bytes)
        malformed("tensor byte count exceeds addressable size");
    const auto bytes = addressable_bytes.value();
    const auto absolute_offset =
        checked_add(data_offset_, info.offset, "tensor data offset overflows");
    if (absolute_offset > file_size_ ||
        bytes > file_size_ - absolute_offset)
        malformed("tensor data exceeds file size");
    std::vector<uint8_t> parsed(bytes);
    if (!file_view_.owner())
        throw std::runtime_error("GGUF file byte owner is unavailable");
    if (bytes != 0)
        std::memcpy(parsed.data(),
                    file_view_.bytes().data() + absolute_offset, bytes);
    data = std::move(parsed);
    return true;
}

bytes::ImmutableByteView
Document::retained_tensor_view(const TensorInfo &info) const {
    const auto found = tensors_.find(info.name);
    if (found == tensors_.end() || &found->second != &info)
        throw std::invalid_argument(
            "GGUF tensor descriptor is outside its document");
    if (!file_view_.owner())
        throw std::runtime_error("GGUF file byte owner is unavailable");
    const auto range = bytes::try_byte_range(info.absolute_offset,
                                             info.byte_size);
    if (!range)
        throw std::invalid_argument("GGUF tensor data range overflows");
    auto view = bytes::try_immutable_byte_view(
        file_view_.owner(), file_view_.bytes(), range.value());
    if (!view)
        throw std::invalid_argument("GGUF tensor data exceeds retained bytes");
    return view.value();
}


} // namespace vulformer::gguf
