#include "model/hf/hf_model.hpp"
#include "core/checked/checked.hpp"
#include "format/safetensors/safetensors.hpp"
#include "io/file/file_io.hpp"
#include "debug_utils.hpp"
#include "model_utils.hpp"
#include "model/hf/hf_config_utils.hpp"
#include <tlfloat/tlfloat.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <cstring>
#include <limits>
#include <set>
#include <span>

namespace fs = std::filesystem;

namespace {

void record_production_identity_component(
    vulformer::identity::LoadedSourceIdentityBuilder &builder,
    std::string name, std::span<const std::uint8_t> payload) {
    builder.record_model_source_component(std::move(name), payload);
}

void record_production_identity_component(
    vulformer::identity::LoadedSourceIdentityBuilder &builder,
    std::string name, std::string_view payload) {
    record_production_identity_component(
        builder, std::move(name),
        std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t *>(payload.data()),
            payload.size()));
}

std::map<std::string, HFModel::TensorInfo> parse_safetensors_header(
    const nlohmann::json &header, std::size_t data_start,
    std::size_t file_size, const std::string &file_path) {
    std::vector<vulformer::safetensors::TensorDescriptor> descriptors;
    try {
        vulformer::safetensors::ParseOptions options;
        options.require_unsigned_array_values = false;
        descriptors = vulformer::safetensors::parse_header(
            header, data_start, file_size, options);
    } catch (const vulformer::safetensors::Error &error) {
        using enum vulformer::safetensors::ErrorCode;
        if (error.code() == RootNotObject)
            throw std::runtime_error("Safetensors header is not an object: " +
                                     file_path);
        if (error.code() == MetadataInvalid)
            throw std::runtime_error("Invalid safetensors metadata in: " +
                                     file_path);
        if (error.code() == MetadataValueNotString)
            throw std::runtime_error(
                "Safetensors metadata values must be strings in: " +
                file_path);
        const auto inner = [&]() {
            switch (error.code()) {
            case TensorEntryInvalid:
            case ShapeInvalid:
                return std::string("invalid tensor descriptor");
            case ShapeValueInvalid:
                return std::string(error.what());
            case DtypeUnsupported:
                return "unsupported safetensors dtype: " + error.dtype();
            case DataOffsetsInvalid:
            case TensorRangeOutsideFile:
            case TensorOffsetOverflow:
                return std::string("invalid data offsets");
            case DataOffsetValueInvalid:
                return std::string(error.what());
            case ElementCountOverflow:
                return std::string("tensor shape overflows");
            case TensorByteCountOverflow:
            case TensorByteExtentMismatch:
                return std::string("tensor byte extent mismatch");
            default:
                return std::string(error.what());
            }
        }();
        throw std::runtime_error("Invalid tensor metadata for '" +
                                 error.tensor_name() + "' in " + file_path +
                                 ": " + inner);
    }
    std::map<std::string, HFModel::TensorInfo> parsed;
    for (auto &descriptor : descriptors) {
        try {
            HFModel::TensorInfo info;
            info.name = descriptor.name;
            info.dtype = descriptor.dtype;
            info.shape.reserve(descriptor.shape.size());
            for (const auto dimension : descriptor.shape) {
                const auto represented =
                    vulformer::checked::try_narrow<std::size_t>(dimension);
                if (!represented)
                    throw std::runtime_error("tensor shape overflows");
                info.shape.push_back(represented.value());
            }
            const auto begin = vulformer::checked::try_narrow<std::size_t>(
                descriptor.file_offset);
            const auto end64 = vulformer::checked::try_add(
                descriptor.file_offset, descriptor.byte_size);
            const auto end = end64
                                 ? vulformer::checked::try_narrow<std::size_t>(
                                       end64.value())
                                 : vulformer::checked::Result<std::size_t>::failure();
            if (!begin || !end)
                throw std::runtime_error("invalid data offsets");
            info.offset_begin = begin.value();
            info.offset_end = end.value();
            info.file_path = file_path;
            if (!parsed.emplace(info.name, std::move(info)).second)
                throw std::runtime_error("duplicate tensor name");
        } catch (const std::exception &e) {
            throw std::runtime_error("Invalid tensor metadata for '" +
                                     descriptor.name + "' in " + file_path + ": " +
                                     e.what());
        }
    }
    return parsed;
}

} // namespace

bool HFModel::load_config(const std::string& model_dir) {
    if (!fs::exists(model_dir)) {
        throw std::runtime_error("HuggingFace model directory does not exist: " + model_dir);
    }
    if (!fs::is_directory(model_dir)) {
        throw std::runtime_error("HuggingFace model path is not a directory: " + model_dir);
    }
    std::string config_path = (fs::path(model_dir) / "config.json").string();
    auto payload_result =
        vulformer::file_io::read_binary_until_stream_stop(config_path);
    if (!payload_result) {
        throw std::runtime_error("Failed to open HuggingFace config.json in: " + model_dir);
    }
    const std::string payload = std::move(payload_result).value();
    try {
        config = nlohmann::json::parse(payload);
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to parse HuggingFace config.json: " + std::string(e.what()));
    }
    record_production_identity_component(source_identity, "config.json",
                                         payload);
    return true;
}

bool HFModel::load_config_payload(std::string_view payload) {
    try {
        config = nlohmann::json::parse(payload.begin(), payload.end());
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to parse in-memory HuggingFace config.json: " + std::string(e.what()));
    }
    record_production_identity_component(source_identity, "config.json",
                                         payload);
    return true;
}

void HFModel::load_safetensors_file(
    const std::string& file_path,
    const std::string& source_name,
    std::map<std::string, TensorInfo>& destination) {
    std::ifstream f(file_path, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("Failed to open .safetensors file: " + file_path);
    }

    uint64_t header_size = 0;
    if (vulformer::file_io::read_exact(
            vulformer::file_io::BorrowedSeekableInput(f),
            std::as_writable_bytes(std::span(&header_size, 1))) !=
        vulformer::file_io::FileReadFailure::None) {
        throw std::runtime_error("Failed to read header size from: " + file_path);
    }

    std::error_code size_error;
    const auto file_size_value = fs::file_size(file_path, size_error);
    const auto represented_file_size =
        vulformer::checked::try_narrow<std::size_t>(file_size_value);
    if (size_error || !represented_file_size)
        throw std::runtime_error("Failed to determine .safetensors size: " +
                                 file_path);
    const auto file_size = represented_file_size.value();
    std::string header_json;
    const auto represented_header_size =
        vulformer::checked::try_narrow<std::size_t>(header_size);
    const auto stream_header_size =
        vulformer::checked::try_narrow<std::streamsize>(header_size);
    if (file_size < sizeof(header_size) || !represented_header_size ||
        header_size > file_size - sizeof(header_size) ||
        header_size > header_json.max_size() ||
        !stream_header_size)
        throw std::runtime_error("Invalid safetensors header size in: " +
                                 file_path);
    header_json.resize(represented_header_size.value());
    if (!header_json.empty() &&
        vulformer::file_io::read_exact(
            vulformer::file_io::BorrowedSeekableInput(f),
            std::as_writable_bytes(std::span(header_json))) !=
            vulformer::file_io::FileReadFailure::None) {
        throw std::runtime_error("Failed to read header JSON (" + std::to_string(header_size) + " bytes) from: " + file_path);
    }
    std::array<std::uint8_t, sizeof(header_size)> encoded_header_size{};
    std::memcpy(encoded_header_size.data(), &header_size, sizeof(header_size));
    record_production_identity_component(
        source_identity, "header-size:" + source_name,
        std::span<const std::uint8_t>(encoded_header_size));
    record_production_identity_component(source_identity,
                                         "header:" + source_name,
                                         header_json);

    nlohmann::json header;
    try {
        header = vulformer::safetensors::parse_json(header_json, false);
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to parse safetensors header in " + file_path + ": " + e.what());
    }

    const auto data_start = vulformer::checked::try_add(
        sizeof(header_size), represented_header_size.value());
    auto parsed =
        parse_safetensors_header(header, data_start.value(), file_size, file_path);
    for (auto &[name, info] : parsed) {
        info.source_name = source_name;
        if (!destination.emplace(name, std::move(info)).second)
            throw std::runtime_error("Duplicate safetensors tensor across files: " +
                                     name);
    }
}

bool HFModel::load_tensor_metadata_payload(std::string payload) {
    if (payload.size() < sizeof(uint64_t)) {
        throw std::runtime_error("In-memory .safetensors payload is truncated");
    }

    uint64_t header_size = 0;
    std::memcpy(&header_size, payload.data(), sizeof(header_size));
    if (header_size > payload.size() - sizeof(header_size)) {
        throw std::runtime_error("In-memory .safetensors header is truncated");
    }

    nlohmann::json header;
    try {
        const auto begin = payload.data() + sizeof(header_size);
        header = vulformer::safetensors::parse_json(
            std::string_view(begin, static_cast<std::size_t>(header_size)),
            false);
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to parse in-memory .safetensors header: " + std::string(e.what()));
    }

    const auto represented_header_size =
        vulformer::checked::try_narrow<std::size_t>(header_size);
    const auto start_of_data = vulformer::checked::try_add(
        sizeof(header_size), represented_header_size.value());
    auto parsed_tensors = parse_safetensors_header(
        header, start_of_data.value(), payload.size(), "in-memory payload");
    for (auto &[name, info] : parsed_tensors) {
        (void)name;
        info.file_path.clear();
        info.source_name = "model.safetensors";
    }
    if (parsed_tensors.empty()) {
        throw std::runtime_error("No valid tensors found in in-memory .safetensors payload");
    }
    std::array<std::uint8_t, sizeof(header_size)> encoded_header_size{};
    std::memcpy(encoded_header_size.data(), &header_size, sizeof(header_size));
    record_production_identity_component(
        source_identity,
        "header-size:model.safetensors",
        std::span<const std::uint8_t>(encoded_header_size));
    record_production_identity_component(
        source_identity,
        "header:model.safetensors",
        std::string_view(payload.data() + sizeof(header_size),
                         represented_header_size.value()));
    tensor_payload = std::move(payload);
    has_tensor_payload = true;
    retained_tensor_source.reset();
    tensors = std::move(parsed_tensors);
    return true;
}

bool HFModel::load_single_tensor_metadata_stream(
    std::shared_ptr<std::istream> source, std::string source_name) {
    if (!source || source_name.empty())
        throw std::runtime_error("Invalid retained safetensors source");
    source->clear();
    source->seekg(0, std::ios::end);
    const auto end = source->tellg();
    const auto represented_file_size =
        end < 0 ? vulformer::checked::Result<std::size_t>::failure()
                : vulformer::checked::try_narrow<std::size_t>(
                      static_cast<std::uintmax_t>(end));
    if (!represented_file_size)
        throw std::runtime_error(
            "Failed to determine retained safetensors size: " + source_name);
    const auto file_size = represented_file_size.value();
    source->seekg(0, std::ios::beg);
    std::uint64_t header_size = 0;
    if (vulformer::file_io::read_exact(
            vulformer::file_io::BorrowedSeekableInput(*source),
            std::as_writable_bytes(std::span(&header_size, 1))) !=
        vulformer::file_io::FileReadFailure::None)
        throw std::runtime_error(
            "Failed to read retained safetensors header size: " +
            source_name);
    std::string header_json;
    const auto represented_header_size =
        vulformer::checked::try_narrow<std::size_t>(header_size);
    const auto stream_header_size =
        vulformer::checked::try_narrow<std::streamsize>(header_size);
    if (file_size < sizeof(header_size) || !represented_header_size ||
        header_size > file_size - sizeof(header_size) ||
        header_size > header_json.max_size() ||
        !stream_header_size)
        throw std::runtime_error(
            "Invalid retained safetensors header size: " + source_name);
    header_json.resize(represented_header_size.value());
    if (!header_json.empty() &&
        vulformer::file_io::read_exact(
            vulformer::file_io::BorrowedSeekableInput(*source),
            std::as_writable_bytes(std::span(header_json))) !=
            vulformer::file_io::FileReadFailure::None)
        throw std::runtime_error(
            "Failed to read retained safetensors header: " + source_name);
    std::array<std::uint8_t, sizeof(header_size)> encoded_header_size{};
    std::memcpy(encoded_header_size.data(), &header_size, sizeof(header_size));
    record_production_identity_component(
        source_identity, "header-size:" + source_name,
        std::span<const std::uint8_t>(encoded_header_size));
    record_production_identity_component(source_identity,
                                         "header:" + source_name,
                                         header_json);
    nlohmann::json header;
    try {
        header = vulformer::safetensors::parse_json(header_json, false);
    } catch (const std::exception &error) {
        throw std::runtime_error(
            "Failed to parse retained safetensors header in " + source_name +
            ": " + error.what());
    }
    const auto data_start = vulformer::checked::try_add(
        sizeof(header_size), represented_header_size.value());
    auto parsed_tensors = parse_safetensors_header(
        header, data_start.value(), file_size, source_name);
    if (parsed_tensors.empty())
        throw std::runtime_error(
            "No valid tensors found in retained safetensors source: " +
            source_name);
    for (auto &[name, info] : parsed_tensors) {
        (void)name;
        info.file_path.clear();
        info.source_name = source_name;
    }
    tensor_payload.clear();
    has_tensor_payload = false;
    retained_tensor_source = std::move(source);
    tensors = std::move(parsed_tensors);
    return true;
}

bool HFModel::load_tensor_metadata(const std::string& model_dir) {
    if (!fs::exists(model_dir)) {
        throw std::runtime_error("HuggingFace model path does not exist: " + model_dir);
    }
    if (!fs::is_directory(model_dir)) {
        throw std::runtime_error("HuggingFace model path is not a directory (direct file specification is not supported): " + model_dir);
    }

    fs::path dir_path(model_dir);
    fs::path single_safetensors = dir_path / "model.safetensors";
    fs::path index_safetensors = dir_path / "model.safetensors.index.json";
    fs::path pytorch_bin = dir_path / "pytorch_model.bin";
    fs::path pytorch_index = dir_path / "pytorch_model.bin.index.json";

    std::map<std::string, TensorInfo> parsed_tensors;
    if (fs::exists(single_safetensors)) {
        load_safetensors_file(single_safetensors.string(),
                              "model.safetensors", parsed_tensors);
    } else if (fs::exists(index_safetensors)) {
        auto index_payload_result =
            vulformer::file_io::read_binary_until_stream_stop(index_safetensors);
        if (!index_payload_result) {
            throw std::runtime_error("Failed to open " + index_safetensors.string());
        }
        const std::string index_payload =
            std::move(index_payload_result).value();
        nlohmann::json index;
        try {
            index = nlohmann::json::parse(index_payload);
        } catch (const std::exception& e) {
            throw std::runtime_error("Failed to parse " + index_safetensors.string() + ": " + e.what());
        }
        record_production_identity_component(
            source_identity, "model.safetensors.index.json", index_payload);

        if (!index.contains("weight_map") || !index["weight_map"].is_object()) {
            throw std::runtime_error("Invalid " + index_safetensors.string() + ": missing or invalid weight_map");
        }

        std::map<std::string, std::string> weight_map;
        std::set<std::string> shard_files;
        for (auto it = index["weight_map"].begin(); it != index["weight_map"].end(); ++it) {
            if (!it.value().is_string())
                throw std::runtime_error("Invalid " +
                                         index_safetensors.string() +
                                         ": shard name is not a string");
            const auto shard_name = it.value().get<std::string>();
            const fs::path relative(shard_name);
            if (relative.empty() || relative.is_absolute() ||
                std::any_of(relative.begin(), relative.end(),
                            [](const auto &part) { return part == ".."; }))
                throw std::runtime_error("Invalid safetensors shard path: " +
                                         shard_name);
            weight_map.emplace(it.key(), shard_name);
            shard_files.insert(shard_name);
        }

        for (const auto& shard_name : shard_files) {
            fs::path shard_path = dir_path / shard_name;
            load_safetensors_file(shard_path.string(), shard_name,
                                  parsed_tensors);
        }
        if (parsed_tensors.size() != weight_map.size())
            throw std::runtime_error(
                "Safetensors index and shard tensor sets differ");
        for (const auto &[name, shard_name] : weight_map) {
            const auto found = parsed_tensors.find(name);
            if (found == parsed_tensors.end() ||
                fs::path(found->second.file_path).lexically_normal() !=
                    (dir_path / shard_name).lexically_normal())
                throw std::runtime_error(
                    "Safetensors index maps a tensor to the wrong shard: " +
                    name);
        }
    } else if (fs::exists(pytorch_bin) || fs::exists(pytorch_index)) {
        throw std::runtime_error("PyTorch .bin (Pickle) format is found but not supported. Please use .safetensors format.");
    } else {
        throw std::runtime_error("No valid HuggingFace model files (model.safetensors or model.safetensors.index.json) found in: " + model_dir);
    }

    if (parsed_tensors.empty()) {
        throw std::runtime_error("No valid tensors found in the model files in directory: " + model_dir);
    }

    tensors = std::move(parsed_tensors);
    tensor_payload.clear();
    has_tensor_payload = false;
    retained_tensor_source.reset();
    return true;
}

bool HFModel::get_tensor_info(const std::string& name, TensorInfo& info) const {
    auto it = tensors.find(name);
    if (it != tensors.end()) { info = it->second; return true; }
    return false;
}

std::vector<HFModel::TensorInfo> HFModel::tensor_infos() const {
    std::vector<TensorInfo> result;
    result.reserve(tensors.size());
    for (const auto &[name, info] : tensors) {
        (void)name;
        result.push_back(info);
    }
    return result;
}

bool HFModel::contains_tensor_prefix(std::string_view prefix) const {
  const auto it = tensors.lower_bound(std::string(prefix));
  return it != tensors.end() && std::string_view(it->first).starts_with(prefix);
}

bool HFModel::read_tensor_data(const std::string& name, std::vector<uint8_t>& data) {
    auto it = tensors.find(name);
    if (it == tensors.end()) return false;
    const auto& info = it->second;
    if (retained_tensor_source) {
        if (info.offset_begin > info.offset_end)
            throw std::runtime_error(
                "Invalid retained data range for tensor '" + name + "'");
        const auto retained_size = info.offset_end - info.offset_begin;
        if (!vulformer::checked::try_narrow<std::streamoff>(info.offset_begin) ||
            !vulformer::checked::try_narrow<std::streamsize>(retained_size))
            throw std::runtime_error(
                "Invalid retained data range for tensor '" + name + "'");
        const auto size = retained_size;
        data.resize(size);
        if (vulformer::file_io::read_exact_at(
                vulformer::file_io::BorrowedSeekableInput(
                    *retained_tensor_source),
                info.offset_begin,
                std::as_writable_bytes(std::span(data))) !=
            vulformer::file_io::FileReadFailure::None)
            throw std::runtime_error(
                "Failed to read retained data for tensor '" + name + "'");
        source_identity.record_bounded_sample("tensor:" + name, data);
        return true;
    }
    if (info.file_path.empty()) {
        if (!has_tensor_payload || info.offset_begin > info.offset_end ||
            info.offset_end > tensor_payload.size()) {
            throw std::runtime_error("Invalid in-memory data range for tensor '" +
                                     name + "'");
        }
        data.assign(
            reinterpret_cast<const uint8_t *>(tensor_payload.data() +
                                              info.offset_begin),
            reinterpret_cast<const uint8_t *>(tensor_payload.data() +
                                              info.offset_end));
        source_identity.record_bounded_sample("tensor:" + name, data);
        return true;
    }
    std::ifstream f(info.file_path, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("Failed to open file '" + info.file_path + "' while reading tensor '" + name + "'");
    }
    size_t size = info.offset_end - info.offset_begin;
    data.resize(size);
    const auto failure = vulformer::file_io::read_exact_at(
        vulformer::file_io::BorrowedSeekableInput(f), info.offset_begin,
        std::as_writable_bytes(std::span(data)));
    if (failure != vulformer::file_io::FileReadFailure::None) {
        throw std::runtime_error("Failed to read " + std::to_string(size) + " bytes for tensor '" + name + "' from file: " + info.file_path);
    }
    source_identity.record_bounded_sample("tensor:" + name, data);
    return true;
}

std::string HFModel::loaded_source_identity() const {
    return source_identity.finish();
}

std::vector<float> HFModel::to_float32(const std::vector<uint8_t>& raw_data, const std::string& dtype) {
    std::vector<float> result;
    if (dtype == "F32") {
        result.resize(raw_data.size() / sizeof(float));
        std::memcpy(result.data(), raw_data.data(), raw_data.size());
    } else if (dtype == "F16") {
        size_t count = raw_data.size() / 2; result.resize(count);
        for (size_t i = 0; i < count; ++i) {
            uint16_t raw;
            std::memcpy(&raw, raw_data.data() + i * 2, 2);
            tlfloat::Half h; h.m = raw; result[i] = static_cast<float>(h);
        }
    } else if (dtype == "BF16") {
        size_t count = raw_data.size() / 2; result.resize(count);
        for (size_t i = 0; i < count; ++i) {
            uint16_t raw;
            std::memcpy(&raw, raw_data.data() + i * 2, 2);
            tlfloat::BFloat16 bf; bf.m = raw; result[i] = static_cast<float>(bf);
        }
    } else if (dtype == "F64") {
        size_t count = raw_data.size() / 8; result.resize(count);
        for (size_t i = 0; i < count; ++i) {
            double d;
            std::memcpy(&d, raw_data.data() + i * 8, 8);
            result[i] = static_cast<float>(d);
        }
    }
    return result;
}
