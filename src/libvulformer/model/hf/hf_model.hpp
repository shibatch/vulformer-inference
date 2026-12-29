#pragma once
#include "core/identity/stable_identity.hpp"
#include <string>
#include <vector>
#include <map>
#include <nlohmann/json.hpp>
#include <memory>
#include <istream>
#include <string_view>

class HFModel {
public:
    struct TensorInfo { std::string name, dtype; std::vector<size_t> shape; size_t offset_begin, offset_end; std::string file_path, source_name; };
    HFModel() = default; ~HFModel() = default;
    bool load_config(const std::string& model_dir);
    bool load_tensor_metadata(const std::string& model_dir);
    bool load_config_payload(std::string_view payload);
    bool load_tensor_metadata_payload(std::string payload);
    bool load_single_tensor_metadata_stream(
        std::shared_ptr<std::istream> source,
        std::string source_name = "model.safetensors");

    const nlohmann::json& get_config() const { return config; }
    bool get_tensor_info(const std::string& name, TensorInfo& info) const;
    std::vector<TensorInfo> tensor_infos() const;
    bool contains_tensor_prefix(std::string_view prefix) const;
    bool read_tensor_data(const std::string& name, std::vector<uint8_t>& data);
    std::string loaded_source_identity() const;
    static std::vector<float> to_float32(const std::vector<uint8_t>& raw_data, const std::string& dtype);
private:
    void load_safetensors_file(const std::string& file_path,
                               const std::string& source_name,
                               std::map<std::string, TensorInfo>& destination);
    nlohmann::json config;
    std::map<std::string, TensorInfo> tensors;
    std::string tensor_payload;
    bool has_tensor_payload = false;
    std::shared_ptr<std::istream> retained_tensor_source;
    vulformer::identity::LoadedSourceIdentityBuilder source_identity{
        "vulformer-hf-model-loaded-v2"};
};
