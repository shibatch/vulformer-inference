#pragma once
#include <string>
#include <string_view>
#include <optional>
#include <cstdint>
#include <nlohmann/json.hpp>
#include "model.hpp"

namespace vulformer {

/**
 * @brief Retrieves an optional scalar value from a JSON object.
 *
 * Behavior:
 * - Missing key -> returns default_value.
 * - Key exists and is null -> returns default_value.
 * - Key exists and has the correct type -> returns the value.
 * - Key exists with a wrong non-null type -> throws std::runtime_error.
 */
template <typename T>
T hf_config_get_opt(const nlohmann::json& j, std::string_view key, const T& default_value);

template <> int hf_config_get_opt<int>(const nlohmann::json& j, std::string_view key, const int& default_value);
template <> int64_t hf_config_get_opt<int64_t>(const nlohmann::json& j, std::string_view key, const int64_t& default_value);
template <> float hf_config_get_opt<float>(const nlohmann::json& j, std::string_view key, const float& default_value);
template <> double hf_config_get_opt<double>(const nlohmann::json& j, std::string_view key, const double& default_value);
template <> bool hf_config_get_opt<bool>(const nlohmann::json& j, std::string_view key, const bool& default_value);
template <> std::string hf_config_get_opt<std::string>(const nlohmann::json& j, std::string_view key, const std::string& default_value);

/**
 * @brief Retrieves a required scalar value from a JSON object.
 *
 * Throws std::runtime_error if missing, null, or wrong type.
 */
template <typename T>
T hf_config_get_required(const nlohmann::json& j, std::string_view key);

template <> int hf_config_get_required<int>(const nlohmann::json& j, std::string_view key);
template <> int64_t hf_config_get_required<int64_t>(const nlohmann::json& j, std::string_view key);
template <> float hf_config_get_required<float>(const nlohmann::json& j, std::string_view key);
template <> double hf_config_get_required<double>(const nlohmann::json& j, std::string_view key);
template <> bool hf_config_get_required<bool>(const nlohmann::json& j, std::string_view key);
template <> std::string hf_config_get_required<std::string>(const nlohmann::json& j, std::string_view key);

/**
 * @brief Retrieves an optional JSON object from a JSON object.
 */
std::optional<nlohmann::json> hf_config_get_opt_object(const nlohmann::json& j, std::string_view key);

/**
 * @brief Retrieves an optional JSON array from a JSON object.
 */
std::optional<nlohmann::json> hf_config_get_opt_array(const nlohmann::json& j, std::string_view key);

/**
 * @brief Internal utility to parse a Hugging Face config.json into a Config struct.
 */
Config parse_hf_config(const nlohmann::json& hf_config);

} // namespace vulformer
