#include "model/model_sampling_defaults.hpp"

#include "format/gguf/gguf_document.hpp"
#include "nlohmann/json.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace vulformer {
namespace {

template <typename T>
std::optional<T> json_number(const nlohmann::json &values, const char *key) {
  const auto found = values.find(key);
  if (found == values.end() || found->is_null())
    return std::nullopt;
  if constexpr (std::is_floating_point_v<T>) {
    if (!found->is_number())
      throw std::invalid_argument(
          std::string("invalid generation_config.json ") + key);
    const auto value = found->get<double>();
    if (!std::isfinite(value) ||
        std::abs(value) > std::numeric_limits<T>::max())
      throw std::invalid_argument(
          std::string("invalid generation_config.json ") + key);
    return static_cast<T>(value);
  } else {
    if (!found->is_number_integer())
      throw std::invalid_argument(
          std::string("invalid generation_config.json ") + key);
    if (found->is_number_unsigned()) {
      const auto value = found->get<std::uint64_t>();
      if (value > static_cast<std::uint64_t>(std::numeric_limits<T>::max()))
        throw std::invalid_argument(
            std::string("invalid generation_config.json ") + key);
      return static_cast<T>(value);
    }
    const auto value = found->get<std::int64_t>();
    if (value < 0 ||
        static_cast<std::uint64_t>(value) >
            static_cast<std::uint64_t>(std::numeric_limits<T>::max()))
      throw std::invalid_argument(
          std::string("invalid generation_config.json ") + key);
    return static_cast<T>(value);
  }
}

std::optional<float> gguf_float(const gguf::Document &model, const char *key) {
  if (const auto *value = model.get_metadata_value<float>(key))
    return *value;
  if (const auto *value = model.get_metadata_value<double>(key)) {
    if (!std::isfinite(*value) ||
        std::abs(*value) > std::numeric_limits<float>::max())
      throw std::invalid_argument(std::string("invalid GGUF ") + key);
    return static_cast<float>(*value);
  }
  if (model.get_metadata().contains(key))
    throw std::invalid_argument(std::string("invalid GGUF ") + key);
  return std::nullopt;
}

template <typename T>
std::optional<T> gguf_unsigned(const gguf::Document &model, const char *key) {
  const auto found = model.get_metadata().find(key);
  if (found == model.get_metadata().end())
    return std::nullopt;
  const auto &number = found->second.value;
  auto checked = [key](auto value) -> T {
    using Value = decltype(value);
    if constexpr (std::is_signed_v<Value>) {
      if (value < 0)
        throw std::invalid_argument(std::string("invalid GGUF ") + key);
    }
    if (static_cast<std::uint64_t>(value) >
        static_cast<std::uint64_t>(std::numeric_limits<T>::max()))
      throw std::invalid_argument(std::string("invalid GGUF ") + key);
    return static_cast<T>(value);
  };
  if (const auto *value = std::get_if<std::uint32_t>(&number))
    return checked(*value);
  if (const auto *value = std::get_if<std::int32_t>(&number))
    return checked(*value);
  if (const auto *value = std::get_if<std::uint64_t>(&number))
    return checked(*value);
  if (const auto *value = std::get_if<std::int64_t>(&number))
    return checked(*value);
  if (const auto *value = std::get_if<std::uint8_t>(&number))
    return checked(*value);
  if (const auto *value = std::get_if<std::int8_t>(&number))
    return checked(*value);
  if (const auto *value = std::get_if<std::uint16_t>(&number))
    return checked(*value);
  if (const auto *value = std::get_if<std::int16_t>(&number))
    return checked(*value);
  throw std::invalid_argument(std::string("invalid GGUF ") + key);
}

} // namespace

BasicSamplingOverrides
read_hf_sampling_defaults(const std::filesystem::path &model_directory) {
  std::error_code error;
  const auto path = model_directory / "generation_config.json";
  if (!std::filesystem::exists(path, error)) {
    if (error)
      throw std::filesystem::filesystem_error(
          "failed to inspect generation_config.json", path, error);
    return {};
  }
  std::ifstream source(path);
  if (!source)
    throw std::ios_base::failure("failed to open generation_config.json");
  if (source.peek() == std::char_traits<char>::eof())
    return {};
  const auto values = nlohmann::json::parse(source);
  if (!values.is_object())
    throw std::invalid_argument("generation_config.json must be an object");
  BasicSamplingOverrides result;
  result.temperature = json_number<float>(values, "temperature");
  result.top_p = json_number<float>(values, "top_p");
  result.top_k = json_number<int>(values, "top_k");
  result.seed = json_number<std::uint64_t>(values, "seed");
  return result;
}

BasicSamplingOverrides
read_gguf_sampling_defaults(const gguf::Document &model) {
  BasicSamplingOverrides result;
  result.temperature = gguf_float(model, "general.sampling.temp");
  result.top_p = gguf_float(model, "general.sampling.top_p");
  result.top_k = gguf_unsigned<int>(model, "general.sampling.top_k");
  result.seed = gguf_unsigned<std::uint64_t>(model, "general.sampling.seed");
  return result;
}

} // namespace vulformer
