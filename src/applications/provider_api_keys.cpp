#include "provider_api_keys.hpp"

#include "core/json/json_document.hpp"
#include "io/file/file_io.hpp"

#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace vulformer::application {

// File transfer and JSON syntax stay with their shared owners. This boundary
// owns only the provider-key schema and diagnostics: parser text can contain
// the offending secret, so it must never escape into startup output or logs.
ProviderApiKeys ProviderApiKeys::from_file(const std::filesystem::path &path) {
  const auto fail = [&](std::string_view reason) -> std::runtime_error {
    return std::runtime_error("--api-key-file '" + path.string() + "': " +
                              std::string(reason));
  };
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error) || error)
    throw fail("cannot read a regular provider-key file");
  auto contents = file_io::read_binary_snapshot(path);
  if (!contents)
    throw fail("cannot read the provider-key file");
  nlohmann::json document;
  try {
    const auto &bytes = contents.value();
    document = json::read(
        std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()),
        true, json::ReadLimits(std::numeric_limits<std::size_t>::max(), 1));
  } catch (const json::ReadError &failure) {
    if (failure.failure() == json::ReadFailure::DuplicateKey)
      throw fail("duplicate provider identifiers are not allowed");
    throw fail("expected a JSON object mapping provider identifiers to nonempty key strings");
  }
  if (!document.is_object())
    throw fail("expected a JSON object mapping provider identifiers to nonempty key strings");
  ProviderApiKeys result;
  for (const auto &[provider, value] : document.items()) {
    if (provider.empty() || !value.is_string() ||
        value.get_ref<const std::string &>().empty())
      throw fail("every provider identifier and key must be a nonempty string");
    result.keys_.emplace(provider, value.get<std::string>());
  }
  return result;
}

const std::string *ProviderApiKeys::find(std::string_view provider) const noexcept {
  const auto found = keys_.find(provider);
  return found == keys_.end() ? nullptr : &found->second;
}

} // namespace vulformer::application
