#pragma once

#include <filesystem>
#include <map>
#include <string>
#include <string_view>

namespace vulformer::application {

// One immutable startup snapshot belongs to the server, not a chat or model.
// Provider selection is independent: an extra key never enables an executor.
class ProviderApiKeys final {
public:
  ProviderApiKeys() = default;
  static ProviderApiKeys from_file(const std::filesystem::path &path);
  const std::string *find(std::string_view provider) const noexcept;

private:
  std::map<std::string, std::string, std::less<>> keys_;
};

} // namespace vulformer::application
