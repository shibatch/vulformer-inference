#pragma once

#include "core/digest/sha256.hpp"
#include "core/diagnostic_record.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>
#include <string_view>

namespace vulformer {

// One small record per shape avoids rewriting an index while other processes
// may be measuring other shapes. Renaming a complete record publishes it.
class VulkanStartupCache {
public:
  explicit VulkanStartupCache(const std::filesystem::path &directory,
                              bool report = false)
      : directory_(directory), report_(report) {}

  ~VulkanStartupCache() {
    if (report_)
      emit_diagnostic_printf("VULKAN_STARTUP_CACHE event=buffer_probes reused=%llu measured=%llu\n",
          static_cast<unsigned long long>(hits_.load(std::memory_order_relaxed)),
          static_cast<unsigned long long>(writes_.load(std::memory_order_relaxed)));
  }

  void reused() const noexcept {
    if (report_)
      hits_.fetch_add(1, std::memory_order_relaxed);
  }

  std::optional<nlohmann::json> find(std::string_view kind,
                                    const nlohmann::json &key) const {
    try {
      const auto file = filename(kind, key);
      std::error_code error;
      const auto size = std::filesystem::file_size(file, error);
      if (error || size > 1024 * 1024)
        return {};
      std::ifstream input(file, std::ios::binary);
      if (!input)
        return {};
      std::string bytes(static_cast<std::size_t>(size), '\0');
      if (!input.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
        return {};
      const auto record = nlohmann::json::parse(bytes);
      if (record.at("schema") == 1 && record.at("key") == key)
        return record.at("value");
    } catch (const std::exception &) {
      emit_diagnostic_printf("VULKAN_STARTUP_CACHE event=invalid_record kind=%.*s\n",
                             static_cast<int>(kind.size()), kind.data());
    }
    return {};
  }

  void store(std::string_view kind, const nlohmann::json &key,
             const nlohmann::json &value) const {
    try {
      const auto destination = filename(kind, key);
      const auto staging = directory_ /
          (".vulformer-" + std::to_string(std::random_device{}()));
      if (!std::filesystem::create_directory(staging))
        return;
      try {
        const auto part = staging / "record";
        std::ofstream output(part, std::ios::binary);
        output << nlohmann::json{{"schema", 1}, {"key", key}, {"value", value}};
        output.close();
        if (!output)
          throw std::runtime_error("cannot write cache record");
        std::filesystem::rename(part, destination);
        if (report_)
          writes_.fetch_add(1, std::memory_order_relaxed);
      } catch (...) {
        std::error_code cleanup_error;
        std::filesystem::remove_all(staging, cleanup_error);
        throw;
      }
      std::error_code cleanup_error;
      std::filesystem::remove(staging, cleanup_error);
    } catch (const std::exception &) {
      emit_diagnostic_printf("VULKAN_STARTUP_CACHE event=write_failed kind=%.*s\n",
                             static_cast<int>(kind.size()), kind.data());
    }
  }

private:
  std::filesystem::path filename(std::string_view kind,
                                 const nlohmann::json &key) const {
    return directory_ / (std::string(kind) + "-" +
        digest::lowercase_hex(digest::sha256(key.dump())) + ".json");
  }

  const std::filesystem::path directory_;
  const bool report_;
  mutable std::atomic<std::uint64_t> hits_{0};
  mutable std::atomic<std::uint64_t> writes_{0};
};

} // namespace vulformer
