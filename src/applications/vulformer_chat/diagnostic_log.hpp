#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace httplib {
class Server;
}

namespace vulformer::web_chat {

struct DiagnosticLogOptions {
  static constexpr std::uint64_t bytes_per_mib = 1024 * 1024;
  static constexpr std::uint64_t default_file_bytes = 64 * bytes_per_mib;
  static constexpr std::uint64_t default_file_count = 8;
  std::filesystem::path directory;
  std::optional<std::string> file;
  std::uint64_t file_bytes = default_file_bytes;
  std::uint64_t file_count = default_file_count;
};

// One process owns rotation and both run directories. Each exported run
// holds opened files with their captured lengths, independent of path reuse.
class DiagnosticLog {
public:
  static constexpr std::string_view startup_failure_record =
      "CHAT_STARTUP_FAILED (see local stderr)\n";
  explicit DiagnosticLog(const DiagnosticLogOptions &options);
  ~DiagnosticLog();
  DiagnosticLog(const DiagnosticLog &) = delete;
  DiagnosticLog &operator=(const DiagnosticLog &) = delete;

  void system_field(std::string_view key, nlohmann::json value) noexcept;
  void mark_ready() noexcept;
  void mark_clean() noexcept;
  struct StorageSnapshot {
    bool writable;
    bool has_previous_crash;
    std::uint64_t used_bytes;
    std::uint64_t budget_bytes;
    std::uint64_t previous_crash_bytes;
    bool operator==(const StorageSnapshot &) const = default;
  };
  std::optional<StorageSnapshot> try_storage_snapshot() const;
  void mount(httplib::Server &server);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vulformer::web_chat
