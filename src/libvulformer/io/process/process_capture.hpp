#pragma once

#include <filesystem>
#include <functional>
#include <chrono>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>

namespace vulformer::process_io {

enum class CaptureStream { StandardOutput, StandardError };
using CaptureObserver = std::function<void(CaptureStream, std::string_view)>;

// Immutable observation of one reaped child. Stream bytes are undecoded; the
// caller owns text policy. Completed background descendants are not owned here.
class CaptureResult final {
public:
  const std::string standard_output, standard_error;
  const int pid;
  const std::optional<int> exit_code, signal;
  const std::error_code spawn_error;
  const bool cancelled;
};

// Own a capture session's remaining stream readers until EOF or teardown.
// A lazily started reader drains late background output without changing an
// already returned result or holding model/caller state. Does not own completed
// descendants' job lifetime. Calls must retire before destruction.
class CaptureHost final {
public:
  CaptureHost();
  ~CaptureHost();
  CaptureHost(const CaptureHost &) = delete;
  CaptureHost &operator=(const CaptureHost &) = delete;

  // Spawn argv in a new Linux session with ignored stdin and captured local
  // socket streams, matching the selected Node/libuv child-stdio environment.
  // Override environment entries without modifying the host environment.
  // Stop sends group TERM, then KILL after the caller's grace while alive.
  // Returns at direct-child exit, without an execution deadline/output cap
  // or a wait for background descendants to close inherited descriptors.
  // An optional observer consumes each raw read synchronously, borrowing its
  // bytes only during that call. It is never retained by background readers.
  CaptureResult capture(std::span<const std::string> arguments,
                      const std::filesystem::path &directory,
                      std::chrono::milliseconds termination_grace,
                      std::stop_token stop = {},
                      std::span<const std::string> environment_overrides = {},
                      const CaptureObserver &observer = {}) const;
private:
  class Impl;
  const std::unique_ptr<Impl> state_;
};

} // namespace vulformer::process_io
