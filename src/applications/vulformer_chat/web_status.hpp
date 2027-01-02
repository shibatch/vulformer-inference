#pragma once

#include <chrono>
#include <cstddef>
#include <memory>
#include <functional>
#include <string>

struct vulformer_service;

namespace httplib {
class Server;
}

namespace vulformer {
class ExecutionDiagnosticTimingSession;
struct ExecutionDiagnosticObservationSnapshot;
class RuntimeDiagnosticLog;

namespace web_chat {

class DiagnosticLog;

// One publication cache per model instance or unloaded host. It owns publication policy and cached
// documents, while the native service owns all execution and capacity state.
class WebStatus {
public:
  static constexpr auto default_status_period = std::chrono::seconds(1);
  static constexpr auto default_map_period = std::chrono::seconds(5);

  WebStatus(const vulformer_service *service, std::string display_name,
            std::string cpu_model_name, std::size_t concurrency,
            std::chrono::milliseconds status_period,
            std::chrono::milliseconds map_period,
            const ExecutionDiagnosticTimingSession *timing,
            const RuntimeDiagnosticLog &log,
            const DiagnosticLog *diagnostic_log = nullptr, unsigned log_level = 0);
  ~WebStatus();
  WebStatus(const WebStatus &) = delete;
  WebStatus &operator=(const WebStatus &) = delete;

  // Resolve afresh for each read. A connected monitor owns no live engine
  // while waiting for the next sample or a slow network client.
  using Resolver = std::function<std::shared_ptr<WebStatus>()>;
  static void mount(httplib::Server &server, Resolver resolve);
  void log_cohort_rows() noexcept;
  void note_queue_timing(const ExecutionDiagnosticObservationSnapshot &report) noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace web_chat
} // namespace vulformer
