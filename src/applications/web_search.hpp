#pragma once

#include "provider_api_keys.hpp"
#include "chat_tool_history.hpp"
#include <cstddef>
#include <chrono>
#include <future>
#include <memory>
#include <thread>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <nlohmann/json.hpp>

namespace vulformer::application {

// Keep provider accounting separate from the model-visible tool result.
// Unknown credits are not reported as zero or inferred from HTTP success.
class SearchResponse final {
public:
  const nlohmann::ordered_json model_value;
  const long http_status;
  const std::optional<double> provider_credits;
};

// Application-side provider adapter. Native inference returns a call; this
// owner alone selects the configured provider/key and converts raw sources.
// Immutable construction permits independent chats to search concurrently.
class WebSearch final {
public:
  WebSearch(std::string provider, const ProviderApiKeys &keys,
            std::string endpoint = {}, std::size_t result_count = 5,
            long timeout_ms = 10000);
  const std::string &provider() const noexcept { return provider_; }
  SearchResponse execute(const ToolCall &call, std::stop_token stop = {}) const;
  SearchResponse search(std::string_view call_id, std::string_view query,
                        std::stop_token stop = {}) const;

private:
  const std::string provider_, key_, endpoint_;
  const std::size_t result_count_;
  const long timeout_ms_;
};

// Own one asynchronous application dispatch. The caller can share a stop
// source with its existing request owner; no HTTP runs under that owner's lock.
// Destroying a task cancels and joins its worker before borrowed state retires.
class SearchTask final {
public:
  SearchTask(std::shared_ptr<const WebSearch> search, std::vector<ToolCall> calls,
             std::stop_source stop = {});
  ~SearchTask();
  SearchTask(const SearchTask &) = delete;
  SearchTask &operator=(const SearchTask &) = delete;
  bool ready_for(std::chrono::milliseconds duration) const;
  std::vector<SearchResponse> take();
  void cancel() noexcept { stop_.request_stop(); }
private:
  std::stop_source stop_;
  std::future<std::vector<SearchResponse>> completed_;
  std::jthread worker_;
};

} // namespace vulformer::application
