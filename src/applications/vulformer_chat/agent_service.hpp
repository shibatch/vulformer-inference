#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <vulformer/vulformer_service.h>

namespace vulformer::web_chat {

using AgentJson = nlohmann::ordered_json;
using AgentClock = std::chrono::steady_clock;

class AgentError : public std::runtime_error {
public:
  AgentError(int status, std::string code, std::string message)
      : std::runtime_error(std::move(message)), status(status), code(std::move(code)) {}
  int status;
  std::string code;
};

struct AgentModelInput {
  AgentJson history;
  AgentJson tools;
  AgentJson sampling;
  std::shared_ptr<vulformer_continuation> continuation;
  bool summary = false;
  std::uint64_t reserve_output = 0;
};

struct AgentModelOutput {
  AgentJson items = AgentJson::array();
  AgentJson usage;
  std::string text;
  std::string finish;
  std::shared_ptr<vulformer_continuation> continuation;
};

using AgentModelEvent = std::function<void(std::string_view, AgentJson)>;
struct AgentModel {
  std::function<void(const AgentJson &, const AgentJson &)> validate;
  std::function<std::uint64_t(const AgentModelInput &)> measure;
  std::function<AgentModelOutput(const AgentModelInput &, const AgentModelEvent &,
                                 std::stop_token)> generate;
  std::uint64_t context_tokens = 0;
  std::uint64_t generation_tokens = 0;
};

struct AgentReply {
  int status;
  AgentJson body;
};

// Owns application conversations and agent runs. Native inference and tool
// execution are supplied by separate actors. A disconnected viewer owns no
// run, executor grant or native request.
class AgentService {
public:
  using Clock = std::function<AgentClock::time_point()>;
  class Events;

  AgentService(AgentModel, std::chrono::seconds retention,
               Clock clock = AgentClock::now);
  ~AgentService();
  AgentService(const AgentService &) = delete;
  AgentService &operator=(const AgentService &) = delete;

  AgentReply create(const AgentJson &);
  // A run or compaction retains the request's existing model route through
  // settlement, even if all event streams disconnect. Idle state owns none.
  AgentReply request(std::string_view method, std::string_view conversation,
                     std::string_view conversation_key, std::string_view action,
                     std::string_view executor_key, const AgentJson &body,
                     std::shared_ptr<const void> route = {});
  std::shared_ptr<Events> observe(std::string_view conversation,
                                 std::string_view conversation_key,
                                 std::uint64_t after,
                                 std::string_view executor_key = {},
                                 std::uint64_t generation = 0);
  void collect();
  void shutdown(bool interrupt = true);
  void drain();

private:
  struct Conversation;
  struct Registry;
  std::shared_ptr<Conversation> find(std::string_view id, std::string_view key);
  std::unique_ptr<Registry> registry_;
};

class AgentService::Events {
public:
  ~Events();
  AgentJson next(std::chrono::milliseconds wait);
  void disconnect() noexcept;

private:
  friend class AgentService;
  Events(std::shared_ptr<Conversation>, std::uint64_t after, std::uint64_t generation);
  std::shared_ptr<Conversation> conversation_;
  std::uint64_t after_;
  std::uint64_t generation_;
};

} // namespace vulformer::web_chat
