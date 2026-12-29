#pragma once

#include "tokenizer.hpp"
#include "templarity_chat_observation.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>

namespace vulformer {

enum class TemplarityChatFailure {
  InvalidModel,
  InvalidRequest,
  Unsupported,
  ServiceClosing,
  FallbackUnavailable,
  DeadlineExpired,
  ResourceLimit,
  OutOfMemory,
  Internal,
};

class TemplarityChatError final : public std::runtime_error {
public:
  TemplarityChatError(TemplarityChatFailure failure, std::string diagnostic);
  TemplarityChatFailure failure() const noexcept;

private:
  TemplarityChatFailure failure_;
};

struct TemplarityChatModelFacts {
  std::string raw_template;
  std::string tokenizer_identity;
  std::vector<ChatTemplateSpecialToken> special_tokens;
  std::string expected_template_hash;
};

// Copied semantic inputs, independent of each model's tool-call wire syntax.
// Arguments remain objects: a template may serialize JSON (Qwen) or traverse
// their keys and values in its own notation (Gemma).
class TemplarityToolCall final {
public:
  TemplarityToolCall(std::string id, std::string name, nlohmann::ordered_json arguments);
  const std::string &id() const noexcept { return id_; }
  const std::string &name() const noexcept { return name_; }
  nlohmann::ordered_json template_value() const;
private:
  std::string id_, name_;
  nlohmann::ordered_json arguments_;
};

// A historical message is immutable through this interface. Tool results bind
// by call ID, not name or position; the complete conversation resolves their
// function name before rendering.
class TemplarityChatMessage final {
public:
  // Recognized text roles, independent of a particular template's rendering.
  // Native input reuses this domain while retaining its own status mapping.
  static bool supports_role(std::string_view role) noexcept;
  TemplarityChatMessage(std::string role, std::string content);
  static TemplarityChatMessage user_with_images(
      std::string content, std::vector<std::size_t> image_offsets);
  static TemplarityChatMessage assistant(
      std::string content, std::vector<TemplarityToolCall> calls,
      std::optional<std::string> reasoning = std::nullopt);
  static TemplarityChatMessage tool_result(std::string call_id,
                                           nlohmann::ordered_json response);
  const std::string &role() const noexcept { return role_; }
  const std::vector<TemplarityToolCall> &calls() const noexcept { return calls_; }
  const std::string &result_call_id() const noexcept { return result_call_id_; }
  nlohmann::ordered_json template_value(std::string_view result_name = {}) const;
private:
  std::string role_, content_, result_call_id_;
  std::vector<std::size_t> image_offsets_;
  std::vector<TemplarityToolCall> calls_;
  std::optional<std::string> reasoning_;
  nlohmann::ordered_json response_;
};

// These declarations describe template inputs only. OC4's output-language
// owner separately compiles and qualifies their argument-schema subset.
class TemplarityChatTool final {
public:
  TemplarityChatTool(std::string name, std::string description,
                    nlohmann::ordered_json parameters);
  const std::string &name() const noexcept { return name_; }
  const nlohmann::ordered_json &parameters() const noexcept { return parameters_; }
  nlohmann::ordered_json template_value() const;
private:
  std::string name_, description_;
  nlohmann::ordered_json parameters_;
};

struct TemplarityRenderedChat {
  std::string operation_id;
  std::string utf8;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> generation_spans;
  TemplarityChatBackend backend = TemplarityChatBackend::Native;
};

// Template context policy, independent of how the model spells a call. Some
// templates consume result messages; others keep responses in the calling
// assistant turn. Correlation and ordering remain with this host in both cases.
enum class TemplarityToolResultPlacement { SeparateMessages, AssistantTurn };
// Immutable context policy: parts describe a template's input representation,
// not output channels. Ordering protects ID correlation when the template's
// wire format omits those IDs; default generic context preserves its old form.
struct TemplarityChatBinding {
  TemplarityChatBinding(
      TemplarityToolResultPlacement placement = TemplarityToolResultPlacement::SeparateMessages,
      bool parts = false, bool ordered_results = false) noexcept
      : result_placement(placement), content_parts(parts),
        order_tool_results(ordered_results) {}
  const TemplarityToolResultPlacement result_placement;
  const bool content_parts, order_tool_results;
};

class TemplarityChatHost final {
public:
  static constexpr std::size_t templarity_message_limit = 4096;
  static constexpr std::uint64_t operation_timeout_ms = 600000;

  TemplarityChatHost(TemplarityChatModelFacts facts,
                     std::size_t maximum_messages,
                     const std::vector<TemplarityChatTool> &tools = {},
                     TemplarityChatBinding binding = {});
  TemplarityChatHost(TemplarityChatModelFacts facts,
                     std::size_t maximum_messages,
                     std::string test_managed_root,
                     const std::vector<TemplarityChatTool> &tools = {},
                     TemplarityChatBinding binding = {});
  ~TemplarityChatHost();

  TemplarityChatHost(const TemplarityChatHost &) = delete;
  TemplarityChatHost &operator=(const TemplarityChatHost &) = delete;

  TemplarityRenderedChat
  render(const std::vector<TemplarityChatMessage> &messages,
         bool enable_thinking = true,
         const std::vector<TemplarityChatTool> &tools = {});
  const TemplarityRenderedChat &readiness_render() const noexcept;
  std::optional<TemplarityChatObservation> try_observe() const;
  bool close() noexcept;
  const TemplarityChatModelFacts &facts() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::string templarity_sha256_identity(std::string_view bytes);
std::string templarity_chat_semantic_identity(
    const TemplarityChatModelFacts &facts);
std::string templarity_managed_root_for_application();

} // namespace vulformer
