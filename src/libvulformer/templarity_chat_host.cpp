#include "templarity_chat_host.hpp"
#include "core/process_fatal.hpp"

#include "application_runtime_root.hpp"
#include "core/diagnostic_record.hpp"
#include "core/digest/sha256.hpp"
#include "io/file/file_io.hpp"
#include "templarity_integration_config.hpp"
#include "text/utf8/utf8.hpp"

#include <templarity/templarity_v0_2.h>

#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <utility>

static_assert(TEMPLARITY_V0_2_API_VERSION == 2);
static_assert(TEMPLARITY_V0_2_ABI_VERSION == 2);

namespace vulformer {
namespace {

using ResultOwner = std::unique_ptr<templarity_v0_2_result,
                                    decltype(&templarity_v0_2_result_release)>;
using FailureOwner =
    std::unique_ptr<templarity_v0_2_logical_failure,
                    decltype(&templarity_v0_2_logical_failure_release)>;

// Input policy over the canonical UTF-8 validator; empty content is valid,
// whereas identities must be nonempty. No template syntax is inferred here.
void require_chat_text(std::string_view text, bool identity = false) {
  if ((identity && text.empty()) || !text::utf8::validate(text) ||
      text.find('\0') != std::string_view::npos)
    throw TemplarityChatError(
        TemplarityChatFailure::InvalidRequest,
        "CHAT text must be valid UTF-8 without NUL; identities must be nonempty");
}

templarity_v0_2_byte_view view(std::string_view value) noexcept {
  return {reinterpret_cast<const std::uint8_t *>(value.data()), value.size()};
}

std::string copy(templarity_v0_2_byte_view value) {
  if (value.size != 0 && value.data == nullptr)
    throw TemplarityChatError(TemplarityChatFailure::Internal,
                              "Templarity returned an invalid byte view");
  return {value.data == nullptr ? ""
                                : reinterpret_cast<const char *>(value.data),
          value.size};
}

bool equals(templarity_v0_2_byte_view left, std::string_view right) noexcept {
  return left.size == right.size() &&
         (left.size == 0 ||
          (left.data != nullptr &&
           std::memcmp(left.data, right.data(), left.size) == 0));
}

bool equals(const templarity_v0_2_sha256 &left,
            const std::array<std::uint8_t, 32> &right) noexcept {
  return std::equal(std::begin(left.bytes), std::end(left.bytes),
                    right.begin());
}

void append_u64(std::string &output, std::uint64_t value) {
  for (int shift = 56; shift >= 0; shift -= 8)
    output.push_back(static_cast<char>((value >> shift) & 0xff));
}

void append_frame(std::string &output, std::string_view value) {
  append_u64(output, value.size());
  output.append(value);
}

TemplarityChatFailure
classify_logical(templarity_v0_2_logical_category category) noexcept {
  switch (category) {
  case TEMPLARITY_V0_2_CATEGORY_INVALID_REQUEST:
    return TemplarityChatFailure::InvalidRequest;
  case TEMPLARITY_V0_2_CATEGORY_RESOURCE_LIMIT:
    return TemplarityChatFailure::ResourceLimit;
  case TEMPLARITY_V0_2_CATEGORY_FALLBACK_UNAVAILABLE:
    return TemplarityChatFailure::FallbackUnavailable;
  case TEMPLARITY_V0_2_CATEGORY_DEADLINE_EXPIRED:
    return TemplarityChatFailure::DeadlineExpired;
  case TEMPLARITY_V0_2_CATEGORY_TEMPLATE_SELECTION:
  case TEMPLARITY_V0_2_CATEGORY_UNSUPPORTED_ENVIRONMENT:
  case TEMPLARITY_V0_2_CATEGORY_TEMPLATE_SYNTAX:
  case TEMPLARITY_V0_2_CATEGORY_UNDEFINED_USE:
  case TEMPLARITY_V0_2_CATEGORY_TEMPLATE_CONTROLLED:
  case TEMPLARITY_V0_2_CATEGORY_TEMPLATE_EVALUATION:
  case TEMPLARITY_V0_2_CATEGORY_CONTINUATION_FAILURE:
  case TEMPLARITY_V0_2_CATEGORY_NATIVE_INELIGIBLE:
  case TEMPLARITY_V0_2_CATEGORY_FALLBACK_DISABLED:
    return TemplarityChatFailure::Unsupported;
  case TEMPLARITY_V0_2_CATEGORY_CANCELLED:
    return TemplarityChatFailure::ServiceClosing;
  case TEMPLARITY_V0_2_CATEGORY_COMPARISON_MISMATCH:
  case TEMPLARITY_V0_2_CATEGORY_INTERNAL_INVARIANT:
  default:
    return TemplarityChatFailure::Internal;
  }
}

[[noreturn]] void fail_invocation(const char *operation,
                                  templarity_v0_2_invocation_status status) {
  const auto failure =
      status == TEMPLARITY_V0_2_INVOKE_OUT_OF_MEMORY
          ? TemplarityChatFailure::OutOfMemory
          : ((status == TEMPLARITY_V0_2_INVOKE_RENDERER_CLOSING ||
              status == TEMPLARITY_V0_2_INVOKE_RENDERER_CLOSED)
                 ? TemplarityChatFailure::ServiceClosing
                 : TemplarityChatFailure::Internal);
  throw TemplarityChatError(
      failure, std::string(operation) + " returned invocation status " +
                   std::to_string(static_cast<int>(status)));
}

TemplarityChatObservation installed_support(const std::string &managed_root) {
  constexpr std::size_t maximum_report_bytes = 32 * 1024;
  constexpr std::size_t maximum_reason_bytes = 64;
  const auto path = std::filesystem::path(managed_root).parent_path() /
                    templarity_integration::fallback_report_filename;
  std::error_code status_error;
  if (!std::filesystem::is_regular_file(path, status_error))
    return {};
  const auto bytes = file_io::read_prefix_at_most(path, maximum_report_bytes);
  if (!bytes)
    return {};
  const auto &data = bytes.value();
  const auto report = nlohmann::json::parse(data.begin(), data.end(), nullptr, false);
  const auto schema = report.find("schema");
  const auto reason = report.find("reason");
  if (schema == report.end() || *schema != "templarity.private-fallback-provision-report.v1" ||
      reason == report.end() || !reason->is_string())
    return {};
  const auto &value = reason->get_ref<const std::string &>();
  if (value.empty() || value.size() > maximum_reason_bytes ||
      value.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos)
    return {};
  TemplarityChatObservation result;
  using Python = TemplarityChatObservation::Python;
  const auto outcome = report.find("outcome");
  if (outcome != report.end() && *outcome == "ready")
    result.python = Python::Installed;
  else if (value == "off")
    result.python = Python::Disabled;
  else if (outcome != report.end() && (*outcome == "native_only" || *outcome == "failed"))
    result.python = Python::Unavailable;
  result.reason = value;
  return result;
}

[[noreturn]] void fail_logical(const char *operation,
                               std::string_view expected_operation_id,
                               std::string_view template_identity,
                               const std::string &install_reason,
                               templarity_v0_2_logical_failure *raw_failure) {
  FailureOwner failure(raw_failure, &templarity_v0_2_logical_failure_release);
  if (!failure)
    throw TemplarityChatError(TemplarityChatFailure::Internal,
                              "Templarity omitted a logical failure owner");
  templarity_v0_2_logical_failure_info info{};
  info.struct_size = sizeof(info);
  info.abi_version = TEMPLARITY_V0_2_ABI_VERSION;
  const auto inspected =
      templarity_v0_2_logical_failure_get_info(failure.get(), &info);
  if (inspected != TEMPLARITY_V0_2_INVOKE_OK ||
      info.operation_id_state !=
          TEMPLARITY_V0_2_FAILURE_OPERATION_ID_AVAILABLE ||
      !equals(info.operation_id, expected_operation_id))
    throw TemplarityChatError(
        TemplarityChatFailure::Internal,
        "Templarity logical failure correlation is invalid");
  std::string diagnostic = std::string(operation) +
      ": category=" + std::to_string(static_cast<int>(info.category)) +
      " detail=" + std::to_string(static_cast<int>(info.detail));
  if (info.category == TEMPLARITY_V0_2_CATEGORY_FALLBACK_UNAVAILABLE &&
      info.detail == TEMPLARITY_V0_2_DETAIL_QUALIFIED_FALLBACK_UNAVAILABLE) {
    diagnostic += ". The Templarity Python worker is unavailable";
    if (!install_reason.empty())
      diagnostic += " (last install: " + install_reason + ")";
    diagnostic += ". Template " + std::string(template_identity);
  }
  if (info.diagnostic.state == TEMPLARITY_V0_2_VIEW_PRESENT) {
    const auto provided = copy(info.diagnostic.value);
    if (!provided.empty())
      diagnostic += ": " + provided;
  } else if (info.diagnostic.state != TEMPLARITY_V0_2_VIEW_ABSENT) {
    throw TemplarityChatError(TemplarityChatFailure::Internal,
                              "Templarity failure diagnostic state is invalid");
  }
  throw TemplarityChatError(classify_logical(info.category),
                            std::move(diagnostic));
}

nlohmann::ordered_json
make_context(const TemplarityChatModelFacts &facts,
             const std::vector<TemplarityChatMessage> &messages,
             bool enable_thinking,
             const std::vector<TemplarityChatTool> &tools,
             const TemplarityChatBinding &binding) {
  nlohmann::ordered_json context = nlohmann::ordered_json::object();
  auto copied_messages = nlohmann::ordered_json::array();
  // Correlation is conversation-local. Keep consumed IDs as well, so a later
  // call cannot accidentally reuse an earlier call's identity. All this CPU
  // work precedes renderer invocation and holds no service/renderer lock.
  std::set<std::string> seen_calls;
  std::map<std::string, std::pair<std::string, std::size_t>> pending_calls;
  auto ordered_results = nlohmann::ordered_json::array();
  for (const auto &message : messages) {
    if (message.role() == "tool") {
      const auto found = pending_calls.find(message.result_call_id());
      if (found == pending_calls.end())
        throw TemplarityChatError(
            TemplarityChatFailure::InvalidRequest,
            "CHAT tool result has an unknown or already answered call ID");
      auto value = message.template_value(found->second.first);
      if (binding.result_placement == TemplarityToolResultPlacement::AssistantTurn) {
        // Every pending call belongs to the last assistant turn. Store results
        // in call order, not arrival order, and never emit a duplicate tool turn.
        copied_messages.back()["tool_responses"][found->second.second] =
            std::move(value["tool_responses"][0]);
      } else if (binding.order_tool_results) {
        ordered_results[found->second.second] = std::move(value);
      } else {
        copied_messages.push_back(std::move(value));
      }
      pending_calls.erase(found);
      if (pending_calls.empty() && !ordered_results.empty()) {
        for (auto &result : ordered_results) copied_messages.push_back(std::move(result));
        ordered_results.clear();
      }
      continue;
    }
    if (!pending_calls.empty())
      throw TemplarityChatError(
          TemplarityChatFailure::InvalidRequest,
          "CHAT must answer every pending tool call before the next turn");
    std::size_t call_order = 0;
    for (const auto &call : message.calls()) {
      if (!seen_calls.insert(call.id()).second)
        throw TemplarityChatError(TemplarityChatFailure::InvalidRequest,
                                 "CHAT tool call ID is duplicated");
      pending_calls.emplace(call.id(), std::pair{call.name(), call_order++});
    }
    copied_messages.push_back(message.template_value());
  }
  if (!pending_calls.empty())
    throw TemplarityChatError(TemplarityChatFailure::InvalidRequest,
                             "CHAT ends with unanswered tool calls");
  // Content representation belongs to the template binding. Tool parts retain
  // response values, while other roles contain text parts; neither path turns
  // a structured result back into a JSON string or emits it twice.
  if (binding.content_parts)
    for (auto &message : copied_messages) {
      if (message["role"] == "tool")
        message["content"] = message["tool_responses"];
      else if (message["content"].is_string())
        message["content"] = nlohmann::ordered_json::array(
            {{{"type", "text"}, {"text", std::move(message["content"])}}});
    }
  context["messages"] = std::move(copied_messages);
  if (!tools.empty()) {
    auto declarations = nlohmann::ordered_json::array();
    std::set<std::string> names;
    for (const auto &tool : tools) {
      if (!names.insert(tool.name()).second)
        throw TemplarityChatError(TemplarityChatFailure::InvalidRequest,
                                 "CHAT tool declaration name is duplicated");
      declarations.push_back(tool.template_value());
    }
    context["tools"] = std::move(declarations);
  }
  // The model template owns the meaning of this value; the host preserves its
  // rendered bytes without parsing reasoning spans or changing output channels.
  context["enable_thinking"] = enable_thinking;
  for (const auto &token : facts.special_tokens) {
    if (token.name.empty() || token.name == "messages" ||
        token.name == "enable_thinking" || token.name == "tools" ||
        context.contains(token.name))
      throw TemplarityChatError(
          TemplarityChatFailure::InvalidModel,
          "CHAT special-token roles are incomplete or duplicated");
    context[token.name] = token.value;
  }
  return context;
}

struct RequestStorage {
  std::string operation_id;
  std::string context_json;
  templarity_v0_2_render_request request{};

  RequestStorage(std::string operation, const TemplarityChatModelFacts &facts,
                 const std::vector<TemplarityChatMessage> &messages,
                 bool enable_thinking,
                 const std::vector<TemplarityChatTool> &tools,
                 const TemplarityChatBinding &binding)
      : operation_id(std::move(operation)),
        context_json(make_context(facts, messages, enable_thinking, tools,
                                  binding).dump()) {
    request.struct_size = sizeof(request);
    request.abi_version = TEMPLARITY_V0_2_ABI_VERSION;
    request.operation_id = view(operation_id);
    request.template_kind = TEMPLARITY_V0_2_TEMPLATE_SINGLE;
    request.template_source = view(facts.raw_template);
    request.context_json = view(context_json);
    request.add_generation_prompt = TEMPLARITY_V0_2_NULLABLE_BOOL_TRUE;
    request.continuation = TEMPLARITY_V0_2_CONTINUATION_ABSENT;
    request.track_generation = TEMPLARITY_V0_2_OPTIONAL_BOOL_TRUE;
    request.add_special_tokens = TEMPLARITY_V0_2_FALSE;
    request.fallback_policy = TEMPLARITY_V0_2_ALLOW_PYTHON;
    request.tokenizer_identity = view(facts.tokenizer_identity);
    request.operation_timeout_ms = TemplarityChatHost::operation_timeout_ms;
  }
};

} // namespace

TemplarityToolCall::TemplarityToolCall(std::string id, std::string name,
                                     nlohmann::ordered_json arguments)
    : id_(std::move(id)), name_(std::move(name)),
      arguments_(std::move(arguments)) {
  require_chat_text(id_, true);
  require_chat_text(name_, true);
  if (!arguments_.is_object())
    throw TemplarityChatError(TemplarityChatFailure::InvalidRequest,
                             "CHAT tool arguments must be a JSON object");
}

nlohmann::ordered_json TemplarityToolCall::template_value() const {
  return {{"id", id_}, {"type", "function"},
          {"function", {{"name", name_}, {"arguments", arguments_}}}};
}

bool TemplarityChatMessage::supports_role(std::string_view role) noexcept {
  return role == "user" || role == "assistant" || role == "system" ||
      role == "developer" || role == "tool";
}

TemplarityChatMessage::TemplarityChatMessage(std::string role,
                                           std::string content)
    : role_(std::move(role)), content_(std::move(content)) {
  require_chat_text(content_);
  if (!supports_role(role_))
    throw TemplarityChatError(TemplarityChatFailure::InvalidRequest,
                             "CHAT message role is unsupported");
}

TemplarityChatMessage TemplarityChatMessage::user_with_images(
    std::string content, std::vector<std::size_t> image_offsets) {
  TemplarityChatMessage message("user", std::move(content));
  std::size_t previous = 0;
  for (const auto offset : image_offsets) {
    if (offset < previous || offset > message.content_.size() ||
        !text::utf8::validate(std::string_view(message.content_).substr(
            previous, offset - previous)))
      throw TemplarityChatError(
          TemplarityChatFailure::InvalidRequest,
          "CHAT image offset must be an ordered UTF-8 boundary");
    previous = offset;
  }
  if (!text::utf8::validate(std::string_view(message.content_).substr(previous)))
    throw TemplarityChatError(
        TemplarityChatFailure::InvalidRequest,
        "CHAT image offset must be an ordered UTF-8 boundary");
  message.image_offsets_ = std::move(image_offsets);
  return message;
}

TemplarityChatMessage TemplarityChatMessage::assistant(
    std::string content, std::vector<TemplarityToolCall> calls,
    std::optional<std::string> reasoning) {
  if (reasoning)
    require_chat_text(*reasoning);
  TemplarityChatMessage message("assistant", std::move(content));
  message.calls_ = std::move(calls);
  message.reasoning_ = std::move(reasoning);
  return message;
}

TemplarityChatMessage TemplarityChatMessage::tool_result(
    std::string call_id, nlohmann::ordered_json response) {
  require_chat_text(call_id, true);
  // Text templates consume content. Structured templates additionally receive
  // the original response value, never JSON text masquerading as a mapping.
  auto content = response.is_string() ? response.get<std::string>()
                                      : response.dump();
  TemplarityChatMessage message("tool", std::move(content));
  message.result_call_id_ = std::move(call_id);
  message.response_ = std::move(response);
  return message;
}

nlohmann::ordered_json
TemplarityChatMessage::template_value(std::string_view result_name) const {
  nlohmann::ordered_json value{{"role", role_}, {"content", content_}};
  if (!image_offsets_.empty()) {
    auto parts = nlohmann::ordered_json::array();
    std::size_t begin = 0;
    for (const auto offset : image_offsets_) {
      if (offset != begin)
        parts.push_back({{"type", "text"},
                         {"text", content_.substr(begin, offset - begin)}});
      parts.push_back({{"type", "image"}});
      begin = offset;
    }
    if (begin < content_.size())
      parts.push_back({{"type", "text"}, {"text", content_.substr(begin)}});
    value["content"] = std::move(parts);
  }
  if (reasoning_)
    value["reasoning_content"] = *reasoning_;
  if (!calls_.empty()) {
    auto calls = nlohmann::ordered_json::array();
    for (const auto &call : calls_)
      calls.push_back(call.template_value());
    value["tool_calls"] = std::move(calls);
  }
  if (role_ == "tool") {
    if (result_call_id_.empty() || result_name.empty())
      throw TemplarityChatError(TemplarityChatFailure::InvalidRequest,
                               "CHAT tool result has no correlated call");
    value["tool_call_id"] = result_call_id_;
    value["name"] = result_name;
    value["tool_responses"] = nlohmann::ordered_json::array(
        {{{"name", result_name}, {"response", response_}}});
  }
  return value;
}

TemplarityChatTool::TemplarityChatTool(std::string name, std::string description,
                                     nlohmann::ordered_json parameters)
    : name_(std::move(name)), description_(std::move(description)),
      parameters_(std::move(parameters)) {
  require_chat_text(name_, true);
  require_chat_text(description_);
  if (!parameters_.is_object() && !parameters_.is_boolean())
    throw TemplarityChatError(TemplarityChatFailure::InvalidRequest,
                             "CHAT tool parameters must be a JSON Schema");
}

nlohmann::ordered_json TemplarityChatTool::template_value() const {
  return {{"type", "function"},
          {"function", {{"name", name_}, {"description", description_},
                        {"parameters", parameters_}}}};
}

struct TemplarityChatHost::Impl {
  explicit Impl(TemplarityChatBinding value) : binding(value) {}
  const TemplarityChatBinding binding;
  TemplarityChatModelFacts facts;
  std::string managed_root, install_reason;
  std::size_t maximum_messages = 0;
  templarity_v0_2_renderer *renderer = nullptr;
  std::atomic<std::uint64_t> next_operation_id{1};
  // Protect completed render metadata only. Counters and summary reads take
  // O(1) work. Status uses try_lock. Copying or updating the reason takes
  // O(n) for n <= 64 bytes and may allocate. No nested service lock,
  // rendering, logging or worker I/O occurs here. Wait time is unmeasured.
  std::mutex observation_mutex;
  TemplarityChatObservation observation;
  TemplarityRenderedChat readiness;
  std::once_flag close_once;
  bool close_succeeded = false;
  std::atomic<bool> close_called{false};
  std::atomic<bool> close_failure_reported{false};

  void report_python_fallback(const char *phase, std::uint64_t count) const noexcept {
    emit_diagnostic_printf(
        "CHAT_TEMPLATE_FALLBACK severity=warning phase=%s feature=native_chat_template "
        "reason=no_eligible_native_formatter replacement=templarity_python_worker "
        "template=%s count=%llu\n",
        phase, facts.expected_template_hash.c_str(),
        static_cast<unsigned long long>(count));
  }

  std::string operation_id() {
    auto current = next_operation_id.load(std::memory_order_relaxed);
    for (;;) {
      if (current == std::numeric_limits<std::uint64_t>::max())
        throw TemplarityChatError(TemplarityChatFailure::ResourceLimit,
                                  "Templarity operation IDs are exhausted");
      if (next_operation_id.compare_exchange_weak(current, current + 1,
                                                  std::memory_order_relaxed,
                                                  std::memory_order_relaxed))
        break;
    }
    std::array<char, 20> digits{};
    const auto converted =
        std::to_chars(digits.data(), digits.data() + digits.size(), current);
    if (converted.ec != std::errc())
      throw TemplarityChatError(TemplarityChatFailure::Internal,
                                "Templarity operation ID encoding failed");
    return "vulformer-chat-render-" + std::string(digits.data(), converted.ptr);
  }

  void report_python_fallback_summary() noexcept {
    std::uint64_t count;
    {
      std::lock_guard lock(observation_mutex);
      count = observation.python_renders;
    }
    if (count > 1)
      report_python_fallback("summary", count);
  }

  bool close() noexcept {
    if (renderer == nullptr)
      return true;
    std::call_once(close_once, [this] {
      const auto status = templarity_v0_2_renderer_close(renderer);
      report_python_fallback_summary();
      close_succeeded = status == TEMPLARITY_V0_2_INVOKE_OK;
      close_called.store(true, std::memory_order_release);
      if (!close_succeeded)
        close_failure_reported.store(true, std::memory_order_release);
    });
    return close_succeeded;
  }

  ~Impl() {
    if (renderer == nullptr)
      return;
    const auto released = templarity_v0_2_renderer_release(renderer);
    renderer = nullptr;
    if (!close_called.load(std::memory_order_acquire))
      report_python_fallback_summary();
    if (released != TEMPLARITY_V0_2_INVOKE_OK &&
        (!close_called.load(std::memory_order_acquire) ||
         !close_failure_reported.load(std::memory_order_acquire)))
      ::vulformer::process_fatal_invariant("templarity chat host invariant");
  }
};

TemplarityChatError::TemplarityChatError(TemplarityChatFailure failure,
                                         std::string diagnostic)
    : std::runtime_error(std::move(diagnostic)), failure_(failure) {}

TemplarityChatFailure TemplarityChatError::failure() const noexcept {
  return failure_;
}

std::string templarity_sha256_identity(std::string_view bytes) {
  return digest::prefixed_sha256(digest::sha256(bytes));
}

std::string
templarity_chat_semantic_identity(const TemplarityChatModelFacts &facts) {
  if (facts.expected_template_hash !=
      templarity_sha256_identity(facts.raw_template))
    throw TemplarityChatError(TemplarityChatFailure::InvalidModel,
                              "CHAT template identity is inconsistent");
  std::string canonical = "vulformer.chat-templarity.v0.2";
  append_frame(canonical, "single");
  append_frame(canonical, facts.expected_template_hash);
  append_frame(canonical, facts.tokenizer_identity);
  append_frame(canonical, "false");
  append_frame(canonical, templarity_integration::logical_contract_identity);
  append_frame(canonical, "2");
  append_frame(canonical, "2");
  return templarity_sha256_identity(canonical);
}

std::string templarity_managed_root_for_application() {
  try {
    return (application_runtime_root() /
            std::filesystem::path(
                templarity_integration::managed_root_relative))
        .string();
  } catch (const std::exception &error) {
    throw TemplarityChatError(
        TemplarityChatFailure::FallbackUnavailable,
        std::string("CHAT runtime-root configuration is unavailable: ") +
            error.what());
  }
}

TemplarityChatHost::TemplarityChatHost(TemplarityChatModelFacts facts,
                                       std::size_t maximum_messages,
                                       const std::vector<TemplarityChatTool> &tools,
                                       TemplarityChatBinding binding)
    : TemplarityChatHost(std::move(facts), maximum_messages,
                         templarity_managed_root_for_application(), tools,
                         binding) {}

TemplarityChatHost::TemplarityChatHost(TemplarityChatModelFacts facts,
                                       std::size_t maximum_messages,
                                       std::string test_managed_root,
                                       const std::vector<TemplarityChatTool> &tools,
                                       TemplarityChatBinding binding)
    : impl_(std::make_unique<Impl>(binding)) {
  if (facts.raw_template.empty() || facts.tokenizer_identity.empty() ||
      facts.expected_template_hash !=
          templarity_sha256_identity(facts.raw_template))
    throw TemplarityChatError(
        TemplarityChatFailure::InvalidModel,
        "CHAT model facts are incomplete or inconsistent");
  if (maximum_messages == 0 || maximum_messages > templarity_message_limit)
    throw TemplarityChatError(
        TemplarityChatFailure::ResourceLimit,
        "CHAT message capacity exceeds Templarity limits");
  if (!std::filesystem::path(test_managed_root).is_absolute())
    throw TemplarityChatError(TemplarityChatFailure::FallbackUnavailable,
                              "Templarity managed root must be absolute");
  impl_->facts = std::move(facts);
  impl_->managed_root = std::move(test_managed_root);
  impl_->maximum_messages = maximum_messages;
  impl_->observation = installed_support(impl_->managed_root);
  impl_->install_reason = impl_->observation.reason;

  templarity_v0_2_renderer_config config{};
  config.struct_size = sizeof(config);
  config.abi_version = TEMPLARITY_V0_2_ABI_VERSION;
  config.managed_fallback_root.state = TEMPLARITY_V0_2_VIEW_PRESENT;
  config.managed_fallback_root.value = view(impl_->managed_root);
  const auto created =
      templarity_v0_2_renderer_create(&config, &impl_->renderer);
  if (created != TEMPLARITY_V0_2_INVOKE_OK || impl_->renderer == nullptr)
    fail_invocation("Templarity renderer creation", created);

  try {
    std::vector<TemplarityChatMessage> readiness_messages{{"user", "probe"}};
    if (maximum_messages >= 3)
      readiness_messages = {
          {"user", "probe"}, {"assistant", "ready"}, {"user", "probe"}};
    // Qualify the actual declaration context before publishing a service, not
    // just a text-only template branch that may never execute tool bindings.
    impl_->readiness = render(readiness_messages, true, tools);
  } catch (...) {
    if (!impl_->close())
      throw TemplarityChatError(
          TemplarityChatFailure::Internal,
          "Templarity readiness failed and renderer cleanup did not complete");
    throw;
  }
}

TemplarityChatHost::~TemplarityChatHost() = default;

std::optional<TemplarityChatObservation> TemplarityChatHost::try_observe() const {
  std::unique_lock lock(impl_->observation_mutex, std::try_to_lock);
  if (!lock.owns_lock()) return std::nullopt;
  return impl_->observation;
}

TemplarityRenderedChat
TemplarityChatHost::render(const std::vector<TemplarityChatMessage> &messages,
                          bool enable_thinking,
                          const std::vector<TemplarityChatTool> &tools) {
  if (messages.empty() || messages.size() > impl_->maximum_messages)
    throw TemplarityChatError(
        TemplarityChatFailure::InvalidRequest,
        "CHAT message count is outside the service limit");
  RequestStorage request(impl_->operation_id(), impl_->facts, messages,
                         enable_thinking, tools, impl_->binding);
  templarity_v0_2_result *raw_result = nullptr;
  templarity_v0_2_logical_failure *raw_failure = nullptr;
  const auto status = templarity_v0_2_renderer_render(
      impl_->renderer, &request.request, &raw_result, &raw_failure);
  ResultOwner result(raw_result, &templarity_v0_2_result_release);
  FailureOwner failure(raw_failure, &templarity_v0_2_logical_failure_release);
  if (status == TEMPLARITY_V0_2_INVOKE_LOGICAL_FAILURE) {
    if (result || !failure)
      throw TemplarityChatError(
          TemplarityChatFailure::Internal,
          "Templarity published inconsistent logical-failure outputs");
    try {
      fail_logical("Templarity CHAT render failed", request.operation_id,
                   impl_->facts.expected_template_hash, impl_->install_reason,
                   failure.release());
    } catch (const TemplarityChatError &error) {
      if (error.failure() == TemplarityChatFailure::FallbackUnavailable) {
        std::lock_guard lock(impl_->observation_mutex);
        auto &stats = impl_->observation;
        using Python = TemplarityChatObservation::Python;
        if (stats.python != Python::Disabled && stats.python != Python::Unavailable) {
          stats.python = Python::Unavailable;
          stats.reason = "worker_unavailable";
        }
      }
      throw;
    }
  }
  if (status != TEMPLARITY_V0_2_INVOKE_OK) {
    if (result || failure)
      throw TemplarityChatError(
          TemplarityChatFailure::Internal,
          "Templarity published outputs for an invocation failure");
    fail_invocation("Templarity CHAT render", status);
  }
  if (!result || failure)
    throw TemplarityChatError(
        TemplarityChatFailure::Internal,
        "Templarity omitted or duplicated a successful result owner");

  templarity_v0_2_result_info info{};
  info.struct_size = sizeof(info);
  info.abi_version = TEMPLARITY_V0_2_ABI_VERSION;
  if (templarity_v0_2_result_get_info(result.get(), &info) !=
      TEMPLARITY_V0_2_INVOKE_OK)
    throw TemplarityChatError(TemplarityChatFailure::Internal,
                              "Templarity result inspection failed");
  const auto rendered = copy(info.rendered_utf8);
  const auto source_digest = digest::sha256(impl_->facts.raw_template).bytes;
  const auto rendered_digest = digest::sha256(rendered).bytes;
  const bool backend_allowed =
      info.backend == TEMPLARITY_V0_2_BACKEND_NATIVE ||
      info.backend == TEMPLARITY_V0_2_BACKEND_PYTHON_FALLBACK;
  if (!equals(info.operation_id, request.operation_id) ||
      info.template_kind != TEMPLARITY_V0_2_TEMPLATE_SINGLE ||
      info.selected_template_name.state != TEMPLARITY_V0_2_VIEW_ABSENT ||
      !equals(info.selected_source_sha256, source_digest) ||
      !equals(info.tokenizer_identity, impl_->facts.tokenizer_identity) ||
      info.add_special_tokens != TEMPLARITY_V0_2_FALSE ||
      !equals(info.rendered_sha256, rendered_digest) || !backend_allowed ||
      !text::utf8::validate(rendered))
    throw TemplarityChatError(TemplarityChatFailure::Internal,
                              "Templarity result correlation is invalid");
  if (info.generation_spans.count != 0 && info.generation_spans.data == nullptr)
    throw TemplarityChatError(TemplarityChatFailure::Internal,
                              "Templarity generation spans are invalid");

  TemplarityRenderedChat output;
  output.operation_id = request.operation_id;
  output.utf8 = rendered;
  output.backend = info.backend == TEMPLARITY_V0_2_BACKEND_NATIVE
                       ? TemplarityChatBackend::Native
                       : TemplarityChatBackend::PythonFallback;
  output.generation_spans.reserve(info.generation_spans.count);
  std::uint64_t prior = 0;
  for (std::size_t index = 0; index < info.generation_spans.count; ++index) {
    const auto &span = info.generation_spans.data[index];
    if (span.start_byte > span.end_byte || span.start_byte < prior ||
        span.end_byte > output.utf8.size() ||
        !text::utf8::is_scalar_boundary(
            output.utf8, static_cast<std::size_t>(span.start_byte)) ||
        !text::utf8::is_scalar_boundary(
            output.utf8, static_cast<std::size_t>(span.end_byte)))
      throw TemplarityChatError(TemplarityChatFailure::Internal,
                                "Templarity generation spans are invalid");
    output.generation_spans.emplace_back(span.start_byte, span.end_byte);
    prior = span.end_byte;
  }
  bool first_python = false;
  {
    std::lock_guard lock(impl_->observation_mutex);
    auto &stats = impl_->observation;
    stats.last_renderer = output.backend;
    if (output.backend == TemplarityChatBackend::PythonFallback) {
      first_python = ++stats.python_renders == 1;
      stats.python = TemplarityChatObservation::Python::Available;
      stats.reason.clear();
    } else {
      ++stats.native_renders;
    }
  }
  if (first_python) impl_->report_python_fallback("first", 1);
  return output;
}

const TemplarityRenderedChat &
TemplarityChatHost::readiness_render() const noexcept {
  return impl_->readiness;
}

bool TemplarityChatHost::close() noexcept { return impl_->close(); }

const TemplarityChatModelFacts &TemplarityChatHost::facts() const noexcept {
  return impl_->facts;
}

} // namespace vulformer
