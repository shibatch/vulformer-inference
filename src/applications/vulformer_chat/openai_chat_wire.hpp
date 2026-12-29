#pragma once
#include "web_chat_native_adapter.hpp"
#include <nlohmann/json.hpp>
#include <optional>

namespace vulformer::web_chat {

// Only a wire projection of already parsed native output. Call-end has no
// additional Chat Completions delta; the terminal finish reason authorizes use.
inline std::optional<nlohmann::json>
completion_fragment(const VulformerChatNativeFragment &fragment) {
  using Json = nlohmann::json;
  switch (fragment.kind) {
  case VULFORMER_OUTPUT_FRAGMENT_TEXT:
    if (!fragment.delta.empty())
      return Json{{"content", fragment.delta}};
    break;
  case VULFORMER_OUTPUT_FRAGMENT_REASONING:
    if (!fragment.delta.empty())
      return Json{{"reasoning_content", fragment.delta}};
    break;
  case VULFORMER_OUTPUT_FRAGMENT_CALL_BEGIN:
    return Json{
        {"tool_calls",
         Json::array(
             {{{"index", fragment.call_index},
               {"id", fragment.id},
               {"type", "function"},
               {"function", {{"name", fragment.name}, {"arguments", ""}}}}})}};
  case VULFORMER_OUTPUT_FRAGMENT_ARGUMENTS_JSON:
    return Json{
        {"tool_calls",
         Json::array({{{"index", fragment.call_index},
                       {"function", {{"arguments", fragment.delta}}}}})}};
  case VULFORMER_OUTPUT_FRAGMENT_CALL_END:
    break;
  }
  return std::nullopt;
}

inline nlohmann::json
completion_message(const VulformerChatNativeResult &result) {
  using Json = nlohmann::json;
  Json message{{"role", "assistant"}, {"content", result.content}};
  if (!result.reasoning.empty())
    message["reasoning_content"] = result.reasoning;
  if (!result.tool_calls.empty()) {
    message["tool_calls"] = Json::array();
    for (const auto &call : result.tool_calls)
      message["tool_calls"].push_back(
          {{"id", call.id()},
           {"type", "function"},
           {"function",
            {{"name", call.name()}, {"arguments", call.arguments()}}}});
    if (result.content.empty())
      message["content"] = nullptr;
  }
  return message;
}
} // namespace vulformer::web_chat
