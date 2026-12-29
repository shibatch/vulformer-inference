#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vulformer::application {

// Owned, externally immutable copies of the native structured projection.
// Inference owns parsing; application history owns these values after the
// native result is freed and correlates tool replies by the supplied call ID.
class ToolCall final {
public:
  ToolCall(std::string id, std::string name, std::string arguments)
      : id_(std::move(id)), name_(std::move(name)), arguments_(std::move(arguments)) {}
  const std::string &id() const noexcept { return id_; }
  const std::string &name() const noexcept { return name_; }
  const std::string &arguments() const noexcept { return arguments_; }
private:
  std::string id_, name_, arguments_;
};

struct ChatImage {
  std::size_t text_byte_offset;
  std::uint32_t width, height;
  std::vector<std::uint8_t> rgb;
};

class ChatMessage final {
public:
  ChatMessage(std::string role, std::string content,
              std::string reasoning = {}, std::vector<ToolCall> calls = {},
              std::string call_id = {}, std::string response_json = {},
              std::vector<ChatImage> images = {})
      : role_(std::move(role)), content_(std::move(content)),
        reasoning_(std::move(reasoning)), calls_(std::move(calls)),
        call_id_(std::move(call_id)), response_json_(std::move(response_json)),
        images_(std::move(images)) {}
  const std::string &role() const noexcept { return role_; }
  const std::string &content() const noexcept { return content_; }
  const std::string &reasoning() const noexcept { return reasoning_; }
  const std::vector<ToolCall> &calls() const noexcept { return calls_; }
  const std::string &call_id() const noexcept { return call_id_; }
  const std::string &response_json() const noexcept { return response_json_; }
  const std::vector<ChatImage> &images() const noexcept { return images_; }
  std::size_t bytes() const noexcept {
    auto size = role_.size() + content_.size() + reasoning_.size() +
                call_id_.size() + response_json_.size();
    for (const auto &call : calls_)
      size += call.id().size() + call.name().size() + call.arguments().size();
    for (const auto &image : images_)
      size += image.rgb.size();
    return size;
  }
private:
  std::string role_, content_, reasoning_;
  std::vector<ToolCall> calls_;
  std::string call_id_, response_json_;
  std::vector<ChatImage> images_;
};

} // namespace vulformer::application
