#pragma once

#include "../chat_tool_history.hpp"
#include <nlohmann/json_fwd.hpp>

namespace vulformer::web_chat {

enum class UserPartWire { ChatCompletions, Responses };

// Translates inline user parts into the native RGB8 view.
void parse_user_content_parts(const nlohmann::ordered_json &parts,
                              UserPartWire wire, bool image_input,
                              std::size_t maximum_bytes,
                              std::size_t earlier_message_bytes,
                              std::string &text,
                              std::vector<application::ChatImage> &images);

} // namespace vulformer::web_chat
