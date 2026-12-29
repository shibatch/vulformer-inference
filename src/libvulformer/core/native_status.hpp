#pragma once
#include "text/utf8/utf8.hpp"
#include <algorithm>
#include <cstring>
#include <string_view>
#include <vulformer/vulformer.h>

namespace vulformer {
// Construct the native ABI's self-contained status, retaining a valid UTF-8
// reason prefix and zero-filled unused bytes. Shared by service and built-in
// providers; extension callback policy remains with their respective owners.
inline vulformer_status_t
make_native_status(vulformer_status_code_t code,
                   std::string_view reason = {}) noexcept {
  vulformer_status_t result{};
  result.code = code;
  if (code == VULFORMER_STATUS_OK)
    return result;
  reason = reason.substr(0, reason.find('\0'));
  auto count = std::min(reason.size(), sizeof(result.reason) - 1);
  while (count && !text::utf8::validate(reason.substr(0, count)))
    --count;
  if (count)
    std::memcpy(result.reason, reason.data(), count);
  return result;
}
} // namespace vulformer
