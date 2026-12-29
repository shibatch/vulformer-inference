#pragma once

#include <cstdint>
#include <string>

namespace vulformer {

enum class TemplarityChatBackend {
  Native,
  PythonFallback,
};

// Detached metadata only. No template, prompt, interpreter path or worker handle.
struct TemplarityChatObservation {
  TemplarityChatBackend last_renderer = TemplarityChatBackend::Native;
  std::uint64_t native_renders = 0, python_renders = 0;
  enum class Python { Unknown, Installed, Available, Disabled, Unavailable };
  Python python = Python::Unknown;
  std::string reason;
  bool operator==(const TemplarityChatObservation &) const = default;
};

} // namespace vulformer
