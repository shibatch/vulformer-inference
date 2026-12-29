#pragma once

#include <source_location>

namespace vulformer {

#if defined(__cpp_lib_source_location) && __cpp_lib_source_location >= 201907L
using SourceLocation = std::source_location;
#else
// Clang 14 has caller-location builtins but no std::source_location. Keep the
// same call-site capture for process-fatal diagnostics on that toolchain.
class SourceLocation {
public:
  static constexpr SourceLocation current(
      const char *file = __builtin_FILE(),
      const char *function = __builtin_FUNCTION(),
      unsigned line = __builtin_LINE()) noexcept {
    return SourceLocation(file, function, line);
  }

  constexpr const char *file_name() const noexcept { return file_; }
  constexpr const char *function_name() const noexcept { return function_; }
  constexpr unsigned line() const noexcept { return line_; }

private:
  constexpr SourceLocation(const char *file, const char *function,
                           unsigned line) noexcept
      : file_(file), function_(function), line_(line) {}

  const char *file_;
  const char *function_;
  unsigned line_;
};
#endif

} // namespace vulformer
