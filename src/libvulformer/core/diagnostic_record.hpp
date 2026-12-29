#pragma once

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <string_view>

namespace vulformer {

// Only producers with a reviewed, content-free record may use this sink.
// Raw stderr (including exception text and third-party output) stays local.
using DiagnosticRecordSink = void (*)(std::string_view) noexcept;
inline std::atomic<DiagnosticRecordSink> diagnostic_record_sink{nullptr};
using DiagnosticSystemSink = void (*)(std::string_view,
                                      std::string_view) noexcept;
inline std::atomic<DiagnosticSystemSink> diagnostic_system_sink{nullptr};

inline void emit_diagnostic_record(std::string_view record) noexcept {
  if (const auto sink = diagnostic_record_sink.load(std::memory_order_acquire))
    sink(record);
  else
    std::fwrite(record.data(), 1, record.size(), stderr);
}

// Native numeric diagnostics keep their traditional stderr spelling when
// managed logging is disabled. A bounded stack buffer is also safe to use
// from the ordinary failure path before std::terminate.
[[gnu::format(printf, 1, 2)]] inline void
emit_diagnostic_printf(const char *format, ...) noexcept {
  std::va_list arguments;
  va_start(arguments, format);
  if (const auto sink =
          diagnostic_record_sink.load(std::memory_order_acquire)) {
    char record[4096];
    const auto size = std::vsnprintf(record, sizeof(record), format, arguments);
    if (size > 0) {
      const auto length =
          std::min(static_cast<std::size_t>(size), sizeof(record) - 1);
      if (static_cast<std::size_t>(size) >= sizeof(record))
        record[length - 1] = '\n';
      sink({record, length});
    }
  } else {
    std::vfprintf(stderr, format, arguments);
  }
  va_end(arguments);
}

} // namespace vulformer
