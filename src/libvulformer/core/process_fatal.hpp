#pragma once

#include <cstdint>
#include <cstdio>
#include <exception>
#include <span>
#include "core/source_location.hpp"
#include "core/diagnostic_record.hpp"

namespace vulformer {

struct ProcessFatalContextValue {
  const char *name;
  std::uint64_t value;
};

// An installed application can persist fatal context without acquiring the
// ordinary logging mutex. Calls are synchronous; the views belong to the
// terminating thread and remain valid only for the duration of the call.
using ProcessFatalRecordSink = void (*)(const char *, std::span<const ProcessFatalContextValue>,
                                        SourceLocation) noexcept;
inline std::atomic<ProcessFatalRecordSink> process_fatal_record_sink{nullptr};

// Preserve bounded integer ownership state without allocating or formatting a
// dynamic message. Fatal callers use this only after ordinary recovery is no
// longer safe, so every label and value must already be available locally.
[[noreturn]] inline void process_fatal_invariant_with_context(
    const char *owner, std::span<const ProcessFatalContextValue> context,
    const vulformer::SourceLocation location =
        vulformer::SourceLocation::current()) noexcept {
  const auto fatal_sink = process_fatal_record_sink.load(std::memory_order_acquire);
  if (fatal_sink)
    fatal_sink(owner, context, location);
  std::fprintf(stderr, "Vulformer process-fatal invariant: %s", owner);
  for (const auto &entry : context)
    std::fprintf(stderr, " %s=%llu", entry.name,
                 static_cast<unsigned long long>(entry.value));
  std::fprintf(stderr, " at %s:%u in %s\n", location.file_name(),
               location.line(), location.function_name());
  std::fflush(stderr);
  if (!fatal_sink && diagnostic_record_sink.load(std::memory_order_acquire)) {
    emit_diagnostic_printf("Vulformer process-fatal invariant: %s at %s:%u in %s\n",
                           owner, location.file_name(), location.line(),
                           location.function_name());
    for (const auto &entry : context)
      emit_diagnostic_printf("  %s=%llu\n", entry.name,
                             static_cast<unsigned long long>(entry.value));
  }
  std::terminate();
}

// Call only inside a catch while the caller still owns its live claims. Print
// the original exception before a strict claim destructor can mask it during
// unwinding. Reporting adds no recovery, retry, or successful settlement.
[[noreturn]] inline void process_fatal_current_exception(
    const char *owner, std::span<const ProcessFatalContextValue> context,
    const vulformer::SourceLocation location =
        vulformer::SourceLocation::current()) noexcept {
  const auto exception = std::current_exception();
  if (exception) {
    try {
      std::rethrow_exception(exception);
    } catch (const std::exception &error) {
      std::fprintf(stderr, "Vulformer original exception: owner=%s reason=%s\n",
                   owner, error.what());
    } catch (...) {
      std::fprintf(stderr,
                   "Vulformer original exception: owner=%s reason=non-standard "
                   "exception\n",
                   owner);
    }
  }
  process_fatal_invariant_with_context(owner, context, location);
}

// Emit the context-free form through the same process-fatal mechanism so
// source location, flushing, and termination continue to have one owner.
[[noreturn]] inline void process_fatal_invariant(
    const char *owner,
    const vulformer::SourceLocation location =
        vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant_with_context(owner, {}, location);
}

} // namespace vulformer
