#include "execution/service_runtime/decode_route_trace.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

namespace vulformer {
void DecodeRouteTrace::set_logging_enabled(bool enabled) noexcept {
  set_execution_diagnostic_logging_enabled(enabled);
}

bool DecodeRouteTrace::logging_enabled() noexcept {
  return execution_diagnostic_logging_enabled();
}
} // namespace vulformer
