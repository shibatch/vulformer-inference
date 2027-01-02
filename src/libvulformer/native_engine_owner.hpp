#pragma once

#include "core/process_fatal.hpp"
#include <vulformer/vulformer.h>

namespace vulformer {

// Retire a private host's model and service only after every client has
// released its request. A renderer cleanup failure is terminal but still
// permits free. A retained native handle here contradicts the host's drain.
inline vulformer_status_t
retire_native_engine(vulformer_model *&model,
                     vulformer_service *&service) noexcept {
  vulformer_status_t outcome{};
  if (service) {
    outcome = vulformer_service_close(service);
    if (vulformer_service_free(service).code != VULFORMER_STATUS_OK)
      process_fatal_invariant("drained host retained a native service handle");
    service = nullptr;
  }
  if (model) {
    vulformer_model_free(model);
    model = nullptr;
  }
  return outcome;
}

} // namespace vulformer
