#pragma once

#include <memory>

namespace vulformer {

struct PagedTransformerSchedulingObservation;

enum class ServiceObservationAvailability {
  Available,
  TemporarilyUnavailable,
  NotSupported,
  NotApplicable,
};

struct ServiceObservationRead {
  ServiceObservationAvailability availability =
      ServiceObservationAvailability::TemporarilyUnavailable;
  std::shared_ptr<const PagedTransformerSchedulingObservation> value;
  // Sampled from the service gate independently of the detached scheduling
  // snapshot, which can stay unchanged throughout a maintenance pause.
  bool kv_maintenance_paused = false;
};

} // namespace vulformer
