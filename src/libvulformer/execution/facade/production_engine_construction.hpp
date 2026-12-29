#pragma once

#include "execution/facade/production_memory_snapshot.hpp"
#include "execution/facade/execution_slot_idle_period.hpp"
#include "execution/facade/production_service_backend.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"

#include <chrono>
#include <functional>
#include <memory>

class Tokenizer;

namespace vulformer {

struct ProductionEngineConfig;

struct ProductionEngineConstruction {
  std::unique_ptr<ProductionServiceBackend> backend;
  std::shared_ptr<Tokenizer> tokenizer;
  ProductionEngineAppliedLimits applied_limits;
  std::function<ProductionMemorySnapshot()> memory_snapshot;
  std::chrono::milliseconds batch_wait_timeout{3000};
  bool immediate_prefill_start = false;
  bool host_result_retention = false;
  bool dynamic_execution_slots = false;
  bool wait_for_occupied_execution_slots = false;
  std::chrono::seconds execution_slot_idle_interval =
      ExecutionSlotIdlePeriod::default_interval;
  std::size_t initial_execution_slots = 0;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
  ComputationMode computation_mode =
      ComputationMode::Performance;
  int request_preparation_failures = 0;
};

ProductionEngineConstruction
make_production_engine_construction(ProductionEngineConfig config);

} // namespace vulformer
