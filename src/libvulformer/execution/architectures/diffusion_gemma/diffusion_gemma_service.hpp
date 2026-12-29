#pragma once

#include "execution/architectures/diffusion_gemma/diffusion_gemma_generation.hpp"
#include "execution/facade/production_engine_construction.hpp"
#include "execution/service_runtime/service_capacity_planner.hpp"

#include <functional>

namespace vulformer::diffusion_gemma {

struct CpuServiceConfig {
  ModelPackage model;
  CpuGenerationLimits generation;
  ProductionEngineAppliedLimits limits;
  std::size_t active_requests;
  std::size_t pending_submissions;
  std::size_t completed_results;
  RetainedContinuationLimits retention;
  bool host_result_retention = true;
  bool dynamic_execution_slots = false;
  std::chrono::seconds slot_idle_interval =
      ExecutionSlotIdlePeriod::default_interval;
  std::function<void(ProductionServiceHandle, bool)> test_after_canvas_advance =
      {};
};

struct CpuServiceBatchEvidence {
  std::size_t largest_prefill = 0;
  std::size_t largest_canvas = 0;
};

ServiceCapacityStructure
cpu_service_capacity_structure(const ModelPackage &model,
                               std::size_t physical_rows);

ProductionEngineConstruction
make_cpu_service_construction(CpuServiceConfig config,
                              std::shared_ptr<Tokenizer> tokenizer);

} // namespace vulformer::diffusion_gemma
