#pragma once

#include "../cpu_placement_option.hpp"
#include "../runtime_check_options.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#include <vulformer/vulformer.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace vulformer {

inline constexpr std::size_t kInferenceCliJsonlMaximumDiagnosticBytes = 256;
// This opt-in capture budget bounds evidence storage, never model admission.
inline constexpr std::size_t kInferenceCliDiagnosticDeviceIntervalCapacity =
    512 * 1024;

enum class InferenceCliExecutionPath { Auto, Production };
enum class InferenceCliSelectedRoute { Production, Rejected };

using InferenceCliCpuPlacement = application::CpuPlacementRange;

struct InferenceCliOptions {
  std::vector<std::string> checks;
  std::string model_path;
  std::string mtp_assistant_path;
  std::string mtp_device;
  std::uint64_t mtp_draft_tokens = 0;
  std::string tokenizer_path;
  std::string prompt;
  std::string logits_output;
  std::function<void(const vulformer_event_info &)> check_logits;

  bool needs_logit_events() const {
    return !logits_output.empty() || check_logits;
  }
  bool prefill_logits_only = false;
  // Zero means that no explicit -n completion limit was supplied.
  int max_tokens = 0;
  std::optional<std::uint64_t> total_token_budget;
  float temperature = 0.0f;
  bool temperature_was_set = false;
  std::optional<float> top_p;
  std::optional<int> top_k;
  std::optional<std::uint64_t> seed;
  bool dump = false;
  bool perplexity = false;
  bool trace_step = false;
  bool trace_anomaly = false;
  bool trace_config = false;
  bool diagnostic_timing = false;
  bool diagnostic_memory = false;
  // Apply the Web Chat default Vulkan heap ceiling for matched timing probes.
  bool diagnostic_web_vram_ceiling = false;
  std::size_t diagnostic_warmup_repetitions = 0;
  std::optional<std::size_t> diagnostic_device_interval_capacity;
  std::string diagnostic_device_intervals_output;
  bool diagnostic_cohort_start_alignment = false;
  bool diagnostic_stage_rendezvous = false;
  bool chat = false;
  bool thinking = true;
  bool no_bos = false;
  std::string execution_backend = "cpu";
  vulformer_activation_storage activation_storage =
      VULFORMER_ACTIVATION_STORAGE_DEFAULT;
  vulformer_computation_mode computation_mode =
      VULFORMER_COMPUTATION_MODE_PERFORMANCE;
  vulformer_cpu_gemm_input cpu_gemm_input = VULFORMER_CPU_GEMM_INPUT_AUTO;
  vulformer_kv_storage_mode kv_storage_mode = VULFORMER_KV_STORAGE_AUTO;
  vulformer_kv_placement kv_placement = VULFORMER_KV_PLACEMENT_CPU;
  std::uint64_t kv_gpu_pool_tokens = 0;
  std::uint64_t kv_cpu_threshold_tokens = 0;
  vulformer_experimental_features experimental_features = 0;
  vulformer_split_kv_experiment split_kv_experiment{};
  std::uint32_t maximum_prefill_requests = 0;
  std::uint32_t execution_slot_idle_seconds = 0;
  std::uint32_t gpu_placement_forecast_requests =
      VULFORMER_DEFAULT_GPU_PLACEMENT_FORECAST_REQUESTS;
  std::uint32_t kv_command_capacity_granularity_pages = 0;
  std::uint32_t kv_fixed_cpu_layer_prefix = 0;
  std::uint32_t kv_fixed_cpu_layer_begin = 0;
  std::uint32_t kv_fixed_cpu_layer_end = 0;
  std::uint32_t gemm_command_cache_entries = 0;
  std::uint32_t attention_command_cache_entries = 0;
  vulformer_prefill_experiment prefill_experiment{};
  vulformer_gpip_experiment gpip_experiment{};
  bool gpip_prefill_overlap = false;
  bool pipeline_experiment_explicit = false;
  std::optional<std::string> device_id;
  std::vector<InferenceCliCpuPlacement> cpu_placements;
  std::vector<application::GpuPlacementRange> gpu_placements;
  std::vector<std::string> gpu_devices;
  bool auto_balance_selected_gpus = false;
  std::optional<std::uint64_t> gpu_memory_limit_bytes;
  std::string resident_ffn_backend = "off";
  InferenceCliExecutionPath execution_path = InferenceCliExecutionPath::Auto;
  std::optional<std::size_t> requested_thread_count;
  std::size_t effective_thread_count = 1;
  std::optional<std::uint64_t> physical_execution_rows;
  std::uint64_t prefill_min_rows = 0;
  std::uint64_t prefill_max_rows = 0;
  std::optional<std::uint64_t> workspace_budget_bytes;
  std::optional<std::uint64_t> vulkan_layer_preparation_lane_count;
  std::optional<std::uint64_t> vulkan_finalization_lane_count;
  std::optional<std::uint64_t> vulkan_gemm_tuning_budget_ms;
  std::int64_t max_ram_mib = 0;
  std::uint64_t host_arena_bytes = 0;
  std::uint64_t kv_defrag_scratch_bytes = 0;
  std::uint32_t relocation_plan = VULFORMER_DEFAULT_KV_RELOCATION_PLAN;
  std::uint32_t relocation_amplification = 0;
  std::uint64_t mtp_attention_rows = 4;
  bool verbose = false;
  std::optional<std::string> vulkan_gemm_tuning_save_path;
  std::optional<std::string> vulkan_gemm_tuning_load_path;
  struct TestOnlyControl {
    bool cancel_after_start = false;
    bool fail_after_result_take = false;
  } test_only;
};

struct InferenceCliThreadResolution {
  bool explicitly_requested = false;
  std::size_t effective_thread_count = 1;
};

InferenceCliThreadResolution resolve_inference_cli_threads(
    std::optional<std::size_t> requested,
    const std::function<unsigned int()> &hardware_concurrency = [] {
      return std::thread::hardware_concurrency();
    });

struct InferenceCliRouteDecision {
  InferenceCliSelectedRoute route = InferenceCliSelectedRoute::Rejected;
  std::string reason;
};

// Carries model-source metadata and the public service's owner-reported byte
// counts without presenting them as a complete process-memory total.
struct InferenceCliMemorySnapshot {
  bool requested = false;
  bool model_source_available = false;
  std::uint64_t model_source_bytes = 0;
  bool service_snapshot_available = false;
  vulformer_service_info service{};
};

struct InferenceCliProductionResult {
  int exit_code = 1;
  InferenceCliRouteDecision decision;
  std::vector<std::int64_t> generated_tokens;
  std::string decoded_text;
  std::string model_id;
  std::string format;
  std::string architecture;
  std::string execution_backend;
  std::string effective_device_id;
  vulformer_request_state terminal_state = VULFORMER_REQUEST_PENDING;
  vulformer_finish_reason finish_reason = VULFORMER_FINISH_NONE;
  vulformer_status_t terminal_status{};
  vulformer_usage usage{};
  std::uint64_t effective_worker_count = 0;
  std::uint64_t effective_physical_batch_token_limit = 0;
  vulformer_experimental_features effective_experimental_features = 0;
  vulformer_prefill_experiment effective_prefill_experiment{};
  std::uint64_t effective_execution_workspace_bytes = 0;
  std::uint64_t effective_vulkan_layer_preparation_lane_count = 0;
  std::uint64_t effective_vulkan_finalization_lane_count = 0;
  vulformer_activation_storage effective_activation_storage =
      VULFORMER_ACTIVATION_STORAGE_FLOAT32;
  vulformer_computation_mode effective_computation_mode =
      VULFORMER_COMPUTATION_MODE_PERFORMANCE;
  std::uint64_t model_context_limit = 0;
  std::uint64_t effective_max_new_tokens = 0;
  std::uint64_t effective_max_total_tokens = 0;
  std::size_t text_event_count = 0;
  std::size_t terminal_event_count = 0;
  std::string error;
  InferenceCliMemorySnapshot memory;
};

struct InferenceCliJsonlRequest {
  std::string id;
  std::optional<std::string> text;
  std::vector<std::int64_t> tokens;
  std::size_t max_tokens = 0;
  std::optional<std::uint64_t> total_token_budget;
  std::vector<std::int64_t> teacher_tokens;
  std::optional<float> temperature;
  std::optional<float> top_p;
  std::optional<int> top_k;
  std::optional<std::uint64_t> seed;
};

enum class InferenceCliJsonlTerminalStatus { Completed, Failed, Cancelled };

struct InferenceCliJsonlRecord {
  std::string id;
  InferenceCliJsonlTerminalStatus status =
      InferenceCliJsonlTerminalStatus::Failed;
  std::vector<std::int64_t> generated_tokens;
  std::string text;
  vulformer_finish_reason finish_reason = VULFORMER_FINISH_NONE;
  vulformer_usage usage{};
  std::uint64_t completion_latency_nanoseconds = 0;
  std::string diagnostic;
};

struct InferenceCliJsonlResult {
  int exit_code = 1;
  InferenceCliRouteDecision decision;
  std::vector<InferenceCliJsonlRecord> records;
  std::string model_id;
  std::string format;
  std::string architecture;
  std::string execution_backend;
  std::string effective_device_id;
  std::string error;
  InferenceCliMemorySnapshot memory;
  bool service_constructed = false;
  std::uint64_t effective_worker_count = 0;
  std::uint64_t effective_physical_batch_token_limit = 0;
  vulformer_experimental_features effective_experimental_features = 0;
  vulformer_prefill_experiment effective_prefill_experiment{};
  std::uint64_t effective_execution_workspace_bytes = 0;
  std::uint64_t effective_vulkan_layer_preparation_lane_count = 0;
  std::uint64_t effective_vulkan_finalization_lane_count = 0;
  vulformer_activation_storage effective_activation_storage =
      VULFORMER_ACTIVATION_STORAGE_FLOAT32;
  vulformer_computation_mode effective_computation_mode =
      VULFORMER_COMPUTATION_MODE_PERFORMANCE;
  std::size_t submitted_requests = 0;
  std::size_t started_requests = 0;
  std::size_t waited_requests = 0;
  bool service_drained = false;
  bool diagnostic_available = false;
  bool diagnostic_cohort_start_alignment = false;
  bool diagnostic_stage_rendezvous = false;
  std::size_t diagnostic_cohort_size = 0;
  std::size_t diagnostic_warmup_repetitions_completed = 0;
  std::uint64_t diagnostic_startup_nanoseconds = 0;
  std::uint64_t diagnostic_warmup_nanoseconds = 0;
  std::uint64_t diagnostic_window_nanoseconds = 0;
  std::uint64_t diagnostic_collection_nanoseconds = 0;
  std::uint64_t diagnostic_teardown_nanoseconds = 0;
  ExecutionDiagnosticTimingSnapshot diagnostic_timing_snapshot{};
  ExecutionDiagnosticObservationSnapshot diagnostic_observation_snapshot{};
  std::vector<ExecutionDiagnosticDeviceInterval> diagnostic_device_intervals;
};

std::vector<InferenceCliJsonlRequest>
parse_inference_cli_jsonl(const std::string &path,
                          std::size_t inherited_max_tokens);
InferenceCliJsonlResult run_production_inference_cli_jsonl(
    const InferenceCliOptions &options,
    std::vector<InferenceCliJsonlRequest> requests);
const char *inference_cli_jsonl_status_name(
    InferenceCliJsonlTerminalStatus status) noexcept;

InferenceCliRouteDecision
select_inference_cli_route(const InferenceCliOptions &options);
InferenceCliProductionResult run_production_inference_cli(
    const InferenceCliOptions &options,
    const std::function<void(std::string_view)> &text_sink = {});
const char *inference_cli_route_name(InferenceCliSelectedRoute route) noexcept;

} // namespace vulformer
