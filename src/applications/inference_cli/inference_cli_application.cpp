#include "inference_cli_application.hpp"
#include "../ram_admission.hpp"
#include "../experiment_options.hpp"
#include "../selected_model_placement.hpp"

#include "core/checked/checked.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "scheduler/serving_scheduler_core.hpp"
#include "native_model_service_internal.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/vulkan_provider/single_gpu_paged_attention.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "execution/vulkan_provider/vulkan_model_capacity.hpp"
#include "vulkan_runtime.hpp"
#endif

#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <span>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

namespace vulformer {
namespace {

constexpr std::uint64_t kInfiniteWait =
    std::numeric_limits<std::uint64_t>::max();
constexpr std::string_view kCliUserRole = "user";

vulformer_string_view view(std::string_view value) noexcept {
  return {value.data(), value.size()};
}

std::string copy(vulformer_string_view value) {
  if (!value.data)
    return {};
  return {value.data, value.size};
}

std::string bounded_diagnostic(std::string value) {
  if (value.size() > kInferenceCliJsonlMaximumDiagnosticBytes)
    value.resize(kInferenceCliJsonlMaximumDiagnosticBytes);
  return value;
}

// Reads only filesystem metadata to report the physical model containers; it
// never traverses model payload bytes or manufactures a model identity.
InferenceCliMemorySnapshot
inspect_model_source_memory(const InferenceCliOptions &options) noexcept {
  InferenceCliMemorySnapshot result;
  result.requested = options.diagnostic_memory;
  if (!result.requested)
    return result;
  try {
    const std::filesystem::path path(options.model_path);
    std::uint64_t bytes = 0;
    if (std::filesystem::is_regular_file(path)) {
      bytes = std::filesystem::file_size(path);
    } else if (std::filesystem::is_directory(path)) {
      bool found_weight_file = false;
      for (const auto &entry : std::filesystem::recursive_directory_iterator(
               path,
               std::filesystem::directory_options::skip_permission_denied)) {
        if (!entry.is_regular_file())
          continue;
        const auto extension = entry.path().extension();
        if (extension != ".safetensors" && extension != ".gguf")
          continue;
        const auto size = entry.file_size();
        const auto sum = checked::try_add(bytes, size);
        if (!sum)
          return result;
        bytes = sum.value();
        found_weight_file = true;
      }
      if (!found_weight_file)
        return result;
    } else {
      return result;
    }
    result.model_source_available = true;
    result.model_source_bytes = bytes;
  } catch (...) {
  }
  return result;
}

std::string status_diagnostic(const char *operation,
                              vulformer_status_t status) {
  std::string result(operation);
  result += " failed with status ";
  result += std::to_string(status.code);
  if (status.reason[0] != '\0') {
    result += ": ";
    result += status.reason;
  }
  return bounded_diagnostic(std::move(result));
}

void require_ok(const char *operation, vulformer_status_t status) {
  if (!vulformer_status_is_ok(status))
    throw std::runtime_error(status_diagnostic(operation, status));
}

// Check-enabled hosts observe long waits through the existing read-only native
// diagnostics. This is a reporting interval, never an inference deadline or a
// worker-side wait; ordinary CLI execution retains its infinite consumer wait.
template <class Wait>
void wait_for_request(const char *phase, vulformer_request *request,
                      const InferenceCliOptions &options, Wait &&wait) {
  constexpr std::uint64_t kCheckWaitReportIntervalMilliseconds = 15'000;
  const bool report = !options.checks.empty();
  for (;;) {
    const auto status = wait(report ? kCheckWaitReportIntervalMilliseconds
                                    : kInfiniteWait);
    if (report && status.code == VULFORMER_STATUS_TIMEOUT) {
      const auto detail = native_model_service_request_diagnostics(request);
      std::fprintf(stderr, "CHECK_WAIT phase=%s %s\n", phase, detail.c_str());
      continue;
    }
    require_ok(phase, status);
    return;
  }
}

template <class Structure> void init_output(Structure &value) noexcept {
  value = {};
  value.struct_size = sizeof(value);
  value.api_version = VULFORMER_API_VERSION;
}

struct EventHandleDeleter {
  void operator()(vulformer_event *event) const noexcept {
    vulformer_event_free(event);
  }
};

struct ResultHandleDeleter {
  void operator()(vulformer_result *result) const noexcept {
    vulformer_result_free(result);
  }
};

using EventHandle = std::unique_ptr<vulformer_event, EventHandleDeleter>;
using ResultHandle = std::unique_ptr<vulformer_result, ResultHandleDeleter>;

std::string invalid_option(const InferenceCliOptions &options) {
  if (options.model_path.empty())
    return "model path is required";
  if (options.max_tokens < 0)
    return "maximum new token count must be nonnegative";
  if (options.max_tokens > 0 && options.total_token_budget)
    return "-n and --max-tokens are mutually exclusive";
  if (options.total_token_budget && *options.total_token_budget == 0)
    return "maximum total token budget must be positive";
  if (!std::isfinite(options.temperature) || options.temperature < 0.0f)
    return "temperature must be finite and nonnegative";
  if (options.top_p && (!std::isfinite(*options.top_p) ||
                        *options.top_p <= 0.0f || *options.top_p > 1.0f))
    return "top-p must be finite and in (0, 1]";
  if (options.top_k && *options.top_k < 0)
    return "top-k must be nonnegative";
  if (options.execution_backend != "cpu" &&
      options.execution_backend != "vulkan")
    return "invalid execution backend";
  if ((!options.cpu_placements.empty() || !options.gpu_placements.empty() ||
       !options.gpu_devices.empty() || options.gpu_memory_limit_bytes) &&
      options.execution_backend != "vulkan")
    return "fixed CPU/GPU placement requires Vulkan execution";
  if (options.gpu_memory_limit_bytes && !*options.gpu_memory_limit_bytes)
    return "GPU memory limit must be positive";
  for (const auto &placement : options.cpu_placements)
    if (placement.layer_begin >= placement.layer_end ||
        (placement.kind != VULFORMER_PLACEMENT_LAYER_RANGE &&
         placement.kind != VULFORMER_PLACEMENT_EXPERT_RANGE) ||
        (placement.kind == VULFORMER_PLACEMENT_EXPERT_RANGE &&
         placement.expert_begin >= placement.expert_end))
      return "invalid CPU placement range";
  for (const auto &peer : options.gpu_devices)
    if (!application::is_vulkan_selector(peer))
      return "peer GPU requires a Vulkan selector";
  for (const auto &placement : options.gpu_placements)
    if (placement.range.layer_begin >= placement.range.layer_end ||
        (placement.range.kind != VULFORMER_PLACEMENT_LAYER_RANGE &&
         placement.range.kind != VULFORMER_PLACEMENT_EXPERT_RANGE) ||
        (placement.range.kind == VULFORMER_PLACEMENT_EXPERT_RANGE &&
         placement.range.expert_begin >= placement.range.expert_end))
      return "invalid GPU placement range";
  switch (options.activation_storage) {
  case VULFORMER_ACTIVATION_STORAGE_DEFAULT:
  case VULFORMER_ACTIVATION_STORAGE_FLOAT32:
  case VULFORMER_ACTIVATION_STORAGE_FLOAT16:
  case VULFORMER_ACTIVATION_STORAGE_BFLOAT16:
    break;
  default:
    return "invalid activation storage mode";
  }
  switch (options.computation_mode) {
  case VULFORMER_COMPUTATION_MODE_PERFORMANCE:
  case VULFORMER_COMPUTATION_MODE_CORRECTNESS:
    break;
  default:
    return "invalid computation mode";
  }
  if (options.cpu_gemm_input != VULFORMER_CPU_GEMM_INPUT_AUTO &&
      options.cpu_gemm_input != VULFORMER_CPU_GEMM_INPUT_FLOATING)
    return "invalid CPU GEMM input selection";
  if (options.kv_storage_mode != VULFORMER_KV_STORAGE_AUTO &&
      options.kv_storage_mode != VULFORMER_KV_STORAGE_F32 &&
      options.kv_storage_mode != VULFORMER_KV_STORAGE_Q8_32_F32 &&
      options.kv_storage_mode != VULFORMER_KV_STORAGE_Q10_32_F32 &&
      options.kv_storage_mode != VULFORMER_KV_STORAGE_Q4_16_F16)
    return "invalid KV storage selection";
  if (options.device_id) {
    if (options.device_id->empty())
      return "device identifier must not be empty";
    if (options.execution_backend == "cpu" && *options.device_id != "cpu")
      return "CPU execution requires the cpu device";
    if (options.execution_backend == "vulkan" &&
        !application::is_vulkan_selector(*options.device_id))
      return "Vulkan execution requires an explicit dvulkan:N, ivulkan:N "
             "or ovulkan:N device";
  }
  if (options.resident_ffn_backend != "off" &&
      options.resident_ffn_backend != "vulkan")
    return "invalid resident FFN backend";
  constexpr vulformer_experimental_features known_experiments =
      VULFORMER_EXPERIMENTAL_GPU_FUSED_ATTENTION |
      VULFORMER_EXPERIMENTAL_GPU_FLOAT32_PROJECTIONS |
      VULFORMER_EXPERIMENTAL_GPU_INT8_PROJECTIONS |
      VULFORMER_EXPERIMENTAL_GPU_FLOAT16_PROJECTIONS |
      VULFORMER_EXPERIMENTAL_KV_DEMOTION_SINGLE_BUFFER |
      VULFORMER_EXPERIMENTAL_PREFILL_EXTRA_COHORT_BUDGET |
      VULFORMER_EXPERIMENTAL_DEFER_NEW_STARTS_WITH_CPU_KV |
      VULFORMER_EXPERIMENTAL_DISABLE_WAVEFRONT_AHEAD_INPUT |
      VULFORMER_EXPERIMENTAL_SERIAL_PREFILL_INPUT_CONVERSION |
      VULFORMER_EXPERIMENTAL_SERIAL_TILED_PREFILL_INPUT_CONVERSION |
      VULFORMER_EXPERIMENTAL_DISABLE_KV_RELOCATION |
      VULFORMER_EXPERIMENTAL_DISABLE_ANV_KV_COPY_WORKAROUND |
      VULFORMER_EXPERIMENTAL_SEPARATE_CPU_KV_COHORTS |
      VULFORMER_EXPERIMENTAL_SPREAD_DECODE_ONLY_COHORTS;
  if ((options.experimental_features & ~known_experiments) != 0)
    return "invalid experimental feature";
  if (options.prefill_experiment.selection > 2 ||
      options.prefill_experiment.row_batch > 1 ||
      options.prefill_experiment.compiled_reader > 1)
    return "invalid prefill experiment selection";
  if (options.prefill_experiment.compiled_reader &&
      options.prefill_experiment.selection != 2)
    return "compiled prefill reader requires owned prefill route";
  if (options.gpip_experiment.core_banks > 2 ||
      options.gpip_experiment.multi_member_layer_composition > 1 ||
      (options.gpip_experiment.multi_member_layer_composition &&
       options.gpip_experiment.core_banks != 2))
    return "invalid GPIP experiment selection";
  if (options.effective_thread_count == 0)
    return "effective CPU thread count must be positive";
  if (options.requested_thread_count &&
      (*options.requested_thread_count == 0 ||
       *options.requested_thread_count != options.effective_thread_count))
    return "invalid explicit CPU thread count";
  if (options.physical_execution_rows && !*options.physical_execution_rows)
    return "physical execution row count must be positive";
  if (options.workspace_budget_bytes && *options.workspace_budget_bytes == 0)
    return "execution workspace byte budget must be positive";
  return {};
}

std::string unsupported_option(const InferenceCliOptions &options) {
  if (options.dump)
    return "dump output is not supported by production execution";
  if (options.perplexity)
    return "perplexity output is not supported by production execution";
  if (options.trace_step || options.trace_anomaly)
    return "step/anomaly tracing is not supported by production execution";
  if (options.resident_ffn_backend == "vulkan")
    return "resident Vulkan FFN is not supported by production execution";
  if (!options.tokenizer_path.empty())
    return "tokenizer override is not supported by production execution";
  if (options.no_bos)
    return "--no-bos is not supported by production execution";
  return {};
}

struct PublicSession {
  vulformer_model *model = nullptr;
  vulformer_service *service = nullptr;
  std::vector<vulformer_request *> requests;

  PublicSession() = default;
  PublicSession(const PublicSession &) = delete;
  PublicSession &operator=(const PublicSession &) = delete;
  PublicSession(PublicSession &&other) noexcept
      : model(std::exchange(other.model, nullptr)),
        service(std::exchange(other.service, nullptr)),
        requests(std::move(other.requests)) {
    other.requests.clear();
  }
  PublicSession &operator=(PublicSession &&) = delete;

  ~PublicSession() { cleanup(); }

  void cleanup_request(vulformer_request *request) noexcept {
    if (!request)
      return;
    (void)vulformer_request_cancel(request);
    (void)vulformer_request_wait(request, kInfiniteWait);
    for (;;) {
      vulformer_event *event = nullptr;
      const auto next = vulformer_request_next_event(request, 0, &event);
      if (next.code != VULFORMER_STATUS_OK)
        break;
      vulformer_event_free(event);
    }
    vulformer_result *result = nullptr;
    if (vulformer_request_take_result(request, &result).code ==
        VULFORMER_STATUS_OK)
      vulformer_result_free(result);
    vulformer_request_free(request);
  }

  void cleanup() noexcept {
    for (auto *request : requests)
      cleanup_request(request);
    requests.clear();
    if (service) {
      (void)vulformer_service_close(service);
      if (vulformer_service_close(service).code == VULFORMER_STATUS_OK)
        (void)vulformer_service_free(service);
      service = nullptr;
    }
    if (model) {
      vulformer_model_free(model);
      model = nullptr;
    }
  }
};

struct OpenedSession {
#ifdef VULFORMER_ENABLE_VULKAN
  // Keep the configured runtimes alive through service teardown, as Web Chat
  // does.
  std::vector<std::shared_ptr<VulkanRuntime>> capped_runtimes;
#endif
  PublicSession owner;
  vulformer_model_info model_info{};
  vulformer_service_params effective_params{};
  std::string effective_device_id;
  bool local_multi_gpu = false;
};

OpenedSession open_session(
    const InferenceCliOptions &options,
    std::span<const InferenceCliJsonlRequest> batch = {}) {
  // Set process diagnostics before constructing any service workers. Both
  // single-request and JSONL callers, including the CLI test adapter, enter here.
  ServingSchedulerCore::set_cohort_plan_checks_enabled(
      application::runtime_check_enabled(options.checks, "cohort-plan"));
#ifdef VULFORMER_ENABLE_VULKAN
  VulkanModelCapacity::set_checks_enabled(
      application::runtime_check_enabled(options.checks, "capacity-plan"));
  set_attention_workspace_checks_enabled(
      application::runtime_check_enabled(options.checks, "attention-workspace"));
  set_kv_placement_checks_enabled(
      application::runtime_check_enabled(options.checks, "kv-placement"));
#endif
  OpenedSession opened;
  vulformer_model_load_options load_options{};
  vulformer_model_load_options_init(&load_options);
  load_options.mtp_assistant_path = view(options.mtp_assistant_path);
  load_options.mtp_draft_tokens = options.mtp_draft_tokens;
  load_options.mtp_device_id = view(options.mtp_device);
  std::optional<application::SelectedModelPlacement> selection;
  std::vector<std::string_view> peer_views;
  peer_views.reserve(options.gpu_devices.size());
  for (const auto &peer : options.gpu_devices)
    peer_views.push_back(peer);
  const auto device_id = options.device_id.value_or(
      options.execution_backend == "vulkan" ? "dvulkan:0" : "cpu");
  if (options.device_id || options.execution_backend == "vulkan") {
    selection.emplace(device_id, options.gpu_memory_limit_bytes.value_or(0),
                      options.cpu_placements, options.gpu_placements,
                      peer_views, options.auto_balance_selected_gpus);
    selection->apply(load_options);
  }
  require_ok("model load",
             vulformer_model_load(view(options.model_path), &load_options,
                                  &opened.owner.model));
  if (!opened.owner.model)
    throw std::runtime_error("model load succeeded without a model handle");

  vulformer_model_load_options effective_load{};
  effective_load.struct_size = sizeof(effective_load);
  effective_load.api_version = VULFORMER_API_VERSION;
  require_ok("effective model load options",
             vulformer_model_get_effective_load_options(opened.owner.model,
                                                        &effective_load));
  if (effective_load.device_count !=
          std::max<std::size_t>(1, load_options.device_count) ||
      !effective_load.devices)
    throw std::runtime_error("model load did not preserve execution devices");
  if (options.gpu_memory_limit_bytes &&
      effective_load.devices[0].memory_limit_bytes !=
          *options.gpu_memory_limit_bytes)
    throw std::runtime_error(
        "model load did not preserve the GPU memory limit");
  if (effective_load.placement_rule_count !=
          load_options.placement_rule_count ||
      (load_options.placement_rule_count && !effective_load.placement_rules))
    throw std::runtime_error("model load did not preserve placement rules");
  for (std::size_t index = 0; index < load_options.placement_rule_count;
       ++index) {
    const auto &expected = load_options.placement_rules[index];
    const auto &actual = effective_load.placement_rules[index];
    if (actual.target_kind != expected.target_kind ||
        actual.layer_begin != expected.layer_begin ||
        actual.layer_end != expected.layer_end ||
        actual.expert_begin != expected.expert_begin ||
        actual.expert_end != expected.expert_end ||
        actual.device_selection_index != expected.device_selection_index)
      throw std::runtime_error("model load changed a placement rule");
  }
  if (effective_load.auto_balance_selected_gpus !=
      load_options.auto_balance_selected_gpus)
    throw std::runtime_error("model load changed automatic GPU selection");
#ifdef VULFORMER_ENABLE_VULKAN
  if (options.diagnostic_web_vram_ceiling) {
    for (std::size_t device = 0; device < effective_load.device_count;
         ++device) {
      const auto id =
          std::string_view(effective_load.devices[device].device_id.data,
                           effective_load.devices[device].device_id.size);
      if (!id.starts_with("vulkan:"))
        continue;
      int index = -1;
      const auto first = id.data() + sizeof("vulkan:") - 1;
      const auto parsed = std::from_chars(first, id.data() + id.size(), index);
      if (parsed.ec != std::errc{} || parsed.ptr != id.data() + id.size() ||
          index < 0)
        throw std::invalid_argument("invalid selected Vulkan device");
      auto runtime = get_vulkan_runtime_for_place(Place::local_gpu(index));
      runtime->defer_default_selected_heap_submission_headroom();
      opened.capped_runtimes.push_back(std::move(runtime));
    }
  }
#endif
  opened.local_multi_gpu =
      std::count_if(effective_load.devices,
                    effective_load.devices + effective_load.device_count,
                    [](const auto &device) {
                      const std::string_view name(device.device_id.data,
                                                  device.device_id.size);
                      return name.starts_with("vulkan:");
                    }) >= 2;
  const auto effective_device = effective_load.devices[0].device_id;
  opened.effective_device_id.assign(effective_device.data,
                                    effective_device.size);
  // Emit the resolved public id and physical name before service creation so
  // both successful runs and capability rejections retain unambiguous device
  // provenance. In particular, a dvulkan selector must never be inferred from
  // ambient ICD enumeration after the fact.
  std::size_t available_devices = 0;
  require_ok("device inventory", vulformer_device_count(&available_devices));
  for (std::size_t selected_index = 0;
       selected_index < effective_load.device_count; ++selected_index) {
    const auto selected_id = effective_load.devices[selected_index].device_id;
    const std::string_view selected_name(selected_id.data, selected_id.size);
    bool reported_device = false;
    for (std::size_t index = 0; index < available_devices; ++index) {
      vulformer_device_info info{};
      info.struct_size = sizeof(info);
      info.api_version = VULFORMER_API_VERSION;
      require_ok("device information", vulformer_device_get_info(index, &info));
      const std::string_view id(info.device_id.data, info.device_id.size);
      if (id != selected_name)
        continue;
      if (selected_index == 0)
        std::fprintf(stderr, "selected execution device: id=%.*s name=%.*s\n",
                     static_cast<int>(info.device_id.size), info.device_id.data,
                     static_cast<int>(info.name.size), info.name.data);
      else
        std::fprintf(stderr,
                     "selected execution peer: index=%zu id=%.*s name=%.*s\n",
                     selected_index, static_cast<int>(info.device_id.size),
                     info.device_id.data, static_cast<int>(info.name.size),
                     info.name.data);
      reported_device = true;
      break;
    }
    if (!reported_device)
      throw std::runtime_error(
          "effective execution device is absent from the device inventory");
  }

  init_output(opened.model_info);
  require_ok("model information",
             vulformer_model_get_info(opened.owner.model, &opened.model_info));
  if (!opened.model_info.loaded || !opened.model_info.ready)
    throw std::runtime_error("loaded model is not ready");

  vulformer_service_params params{};
  vulformer_service_params_init(&params);
  params.worker_count = options.effective_thread_count;
  // Worker parallelism does not imply additional live requests.  Sizing the
  // paged-KV owner from the worker count multiplies model-derived KV geometry
  // even for the single-request interactive path.
  const auto request_capacity = std::max<std::size_t>(1, batch.size());
  const auto rows = application::resolve_physical_rows(
      options.physical_execution_rows.value_or(0), options.prefill_min_rows,
      options.prefill_max_rows);
  params.active_request_capacity = request_capacity;
  params.pending_admission_capacity = request_capacity;
  params.ready_work_capacity = request_capacity;
  params.physical_batch_member_limit = std::min<std::uint64_t>(
      request_capacity, rows.physical);
  params.retained_result_capacity = request_capacity;
  params.stream_event_capacity_per_request = batch.empty() ? 8 : 1;
  params.maximum_message_count = options.chat ? 1 : 0;
  // Native byte admission covers copied text and identifiers. Token arrays
  // use the model's token capacity independently of their JSON representation.
  const auto prompt_bytes = checked::try_add(
      options.prompt.size(), options.chat ? kCliUserRole.size() : 0);
  if (!prompt_bytes)
    throw std::overflow_error("CLI prompt size is not representable");
  params.maximum_input_bytes = std::max<std::uint64_t>(1, prompt_bytes.value());
  params.maximum_client_request_id_bytes = 1;
  params.maximum_model_id_bytes =
      std::max<std::uint64_t>(1, opened.model_info.model_id.size);
  for (const auto &request : batch) {
    if (request.text)
      params.maximum_input_bytes = std::max<std::uint64_t>(
          params.maximum_input_bytes, request.text->size());
    params.maximum_client_request_id_bytes = std::max<std::uint64_t>(
        params.maximum_client_request_id_bytes, request.id.size());
  }
  params.maximum_prompt_tokens = opened.model_info.context_limit;
  params.maximum_completion_tokens = opened.model_info.context_limit;
  params.physical_batch_token_limit = rows.physical;
  params.physical_prefill_minimum_rows = rows.prefill_minimum;
  params.physical_prefill_maximum_rows = rows.prefill_maximum;
  params.workspace_limit_bytes = options.workspace_budget_bytes.value_or(0);
  params.vulkan_layer_preparation_lane_count =
      options.vulkan_layer_preparation_lane_count.value_or(0);
  params.vulkan_finalization_lane_count =
      options.vulkan_finalization_lane_count.value_or(0);
  params.vulkan_gemm_tuning_budget_ms =
      options.vulkan_gemm_tuning_budget_ms.value_or(0);
  params.vulkan_host_arena_bytes = options.host_arena_bytes;
  params.vulkan_kv_defrag_scratch_bytes = options.kv_defrag_scratch_bytes;
  params.relocation_plan = options.relocation_plan;
  params.relocation_amplification = options.relocation_amplification;
  params.mtp_attention_rows = options.mtp_attention_rows;
  params.vulkan_gemm_tuning_verbose = options.verbose ? 1u : 0u;
  params.vulkan_gemm_tuning_save_path =
      options.vulkan_gemm_tuning_save_path
          ? options.vulkan_gemm_tuning_save_path->c_str()
          : nullptr;
  params.vulkan_gemm_tuning_load_path =
      options.vulkan_gemm_tuning_load_path
          ? options.vulkan_gemm_tuning_load_path->c_str()
          : nullptr;
  params.activation_storage = options.activation_storage;
  params.computation_mode = options.computation_mode;
  params.cpu_gemm_input = options.cpu_gemm_input;
  params.kv_storage_mode = options.kv_storage_mode;
  params.kv_placement = options.kv_placement;
  params.kv_gpu_pool_tokens = options.kv_gpu_pool_tokens;
  params.kv_cpu_threshold_tokens = options.kv_cpu_threshold_tokens;
  params.experimental_features = options.experimental_features;
  if (options.gpip_experiment.core_banks == 2)
    params.experimental_features |= VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS;
  if (options.gpip_experiment.multi_member_layer_composition)
    params.experimental_features |=
        VULFORMER_EXPERIMENTAL_GPIP_LAYER_COMPOSITION;
  if (options.gpip_prefill_overlap)
    params.experimental_features |= VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP;
  params.split_kv_experiment = options.split_kv_experiment;
  params.maximum_prefill_requests = options.maximum_prefill_requests;
  params.gpu_placement_forecast_requests = options.gpu_placement_forecast_requests;
  params.execution_slot_idle_seconds = options.execution_slot_idle_seconds;
  params.kv_command_capacity_granularity_pages =
      options.kv_command_capacity_granularity_pages;
  params.kv_fixed_cpu_layer_prefix = options.kv_fixed_cpu_layer_prefix;
  params.kv_fixed_cpu_layer_begin = options.kv_fixed_cpu_layer_begin;
  params.kv_fixed_cpu_layer_end = options.kv_fixed_cpu_layer_end;
  params.gemm_command_cache_entries = options.gemm_command_cache_entries;
  params.attention_command_cache_entries = options.attention_command_cache_entries;
  params.prefill_experiment = options.prefill_experiment;
  const auto selected_gpu_count = std::count_if(
      effective_load.devices,
      effective_load.devices + effective_load.device_count,
      [](const auto &device) {
        return std::string_view(device.device_id.data, device.device_id.size)
            .starts_with("vulkan:");
      });
  if (application::default_gpip_eligible(
          selected_gpu_count, options.pipeline_experiment_explicit, params))
    application::apply_default_gpip(params);
  if (options.trace_config)
    std::fprintf(stderr, "CLI execution phase: creating service (rows=%llu)\n",
                 static_cast<unsigned long long>(params.physical_batch_token_limit));
  require_ok("service creation",
             vulformer_service_create(opened.owner.model, &params,
                                      &opened.owner.service));
  if (!opened.owner.service)
    throw std::runtime_error("service creation succeeded without a handle");

  init_output(opened.effective_params);
  require_ok("effective service parameters",
             vulformer_service_get_effective_params(opened.owner.service,
                                                    &opened.effective_params));
  if (opened.effective_params.worker_count != options.effective_thread_count)
    throw std::runtime_error("service worker count was not applied");
  if (opened.effective_params.experimental_features !=
      params.experimental_features)
    throw std::runtime_error("experimental features were not applied");
  if (opened.effective_params.maximum_message_count !=
      static_cast<std::uint64_t>(options.chat))
    throw std::runtime_error("service CHAT capacity was not applied");
  if ((options.activation_storage != VULFORMER_ACTIVATION_STORAGE_DEFAULT &&
       opened.effective_params.activation_storage !=
           options.activation_storage) ||
      opened.effective_params.computation_mode != options.computation_mode ||
      opened.effective_params.cpu_gemm_input != options.cpu_gemm_input)
    throw std::runtime_error("service numeric policy was not applied");
  if (options.kv_storage_mode != VULFORMER_KV_STORAGE_AUTO &&
      opened.effective_params.kv_storage_mode != options.kv_storage_mode)
    throw std::runtime_error("service KV storage selection was not applied");

  vulformer_service_info service_info{};
  init_output(service_info);
  require_ok("service information",
             vulformer_service_get_info(opened.owner.service, &service_info));
  if (service_info.lifecycle != VULFORMER_SERVICE_RUNNING ||
      !service_info.admission_enabled || !service_info.ready)
    throw std::runtime_error("created service is not ready");
  if (options.trace_config)
    std::fputs("CLI execution phase: service ready\n", stderr);
  if (!options.cpu_placements.empty() || !options.gpu_placements.empty() ||
      !options.gpu_devices.empty()) {
    const bool weight_offload = options.kv_placement == VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD;
    std::fprintf(
        stderr,
        "%s weight placement: default=%s gpu_memory_limit_bytes=%llu "
        "gpu_resident_bytes=%llu",
        weight_offload ? "initial" : "fixed", opened.effective_device_id.c_str(),
        static_cast<unsigned long long>(
            effective_load.devices[0].memory_limit_bytes),
        static_cast<unsigned long long>(service_info.device_weight_bytes));
    for (const auto &placement : options.cpu_placements) {
      if (placement.kind == VULFORMER_PLACEMENT_EXPERT_RANGE)
        std::fprintf(stderr, " cpu_experts=%llu:%llu:%llu",
                     static_cast<unsigned long long>(placement.layer_begin),
                     static_cast<unsigned long long>(placement.expert_begin),
                     static_cast<unsigned long long>(placement.expert_end));
      else
        std::fprintf(stderr, " cpu_layers=%llu:%llu",
                     static_cast<unsigned long long>(placement.layer_begin),
                     static_cast<unsigned long long>(placement.layer_end));
    }
    for (const auto &placement : options.gpu_placements)
      if (placement.range.kind == VULFORMER_PLACEMENT_EXPERT_RANGE)
        std::fprintf(
            stderr, " gpu_experts=%llu:%llu:%llu@%s",
            static_cast<unsigned long long>(placement.range.layer_begin),
            static_cast<unsigned long long>(placement.range.expert_begin),
            static_cast<unsigned long long>(placement.range.expert_end),
            placement.device_id.c_str());
      else
        std::fprintf(
            stderr, " gpu_layers=%llu:%llu@%s",
            static_cast<unsigned long long>(placement.range.layer_begin),
            static_cast<unsigned long long>(placement.range.layer_end),
            placement.device_id.c_str());
    std::fputc('\n', stderr);
    // The public per-layer placement enumerator belongs to the older
    // single-GPU selected backend. Local multi-GPU and weight-offload plans
    // have already been checked against the effective native load options.
    if (opened.local_multi_gpu || weight_offload || options.cpu_placements.empty())
      return opened;
    std::size_t placement_count = 0;
    require_ok("fixed weight placement count",
               vulformer_service_get_fixed_weight_placements(
                   opened.owner.service, nullptr, 0, &placement_count));
    if (!placement_count)
      throw std::runtime_error("fixed weight placement has no layers");
    std::vector<vulformer_weight_placement_entry> placements(placement_count);
    for (auto &placement : placements)
      vulformer_weight_placement_entry_init(&placement);
    std::size_t populated = 0;
    require_ok("fixed weight placements",
               vulformer_service_get_fixed_weight_placements(
                   opened.owner.service, placements.data(), placements.size(),
                   &populated));
    if (populated != placements.size())
      throw std::runtime_error("fixed weight placement count changed");
    for (const auto &placement : placements) {
      const char *place = placement.place == VULFORMER_WEIGHT_PLACE_CPU ? "cpu"
                          : placement.place == VULFORMER_WEIGHT_PLACE_GPU
                              ? "gpu"
                              : nullptr;
      if (!place)
        throw std::runtime_error(
            "fixed weight placement has an unknown device");
      if (placement.kind == VULFORMER_WEIGHT_PLACEMENT_EXPERT)
        std::fprintf(stderr,
                     "fixed weight expert: layer=%llu expert=%llu place=%s\n",
                     static_cast<unsigned long long>(placement.layer),
                     static_cast<unsigned long long>(placement.expert), place);
      else if (placement.kind == VULFORMER_WEIGHT_PLACEMENT_LAYER)
        std::fprintf(stderr, "fixed weight layer: layer=%llu place=%s\n",
                     static_cast<unsigned long long>(placement.layer), place);
      else
        throw std::runtime_error("fixed weight placement has an unknown kind");
    }
  }
  return opened;
}

// Report actual public counters after serving, outside the measured window.
// A partial/unavailable diagnostic must not turn successful inference into
// failure. Replay hits and unified-LRU lookups remain separate quantities.
void trace_service_execution_snapshot(const OpenedSession &opened) {
  vulformer_service_info info{};
  init_output(info);
  auto status = vulformer_service_get_info(opened.owner.service, &info);
  if (status.code != VULFORMER_STATUS_OK) {
    execution_diagnostic_trace(stderr,
        "diagnostic_service_state available=0 status=%d\n", status.code);
    return;
  }
  execution_diagnostic_trace(stderr,
      "diagnostic_service_state available=1 prefill_tokens=%llu generated_tokens=%llu "
      "kv_residency_available=%u cpu_kv_layers=%llu gpu_kv_layers=%llu "
      "demotion_bytes=%llu promotion_bytes=%llu program_counters_available=%u "
      "program_builds=%llu program_hits=%llu program_invalidations=%llu "
      "device_peak_available=%u device_peak_bytes=%llu\n",
      static_cast<unsigned long long>(info.prefill_tokens),
      static_cast<unsigned long long>(info.generated_tokens),
      info.kv_residency_available,
      static_cast<unsigned long long>(info.resident_cpu_kv_layers),
      static_cast<unsigned long long>(info.resident_gpu_kv_layers),
      static_cast<unsigned long long>(info.kv_demotion_bytes),
      static_cast<unsigned long long>(info.kv_promotion_bytes),
      info.fast_execution_available,
      static_cast<unsigned long long>(info.fast_direct_program_builds),
      static_cast<unsigned long long>(info.fast_direct_program_hits),
      static_cast<unsigned long long>(info.fast_direct_program_invalidations),
      info.device_peak_available,
      static_cast<unsigned long long>(info.device_peak_allocation_bytes));
  std::size_t owners = 0;
  status = vulformer_service_get_gpu_kv_pools(opened.owner.service, nullptr, 0,
                                             &owners);
  if (status.code != VULFORMER_STATUS_OK) {
    execution_diagnostic_trace(stderr,
        "diagnostic_command_cache available=0 count_status=%d\n", status.code);
    return;
  }
  for (std::size_t owner = 0; owner < owners; ++owner) {
    vulformer_gpu_command_cache_info cache{};
    init_output(cache);
    status = vulformer_service_get_gpu_command_cache_info(
        opened.owner.service, owner, &cache);
    execution_diagnostic_trace(stderr,
        "diagnostic_command_cache owner=%zu available=%u status=%d lookups=%llu "
        "hits=%llu misses=%llu insertions=%llu evictions=%llu\n", owner,
        cache.available, status.code,
        static_cast<unsigned long long>(cache.lookups),
        static_cast<unsigned long long>(cache.hits),
        static_cast<unsigned long long>(cache.misses),
        static_cast<unsigned long long>(cache.insertions),
        static_cast<unsigned long long>(cache.evictions));
  }
}

// Copies the versioned public service snapshot while the service remains
// live, preserving backend peak counters before teardown destroys the owner.
void capture_service_observations(const InferenceCliOptions &options,
                             const OpenedSession &opened,
                             InferenceCliMemorySnapshot &output) {
  if (options.diagnostic_timing)
    trace_service_execution_snapshot(opened);
  if (!options.diagnostic_memory && options.cpu_placements.empty())
    return;
  init_output(output.service);
  require_ok("service memory information",
             vulformer_service_get_info(opened.owner.service, &output.service));
  output.service_snapshot_available = true;
  if (!options.cpu_placements.empty() && !opened.local_multi_gpu &&
      options.kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD) {
    if (!output.service.selected_activation_transfer_available)
      throw std::runtime_error(
          "selected activation transfer observation is unavailable");
    std::fprintf(
        stderr,
        "fixed activation transfers: d2h_operations=%llu d2h_bytes=%llu "
        "h2d_operations=%llu h2d_bytes=%llu\n",
        static_cast<unsigned long long>(
            output.service.selected_activation_d2h_operations),
        static_cast<unsigned long long>(
            output.service.selected_activation_d2h_bytes),
        static_cast<unsigned long long>(
            output.service.selected_activation_h2d_operations),
        static_cast<unsigned long long>(
            output.service.selected_activation_h2d_bytes));
    std::fprintf(stderr,
                 "fixed expert transfers: selected_d2h_operations=%llu "
                 "selected_d2h_bytes=%llu selected_h2d_operations=%llu "
                 "selected_h2d_bytes=%llu contribution_d2h_operations=%llu "
                 "contribution_d2h_bytes=%llu merged_h2d_operations=%llu "
                 "merged_h2d_bytes=%llu\n",
                 static_cast<unsigned long long>(
                     output.service.expert_selected_d2h_operations),
                 static_cast<unsigned long long>(
                     output.service.expert_selected_d2h_bytes),
                 static_cast<unsigned long long>(
                     output.service.expert_selected_h2d_operations),
                 static_cast<unsigned long long>(
                     output.service.expert_selected_h2d_bytes),
                 static_cast<unsigned long long>(
                     output.service.expert_contribution_d2h_operations),
                 static_cast<unsigned long long>(
                     output.service.expert_contribution_d2h_bytes),
                 static_cast<unsigned long long>(
                     output.service.expert_merged_h2d_operations),
                 static_cast<unsigned long long>(
                     output.service.expert_merged_h2d_bytes));
  }
}

void close_session(PublicSession &session) {
  require_ok("service close", vulformer_service_close(session.service));
  require_ok("idempotent service close",
             vulformer_service_close(session.service));
  require_ok("service free", vulformer_service_free(session.service));
  session.service = nullptr;
  vulformer_model_free(session.model);
  session.model = nullptr;
}

void fill_model_strings(const vulformer_model_info &info, std::string &model_id,
                        std::string &format, std::string &architecture) {
  model_id = copy(info.model_id);
  format = copy(info.format);
  architecture = copy(info.architecture);
}

vulformer_generation_request
make_request(std::string_view model_id, std::size_t maximum_new_tokens,
             std::uint64_t maximum_total_tokens,
             vulformer_generation_input_kind kind,
             vulformer_generation_output_mode mode) {
  vulformer_generation_request request{};
  vulformer_generation_request_init(&request);
  request.model_id = view(model_id);
  request.input_kind = kind;
  request.output_mode = mode;
  request.sampling.max_new_tokens = maximum_new_tokens;
  request.sampling.max_total_tokens = maximum_total_tokens;
  request.sampling.temperature = 0.0f;
  request.sampling.top_p = 1.0f;
  request.sampling.top_k = 0;
  request.sampling.has_seed = 0;
  return request;
}

void apply_sampling(vulformer_generation_request &input,
                    const InferenceCliOptions &options,
                    const InferenceCliJsonlRequest *jsonl = nullptr) {
  const auto temperature = jsonl && jsonl->temperature ? jsonl->temperature
                           : options.temperature_was_set
                               ? std::optional<float>(options.temperature)
                               : std::nullopt;
  const auto top_p = jsonl && jsonl->top_p ? jsonl->top_p : options.top_p;
  const auto top_k = jsonl && jsonl->top_k ? jsonl->top_k : options.top_k;
  const auto seed = jsonl && jsonl->seed ? jsonl->seed : options.seed;
  if (temperature) {
    input.sampling.temperature = *temperature;
    input.sampling.explicit_fields |= VULFORMER_SAMPLING_EXPLICIT_TEMPERATURE;
  }
  if (top_p) {
    input.sampling.top_p = *top_p;
    input.sampling.explicit_fields |= VULFORMER_SAMPLING_EXPLICIT_TOP_P;
  }
  if (top_k) {
    input.sampling.top_k = *top_k;
    input.sampling.explicit_fields |= VULFORMER_SAMPLING_EXPLICIT_TOP_K;
  }
  if (seed) {
    input.sampling.has_seed = 1;
    input.sampling.seed = *seed;
    input.sampling.explicit_fields |= VULFORMER_SAMPLING_EXPLICIT_SEED;
  }
}

void release_request(PublicSession &session, vulformer_request *request) {
  const auto found =
      std::find(session.requests.begin(), session.requests.end(), request);
  if (found != session.requests.end())
    session.requests.erase(found);
  vulformer_request_free(request);
}

struct JsonlAdmittedBatch {
  std::vector<std::vector<vulformer_token>> token_storage;
  std::vector<std::vector<vulformer_token>> teacher_token_storage;
  std::vector<vulformer_request *> requests;
  std::vector<std::uint64_t> request_identities;
  std::vector<std::uint64_t> submitted_nanoseconds;
  std::vector<std::uint64_t> completion_latencies;
};

std::uint64_t request_identity(vulformer_request *request) {
  vulformer_request_info info{};
  init_output(info);
  require_ok("JSONL request information",
             vulformer_request_get_info(request, &info));
  if (!info.request_id.data || info.request_id.size == 0)
    throw std::runtime_error("JSONL request identity is missing");
  std::uint64_t identity = 0;
  const auto *begin = info.request_id.data;
  const auto *end = begin + info.request_id.size;
  const auto [parsed_end, error] = std::from_chars(begin, end, identity);
  if (error != std::errc() || parsed_end != end || !identity)
    throw std::runtime_error("JSONL request identity is invalid");
  return identity;
}

// Own only the CLI file: all numerical data arrives through public event views.
// The event remains guarded while streaming values, including on write failure.
class LogitFile {
public:
  explicit LogitFile(const std::string &path) {
    if (path.empty())
      return;
    output_.exceptions(std::ios::failbit | std::ios::badbit);
    output_.imbue(std::locale::classic());
    output_.open(path);
    output_ << std::setprecision(std::numeric_limits<float>::max_digits10);
  }

  // Serialize a single immutable sampling row without an intermediate copy.
  void write(const vulformer_event_info &event, std::string_view request_id) {
    if (!output_.is_open() || !event.logits || !event.logit_count)
      throw std::runtime_error("logit event has no output destination or row");
    output_ << "{\"schema\":\"vulformer-logits-v1\",\"request_id\":"
            << nlohmann::json(request_id).dump()
            << ",\"generation_step\":" << event.generation_step
            << ",\"position\":" << event.logit_position
            << ",\"selected_token_id\":" << event.selected_token
            << ",\"logits\":[";
    for (std::size_t i = 0; i < event.logit_count; ++i) {
      if (!std::isfinite(event.logits[i]))
        throw std::runtime_error("logit output contains a nonfinite value");
      if (i)
        output_ << ',';
      output_ << event.logits[i];
    }
    output_ << "]}\n";
  }

  // Surface delayed filesystem errors before reporting CLI success.
  void finish() {
    if (output_.is_open())
      output_.close();
  }

private:
  std::ofstream output_;
};

// Drain each opted-in stream before result wait; bounded peer streams may pause
// independently, and the existing session cleanup handles any writer exception.
void drain_jsonl_logits(JsonlAdmittedBatch &batch,
                        const std::vector<InferenceCliJsonlRequest> &requests,
                        LogitFile &file, const InferenceCliOptions &options) {
  for (std::size_t i = 0; i < batch.requests.size(); ++i) {
    std::uint64_t sequence = 0;
    for (;;) {
      vulformer_event *event = nullptr;
      wait_for_request("JSONL logit event wait", batch.requests[i], options,
          [&](std::uint64_t milliseconds) {
            return vulformer_request_next_event(batch.requests[i], milliseconds,
                                                 &event);
          });
      EventHandle guard(event);
      vulformer_event_info info{};
      init_output(info);
      require_ok("JSONL logit event info",
                 vulformer_event_get_info(event, &info));
      if (info.sequence_number != sequence++)
        throw std::runtime_error("JSONL logit event sequence differs");
      if (info.kind == VULFORMER_EVENT_LOGITS) {
        if (options.check_logits)
          options.check_logits(info);
        else
          file.write(info, requests[i].id);
      } else if (info.kind == VULFORMER_EVENT_TERMINAL)
        break;
      else if (info.kind != VULFORMER_EVENT_TEXT_DELTA)
        throw std::runtime_error("JSONL logit event kind is invalid");
    }
  }
}

JsonlAdmittedBatch
submit_jsonl_batch(OpenedSession &opened, const InferenceCliOptions &options,
                   const std::vector<InferenceCliJsonlRequest> &requests,
                   InferenceCliJsonlResult *accounting,
                   bool capture_diagnostics, bool measured_run) {
  JsonlAdmittedBatch batch;
  batch.token_storage.resize(requests.size());
  batch.teacher_token_storage.resize(requests.size());
  batch.requests.reserve(requests.size());
  if (capture_diagnostics) {
    batch.request_identities.reserve(requests.size());
    batch.submitted_nanoseconds.reserve(requests.size());
  }
  opened.owner.requests.reserve(requests.size());
  const std::string_view model_id(opened.model_info.model_id.data,
                                  opened.model_info.model_id.size);
  std::vector<vulformer_generation_request> inputs(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto maximum_total_tokens = requests[i].total_token_budget.value_or(
        requests[i].max_tokens ? 0 : opened.model_info.context_limit);
    auto &input = inputs[i];
    input = make_request(model_id, requests[i].max_tokens, maximum_total_tokens,
                         requests[i].text ? VULFORMER_GENERATION_INPUT_TEXT
                                          : VULFORMER_GENERATION_INPUT_TOKENS,
                         VULFORMER_GENERATION_RESULT_ONLY);
    apply_sampling(input, options, &requests[i]);
    input.client_request_id = view(requests[i].id);
    if (measured_run && options.needs_logit_events()) {
      input.output_mode = VULFORMER_GENERATION_STREAM_AND_RESULT;
      input.output_logits = !options.prefill_logits_only;
      input.output_prefill_logits = options.prefill_logits_only;
      if (!requests[i].teacher_tokens.empty()) {
        auto &teacher = batch.teacher_token_storage[i];
        teacher.reserve(requests[i].teacher_tokens.size());
        for (const auto token : requests[i].teacher_tokens)
          teacher.push_back(static_cast<vulformer_token>(token));
        input.teacher_tokens = teacher.data();
        input.teacher_token_count = teacher.size();
      }
    }
    if (requests[i].text) {
      input.prompt = view(*requests[i].text);
    } else {
      batch.token_storage[i].reserve(requests[i].tokens.size());
      for (const auto token : requests[i].tokens)
        batch.token_storage[i].push_back(static_cast<vulformer_token>(token));
      input.tokens = batch.token_storage[i].data();
      input.token_count = batch.token_storage[i].size();
    }
  }
  struct SubmissionOutcome {
    vulformer_request *request = nullptr;
    std::uint64_t submitted_at = 0;
    std::int32_t status = VULFORMER_STATUS_OK;
    std::string diagnostic;
    std::exception_ptr failure;
  };
  if (const auto *reason = ram_admission_error(options.max_ram_mib))
    throw std::runtime_error(reason);
  std::vector<SubmissionOutcome> outcomes(requests.size());
  std::vector<std::jthread> submitters;
  submitters.reserve(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    submitters.emplace_back([&, i] {
      auto &outcome = outcomes[i];
      try {
        outcome.submitted_at =
            capture_diagnostics ? execution_diagnostic_now_nanoseconds() : 0;
        const auto submitted = vulformer_service_submit(
            opened.owner.service, &inputs[i], &outcome.request);
        outcome.status = submitted.code;
        if (submitted.code != VULFORMER_STATUS_OK)
          outcome.diagnostic =
              status_diagnostic("JSONL request submission", submitted);
      } catch (...) {
        outcome.failure = std::current_exception();
      }
    });
  }
  submitters.clear();
  for (const auto &outcome : outcomes)
    if (outcome.request)
      opened.owner.requests.push_back(outcome.request);
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto &outcome = outcomes[i];
    if (outcome.failure)
      std::rethrow_exception(outcome.failure);
    if (outcome.status != VULFORMER_STATUS_OK) {
      if (outcome.request)
        throw std::runtime_error(
            "rejected JSONL request published a request handle");
      throw std::runtime_error(outcome.diagnostic);
    }
    if (!outcome.request)
      throw std::runtime_error(
          "JSONL submission succeeded without a request handle");
    batch.requests.push_back(outcome.request);
    if (capture_diagnostics) {
      batch.request_identities.push_back(request_identity(outcome.request));
      batch.submitted_nanoseconds.push_back(outcome.submitted_at);
    }
    if (accounting) {
      ++accounting->submitted_requests;
      ++accounting->started_requests;
    }
  }
  if (measured_run && options.test_only.cancel_after_start &&
      !batch.requests.empty())
    require_ok("JSONL request cancellation",
               vulformer_request_cancel(batch.requests.front()));
  return batch;
}

void wait_jsonl_batch(JsonlAdmittedBatch &batch,
                      InferenceCliJsonlResult *accounting,
                      const InferenceCliOptions &options) {
  for (auto *request : batch.requests) {
    wait_for_request("JSONL request wait", request, options,
        [&](std::uint64_t milliseconds) {
          return vulformer_request_wait(request, milliseconds);
        });
    if (accounting)
      ++accounting->waited_requests;
  }
}

void bind_jsonl_completion_latencies(
    JsonlAdmittedBatch &batch,
    const ExecutionDiagnosticObservationSnapshot &observations) {
  if (batch.request_identities.size() != batch.requests.size() ||
      batch.submitted_nanoseconds.size() != batch.requests.size())
    throw std::runtime_error("JSONL diagnostic submission timing is missing");
  batch.completion_latencies.reserve(batch.requests.size());
  for (std::size_t index = 0; index < batch.requests.size(); ++index) {
    const auto identity = batch.request_identities[index];
    batch.completion_latencies.push_back(execution_diagnostic_request_latency(
        observations, identity, batch.submitted_nanoseconds[index]));
  }
}

std::vector<InferenceCliJsonlRecord>
collect_jsonl_batch(OpenedSession &opened, const InferenceCliOptions &options,
                    const std::vector<InferenceCliJsonlRequest> &requests,
                    JsonlAdmittedBatch &batch, bool apply_test_controls) {
  std::vector<InferenceCliJsonlRecord> records;
  records.reserve(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto *request = batch.requests[i];
    vulformer_result *result = nullptr;
    require_ok("JSONL result take",
               vulformer_request_take_result(request, &result));
    if (!result)
      throw std::runtime_error(
          "JSONL result take succeeded without a result handle");
    ResultHandle result_owner(result);
    if (apply_test_controls && options.test_only.fail_after_result_take)
      throw std::runtime_error("test-only failure after result take");
    vulformer_result_info info{};
    init_output(info);
    const auto information = vulformer_result_get_info(result, &info);
    if (information.code != VULFORMER_STATUS_OK)
      require_ok("JSONL result information", information);
    InferenceCliJsonlRecord record;
    record.id = requests[i].id;
    record.text = copy(info.text);
    if (info.generated_token_count)
      record.generated_tokens.assign(info.generated_tokens,
                                     info.generated_tokens +
                                         info.generated_token_count);
    record.finish_reason = info.finish_reason;
    record.usage = info.usage;
    if (!batch.completion_latencies.empty())
      record.completion_latency_nanoseconds = batch.completion_latencies[i];
    if (info.terminal_state == VULFORMER_REQUEST_SUCCEEDED &&
        info.terminal_status.code == VULFORMER_STATUS_OK) {
      record.status = InferenceCliJsonlTerminalStatus::Completed;
    } else if (info.terminal_state == VULFORMER_REQUEST_CANCELLED) {
      record.status = InferenceCliJsonlTerminalStatus::Cancelled;
      record.diagnostic = bounded_diagnostic(info.terminal_status.reason);
    } else {
      record.status = InferenceCliJsonlTerminalStatus::Failed;
      record.diagnostic = bounded_diagnostic(info.terminal_status.reason);
    }
    result_owner.reset();
    release_request(opened.owner, request);
    records.push_back(std::move(record));
  }
  batch.requests.clear();
  return records;
}

std::uint64_t elapsed_since(std::uint64_t started_nanoseconds) {
  const auto completed = execution_diagnostic_now_nanoseconds();
  if (completed < started_nanoseconds)
    throw std::runtime_error("diagnostic host clock moved backwards");
  return completed - started_nanoseconds;
}

} // namespace

std::vector<InferenceCliJsonlRequest>
parse_inference_cli_jsonl(const std::string &path,
                          std::size_t inherited_max_tokens) {
  if (path.empty())
    throw std::invalid_argument("JSONL request path is empty");
  std::ifstream stream(path, std::ios::binary);
  if (!stream)
    throw std::runtime_error("cannot open JSONL request file");

  std::vector<InferenceCliJsonlRequest> requests;
  std::unordered_set<std::string> ids;
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(stream, line)) {
    ++line_number;
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (std::all_of(line.begin(), line.end(),
                    [](unsigned char c) { return std::isspace(c); }))
      continue;
    nlohmann::json object;
    try {
      object = nlohmann::json::parse(line);
    } catch (const std::exception &) {
      throw std::runtime_error("malformed JSON on line " +
                               std::to_string(line_number));
    }
    if (!object.is_object())
      throw std::runtime_error("JSONL line must contain an object");
    static const std::unordered_set<std::string> allowed{
        "id",         "text",        "tokens", "teacher_tokens",
        "max_tokens", "temperature", "top_p",  "top_k",
        "seed"};
    for (const auto &[key, value] : object.items()) {
      (void)value;
      if (!allowed.contains(key))
        throw std::runtime_error("unsupported JSONL field: " + key);
    }
    if (!object.contains("id") || !object["id"].is_string())
      throw std::runtime_error("JSONL id must be a string");
    InferenceCliJsonlRequest request;
    request.id = object["id"].get<std::string>();
    if (request.id.empty())
      throw std::runtime_error("JSONL id must be non-empty");
    if (!ids.insert(request.id).second)
      throw std::runtime_error("duplicate JSONL id");
    const bool has_text = object.contains("text");
    const bool has_tokens = object.contains("tokens");
    if (has_text == has_tokens)
      throw std::runtime_error(
          "JSONL request must contain exactly one of text or tokens");
    const auto parse_tokens = [&](const nlohmann::json &tokens,
                                  std::string_view field) {
      std::vector<std::int64_t> parsed;
      const std::string token_owner =
          field == "tokens" ? "JSONL token ID" : "JSONL teacher token ID";
      if (!tokens.is_array() || tokens.empty())
        throw std::runtime_error("JSONL " + std::string(field) +
                                 " must be a non-empty integer array");
      parsed.reserve(tokens.size());
      for (const auto &token : tokens) {
        if (!token.is_number_integer())
          throw std::runtime_error(token_owner + " must be an integer");
        try {
          if (token.is_number_unsigned()) {
            const auto value = checked::try_narrow<vulformer_token>(
                token.get<std::uint64_t>());
            if (!value)
              throw std::runtime_error(token_owner + " is not representable");
            parsed.push_back(value.value());
            continue;
          }
          const auto value =
              checked::try_narrow<vulformer_token>(token.get<std::int64_t>());
          if (!value)
            throw std::runtime_error(token_owner + " is not representable");
          parsed.push_back(value.value());
        } catch (const nlohmann::json::exception &) {
          throw std::runtime_error(token_owner + " is not representable");
        }
      }
      return parsed;
    };
    if (has_text) {
      if (!object["text"].is_string())
        throw std::runtime_error("JSONL text must be a string");
      request.text = object["text"].get<std::string>();
    } else {
      request.tokens = parse_tokens(object["tokens"], "tokens");
    }
    if (object.contains("teacher_tokens")) {
      if (has_text)
        throw std::runtime_error("JSONL teacher_tokens require token input");
      request.teacher_tokens =
          parse_tokens(object["teacher_tokens"], "teacher_tokens");
    }
    const auto decimal = [&](const char *key, bool allow_zero) {
      const auto &value = object[key];
      if (!value.is_number())
        throw std::runtime_error(std::string("JSONL ") + key +
                                 " must be numeric");
      const auto parsed = value.get<float>();
      if (!std::isfinite(parsed) ||
          (allow_zero ? parsed < 0.0f : parsed <= 0.0f) ||
          (!allow_zero && parsed > 1.0f))
        throw std::runtime_error(std::string("JSONL ") + key +
                                 " is out of range");
      return parsed;
    };
    if (object.contains("temperature"))
      request.temperature = decimal("temperature", true);
    if (object.contains("top_p"))
      request.top_p = decimal("top_p", false);
    if (object.contains("top_k")) {
      const auto &value = object["top_k"];
      if (!value.is_number_integer() || value.get<std::int64_t>() < 0 ||
          value.get<std::int64_t>() > std::numeric_limits<int>::max())
        throw std::runtime_error("JSONL top_k must be a nonnegative integer");
      request.top_k = value.get<int>();
    }
    if (object.contains("seed")) {
      const auto &value = object["seed"];
      if (!value.is_number_integer() ||
          (!value.is_number_unsigned() && value.get<std::int64_t>() < 0))
        throw std::runtime_error("JSONL seed must be an unsigned integer");
      request.seed = value.get<std::uint64_t>();
    }
    request.max_tokens = inherited_max_tokens;
    if (object.contains("max_tokens")) {
      const auto &maximum = object["max_tokens"];
      if (!maximum.is_number_unsigned() && !maximum.is_number_integer())
        throw std::runtime_error("JSONL max_tokens must be a positive integer");
      try {
        const auto parsed = maximum.get<std::int64_t>();
        const auto represented = checked::try_narrow<std::size_t>(parsed);
        if (parsed <= 0 || !represented)
          throw std::runtime_error(
              "JSONL max_tokens is outside the supported range");
        request.max_tokens = represented.value();
      } catch (const nlohmann::json::exception &) {
        throw std::runtime_error("JSONL max_tokens is not representable");
      }
    }
    if (!request.teacher_tokens.empty() &&
        request.teacher_tokens.size() != request.max_tokens)
      throw std::runtime_error(
          "JSONL teacher_tokens count must equal max_tokens");
    requests.push_back(std::move(request));
  }
  if (stream.bad() || !stream.eof())
    throw std::runtime_error("cannot read complete JSONL request file");
  if (requests.empty())
    throw std::runtime_error("JSONL request file contains no requests");
  return requests;
}

const char *inference_cli_jsonl_status_name(
    InferenceCliJsonlTerminalStatus status) noexcept {
  switch (status) {
  case InferenceCliJsonlTerminalStatus::Completed:
    return "completed";
  case InferenceCliJsonlTerminalStatus::Failed:
    return "failed";
  case InferenceCliJsonlTerminalStatus::Cancelled:
    return "cancelled";
  }
  return "failed";
}

InferenceCliThreadResolution resolve_inference_cli_threads(
    std::optional<std::size_t> requested,
    const std::function<unsigned int()> &hardware_concurrency) {
  if (requested) {
    if (*requested == 0)
      throw std::invalid_argument("CPU thread count must be positive");
    return {true, *requested};
  }
  if (!hardware_concurrency)
    throw std::invalid_argument("hardware concurrency provider is absent");
  const auto reported = hardware_concurrency();
  return {false, reported == 0 ? 1 : static_cast<std::size_t>(reported)};
}

const char *inference_cli_route_name(InferenceCliSelectedRoute route) noexcept {
  switch (route) {
  case InferenceCliSelectedRoute::Production:
    return "production";
  case InferenceCliSelectedRoute::Rejected:
    return "rejected";
  }
  return "rejected";
}

InferenceCliRouteDecision
select_inference_cli_route(const InferenceCliOptions &options) {
  if (const auto reason = invalid_option(options); !reason.empty())
    return {InferenceCliSelectedRoute::Rejected, reason};
  if (const auto reason = unsupported_option(options); !reason.empty())
    return {InferenceCliSelectedRoute::Rejected, reason};
  return {InferenceCliSelectedRoute::Production,
          "native public C API content detection"};
}

InferenceCliProductionResult run_production_inference_cli(
    const InferenceCliOptions &options,
    const std::function<void(std::string_view)> &text_sink) {
  InferenceCliProductionResult output;
  output.memory = inspect_model_source_memory(options);
  output.decision = select_inference_cli_route(options);
  if (output.decision.route != InferenceCliSelectedRoute::Production) {
    output.error = output.decision.reason;
    return output;
  }
  try {
    LogitFile logit_file(options.logits_output);
    auto opened = open_session(options);
    output.effective_worker_count = opened.effective_params.worker_count;
    output.effective_vulkan_layer_preparation_lane_count =
        opened.effective_params.vulkan_layer_preparation_lane_count;
    output.effective_vulkan_finalization_lane_count =
        opened.effective_params.vulkan_finalization_lane_count;
    output.effective_physical_batch_token_limit =
        opened.effective_params.physical_batch_token_limit;
    output.effective_experimental_features =
        opened.effective_params.experimental_features;
    output.effective_prefill_experiment =
        opened.effective_params.prefill_experiment;
    output.effective_execution_workspace_bytes =
        opened.effective_params.workspace_limit_bytes;
    output.effective_activation_storage =
        opened.effective_params.activation_storage;
    output.effective_computation_mode =
        opened.effective_params.computation_mode;
    output.execution_backend = options.execution_backend;
    output.effective_device_id = opened.effective_device_id;
    output.model_context_limit = opened.model_info.context_limit;
    fill_model_strings(opened.model_info, output.model_id, output.format,
                       output.architecture);

    const auto maximum_new_tokens =
        options.max_tokens > 0 ? static_cast<std::size_t>(options.max_tokens)
                               : std::size_t{0};
    const auto maximum_total_tokens =
        maximum_new_tokens ? std::uint64_t{0}
                           : options.total_token_budget.value_or(
                                 opened.model_info.context_limit);
    auto input =
        make_request(output.model_id, maximum_new_tokens, maximum_total_tokens,
                     options.chat ? VULFORMER_GENERATION_INPUT_CHAT
                                  : VULFORMER_GENERATION_INPUT_TEXT,
                     VULFORMER_GENERATION_STREAM_AND_RESULT);
    apply_sampling(input, options);
    vulformer_service_chat_message message{};
    if (options.chat) {
      input.chat_thinking_mode = options.thinking
                                     ? VULFORMER_CHAT_THINKING_ENABLED
                                     : VULFORMER_CHAT_THINKING_DISABLED;
      message.struct_size = sizeof(message);
      message.api_version = VULFORMER_API_VERSION;
      message.role = view(kCliUserRole);
      message.content = view(options.prompt);
      input.messages = &message;
      input.message_count = 1;
    } else {
      input.prompt = view(options.prompt);
    }
    vulformer_request *request = nullptr;
    input.output_logits = !options.logits_output.empty() && !options.prefill_logits_only;
    input.output_prefill_logits = !options.logits_output.empty() && options.prefill_logits_only;
    if (const auto *reason = ram_admission_error(options.max_ram_mib))
      throw std::runtime_error(reason);
    require_ok(
        "request submission",
        vulformer_service_submit(opened.owner.service, &input, &request));
    if (!request)
      throw std::runtime_error(
          "request submission succeeded without a request handle");
    opened.owner.requests.push_back(request);
    vulformer_sampling_params effective_sampling{};
    init_output(effective_sampling);
    require_ok(
        "effective request sampling",
        vulformer_request_get_effective_sampling(request, &effective_sampling));
    output.effective_max_new_tokens = effective_sampling.max_new_tokens;
    output.effective_max_total_tokens = effective_sampling.max_total_tokens;

    std::uint64_t expected_sequence = 0;
    bool cancellation_sent = false;
    vulformer_event_info terminal{};
    for (;;) {
      vulformer_event *event = nullptr;
      wait_for_request("event wait", request, options,
          [&](std::uint64_t milliseconds) {
            return vulformer_request_next_event(request, milliseconds, &event);
          });
      if (!event)
        throw std::runtime_error("event wait succeeded without an event");
      EventHandle event_owner(event);
      vulformer_event_info info{};
      init_output(info);
      const auto info_status = vulformer_event_get_info(event, &info);
      if (info_status.code != VULFORMER_STATUS_OK)
        require_ok("event information", info_status);
      if (info.sequence_number != expected_sequence++)
        throw std::runtime_error("event sequence is not contiguous");
      if (info.kind == VULFORMER_EVENT_LOGITS)
        logit_file.write(info, "0");
      if (info.kind == VULFORMER_EVENT_TEXT_DELTA ||
          info.kind == VULFORMER_EVENT_LOGITS) {
        const auto delta = copy(info.text_delta);
        if (delta.empty() && info.kind == VULFORMER_EVENT_TEXT_DELTA)
          throw std::runtime_error("text event is empty");
        event_owner.reset();
        if (delta.empty())
          continue;
        output.decoded_text += delta;
        ++output.text_event_count;
        if (text_sink)
          text_sink(delta);
        if (options.test_only.cancel_after_start && !cancellation_sent) {
          require_ok("request cancellation", vulformer_request_cancel(request));
          cancellation_sent = true;
        }
        continue;
      }
      if (info.kind != VULFORMER_EVENT_TERMINAL)
        throw std::runtime_error("event kind is invalid");
      terminal = info;
      ++output.terminal_event_count;
      break;
    }
    if (output.terminal_event_count != 1)
      throw std::runtime_error(
          "stream did not produce exactly one terminal event");

    vulformer_result *result = nullptr;
    require_ok("result take", vulformer_request_take_result(request, &result));
    if (!result)
      throw std::runtime_error("result take succeeded without a result handle");
    ResultHandle result_owner(result);
    if (options.test_only.fail_after_result_take)
      throw std::runtime_error("test-only failure after result take");
    vulformer_result_info result_info{};
    init_output(result_info);
    const auto result_status = vulformer_result_get_info(result, &result_info);
    if (result_status.code != VULFORMER_STATUS_OK)
      require_ok("result information", result_status);
    const auto result_text = copy(result_info.text);
    if (result_text != output.decoded_text ||
        result_info.terminal_state != terminal.terminal_state ||
        result_info.finish_reason != terminal.finish_reason ||
        result_info.terminal_status.code != terminal.terminal_status.code ||
        std::string_view(result_info.terminal_status.reason) !=
            std::string_view(terminal.terminal_status.reason) ||
        result_info.generated_token_count != terminal.usage.completion_tokens ||
        result_info.usage.prompt_tokens != terminal.usage.prompt_tokens ||
        result_info.usage.completion_tokens !=
            terminal.usage.completion_tokens ||
        result_info.usage.total_tokens != terminal.usage.total_tokens)
      throw std::runtime_error("stream terminal and immutable result disagree");
    if (result_info.generated_token_count)
      output.generated_tokens.assign(result_info.generated_tokens,
                                     result_info.generated_tokens +
                                         result_info.generated_token_count);
    output.terminal_state = result_info.terminal_state;
    output.finish_reason = result_info.finish_reason;
    output.terminal_status = result_info.terminal_status;
    output.usage = result_info.usage;
    result_owner.reset();
    release_request(opened.owner, request);
    capture_service_observations(options, opened, output.memory);
    close_session(opened.owner);
    logit_file.finish();

    if (output.terminal_state == VULFORMER_REQUEST_SUCCEEDED &&
        output.terminal_status.code == VULFORMER_STATUS_OK) {
      output.exit_code = 0;
    } else {
      output.error =
          output.terminal_state == VULFORMER_REQUEST_CANCELLED
              ? "production request was cancelled"
              : status_diagnostic("production request", output.terminal_status);
    }
    return output;
  } catch (const std::exception &error) {
    output.decision = {InferenceCliSelectedRoute::Rejected,
                       bounded_diagnostic(error.what())};
    output.error = output.decision.reason;
    return output;
  }
}

InferenceCliJsonlResult run_production_inference_cli_jsonl(
    const InferenceCliOptions &options,
    std::vector<InferenceCliJsonlRequest> requests) {
  InferenceCliJsonlResult output;
  output.memory = inspect_model_source_memory(options);
  if (options.chat) {
    output.decision = {InferenceCliSelectedRoute::Rejected,
                       "--chat cannot be combined with --requests-jsonl"};
    output.error = output.decision.reason;
    return output;
  }
  output.decision = select_inference_cli_route(options);
  if (output.decision.route != InferenceCliSelectedRoute::Production) {
    output.error = output.decision.reason;
    return output;
  }
  if (requests.empty()) {
    output.decision = {InferenceCliSelectedRoute::Rejected,
                       "JSONL request list is empty"};
    output.error = output.decision.reason;
    return output;
  }
  for (const auto &request : requests) {
    if (request.max_tokens && request.total_token_budget) {
      output.error = "JSONL token limits are mutually exclusive";
      output.decision = {InferenceCliSelectedRoute::Rejected, output.error};
      return output;
    }
    if (!request.text && request.tokens.empty()) {
      output.error = "JSONL prompt token count is outside the supported range";
      output.decision = {InferenceCliSelectedRoute::Rejected, output.error};
      return output;
    }
    if (!request.teacher_tokens.empty() &&
        (request.text || !options.needs_logit_events() || options.prefill_logits_only ||
         request.teacher_tokens.size() != request.max_tokens)) {
      output.error =
          "JSONL teacher tokens require token input, logit output, and one "
          "token per generation step";
      output.decision = {InferenceCliSelectedRoute::Rejected, output.error};
      return output;
    }
    for (const auto token : request.tokens)
      if (!checked::try_narrow<vulformer_token>(token)) {
        output.error = "JSONL token ID is not representable";
        output.decision = {InferenceCliSelectedRoute::Rejected, output.error};
        return output;
      }
    for (const auto token : request.teacher_tokens)
      if (!checked::try_narrow<vulformer_token>(token)) {
        output.error = "JSONL teacher token ID is not representable";
        output.decision = {InferenceCliSelectedRoute::Rejected, output.error};
        return output;
      }
  }

  try {
    // Declare the diagnostic session before the public session so exception
    // unwinding also stops every service producer before retiring the owner.
    std::optional<ExecutionDiagnosticTimingSession> diagnostic_session;
    LogitFile logit_file(options.logits_output);
    if (options.diagnostic_timing)
      diagnostic_session.emplace(
          true,
          options.diagnostic_device_interval_capacity.value_or(
              kInferenceCliDiagnosticDeviceIntervalCapacity),
          false,
          (options.diagnostic_cohort_start_alignment ||
           options.diagnostic_stage_rendezvous)
              ? requests.size()
              : 0,
          options.diagnostic_stage_rendezvous);
    const auto startup_started =
        options.diagnostic_timing ? execution_diagnostic_now_nanoseconds() : 0;
    auto opened = open_session(options, requests);
    if (options.diagnostic_timing)
      output.diagnostic_startup_nanoseconds = elapsed_since(startup_started);
    output.service_constructed = true;
    output.diagnostic_cohort_start_alignment =
        options.diagnostic_cohort_start_alignment;
    output.diagnostic_stage_rendezvous = options.diagnostic_stage_rendezvous;
    output.diagnostic_cohort_size =
        (options.diagnostic_cohort_start_alignment ||
         options.diagnostic_stage_rendezvous)
            ? requests.size()
            : 0;
    output.effective_worker_count = opened.effective_params.worker_count;
    output.effective_vulkan_layer_preparation_lane_count =
        opened.effective_params.vulkan_layer_preparation_lane_count;
    output.effective_vulkan_finalization_lane_count =
        opened.effective_params.vulkan_finalization_lane_count;
    output.effective_physical_batch_token_limit =
        opened.effective_params.physical_batch_token_limit;
    output.effective_experimental_features =
        opened.effective_params.experimental_features;
    output.effective_prefill_experiment =
        opened.effective_params.prefill_experiment;
    output.effective_execution_workspace_bytes =
        opened.effective_params.workspace_limit_bytes;
    output.effective_activation_storage =
        opened.effective_params.activation_storage;
    output.effective_computation_mode =
        opened.effective_params.computation_mode;
    output.execution_backend = options.execution_backend;
    output.effective_device_id = opened.effective_device_id;
    fill_model_strings(opened.model_info, output.model_id, output.format,
                       output.architecture);
    const auto warmup_started =
        options.diagnostic_timing ? execution_diagnostic_now_nanoseconds() : 0;
    for (std::size_t repetition = 0;
         repetition < options.diagnostic_warmup_repetitions; ++repetition) {
      auto warmup =
          submit_jsonl_batch(opened, options, requests, nullptr, false, false);
      wait_jsonl_batch(warmup, nullptr, options);
      const auto records =
          collect_jsonl_batch(opened, options, requests, warmup, false);
      if (std::any_of(records.begin(), records.end(), [](const auto &record) {
            return record.status != InferenceCliJsonlTerminalStatus::Completed;
          }))
        throw std::runtime_error("JSONL warm-up request did not complete");
      ++output.diagnostic_warmup_repetitions_completed;
    }
    if (options.diagnostic_timing)
      output.diagnostic_warmup_nanoseconds = elapsed_since(warmup_started);

    if (options.trace_config)
      std::fprintf(stderr, "CLI execution phase: submitting %zu JSONL requests\n",
                   requests.size());
    if (options.diagnostic_timing)
      diagnostic_session->begin_capture();
    const auto window_started =
        options.diagnostic_timing ? execution_diagnostic_now_nanoseconds() : 0;
    auto measured = submit_jsonl_batch(opened, options, requests, &output,
                                       options.diagnostic_timing, true);
    if (options.needs_logit_events())
      drain_jsonl_logits(measured, requests, logit_file, options);
    wait_jsonl_batch(measured, &output, options);
    if (options.diagnostic_timing)
      diagnostic_session->end_capture();
    if (options.trace_config)
      std::fputs("CLI execution phase: JSONL requests reached terminal state\n",
                 stderr);
    if (options.diagnostic_timing) {
      output.diagnostic_timing_snapshot = diagnostic_session->snapshot();
      output.diagnostic_observation_snapshot =
          diagnostic_session->observation_snapshot();
      if (!options.diagnostic_device_intervals_output.empty())
        output.diagnostic_device_intervals =
            diagnostic_session->device_intervals_snapshot();
      bind_jsonl_completion_latencies(measured,
                                      output.diagnostic_observation_snapshot);
      const auto last_terminal = std::max_element(
          output.diagnostic_observation_snapshot.requests.begin(),
          output.diagnostic_observation_snapshot.requests.end(),
          [](const auto &left, const auto &right) {
            return left.terminal_nanoseconds < right.terminal_nanoseconds;
          });
      if (last_terminal ==
              output.diagnostic_observation_snapshot.requests.end() ||
          !last_terminal->occupied ||
          last_terminal->terminal_nanoseconds < window_started)
        throw std::runtime_error("JSONL measured serving window is invalid");
      output.diagnostic_window_nanoseconds =
          last_terminal->terminal_nanoseconds - window_started;
      output.diagnostic_available = true;
    }

    const auto collection_started =
        options.diagnostic_timing ? execution_diagnostic_now_nanoseconds() : 0;
    output.records =
        collect_jsonl_batch(opened, options, requests, measured, true);
    if (options.diagnostic_timing)
      output.diagnostic_collection_nanoseconds =
          elapsed_since(collection_started);
    for (const auto &record : output.records)
      if (record.status != InferenceCliJsonlTerminalStatus::Completed)
        output.exit_code = 1;
    capture_service_observations(options, opened, output.memory);
    const auto teardown_started =
        options.diagnostic_timing ? execution_diagnostic_now_nanoseconds() : 0;
    close_session(opened.owner);
    logit_file.finish();
    if (options.diagnostic_timing)
      output.diagnostic_teardown_nanoseconds = elapsed_since(teardown_started);
    output.service_drained = true;
    // Capture is already disabled, so collection and teardown remain outside
    // the measured window while the owner outlives all service-side producers.
    diagnostic_session.reset();
    if (std::all_of(output.records.begin(), output.records.end(),
                    [](const auto &record) {
                      return record.status ==
                             InferenceCliJsonlTerminalStatus::Completed;
                    }))
      output.exit_code = 0;
    return output;
  } catch (const std::exception &error) {
    output.error = bounded_diagnostic(error.what());
    output.decision = {InferenceCliSelectedRoute::Rejected, output.error};
    if (output.records.empty())
      output.records.clear();
    return output;
  }
}

} // namespace vulformer
