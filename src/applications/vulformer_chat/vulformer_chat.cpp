#include "core/development_result.hpp"
#include "execution/vulkan_provider/vulkan_kernel_identity.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/vulkan_provider/single_gpu_paged_attention.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "execution/vulkan_provider/vulkan_model_capacity.hpp"
#include "vulkan_runtime.hpp"
#endif
#include "../ram_admission.hpp"
#include "../experiment_options.hpp"
#include "../process_file_descriptor_limit.hpp"
#include "../runtime_check_options.hpp"
#include "../provider_api_keys.hpp"
#include "../web_search.hpp"
#include "../web_search_profile.hpp"
#include "../vulkan_device_help.hpp"
#include "web_chat_admission_retry.hpp"
#include "http_request_activity.hpp"
#include "response_history.hpp"
#include "agent_service.hpp"

using vulformer::web_chat::ResponseHistory;
using vulformer::web_chat::RetainedResponse;

using vulformer::chat::HttpRequestActivity;
using vulformer::chat::HttpRequestLease;
#include "openai_chat_wire.hpp"
#include "chat_image_input.hpp"
#include "diffusion_image_modes.hpp"
#include "generation_modes_wire.hpp"
#include "web_chat_native_adapter.hpp"
#include "web_status.hpp"
#include "model_routes.hpp"
#include "model_launch.hpp"
#include "model_management.hpp"
#include "../../controller/inventory.hpp"
#include "../../controller/session.hpp"
#include "core/identity/stable_identity.hpp"
#include "diagnostic_log.hpp"
#include "core/diagnostic_record.hpp"

#include "../kv_placement_option.hpp"
#include "application_runtime_root.hpp"
#include "core/bytes/little_endian.hpp"
#include "core/checked/checked.hpp"
#include "core/digest/sha256.hpp"
#include "core/json/json_document.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/service_runtime/decode_route_trace.hpp"
#include "execution/service_runtime/service_capacity_rejection.hpp"
#include "native_model_service_internal.hpp"
#include "scheduler/serving_scheduler_core.hpp"
#include "templarity_integration_config.hpp"
#include "text/utf8/utf8.hpp"
#include "vulformer_build_configuration.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sched.h>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/file.h>
#include <sys/sysinfo.h>
#include <sys/utsname.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using Json = nlohmann::json;
using vulformer::web_chat::DiagnosticLog;
using vulformer::web_chat::DiagnosticLogOptions;
using vulformer::emit_diagnostic_record;
using vulformer::web_chat::AgentError;
using vulformer::web_chat::AgentJson;
using vulformer::web_chat::AgentModel;
using vulformer::web_chat::AgentModelEvent;
using vulformer::web_chat::AgentModelInput;
using vulformer::web_chat::AgentModelOutput;
using vulformer::web_chat::AgentService;
using ChatMessage = vulformer::application::ChatMessage;
using WebSearch = vulformer::application::WebSearch;
using SearchTask = vulformer::application::SearchTask;
namespace fs = std::filesystem;
namespace mls = vulformer::controller;
using vulformer::web_chat::WebStatus;

constexpr std::uint32_t kAdapterVersion = 1;
constexpr std::uint32_t kDefaultChatLogLevel = 0;
constexpr std::size_t kRawBodyLimit = 8'388'608;
constexpr std::size_t kDiagnosticLimit = 256;
constexpr std::size_t kModelKeyLimit = 512;
constexpr std::size_t kModelDisplayNameLimit = 256;
constexpr std::size_t kJsonSchemaNesting = 3;
constexpr std::string_view kModelKeyPrefix = "vulformer:web-chat:v1:";
constexpr std::string_view kListenerAccess =
    "No login. Anyone who can connect can switch models or shut down the server.";
constexpr std::string_view kAssetManifestName = "asset-manifest.json";
constexpr std::string_view kAssetManifestSha256 =
    "614380733afa040d663f8bf6e32756b39405979c464172ea55ce972db025831f";

struct Options {
  std::string model;
  std::string model_dir;
  std::string image_projector;
  std::string mtp_assistant;
  std::string mtp_device;
  std::optional<std::uint64_t> mtp_draft_tokens;
  std::string backend = "auto";
  std::string task = "generation";
  std::optional<std::string> device;
  std::string host = "127.0.0.1";
  std::uint64_t port = 8080;
  std::uint64_t threads = std::max(1U, std::thread::hardware_concurrency());
  std::optional<std::uint64_t> physical_rows;
  std::int64_t max_ram_mib = 0;
  std::uint64_t host_arena_mib = 0;
  std::uint64_t prefill_min_rows = 0;
  std::uint64_t prefill_max_rows = 0;
  std::optional<std::int64_t> maximum_vram_mib;
  std::vector<VulformerChatVramLimit> device_vram_limits;
  std::vector<vulformer::application::GpuMemoryLimit> layer_placement_limits;
  std::optional<std::uint64_t> gpu_memory_limit_bytes;
  std::vector<vulformer::application::GpuMemoryLimit> gpu_memory_limits;
  std::vector<vulformer::application::CpuPlacementRange> cpu_placements;
  std::vector<vulformer::application::GpuPlacementRange> gpu_placements;
  std::vector<std::string_view> gpu_devices;
  bool auto_balance_selected_gpus = false;
  std::uint32_t verbosity = 1;
  std::uint32_t log_level = kDefaultChatLogLevel;
  std::vector<std::string> checks;
  std::uint64_t message_capacity = 4096;
  std::optional<std::uint64_t> maximum_new_tokens;
  std::optional<std::uint64_t> maximum_total_tokens;
  std::optional<float> temperature;
  std::optional<float> top_p;
  std::optional<int> top_k;
  std::optional<std::uint64_t> seed;
  vulformer_chat_thinking_mode thinking_mode = VULFORMER_CHAT_THINKING_ENABLED;
  bool correctness = false;
  bool coding_agent = false;
  vulformer_cpu_gemm_input cpu_gemm_input = VULFORMER_CPU_GEMM_INPUT_AUTO;
  vulformer_kv_storage_mode kv_storage_mode = VULFORMER_KV_STORAGE_AUTO;
  std::optional<std::string> top_logits_path;
  DiagnosticLogOptions diagnostic_log;
  std::optional<std::string> startup_cache_directory;
  std::chrono::milliseconds status_period = vulformer::web_chat::WebStatus::default_status_period;
  std::chrono::milliseconds status_map_period = vulformer::web_chat::WebStatus::default_map_period;
  std::optional<std::string> api_key_file;
  std::string search_provider = "none";
  std::string search_endpoint;
  std::uint32_t search_max_calls = 8;
  std::uint32_t prefill_trace = 0;
  bool command_trace = false;
  std::uint64_t kernel_timing_capacity =
      vulformer::kExecutionDiagnosticDeviceIntervalCapacity;
  vulformer_kv_placement kv_placement = VULFORMER_KV_PLACEMENT_ADAPTIVE;
  bool kv_placement_explicit = false;
  std::uint64_t kv_decode_headroom_tokens =
      vulformer::kDefaultKvDecodeHeadroomTokens;
  std::uint64_t kv_gpu_pool_tokens = 0;
  vulformer::application::ExperimentOptions experiments;

  bool image_generation() const { return task == "image-generation"; }

  std::uint64_t initial_request_slots() const {
    // Generation publishes additional slots at admission. Forward-only
    // services submit each input list as a single bounded native batch.
    return image_generation() ? 0 : task == "generation" ? 1 : physical_rows.value();
  }

};

// Initialized once before constructing the native service or HTTP workers.
bool chat_logging = false;
DiagnosticLog *managed_log = nullptr;
std::uint32_t chat_log_level = kDefaultChatLogLevel;
vulformer::RuntimeDiagnosticLog status_log;

// Detailed records share the process log destination with concise KV reports.
// This startup-only setting never changes native execution or admission.
bool detailed_chat_logging() noexcept {
  return chat_logging && chat_log_level >= 2;
}
bool chat_prefill_trace = false;
std::chrono::steady_clock::time_point chat_log_start;
std::atomic<VulformerChatNativeServer *> chat_log_server{nullptr};
// Only report ordering and prior counters live here; sampling occurs unlocked.
std::mutex chat_report_mutex;
std::map<std::uint64_t, vulformer_gpu_command_cache_info> chat_cache_reports;
// These service-wide counts describe execution-program lifecycle, independently
// of the per-device recorded-command LRU searches. Only periodic reports move
// their baseline; request activity cannot hide rebuilds between reports.
struct ExecutionProgramLogCounters {
  std::uint64_t built, reused, invalidated;
};
std::optional<ExecutionProgramLogCounters> chat_program_report;
struct GpuPoolLogRow {
  std::uint64_t owner;
  std::string text;
  std::optional<vulformer_gpu_command_cache_info> cache;
};
struct ChatTokenInterval {
  std::uint64_t decode_tokens = 0, prefill_tokens = 0;
  double seconds = 0;
  bool http_requests_active = false;
};

std::int64_t pref_trace_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void pref_web_event(const char *stage, std::string_view id) noexcept {
  if (chat_prefill_trace)
    vulformer::emit_diagnostic_printf(
        "PREF stage=%s steady_ns=%lld client=%.*s\n", stage,
                 static_cast<long long>(pref_trace_now_ns()),
                 static_cast<int>(id.size()), id.data());
}

void log_chat_event(
    const char *event, std::string_view request = {},
    const VulformerChatNativeStatus *status = nullptr,
    std::uint64_t sequence = 0, std::uint64_t input_bytes = 0,
    std::uint64_t prompt_tokens = 0, std::uint64_t completion_tokens = 0,
    std::string_view native_id = {},
    std::optional<vulformer_finish_reason> finish_reason = {},
    std::optional<std::uint64_t> waiting_ms = {},
    bool include_runtime_snapshot = true,
    const vulformer_service_info *sampled_info = nullptr,
    const ChatTokenInterval *token_interval = nullptr) noexcept {
  const auto name = std::string_view(event);
  const bool summary = name == "kv_pools_initialized" || name == "runtime_summary";
  const bool basic =
      name == "startup" || name == "ready" || name == "submit" ||
      name == "admitted" || name == "response_submit" ||
      name == "task_submit" || name == "task_admitted" ||
      name == "task_complete" || name == "task_admission_rejected" ||
      name == "response_admitted" || name == "terminal" || name == "release" ||
      name == "shutdown_cancel" || name == "shutdown_cancel_result" ||
      name == "cancel_drain_begin" || name == "cancel_drain_end" ||
      name == "response_disconnect" || name == "shutdown_begin" ||
      name == "shutdown_end";
  const bool error = status && status->code != VULFORMER_STATUS_OK;
  if ((summary && chat_log_level == 0) ||
      (chat_log_level < 2 && !basic && !summary && !error))
    return;
  try {
    std::string kv_summary;
    std::vector<GpuPoolLogRow> gpu_rows;
    std::optional<ExecutionProgramLogCounters> program_counters;
    Json record{
        {"event", event},
        {"request", request},
        {"sequence", sequence},
        {"elapsed_us", std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - chat_log_start)
                           .count()}};
    if (input_bytes)
      record["input_bytes"] = input_bytes;
    if (prompt_tokens || completion_tokens) {
      record["prompt_tokens"] = prompt_tokens;
      record["completion_tokens"] = completion_tokens;
    }
    if (!native_id.empty())
      record["native_request"] = native_id;
    if (finish_reason) {
      switch (*finish_reason) {
      case VULFORMER_FINISH_STOP:
        record["finish_reason"] = "stop";
        break;
      case VULFORMER_FINISH_LENGTH:
        record["finish_reason"] = "length";
        break;
      case VULFORMER_FINISH_CANCELLED:
        record["finish_reason"] = "cancelled";
        break;
      case VULFORMER_FINISH_TOOL_CALLS:
        record["finish_reason"] = "tool_calls";
        break;
      default:
        record["finish_reason"] = "none";
        break;
      }
    }
    if (waiting_ms)
      record["waiting_ms"] = *waiting_ms;
    if (status) {
      record["status"] = status->code;
      record["retryable"] = vulformer_status_is_retryable(*status);
      // Native exception text can quote an input or provider payload.
      if (!managed_log || VULFORMER_DEVELOPMENT_RESULT(record_capacity_reason, false, name, *status))
        record["reason"] = status->reason;
    }
    // Concise lifecycle records never request a residency/cache snapshot.
    // Only the startup report and existing monitor sample the human summary;
    // per-request activity cannot advance its LRU interval or report cadence.
    if (auto *server = include_runtime_snapshot && (detailed_chat_logging() || summary)
            ? chat_log_server.load(std::memory_order_acquire) : nullptr) {
      auto info = sampled_info ? *sampled_info : vulformer_service_info{};
      info.struct_size = sizeof(info);
      info.api_version = VULFORMER_API_VERSION;
      if (sampled_info ||
          vulformer_service_get_info(server->service, &info).code ==
              VULFORMER_STATUS_OK) {
        if (summary) {
          record["active_requests"] = info.active_requests;
          record["admitted_requests"] = info.admitted_requests;
          record["prefill_tokens"] = info.prefill_tokens;
          record["generated_tokens"] = info.generated_tokens;
        }
        if (info.kv_residency_available) {
          record["gpu_kv_pages"] = info.resident_gpu_kv_pages;
          record["cpu_kv_pages"] = info.resident_cpu_kv_pages;
          record["cpu_kv_bytes"] = info.resident_cpu_kv_bytes;
          record["gpu_kv_layers"] = info.resident_gpu_kv_layers;
          record["cpu_kv_layers"] = info.resident_cpu_kv_layers;
          record["cpu_kv_model_layers"] = info.resident_cpu_kv_model_layers;
          record["active_cpu_kv_model_layers"] = info.active_cpu_kv_model_layers;
          // Current serving selects CPU attention exactly for CPU-KV layers.
          // Report model layers, not the sum of request-layer instances.
          record["active_cpu_attention_model_layers"] = info.active_cpu_kv_model_layers;
          record["gpu_kv_pool_unused_pages"] = info.fixed_pool_free_pages;
          record["gpu_kv_pool_reserved_pages"] = info.fixed_pool_reserved_pages;
          record["gpu_kv_pool_pages_in_use"] = info.fixed_pool_occupied_pages;
          record["gpu_kv_pool_pages_pending_release"] = info.fixed_pool_retiring_pages;
          std::size_t pool_count = 0;
          if (vulformer_service_get_gpu_kv_pools(server->service, nullptr, 0,
                                                 &pool_count)
                      .code == VULFORMER_STATUS_OK &&
              pool_count) {
            std::vector<vulformer_gpu_kv_pool_info> pools(pool_count);
            for (auto &pool : pools)
              vulformer_gpu_kv_pool_info_init(&pool);
            std::size_t actual_count = 0;
            if ((summary ? vulformer_service_take_gpu_kv_pool_report
                         : vulformer_service_get_gpu_kv_pools)(
                    server->service, pools.data(), pools.size(), &actual_count)
                    .code == VULFORMER_STATUS_OK) {
              record["gpu_kv_pools"] = Json::array();
              std::uint64_t free_pages = 0, reserved_pages = 0;
              std::uint64_t occupied_pages = 0, retiring_pages = 0;
              for (std::size_t index = 0; index < actual_count; ++index) {
                const auto &pool = pools[index];
                free_pages += pool.free_pages;
                reserved_pages += pool.reserved_pages;
                occupied_pages += pool.occupied_pages;
                retiring_pages += pool.retiring_pages;
                const auto total_pages = pool.free_pages + pool.reserved_pages +
                                         pool.occupied_pages + pool.retiring_pages +
                                         pool.attention_workspace_pages;
                record["gpu_kv_pools"].push_back(
                    {{"owner", pool.owner_index},
                     {"total_pages", total_pages},
                     {"device", pool.device_name},
                     {"physical_bytes", pool.physical_bytes},
                     {"unused_pages", pool.free_pages},
                     {"reserved_pages", pool.reserved_pages},
                     {"pages_in_use", pool.occupied_pages},
                     {"pages_pending_release", pool.retiring_pages},
                     {"attention_workspace_pages", pool.attention_workspace_pages},
                     {"attention_workspace_peak_pages", pool.attention_workspace_peak_pages},
                     {"capacity_bytes", pool.capacity_bytes}, {"free_bytes", pool.free_bytes},
                     {"reserved_bytes", pool.reserved_bytes}, {"occupied_bytes", pool.occupied_bytes},
                     {"retiring_bytes", pool.retiring_bytes},
                     {"attention_workspace_bytes", pool.attention_workspace_bytes},
                     {"attention_workspace_peak_bytes", pool.attention_workspace_peak_bytes},
                     {"execution_workspace_bytes", pool.execution_workspace_bytes},
                     {"largest_free_range_bytes", pool.largest_free_range_bytes}});
                // Human-readable rows use this exact pool snapshot too; do
                // not issue another service query just for presentation.
                GpuPoolLogRow row{
                  pool.owner_index,
                  "GPU " + std::to_string(pool.owner_index) + " (" +
                      pool.device_name + ") shared VRAM: " +
                      std::to_string(pool.free_bytes / (1024 * 1024)) + " MiB unused (" +
                      std::to_string(pool.capacity_bytes / (1024 * 1024)) +
                      " MiB total); attention workspace peak since previous report: " +
                      std::to_string(pool.attention_workspace_peak_bytes / (1024 * 1024)) +
                      " MiB", {}};
                vulformer_gpu_command_cache_info cache{};
                cache.struct_size = sizeof(cache);
                cache.api_version = VULFORMER_API_VERSION;
                if (vulformer_service_get_gpu_command_cache_info(
                        server->service, pool.owner_index, &cache).code ==
                        VULFORMER_STATUS_OK && cache.available) {
                  row.cache = cache;
                  record["gpu_kv_pools"].back()["command_cache_lru"] = {
                      {"lookups", cache.lookups}, {"hits", cache.hits},
                      {"misses", cache.misses}, {"insertions", cache.insertions},
                      {"evictions", cache.evictions}};
                }
                if (summary)
                  gpu_rows.push_back(std::move(row));
              }
              // Publish the scalar compatibility fields from the same pool
              // snapshot, even when a request grows between API queries.
              record["gpu_kv_pool_unused_pages"] = free_pages;
              record["gpu_kv_pool_reserved_pages"] = reserved_pages;
              record["gpu_kv_pool_pages_in_use"] = occupied_pages;
              record["gpu_kv_pool_pages_pending_release"] = retiring_pages;
            }
          }
          if (summary)
            kv_summary += "CPU KV: " +
                          std::to_string(info.active_cpu_kv_model_layers) +
                          " model layers in active requests (" +
                          std::to_string(info.resident_cpu_kv_bytes) +
                          " bytes allocated)\n";
        }
        if (std::string_view(event) == "kv_pools_initialized") {
          record["page_count_scope"] =
              "Legacy reference-slot diagnostics, not unallocated VRAM or logical token pages. "
              "Mixed allocations use the exact byte fields.";
          record["command_reuse_scope"] =
              "Command groups may cover the full model or a range of layers. "
              "These counts are not LRU cache statistics. The recorded-command "
              "LRU counts searches for command pieces, excluding direct replay "
              "without a lookup; a hit does not imply execution-program reuse.";
        }
        if (info.fast_execution_available) {
          if (summary && !gpu_rows.empty())
            program_counters = ExecutionProgramLogCounters{
                info.fast_direct_program_builds, info.fast_direct_program_hits,
                info.fast_direct_program_invalidations};
          record["fast"] = {
              {"whole_token_rounds", info.fast_whole_token_rounds},
              {"whole_token_member_steps", info.fast_whole_token_member_steps},
              {"segment_cpu_visits", info.fast_segment_cpu_visits},
              {"segment_gpu_visits", info.fast_segment_gpu_visits},
              {"layer_command_reuses", info.fast_segment_phase_reuses},
              {"ordinary_gpu_decode_layer_visits",
               info.fast_ordinary_gpu_decode_layer_visits},
              {"command_groups_created", info.fast_direct_program_builds},
              {"command_groups_reused", info.fast_direct_program_hits},
              {"command_groups_invalidated",
               info.fast_direct_program_invalidations},
              {"layer_command_invalidations",
               info.fast_segment_phase_invalidations}};
        }
      }
    }
    if (token_interval) {
      record["http_requests_active"] = token_interval->http_requests_active;
      const auto decode =
          token_interval->decode_tokens / token_interval->seconds;
      const auto prefill =
          token_interval->prefill_tokens / token_interval->seconds;
      record["token_throughput"] = {
          {"interval_seconds", token_interval->seconds},
          {"decode_tokens", token_interval->decode_tokens},
          {"prefill_tokens", token_interval->prefill_tokens},
          {"decode_tok_s", decode},
          {"prefill_tok_s", prefill},
          {"total_tok_s", decode + prefill}};
      char throughput[192];
      std::snprintf(throughput, sizeof(throughput),
                    "Throughput: decode=%.2f tok/s, prefill=%.2f tok/s, "
                    "total=%.2f tok/s\n",
                    decode, prefill, decode + prefill);
      kv_summary += throughput;
    }
    const auto serialized =
        chat_log_level >= 2 || basic || error
            ? record.dump() : std::string{};
    // O(G*log(G) + output bytes), for G device rows and their baseline map.
    // Only report state/formatting and serialized writes are protected. String
    // allocation and stdio's nested stream lock/output may block on the sink;
    // no native query, cache-key scan, Vulkan call or GPU completion wait runs
    // under this mutex. This is a work estimate, not an output-latency bound.
    std::unique_lock report_lock(chat_report_mutex);
    // The allocator may reuse the previous instance address.
    if (name == "kv_pools_initialized") {
      chat_cache_reports.clear();
      chat_program_report.reset();
    }
    std::string gpu_summary;
    for (const auto &row : gpu_rows) {
      gpu_summary += row.text;
      if (!row.cache) {
        gpu_summary += "; recorded-command LRU stats unavailable\n";
        continue;
      }
      const auto &current = *row.cache;
      const auto previous = chat_cache_reports.find(row.owner);
      if (previous == chat_cache_reports.end()) {
        gpu_summary += "; recorded-command LRU hits since previous report: "
                       "first snapshot\n";
      } else if (current.lookups < previous->second.lookups ||
                 current.hits < previous->second.hits) {
        // Concurrent HTTP observers can finish sampling out of print order.
        // An older sample never moves the reported baseline backwards.
        gpu_summary += "; recorded-command LRU hits since previous report: "
                       "older snapshot\n";
        continue;
      } else {
        const auto lookups = current.lookups - previous->second.lookups;
        const auto hits = current.hits - previous->second.hits;
        if (!lookups) {
          gpu_summary +=
              "; recorded-command LRU hits since previous report: no lookups\n";
        } else {
          char rate[160];
          std::snprintf(rate, sizeof(rate),
                        "; recorded-command LRU hits since previous report: "
                        "%.1f%% (%llu/%llu lookups)\n",
                        100.0 * static_cast<double>(hits) /
                            static_cast<double>(lookups),
                        static_cast<unsigned long long>(hits),
                        static_cast<unsigned long long>(lookups));
          gpu_summary += rate;
        }
      }
      chat_cache_reports[row.owner] = current;
    }
    if (program_counters) {
      gpu_summary += "Execution programs since previous report (all GPUs): ";
      const auto &current = *program_counters;
      if (!chat_program_report) {
        gpu_summary += "first snapshot\n";
        chat_program_report = current;
      } else if (current.built < chat_program_report->built ||
                 current.reused < chat_program_report->reused ||
                 current.invalidated < chat_program_report->invalidated) {
        gpu_summary += "older snapshot\n";
      } else {
        gpu_summary +=
            "built=" +
            std::to_string(current.built - chat_program_report->built) +
            ", reused=" +
            std::to_string(current.reused - chat_program_report->reused) +
            ", invalidated=" +
            std::to_string(current.invalidated -
                           chat_program_report->invalidated) +
            "\n";
        chat_program_report = current;
      }
    }
    gpu_summary += kv_summary;
    if (chat_logging) {
      if (!serialized.empty())
        emit_diagnostic_record("CHAT " + serialized + "\n");
      if (!gpu_summary.empty())
        emit_diagnostic_record(gpu_summary);
    }
    report_lock.unlock();
    if (!serialized.empty())
      status_log.append("CHAT " + serialized);
    if (!gpu_summary.empty())
      status_log.append(gpu_summary);
  } catch (...) {
    std::fputs("CHAT diagnostic unavailable\n", stderr);
  }
}

// Search phase boundaries need only their existing request/status/timestamp.
// Do not turn a timing observation into a coordinator residency snapshot.
void log_chat_timing(const char *event, std::string_view request,
                     const VulformerChatNativeStatus *status = nullptr) noexcept {
  log_chat_event(event, request, status, 0, 0, 0, 0, {}, {}, {}, false);
}

const char *placement_name(vulformer_kv_placement placement) {
  switch (placement) {
  case VULFORMER_KV_PLACEMENT_CPU:
    return "cpu";
  case VULFORMER_KV_PLACEMENT_GPU_ONLY:
    return "gpu";
  case VULFORMER_KV_PLACEMENT_ADAPTIVE:
    return "adaptive";
  case VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED:
    return "weight-aligned";
  case VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD:
    return "weight-offload";
  }
  vulformer::process_fatal_invariant("unknown KV placement");
}

const char *storage_name(vulformer_kv_storage_mode storage) {
  return storage == VULFORMER_KV_STORAGE_AUTO        ? "auto"
: storage == VULFORMER_KV_STORAGE_F32       ? "f32"
: storage == VULFORMER_KV_STORAGE_Q4_16_F16 ? "q4"
: storage == VULFORMER_KV_STORAGE_Q8_32_F32 ? "q8"
                                                            : "q10";
}

void log_chat_options(const Options &options) noexcept {
  if (!chat_logging)
    return;
  try {
    const auto placement = placement_name(options.kv_placement);
    Json ranges = Json::array();
    for (const auto &range : options.cpu_placements)
      ranges.push_back(
          {{"kind", range.kind == VULFORMER_PLACEMENT_EXPERT_RANGE ? "expert"
                                                                   : "layer"},
           {"layer_begin", range.layer_begin},
           {"layer_end", range.layer_end},
           {"expert_begin", range.expert_begin},
           {"expert_end", range.expert_end},
           {"sequence", range.sequence}});
    Json gpu_ranges = Json::array();
    for (const auto &placement : options.gpu_placements)
      gpu_ranges.push_back(
          {{"kind", placement.range.kind == VULFORMER_PLACEMENT_EXPERT_RANGE
                        ? "expert"
                        : "layer"},
           {"layer_begin", placement.range.layer_begin},
           {"layer_end", placement.range.layer_end},
           {"expert_begin", placement.range.expert_begin},
           {"expert_end", placement.range.expert_end},
           {"sequence", placement.range.sequence},
           {"device", placement.device_id}});
    Json gpu_memory_limits = Json::array();
    for (const auto &limit : options.gpu_memory_limits)
      gpu_memory_limits.push_back(
          {{"device", limit.device_id}, {"mib", limit.bytes / (1024 * 1024)}});
    Json vram_limits = Json::array();
    for (const auto &limit : options.device_vram_limits)
      vram_limits.push_back({{"device", limit.device_id}, {"mib", limit.mib}});
    Json layer_placement_limits = Json::array();
    for (const auto &limit : options.layer_placement_limits)
      layer_placement_limits.push_back(
          {{"device", limit.device_id}, {"mib", limit.bytes / (1024 * 1024)}});
    Json trace = Json::array();
    if (options.prefill_trace)
      trace.push_back(options.prefill_trace == 2 ? "chunks" : "prefill");
    if (options.experiments.kv_trace())
      trace.push_back("kv");
    if (options.command_trace)
      trace.push_back("commands");
    Json requested_mtp_depth;
    if (options.mtp_draft_tokens) {
      const auto depth = *options.mtp_draft_tokens;
      if (depth == VULFORMER_MTP_DRAFT_TOKENS_AUTO) requested_mtp_depth = "auto";
      else if (depth == 0) requested_mtp_depth = "disable";
      else requested_mtp_depth = depth;
    }
    Json record{
        {"--model", options.model},
        {"--mmproj", options.image_projector.empty()
                         ? Json(nullptr) : Json(options.image_projector)},
        {"--mtp-assistant", options.mtp_assistant.empty()
                         ? Json(nullptr) : Json(options.mtp_assistant)},
        {"--mtp-device", options.mtp_device.empty() ? Json(nullptr) : Json(options.mtp_device)},
        {"--mtp-draft-tokens", std::move(requested_mtp_depth)},
        {"--task", options.task},
        {"--execution-backend", options.backend},
        {"--device", options.device},
        {"--trace", std::move(trace)},
        {"--kv-placement", placement},
        {"--gpu-admission", options.experiments.queue_gpu_admission() ? "queue" : "reject"},
        {"--kv-storage",
         storage_name(options.kv_storage_mode)},
        {"--kv-decode-headroom-tokens", options.kv_decode_headroom_tokens},
        {"--kv-gpu-pool-tokens", options.kv_gpu_pool_tokens},
        {"--experiment",
         {{"skv.split", options.experiments.split_kv().selection},
          {"skv.min-visible-tokens",
           options.experiments.split_kv().minimum_visible_tokens},
          {"skv.tokens-per-partition",
           options.experiments.split_kv().tokens_per_partition},
          {"skv.max-partitions",
           options.experiments.split_kv().maximum_partitions},
          {"skv.max-base-workgroups",
           options.experiments.split_kv().maximum_base_workgroups},
          {"kv.fixed-cpu-layers",
           options.experiments.kv_fixed_cpu_layer_prefix()},
          {"kv.fixed-cpu-layer-range",
           std::to_string(options.experiments.kv_fixed_cpu_layer_begin()) +
               ":" +
               std::to_string(options.experiments.kv_fixed_cpu_layer_end())},
          {"kcr.capacity-pages",
           options.experiments.kv_command_capacity_granularity_pages()},
          {"kcr.command-cache-entries",
           options.experiments.command_cache_entries()},
          {"kv.trace", options.experiments.kv_trace()},
          {"kv.anv-copy-workaround", options.experiments.anv_copy_workaround()},
          {"kv.maintenance-scope", options.experiments.full_drain_repair() ? "full-drain" : "auto"},
          {"kv.relocation", options.experiments.kv_relocation()},
          {"kv.gpu-admission-extra-tokens", options.experiments.gpu_admission_extra_tokens(
               options.kv_decode_headroom_tokens)},
          {"kv.defer-new-starts-with-cpu-kv", options.experiments.defer_new_starts_with_cpu_kv()},
          {"kv.relocation-plan", options.experiments.relocation_plan() == VULFORMER_KV_RELOCATION_COMPRESSED
                                     ? "compressed" : "legacy"},
          {"kv.relocation-amplification-milli", options.experiments.relocation_amplification()},
          {"kv.defrag-scratch-mib", options.experiments.kv_defrag_scratch_mib()},
          {"kv.cpu-prefix-cache", options.experiments.cpu_prefix_cache()},
          {"kv.vulkan-prefix-copy", options.experiments.vulkan_prefix_copy()},
          {"cpu.avx512", options.experiments.cpu_avx512()},
          {"placement.forecast-requests", options.experiments.gpu_placement_forecast_requests()},
          {"execution.slot-idle-seconds", options.experiments.execution_slot_idle_seconds()},
          {"tuning.gemm-budget-ms", options.experiments.gemm_tuning_budget_ms()},
          {"mtp.attention-rows", options.experiments.mtp_attention_rows()},
          {"responses.retention-seconds", options.experiments.response_retention_seconds()},
          {"pref.route", options.experiments.prefill().selection},
          {"pref.row-batch", options.experiments.prefill().row_batch},
          {"pref.max-concurrency", options.experiments.max_prefill_requests()},
          {"pref.separate-cpu-kv-cohorts", options.experiments.separate_cpu_kv_cohorts()},
          {"decode.cohorts", options.experiments.spread_decode_only_cohorts()
              ? "devices" : "grouped"},
          {"pref.cohort-floor",
           options.experiments.extra_prefill_cohort_budget()
               ? "devices-plus-one"
               : "devices"},
          {"pref.input-conversion",
           options.experiments.serial_prefill_input_conversion() ? "serial" : "auto"},
          {"pref.tiled-input-conversion",
           options.experiments.serial_tiled_prefill_input_conversion()
               ? "serial" : "auto"},
          {"pref.wavefront-inputs",
           options.experiments.wavefront_ahead_inputs()},
          {"pref.reader", options.experiments.prefill().compiled_reader},
          {"gpip.banks", options.experiments.gpip().core_banks},
          {"gpip.layer-composition",
           options.experiments.gpip().multi_member_layer_composition},
          {"gpip.prefill-overlap",
           options.experiments.gpip_prefill_overlap()}}},
        {"--verbose", options.verbosity},
        {"--loglevel", options.log_level},
        {"--status-period-ms", options.status_period.count()},
        {"--status-map-period-ms", options.status_map_period.count()},
        {"--check", options.checks},
        {"--host", options.host},
        {"--port", options.port},
        {"--threads", options.threads},
        {"--physical-rows", options.physical_rows},
        {"--max-ram-mib", options.max_ram_mib ? Json(options.max_ram_mib) : Json("auto")},
        {"--host-arena-mib", options.host_arena_mib},
        {"--prefill-min-rows", options.prefill_min_rows},
        {"--prefill-max-rows", options.prefill_max_rows},
        {"--max-vram-mib", options.maximum_vram_mib},
        {"--max-vram-overrides", vram_limits},
        {"--layer-placement-vram-mib", layer_placement_limits},
        {"--gpu-memory-mib",
         options.gpu_memory_limit_bytes
             ? std::optional<std::uint64_t>(*options.gpu_memory_limit_bytes /
                                            (1024 * 1024))
             : std::nullopt},
        {"--gpu-memory-overrides", gpu_memory_limits},
        {"--cpu-placements", ranges},
        {"--gpu-placements", gpu_ranges},
        {"--gpu-devices", options.gpu_devices},
        {"auto_balance_selected_gpus", options.auto_balance_selected_gpus},
        {"--top-logits-output", options.top_logits_path},
        {"--search-provider", options.search_provider},
        {"--search-max-calls", options.search_max_calls},
        {"--kernel-timing-capacity", options.kernel_timing_capacity},
        {"--message-capacity", options.message_capacity},
        {"--correctness", options.correctness},
        {"--coding-playground", options.coding_agent},
        {"--cpu-gemm-input",
         options.cpu_gemm_input == VULFORMER_CPU_GEMM_INPUT_FLOATING
             ? "floating"
             : "auto"},
        {"-n", options.maximum_new_tokens},
        {"--max-tokens", options.maximum_total_tokens},
        {"--temperature", options.temperature},
        {"--top-p", options.top_p},
        {"--top-k", options.top_k},
        {"--reasoning", options.thinking_mode == VULFORMER_CHAT_THINKING_ENABLED
                            ? "on"
                            : "off"},
        {"--seed", options.seed}};
    if (managed_log)
      managed_log->system_field("options", record);
    emit_diagnostic_record("CHAT_OPTIONS " + record.dump() + "\n");
  } catch (...) {
    std::fputs("CHAT_OPTIONS diagnostic unavailable\n", stderr);
  }
}

std::string chat_cpu_model_name() noexcept {
  try {
    std::ifstream cpu_info("/proc/cpuinfo");
    for (std::string line; std::getline(cpu_info, line);) {
      const auto colon = line.find(':');
      if (colon == std::string::npos || colon == 0) continue;
      const auto key_end = line.find_last_not_of(" \t", colon - 1);
      const auto key = line.substr(0, key_end + 1);
      if (key != "model name" && key != "Hardware") continue;
      const auto begin = line.find_first_not_of(" \t", colon + 1);
      if (begin != std::string::npos)
        return line.substr(begin, line.find_last_not_of(" \t") - begin + 1);
    }
  } catch (...) {
    // The host may not expose a CPU model name.
  }
  return {};
}

// Startup evidence only. Collect immutable host/physical facts without model
// loading or logical GPU creation. Unavailable fields never change admission.
void log_chat_machine(std::string_view cpu_model_name) noexcept {
  if (!chat_logging) return;
  try {
    Json record{{"cpu", Json::object()}, {"vulkan_devices", Json::array()}};
    const auto threads = std::thread::hardware_concurrency();
    if (threads) record["cpu"]["logical_threads"] = threads;
    cpu_set_t affinity;
    if (::sched_getaffinity(0, sizeof(affinity), &affinity) == 0)
      record["cpu"]["available_threads"] = CPU_COUNT(&affinity);
    if (!cpu_model_name.empty()) record["cpu"]["model"] = cpu_model_name;
    struct sysinfo memory{};
    if (::sysinfo(&memory) == 0) {
      const auto bytes = vulformer::checked::try_multiply(
          static_cast<std::uint64_t>(memory.totalram),
          static_cast<std::uint64_t>(memory.mem_unit));
      if (bytes && bytes.value()) record["memory_total_bytes"] = bytes.value();
    }
    struct utsname os{};
    if (::uname(&os) == 0)
      record["os"] = {{"name", os.sysname}, {"kernel", os.release},
                       {"architecture", os.machine}};
#ifdef VULFORMER_ENABLE_VULKAN
    try {
      for (const auto &device : vulformer::discover_vulkan_physical_devices()) {
        const auto type = [&] {
          using Kind = vulformer::VulkanPhysicalDeviceClass;
          switch (device.device_class) {
          case Kind::Discrete: return "discrete";
          case Kind::Integrated: return "integrated";
          case Kind::Cpu: return "software";
          case Kind::Virtual: return "virtual";
          case Kind::Other: return "other";
          }
          return "unknown";
        }();
        Json gpu{{"physical_index", device.physical_device_index},
                 {"name", device.name}, {"type", type}};
        if (managed_log)
          gpu["driver_version"] = device.driver_version;
        if (device.largest_device_local_heap_bytes)
          gpu["largest_device_local_heap_bytes"] = device.largest_device_local_heap_bytes;
        if (device.dedicated_memory_bytes)
          gpu["dedicated_memory_bytes"] = *device.dedicated_memory_bytes;
        record["vulkan_devices"].push_back(std::move(gpu));
      }
    } catch (const std::exception &error) {
      record["vulkan_discovery_error"] = managed_log ? "unavailable" : error.what();
    }
#endif
    if (managed_log)
      managed_log->system_field("machine", record);
    emit_diagnostic_record("CHAT_MACHINE " + record.dump() + "\n");
  } catch (...) {
    std::fputs("CHAT_MACHINE diagnostic unavailable\n", stderr);
  }
}

// Report immutable build provenance once through the same startup sink. The
// installed binary retains these settings without reading a build directory.
void log_chat_build_configuration() noexcept {
  if (!chat_logging)
    return;
  try {
    Json settings = Json::object();
    for (const auto &[name, value] :
         vulformer::application::build_cmake_options)
      if (!managed_log ||
          (name.starts_with("VULFORMER_") &&
           (value == "ON" || value == "OFF")))
        settings[std::string(name)] = std::string(value);
    const Json record{{"version", vulformer_version_string()},
                      {"configuration", VULFORMER_CHAT_BUILD_CONFIGURATION},
                      {"git_commit", vulformer::application::build_git_commit},
                      {"release_version", vulformer::application::release_version},
                      {"source_modified",
                       vulformer::application::build_source_modified < 0
                           ? Json(nullptr)
                           : Json(vulformer::application::build_source_modified != 0)},
                      {"cmake_options", std::move(settings)}};
    if (managed_log)
      managed_log->system_field("build", record);
    emit_diagnostic_record("CHAT_BUILD " + record.dump() + "\n");
  } catch (...) {
    std::fputs("CHAT_BUILD diagnostic unavailable\n", stderr);
  }
}

// Record the native request's resolved policy before publishing its response.
// This is opt-in diagnostics, never a second source of sampler defaults/RNG.
void log_chat_sampling(std::string_view request,
                       const vulformer_sampling_params &sampling) noexcept {
  if (!detailed_chat_logging())
    return;
  try {
    const Json record{
        {"request", request},
        {"seed", sampling.has_seed ? Json(sampling.seed) : Json(nullptr)},
        {"temperature", sampling.temperature},
        {"top_p", sampling.top_p},
        {"top_k", sampling.top_k}};
    emit_diagnostic_record("CHAT_SAMPLING " + record.dump() + "\n");
  } catch (...) {
    std::fputs("CHAT_SAMPLING diagnostic unavailable\n", stderr);
  }
}

// Read the selected inventory once for the optional human startup summary and
// structured --log records. Neither presentation changes startup admission.
void describe_chat_execution_configuration(
    const VulformerChatNativeServer &server, std::string *summary) noexcept {
  if (!detailed_chat_logging() && !summary && !managed_log)
    return;
  try {
    vulformer_model_load_options effective{};
    effective.struct_size = sizeof(effective);
    effective.api_version = VULFORMER_API_VERSION;
    if (vulformer_model_get_effective_load_options(server.model, &effective)
                .code != VULFORMER_STATUS_OK ||
        effective.device_count == 0 || !effective.devices)
      throw std::runtime_error("effective model device is unavailable");
    std::size_t count = 0;
    if (vulformer_device_count(&count).code != VULFORMER_STATUS_OK)
      throw std::runtime_error("device inventory is unavailable");
    bool has_vulkan_device = false;
    Json selected_devices = Json::array();
    for (std::size_t selection = 0; selection < effective.device_count;
         ++selection) {
      const auto view = effective.devices[selection].device_id;
      const std::string selected_id(view.data, view.size);
      has_vulkan_device |= selected_id.starts_with("vulkan:");
      bool found = false;
      for (std::size_t index = 0; index < count; ++index) {
        vulformer_device_info info{};
        info.struct_size = sizeof(info);
        info.api_version = VULFORMER_API_VERSION;
        if (vulformer_device_get_info(index, &info).code !=
                VULFORMER_STATUS_OK ||
            std::string_view(info.device_id.data, info.device_id.size) !=
                selected_id)
          continue;
        if (summary) {
          if (!summary->empty())
            summary->append(", ");
          summary->append(info.name.data, info.name.size);
        }
        if (detailed_chat_logging() || managed_log) {
          Json record{
              {"device_id", selected_id},
              {"device_name", std::string(info.name.data, info.name.size)},
              {"model_memory_limit_mib",
               effective.devices[selection].memory_limit_bytes / (1024 * 1024)},
              {"max_new_tokens", server.maximum_new_tokens},
              {"max_total_tokens", server.maximum_total_tokens}};
          if (effective.device_count > 1)
            record["selection_index"] = selection;
          if (selected_id.starts_with("vulkan:"))
            record["max_vram_mib"] = server.effective_maximum_vram_mib;
          if (server.gpu_only_physical_total_tokens)
            record["gpu_kv_pool_total_tokens"] =
                server.gpu_only_physical_total_tokens;
          emit_diagnostic_record("CHAT_DEVICE " + record.dump() + "\n");
          if (managed_log)
            selected_devices.push_back(std::move(record));
        }
        found = true;
        break;
      }
      if (!found)
        throw std::runtime_error("selected device is absent from inventory");
    }
    if (managed_log) {
      vulformer_model_info model{};
      model.struct_size = sizeof(model);
      model.api_version = VULFORMER_API_VERSION;
      if (vulformer_model_get_info(server.model, &model).code == VULFORMER_STATUS_OK)
        managed_log->system_field("model", {
            {"architecture", std::string_view(model.architecture.data, model.architecture.size)},
            {"format", std::string_view(model.format.data, model.format.size)},
            {"context_limit", model.context_limit}});
      managed_log->system_field("execution_devices", std::move(selected_devices));
    }
    if ((detailed_chat_logging() || managed_log) && has_vulkan_device) {
      vulformer_service_params params{};
      params.struct_size = sizeof(params);
      params.api_version = VULFORMER_API_VERSION;
      if (vulformer_service_get_effective_params(server.service, &params).code !=
          VULFORMER_STATUS_OK)
        throw std::runtime_error("effective service configuration unavailable");
      const auto banks = (params.experimental_features &
                          VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS) ? 2u : 1u;
      if (managed_log)
        managed_log->system_field("execution", {
            {"gpip_banks", banks}, {"prefill_route", params.prefill_experiment.selection},
            {"prefill_reader", params.prefill_experiment.compiled_reader},
            {"configured_physical_rows", params.physical_batch_token_limit},
            {"max_prefill_requests", params.maximum_prefill_requests}});
      std::ostringstream output;
      output << "CHAT_EFFECTIVE_GPIP banks=" << banks
             << " prefill_route=" << params.prefill_experiment.selection
             << " prefill_reader=" << params.prefill_experiment.compiled_reader
             << " configured_physical_rows=" << params.physical_batch_token_limit
             << " max_prefill_requests=" << params.maximum_prefill_requests << '\n';
      emit_diagnostic_record(output.str());
    }
  } catch (...) {
    if (summary)
      summary->clear();
    if (chat_logging)
      std::fputs("CHAT_CONFIGURATION diagnostic unavailable\n", stderr);
  }
}

struct Asset {
  std::string bytes;
  std::string content_type;
  std::string cache_control;
};

using Assets = std::map<std::string, Asset>;

std::string read_file(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open package file: " + path.string());
  input.seekg(0, std::ios::end);
  const auto end = input.tellg();
  if (end < 0)
    throw std::runtime_error("cannot size package file: " + path.string());
  const std::streamoff length = end;
  if (length < 0 ||
      static_cast<std::uintmax_t>(length) >
          std::numeric_limits<std::size_t>::max() ||
      static_cast<std::uintmax_t>(length) >
          static_cast<std::uintmax_t>(
              std::numeric_limits<std::streamsize>::max()))
    throw std::length_error("package file size is not representable: " +
                            path.string());
  std::string bytes(static_cast<std::size_t>(length), '\0');
  input.seekg(0, std::ios::beg);
  if (!bytes.empty())
    input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!input && !bytes.empty())
    throw std::runtime_error("cannot read package file: " + path.string());
  return bytes;
}

Json parse_unique_json(std::string_view bytes, std::size_t maximum_depth) {
  try {
    return vulformer::json::read(bytes, true,
                                 vulformer::json::ReadLimits(bytes.size(),
                                                             maximum_depth + 1,
                                                             bytes.size()));
  } catch (const vulformer::json::ReadError &error) {
    if (error.failure() == vulformer::json::ReadFailure::Malformed ||
        error.failure() == vulformer::json::ReadFailure::DuplicateKey)
      throw Json::parse_error::create(101, 0, "request body is not valid JSON",
                                      nullptr);
    throw;
  }
}

std::uint64_t parsed_u64(std::string_view text, std::string_view name,
                         bool require_positive) {
  std::uint64_t value = 0;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (text.empty() || result.ec != std::errc{} ||
      result.ptr != text.data() + text.size() ||
      (require_positive && value == 0))
    throw std::invalid_argument(
        std::string(name) + (require_positive
                                 ? " must be a positive unsigned 64-bit value"
                                 : " must be an unsigned 64-bit value"));
  return value;
}

std::uint64_t nonnegative_u64(std::string_view text, std::string_view name) {
  return parsed_u64(text, name, false);
}

std::uint64_t positive_u64(std::string_view text, std::string_view name) {
  return parsed_u64(text, name, true);
}

float sampling_float(std::string_view text, std::string_view name,
                     bool probability) {
  float value = 0.0f;
  const auto parsed =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (text.empty() || parsed.ec != std::errc{} ||
      parsed.ptr != text.data() + text.size() || !std::isfinite(value) ||
      (probability ? value <= 0.0f || value > 1.0f : value < 0.0f))
    throw std::invalid_argument(
        std::string(name) + " is out of range; expected a finite number " +
        (probability ? "greater than 0 and at most 1" : "at least 0"));
  return value;
}

std::int64_t nonzero_i64(std::string_view text, std::string_view name) {
  std::int64_t value = 0;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (text.empty() || result.ec != std::errc{} ||
      result.ptr != text.data() + text.size() || value == 0)
    throw std::invalid_argument(std::string(name) +
                                " must be a nonzero signed 64-bit value");
  return value;
}

std::uint64_t port_value(std::string_view text) {
  std::uint64_t value = 0;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (text.empty() || result.ec != std::errc{} ||
      result.ptr != text.data() + text.size() || value > 65535)
    throw std::invalid_argument("port must be between 0 and 65535; 0 selects a "
                                "free port automatically");
  return value;
}

// Describe the actual listener operation and OS error captured before socket
// cleanup. This only formats failure context; cpp-httplib still owns sockets.
std::string listener_failure_reason(std::string_view operation,
                                    std::string_view host, std::uint64_t port,
                                    int os_error) {
  std::ostringstream reason;
  reason << operation << " (--host '" << host << "', --port " << port << "): ";
  if (os_error)
    reason << std::error_code(os_error, std::generic_category()).message()
           << " (errno=" << os_error << "). ";
  else
    reason << "the operating system did not provide a specific error. ";
  return reason.str();
}

void print_usage(bool brief = false) {
  const Options defaults;
  // Align short forms and wrap long placement syntax onto its own line.
  // Descriptions use the actual option defaults instead of parallel literals.
  const auto option = [](std::string_view syntax,
                         std::string_view description) {
    std::cout << "  " << syntax;
    if (syntax.size() < 34)
      std::cout << std::string(36 - syntax.size(), ' ');
    else
      std::cout << "\n" << std::string(38, ' ');
    std::cout << description << '\n';
  };
  std::cout << "Usage: vulformer-server --model PATH [options] or --model-dir DIR [options]\n";
  const auto listen_options = [&] {
    option("--host 127.0.0.1|::1|0.0.0.0",
           "Default: 0.0.0.0 with --port, otherwise 127.0.0.1");
    std::cout << std::string(38, ' ') << kListenerAccess << '\n';
  };
  if (brief) {
    option("--help", "Show all options and available Vulkan devices");
    option("--model PATH", "Model file or directory to load at startup");
    option("--model-dir DIR", "Scan local models and allow starting unloaded");
    option("--device cpu|dvulkan:N|ivulkan:N|ovulkan:N",
           "Comma-separated GPUs; default: discrete Vulkan GPU, otherwise CPU");
    listen_options();
    option("--port PORT", "Default: " + std::to_string(defaults.port) +
                              "; 0 selects a free port");
    option("--max-vram-mib N[@SELECTOR]",
           "Cap VRAM in MiB. A negative value leaves that much free.");
    option("--max-ram-mib N", "RAM admission threshold (default: reserve 25%, 2-8 GiB).");
    option("--coding-playground", "Enable the browser coding agent and Run window in Chat");
    option("--gpu-admission reject|queue", "Reject (default) or queue requests when GPU capacity is low");
    option("--kv-storage auto|f32|q4|q8|q10", "KV cache format (default: auto)");
    option("--reasoning on|off", "Enable reasoning in supported chat templates (default: on)");
    option("--verbose 0|1",
           "Startup banner (default: 1; 0 suppresses the banner)");
    option("--log-dir PATH", "Store bounded diagnostic logs and the last abnormal run");
    option("--loglevel 0|1|2|3", "Log detail from request events (0) to GPU timings (3)");
    option("--check NAME", "Enable a runtime check. Use all for every check.");
    option("--trace prefill|chunks|kv|commands|all",
           "Enable diagnostic traces. Prefill needs logging at level 2 or 3.");
    std::cout << '\n';
    vulformer::application::print_vulkan_device_help(std::cout);
    return;
  }
  std::cout << "\nModel and execution:\n";
  option("--task generation|embedding|reranking|image-generation",
         "Model task (default: generation; image-generation uses a model directory and defaults to CPU)");
  option("--model PATH", "Model file or directory to load at startup");
  option("--model-dir DIR", "Scan recursively for local models. Omit --model to start unloaded.");
  option("--mmproj PATH", "Gemma 4 Unified image projector GGUF (CPU or one Vulkan GPU)");
  option("--mtp-device DEVICE", "MTP GPU; default: selected GPU with most free VRAM");
  option("--mtp-assistant PATH", "Matched Gemma 4 assistant GGUF or HF directory");
  option("--mtp-draft-tokens COUNT|auto|disable",
         "Draft depth (default: auto for an embedded predictor or a configured assistant). "
         "Use disable to turn MTP off.");
  option("--execution-backend auto|cpu|vulkan",
         "Default: auto (prefer discrete Vulkan GPU; otherwise CPU)");
  option("--device cpu|dvulkan:N|ivulkan:N|ovulkan:N",
         "Comma-separated GPUs (default: automatic for the backend)");
  option("--threads COUNT", "Worker threads (default: hardware threads (" +
                                std::to_string(defaults.threads) +
                                " on this machine))");
  option("--correctness", "Correctness mode (default: off / performance mode)");
  option("--cpu-gemm-input <auto|floating>",
         "CPU GEMM input (default: auto; floating disables VNNI)");

  std::cout << "\nServer and network:\n";
  listen_options();
  option("--port PORT", "0..65535 (default: " + std::to_string(defaults.port) +
                            "; 0 selects a free port)");
  option("--message-capacity COUNT",
         "Maximum chat messages (default: " +
             std::to_string(defaults.message_capacity) + ", renderer limit)");
  option("--api-key-file PATH",
         "Private provider-key JSON file; read once at startup (default: none)");

  option("--coding-playground", "Enable the browser coding agent and Run window in Chat");
  option("--search-provider none|serper",
         "Enable local-model web search (default: none; needs --api-key-file)");
  option("--search-endpoint URL",
         "Operator HTTP(S) search gateway/test endpoint (default: provider URL)");
  option("--search-max-calls COUNT",
         "Maximum outbound searches per answer (default: 8)");

  std::cout << "\nGPU placement and memory:\n";
  option("--gpu-device dvulkan:N|ivulkan:N|ovulkan:N",
         "Additional GPU; repeatable (default: none)");
  std::cout << "                                      Auto-balances "
               "layers/experts unless layer ranges are given\n";
  option("--cpu-layer-range BEGIN:END",
         "Half-open; COUNT means 0:COUNT; repeatable (default: none)");
  option("--cpu-expert-range LAYER:BEGIN:END",
         "CPU expert range; half-open, repeatable (default: none)");
  option("--gpu-layer-range BEGIN:END@dvulkan:N|ivulkan:N|ovulkan:N",
         "Half-open; COUNT@device means 0:COUNT@device; repeatable");
  option("--gpu-expert-range LAYER:BEGIN:END@dvulkan:N|ivulkan:N|ovulkan:N",
         "GPU expert range; half-open, repeatable (default: none)");
  option("--gpu-memory-mib COUNT",
         "Primary GPU model budget (default: device budget)");
  option("--gpu-memory-mib COUNT@SELECTOR",
         "Per-GPU model budget; repeatable (default: no override)");
  option("--max-vram-mib N",
         "Vulkan heap ceiling: positive = MiB cap, negative = MiB reserved");
  std::cout << "                                      Default: reserve up to "
               "512 MiB, at most 1/16 of budget\n";
  option("--max-vram-mib N@SELECTOR",
         "Repeatable override for dvulkan:N, ivulkan:N, or ovulkan:N\n"
         "                                      Example: --max-vram-mib -512@dvulkan:1");
  option("--layer-placement-vram-mib N@SELECTOR",
         "MiB budget for automatic layer placement only; repeatable (e.g. 14000@dvulkan:0)");
  option("--prefill-max-rows COUNT", "Maximum physical prefill rows (default: 512)");
  option("--max-ram-mib N", "MiB: positive = RSS ceiling, negative = RAM reserve (default: reserve 25%, 2-8 GiB)");
  option("--host-arena-mib N", "Total Vulkan host growth budget across GPUs (default: auto)");
  option("--prefill-min-rows COUNT", "Minimum physical prefill rows (default: up to 8)");
  option("--physical-rows COUNT", "Physical batch ceiling and default prefill maximum");

  std::cout << "\nKV cache:\n";
  option("--kv-placement cpu|gpu|adaptive|weight-aligned|weight-offload",
         "Default: adaptive. Moves KV between GPU memory and RAM.\n"
         "                                      Without layer rules, adaptive places the fewest necessary\n"
         "                                      trailing layers on the CPU at startup.\n"
         "                                      Weight-offload places whole layers and their KV together.");
  option("--gpu-admission reject|queue",
         "Reject (default) or queue requests in arrival order when GPU capacity is low.\n"
         "                                      Queue requires generation with --kv-placement gpu or adaptive.");
  option("--kv-storage auto|f32|q4|q8|q10",
         "KV format (default: auto = q10 in performance, f32 in correctness)");
  option("--kv-decode-headroom-tokens COUNT",
         "Best-effort GPU KV runway (default: " +
             std::to_string(defaults.kv_decode_headroom_tokens) + ")");
  option("--kv-gpu-pool-tokens COUNT",
         "GPU KV pool token capacity (default: 0 = maximum available)");

  std::cout << "\nSampling and token limits:\n";
  option("--reasoning on|off",
         "Default template reasoning for Chat (default: on; model must support it)");
  option("-n COUNT",
         "Maximum completion tokens (default: no explicit completion limit)");
  option("--max-tokens COUNT",
         "Prompt + completion token cap (default: model context)");
  std::cout << "                                      Mutually exclusive with "
               "-n; GPU-only KV also has a pool bound\n";
  option("--temperature VALUE",
         "Finite value >= 0 (default: model sampling settings)");
  option("--top-p VALUE",
         "Finite value in (0, 1] (default: model sampling settings)");
  option("--top-k COUNT", "0 disables (default: model sampling settings)");
  option("--seed INTEGER",
         "64-bit seed (text default: model setting or random; image-generation default: 0)");

  std::cout << "\nLogging and diagnostics:\n";
  option("--verbose 0|1",
         "Startup banner (default: 1; 0 keeps only ready JSON/errors)");
  option("--log FILE",
         "Single-file diagnostics, or stdout with - (default: disabled)");
  option("--top-logits-output FILE",
         "Create a JSONL file of the top three logits per generated token");
  option("--startup-cache-dir PATH",
         "Reuse Vulkan startup probes and GEMM measurements in PATH");
  option("--log-dir PATH", "Store bounded diagnostic logs and the last abnormal run");
  option("--log-max-size SIZE", "Runtime file size in bytes or K/M/G (default: 64M)");
  option("--log-max-files COUNT", "Total runtime files per run (default: 8)");
  option("--loglevel 0|1|2|3",
         "0: request lifecycle (default); 1: + KV/LRU every 5s; 2: full logs");
  std::cout << "                                      3: full logs + GPU kernel/queue timing every 5s\n";
  option("--check NAME",
         "Runtime checks, repeatable (all enables every check; available: " +
             vulformer::application::runtime_check_names_text() +
             "; default: off)");
  std::cout << "                                      Checks remain active in Release builds\n";
  option("--trace prefill|chunks|kv|commands|all",
         "Repeatable. chunks includes prefill, and all enables every trace.");
  std::cout << "                                      Prefill tracing uses --log or --log-dir and loglevel 2 or 3\n";
  option("--kernel-timing-capacity COUNT",
         "Diagnostic interval capacity (default: " +
             std::to_string(defaults.kernel_timing_capacity) +
             "; used at --loglevel 3)");

  std::cout << "\nStatus:\n";
  option("--status-period-ms COUNT",
         "Minimum milliseconds between Status refreshes (default: 1000)");
  option("--status-map-period-ms COUNT",
         "Minimum milliseconds between KV map refreshes (default: 5000)");

  std::cout << "\nExperimental settings (advanced):\n";
  option("--experiment NAME=VALUE", "Advanced setting; repeatable");
  std::cout
      << "  Attention: skv.split=auto|off|2|4|8|16|32\n"
         "             skv.min-visible-tokens=N, skv.tokens-per-partition=N\n"
         "             skv.max-partitions=N, skv.max-base-workgroups=N\n"
         "             kv.cpu-prefix-cache=off|on (shared prefixes for CPU generation; default off)\n"
         "             kv.vulkan-prefix-copy=off|on (one device, GPU-only KV; default off)\n"
         "             kv.maintenance-scope=auto|full-drain (default auto)\n"
         "             kv.relocation=on|off (GPU-only generation control; default on)\n"
         "             kv.gpu-admission-extra-tokens=N (queue forecast only; default: decode headroom)\n"
         "             kv.defer-new-starts-with-cpu-kv=off|on (adaptive KV; default off)\n"
         "             kv.anv-copy-workaround=off|on (Intel Mesa KV compaction; default on)\n"
         "             kv.relocation-plan=legacy|compressed (default compressed), kv.relocation-amplification-milli=N (default 2000), kv.defrag-scratch-mib=N (per-GPU KV defrag scratch; default 1)\n"
         "             kv.fixed-cpu-layers=N or "
         "kv.fixed-cpu-layer-range=BEGIN:END\n"
         "             Fixed CPU owners require adaptive KV\n"
         "  CPU:       cpu.avx512=off|on (allow AVX-512 dispatch; default on; startup only)\n"
         "  Reuse:     kcr.command-cache-entries=N (default: "
      << vulformer::application::kDefaultCommandCacheEntries << ")\n"
         "  Slots:     execution.slot-idle-seconds=N (default 60 seconds; N >= 1; reclaim one idle slot)\n"
         "  Responses: responses.retention-seconds=N (completed-response idle retention;\n"
         "             default 3600 seconds; N >= 1; active generation never expires)\n"
         "  MTP:       mtp.attention-rows=N (shared attention rows per execution slot; default 4)\n"
         "  Tuning:    tuning.gemm-budget-ms=N (GPU ms per device and quantized GEMM shape; "
         "0: default 500 ms)\n"
         "             kcr.capacity-pages=N (default: 8)\n"
         "  Placement: placement.forecast-requests=N (default 8; 0: default, "
         "1: bootstrap only; layer-placement forecast, not an admission limit)\n"
         "  Prefill:   pref.route=unified, pref.row-batch=off|on\n"
         "             pref.max-concurrency=N (0: no additional limit)\n"
         "             pref.separate-cpu-kv-cohorts=on|off (default on)\n"
         "  Decode:    decode.cohorts=grouped|devices (decode-only GPU KV; default grouped; devices requires separate CPU/GPU KV)\n"
         "             pref.cohort-floor=devices|devices-plus-one (prefill physical cohort target)\n"
         "             pref.input-conversion=auto|serial (wide Vulkan GEMM; default auto)\n"
         "             pref.tiled-input-conversion=auto|serial (tiled Vulkan GEMM; default auto)\n"
         "             pref.wavefront-inputs=off|on (host preparation; default on)\n"
         "             pref.reader=established|compiled\n"
         "  Pipeline:  gpip.banks=1|2, gpip.layer-composition=off|on\n"
         "             gpip.prefill-overlap=off|on (enabled options require "
         "two banks)\n\n";
  vulformer::application::print_vulkan_device_help(std::cout);
}

using vulformer::web_chat::LaunchDefaults;
Options arguments(int argc, char **argv, LaunchDefaults *saved = nullptr) {
  Options options;
  // Attach the original option/value to existing parser errors rather than
  // duplicating field validators or guessing which option failed later.
  const auto option_error = [](std::string_view option, std::string_view value,
                               std::string_view detail) {
    return std::invalid_argument(std::string(option) + " '" +
                                 std::string(value) +
                                 "': " + std::string(detail));
  };
  std::uint64_t placement_sequence = 0;
  bool host_explicit = false;
  bool port_explicit = false;
  bool diagnostic_limits_explicit = false;
  if (argc == 1) {
    print_usage(true);
    std::exit(0);
  }
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument(argv[index]);
    if (saved)
      saved->emplace_back(argument, std::nullopt);
    if (argument == "--help") {
      print_usage();
      std::exit(0);
    }
    if (argument == "--correctness") {
      options.correctness = true;
      continue;
    }
    if (argument == "--coding-playground") {
      options.coding_agent = true;
      continue;
    }
    if (argument == "--pref-trace") {
      options.prefill_trace = std::max(options.prefill_trace, 1U);
      continue;
    }
    if (argument == "--pref-trace-chunks") {
      options.prefill_trace = 2;
      continue;
    }
    const bool has_value = index + 1 < argc;
    const std::string_view value = has_value ? argv[++index] : "";
    if (saved)
      saved->back().second = value;
    bool recognized = true;
    try {
      if (argument == "--log") {
        if (value.empty() || (value.front() == '-' && value != "-"))
          throw std::invalid_argument("--log requires a file name or - for stdout");
        options.diagnostic_log.file = value;
      } else if (argument == "--top-logits-output") {
        if (value.empty() || value == "-" || value.starts_with("--"))
          throw std::invalid_argument("--top-logits-output requires a file name");
        options.top_logits_path = value;
      } else if (argument == "--trace") {
        if (value != "prefill" && value != "chunks" &&
            value != "kv" && value != "commands" && value != "all")
          throw std::invalid_argument("--trace needs prefill, chunks, kv, commands, or all");
        if (value == "kv" || value == "all")
          options.experiments.enable_kv_trace();
        options.command_trace |= value == "commands" || value == "all";
        if (value == "chunks" || value == "all")
          options.prefill_trace = 2;
        else if (value == "prefill")
          options.prefill_trace = std::max(options.prefill_trace, 1U);
      } else if (argument == "--startup-cache-dir") {
        if (value.empty() || value.starts_with("--"))
          throw std::invalid_argument("--startup-cache-dir requires a directory path");
        options.startup_cache_directory = value;
      } else if (argument == "--log-dir") {
        if (value.empty() || value.starts_with("--"))
          throw std::invalid_argument("--log-dir requires a directory path");
        options.diagnostic_log.directory = value;
      } else if (argument == "--log-max-size") {
        auto digits = value;
        std::uint64_t multiplier = 1;
        if (digits.ends_with("K") || digits.ends_with("M") || digits.ends_with("G")) {
          constexpr auto bytes_per_kib = DiagnosticLogOptions::bytes_per_mib / 1024;
          multiplier = digits.ends_with("K") ? bytes_per_kib
                       : digits.ends_with("M") ? DiagnosticLogOptions::bytes_per_mib
                       : DiagnosticLogOptions::bytes_per_mib * bytes_per_kib;
          digits.remove_suffix(1);
        }
        const auto bytes = vulformer::checked::try_multiply(
            positive_u64(digits, "runtime log file size"), multiplier);
        if (!bytes)
          throw std::invalid_argument("runtime log file size is too large");
        options.diagnostic_log.file_bytes = bytes.value();
        diagnostic_limits_explicit = true;
      } else if (argument == "--log-max-files") {
        options.diagnostic_log.file_count = positive_u64(value, "runtime log file count");
        diagnostic_limits_explicit = true;
      } else if (argument == "--loglevel") {
        const auto level = nonnegative_u64(value, "log level");
        if (level > 3)
          throw std::invalid_argument("log level must be 0, 1, 2 or 3");
        options.log_level = static_cast<std::uint32_t>(level);
      } else if (argument == "--status-period-ms" || argument == "--status-map-period-ms") {
        const auto period = nonnegative_u64(value, "Status interval in milliseconds");
        if (!period || period > std::numeric_limits<int>::max())
          throw std::invalid_argument("Status interval must be a positive millisecond count at most INT_MAX");
        auto &destination = argument == "--status-period-ms"
                                ? options.status_period : options.status_map_period;
        destination = std::chrono::milliseconds(period);
      } else if (argument == "--check") {
        vulformer::application::add_runtime_check(options.checks, value);
      } else if (argument == "--api-key-file") {
        if (value.empty() || value.front() == '-')
          throw std::invalid_argument("--api-key-file requires a file name");
        options.api_key_file = value;
      } else if (argument == "--search-provider") {
        if (value != "none" && value != "serper")
          throw std::invalid_argument("--search-provider must be none or serper");
        options.search_provider = value;
      } else if (argument == "--search-endpoint") {
        if (value.empty()) throw std::invalid_argument("--search-endpoint requires a URL");
        options.search_endpoint = value;
      } else if (argument == "--search-max-calls") {
        const auto count = positive_u64(value, "search call budget");
        if (count > 65535)
          throw std::invalid_argument("--search-max-calls must be between 1 and 65535 (native tool-call limit)");
        options.search_max_calls = static_cast<std::uint32_t>(count);
      } else if (argument == "--model")
        options.model = value;
      else if (argument == "--model-dir") {
        if (value.empty() || value.starts_with("--"))
          throw std::invalid_argument("expected a model directory");
        options.model_dir = value;
      }
      else if (argument == "--mmproj")
        options.image_projector = value;
      else if (argument == "--mtp-assistant") {
        if (value.empty() || value.starts_with("--"))
          throw std::invalid_argument("expected an assistant model path");
        options.mtp_assistant = value;
      }
      else if (argument == "--mtp-device")
        options.mtp_device = value;
      else if (argument == "--mtp-draft-tokens") {
        if (value == "auto") options.mtp_draft_tokens = VULFORMER_MTP_DRAFT_TOKENS_AUTO;
        else if (value == "disable") options.mtp_draft_tokens = 0;
        else {
          const auto count = positive_u64(value, "MTP draft token count");
          if (count == VULFORMER_MTP_DRAFT_TOKENS_AUTO)
            throw std::invalid_argument("MTP draft token count is out of range");
          options.mtp_draft_tokens = count;
        }
      }
      else if (argument == "--execution-backend")
        options.backend = value;
      else if (argument == "--task") {
        if (value != "generation" && value != "embedding" &&
            value != "reranking" && value != "image-generation")
          throw std::invalid_argument(
              "expected generation, embedding, reranking, or image-generation");
        options.task = value;
      } else if (argument == "--cpu-gemm-input") {
        if (value == "auto")
          options.cpu_gemm_input = VULFORMER_CPU_GEMM_INPUT_AUTO;
        else if (value == "floating")
          options.cpu_gemm_input = VULFORMER_CPU_GEMM_INPUT_FLOATING;
        else
          throw std::invalid_argument(
              "--cpu-gemm-input must be auto or floating");
      } else if (argument == "--device") {
        const auto devices = vulformer::application::parse_device_list(value);
        if (!devices)
          throw std::invalid_argument(
              "expected cpu or comma-separated GPU selectors (dvulkan:N, "
              "ivulkan:N, ovulkan:N)");
        options.device = devices->front();
        options.gpu_devices.insert(options.gpu_devices.end(),
                                   devices->begin() + 1, devices->end());
      } else if (argument == "--gpu-device")
        options.gpu_devices.push_back(value);
      else if (argument == "--kv-storage") {
        if (value == "auto")
          options.kv_storage_mode = VULFORMER_KV_STORAGE_AUTO;
        else if (value == "f32")
          options.kv_storage_mode = VULFORMER_KV_STORAGE_F32;
        else if (value == "q8")
          options.kv_storage_mode = VULFORMER_KV_STORAGE_Q8_32_F32;
        else if (value == "q10")
          options.kv_storage_mode = VULFORMER_KV_STORAGE_Q10_32_F32;
        else if (value == "q4")
          options.kv_storage_mode = VULFORMER_KV_STORAGE_Q4_16_F16;
        else
          throw std::invalid_argument(
              "--kv-storage must be auto, f32, q4, q8, or q10");
      } else if (argument == "--gpu-admission") {
        options.experiments.set_gpu_admission(value);
      } else if (argument == "--kv-placement") {
        const auto placement =
            vulformer::application::parse_kv_placement(value);
        if (!placement)
          throw std::invalid_argument(
              "KV placement must be cpu, gpu, adaptive, weight-aligned, or weight-offload");
        options.kv_placement = *placement;
        options.kv_placement_explicit = true;
      } else if (argument == "--cpu-layer-range" ||
                 argument == "--cpu-expert-range") {
        auto placement = vulformer::application::parse_cpu_placement(
            value, argument == "--cpu-expert-range");
        if (!placement)
          throw std::invalid_argument(
              std::string("invalid CPU placement range; expected ") +
              (argument == "--cpu-expert-range" ? "LAYER:BEGIN:END"
                                                : "BEGIN:END or COUNT") +
              " with BEGIN < END");
        placement->sequence = ++placement_sequence;
        options.cpu_placements.push_back(*placement);
      } else if (argument == "--gpu-layer-range" ||
                 argument == "--gpu-expert-range") {
        auto placement = vulformer::application::parse_gpu_placement(
            value, argument == "--gpu-expert-range");
        if (!placement)
          throw std::invalid_argument(
              std::string("invalid GPU placement range; expected ") +
              (argument == "--gpu-expert-range" ? "LAYER:BEGIN:END"
                                                : "BEGIN:END or COUNT") +
              "@dvulkan:N|ivulkan:N|ovulkan:N with BEGIN < END");
        placement->range.sequence = ++placement_sequence;
        options.gpu_placements.push_back(*placement);
      } else if (argument == "--gpu-memory-mib" ||
                 argument == "--layer-placement-vram-mib") {
        const auto at = value.find('@');
        const auto mib =
            positive_u64(value.substr(0, at), "GPU memory limit in MiB");
        if (mib > std::numeric_limits<std::uint64_t>::max() / (1024 * 1024))
          throw std::invalid_argument("GPU memory limit overflows bytes");
        if (at == std::string_view::npos) {
          if (argument == "--layer-placement-vram-mib")
            throw std::invalid_argument("--layer-placement-vram-mib requires N@SELECTOR");
          options.gpu_memory_limit_bytes = mib * 1024 * 1024;
        } else {
          const auto selector = value.substr(at + 1);
          if (!vulformer::application::is_explicit_vulkan_selector(selector))
            throw std::invalid_argument(
                "GPU memory override requires dvulkan:N, ivulkan:N, or "
                "ovulkan:N");
          auto &limits = argument == "--gpu-memory-mib"
              ? options.gpu_memory_limits : options.layer_placement_limits;
          limits.push_back({selector, mib * 1024 * 1024});
        }
      } else if (argument == "--host") {
        options.host = value;
        host_explicit = true;
      } else if (argument == "--kv-decode-headroom-tokens")
        options.kv_decode_headroom_tokens =
            nonnegative_u64(value, "KV decode headroom token count");
      else if (argument == "--kv-gpu-pool-tokens")
        options.kv_gpu_pool_tokens =
            nonnegative_u64(value, "GPU KV pool token count");
      else if (argument == "--experiment")
        options.experiments.apply(value);
      else if (argument == "--port") {
        options.port = port_value(value);
        port_explicit = true;
      } else if (argument == "--verbose") {
        const auto level = nonnegative_u64(value, "verbosity");
        if (level > 1)
          throw std::invalid_argument("verbosity must be 0 or 1");
        options.verbosity = static_cast<std::uint32_t>(level);
      } else if (argument == "--threads")
        options.threads = positive_u64(value, "thread count");
      else if (argument == "--physical-rows")
        options.physical_rows = positive_u64(value, "physical row count");
      else if (argument == "--max-ram-mib") {
        const auto parsed = vulformer::parse_ram_limit(value);
        if (!parsed)
          throw std::invalid_argument("invalid --max-ram-mib value");
        options.max_ram_mib = *parsed;
      } else if (argument == "--host-arena-mib") {
        options.host_arena_mib = positive_u64(value, "host arena budget in MiB");
        if (options.host_arena_mib > std::numeric_limits<std::uint64_t>::max() / (1024 * 1024))
          throw std::invalid_argument("host arena budget overflows bytes");
      } else if (argument == "--prefill-min-rows")
        options.prefill_min_rows = positive_u64(value, "minimum prefill row count");
      else if (argument == "--prefill-max-rows")
        options.prefill_max_rows = positive_u64(value, "maximum prefill row count");
      else if (argument == "--kernel-timing-capacity") {
        options.kernel_timing_capacity =
            positive_u64(value, "kernel timing capacity");
        if (options.kernel_timing_capacity > 1048576)
          throw std::invalid_argument(
              "kernel timing capacity exceeds 1048576 intervals");
      } else if (argument == "--max-vram-mib") {
        const auto at = value.find('@');
        const auto mib = nonzero_i64(value.substr(0, at), "VRAM limit in MiB");
        if (at == std::string_view::npos) {
          options.maximum_vram_mib = mib;
        } else {
          const auto selector = value.substr(at + 1);
          if (!vulformer::application::is_explicit_vulkan_selector(selector))
            throw std::invalid_argument(
                "VRAM override requires dvulkan:N, ivulkan:N, or ovulkan:N");
          options.device_vram_limits.push_back({selector, mib});
        }
      } else if (argument == "--message-capacity")
        options.message_capacity = positive_u64(value, "CHAT message capacity");
      else if (argument == "-n")
        options.maximum_new_tokens =
            positive_u64(value, "maximum new token count");
      else if (argument == "--max-tokens")
        options.maximum_total_tokens =
            positive_u64(value, "maximum total token budget");
      else if (argument == "--temperature")
        options.temperature = sampling_float(value, "temperature", false);
      else if (argument == "--reasoning") {
        if (value == "on")
          options.thinking_mode = VULFORMER_CHAT_THINKING_ENABLED;
        else if (value == "off")
          options.thinking_mode = VULFORMER_CHAT_THINKING_DISABLED;
        else
          throw std::invalid_argument("reasoning must be on or off");
      } else if (argument == "--top-p")
        options.top_p = sampling_float(value, "top-p", true);
      else if (argument == "--top-k") {
        const auto count = nonnegative_u64(value, "top-k");
        if (count > std::numeric_limits<int>::max())
          throw std::invalid_argument("top-k is out of range");
        options.top_k = static_cast<int>(count);
      } else if (argument == "--seed")
        options.seed = nonnegative_u64(value, "seed");
      else {
        recognized = false;
        throw std::invalid_argument("unknown option: " + std::string(argument) +
                                    "; use --help to list supported options");
      }
      if (!has_value)
        throw std::invalid_argument("value is missing");
      if (value.empty())
        throw std::invalid_argument("value must not be empty");
    } catch (const std::invalid_argument &error) {
      if (!recognized)
        throw;
      if (!has_value)
        throw std::invalid_argument("missing value for " +
                                    std::string(argument) +
                                    "; see --help for the required value");
      throw option_error(argument, value, error.what());
    }
  }
  if (options.model.empty() && options.model_dir.empty())
    throw std::invalid_argument("--model is required unless --model-dir is set; use --model PATH to "
                                "select a model file or directory");
  const bool directory_logging = !options.diagnostic_log.directory.empty();
  if (directory_logging && options.diagnostic_log.file)
    throw std::invalid_argument("select one log destination with --log or --log-dir");
  if (options.top_logits_path && options.task != "generation")
    throw std::invalid_argument("--top-logits-output requires --task generation");
  if (options.top_logits_path == options.diagnostic_log.file && options.top_logits_path)
    throw std::invalid_argument("--top-logits-output and --log need distinct files");
  if (!directory_logging && diagnostic_limits_explicit)
    throw std::invalid_argument("--log-max-size and --log-max-files require --log-dir");
  if (options.prefill_trace && !options.diagnostic_log.file && !directory_logging)
    throw std::invalid_argument("prefill tracing requires --log FILE or --log-dir PATH");
  if (options.log_level == 3 && !options.diagnostic_log.file && !directory_logging)
    throw std::invalid_argument("--loglevel 3 requires --log FILE (or --log -) or --log-dir PATH");
  if (options.prefill_trace && options.log_level < 2)
    throw std::invalid_argument("prefill tracing requires --loglevel 2 or 3");
  for (const auto &placement : options.gpu_placements)
    if (!vulformer::application::is_explicit_vulkan_selector(
            placement.device_id))
      throw std::invalid_argument(
          "GPU placement requires dvulkan:N, ivulkan:N, or ovulkan:N");
  if (options.experiments.gpu_admission_extra_specified() &&
      !options.experiments.queue_gpu_admission())
    throw std::invalid_argument("kv.gpu-admission-extra-tokens requires --gpu-admission queue");
  if (options.experiments.queue_gpu_admission() &&
      (options.task != "generation" ||
       (options.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY &&
        options.kv_placement != VULFORMER_KV_PLACEMENT_ADAPTIVE)))
    throw std::invalid_argument(
        "--gpu-admission queue requires --kv-placement gpu or adaptive and generation");
  if (!options.experiments.kv_relocation() &&
      (options.task != "generation" || options.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY))
    throw std::invalid_argument("kv.relocation=off requires --kv-placement gpu and generation");
  if (options.maximum_new_tokens && options.maximum_total_tokens)
    throw std::invalid_argument("-n and --max-tokens are mutually exclusive");
  if (!options.image_projector.empty() && options.task != "generation")
    throw std::invalid_argument("--mmproj requires --task generation");
  if (options.mtp_draft_tokens != 0) {
    if (!options.mtp_assistant.empty() && options.task != "generation")
      throw std::invalid_argument("--mtp-assistant requires --task generation");
    if (!options.mtp_device.empty() && options.mtp_assistant.empty())
      throw std::invalid_argument("--mtp-device requires --mtp-assistant");
    if (options.mtp_draft_tokens && options.task != "generation")
      throw std::invalid_argument("--mtp-draft-tokens requires --task generation");
  }
  if (options.coding_agent && options.task != "generation")
    throw std::invalid_argument("--coding-playground requires --task generation");
  if (options.task != "generation" &&
      (options.maximum_new_tokens || options.maximum_total_tokens ||
       options.temperature || options.top_p || options.top_k ||
       (options.seed && !options.image_generation()) ||
       options.search_provider != "none"))
    throw std::invalid_argument(
        "generation limits, sampling and Web search require --task generation");
  if (options.image_generation() &&
      (!options.cpu_placements.empty() || !options.gpu_placements.empty() ||
       !options.gpu_devices.empty() || options.maximum_vram_mib ||
       !options.device_vram_limits.empty() || !options.layer_placement_limits.empty() ||
       options.gpu_memory_limit_bytes || !options.gpu_memory_limits.empty() ||
       options.physical_rows || options.prefill_min_rows || options.prefill_max_rows ||
       options.kv_placement_explicit ||
       options.kv_gpu_pool_tokens))
    throw std::invalid_argument(
        "--task image-generation uses one execution device and its prepared workspace; "
        "layer placement, transformer GPU budgets, physical rows and KV options require a text model");
  if (options.backend != "auto" && options.backend != "cpu" &&
      options.backend != "vulkan")
    throw option_error("--execution-backend", options.backend,
                       "execution backend must be auto, cpu, or vulkan");
  if (!options.cpu_placements.empty() || !options.gpu_placements.empty() ||
      !options.gpu_devices.empty() || options.gpu_memory_limit_bytes ||
      !options.gpu_memory_limits.empty() || !options.layer_placement_limits.empty()) {
    if (options.backend == "cpu" ||
        (options.device && *options.device == "cpu"))
      throw std::invalid_argument(
          options.maximum_vram_mib ? "--max-vram-mib requires a Vulkan device; "
                                     "--execution-backend/--device selected CPU"
                                   : "CPU/GPU placement and GPU model budget "
                                     "require a Vulkan device");
    if (options.backend == "auto")
      options.backend = "vulkan";
  }
  if (options.maximum_vram_mib &&
      (options.backend == "cpu" ||
       (options.device && *options.device == "cpu")))
    throw option_error(
        "--max-vram-mib", std::to_string(*options.maximum_vram_mib),
        "--max-vram-mib requires a Vulkan device; CPU was explicitly selected");
  if (!options.device_vram_limits.empty() &&
      (options.backend == "cpu" || (options.device && *options.device == "cpu")))
    throw std::invalid_argument("--max-vram-mib requires a Vulkan device");
  for (const auto device : options.gpu_devices)
    if (!vulformer::application::is_explicit_vulkan_selector(device))
      throw option_error(
          "--gpu-device", device,
          "--gpu-device requires dvulkan:N, ivulkan:N, or ovulkan:N");
  options.auto_balance_selected_gpus =
      (!options.gpu_devices.empty() || !options.gpu_placements.empty()) &&
      std::none_of(options.gpu_placements.begin(), options.gpu_placements.end(),
                   [](const auto &placement) {
                     return placement.range.kind !=
                            VULFORMER_PLACEMENT_EXPERT_RANGE;
                   });
  if (options.device) {
    if (options.device->starts_with("vulkan:"))
      throw option_error("--device", *options.device,
                         "choose an explicit Vulkan device class: dvulkan:N, "
                         "ivulkan:N, or ovulkan:N");
    const bool cpu_device = *options.device == "cpu";
    const bool vulkan_device =
        vulformer::application::is_explicit_vulkan_selector(*options.device);
    if ((options.backend == "cpu" && !cpu_device) ||
        (options.backend == "vulkan" && !vulkan_device) ||
        (options.backend == "auto" && !cpu_device && !vulkan_device))
      throw option_error(
          "--device", *options.device,
          "execution device does not match the selected backend '" +
              options.backend +
              "'; use cpu with the CPU backend "
              "or dvulkan:N|ivulkan:N|ovulkan:N with Vulkan");
  }
  // Explicit --host always wins, regardless of option ordering. An explicitly
  // selected port alone chooses wildcard IPv4; omission of both stays local.
  if (port_explicit && !host_explicit)
    options.host = "0.0.0.0";
  if (options.host != "127.0.0.1" && options.host != "::1" &&
      options.host != "0.0.0.0")
    throw option_error(
        "--host", options.host,
        "vulformer-server accepts only 127.0.0.1, ::1, or 0.0.0.0");
  const auto rows = vulformer::application::resolve_physical_rows(
      options.physical_rows.value_or(0), options.prefill_min_rows, options.prefill_max_rows);
  options.physical_rows = rows.physical;
  options.prefill_min_rows = rows.prefill_minimum;
  options.prefill_max_rows = rows.prefill_maximum;
  return options;
}

Assets load_assets(const fs::path &root) {
  if (fs::is_symlink(fs::symlink_status(root)))
    throw std::runtime_error("static root must not be a symlink");
  const auto resolved_root = fs::canonical(root);
  if (!fs::is_directory(resolved_root))
    throw std::runtime_error("static root is not a directory");

  const auto manifest_path = resolved_root / kAssetManifestName;
  if (fs::is_symlink(fs::symlink_status(manifest_path)) ||
      !fs::is_regular_file(manifest_path))
    throw std::runtime_error("static asset manifest is missing or symbolic");
  const auto manifest_bytes = read_file(manifest_path);
  const auto manifest_identity = vulformer::digest::lowercase_hex(
      vulformer::digest::sha256(manifest_bytes));
  if (manifest_identity != kAssetManifestSha256)
    throw std::runtime_error(
        "static asset manifest identity differs from this build: '" +
        manifest_path.string() + "'; expected_sha256=" +
        std::string(kAssetManifestSha256) + "; actual_sha256=" +
        manifest_identity +
        ". The executable and Web assets do not match; update them together. "
        "For a build tree, run 'cmake --build <build-directory> --target "
        "api1_runtime_composition'; for an installed copy, reinstall the "
        "executable and assets from the same build.");
  const auto manifest = parse_unique_json(manifest_bytes, 8);
  const std::set<std::string> manifest_keys{"version", "source", "dependencies",
                                            "assets"};
  if (!manifest.is_object() || manifest.size() != manifest_keys.size() ||
      !std::all_of(manifest_keys.begin(), manifest_keys.end(),
                   [&](const auto &key) { return manifest.contains(key); }) ||
      manifest.at("version") != 1 || !manifest.at("assets").is_array())
    throw std::runtime_error("static asset manifest shape is invalid");

  struct Definition {
    std::string route;
    std::string relative;
    std::uint64_t size;
    std::string digest;
    std::string content_type;
    std::string cache_control;
  };
  std::vector<Definition> definitions;
  std::set<std::string> expected_files{std::string(kAssetManifestName)};
  for (const auto &entry : manifest.at("assets")) {
    const std::set<std::string> keys{"route",  "path",        "size",
                                     "sha256", "contentType", "cacheControl"};
    if (!entry.is_object() || entry.size() != keys.size() ||
        !std::all_of(keys.begin(), keys.end(),
                     [&](const auto &key) { return entry.contains(key); }))
      throw std::runtime_error("static asset entry shape is invalid");
    Definition value{entry.at("route").get<std::string>(),
                     entry.at("path").get<std::string>(),
                     entry.at("size").get<std::uint64_t>(),
                     entry.at("sha256").get<std::string>(),
                     entry.at("contentType").get<std::string>(),
                     entry.at("cacheControl").get<std::string>()};
    const fs::path relative(value.relative);
    const bool content_type = value.content_type == "text/html" ||
                              value.content_type == "text/css" ||
                              value.content_type == "text/javascript" ||
                              value.content_type == "application/json";
    const bool digest =
        value.digest.size() == 64 &&
        std::all_of(value.digest.begin(), value.digest.end(), [](char c) {
          return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        });
    if (value.route.empty() || value.route.front() != '/' ||
        value.route.find_first_of("?#") != std::string::npos ||
        !std::all_of(value.route.begin(), value.route.end(),
                     [](unsigned char c) { return c < 0x80; }) ||
        value.relative.empty() || relative.is_absolute() ||
        relative.lexically_normal().generic_string() != value.relative ||
        value.relative.find("..") != std::string::npos || value.size == 0 ||
        !digest || !content_type || value.cache_control != "no-cache" ||
        !expected_files.insert(value.relative).second)
      throw std::runtime_error("static asset entry value is invalid");
    definitions.push_back(std::move(value));
  }

  std::set<std::string> actual_files;
  for (const auto &entry : fs::recursive_directory_iterator(resolved_root)) {
    if (fs::is_symlink(entry.symlink_status()))
      throw std::runtime_error("static asset inventory contains a symlink");
    if (entry.is_regular_file())
      actual_files.insert(
          fs::relative(entry.path(), resolved_root).generic_string());
  }
  if (actual_files != expected_files)
    throw std::runtime_error(
        "static asset inventory differs from the reviewed package");

  Assets assets;
  for (const auto &definition : definitions) {
    const auto path = fs::canonical(resolved_root / definition.relative);
    auto relative = fs::relative(path, resolved_root).generic_string();
    if (relative != definition.relative ||
        fs::is_symlink(fs::symlink_status(path)) || !fs::is_regular_file(path))
      throw std::runtime_error("static asset escapes the configured root");
    auto bytes = read_file(path);
    if (bytes.size() != definition.size ||
        vulformer::digest::lowercase_hex(vulformer::digest::sha256(bytes)) !=
            definition.digest)
      throw std::runtime_error(
          "static asset identity differs from the manifest");
    if (definition.route == "/" || definition.route == "/status") {
      const auto identity = vulformer::application::build_identity;
      const bool release = !vulformer::application::release_version.empty();
      const bool modified = vulformer::application::build_source_modified > 0;
      const auto full = std::string(identity) + (modified ? " (modified source)" : "");
      const auto label = release ? full : "commit " + std::string(identity.substr(0, 9)) +
                                           (modified ? "*" : "");
      for (const auto &[marker, value] : {
               std::pair<std::string_view, std::string_view>{
                   "__VULFORMER_BUILD_COMMIT__", full},
               {"commit __VULFORMER_BUILD_COMMIT_SHORT__", label}}) {
        const auto at = bytes.find(marker);
        if (at == std::string::npos)
          throw std::runtime_error("HTML asset is missing its build commit marker");
        bytes.replace(at, marker.size(), value);
      }
    }
    if (!assets
             .emplace(definition.route,
                      Asset{std::move(bytes), definition.content_type,
                            definition.cache_control})
             .second)
      throw std::runtime_error("static asset routes must be unique");
  }
  return assets;
}

std::string status_reason(const VulformerChatNativeStatus &status) {
  const auto end =
      std::find(std::begin(status.reason), std::end(status.reason), '\0');
  return std::string(std::begin(status.reason), end);
}

void require_status(std::int32_t returned,
                    const VulformerChatNativeStatus &status) {
  if (returned != status.code)
    throw std::runtime_error(
        "native CHAT adapter returned inconsistent status");
  if (status.code != VULFORMER_STATUS_OK)
    throw std::runtime_error(status_reason(status).empty()
                                 ? "native CHAT operation failed"
                                 : status_reason(status));
}

struct NativeServerDeleter {
  void operator()(VulformerChatNativeServer *owner) const noexcept {
    if (!owner)
      return;
    VulformerChatNativeStatus status{};
    (void)vulformer_chat_native_server_close(owner, &status);
  }
};

struct NativeRequestDeleter {
  void operator()(VulformerChatNativeRequest *owner) const noexcept {
    if (!owner)
      return;
    if (!owner->request) {
      delete owner;
      return;
    }
    VulformerChatNativeStatus status{};
    (void)vulformer_chat_native_request_cancel_drain_release(owner, &status);
  }
};

using NativeRequestOwner =
    std::unique_ptr<VulformerChatNativeRequest, NativeRequestDeleter>;
struct NativeResultDeleter {
  void operator()(vulformer_result *value) const noexcept {
    if (value)
      (void)vulformer_result_free(value);
  }
};
using NativeResultOwner =
    std::unique_ptr<vulformer_result, NativeResultDeleter>;
enum class NumericalFormat { EmbeddingsFloat, EmbeddingsBase64, Score, Rerank };

std::runtime_error initialization_failure(const Options &options,
                                          const std::string &reason) {
  return std::runtime_error(
      "cannot initialize model '" + options.model + "' on device '" +
      options.device.value_or("automatic") + "' (backend " +
      options.backend + "):\n" +
      (reason.empty() ? "native CHAT server construction failed" : reason));
}

class NativeServer {
public:
  NativeServer(const Options &options, std::shared_ptr<ChatTopLogitsOutput> &logits) {
    VulformerChatNativeConfig config{};
    config.version = kAdapterVersion;
    config.model_path = options.model.data();
    config.model_path_size = options.model.size();
    config.image_projector_path = options.image_projector;
    if (options.task == "generation" && options.mtp_draft_tokens != 0) {
      config.mtp_assistant_path = options.mtp_assistant;
      config.mtp_draft_tokens = options.mtp_draft_tokens.value_or(VULFORMER_MTP_DRAFT_TOKENS_AUTO);
      config.mtp_device = options.mtp_device;
    }
    config.mtp_attention_rows = options.experiments.mtp_attention_rows();
    config.device_id = options.device ? options.device->data() : nullptr;
    config.device_id_size = options.device ? options.device->size() : 0;
    config.backend = options.backend == "auto"  ? 0
                     : options.backend == "cpu" ? 1
                                                : 2;
    config.worker_count = options.threads;
    config.request_capacity = options.initial_request_slots();
    config.message_capacity = options.message_capacity;
    config.search_enabled = options.search_provider != "none";
    config.task_kind = options.task == "embedding" ? VULFORMER_TASK_EMBEDDING
                       : options.task == "reranking"
                           ? VULFORMER_TASK_RERANKING
                           : VULFORMER_TASK_TEXT_GENERATION;
    config.thinking_mode = options.thinking_mode;
    config.shared_logits = logits;
    if (options.top_logits_path)
      config.top_logits_path = *options.top_logits_path;
    config.maximum_new_tokens = options.maximum_new_tokens.value_or(0);
    config.maximum_total_tokens = options.maximum_total_tokens.value_or(0);
    config.physical_rows = *options.physical_rows;
    config.prefill_min_rows = options.prefill_min_rows;
    config.prefill_max_rows = options.prefill_max_rows;
    config.pipeline_experiment_explicit =
        options.experiments.pipeline_was_specified();
    config.maximum_vram_mib = options.maximum_vram_mib.value_or(0);
    config.device_vram_limits = options.device_vram_limits;
    config.layer_placement_limits = options.layer_placement_limits;
    config.use_default_vram_ceiling = !options.maximum_vram_mib;
    config.gpu_memory_limit_bytes = options.gpu_memory_limit_bytes.value_or(0);
    config.gpu_memory_limits = options.gpu_memory_limits.empty()
                                   ? nullptr
                                   : options.gpu_memory_limits.data();
    config.gpu_memory_limit_count = options.gpu_memory_limits.size();
    config.cpu_placements = options.cpu_placements.empty()
                                ? nullptr
                                : options.cpu_placements.data();
    config.cpu_placement_count = options.cpu_placements.size();
    config.gpu_placements = options.gpu_placements.empty()
                                ? nullptr
                                : options.gpu_placements.data();
    config.gpu_placement_count = options.gpu_placements.size();
    config.gpu_devices =
        options.gpu_devices.empty() ? nullptr : options.gpu_devices.data();
    config.gpu_device_count = options.gpu_devices.size();
    config.auto_balance_selected_gpus = options.auto_balance_selected_gpus;
    config.kv_placement = options.kv_placement;
    config.kv_storage_mode = options.kv_storage_mode;
    config.kv_decode_headroom_tokens = options.kv_decode_headroom_tokens;
    config.kv_gpu_pool_tokens = options.kv_gpu_pool_tokens;
    config.split_kv_experiment = options.experiments.split_kv();
    config.maximum_prefill_requests = options.experiments.max_prefill_requests();
    config.execution_slot_idle_seconds = options.experiments.execution_slot_idle_seconds();
    config.gpu_placement_forecast_requests =
        options.experiments.gpu_placement_forecast_requests();
    config.kv_command_capacity_granularity_pages =
        options.experiments.kv_command_capacity_granularity_pages();
    config.kv_fixed_cpu_layer_prefix =
        options.experiments.kv_fixed_cpu_layer_prefix();
    config.kv_fixed_cpu_layer_begin =
        options.experiments.kv_fixed_cpu_layer_begin();
    config.kv_fixed_cpu_layer_end =
        options.experiments.kv_fixed_cpu_layer_end();
    config.cpu_prefix_cache = options.experiments.cpu_prefix_cache();
    config.vulkan_prefix_copy = options.experiments.vulkan_prefix_copy();
    config.anv_copy_workaround = options.experiments.anv_copy_workaround();
    config.full_drain_repair = options.experiments.full_drain_repair();
    config.kv_relocation = options.experiments.kv_relocation();
    config.host_arena_bytes = options.host_arena_mib * 1024 * 1024;
    config.kv_defrag_scratch_bytes = options.experiments.kv_defrag_scratch_bytes();
    config.relocation_plan = options.experiments.relocation_plan();
    config.relocation_amplification = options.experiments.relocation_amplification();
    config.gemm_command_cache_entries = options.experiments.gemm_command_cache_entries();
    config.gemm_tuning_budget_ms = options.experiments.gemm_tuning_budget_ms();
    std::string startup_cache_directory;
    if (options.startup_cache_directory) {
      const auto identity = vulformer::application::build_identity;
      const auto key = vulformer::digest::lowercase_hex(vulformer::digest::sha256(identity));
      startup_cache_directory = (fs::absolute(*options.startup_cache_directory) / key).string();
      config.startup_cache_directory = startup_cache_directory.c_str();
    }
    config.attention_command_cache_entries = options.experiments.attention_command_cache_entries();
    config.prefill_experiment = options.experiments.prefill();
    config.gpip_experiment = options.experiments.gpip();
    config.gpip_prefill_overlap = options.experiments.gpip_prefill_overlap();
    config.extra_prefill_cohort_budget = options.experiments.extra_prefill_cohort_budget();
    config.defer_new_starts_with_cpu_kv = options.experiments.defer_new_starts_with_cpu_kv();
    config.separate_cpu_kv_cohorts = options.experiments.separate_cpu_kv_cohorts();
    config.spread_decode_only_cohorts =
        options.experiments.spread_decode_only_cohorts();
    if (options.experiments.queue_gpu_admission())
      config.gpu_admission_extra_tokens = options.experiments.gpu_admission_extra_tokens(
          options.kv_decode_headroom_tokens);
    config.wait_for_gpu_kv_admission =
        options.experiments.queue_gpu_admission() &&
        options.kv_placement == VULFORMER_KV_PLACEMENT_ADAPTIVE;
    config.serial_prefill_input_conversion =
        options.experiments.serial_prefill_input_conversion();
    config.serial_tiled_prefill_input_conversion =
        options.experiments.serial_tiled_prefill_input_conversion();
    config.wavefront_ahead_inputs = options.experiments.wavefront_ahead_inputs();
    config.computation_mode = options.correctness
                                  ? VULFORMER_COMPUTATION_MODE_CORRECTNESS
                                  : VULFORMER_COMPUTATION_MODE_PERFORMANCE;
    config.cpu_gemm_input = options.cpu_gemm_input;
    config.sampling_defaults.struct_size = sizeof(config.sampling_defaults);
    vulformer_sampling_params_init(&config.sampling_defaults);
    if (options.temperature) {
      config.sampling_defaults.temperature = *options.temperature;
      config.sampling_defaults.explicit_fields |=
          VULFORMER_SAMPLING_EXPLICIT_TEMPERATURE;
    }
    if (options.top_p) {
      config.sampling_defaults.top_p = *options.top_p;
      config.sampling_defaults.explicit_fields |=
          VULFORMER_SAMPLING_EXPLICIT_TOP_P;
    }
    if (options.top_k) {
      config.sampling_defaults.top_k = *options.top_k;
      config.sampling_defaults.explicit_fields |=
          VULFORMER_SAMPLING_EXPLICIT_TOP_K;
    }
    if (options.seed) {
      config.sampling_defaults.has_seed = 1;
      config.sampling_defaults.seed = *options.seed;
      config.sampling_defaults.explicit_fields |=
          VULFORMER_SAMPLING_EXPLICIT_SEED;
    }
    VulformerChatNativeStatus status{};
    std::unique_ptr<VulformerChatNativeServer, NativeServerDeleter> owner(
        vulformer_chat_native_server_create(&config, &status));
    if (!owner) {
      // Keep user-selected model/device context outside the bounded native
      // status reason, so long paths do not displace the actual failure cause.
      throw initialization_failure(options, status_reason(status));
    }
    logits = owner->top_logits_output;
    info_.version = kAdapterVersion;
    require_status(
        vulformer_chat_native_server_info(owner.get(), &info_, &status),
        status);
    owner_ = owner.release();
  }

  NativeServer(const NativeServer &) = delete;
  NativeServer &operator=(const NativeServer &) = delete;

  ~NativeServer() {
    auto *expected = owner_;
    chat_log_server.compare_exchange_strong(expected, nullptr,
                                            std::memory_order_acq_rel);
    if (owner_) {
      VulformerChatNativeStatus status{};
      (void)vulformer_chat_native_server_close(owner_, &status);
    }
  }

  VulformerChatNativeStatus close() noexcept {
    if (!owner_)
      return {};
    VulformerChatNativeStatus status{};
    auto *server = std::exchange(owner_, nullptr);
    auto *expected = server;
    chat_log_server.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
    (void)vulformer_chat_native_server_close(server, &status);
    return status;
  }

  VulformerChatNativeServer *get() const noexcept { return owner_; }
  const VulformerChatNativeInfo &info() const noexcept { return info_; }

private:
  VulformerChatNativeServer *owner_ = nullptr;
  VulformerChatNativeInfo info_{};
};

bool strong_etag(std::string_view value) {
  if (value.size() < 3 || value.front() != '"' || value.back() != '"' ||
      value.find(',') != std::string_view::npos)
    return false;
  return std::all_of(value.begin() + 1, value.end() - 1,
                     [](unsigned char code) {
                       return code == 0x21 || (code >= 0x23 && code <= 0x2b) ||
                              (code >= 0x2d && code <= 0x7e);
                     });
}

bool unicode_whitespace(std::uint32_t value) {
  return (value >= 0x09 && value <= 0x0d) || value == 0x20 || value == 0x85 ||
         value == 0xa0 || value == 0x1680 ||
         (value >= 0x2000 && value <= 0x200a) || value == 0x2028 ||
         value == 0x2029 || value == 0x202f || value == 0x205f ||
         value == 0x3000;
}

struct Utf8Inspection {
  bool valid = true;
  bool blank = true;
};

Utf8Inspection inspect_utf8(std::string_view value) {
  Utf8Inspection result;
  const auto traversal = vulformer::text::utf8::visit_scalars(
      value, [&](vulformer::text::utf8::DecodedScalar scalar) {
        if (!unicode_whitespace(scalar.value))
          result.blank = false;
      });
  if (!traversal.valid)
    return {false, false};
  return result;
}

bool blank_utf8(std::string_view value) {
  const auto inspected = inspect_utf8(value);
  return inspected.valid && inspected.blank;
}

struct ParsedMessages {
  std::vector<std::pair<std::string, std::string>> values;
  std::uint64_t aggregate_bytes = 0;
  vulformer_sampling_params sampling{};
};

vulformer_sampling_params parse_sampling_fields(const Json &root) {
  vulformer_sampling_params sampling_result{};
  sampling_result.struct_size = sizeof(sampling_result);
  vulformer_sampling_params_init(&sampling_result);
  if (root.contains("sampling")) {
    const auto &sampling = root.at("sampling");
    if (!sampling.is_object())
      throw std::invalid_argument("sampling must be an object");
    for (const auto &[key, value] : sampling.items()) {
      if (key == "temperature" || key == "top_p") {
        if (!value.is_number())
          throw std::invalid_argument(key + " must be numeric");
        const auto parsed = value.get<float>();
        if (!std::isfinite(parsed) ||
            (key == "temperature" ? parsed < 0.0f
                                  : parsed <= 0.0f || parsed > 1.0f))
          throw std::invalid_argument(key + " is out of range");
        if (key == "temperature") {
          sampling_result.temperature = parsed;
          sampling_result.explicit_fields |=
              VULFORMER_SAMPLING_EXPLICIT_TEMPERATURE;
        } else {
          sampling_result.top_p = parsed;
          sampling_result.explicit_fields |= VULFORMER_SAMPLING_EXPLICIT_TOP_P;
        }
      } else if (key == "top_k") {
        if (!value.is_number_integer() || value.get<std::int64_t>() < 0 ||
            value.get<std::int64_t>() > std::numeric_limits<int>::max())
          throw std::invalid_argument("top_k must be a nonnegative integer");
        sampling_result.top_k = value.get<int>();
        sampling_result.explicit_fields |= VULFORMER_SAMPLING_EXPLICIT_TOP_K;
      } else if (key == "seed") {
        if (!value.is_number_integer() ||
            (!value.is_number_unsigned() && value.get<std::int64_t>() < 0))
          throw std::invalid_argument("seed must be an unsigned integer");
        sampling_result.seed = value.get<std::uint64_t>();
        sampling_result.has_seed = 1;
        sampling_result.explicit_fields |= VULFORMER_SAMPLING_EXPLICIT_SEED;
      } else {
        throw std::domain_error("unsupported sampling field: " + key);
      }
    }
  }
  return sampling_result;
}

ParsedMessages parse_messages(
    std::string_view body, std::uint64_t profile_message_limit,
    std::span<const std::vector<vulformer::application::ChatImage>>
        images_by_message = {}) {
  std::size_t depth = 0;
  bool quoted = false;
  bool escaped = false;
  for (const auto byte : body) {
    if (quoted) {
      if (escaped)
        escaped = false;
      else if (byte == '\\')
        escaped = true;
      else if (byte == '"')
        quoted = false;
      continue;
    }
    if (byte == '"')
      quoted = true;
    else if (byte == '{' || byte == '[') {
      if (++depth > kJsonSchemaNesting)
        throw std::invalid_argument(
            "request JSON exceeds the CHAT schema nesting");
    } else if ((byte == '}' || byte == ']') && depth != 0) {
      --depth;
    }
  }

  const auto root = parse_unique_json(body, kJsonSchemaNesting);
  if (!root.is_object())
    throw std::invalid_argument("request JSON must be an object");
  if (!root.contains("messages") ||
      root.size() != (root.contains("sampling") ? 2U : 1U))
    throw std::domain_error(
        "the request object may contain only messages and sampling");
  const auto &messages = root.at("messages");
  if (!messages.is_array() || messages.empty())
    throw std::invalid_argument("messages must be a nonempty array");
  if (messages.size() > profile_message_limit)
    throw std::length_error("message count exceeds the CHAT capacity");
  if (!images_by_message.empty() && images_by_message.size() != messages.size())
    throw std::logic_error("image groups must match normalized messages");

  ParsedMessages result;
  result.sampling = parse_sampling_fields(root);
  result.values.reserve(messages.size());
  for (const auto &message : messages) {
    if (!message.is_object() || message.size() != 2 ||
        !message.contains("role") || !message.contains("content"))
      throw std::domain_error(
          "each message must contain only role and content");
    if (!message.at("role").is_string() || !message.at("content").is_string())
      throw std::invalid_argument("message role and content must be strings");
    auto role = message.at("role").get<std::string>();
    auto content = message.at("content").get<std::string>();
    if (role != "user" && role != "assistant")
      throw std::out_of_range("message role is unsupported");
    if (role == "user" && (content.empty() || blank_utf8(content)) &&
        (images_by_message.empty() ||
         images_by_message[result.values.size()].empty()))
      throw std::invalid_argument(
          "user content must be nonempty after Unicode whitespace trimming");
    const auto addition = role.size() + content.size();
    if (addition >
        std::numeric_limits<std::uint64_t>::max() - result.aggregate_bytes)
      throw std::length_error(
          "message content byte count is not representable");
    result.aggregate_bytes += addition;
    result.values.emplace_back(std::move(role), std::move(content));
  }
  if (result.values.back().first != "user")
    throw std::invalid_argument("the final message must be a user message");
  return result;
}

std::string json_bytes(const Json &value) { return value.dump(); }

bool has_json_content_type(const httplib::Request &request) {
  return request.get_header_value_count("Content-Type") == 1 &&
         httplib::detail::case_ignore::equal_to{}(
             httplib::detail::extract_media_type(
                 request.get_header_value("Content-Type")),
             "application/json");
}

void json_error(httplib::Response &response, int status, std::string_view code,
                std::string message) {
  if (message.size() > kDiagnosticLimit)
    message.resize(kDiagnosticLimit);
  response.status = status;
  response.set_content(
      json_bytes({{"error", {{"code", code}, {"message", message}}}}),
      "application/json; charset=utf-8");
}

std::pair<int, std::string_view>
status_mapping(const vulformer_status_t &status) {
  switch (status.code) {
  case VULFORMER_STATUS_INVALID_ARGUMENT:
  case VULFORMER_STATUS_UNSUPPORTED:
    return {400, "INVALID_REQUEST"};
  case VULFORMER_STATUS_CAPACITY_EXCEEDED:
    return {413, "CAPACITY_EXCEEDED"};
  case VULFORMER_STATUS_WOULD_BLOCK:
    return {503, "ADMISSION_BUSY"};
  case VULFORMER_STATUS_EXECUTION_SLOTS_EXHAUSTED:
    return {429, "EXECUTION_SLOTS_EXHAUSTED"};
  case VULFORMER_STATUS_NOT_READY:
    return {503, "SERVICE_NOT_READY"};
  case VULFORMER_STATUS_BACKEND_ERROR:
    return {500, "BACKEND_FAILURE"};
  default:
    return {500, "INTERNAL_ERROR"};
  }
}

std::string sse_frame(const Json &value) {
  return "data: " + json_bytes(value) + "\n\n";
}

std::string sse_named_frame(std::string_view name, const Json &value) {
  return "event: " + std::string(name) + "\ndata: " + json_bytes(value) +
         "\n\n";
}

constexpr std::string_view kDoneFrame = "data: [DONE]\n\n";


struct HttpToolDeclaration {
  std::string name, description, schema;
};

struct ParsedResponse {
  ParsedMessages messages;
  std::vector<ChatMessage> history;
  std::shared_ptr<const RetainedResponse> parent;
  std::shared_ptr<const RetainedResponse> prefix_candidate;
  std::string previous_id;
  std::uint64_t max_output_tokens = 0;
  std::optional<std::chrono::seconds> response_lease;
  bool stream = false;
  bool include_reasoning = false;
  bool has_tool_catalog = false;
  bool has_images = false;
  std::vector<HttpToolDeclaration> tools;
  vulformer_tool_choice tool_choice = VULFORMER_TOOL_CHOICE_AUTO;
  std::string named_tool;
  std::uint32_t maximum_tool_calls = 1;
  std::string schema_parameters;
  std::optional<vulformer_chat_thinking_mode> thinking_mode;
};

constexpr auto vulformer_responses_route = "/vulformer/v1/responses";
constexpr auto coding_prompt_usage_route = "/vulformer/v1/chat/prompt-usage";

void parse_typed_chat_messages(
    const nlohmann::ordered_json &messages, vulformer::web_chat::UserPartWire wire,
    std::uint64_t message_capacity, bool image_input,
    std::size_t maximum_input_bytes, ParsedResponse &parsed) {
  if (messages.size() > message_capacity)
    throw std::length_error("message count exceeds native CHAT capacity");
  for (const auto &message : messages) {
    if (!message.is_object() || !message.contains("role") ||
        !message["role"].is_string())
      throw std::invalid_argument("each message needs a string role");
    for (const auto &[field, value] : message.items())
      if (field != "role" && field != "content" && field != "tool_calls" &&
          field != "tool_call_id" && field != "reasoning_content")
        throw std::invalid_argument("unsupported message field: " + field);
    const auto role = message["role"].get<std::string>();
    if (role != "system" && role != "developer" && role != "user" &&
        role != "assistant" && role != "tool")
      throw std::invalid_argument("unsupported message role: " + role);
    std::string content;
    std::vector<vulformer::application::ChatImage> images;
    if (message.contains("content") && !message["content"].is_null()) {
      const auto &body = message["content"];
      if (body.is_string())
        content = body.get<std::string>();
      else if (body.is_array() && role == "user")
        vulformer::web_chat::parse_user_content_parts(
            body, wire,
            image_input, maximum_input_bytes, parsed.messages.aggregate_bytes,
            content, images);
      else
        throw std::invalid_argument("message content must be text or user content parts");
    } else if (role != "assistant" || !message.contains("tool_calls"))
      throw std::invalid_argument(
          "content must be a string, or null for assistant tool calls");
    std::vector<vulformer::application::ToolCall> calls;
    if (message.contains("tool_calls")) {
      if (role != "assistant" || !message["tool_calls"].is_array())
        throw std::invalid_argument(
            "tool_calls requires an assistant message and an array");
      for (const auto &call : message["tool_calls"]) {
        if (!call.is_object() || call.size() != 3 || !call.contains("id") ||
            !call["id"].is_string() || !call.contains("type") ||
            call["type"] != "function" || !call.contains("function") ||
            !call["function"].is_object())
          throw std::invalid_argument(
              "tool call requires id, type:function and function");
        const auto &function = call["function"];
        if (function.size() != 2 || !function.contains("name") ||
            !function["name"].is_string() || !function.contains("arguments") ||
            !function["arguments"].is_string())
          throw std::invalid_argument(
              "tool call function requires string name and JSON arguments");
        calls.emplace_back(call["id"].get<std::string>(),
                           function["name"].get<std::string>(),
                           function["arguments"].get<std::string>());
      }
    }
    if (message.contains("reasoning_content") && role != "assistant")
      throw std::invalid_argument(
          "reasoning_content requires an assistant message");
    if (message.contains("tool_call_id") && role != "tool")
      throw std::invalid_argument("tool_call_id requires a tool message");
    const auto reasoning = message.value("reasoning_content", std::string());
    const auto call_id = message.value("tool_call_id", std::string());
    if (role == "tool" && call_id.empty())
      throw std::invalid_argument("tool message requires tool_call_id");
    parsed.has_images |= !images.empty();
    parsed.history.emplace_back(role, std::move(content), reasoning,
                                std::move(calls), call_id, std::string{},
                                std::move(images));
    parsed.messages.aggregate_bytes += parsed.history.back().bytes();
  }
}

void parse_http_tool_policy(const nlohmann::ordered_json &root, bool responses,
                            ParsedResponse &parsed) {
  if (root.contains("tools")) {
    if (!root["tools"].is_array())
      throw std::invalid_argument("tools must be an array");
    for (const auto &tool : root["tools"]) {
      if (!tool.is_object() || !tool.contains("type") ||
          tool["type"] != "function" ||
          (!responses && (tool.size() != 2 || !tool.contains("function") ||
                          !tool["function"].is_object())))
        throw std::invalid_argument(
            "tools supports function declarations only");
      const auto &function = responses ? tool : tool["function"];
      for (const auto &[field, value] : function.items())
        if (field != "name" && field != "description" &&
            field != "parameters" && field != "strict" &&
            !(responses && field == "type"))
          throw std::invalid_argument(
              "unsupported function declaration field: " + field);
      if (!function.contains("name") || !function["name"].is_string())
        throw std::invalid_argument("function name must be a string");
      if (function.contains("strict") && !function["strict"].is_null() &&
          !function["strict"].is_boolean())
        throw std::invalid_argument("function strict must be boolean");
      parsed.tools.push_back(
          {function["name"].get<std::string>(),
           function.value("description", std::string()),
           function.contains("parameters")
               ? function["parameters"].dump()
               : std::string(
                     R"({"type":"object","properties":{},"additionalProperties":false})")});
    }
  }
  parsed.tool_choice = parsed.tools.empty() ? VULFORMER_TOOL_CHOICE_NONE
                                            : VULFORMER_TOOL_CHOICE_AUTO;
  if (root.contains("tool_choice")) {
    const auto &choice = root["tool_choice"];
    if (choice.is_string()) {
      const auto text = choice.get<std::string>();
      if (text == "none")
        parsed.tool_choice = VULFORMER_TOOL_CHOICE_NONE;
      else if (text == "auto")
        parsed.tool_choice = VULFORMER_TOOL_CHOICE_AUTO;
      else if (text == "required")
        parsed.tool_choice = VULFORMER_TOOL_CHOICE_REQUIRED;
      else
        throw std::invalid_argument("unsupported tool_choice");
    } else if (responses && choice.is_object() && choice.size() == 2 &&
               choice.value("type", std::string{}) == "function" &&
               choice.contains("name") && choice["name"].is_string()) {
      parsed.tool_choice = VULFORMER_TOOL_CHOICE_NAMED;
      parsed.named_tool = choice["name"].get<std::string>();
    } else if (!responses && choice.is_object() && choice.size() == 2 &&
               choice.contains("type") && choice["type"] == "function" &&
               choice.contains("function") && choice["function"].is_object() &&
               choice["function"].size() == 1 &&
               choice["function"].contains("name") &&
               choice["function"]["name"].is_string()) {
      parsed.tool_choice = VULFORMER_TOOL_CHOICE_NAMED;
      parsed.named_tool = choice["function"]["name"].get<std::string>();
    } else
      throw std::invalid_argument("invalid tool_choice");
  }
  if (parsed.tools.empty() && parsed.tool_choice != VULFORMER_TOOL_CHOICE_NONE)
    throw std::invalid_argument("selected tool_choice requires tools");
  bool parallel = true;
  if (root.contains("parallel_tool_calls")) {
    if (!root["parallel_tool_calls"].is_boolean())
      throw std::invalid_argument("parallel_tool_calls must be boolean");
    parallel = root["parallel_tool_calls"].get<bool>();
  }
  // Request-budget default, caller-adjustable within the native uint16 limit;
  // bounds prepared per-call stream/grammar metadata instead of inferred count.
  constexpr std::uint32_t default_tool_call_budget = 8;
  parsed.maximum_tool_calls = parallel ? default_tool_call_budget : 1;
  if (root.contains("vulformer_max_tool_calls")) {
    if (!root["vulformer_max_tool_calls"].is_number_integer())
      throw std::invalid_argument(
          "vulformer_max_tool_calls must be an integer");
    const auto count = positive_u64(root["vulformer_max_tool_calls"].dump(),
                                    "tool call budget");
    if (count > std::numeric_limits<std::uint16_t>::max() ||
        (!parallel && count != 1))
      throw std::invalid_argument(
          "tool call budget exceeds native limit or parallel_tool_calls=false");
    parsed.maximum_tool_calls = count;
  }
}

// Responses carries function calls as separate items. The native history
// stores a turn's text, reasoning and calls in a single assistant message.
nlohmann::ordered_json project_responses_input(
    const nlohmann::ordered_json &input, bool accept_reasoning,
    bool &has_tool_items) {
  using OrderedJson = nlohmann::ordered_json;
  auto messages = OrderedJson::array();
  for (const auto &item : input) {
    if (!item.is_object())
      throw std::invalid_argument("each Responses input item must be an object");
    const auto kind = item.value("type", std::string{"message"});
    if (kind == "function_call") {
      has_tool_items = true;
      for (const auto &[field, value] : item.items())
        if (field != "type" && field != "id" && field != "status" &&
            field != "call_id" && field != "name" && field != "arguments")
          throw std::invalid_argument("unsupported function_call field: " + field);
      if (!messages.empty() &&
          messages.back().value("role", std::string{}) == "assistant") {
        if (!messages.back().contains("tool_calls"))
          messages.back()["tool_calls"] = OrderedJson::array();
      } else {
        messages.push_back({{"role", "assistant"}, {"content", nullptr},
                            {"tool_calls", OrderedJson::array()}});
      }
      messages.back()["tool_calls"].push_back(
          {{"type", "function"}, {"id", item.at("call_id")},
           {"function", {{"name", item.at("name")},
                         {"arguments", item.at("arguments")}}}});
    } else if (kind == "function_call_output") {
      has_tool_items = true;
      for (const auto &[field, value] : item.items())
        if (field != "type" && field != "id" && field != "status" &&
            field != "call_id" && field != "output")
          throw std::invalid_argument(
              "unsupported function_call_output field: " + field);
      if (!item.at("output").is_string())
        throw std::invalid_argument("function_call_output output must be a string");
      messages.push_back({{"role", "tool"}, {"tool_call_id", item.at("call_id")},
                          {"content", item.at("output")}});
    } else if (kind == "message") {
      for (const auto &[field, value] : item.items())
        if (field != "type" && field != "id" && field != "status" &&
            field != "role" && field != "content" &&
            !(accept_reasoning && field == "reasoning_content"))
          throw std::invalid_argument("unsupported Responses message field: " + field);
      auto message = item;
      for (const auto *field : {"type", "id", "status"})
        message.erase(field);
      const auto role = message.at("role").get<std::string>();
      if (role == "tool")
        throw std::invalid_argument("tool results require function_call_output");
      auto &content = message.at("content");
      if (content.is_array() && role != "user") {
        std::string joined;
        const std::string_view expected_type =
            role == "assistant" ? "output_text" : "input_text";
        for (const auto &part : content) {
          if (!part.is_object() || part.at("type") != expected_type ||
              !part.at("text").is_string())
            throw std::invalid_argument("unsupported Responses message content part");
          joined += part.at("text").get_ref<const std::string &>();
        }
        content = std::move(joined);
      }
      messages.push_back(std::move(message));
    } else {
      throw std::invalid_argument("unsupported Responses input item: " + kind);
    }
  }
  return messages;
}

void attach_responses_parent(ParsedResponse &parsed) {
  if (!parsed.parent)
    return;
  const auto &history = parsed.parent->messages;
  std::set<std::string_view> outstanding;
  if (!history.empty())
    for (const auto &call : history.back().calls())
      outstanding.insert(call.id());
  auto item = parsed.history.begin();
  for (; item != parsed.history.end() && item->role() == "tool"; ++item)
    if (!outstanding.erase(item->call_id()))
      throw std::invalid_argument(
          "function_call_output does not match an outstanding call on previous_response_id");
  if (!outstanding.empty())
    throw std::invalid_argument(
        "previous_response_id requires a result for every outstanding function call");
  for (const auto &message : history)
    parsed.messages.aggregate_bytes += message.bytes();
  parsed.history.insert(parsed.history.begin(), history.begin(), history.end());
}

ParsedResponse parse_response(nlohmann::ordered_json root,
                              const ResponseHistory &history,
                              std::string_view model_key,
                              std::uint64_t message_capacity,
                              std::string_view trace_id, bool accept_reasoning,
                              bool image_input,
                              std::size_t maximum_input_bytes,
                              bool agent_context = false) {
  if (!root.is_object() || !root.contains("model") ||
      !root.at("model").is_string() || !root.contains("input"))
    throw std::invalid_argument("model and input are required");
  if (root.at("model").get<std::string>() != model_key)
    throw std::domain_error("configured model does not match request model");
  static const std::set<std::string> allowed{
      "model",         "input", "previous_response_id", "stream",
      "temperature",   "top_p", "max_output_tokens",    "vulformer_top_k",
      "vulformer_seed", "tools", "tool_choice", "parallel_tool_calls",
      "vulformer_max_tool_calls"};
  for (const auto &[key, unused] : root.items()) {
    (void)unused;
    if (!allowed.contains(key) &&
        !(accept_reasoning && !agent_context && key == "retention_seconds") &&
        !(accept_reasoning && (key == "reasoning" || key == "include_reasoning" ||
                               key == "vulformer_prefix_candidate")))
      throw std::domain_error("unsupported Responses field: " + key);
  }
  ParsedResponse parsed;
  if (root.contains("retention_seconds")) {
    const auto &value = root.at("retention_seconds");
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() == 0)
      throw std::invalid_argument("retention_seconds must be a positive integer");
    const auto seconds = std::min(value.get<std::uint64_t>(),
                                  static_cast<std::uint64_t>(history.retention_limit().count()));
    parsed.response_lease = std::chrono::seconds(seconds);
  }
  if (root.contains("reasoning")) {
    const auto &mode = root.at("reasoning");
    if (mode == "off")
      parsed.thinking_mode = VULFORMER_CHAT_THINKING_DISABLED;
    else if (mode == "on")
      parsed.thinking_mode = VULFORMER_CHAT_THINKING_ENABLED;
    else
      throw std::invalid_argument("reasoning must be on or off");
  }
  if (root.contains("vulformer_prefix_candidate")) {
    const auto &candidate = root.at("vulformer_prefix_candidate");
    if (!candidate.is_string() || candidate.get_ref<const std::string &>().empty())
      throw std::invalid_argument("vulformer_prefix_candidate must be a nonempty string");
    if (root.contains("previous_response_id"))
      throw std::invalid_argument(
          "vulformer_prefix_candidate requires complete replacement input");
    const auto [status, saved] = history.find(candidate.get_ref<const std::string &>());
    if (status == ResponseHistory::Lookup::Found)
      parsed.prefix_candidate = saved;
  }
  if (root.contains("previous_response_id")) {
    if (!root.at("previous_response_id").is_string())
      throw std::invalid_argument("previous_response_id must be a string");
    parsed.previous_id = root.at("previous_response_id").get<std::string>();
    pref_web_event("history_resolve_begin", trace_id);
    const auto [status, parent] = history.find(parsed.previous_id);
    if (status == ResponseHistory::Lookup::Expired)
      throw std::out_of_range("previous_response_id expired");
    if (status == ResponseHistory::Lookup::Missing)
      throw std::out_of_range("previous_response_id not found");
    parsed.parent = parent;
    pref_web_event("history_resolve_end", trace_id);
  }
  if (root.contains("stream")) {
    if (!root.at("stream").is_boolean())
      throw std::invalid_argument("stream must be a boolean");
    parsed.stream = root.at("stream").get<bool>();
  }
  if (root.contains("include_reasoning")) {
    const auto &include = root.at("include_reasoning");
    if (!include.is_boolean())
      throw std::invalid_argument("include_reasoning must be a boolean");
    parsed.include_reasoning = include.get<bool>();
    if (parsed.include_reasoning && !parsed.stream)
      throw std::invalid_argument("include_reasoning requires stream to be true");
  }
  if (root.contains("max_output_tokens")) {
    const auto &value = root.at("max_output_tokens");
    if (!value.is_number_integer() ||
        (!value.is_number_unsigned() && value.get<std::int64_t>() <= 0))
      throw std::invalid_argument("max_output_tokens must be positive");
    parsed.max_output_tokens = value.get<std::uint64_t>();
    if (!parsed.max_output_tokens)
      throw std::invalid_argument("max_output_tokens must be positive");
  }
  Json sampling = Json::object();
  if (root.contains("temperature")) {
    const auto &value = root.at("temperature");
    if (!value.is_number() || !std::isfinite(value.get<double>()) ||
        value.get<double>() < 0.0 || value.get<double>() > 2.0)
      throw std::invalid_argument("temperature must be between 0 and 2");
    sampling["temperature"] = value;
  }
  if (root.contains("top_p"))
    sampling["top_p"] = root.at("top_p");
  if (root.contains("vulformer_top_k"))
    sampling["top_k"] = root.at("vulformer_top_k");
  if (root.contains("vulformer_seed"))
    sampling["seed"] = root.at("vulformer_seed");
  for (const auto *field : {"tools", "tool_choice", "parallel_tool_calls",
                            "vulformer_max_tool_calls"})
    if (root.contains(field) && root[field].is_null())
      root.erase(field);
  const auto &input = root.at("input");
  parsed.has_tool_catalog = root.contains("tools") || root.contains("tool_choice") ||
                            root.contains("parallel_tool_calls") ||
                            root.contains("vulformer_max_tool_calls");
  const bool typed_input =
      parsed.has_tool_catalog ||
      (input.is_array() && std::any_of(input.begin(), input.end(), [](const auto &item) {
        return item.is_object() &&
               (item.contains("type") || item.contains("reasoning_content") ||
                (item.contains("role") && item.at("role") != "user" &&
                 item.at("role") != "assistant"));
      }));
  if (typed_input) {
    using OrderedJson = nlohmann::ordered_json;
    auto items = OrderedJson::array();
    if (input.is_string())
      items.push_back({{"role", "user"}, {"content", input}});
    else if (input.is_array() && (!input.empty() || agent_context))
      items = project_responses_input(input, accept_reasoning, parsed.has_tool_catalog);
    else
      throw std::invalid_argument("input requires a string or nonempty message array");
    parse_typed_chat_messages(items, vulformer::web_chat::UserPartWire::Responses,
                              message_capacity, accept_reasoning && image_input,
                              maximum_input_bytes, parsed);
    if (!agent_context && parsed.history.back().role() != "user" &&
        parsed.history.back().role() != "tool")
      throw std::invalid_argument("input must end with a user message or function output");
    if (parsed.has_images && parsed.parent)
      throw std::invalid_argument("image input requires a complete conversation");
    if (parsed.has_images && parsed.response_lease)
      throw std::invalid_argument("retention_seconds requires a retainable text response");
    parse_http_tool_policy(root, true, parsed);
    parsed.messages.sampling = parse_sampling_fields(Json{{"sampling", sampling}});
    attach_responses_parent(parsed);
    if (parsed.history.size() > message_capacity)
      throw std::length_error("message count exceeds the CHAT capacity");
    pref_web_event("request_parse_end", trace_id);
    return parsed;
  }
  Json messages = Json::array();
  std::vector<std::vector<vulformer::application::ChatImage>> image_parts;
  if (input.is_string()) {
    messages.push_back(
        {{"role", "user"}, {"content", input.get<std::string>()}});
  } else if (input.is_array() && !input.empty()) {
    if (input.size() > message_capacity)
      throw std::length_error("message count exceeds native CHAT capacity");
    std::size_t input_bytes = 0;
    image_parts.reserve(input.size());
    for (const auto &item : input) {
      if (!item.is_object() || item.size() != 2 || !item.contains("role") ||
          !item.contains("content") || !item.at("role").is_string())
        throw std::domain_error("input requires user/assistant messages");
      const auto &content = item.at("content");
      const auto &role = item.at("role").get_ref<const std::string &>();
      auto &images = image_parts.emplace_back();
      if (content.is_string()) {
        input_bytes += content.get_ref<const std::string &>().size();
        messages.push_back(Json(item));
      } else if (accept_reasoning && content.is_array() && role == "user") {
        std::string text;
        vulformer::web_chat::parse_user_content_parts(
            content, vulformer::web_chat::UserPartWire::Responses,
            image_input, maximum_input_bytes, input_bytes, text, images);
        input_bytes += text.size();
        for (const auto &image : images)
          input_bytes += image.rgb.size();
        parsed.has_images |= !images.empty();
        messages.push_back({{"role", role}, {"content", std::move(text)}});
      } else {
        throw std::domain_error("unsupported Responses message content");
      }
    }
  } else {
    throw std::domain_error("input supports a string or a message array");
  }
  if (parsed.has_images && parsed.parent)
    throw std::invalid_argument("image input requires a complete conversation");
  Json normalized{{"messages", std::move(messages)}};
  if (!sampling.empty())
    normalized["sampling"] = std::move(sampling);
  parsed.messages = parse_messages(normalized.dump(), message_capacity,
                                   image_parts);
  for (std::size_t message = 0; message < parsed.messages.values.size(); ++message) {
    auto &[role, content] = parsed.messages.values[message];
    std::vector<vulformer::application::ChatImage> images;
    if (!image_parts.empty())
      images = std::move(image_parts[message]);
    parsed.history.emplace_back(std::move(role), std::move(content),
                                std::string{}, std::vector<vulformer::application::ToolCall>{},
                                std::string{}, std::string{}, std::move(images));
    for (const auto &image : parsed.history.back().images())
      parsed.messages.aggregate_bytes += image.rgb.size();
  }
  attach_responses_parent(parsed);
  if (parsed.history.size() > message_capacity)
    throw std::length_error("message count exceeds the CHAT capacity");
  pref_web_event("request_parse_end", trace_id);
  return parsed;
}

// Protocol conversion only. Common text/sampling validation and native
// rendering remain with the same owners used by Responses.
ParsedResponse parse_chat_completion(std::string_view body,
                                     const ResponseHistory &,
                                     std::string_view model_key,
                                     std::uint64_t message_capacity,
                                     std::string_view trace_id,
                                     bool &include_usage,
                                     bool image_input,
                                     std::size_t maximum_input_bytes) {
  pref_web_event("request_parse_begin", trace_id);
  auto root = vulformer::json::read_ordered(
      body, true,
      vulformer::json::ReadLimits(kRawBodyLimit, 64, kRawBodyLimit));
  if (!root.is_object() || !root.contains("model") ||
      !root["model"].is_string() || !root.contains("messages") ||
      !root["messages"].is_array() || root["messages"].empty())
    throw std::invalid_argument("model and nonempty messages are required");
  if (root["model"].get<std::string>() != model_key)
    throw std::invalid_argument(
        "configured model does not match request model");
  static const std::set<std::string> allowed{"model",
                                             "messages",
                                             "stream",
                                             "stream_options",
                                             "temperature",
                                             "top_p",
                                             "seed",
                                             "max_tokens",
                                             "max_completion_tokens",
                                             "n",
                                             "tools",
                                             "tool_choice",
                                             "parallel_tool_calls",
                                             "response_format",
                                             "vulformer_max_tool_calls"};
  for (const auto &[key, value] : root.items())
    if (!allowed.contains(key))
      throw std::domain_error("unsupported Chat Completions field: " + key);
  // OpenAI's nullable optional fields mean omission. Unknown fields above
  // still reject, including unknown fields whose value happens to be null.
  for (auto field = root.begin(); field != root.end();) {
    if (field.key() != "model" && field.key() != "messages" &&
        field.value().is_null())
      field = root.erase(field);
    else
      ++field;
  }
  if (root.contains("n") && (!root["n"].is_number_integer() || root["n"] != 1))
    throw std::domain_error("only n=1 is supported");
  if (root.contains("max_tokens") && root.contains("max_completion_tokens"))
    throw std::invalid_argument("specify only one output token limit");
  ParsedResponse parsed;
  parsed.has_tool_catalog = true; // Never inherit the Web host's search tool.
  if (root.contains("stream")) {
    if (!root["stream"].is_boolean())
      throw std::invalid_argument("stream must be boolean");
    parsed.stream = root["stream"].get<bool>();
  }
  include_usage = false;
  if (root.contains("stream_options")) {
    const auto &options = root["stream_options"];
    if (!options.is_object() || options.size() != 1 ||
        !options.contains("include_usage") ||
        !options["include_usage"].is_boolean())
      throw std::invalid_argument(
          "stream_options supports only boolean include_usage");
    if (!parsed.stream)
      throw std::invalid_argument("stream_options requires stream=true");
    include_usage = options["include_usage"].get<bool>();
  }
  for (const auto *field : {"max_tokens", "max_completion_tokens"})
    if (root.contains(field)) {
      if (!root[field].is_number_integer())
        throw std::invalid_argument("output token limit must be an integer");
      parsed.max_output_tokens =
          positive_u64(root[field].dump(), "output token limit");
    }
  Json sampling = Json::object();
  for (const auto *field : {"temperature", "top_p", "seed"})
    if (root.contains(field))
      sampling[field] = root[field];
  if (sampling.contains("seed") && sampling["seed"].is_number_integer() &&
      !sampling["seed"].is_number_unsigned() &&
      sampling["seed"].get<std::int64_t>() < 0)
    sampling["seed"] =
        static_cast<std::uint64_t>(sampling["seed"].get<std::int64_t>());
  if (sampling.contains("temperature") && sampling["temperature"].is_number() &&
      sampling["temperature"].get<double>() > 2)
    throw std::invalid_argument("temperature must be between 0 and 2");
  parsed.messages.sampling =
      parse_sampling_fields(Json{{"sampling", sampling}});
  parse_typed_chat_messages(
      root["messages"], vulformer::web_chat::UserPartWire::ChatCompletions,
      message_capacity, image_input, maximum_input_bytes, parsed);
  parse_http_tool_policy(root, false, parsed);
  if (root.contains("response_format")) {
    const auto &format = root["response_format"];
    if (!format.is_object() || !format.contains("type") ||
        !format["type"].is_string())
      throw std::invalid_argument("response_format requires type");
    const auto type = format["type"].get<std::string>();
    if (type == "text" && format.size() == 1) {
    } else if (type == "json_object" && format.size() == 1)
      parsed.schema_parameters = R"({"schema":{"type":"object"}})";
    else if (type == "json_schema" && format.size() == 2 &&
             format.contains("json_schema")) {
      const auto &schema = format["json_schema"];
      if (!schema.is_object() || !schema.contains("name") ||
          !schema["name"].is_string() || !schema.contains("schema"))
        throw std::invalid_argument("json_schema requires name and schema");
      for (const auto &[field, value] : schema.items())
        if (field != "name" && field != "schema" && field != "strict" &&
            field != "description")
          throw std::invalid_argument("unsupported json_schema field: " +
                                      field);
      if (schema.contains("strict") && !schema["strict"].is_null() &&
          !schema["strict"].is_boolean())
        throw std::invalid_argument("json_schema strict must be boolean");
      parsed.schema_parameters =
          nlohmann::ordered_json{{"schema", schema["schema"]}}.dump();
    } else
      throw std::invalid_argument("unsupported response_format");
  }
  if (!parsed.schema_parameters.empty() && !parsed.tools.empty())
    throw std::invalid_argument(
        "this profile does not combine response_format with tools");
  pref_web_event("request_parse_end", trace_id);
  return parsed;
}

VulformerChatNativeRequest *submit_parsed_response(
    VulformerChatNativeServer *server, const ParsedResponse &parsed,
    const vulformer_continuation *continuation, bool retain_history,
    const std::string &id, std::uint32_t trace_mode, std::int64_t received_ns,
    VulformerChatNativeStatus &status, bool hosted_search_enabled,
    std::uint32_t search_max_calls, std::uint64_t *measured_prompt_tokens = nullptr) {
  std::vector<VulformerChatNativeMessage> native_messages;
  for (const auto &message : parsed.history)
    native_messages.push_back(native_message_view(message));
  vulformer_tool_output_options search_policy{};
  vulformer_tool_output_options_init(&search_policy);
  search_policy.choice = VULFORMER_TOOL_CHOICE_AUTO;
  search_policy.maximum_calls = search_max_calls;
  std::vector<vulformer_service_tool_definition> declarations;
  declarations.reserve(parsed.tools.size());
  for (const auto &tool : parsed.tools)
    declarations.push_back(
        {sizeof(vulformer_service_tool_definition),
         VULFORMER_API_VERSION,
         {tool.name.data(), tool.name.size()},
         {tool.description.data(), tool.description.size()},
         {reinterpret_cast<const std::uint8_t *>(tool.schema.data()),
          tool.schema.size()}});
  vulformer_chat_tool_catalog catalog{
      sizeof(catalog), VULFORMER_API_VERSION,
      declarations.empty() ? nullptr : declarations.data(),
      declarations.size()};
  // A null catalog would inherit the service's search declaration even
  // without a tool output policy.
  const auto *request_catalog =
      parsed.has_tool_catalog || parsed.has_images ? &catalog : nullptr;
  vulformer_tool_output_options client_policy{};
  vulformer_tool_output_options_init(&client_policy);
  client_policy.choice = parsed.tool_choice;
  client_policy.named_tool = {parsed.named_tool.data(),
                              parsed.named_tool.size()};
  client_policy.maximum_calls = parsed.maximum_tool_calls;
  vulformer_output_constraint_selection format{};
  vulformer_output_constraint_selection_init(&format);
  constexpr std::string_view schema_provider = "vulformer.json_schema.v1";
  format.name = {schema_provider.data(), schema_provider.size()};
  format.parameters_json = {
      reinterpret_cast<const std::uint8_t *>(parsed.schema_parameters.data()),
      parsed.schema_parameters.size()};
  return vulformer_chat_native_submit_response(
      server, native_messages.data(), native_messages.size(), &parsed.messages.sampling,
      continuation, retain_history, parsed.max_output_tokens, id.c_str(), trace_mode,
      received_ns, &status, !parsed.tools.empty() ? &client_policy
                             : hosted_search_enabled ? &search_policy : nullptr,
      request_catalog, parsed.schema_parameters.empty() ? nullptr : &format,
      parsed.thinking_mode, parsed.include_reasoning, measured_prompt_tokens);
}

void add_search_instruction(std::vector<ChatMessage> &messages) {
  messages.insert(messages.begin(), ChatMessage("system", std::string(vulformer::application::search_profile::instruction)));
}

class HttpOperation;

enum class GenerationProtocol { Legacy, Responses, ChatCompletions };

class GenerationResponseInfo final {
public:
  const std::string id;
  const std::string previous_id;
  const std::string model;
  const vulformer_sampling_params sampling{};
  const std::uint64_t created_at = 0;
  const std::uint64_t max_output_tokens = 0;
  ResponseHistory *const history = nullptr;
  const std::optional<std::chrono::seconds> response_lease{};
  VulformerChatNativeServer *const server = nullptr;
  const std::shared_ptr<const WebSearch> search;
  const std::uint32_t max_search_calls = 0;
  const GenerationProtocol protocol = GenerationProtocol::Responses;
  const bool include_usage = false;
  const std::optional<vulformer_chat_thinking_mode> thinking_mode{};
  const bool observe_prefill = false;
  const bool observe_reasoning = false;
  const bool image_input = false;
  const bool client_functions = false;
  const AgentModelEvent agent_events{};
};

Json response_object(const GenerationResponseInfo &source,
                     std::string_view status, std::string_view output,
                     std::uint64_t prompt_tokens,
                     std::uint64_t completion_tokens,
                     std::uint64_t reused_prompt_tokens = 0) {
  Json response{
      {"id", source.id},
      {"object", "response"},
      {"created_at", source.created_at},
      {"status", status},
      {"model", source.model},
      {"previous_response_id",
       source.previous_id.empty() ? Json(nullptr) : Json(source.previous_id)},
      {"output", Json::array()},
      {"temperature", source.sampling.temperature},
      {"top_p", source.sampling.top_p},
      {"vulformer_top_k", source.sampling.top_k},
      {"vulformer_seed",
       source.sampling.has_seed ? Json(source.sampling.seed) : Json(nullptr)}};
  if (source.response_lease)
    response["retention_seconds"] = source.response_lease->count();
  if (!output.empty())
    response["output"].push_back(
        {{"id", "msg_" + source.id.substr(5)},
         {"type", "message"},
         {"status", status},
         {"role", "assistant"},
         {"content", Json::array({{{"type", "output_text"},
                                   {"text", output},
                                   {"annotations", Json::array()}}})}});
  if (status == "completed")
    response["usage"] = {{"input_tokens", prompt_tokens},
                         {"output_tokens", completion_tokens},
                         {"total_tokens", prompt_tokens + completion_tokens}};
  if (status == "completed")
    response["vulformer_reused_prompt_tokens"] = reused_prompt_tokens;
  return response;
}

Json chat_completion_object(const GenerationResponseInfo &source,
                            const Json &choices, bool streaming) {
  Json object{
      {"id", source.id},
      {"object", streaming ? "chat.completion.chunk" : "chat.completion"},
      {"created", source.created_at},
      {"model", source.model},
      {"choices", choices}};
  if (streaming && source.include_usage)
    object["usage"] = nullptr;
  return object;
}

Json completion_usage(std::uint64_t prompt, std::uint64_t completion) {
  return {{"prompt_tokens", prompt},
          {"completion_tokens", completion},
          {"total_tokens", prompt + completion}};
}

// Tracks non-owning stream identities until their destructors retire native
// work. Only shutdown temporarily owns streams, through its outside-lock
// cancellation snapshot; ordinary removal must never destroy another stream.
class HttpOperationRegistry {
public:
  bool add(const std::shared_ptr<HttpOperation> &stream) noexcept;
  void remove(HttpOperation *stream) noexcept;
  const std::shared_ptr<vulformer::web_chat::AdmissionProgress> &progress() const {
    return progress_;
  }
  void notify_progress(bool capacity_released = false) noexcept {
    progress_->notify(capacity_released);
  }
  bool abort_response(std::string_view id) noexcept;
  void shutdown() noexcept;
  void wait_empty() noexcept;

private:
  std::mutex mutex_;
  std::condition_variable empty_;
  const std::shared_ptr<vulformer::web_chat::AdmissionProgress> progress_ =
      std::make_shared<vulformer::web_chat::AdmissionProgress>();
  std::vector<std::pair<HttpOperation *, std::weak_ptr<HttpOperation>>>
      operations_;
  std::vector<std::shared_ptr<HttpOperation>> shutdown_snapshot_;
  bool shutting_down_ = false;
};

class HttpOperation {
public:
  HttpOperation(VulformerChatNativeRequest *request, std::string web_request_id,
                std::unique_ptr<HttpRequestLease> lease,
                HttpOperationRegistry &registry,
                std::optional<GenerationResponseInfo> response_info = {},
                std::vector<ChatMessage> messages = {})
      : request_(request), web_request_id_(std::move(web_request_id)),
        lease_(std::move(lease)), registry_(registry),
        response_info_(std::move(response_info)),
        messages_(std::move(messages)) {}

  HttpOperation(std::vector<NativeRequestOwner> requests,
                NumericalFormat format, std::size_t top_n, std::string model,
                std::string id, std::unique_ptr<HttpRequestLease> lease,
                HttpOperationRegistry &registry)
      : numerical_requests_(std::move(requests)), numerical_format_(format),
        numerical_top_n_(top_n), numerical_model_(std::move(model)),
        web_request_id_(std::move(id)), lease_(std::move(lease)),
        registry_(registry) {
    numerical_results_.resize(numerical_requests_.size());
  }

  HttpOperation(const HttpOperation &) = delete;
  HttpOperation &operator=(const HttpOperation &) = delete;

  // Response identity is immutable from construction through registry removal.
  bool names_response(std::string_view id) const noexcept {
    return response_info_ &&
           response_info_->protocol == GenerationProtocol::Responses &&
           response_info_->id == id;
  }

  ~HttpOperation() {
    abort();
    // Retire the HTTP worker and retained native handle before publishing an
    // empty stream registry or releasing this operation's admission lease.
    search_task_.reset();
    continuation_.reset();
    if (response_info_ && response_info_->search)
      log_chat_event("search_operation_retired", web_request_id_);
    registry_.remove(this);
  }

  bool provide(httplib::DataSink &sink) noexcept {
    // Per-stream lock. Copy/JSON work scales with history/source bytes H and
    // message count M. Numerical polling is O(B), result serialization O(D),
    // and native score ordering O(B log B) for B items and D coordinates.
    // Native submit also renders/tokenizes history. Event/future polls wait
    // at most 50 ms. Prefill checks scan O(R) detached request rows after
    // releasing the snapshot locks and write one small frame on a transition.
    // Reasoning frames cost O(F + S) CPU work for F native fragments and S
    // projected bytes, with one sink write per nonempty reasoning fragment.
    // Sink writes and native cancel/drain may block. Provider HTTP runs
    // outside this mutex, and shutdown signals the shared stop source before
    // acquiring it.
    const std::lock_guard lock(request_mutex_);
    try {
      if (search_stop_.stop_requested()) { abort_locked(); return false; }
      if (!sink.is_writable()) {
        abort_locked();
        return false;
      }
      if (!numerical_requests_.empty())
        return provide_numerical();
      if (response_info_ &&
          response_info_->protocol == GenerationProtocol::ChatCompletions &&
          !response_created_) {
        const auto frame = sse_frame(chat_completion_object(
            *response_info_,
            Json::array({{{"index", 0},
                          {"delta", {{"role", "assistant"}, {"content", ""}}},
                          {"finish_reason", nullptr}}}),
            true));
        if (!sink.write(frame.data(), frame.size())) {
          abort_locked();
          return false;
        }
        response_created_ = true;
        return true;
      }
      if (response_info_ &&
          response_info_->protocol == GenerationProtocol::Responses &&
          !response_created_) {
        const auto created = responses_item_frame(
            "response.created",
            {{"response",
              response_object(*response_info_, "in_progress", "", 0, 0)}});
        if (!created.empty() && !sink.write(created.data(), created.size())) {
          abort_locked();
          return false;
        }
        response_created_ = true;
        return true;
      }
      if (response_info_ && response_info_->search &&
          std::chrono::steady_clock::now() - last_heartbeat_at_ >= std::chrono::seconds(5)) {
        last_heartbeat_at_ = std::chrono::steady_clock::now();
        // SSE comments preserve the existing event/sequence protocol while
        // reasoning or external search has no display-text delta yet.
        constexpr std::string_view heartbeat = ": operation active\n\n";
        if (!sink.write(heartbeat.data(), heartbeat.size())) { abort_locked(); return false; }
        return true;
      }
      if (search_task_) {
        if (!search_task_->ready_for(std::chrono::milliseconds(50))) return true;
        auto replies = search_task_->take();
        search_task_.reset();
        log_chat_timing("search_results_ready", web_request_id_);
        for (std::size_t index = 0; index < replies.size(); ++index) {
          const auto &call = pending_calls_[index];
          const auto &reply = replies[index];
          searches_.push_back({{"call_id", call.id()}, {"result", reply.model_value}});
          messages_.emplace_back("tool", "", "",
              std::vector<vulformer::application::ToolCall>{}, call.id(), reply.model_value.dump());
          if (detailed_chat_logging()) {
            const Json entry{{"request", web_request_id_}, {"call_id", call.id()},
                {"provider", response_info_->search->provider()}, {"http_status", reply.http_status},
                {"error", reply.model_value.contains("error") ? Json(reply.model_value["error"]["code"]) : Json(nullptr)},
                {"results", reply.model_value["results"].size()},
                {"credits", reply.provider_credits ? Json(*reply.provider_credits) : Json(nullptr)}};
            emit_diagnostic_record("SEARCH_RESULT " + entry.dump() + "\n");
          }
        }
        pending_calls_.clear();
        std::vector<VulformerChatNativeMessage> messages;
        for (const auto &message : messages_)
          messages.push_back(native_message_view(message));
        vulformer_tool_output_options policy{};
        vulformer_tool_output_options_init(&policy);
        const auto left = response_info_->max_search_calls - search_calls_;
        policy.choice = left ? VULFORMER_TOOL_CHOICE_AUTO : VULFORMER_TOOL_CHOICE_NONE;
        policy.maximum_calls = std::max(1U, left);
        VulformerChatNativeStatus submitted{};
        log_chat_timing("search_continuation_submit", web_request_id_);
        request_ = vulformer_chat_native_submit_response(
            response_info_->server, messages.data(), messages.size(),
            &response_info_->sampling, continuation_.get(), 1,
            response_info_->max_output_tokens
                ? response_info_->max_output_tokens - total_completion_tokens_ : 0,
            web_request_id_.c_str(), 0, 0,
            &submitted, &policy, nullptr, nullptr, response_info_->thinking_mode);
        log_chat_timing("search_continuation_admitted", web_request_id_, &submitted);
        continuation_.reset();
        if (!request_) {
          log_chat_event("search_continuation_rejected", web_request_id_, &submitted);
          const auto [unused, code] = status_mapping(submitted);
          (void)unused;
          const auto reason = status_reason(submitted);
          return internal_failure(sink, code,
              reason.empty() ? std::string_view("native search continuation admission failed") : std::string_view(reason));
        }
        native_sequence_ = 0;
        raw_text_.clear();
      }
      VulformerChatNativeEvent event{};
      event.version = kAdapterVersion;
      VulformerChatNativeStatus status{};
      const auto returned = vulformer_chat_native_request_next_event(
          request_, 50, &event, &status);
      if (returned == VULFORMER_STATUS_TIMEOUT && status.code == returned) {
        report_waiting(request_);
        return report_prefill(sink);
      }
      if (returned != VULFORMER_STATUS_OK || status.code != returned)
        return internal_failure(sink);
      last_event_at_ = std::chrono::steady_clock::now();
      if (native_sequence_ == 0)
        log_chat_event("first_event", web_request_id_, &status, 0, 0, 0, 0,
                       {event.request_id, event.request_id_size});
      if (event.sequence != native_sequence_++)
        return internal_failure(sink);
      if (event.kind == VULFORMER_EVENT_TEXT_DELTA) {
        if (prefilling_ && !emit_prefill(sink, false))
          return false;
        raw_text_.append(event.text);
        const auto delivered = text_event(event, sink);
        registry_.notify_progress();
        return delivered;
      }
      if (event.kind == VULFORMER_EVENT_TERMINAL) {
        const auto delivered = terminal_event(event, sink);
        registry_.notify_progress(true);
        return delivered;
      }
      return internal_failure(sink);
    } catch (...) {
      return internal_failure(sink);
    }
  }

  void abort() noexcept {
    search_stop_.request_stop();
    // Per-operation lock: O(B) cancellation/drain of B numerical members,
    // or one generation handle; native drain may block. No registry lock held.
    const std::lock_guard lock(request_mutex_);
    abort_locked();
  }

  void cancel_for_shutdown() noexcept {
    // This is intent for the complete HTTP/native operation, including the
    // interval in which its terminal native request has yielded to search.
    log_chat_event("shutdown_cancel", web_request_id_);
    search_stop_.request_stop();
    // Per-operation intent is O(B); native cancellation takes its own locks.
    // A concurrent provide may hold this mutex for its bounded poll or I/O.
    const std::lock_guard lock(request_mutex_);
    VulformerChatNativeStatus status{};
    for (const auto &item : numerical_requests_)
      if (item)
        (void)vulformer_chat_native_request_cancel(item.get(), &status);
    if (!request_)
      return;
    (void)vulformer_chat_native_request_cancel(request_, &status);
    log_chat_event("shutdown_cancel_result", web_request_id_, &status,
                   web_sequence_);
  }


private:
  void abort_locked() noexcept {
    search_stop_.request_stop();
    if (!request_ && numerical_requests_.empty())
      return;
    log_chat_event("cancel_drain_begin", web_request_id_, nullptr,
                   web_sequence_);
    VulformerChatNativeStatus status{};
    // Signal every member before draining any: one list shares native capacity.
    for (const auto &item : numerical_requests_)
      if (item)
        (void)vulformer_chat_native_request_cancel(item.get(), &status);
    numerical_requests_.clear();
    numerical_results_.clear();
    if (request_) {
      (void)vulformer_chat_native_request_cancel_drain_release(request_, &status);
      request_ = nullptr;
    }
    log_chat_event("cancel_drain_end", web_request_id_, &status, web_sequence_);
    registry_.notify_progress(true);
  }

  bool emit_prefill(httplib::DataSink &sink, bool prefilling) {
    if (response_info_->agent_events) {
      response_info_->agent_events("model.phase",
          {{"phase", prefilling ? "prefilling" : "generating"}});
      prefilling_ = prefilling;
      return true;
    }
    const std::string_view frame = prefilling ? ": vulformer phase=prefilling\n\n"
                                              : ": vulformer phase=generating\n\n";
    if (!sink.write(frame.data(), frame.size())) {
      abort_locked();
      return false;
    }
    prefilling_ = prefilling;
    return true;
  }

  bool report_prefill(httplib::DataSink &sink) {
    if (!response_info_ || !response_info_->observe_prefill || native_sequence_)
      return true;
    const auto now = std::chrono::steady_clock::now();
    if (now < next_prefill_sample_)
      return true;
    next_prefill_sample_ = now + vulformer::native_prefill_observation_period;
    const auto observed =
        vulformer::native_model_service_request_prefill_progress(request_->request);
    if (!observed)
      return true;
    if (observed->prefilling != prefilling_) {
      last_prefill_report_ = now;
      reported_prefill_tokens_ = observed->prefilled_tokens;
      return emit_prefill(sink, observed->prefilling);
    }
    // Long CPU KV prefills can exceed the browser silence budget. Only
    // advancing this request may renew it, never a repeated snapshot.
    if (!prefilling_ || response_info_->agent_events ||
        observed->prefilled_tokens <= reported_prefill_tokens_ ||
        now - last_prefill_report_ < std::chrono::seconds(5))
      return true;
    const auto frame = ": vulformer prefilled_tokens=" +
                       std::to_string(observed->prefilled_tokens) + "\n\n";
    if (!sink.write(frame.data(), frame.size())) {
      abort_locked();
      return false;
    }
    reported_prefill_tokens_ = observed->prefilled_tokens;
    last_prefill_report_ = now;
    return true;
  }

  void report_waiting(VulformerChatNativeRequest *waiting_request) {
    const auto now = std::chrono::steady_clock::now();
    if (detailed_chat_logging() &&
        now - last_event_at_ >= std::chrono::seconds(15) &&
        now - last_stall_report_at_ >= std::chrono::seconds(15)) {
      last_stall_report_at_ = now;
      vulformer_chat_native_request_log_stall(
          waiting_request,
          std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                                last_event_at_)
              .count());
    }
    if (detailed_chat_logging() &&
        now - last_event_at_ >= std::chrono::seconds(5) &&
        now - last_wait_report_at_ >= std::chrono::seconds(5)) {
      last_wait_report_at_ = now;
      log_chat_event("waiting_for_event", web_request_id_, nullptr,
                     web_sequence_, 0, 0, 0, {}, {},
                     std::chrono::duration_cast<std::chrono::milliseconds>(
                         now - last_event_at_)
                         .count());
    }
  }

  bool provide_numerical() {
    auto fail = [&](vulformer_status_t status) {
      const auto [http_status, code] = status_mapping(status);
      (void)http_status;
      completed_response_ = {
          {"error",
           {{"code", code},
            {"message",
             status.reason[0]
                 ? std::string(status.reason)
                 : std::string(
                       "numerical task did not complete successfully")}}}};
      log_chat_event("task_failed", web_request_id_, &status);
      abort_locked();
      finished_ = true;
      return true;
    };
    VulformerChatNativeRequest *pending = nullptr;
    // Drain every ready member before waiting: a long first input must not
    // retain a completed peer's execution slot. Results keep input indices.
    for (std::size_t index = 0; index < numerical_requests_.size(); ++index) {
      auto &request = numerical_requests_[index];
      if (!request)
        continue;
      auto status = vulformer_request_wait(request->request, 0);
      if (status.code == VULFORMER_STATUS_WOULD_BLOCK ||
          status.code == VULFORMER_STATUS_TIMEOUT) {
        if (!pending)
          pending = request.get();
        continue;
      }
      if (status.code != VULFORMER_STATUS_OK)
        return fail(status);
      vulformer_result *raw = nullptr;
      status = vulformer_request_take_result(request->request, &raw);
      if (status.code != VULFORMER_STATUS_OK)
        return fail(status);
      NativeResultOwner result(raw);
      vulformer_result_info info{};
      info.struct_size = sizeof(info);
      info.api_version = VULFORMER_API_VERSION;
      status = vulformer_result_get_info(raw, &info);
      if (status.code != VULFORMER_STATUS_OK)
        return fail(status);
      if (info.terminal_state != VULFORMER_REQUEST_SUCCEEDED ||
          info.terminal_status.code != VULFORMER_STATUS_OK)
        return fail(info.terminal_status.code == VULFORMER_STATUS_OK
                        ? vulformer_status_t{VULFORMER_STATUS_CANCELLED,
                                             "numerical task was cancelled"}
                        : info.terminal_status);
      last_event_at_ = std::chrono::steady_clock::now();
      total_prompt_tokens_ += info.usage.prompt_tokens;
      log_chat_event("task_result", web_request_id_, nullptr, index, 0,
                     info.usage.prompt_tokens, 0,
                     {info.request_id.data, info.request_id.size},
                     info.finish_reason);
      numerical_results_[index] = std::move(result);
      request.reset();
      registry_.notify_progress(true);
    }
    if (pending) {
      const auto status = vulformer_request_wait(pending->request, 50);
      if (status.code == VULFORMER_STATUS_TIMEOUT ||
          status.code == VULFORMER_STATUS_WOULD_BLOCK)
        report_waiting(pending);
      else if (status.code != VULFORMER_STATUS_OK)
        return fail(status);
      return true;
    }
    completed_response_ = {{"model", numerical_model_},
                           {"usage",
                            {{"prompt_tokens", total_prompt_tokens_},
                             {"total_tokens", total_prompt_tokens_}}}};
    auto &output = completed_response_;
    if (numerical_format_ == NumericalFormat::EmbeddingsFloat ||
        numerical_format_ == NumericalFormat::EmbeddingsBase64) {
      output["object"] = "list";
      output["data"] = Json::array();
      for (std::size_t i = 0; i < numerical_results_.size(); ++i) {
        vulformer_embedding_result result{};
        result.struct_size = sizeof(result);
        result.api_version = VULFORMER_API_VERSION;
        const auto status = vulformer_result_get_embedding(
            numerical_results_[i].get(), &result);
        if (status.code != VULFORMER_STATUS_OK)
          return fail(status);
        Json vector;
        if (numerical_format_ == NumericalFormat::EmbeddingsBase64) {
          std::string bytes(result.dimensions * sizeof(float), '\0');
          for (std::size_t d = 0; d < result.dimensions; ++d)
            vulformer::bytes::store_little_u32(
                std::bit_cast<std::uint32_t>(result.values[d]),
                std::span<std::uint8_t, 4>(
                    reinterpret_cast<std::uint8_t *>(bytes.data()) + 4 * d, 4));
          vector = httplib::detail::base64_encode(bytes);
        } else {
          vector = Json::array();
          for (std::size_t d = 0; d < result.dimensions; ++d)
            vector.push_back(result.values[d]);
        }
        output["data"].push_back({{"object", "embedding"},
                                  {"index", i},
                                  {"embedding", std::move(vector)}});
      }
    } else {
      std::vector<const vulformer_result *> results;
      for (const auto &item : numerical_results_)
        results.push_back(item.get());
      std::vector<std::size_t> order(results.size());
      const auto status = vulformer_reranking_sort(
          results.data(), results.size(), order.data());
      if (status.code != VULFORMER_STATUS_OK)
        return fail(status);
      output["results"] = Json::array();
      for (std::size_t rank = 0;
           rank < std::min(numerical_top_n_, order.size()); ++rank) {
        vulformer_reranking_result result{};
        result.struct_size = sizeof(result);
        result.api_version = VULFORMER_API_VERSION;
        const auto status =
            vulformer_result_get_reranking(results[order[rank]], &result);
        if (status.code != VULFORMER_STATUS_OK)
          return fail(status);
        output["results"].push_back(
            {{"index", result.document_index},
             {"relevance_score", result.score},
             {"truncated_tokens", result.truncated_tokens}});
        if (numerical_format_ == NumericalFormat::Score)
          output["score"] = result.score;
      }
    }
    numerical_requests_.clear();
    numerical_results_.clear();
    finished_ = true;
    log_chat_event("task_complete", web_request_id_, nullptr, 0, 0,
                   total_prompt_tokens_);
    return true;
  }

  bool write_done(httplib::DataSink &sink, const std::string &frame) {
    if (!sink.write(frame.data(), frame.size()) ||
        !sink.write(kDoneFrame.data(), kDoneFrame.size())) {
      abort_locked();
      return false;
    }
    sink.done();
    finished_ = true;
    return true;
  }

  bool chat_completion_delta(const VulformerChatNativeEvent &event,
                             httplib::DataSink &sink) {
    std::string frames;
    const auto emit = [&](Json delta) {
      frames += sse_frame(
          chat_completion_object(*response_info_,
                                 Json::array({{{"index", 0},
                                               {"delta", std::move(delta)},
                                               {"finish_reason", nullptr}}}),
                                 true));
      ++web_sequence_;
    };
    if (event.fragments.empty()) {
      const auto &text = event.display_text ? *event.display_text : event.text;
      if (!text.empty()) {
        text_.append(text);
        emit({{"content", text}});
      }
    } else
      for (const auto &fragment : event.fragments) {
        if (fragment.kind == VULFORMER_OUTPUT_FRAGMENT_TEXT)
          text_.append(fragment.delta);
        if (const auto delta =
                vulformer::web_chat::completion_fragment(fragment))
          emit(*delta);
      }
    if (!frames.empty() && !sink.write(frames.data(), frames.size())) {
      abort_locked();
      return false;
    }
    if (!frames.empty() && !first_text_streamed_) {
      first_text_streamed_ = true;
      pref_web_event("first_token_streamed", web_request_id_);
    }
    return true;
  }

  std::string responses_item_frame(std::string_view kind, Json event) {
    event["type"] = kind;
    event["sequence_number"] = web_sequence_++;
    if (response_info_->agent_events) {
      response_info_->agent_events(kind, AgentJson(event));
      return {};
    }
    return sse_named_frame(kind, event);
  }

  bool responses_client_delta(const VulformerChatNativeEvent &event,
                              httplib::DataSink &sink) {
    std::string frames;
    const auto emit_text = [&](std::string_view text) {
      if (text.empty())
        return;
      if (!responses_text_index_) {
        responses_text_index_ = responses_items_.size();
        auto &item = responses_items_.emplace_back(
            Json{{"id", "msg_" + response_info_->id.substr(5)},
                 {"type", "message"}, {"role", "assistant"},
                 {"status", "in_progress"}, {"content", Json::array()}});
        frames += responses_item_frame(
            "response.output_item.added",
            {{"output_index", *responses_text_index_}, {"item", item}});
        auto &part = item["content"].emplace_back(
            Json{{"type", "output_text"}, {"text", ""},
                 {"annotations", Json::array()}});
        frames += responses_item_frame(
            "response.content_part.added",
            {{"item_id", item["id"]}, {"output_index", *responses_text_index_},
             {"content_index", 0}, {"part", part}});
      }
      text_.append(text);
      frames += responses_item_frame(
          "response.output_text.delta",
          {{"response_id", response_info_->id},
           {"item_id", responses_items_[*responses_text_index_]["id"]},
           {"output_index", *responses_text_index_}, {"content_index", 0},
           {"delta", text}});
    };
    if (event.fragments.empty())
      emit_text(event.display_text ? *event.display_text : event.text);
    for (const auto &fragment : event.fragments) {
      switch (fragment.kind) {
      case VULFORMER_OUTPUT_FRAGMENT_TEXT:
        emit_text(fragment.delta);
        break;
      case VULFORMER_OUTPUT_FRAGMENT_CALL_BEGIN: {
        if (fragment.call_index != responses_function_indices_.size())
          return internal_failure(sink);
        const auto index = responses_items_.size();
        responses_function_indices_.push_back(index);
        const auto id = "fc_" + response_info_->id.substr(5) + "_" +
                        std::to_string(fragment.call_index);
        auto &item = responses_items_.emplace_back(
            Json{{"id", id}, {"type", "function_call"}, {"status", "in_progress"},
                 {"name", fragment.name}, {"call_id", fragment.id},
                 {"arguments", ""}});
        frames += responses_item_frame("response.output_item.added",
                                       {{"output_index", index}, {"item", item}});
        break;
      }
      case VULFORMER_OUTPUT_FRAGMENT_ARGUMENTS_JSON: {
        if (fragment.call_index >= responses_function_indices_.size())
          return internal_failure(sink);
        const auto index = responses_function_indices_[fragment.call_index];
        frames += responses_item_frame(
            "response.function_call_arguments.delta",
            {{"item_id", responses_items_[index]["id"]},
             {"output_index", index}, {"delta", fragment.delta}});
        break;
      }
      default:
        break;
      }
    }
    if (!frames.empty() && !sink.write(frames.data(), frames.size())) {
      abort_locked();
      return false;
    }
    if (!frames.empty() && !first_text_streamed_) {
      first_text_streamed_ = true;
      pref_web_event("first_token_streamed", web_request_id_);
    }
    return true;
  }

  bool finish_responses_client_items(const VulformerChatNativeResult &result,
                                     Json &response, std::string &frames) {
    if (result.tool_calls.size() != responses_function_indices_.size())
      return false;
    for (std::size_t call = 0; call < result.tool_calls.size(); ++call) {
      auto &item = responses_items_[responses_function_indices_[call]];
      const auto &value = result.tool_calls[call];
      if (item["call_id"] != value.id() || item["name"] != value.name())
        return false;
      item["arguments"] = value.arguments();
    }
    for (std::size_t index = 0; index < responses_items_.size(); ++index) {
      auto &item = responses_items_[index];
      item["status"] = "completed";
      if (item["type"] == "function_call") {
        frames += responses_item_frame(
            "response.function_call_arguments.done",
            {{"item_id", item["id"]}, {"output_index", index},
             {"name", item["name"]}, {"arguments", item["arguments"]}});
      } else {
        auto &part = item["content"][0];
        part["text"] = text_;
        frames += responses_item_frame(
            "response.output_text.done",
            {{"item_id", item["id"]}, {"output_index", index},
             {"content_index", 0}, {"text", text_}});
        frames += responses_item_frame(
            "response.content_part.done",
            {{"item_id", item["id"]}, {"output_index", index},
             {"content_index", 0}, {"part", part}});
      }
      frames += responses_item_frame("response.output_item.done",
                                     {{"output_index", index}, {"item", item}});
    }
    response["output"] = std::move(responses_items_);
    return true;
  }

  bool text_event(const VulformerChatNativeEvent &event,
                  httplib::DataSink &sink) {
    if (response_info_ &&
        response_info_->protocol == GenerationProtocol::ChatCompletions)
      return chat_completion_delta(event, sink);
    if (response_info_ && response_info_->observe_reasoning) {
      constexpr std::string_view kind = "vulformer.reasoning.delta";
      for (const auto &fragment : event.fragments) {
        if (fragment.kind != VULFORMER_OUTPUT_FRAGMENT_REASONING ||
            fragment.delta.empty())
          continue;
        const auto frame = responses_item_frame(
            kind, {{"response_id", response_info_->id}, {"delta", fragment.delta}});
        if (!frame.empty() && !sink.write(frame.data(), frame.size())) {
          abort_locked();
          return false;
        }
      }
    }
    if (response_info_ &&
        response_info_->protocol == GenerationProtocol::Responses &&
        response_info_->client_functions)
      return responses_client_delta(event, sink);
    const auto &display = event.display_text ? *event.display_text : event.text;
    if (display.empty()) return true;
    const auto frame =
        response_info_ &&
                response_info_->protocol == GenerationProtocol::Responses
            ? sse_named_frame("response.output_text.delta",
                              {{"type", "response.output_text.delta"},
                               {"sequence_number", web_sequence_},
                               {"response_id", response_info_->id},
                               {"output_index", 0},
                               {"content_index", 0},
                               {"delta", display}})
            : sse_frame({{"type", "delta"},
                         {"requestId", web_request_id_},
                         {"sequence", web_sequence_},
                         {"text", display}});
    text_.append(display);
    ++web_sequence_;
    if (web_sequence_ % 64 == 0)
      log_chat_event("progress", web_request_id_, nullptr, web_sequence_);
    if (!sink.write(frame.data(), frame.size())) {
      abort_locked();
      return false;
    }
    if (!first_text_streamed_) {
      first_text_streamed_ = true;
      pref_web_event("first_token_streamed", web_request_id_);
    }
    return true;
  }

  bool terminal_event(const VulformerChatNativeEvent &event,
                      httplib::DataSink &sink) {
    VulformerChatNativeResult result{};
    result.version = kAdapterVersion;
    VulformerChatNativeStatus status{};
    const auto returned =
        vulformer_chat_native_request_take_result(request_, &result, &status);
    if (returned != VULFORMER_STATUS_OK || status.code != returned)
      return internal_failure(sink);
    std::shared_ptr<vulformer_continuation> continuation(
        result.continuation, vulformer_continuation_free);
    const auto usage_sum = vulformer::checked::try_add(
        result.prompt_tokens, result.completion_tokens);
    const bool consistent =
        event.request_id_size != 0 &&
        event.request_id_size == result.request_id_size &&
        std::equal(event.request_id, event.request_id + event.request_id_size,
                   result.request_id) &&
        event.terminal_state == result.terminal_state &&
        event.finish_reason == result.finish_reason &&
        event.prompt_tokens == result.prompt_tokens &&
        event.completion_tokens == result.completion_tokens &&
        event.total_tokens == result.total_tokens &&
        event.terminal_status.code == result.terminal_status.code &&
        raw_text_ == result.text && usage_sum &&
        result.total_tokens == usage_sum.value();
    log_chat_event(
        "terminal", web_request_id_, &event.terminal_status, web_sequence_, 0,
        result.prompt_tokens, result.completion_tokens,
        {result.request_id, result.request_id_size}, event.finish_reason);
    VulformerChatNativeStatus release_status{};
    (void)vulformer_chat_native_request_release(request_, &release_status);
    request_ = nullptr;
    log_chat_event("release", web_request_id_, &release_status, web_sequence_);
    if (!consistent) return internal_failure(sink);
    if (((event.display_text && !event.display_text->empty()) ||
         !event.fragments.empty()) &&
        !text_event(event, sink))
      return false;
    total_prompt_tokens_ += result.prompt_tokens;
    total_completion_tokens_ += result.completion_tokens;
    total_reused_tokens_ += result.reused_prompt_tokens;
    if (response_info_ && response_info_->search &&
        result.terminal_state == VULFORMER_REQUEST_SUCCEEDED &&
        result.terminal_status.code == VULFORMER_STATUS_OK &&
        result.finish_reason == VULFORMER_FINISH_TOOL_CALLS) {
      if (response_info_->max_output_tokens &&
          total_completion_tokens_ >= response_info_->max_output_tokens)
        return internal_failure(sink, "OUTPUT_TOKEN_LIMIT",
            "Search stopped at max_output_tokens before its answer could continue; increase the output token limit.");
      if (!continuation || result.tool_calls.empty() ||
          result.tool_calls.size() > response_info_->max_search_calls - search_calls_)
        return internal_failure(sink);
      messages_.emplace_back("assistant", result.content,
                                            result.reasoning, result.tool_calls);
      pending_calls_ = std::move(result.tool_calls);
      search_calls_ += static_cast<std::uint32_t>(pending_calls_.size());
      continuation_ = std::move(continuation);
      if (detailed_chat_logging())
        for (const auto &call : pending_calls_) {
          const Json entry{{"request", web_request_id_}, {"call_id", call.id()},
              {"name", call.name()}, {"provider", response_info_->search->provider()}};
          emit_diagnostic_record("SEARCH_PLANNED_CALL " + entry.dump() + "\n");
        }
      log_chat_timing("search_dispatch", web_request_id_);
      search_task_ = std::make_unique<SearchTask>(response_info_->search,
                                                 pending_calls_, search_stop_);
      return true;
    }

    if (response_info_ &&
        response_info_->protocol == GenerationProtocol::ChatCompletions) {
      const bool succeeded =
          result.terminal_state == VULFORMER_REQUEST_SUCCEEDED &&
          result.terminal_status.code == VULFORMER_STATUS_OK &&
          (result.finish_reason == VULFORMER_FINISH_STOP ||
           result.finish_reason == VULFORMER_FINISH_LENGTH ||
           result.finish_reason == VULFORMER_FINISH_TOOL_CALLS);
      if (!succeeded)
        return internal_failure(sink, "GENERATION_FAILED",
                                status_reason(result.terminal_status));
      const auto reason =
          result.finish_reason == VULFORMER_FINISH_TOOL_CALLS ? "tool_calls"
          : result.finish_reason == VULFORMER_FINISH_STOP     ? "stop"
                                                              : "length";
      auto message = vulformer::web_chat::completion_message(result);
      completed_response_ =
          chat_completion_object(*response_info_,
                                 Json::array({{{"index", 0},
                                               {"message", std::move(message)},
                                               {"finish_reason", reason}}}),
                                 false);
      completed_response_["usage"] =
          completion_usage(total_prompt_tokens_, total_completion_tokens_);
      auto frame = sse_frame(
          chat_completion_object(*response_info_,
                                 Json::array({{{"index", 0},
                                               {"delta", Json::object()},
                                               {"finish_reason", reason}}}),
                                 true));
      if (response_info_->include_usage) {
        auto usage =
            chat_completion_object(*response_info_, Json::array(), true);
        usage["usage"] = completed_response_["usage"];
        frame += sse_frame(usage);
      }
      return write_done(sink, frame);
    }

    if (response_info_ &&
        response_info_->protocol == GenerationProtocol::Responses) {
      Json response;
      // COMMIT requires a native TOOL_CALLS termination. A token limit can
      // leave parsed calls in a native result without authorizing execution.
      if (response_info_->client_functions &&
          result.finish_reason == VULFORMER_FINISH_LENGTH &&
          !responses_function_indices_.empty())
        return internal_failure(
            sink, "OUTPUT_TOKEN_LIMIT",
            "The token limit was reached before the tool response completed.");
      const bool succeeded =
          event.terminal_state == VULFORMER_REQUEST_SUCCEEDED &&
          event.terminal_status.code == VULFORMER_STATUS_OK &&
          (event.finish_reason == VULFORMER_FINISH_STOP ||
           event.finish_reason == VULFORMER_FINISH_LENGTH ||
           (response_info_->client_functions &&
            event.finish_reason == VULFORMER_FINISH_TOOL_CALLS &&
            !result.tool_calls.empty()));
      if (succeeded) {
        if (!response_info_->image_input &&
            (!continuation || (!response_info_->history && !response_info_->agent_events)))
          return internal_failure(sink);
        response = response_object(
            *response_info_, "completed", text_, total_prompt_tokens_,
            total_completion_tokens_, total_reused_tokens_);
        response["vulformer_finish_reason"] =
            result.finish_reason == VULFORMER_FINISH_TOOL_CALLS ? "tool_calls"
            : result.finish_reason == VULFORMER_FINISH_LENGTH  ? "length"
                                                              : "stop";
        std::string frames;
        if (response_info_->client_functions &&
            !finish_responses_client_items(result, response, frames))
          return internal_failure(sink);
        if (response_info_->search) response["vulformer_searches"] = searches_;
        if (response_info_->agent_events) {
          AgentModelOutput output;
          output.finish = response.at("vulformer_finish_reason").get<std::string>();
          output.usage = AgentJson(response.at("usage"));
          output.usage["reused_prompt_tokens"] = total_reused_tokens_;
          output.text = text_;
          if (!result.content.empty() || !result.reasoning.empty()) {
            AgentJson item{{"type", "message"}, {"role", "assistant"},
                           {"content", result.content}};
            if (!result.reasoning.empty())
              item["reasoning_content"] = result.reasoning;
            output.items.push_back(std::move(item));
          }
          for (const auto &call : result.tool_calls)
            output.items.push_back({{"type", "function_call"}, {"call_id", call.id()},
                                    {"name", call.name()}, {"arguments", call.arguments()}});
          output.continuation = std::move(continuation);
          agent_output_ = std::move(output);
        } else if (!response_info_->image_input) {
          messages_.emplace_back("assistant", result.content, result.reasoning,
                                 std::move(result.tool_calls));
          auto retained_bytes = response.dump().size();
          for (const auto &message : messages_)
            retained_bytes += message.bytes();
          auto retained = std::make_shared<RetainedResponse>(
              response_info_->id, std::move(messages_), std::move(continuation),
              response, retained_bytes, response_info_->response_lease);
          if (!response_info_->history->insert(std::move(retained)))
            return internal_failure(sink);
        }
        completed_response_ = response;
        frames += responses_item_frame("response.completed",
                                      {{"response", std::move(response)}});
        return write_done(sink, frames);
      }
      response = response_object(*response_info_, "failed", "", 0, 0);
      auto reason = status_reason(event.terminal_status);
      response["error"] = {
          {"code", event.terminal_status.code},
          {"message", reason.empty() ? "native generation failed" : reason}};
      completed_response_ = response;
      return write_done(sink,
                        sse_named_frame("response.failed",
                                        {{"type", "response.failed"},
                                         {"sequence_number", web_sequence_},
                                         {"response", std::move(response)}}));
    }

    std::string frame;
    if (event.terminal_state == VULFORMER_REQUEST_SUCCEEDED &&
        event.terminal_status.code == VULFORMER_STATUS_OK &&
        (event.finish_reason == VULFORMER_FINISH_STOP ||
         event.finish_reason == VULFORMER_FINISH_LENGTH)) {
      frame = sse_frame(
          {{"type", "finish"},
           {"requestId", web_request_id_},
           {"sequence", web_sequence_},
           {"reason",
            event.finish_reason == VULFORMER_FINISH_STOP ? "stop" : "length"},
           {"usage",
            {{"promptTokens", total_prompt_tokens_},
             {"completionTokens", total_completion_tokens_},
             {"totalTokens", total_prompt_tokens_ + total_completion_tokens_}}}});
    } else {
      const auto [unused, code] = status_mapping(event.terminal_status);
      (void)unused;
      auto message = status_reason(event.terminal_status);
      if (message.empty())
        message = "native generation failed";
      if (message.size() > kDiagnosticLimit)
        message.resize(kDiagnosticLimit);
      frame = sse_frame({{"type", "error"},
                         {"requestId", web_request_id_},
                         {"sequence", web_sequence_},
                         {"code", code},
                         {"message", message}});
    }
    return write_done(sink, frame);
  }

  bool internal_failure(httplib::DataSink &sink,
                        std::string_view code = "INTERNAL_ERROR",
                        std::string_view message = {}) noexcept {
    log_chat_event(code == "OUTPUT_TOKEN_LIMIT" ? "output_token_limit"
                   : message.empty() ? "stream_validation_failure" : "response_processing_failure", web_request_id_, nullptr,
                   web_sequence_);
    abort_locked();
    try {
      if (!numerical_model_.empty()) {
        completed_response_ = {
            {"error",
             {{"code", code},
              {"message",
               message.empty()
                   ? std::string_view("native numerical operation failed")
                   : message}}}};
        finished_ = true;
        return true;
      }
      if (response_info_ &&
          response_info_->protocol == GenerationProtocol::ChatCompletions) {
        completed_response_ = {
            {"error",
             {{"code", code},
              {"message", message.empty()
                              ? std::string_view("native generation failed")
                              : message},
              {"type", "server_error"}}}};
        return write_done(sink, sse_frame(completed_response_));
      }
      if (response_info_ &&
          response_info_->protocol == GenerationProtocol::Responses) {
        auto response = response_object(*response_info_, "failed", "", 0, 0);
        response["error"] = {
            {"code", code},
            {"message", message.empty() ? std::string_view("native Responses stream failed validation") : message}};
        completed_response_ = response;
        return write_done(sink,
                          sse_named_frame("response.failed",
                                          {{"type", "response.failed"},
                                           {"sequence_number", web_sequence_},
                                           {"response", std::move(response)}}));
      }
      const auto frame =
          sse_frame({{"type", "error"},
                     {"requestId", web_request_id_},
                     {"sequence", web_sequence_},
                     {"code", code},
                     {"message", message.empty() ? std::string_view("the native CHAT stream failed validation") : message}});
      return write_done(sink, frame);
    } catch (...) {
    }
    return false;
  }

public:
  bool finished() const noexcept { return finished_; }
  const Json &completed_response() const noexcept { return completed_response_; }
  std::optional<AgentModelOutput> take_agent_output() { return std::move(agent_output_); }

private:
  std::vector<NativeRequestOwner> numerical_requests_;
  std::vector<NativeResultOwner> numerical_results_;
  NumericalFormat numerical_format_ = NumericalFormat::EmbeddingsFloat;
  std::size_t numerical_top_n_ = 0;
  std::string numerical_model_;
  std::stop_source search_stop_;
  std::unique_ptr<SearchTask> search_task_;
  std::vector<vulformer::application::ToolCall> pending_calls_;
  std::shared_ptr<vulformer_continuation> continuation_;
  std::uint32_t search_calls_ = 0;
  std::uint64_t total_prompt_tokens_ = 0, total_completion_tokens_ = 0;
  std::uint64_t total_reused_tokens_ = 0;
  std::string raw_text_;
  Json completed_response_;
  std::optional<AgentModelOutput> agent_output_;
  Json searches_ = Json::array();
  bool finished_ = false;
  VulformerChatNativeRequest *request_ = nullptr;
  std::mutex request_mutex_;
  std::string web_request_id_;
  std::unique_ptr<HttpRequestLease> lease_;
  HttpOperationRegistry &registry_;
  std::uint64_t native_sequence_ = 0;
  std::uint64_t web_sequence_ = 0;
  std::chrono::steady_clock::time_point last_event_at_ =
      std::chrono::steady_clock::now();
  std::chrono::steady_clock::time_point last_heartbeat_at_ = last_event_at_;
  std::chrono::steady_clock::time_point last_wait_report_at_ = last_event_at_;
  std::chrono::steady_clock::time_point last_stall_report_at_ = last_event_at_;
  std::chrono::steady_clock::time_point next_prefill_sample_{};
  std::chrono::steady_clock::time_point last_prefill_report_{};
  std::size_t reported_prefill_tokens_ = 0;
  bool prefilling_ = false;
  std::string text_;
  Json responses_items_ = Json::array();
  std::optional<std::size_t> responses_text_index_;
  std::vector<std::size_t> responses_function_indices_;
  std::optional<GenerationResponseInfo> response_info_;
  std::vector<ChatMessage> messages_;
  bool response_created_ = false;
  bool first_text_streamed_ = false;
};

bool HttpOperationRegistry::add(
    const std::shared_ptr<HttpOperation> &stream) noexcept {
  // Amortized O(1), or O(N) when growing the weak registry and the storage
  // used for the shutdown snapshot. No native calls under this lock.
  const std::lock_guard lock(mutex_);
  if (shutting_down_)
    return false;
  try {
    operations_.emplace_back(stream.get(), stream);
    try {
      shutdown_snapshot_.reserve(operations_.capacity());
    } catch (const std::bad_alloc &) {
      operations_.pop_back();
      return false;
    }
  } catch (const std::bad_alloc &) {
    return false;
  }
  return true;
}

bool HttpOperationRegistry::abort_response(std::string_view id) noexcept {
  std::shared_ptr<HttpOperation> operation;
  {
    // O(N) immutable-ID comparisons for N active streams. Registry removal
    // protects raw identity access even during an object's destructor. Acquire
    // at most one strong owner; destroy it and drain native work after unlock.
    const std::lock_guard lock(mutex_);
    for (const auto &entry : operations_)
      if (entry.first->names_response(id)) {
        operation = entry.second.lock();
        break;
      }
  }
  if (!operation)
    return false;
  // Existing abort serializes with terminal publication through request_mutex_.
  // Removing retained history after it returns cannot race a later insertion.
  operation->abort();
  return true;
}

void HttpOperationRegistry::remove(HttpOperation *stream) noexcept {
  // O(N) identity comparison and weak-entry movement for N registered streams.
  // The removing object remains alive through this call. Do not lock another
  // weak owner here: releasing its final strong reference could recursively
  // enter this mutex through that stream's destructor and native retirement.
  const std::lock_guard lock(mutex_);
  const auto found = std::find_if(
      operations_.begin(), operations_.end(),
      [stream](const auto &candidate) { return candidate.first == stream; });
  if (found != operations_.end())
    operations_.erase(found);
  notify_progress(true);
  if (operations_.empty())
    empty_.notify_all();
}

void HttpOperationRegistry::shutdown() noexcept {
  {
    // O(N) weak-owner acquisition for N registered streams, with preallocated
    // snapshot storage. Strong owners survive the lock; cancellation and any
    // last-owner destruction execute below, outside this critical section.
    const std::lock_guard lock(mutex_);
    if (shutting_down_)
      return;
    shutting_down_ = true;
    progress_->shutdown();
    for (const auto &stream : operations_) {
      if (auto retained = stream.second.lock())
        shutdown_snapshot_.push_back(std::move(retained));
    }
  }
  for (const auto &stream : shutdown_snapshot_)
    stream->cancel_for_shutdown();
  shutdown_snapshot_.clear();
}

void HttpOperationRegistry::wait_empty() noexcept {
  // O(1) predicate; condition wait releases the registry mutex while sleeping.
  std::unique_lock lock(mutex_);
  empty_.wait(lock, [this] { return operations_.empty(); });
}

using vulformer::web_chat::GenerationInput;
using vulformer::web_chat::GenerationModes;

constexpr auto generation_modes_route = "/vulformer/v1/generations";

Json generation_modes_info(const GenerationModes &modes) {
  auto result = Json::array();
  for (const auto &mode : modes.all()) {
    const auto &info = mode->info();
    Json entry{{"id", info.id}, {"label", info.label},
               {"textInput", info.text_input}, {"imageInput", info.image_input},
               {"textOutput", info.text_output}, {"imageOutput", info.image_output}};
    if (!info.text_input_hint.empty())
      entry["textInputHint"] = info.text_input_hint;
    result.push_back(std::move(entry));
  }
  return result;
}

struct CodingSandboxPolicy {
  std::string connections;
  std::string content;
};

CodingSandboxPolicy coding_sandbox_policy(const Json &libraries) {
  std::string connections = "(";
  std::string scripts = "script-src 'unsafe-inline'";
  std::string styles = "style-src 'unsafe-inline'";
  std::string fonts = "font-src data:";
  for (const auto &library : libraries) {
    for (const auto &[key, directive] : {
             std::pair{"scripts", &scripts}, std::pair{"modules", &scripts},
             std::pair{"styles", &styles}, std::pair{"fonts", &fonts}}) {
      const auto resources = library.find(key);
      if (resources == library.end()) continue;
      for (const auto &resource : *resources) {
        const auto &url = resource.get_ref<const std::string &>();
        constexpr std::string_view prefix = "https://cdn.jsdelivr.net/npm/";
        constexpr std::string_view path_characters =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789/@._-";
        if (!url.starts_with(prefix) || url.size() == prefix.size() ||
            url.find_first_not_of(path_characters, prefix.size()) != std::string::npos)
          throw std::runtime_error("invalid packaged coding library URL: " + url);
        if (connections.size() > 1) connections += ' ';
        // An omitted URLPattern search component matches any query.
        connections += '"' + url + "?\"";
        *directive += ' ' + url;
      }
    }
  }
  connections += "); redirects=block; webrtc=block";
  // The bootstrap probes the connection policy before adding connect-src
  // 'none' and receiving any workspace source. Both HTML runners retain it.
  return {std::move(connections), "default-src 'none'; " + scripts + "; " +
      styles + "; " + fonts + "; connect-src http: https:; img-src data: blob:; "
      "media-src data: blob:; frame-src about:; worker-src blob:; "
      "base-uri 'none'; form-action 'none'; frame-ancestors 'self'; sandbox allow-scripts"};
}

// Static assets, exact-target policy and sandbox permissions survive unload.
class WebShell {
public:
  WebShell(const Options &options, Assets assets)
      : assets_(std::move(assets)),
        coding_worker_policy_(coding_sandbox_policy(Json::array())),
        coding_html_policy_(options.coding_agent
            ? coding_sandbox_policy(parse_unique_json(
                  assets_.at("/coding-libraries.json").bytes, 8))
            : coding_worker_policy_) {}

  void route_error(bool image, const httplib::Request &request,
                   httplib::Response &response) const {
    if (response.status == 413)
      json_error(response, 413, "REQUEST_TOO_LARGE",
                 "request body exceeds the Web CHAT limit");
    else if (assets_.contains(request.path) ||
             request.path == "/api/chat/info" ||
             (image &&
              request.path == generation_modes_route) ||
             (!image &&
              (request.path == "/api/chat" || request.path == "/v1/responses" ||
               request.path == vulformer_responses_route ||
               request.path == "/v1/chat/completions" ||
               request.path == "/v1/models" ||
               request.path == "/v1/embeddings" ||
               request.path == "/v1/rerank" || request.path == "/v1/score")))
      json_error(response, 400, "INVALID_REQUEST", "method is not supported");
    else
      json_error(response, 404, "NOT_FOUND", "route not found");
  }

  httplib::Server::HandlerResponse pre_route(bool numerical, const httplib::Request &request,
                                             httplib::Response &response) const {
    // Model IDs contain ':' and clients percent-encode them. httplib
    // has already decoded path; keep legacy exact-target policy elsewhere.
    const bool model_lookup = request.method == "GET" &&
                              request.path.starts_with("/v1/models/") &&
                              request.target.find('?') == std::string::npos;
    const bool status_projection = request.method == "GET" &&
        request.path == "/vulformer/v1/status" &&
        request.target.substr(0, request.target.find('?')) == request.path;
    const bool coding_html = request.target == "/coding-sandbox?mode=html";
    if ((!model_lookup && !status_projection && !coding_html && request.target != request.path) ||
        request.path.empty() ||
        !std::all_of(request.path.begin(), request.path.end(),
                     [](unsigned char c) { return c < 0x80; })) {
      json_error(response, 404, "NOT_FOUND", "route not found");
      return httplib::Server::HandlerResponse::Handled;
    }
    const auto asset = assets_.find(request.path);
    if ((request.method != "GET" && request.method != "HEAD") ||
        asset == assets_.end())
      return httplib::Server::HandlerResponse::Unhandled;
    if (request.path == "/" && numerical) {
      response.set_header("Cache-Control", "no-store");
      response.set_header("Connection", "close");
      response.set_redirect("/status");
    } else {
      response.status = 200;
      if (request.path.starts_with("/status"))
        response.set_header("Connection", "close");
      response.set_header("Cache-Control", asset->second.cache_control);
      if (request.path == "/coding-sandbox") {
        const auto &policy = coding_html ? coding_html_policy_ : coding_worker_policy_;
        response.set_header("Connection-Allowlist", policy.connections);
        response.set_header("Content-Security-Policy", policy.content);
        response.set_header("Permissions-Policy",
            "camera=(), microphone=(), geolocation=(), display-capture=(), "
            "payment=(), usb=(), serial=(), hid=()");
        response.set_header("Referrer-Policy", "no-referrer");
        response.set_header("X-DNS-Prefetch-Control", "off");
      } else if (request.path == "/coding-run") {
        response.set_header("Content-Security-Policy",
            "default-src 'self'; object-src 'none'; base-uri 'none'; "
            "form-action 'none'; frame-ancestors 'none'");
      }
      response.set_content(asset->second.bytes, asset->second.content_type);
    }
    return httplib::Server::HandlerResponse::Handled;
  }

private:
  Assets assets_;
  CodingSandboxPolicy coding_worker_policy_;
  CodingSandboxPolicy coding_html_policy_;
};

bool read_web_body(const httplib::ContentReader &reader, std::string &body,
                   httplib::Response &response) {
        bool too_large = false;
        const bool complete = reader([&](const char *data, std::size_t size) {
          if (size > kRawBodyLimit - body.size()) {
            too_large = true;
            return false;
          }
          body.append(data, size);
          return true;
        });
        if (too_large) {
          json_error(response, 413, "REQUEST_TOO_LARGE",
                     "request body exceeds the HTTP input limit");
          return false;
        }
        if (!complete) {
          json_error(response, 400, "INVALID_REQUEST",
                     "request body could not be read");
          return false;
        }
    return true;
}

class WebChat {
public:
  WebChat(const Options &options, NativeServer *native, const std::string &package_id,
          const mls::Identity &identity,
          std::shared_ptr<const WebSearch> search = {},
          GenerationModes generation_modes = GenerationModes())
      : options_(options), native_(native),
        search_(std::move(search)), generation_modes_(std::move(generation_modes)),
        history_(std::chrono::seconds(options.experiments.response_retention_seconds())) {
    std::random_device entropy;
    response_nonce_ = (static_cast<std::uint64_t>(entropy()) << 32) | entropy();
    if (!native_ && generation_modes_.all().empty())
      throw std::invalid_argument("No inference service configured");
    if (native_) {
      const auto &info = native_->info();
      model_key_ = std::string(kModelKeyPrefix) +
                   std::string(info.model_key, info.model_key_size);
      display_name_.assign(info.display_name, info.display_name_size);
      if ((options.task == "generation" && info.maximum_message_count == 0) ||
          info.maximum_input_bytes == 0)
        throw std::runtime_error("The configured service has invalid CHAT capacity");
    } else {
      const auto &info = generation_modes_.all().front()->info();
      model_key_ = std::string(kModelKeyPrefix) + info.model_key + ":" +
                   identity.session + ":" + std::to_string(identity.instance);
      display_name_ = info.label;
    }
    const auto key_utf8 = inspect_utf8(std::string_view(model_key_).substr(
        std::string_view(kModelKeyPrefix).size()));
    const auto display_utf8 = inspect_utf8(display_name_);
    if (!key_utf8.valid || key_utf8.blank || !display_utf8.valid ||
        display_utf8.blank || model_key_.size() > kModelKeyLimit ||
        display_name_.size() > kModelDisplayNameLimit)
      throw std::runtime_error("The configured service returned invalid model metadata");
    vulformer::identity::LoadedSourceIdentityBuilder conversation("vulformer.conversation.v1");
    conversation.record("artifacts", package_id);
    if (native)
      conversation.record("template", vulformer::native_model_conversation_semantics(
                                          native->get()->model, package_id));
    conversation.record("task", options.task);
    conversation.record("thinking", std::to_string(options.thinking_mode));
    conversation_key_ = conversation.finish();
    std::string model_precondition = model_key_;
    if (native_ && native_->info().image_input) {
      model_precondition.push_back('\0');
      model_precondition += options.image_projector;
    }
    for (const auto &mode : generation_modes_.all()) {
      model_precondition.push_back('\0');
      model_precondition += mode->info().model_key;
    }
    if (!generation_modes_.all().empty()) {
      model_precondition.push_back('\0');
      model_precondition += generation_modes_info(generation_modes_).dump();
    }
    etag_ = "\"vulformer-chat-" +
            vulformer::digest::lowercase_hex(
                vulformer::digest::sha256(model_precondition)) +
            "\"";
    if (native_ && options_.coding_agent && options_.task == "generation")
      agent_ = std::make_unique<AgentService>(
          agent_model(), std::chrono::seconds(options_.experiments.response_retention_seconds()));
    if (native_ && options_.experiments.queue_gpu_admission()) {
      const std::weak_ptr progress = operations_.progress();
      vulformer::native_model_service_set_admission_capacity_callback(
          native_->get()->service, [progress]() noexcept {
            if (const auto waiter = progress.lock())
              waiter->notify(true);
          });
    }
  }

  // Called at cutoff, before any new HTTP image activity can acquire a claim.
  void close_admission() noexcept {
    admission_closed_.store(true, std::memory_order_release);
    activity_.shutdown();
  }

  void drain() noexcept {
    gpu_admissions_.wake();
    operations_.progress()->shutdown();
    if (agent_)
      agent_->shutdown(false);
  }

  void shutdown() noexcept {
    generation_stop_.request_stop();
    if (agent_)
      agent_->shutdown();
    activity_.shutdown();
    operations_.shutdown();
  }

  void wait_for_operations() noexcept {
    if (agent_)
      agent_->drain();
    operations_.wait_empty();
  }

  bool has_requests() { return activity_.has_requests(); }

  void release_history() noexcept { history_.clear(); }

  void collect_expired_responses() {
    if (history_.collect_expired())
      operations_.notify_progress(true);
    if (agent_)
      agent_->collect();
  }

  bool supports(const std::string &path) const {
    if (path == "/api/chat/info")
      return true;
    if (path == generation_modes_route)
      return !generation_modes_.all().empty();
    if (path.starts_with("/vulformer/v1/agent/") || path == coding_prompt_usage_route)
      return bool(agent_);
    return native_ != nullptr;
  }

  const std::string &model_key() const noexcept { return model_key_; }
  const std::string &conversation_key() const noexcept { return conversation_key_; }
  using Routes = vulformer::web_chat::ModelRoutes<WebChat>;
  static void mount(const Routes &server) {
    server.get("/api/chat/info", [](WebChat &app, const httplib::Request &,
                                        httplib::Response &response) {
      response.status = 200;
      response.set_header("Cache-Control", "no-store");
      response.set_header("ETag", app.etag_);
      response.set_header("X-Vulformer-Conversation", app.conversation_key_);
      response.set_header("X-Vulformer-Task", app.options_.task);
      Json info{{"modelKey", app.model_key_}, {"modelDisplayName", app.display_name_}};
      if (app.native_ && app.native_->info().image_input)
        info["imageInput"] = true;
      if (app.native_ && app.options_.coding_agent)
        info["codingAgent"] = true;
      if (!app.generation_modes_.all().empty()) {
        info["generationModes"] = generation_modes_info(app.generation_modes_);
        info["textGeneration"] = app.native_ && app.options_.task == "generation";
      }
      response.set_content(json_bytes(info), "application/json; charset=utf-8");
    });
    server.json_post(generation_modes_route,
                [](WebChat &app, const httplib::Request &request, std::string_view body,
                       httplib::Response &response) {
                  app.post_generation_mode(request, body, response);
                });
    {
      constexpr auto root = "/vulformer/v1/agent/conversations";
      constexpr auto conversation = R"(/vulformer/v1/agent/conversations/([a-f0-9]{32}))";
      constexpr auto action = R"(/vulformer/v1/agent/conversations/([a-f0-9]{32})/(.+))";
      constexpr auto events = R"(/vulformer/v1/agent/conversations/([a-f0-9]{32})/events)";
      const auto post = [](WebChat &app, const auto &request, auto body, auto &response) {
        app.agent_request(request, body, response);
      };
      server.json_post(root, post);
      // Match cancellation before the general action route. Retain the same
      // conversation and instance checks, even when admission is closed.
      server.json_post(
          R"(/vulformer/v1/agent/conversations/([a-f0-9]{32})/(runs/[a-f0-9]{32}/cancel))",
          post, /*cancellation=*/true);
      server.json_post(action, post);
      const auto inspect = [](WebChat &app, const auto &request, auto &response) {
        app.agent_request(request, {}, response);
      };
      server.get(conversation, inspect);
      server.remove(conversation, inspect);
      server.get(events, [](WebChat &app, const auto &request, auto &response) {
        app.agent_events(request, response);
      });
    }
    server.put("/vulformer/v1/admission",
               [](WebChat &app, const httplib::Request &request,
                      httplib::Response &response) {
      if (!vulformer::web_chat::management_origin_allowed(request)) {
        json_error(response, 403, "FORBIDDEN",
                   "Admission changes require the same server origin");
        return;
      }
      if (!has_json_content_type(request)) {
        json_error(response, 400, "INVALID_REQUEST", "Content-Type must be application/json");
        return;
      }
      std::uint64_t limit;
      try {
        const auto value = parse_unique_json(request.body, 4);
        if (!value.is_object() || value.size() != 1 ||
            !value.contains("limit") || !value["limit"].is_number_unsigned())
          throw std::invalid_argument("request requires one unsigned integer limit");
        limit = value["limit"].get<std::uint64_t>();
      } catch (const std::exception &error) {
        json_error(response, 400, "INVALID_REQUEST", error.what());
        return;
      }
      const auto changed =
          vulformer_service_set_admission_limit(app.native_->get()->service, limit);
      if (changed.code == VULFORMER_STATUS_INVALID_STATE) {
        json_error(response, 503, "SERVICE_NOT_READY", status_reason(changed));
        return;
      }
      if (changed.code != VULFORMER_STATUS_OK) {
        const auto [code, name] = status_mapping(changed);
        json_error(response, code, name, status_reason(changed));
        return;
      }
      app.operations_.notify_progress(true);
      response.status = 204;
    });
    server.json_post("/api/chat",
              [](WebChat &app, const httplib::Request &request, std::string_view body,
                     httplib::Response &response) {
                app.post_chat(request, body, response);
              });
    auto model_value = [](WebChat &app) {
      Json model{{"id", app.model_key_},
                 {"object", "model"},
                 {"created", app.model_loaded_at_},
                 {"owned_by", "vulformer"}};
      if (app.native_->info().image_input)
        model["vulformer_image_input"] = true;
      return model;
    };
    server.get("/v1/models", [model_value](WebChat &app, const httplib::Request &,
                                           httplib::Response &response) {
      response.set_content(
          Json({{"object", "list"}, {"data", Json::array({model_value(app)})}})
              .dump(),
          "application/json");
    });
    server.get(R"(/v1/models/([^/]+))", [model_value](WebChat &app,
                                            const httplib::Request &request,
                                            httplib::Response &response) {
      if (request.matches[1].str() != app.model_key_) {
        json_error(response, 404, "MODEL_NOT_FOUND", "model is not loaded");
        return;
      }
      response.set_content(model_value(app).dump(), "application/json");
    });
    for (const auto *path : {"/v1/responses", vulformer_responses_route})
      server.json_post(path,
                [](WebChat &app, const httplib::Request &request, std::string_view body,
                       httplib::Response &response) {
                  app.post_response(request, body, response);
                });
    server.json_post("/v1/chat/completions",
              [](WebChat &app, const httplib::Request &request, std::string_view body,
                     httplib::Response &response) {
                app.post_response(request, body, response, true);
              });
    server.json_post(coding_prompt_usage_route,
                [](WebChat &app, const httplib::Request &request, std::string_view body,
                       httplib::Response &response) {
                  app.post_response(request, body, response, true);
                });
    for (const auto *path : {"/v1/embeddings", "/v1/rerank", "/v1/score"})
      server.json_post(path,
                [](WebChat &app, const httplib::Request &request, std::string_view body,
                       httplib::Response &response) {
                  app.post_numerical(request, body, response);
                });
    server.get(
        R"(/v1/responses/([A-Za-z0-9_-]+))",
        [](WebChat &app, const httplib::Request &request, httplib::Response &response) {
          const auto [status, retained] =
              app.history_.find(request.matches[1].str());
          if (!retained) {
            json_error(response, 404,
                       status == ResponseHistory::Lookup::Expired
                           ? "RESPONSE_EXPIRED"
                           : "RESPONSE_NOT_FOUND",
                       "response ID is unavailable");
            return;
          }
          response.status = 200;
          response.set_header("Cache-Control", "no-store");
          response.set_content(retained->completed.dump(),
                               "application/json; charset=utf-8");
        });
    server.post(
        R"(/vulformer/v1/responses/([A-Za-z0-9_-]+)/keepalive)",
        [](WebChat &app, const httplib::Request &request, httplib::Response &response) {
          if (!request.body.empty()) {
            json_error(response, 400, "INVALID_REQUEST", "response keepalive requires an empty body");
            return;
          }
          const auto status = app.history_.renew(request.matches[1].str());
          if (status != ResponseHistory::Lookup::Found) {
            json_error(response, 404,
                       status == ResponseHistory::Lookup::Expired
                           ? "RESPONSE_EXPIRED"
                           : "RESPONSE_NOT_FOUND",
                       "response ID is unavailable");
            return;
          }
          response.set_header("Cache-Control", "no-store");
          response.status = 204;
        });
    server.remove(
        R"(/v1/responses/([A-Za-z0-9_-]+))",
        [](WebChat &app, const httplib::Request &request, httplib::Response &response) {
          const auto id = request.matches[1].str();
          const bool active = app.operations_.abort_response(id);
          const bool retained = app.history_.erase(id);
          if (!active && !retained) {
            json_error(response, 404, "RESPONSE_NOT_FOUND",
                       "response ID is unavailable");
            return;
          }
          app.operations_.notify_progress(true);
          response.status = 200;
          response.set_content(json_bytes({{"id", id},
                                           {"object", "response.deleted"},
                                           {"deleted", true}}),
                               "application/json; charset=utf-8");
        });
  }

private:
  AgentModel agent_model();
  ParsedResponse parse_agent_input(const AgentModelInput &input);
  void agent_request(const httplib::Request &, std::string_view, httplib::Response &);
  void agent_events(const httplib::Request &, httplib::Response &);

  std::string next_response_id() {
    std::ostringstream id;
    id << "resp_" << std::hex << std::setfill('0') << std::setw(16)
       << response_nonce_ << std::setw(16)
       << response_id_.fetch_add(1, std::memory_order_relaxed);
    return id.str();
  }

  void deliver_operation(const httplib::Request &request,
                         httplib::Response &response,
                         std::shared_ptr<HttpOperation> operation,
                         bool streaming, std::string_view id) {
    if (!operations_.add(operation)) {
      json_error(response, 503, "SERVICE_NOT_READY",
                 "the native HTTP server is shutting down");
      return;
    }
    if (streaming) {
      response.status = 200;
      response.set_header("Cache-Control", "no-cache");
      response.set_header("X-Accel-Buffering", "no");
      response.set_chunked_content_provider(
          "text/event-stream; charset=utf-8",
          [operation](std::size_t, httplib::DataSink &sink) {
            return operation->provide(sink);
          },
          [operation](bool success) {
            if (!success)
              operation->abort();
          });
      return;
    }
    log_chat_event("response_active", id);
    httplib::DataSink sink;
    sink.write = [](const char *, std::size_t) { return true; };
    sink.done = [] {};
    sink.is_writable = [&request] { return !request.is_connection_closed(); };
    while (!operation->finished()) {
      if (!operation->provide(sink)) {
        operation->abort();
        if (request.is_connection_closed())
          log_chat_event("response_disconnect", id);
        else
          json_error(response, 500, "INTERNAL_ERROR",
                     "native HTTP processing failed");
        return;
      }
    }
    const auto &completed = operation->completed_response();
    response.status =
        !completed.is_null() && !completed.contains("error") &&
                completed.value("status", "completed") == "completed"
            ? 200
            : 500;
    response.set_header("Cache-Control", "no-store");
    response.set_content(completed.dump(), "application/json; charset=utf-8");
  }

  void post_response(const httplib::Request &request, std::string_view body,
                     httplib::Response &response, bool chat_completion = false);
  void post_numerical(const httplib::Request &request, std::string_view body,
                      httplib::Response &response);

  void post_chat(const httplib::Request &request, std::string_view body,
                 httplib::Response &response) {
    if (options_.task != "generation") {
      json_error(
          response, 400, "UNSUPPORTED_TASK",
          "this server does not serve generation; select --task generation");
      return;
    }
    if (request.get_header_value_count("If-Match") != 1) {
      json_error(response, 412, "MODEL_CHANGED",
                 "exactly one current If-Match value is required");
      return;
    }
    const auto if_match = request.get_header_value("If-Match");
    if (!strong_etag(if_match)) {
      json_error(response, 412, "MODEL_CHANGED",
                 "the model precondition is invalid");
      return;
    }
    if (if_match != etag_) {
      json_error(response, 412, "MODEL_CHANGED",
                 "the configured model changed");
      return;
    }
    auto lease = begin_http_request(request, response);
    if (!lease)
      return;
    if (!has_json_content_type(request)) {
      json_error(response, 400, "INVALID_REQUEST",
                 "Content-Type must be application/json");
      return;
    }
    if (body.size() > kRawBodyLimit) {
      json_error(response, 413, "REQUEST_TOO_LARGE",
                 "request body exceeds the Web CHAT limit");
      return;
    }

    ParsedMessages messages;
    try {
      messages = parse_messages(body, options_.message_capacity);
    } catch (const nlohmann::json::parse_error &) {
      json_error(response, 400, "INVALID_JSON",
                 "request body is not valid JSON");
      return;
    } catch (const std::domain_error &error) {
      json_error(response, 400, "UNSUPPORTED_FIELD", error.what());
      return;
    } catch (const std::out_of_range &error) {
      json_error(response, 400, "INVALID_ROLE", error.what());
      return;
    } catch (const std::length_error &error) {
      json_error(response, 413, "REQUEST_TOO_LARGE", error.what());
      return;
    } catch (const std::exception &error) {
      const auto message = std::string(error.what());
      json_error(response, 400,
                 message.find("JSON") != std::string::npos ||
                         message.find("duplicate") != std::string::npos
                     ? "INVALID_JSON"
                     : "INVALID_REQUEST",
                 message);
      return;
    }
    if (messages.values.size() > native_->info().maximum_message_count ||
        messages.aggregate_bytes > native_->info().maximum_input_bytes) {
      json_error(response, 413, "REQUEST_TOO_LARGE",
                 "message content exceeds the native input capacity");
      return;
    }

    std::vector<ChatMessage> native_history;
    for (auto &[role, content] : messages.values)
      native_history.emplace_back(std::move(role), std::move(content));
    if (search_) add_search_instruction(native_history);
    std::vector<VulformerChatNativeMessage> native_messages;
    for (const auto &message : native_history)
      native_messages.push_back(native_message_view(message));
    vulformer_tool_output_options search_policy{};
    vulformer_tool_output_options_init(&search_policy);
    search_policy.choice = VULFORMER_TOOL_CHOICE_AUTO;
    search_policy.maximum_calls = options_.search_max_calls;
    std::ostringstream identity;
    identity << "web-" << std::hex << std::setw(16) << std::setfill('0')
             << request_id_.fetch_add(1, std::memory_order_relaxed);
    const auto web_request_id = identity.str();
    log_chat_event("submit", identity.str(), nullptr, 0,
                   messages.aggregate_bytes);
    VulformerChatNativeStatus status{};
    std::unique_ptr<VulformerChatNativeRequest, NativeRequestDeleter>
        native_request;
    if (!submit_with_native_backpressure(
            request, identity.str(), [&] { return bool(native_request); }, status,
            [&] {
              native_request.reset(vulformer_chat_native_submit_response(
                  native_->get(), native_messages.data(), native_messages.size(),
                  &messages.sampling, nullptr, search_ ? 1 : 0, 0,
                  web_request_id.c_str(),
                  0, 0, &status, search_ ? &search_policy : nullptr));
            }))
      return;
    if (!native_request) {
      log_chat_event("admission_rejected", identity.str(), &status);
      const auto [http_status, code] = status_mapping(status);
      auto message = status_reason(status);
      json_error(response, http_status, code,
                 message.empty() ? "native CHAT admission failed" : message);
      return;
    }

    log_chat_event("admitted", identity.str(), &status);
    if (detailed_chat_logging()) {
      vulformer_sampling_params effective{};
      vulformer_sampling_params_init(&effective);
      VulformerChatNativeStatus sampling_status{};
      if (vulformer_chat_native_request_effective_sampling(
              native_request.get(), &effective, &sampling_status) ==
          VULFORMER_STATUS_OK)
        log_chat_sampling(identity.str(), effective);
      else
        std::fputs("CHAT_SAMPLING diagnostic unavailable\n", stderr);
    }
    std::optional<GenerationResponseInfo> search_info;
    if (search_) {
      vulformer_sampling_params effective{};
      vulformer_sampling_params_init(&effective);
      require_status(vulformer_chat_native_request_effective_sampling(
          native_request.get(), &effective, &status), status);
      search_info.emplace(GenerationResponseInfo{
          .id = identity.str(),
          .sampling = effective,
          .max_output_tokens = options_.maximum_new_tokens.value_or(0),
          .server = native_->get(),
          .search = search_,
          .max_search_calls = options_.search_max_calls,
          .protocol = GenerationProtocol::Legacy});
    }
    auto stream = std::make_shared<HttpOperation>(
        native_request.get(), identity.str(), std::move(lease), operations_,
        std::move(search_info),
        search_ ? std::move(native_history) : std::vector<ChatMessage>{});
    (void)native_request.release();
    deliver_operation(request, response, std::move(stream), true,
                      identity.str());
  }

  Options options_;
  NativeServer *native_;
  std::shared_ptr<const WebSearch> search_;
  // A queued handler retains its input until admission or cancellation.
  // Native capacity classification and resource ownership stay with the service.
  template <class Admitted, class Submit, class Cancelled>
  std::uint64_t submit_with_queued_capacity(
      std::string_view identity, Admitted admitted, auto &status,
      Submit submit, Cancelled abandoned) {
    const auto cancelled = [&] {
      return admission_closed_.load(std::memory_order_acquire) || abandoned();
    };
    const bool queue = options_.experiments.queue_gpu_admission();
    vulformer::web_chat::GpuAdmissionQueue::Entry entry(queue ? &gpu_admissions_ : nullptr);
    using namespace std::chrono;
    auto wait_started = steady_clock::now();
    auto next_warning = wait_started + seconds(5);
    const auto warn_wait = [&](const char *phase) {
      const auto now = steady_clock::now();
      if (now < next_warning)
        return;
      vulformer::emit_diagnostic_printf(
          "EXECUTION_CAPACITY_WAIT severity=warning phase=%s request=%.*s "
          "elapsed_ms=%lld\n",
          phase, static_cast<int>(identity.size()), identity.data(),
          static_cast<long long>(duration_cast<milliseconds>(now - wait_started).count()));
      next_warning = now + seconds(30);
    };
    if (!entry.wait_until_head(cancelled, [&] { warn_wait("http_admission_fifo"); }))
      return 0;
    wait_started = steady_clock::now();
    next_warning = wait_started + seconds(5);
    std::uint64_t retries = 0;
    vulformer::web_chat::submit_with_progress_retry(
        [&] { return operations_.progress()->epoch(queue); },
        [&] {
          // GPU progress cannot guarantee RAM relief. Return 503 instead of
          // parking the FIFO head indefinitely on an unrelated capacity epoch.
          if (const auto *reason = vulformer::ram_admission_error(options_.max_ram_mib)) {
            status = {VULFORMER_STATUS_NOT_READY, {}};
            std::snprintf(status.reason, sizeof(status.reason), "%s", reason);
            return;
          }
          submit();
        },
        [&] {
          return !admitted() &&
              (status.code == VULFORMER_STATUS_WOULD_BLOCK ||
               (queue && status.code == VULFORMER_STATUS_EXECUTION_SLOTS_EXHAUSTED));
        },
        [&](std::uint64_t observed) {
          const bool release_required = queue && status.code == VULFORMER_STATUS_WOULD_BLOCK &&
              status_reason(status) == vulformer::queued_gpu_layout_capacity_reason;
          return vulformer::web_chat::wait_for_admission_retry(
              release_required, [&] { return operations_.progress()->wait(observed, queue); },
              cancelled, [&] { warn_wait("http_native_admission"); });
        },
        cancelled,
        [&] { log_chat_event("admission_retry", identity, &status, ++retries); });
    return retries;
  }

  template <class Admitted, class Submit>
  bool submit_with_native_backpressure(const httplib::Request &request,
                                       std::string_view identity,
                                       Admitted admitted, auto &status,
                                       Submit submit) {
    const auto retries = submit_with_queued_capacity(
        identity, admitted, status, std::move(submit),
        [&] { return generation_stop_.stop_requested() || request.is_connection_closed(); });
    if (request.is_connection_closed()) {
      log_chat_event("admission_disconnect", identity, nullptr, retries);
      return false;
    }
    if (!admitted() && (admission_closed_.load(std::memory_order_acquire) ||
                        generation_stop_.stop_requested()))
      status = {VULFORMER_STATUS_NOT_READY, "model admission is closed"};
    return true;
  }
  vulformer::web_chat::GpuAdmissionQueue gpu_admissions_;
  std::unique_ptr<HttpRequestLease> begin_http_request(
      const httplib::Request &request, httplib::Response &response) {
    if (request.is_connection_closed())
      return {};
    auto lease = std::make_unique<HttpRequestLease>(activity_);
    if (*lease)
      return lease;
    json_error(response, 503, "SERVICE_NOT_READY",
               "the chat server is shutting down");
    return {};
  }

  void post_generation_mode(const httplib::Request &request, std::string_view body,
                            httplib::Response &response) {
    if (!has_json_content_type(request)) {
      json_error(response, 400, "INVALID_REQUEST", "Content-Type must be application/json");
      return;
    }
    auto lease = begin_http_request(request, response);
    if (!lease)
      return;

    if (request.get_header_value_count("If-Match") != 1 ||
        request.get_header_value("If-Match") != etag_) {
      json_error(response, 412, "MODEL_CHANGED", "The available generation modes changed");
      return;
    }
    GenerationInput input;
    const vulformer::web_chat::GenerationMode *mode = nullptr;
    try {
      const auto root = parse_unique_json(body, kJsonSchemaNesting);
      if (!root.is_object() || root.size() != 2 || !root.contains("mode") ||
          !root["mode"].is_string() || !root.contains("input"))
        throw std::invalid_argument("Expected a mode and an input content array");
      mode = generation_modes_.find(root["mode"].get<std::string>());
      if (!mode) {
        json_error(response, 404, "MODE_NOT_FOUND", "Generation mode is unavailable");
        return;
      }
      input = vulformer::web_chat::read_generation_input(mode->info(), root["input"],
                                                       kRawBodyLimit);
      if (blank_utf8(input.text) && input.images.empty())
        throw std::invalid_argument("Generation requires nonblank text or an image");
    } catch (const std::length_error &e) {
      json_error(response, 413, "REQUEST_TOO_LARGE", e.what());
      return;
    } catch (const std::exception &e) {
      json_error(response, 400, "INVALID_REQUEST", e.what());
      return;
    }

    const auto cancelled = [&] {
      return generation_stop_.stop_requested() || request.is_connection_closed();
    };
    vulformer::web_chat::GenerationResult output;
    try {
      output = vulformer::web_chat::run_generation_mode(
          *mode, std::move(input), cancelled);
    } catch (const std::invalid_argument &e) {
      json_error(response, 400, "INVALID_REQUEST", e.what());
      return;
    }
    if (output.empty())
      return;

    auto body_json = json_bytes(vulformer::web_chat::generation_output_json(output));
    if (cancelled())
      return;
    response.set_header("Cache-Control", "no-store");
    response.set_content(std::move(body_json), "application/json; charset=utf-8");
  }

  const GenerationModes generation_modes_;
  std::atomic<bool> admission_closed_{false};
  std::stop_source generation_stop_;
  HttpRequestActivity activity_;
  HttpOperationRegistry operations_;
  ResponseHistory history_;
  std::unique_ptr<AgentService> agent_;
  const std::uint64_t model_loaded_at_ =
      static_cast<std::uint64_t>(std::time(nullptr));
  std::string model_key_;
  std::string conversation_key_;
  std::string display_name_;
  std::string etag_;
  std::atomic<std::uint64_t> request_id_{1};
  std::uint64_t response_nonce_ = 0;
  std::atomic<std::uint64_t> response_id_{1};
};

ParsedResponse WebChat::parse_agent_input(const AgentModelInput &input) {
  auto wire = input.sampling;
  for (const auto &[field, unused] : wire.items()) {
    (void)unused;
    if (field != "temperature" && field != "top_p" && field != "vulformer_top_k" &&
        field != "vulformer_seed" && field != "max_output_tokens" && field != "reasoning")
      throw AgentError(400, "INVALID_REQUEST", "Unsupported agent sampling field: " + field);
  }
  wire["model"] = model_key_;
  wire["input"] = input.history;
  wire["tools"] = input.tools;
  wire["tool_choice"] = input.summary || input.tools.empty() ? "none" : "auto";
  wire["parallel_tool_calls"] = false;
  wire["stream"] = true;
  wire["include_reasoning"] = true;
  try {
    auto parsed = parse_response(std::move(wire), history_, model_key_,
        options_.message_capacity, {}, true, false, native_->info().maximum_input_bytes,
        true);
    if (parsed.messages.aggregate_bytes > native_->info().maximum_input_bytes)
      throw std::length_error("Agent context exceeds native input capacity");
    return parsed;
  } catch (const std::length_error &error) {
    throw AgentError(413, "REQUEST_TOO_LARGE", error.what());
  } catch (const std::invalid_argument &error) {
    throw AgentError(400, "INVALID_REQUEST", error.what());
  } catch (const nlohmann::json::exception &error) {
    throw AgentError(400, "INVALID_REQUEST", error.what());
  }
}

[[noreturn]] void agent_inference_error(const VulformerChatNativeStatus &status) {
  const auto [http_status, code] = status_mapping(status);
  const auto reason = status_reason(status);
  throw AgentError(http_status, std::string(code), std::string(reason));
}

AgentModel WebChat::agent_model() {
  vulformer_model_info info{};
  info.struct_size = sizeof(info);
  info.api_version = VULFORMER_API_VERSION;
  const auto info_status = vulformer_model_get_info(native_->get()->model, &info);
  if (info_status.code != VULFORMER_STATUS_OK)
    agent_inference_error(info_status);
  const auto *server = native_->get();
  const auto context = server->gpu_only_physical_total_tokens
      ? server->gpu_only_physical_total_tokens
      : server->maximum_total_tokens ? server->maximum_total_tokens : info.context_limit;
  return {
      .validate = [this](const AgentJson &history, const AgentJson &tools) {
        (void)parse_agent_input({history, tools, AgentJson::object(), {}, false});
      },
      .measure = [this, context](const AgentModelInput &input) {
        auto parsed = parse_agent_input(input);
        VulformerChatNativeStatus status{};
        std::uint64_t tokens = 0;
        (void)submit_parsed_response(native_->get(), parsed, input.continuation.get(), true,
                                     {}, 0, 0, status, false, 0, &tokens);
        if (status.code != VULFORMER_STATUS_OK)
          agent_inference_error(status);
        if (input.reserve_output > context || tokens > context - input.reserve_output)
          throw AgentError(413, "CAPACITY_EXCEEDED",
                           "The agent prompt exceeds the context and output budget");
        return tokens;
      },
      .generate = [this](const AgentModelInput &input, const AgentModelEvent &events,
                        std::stop_token stop) -> AgentModelOutput {
        auto parsed = parse_agent_input(input);
        const auto id = next_response_id();
        const auto trace_mode = options_.prefill_trace;
        const auto received_ns = trace_mode ? pref_trace_now_ns() : 0;
        auto lease = std::make_unique<HttpRequestLease>(activity_);
        if (!*lease || stop.stop_requested())
          throw AgentError(503, "SERVICE_NOT_READY", "Agent inference was stopped");
        VulformerChatNativeStatus status{};
        NativeRequestOwner owner;
        log_chat_event("response_submit", id, nullptr, 0, parsed.messages.aggregate_bytes);
        submit_with_queued_capacity(
            id, [&] { return bool(owner); }, status,
            [&] {
              owner.reset(submit_parsed_response(native_->get(), parsed,
                  input.continuation.get(), true, id, trace_mode, received_ns,
                  status, false, 0));
            },
            [&] { return stop.stop_requested() || generation_stop_.stop_requested(); });
        if (stop.stop_requested())
          throw AgentError(409, "AGENT_CANCELLED", "Agent inference was stopped");
        if (generation_stop_.stop_requested())
          throw AgentError(503, "SERVICE_NOT_READY", "The chat server is shutting down");
        if (!owner && admission_closed_.load(std::memory_order_acquire))
          throw AgentError(503, "SERVICE_NOT_READY", "model admission is closed");
        if (!owner) {
          log_chat_event("response_admission_rejected", id, &status);
          agent_inference_error(status);
        }
        log_chat_event("response_admitted", id, &status);
        vulformer_sampling_params effective{};
        effective.struct_size = sizeof(effective);
        vulformer_sampling_params_init(&effective);
        if (vulformer_chat_native_request_effective_sampling(
                owner.get(), &effective, &status) != VULFORMER_STATUS_OK)
          agent_inference_error(status);
        log_chat_sampling(id, effective);
        GenerationResponseInfo info{
            .id = id,
            .previous_id = {},
            .model = model_key_,
            .sampling = effective,
            .created_at = static_cast<std::uint64_t>(std::time(nullptr)),
            .search = {},
            .thinking_mode = parsed.thinking_mode,
            .observe_prefill = true,
            .observe_reasoning = true,
            .client_functions = true,
            .agent_events = events};
        auto operation = std::make_shared<HttpOperation>(
            owner.get(), id, std::move(lease), operations_, std::move(info));
        (void)owner.release();
        if (!operations_.add(operation))
          throw AgentError(503, "SERVICE_NOT_READY", "The chat server is shutting down");
        httplib::DataSink sink;
        sink.write = [](const char *, std::size_t) { return true; };
        sink.done = [] {};
        sink.is_writable = [&stop] { return !stop.stop_requested(); };
        while (!operation->finished() && operation->provide(sink)) {}
        if (stop.stop_requested())
          throw AgentError(409, "AGENT_CANCELLED", "Agent inference was stopped");
        if (auto result = operation->take_agent_output())
          return std::move(*result);
        const auto error = operation->completed_response().is_object()
            ? operation->completed_response().value("error", Json::object()) : Json::object();
        throw AgentError(500, "GENERATION_FAILED",
                         error.value("message", "Native agent inference did not complete"));
      },
      .context_tokens = context,
      .generation_tokens = server->maximum_new_tokens};
}

std::string agent_key(const httplib::Request &request) {
  const auto authorization = request.get_header_value("Authorization");
  constexpr std::string_view bearer = "Bearer ";
  if (request.get_header_value_count("Authorization") != 1 ||
      !authorization.starts_with(bearer))
    throw AgentError(401, "AGENT_CREDENTIAL_REQUIRED", "A conversation bearer credential is required");
  return authorization.substr(bearer.size());
}

void WebChat::agent_request(const httplib::Request &request, std::string_view body,
                            httplib::Response &response) {
  try {
    AgentJson input = AgentJson::object();
    if (request.method == "POST") {
      if (!has_json_content_type(request))
        throw AgentError(400, "INVALID_REQUEST", "Content-Type must be application/json");
      input = vulformer::json::read_ordered(body, true,
          vulformer::json::ReadLimits(kRawBodyLimit, 64, kRawBodyLimit));
    }
    if (request.get_header_value_count("If-Match") > 1 ||
        (request.get_header_value_count("If-Match") == 1 &&
         request.get_header_value("If-Match") != etag_))
      throw AgentError(412, "MODEL_CHANGED", "The configured model changed");
    const auto *route = response.user_data.get<std::shared_ptr<const void>>("instance");
    if (!route)
      vulformer::process_fatal_invariant("agent request lost its model route");
    const auto outcome = request.matches.size() <= 1
        ? agent_->create(input)
        : agent_->request(request.method, request.matches[1].str(), agent_key(request),
              request.matches.size() > 2 ? request.matches[2].str() : std::string{},
              request.get_header_value("Vulformer-Executor-Key"), input, *route);
    response.status = outcome.status;
    response.set_header("Cache-Control", "no-store");
    if (outcome.status != 204)
      response.set_content(outcome.body.dump(), "application/json; charset=utf-8");
  } catch (const AgentError &error) {
    json_error(response, error.status, error.code, error.what());
  } catch (const nlohmann::json::exception &error) {
    json_error(response, 400, "INVALID_REQUEST", error.what());
  } catch (const std::invalid_argument &error) {
    json_error(response, 400, "INVALID_REQUEST", error.what());
  }
}

std::uint64_t agent_event_header(const httplib::Request &request, std::string_view name) {
  const std::string key(name);
  if (!request.has_header(key))
    return 0;
  const auto text = request.get_header_value(key);
  std::uint64_t value = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (request.get_header_value_count(key) != 1 || parsed.ec != std::errc{} ||
      parsed.ptr != text.data() + text.size())
    throw AgentError(400, "INVALID_REQUEST", key + " requires an unsigned integer");
  return value;
}

void WebChat::agent_events(const httplib::Request &request, httplib::Response &response) {
  try {
    auto events = agent_->observe(request.matches[1].str(), agent_key(request),
        agent_event_header(request, "Last-Event-ID"),
        request.get_header_value("Vulformer-Executor-Key"),
        agent_event_header(request, "Vulformer-Executor-Generation"));
    response.status = 200;
    response.set_header("Cache-Control", "no-store");
    response.set_header("X-Accel-Buffering", "no");
    response.set_chunked_content_provider("text/event-stream; charset=utf-8",
        [events](std::size_t, httplib::DataSink &sink) {
          const auto event = events->next(std::chrono::seconds(1));
          if (event.is_null()) {
            sink.done();
            return true;
          }
          if (event.empty()) {
            constexpr std::string_view heartbeat = ": agent connection active\n\n";
            return sink.write(heartbeat.data(), heartbeat.size());
          }
          const auto gap = event.value("type", "") == std::string_view("event.gap");
          auto frame = gap ? std::string{} : "id: " + event.at("sequence").dump() + "\n";
          frame += "data: " + event.dump() + "\n\n";
          if (!sink.write(frame.data(), frame.size()))
            return false;
          if (gap)
            sink.done();
          return true;
        }, [events](bool) { events->disconnect(); });
  } catch (const AgentError &error) {
    json_error(response, error.status, error.code, error.what());
  }
}

void WebChat::post_numerical(const httplib::Request &request,
                             std::string_view body,
                             httplib::Response &response) {
  const bool embedding = request.path == "/v1/embeddings";
  const bool pair = request.path == "/v1/score";
  if (options_.task != (embedding ? "embedding" : "reranking")) {
    json_error(response, 400, "UNSUPPORTED_TASK",
               std::string("this endpoint requires --task ") +
                   (embedding ? "embedding" : "reranking"));
    return;
  }
  if (!has_json_content_type(request)) {
    json_error(response, 400, "INVALID_REQUEST",
               "Content-Type must be application/json");
    return;
  }
  auto lease = begin_http_request(request, response);
  if (!lease)
    return;
  try {
    const auto root = parse_unique_json(body, 64);
    if (!root.is_object() || !root.contains("model") ||
        !root["model"].is_string() ||
        root["model"].get<std::string>() != model_key_)
      throw std::invalid_argument("model must identify the loaded model");
    const std::set<std::string> allowed =
        embedding ? std::set<std::string>{"model", "input", "dimensions",
                                          "encoding_format"}
        : pair    ? std::set<std::string>{"model", "query", "document",
                                          "instruction", "truncate"}
               : std::set<std::string>{"model",       "query",    "documents",
                                       "instruction", "truncate", "top_n"};
    for (const auto &[key, value] : root.items())
      if (!allowed.contains(key))
        throw std::invalid_argument("unsupported field: " + key);
    Json items;
    NumericalFormat format = NumericalFormat::Score;
    std::uint64_t dimensions = 0;
    std::string query, instruction;
    auto truncation = VULFORMER_RERANKING_REJECT;
    if (embedding) {
      if (!root.contains("input"))
        throw std::invalid_argument("input is required");
      const auto &input = root["input"];
      if (input.is_string() ||
          (input.is_array() && !input.empty() && input[0].is_number_integer()))
        items = Json::array({input});
      else if (input.is_array() && !input.empty())
        items = input;
      else
        throw std::invalid_argument(
            "input must be text, tokens, or a nonempty homogeneous batch");
      if (root.contains("dimensions")) {
        if (!root["dimensions"].is_number_integer() || root["dimensions"] <= 0)
          throw std::invalid_argument("dimensions must be a positive integer");
        dimensions = root["dimensions"].get<std::uint64_t>();
      }
      const auto encoding = root.value("encoding_format", std::string("float"));
      if (encoding != "float" && encoding != "base64")
        throw std::invalid_argument("encoding_format must be float or base64");
      format = encoding == "float" ? NumericalFormat::EmbeddingsFloat
                                   : NumericalFormat::EmbeddingsBase64;
    } else {
      if (!root.contains("query") || !root["query"].is_string())
        throw std::invalid_argument("query must be a string");
      query = root["query"].get<std::string>();
      instruction = root.value("instruction", std::string());
      if (root.value("truncate", false))
        truncation = VULFORMER_RERANKING_TRUNCATE_TAIL;
      if (pair) {
        if (!root.contains("document") || !root["document"].is_string())
          throw std::invalid_argument("document must be a string");
        items = Json::array({root["document"]});
      } else {
        if (!root.contains("documents") || !root["documents"].is_array() ||
            root["documents"].empty())
          throw std::invalid_argument(
              "documents must be a nonempty string array");
        items = root["documents"];
        format = NumericalFormat::Rerank;
      }
    }
    std::size_t top_n = items.size();
    if (root.contains("top_n")) {
      if (!root["top_n"].is_number_integer() || root["top_n"] <= 0 ||
          root["top_n"] > items.size())
        throw std::invalid_argument("top_n must be within the document count");
      top_n = root["top_n"].get<std::size_t>();
    }
    // Lists larger than declared native request capacity cannot become ready
    // by waiting for retirement. Avoid the transient-admission retry for them.
    vulformer_service_params params{};
    params.struct_size = sizeof(params);
    params.api_version = VULFORMER_API_VERSION;
    const auto queried =
        vulformer_service_get_effective_params(native_->get()->service, &params);
    if (queried.code != VULFORMER_STATUS_OK)
      throw std::runtime_error(queried.reason);
    if (items.size() > params.active_request_capacity) {
      json_error(response, 413, "CAPACITY_EXCEEDED",
                 "input batch exceeds the native batch capacity of " +
                 std::to_string(params.active_request_capacity) + " items");
      return;
    }
    std::vector<std::string> texts(items.size());
    std::vector<std::vector<vulformer_token>> tokens(items.size());
    std::vector<vulformer_embedding_request> embeddings(items.size());
    std::vector<vulformer_reranking_request> pairs(items.size());
    std::vector<NativeRequestOwner> owners;
    std::vector<vulformer_request *> handles(items.size(), nullptr);
    owners.reserve(items.size());
    const auto id = next_response_id();
    for (std::size_t i = 0; i < items.size(); ++i) {
      owners.emplace_back(new VulformerChatNativeRequest);
      const auto &item = items[i];
      if (embedding) {
        vulformer_embedding_request_init(&embeddings[i]);
        auto &input = embeddings[i];
        input.dimensions = dimensions;
        if (item.is_string()) {
          if (!items[0].is_string())
            throw std::invalid_argument("input batch must be homogeneous");
          texts[i] = item.get<std::string>();
          input.prompt = {texts[i].data(), texts[i].size()};
        } else if (item.is_array()) {
          if (!items[0].is_array())
            throw std::invalid_argument("input batch must be homogeneous");
          for (const auto &token : item) {
            if (!token.is_number_integer() || token < 0 ||
                token > std::numeric_limits<vulformer_token>::max())
              throw std::invalid_argument(
                  "input tokens must be nonnegative token IDs");
            tokens[i].push_back(token.get<vulformer_token>());
          }
          input.input_kind = VULFORMER_TASK_INPUT_TOKENS;
          input.tokens = tokens[i].data();
          input.token_count = tokens[i].size();
        } else
          throw std::invalid_argument(
              "input batch must contain text or token arrays");
        input.client_request_id = {id.data(), id.size()};
      } else {
        if (!item.is_string())
          throw std::invalid_argument("documents must contain strings");
        texts[i] = item.get<std::string>();
        auto &input = pairs[i];
        vulformer_reranking_request_init(&input);
        input.query = {query.data(), query.size()};
        input.document = {texts[i].data(), texts[i].size()};
        input.instruction = {instruction.data(), instruction.size()};
        input.document_index = i;
        input.truncation = truncation;
        input.client_request_id = {id.data(), id.size()};
      }
    }
    vulformer_status_t status{};
    bool admitted = false;
    log_chat_event("task_submit", id);
    submit_with_native_backpressure(
        request, id, [&] { return admitted; }, status,
        [&] {
          status = embedding ? vulformer_service_submit_embeddings(
                                   native_->get()->service, embeddings.data(),
                                   items.size(), handles.data())
                             : vulformer_service_submit_rerankings(
                                   native_->get()->service, pairs.data(),
                                   items.size(), handles.data());
          admitted = status.code == VULFORMER_STATUS_OK;
        });
    if (!admitted) {
      log_chat_event("task_admission_rejected", id, &status);
      const auto [code, name] = status_mapping(status);
      json_error(response, code, name, status.reason);
      return;
    }
    for (std::size_t i = 0; i < handles.size(); ++i)
      owners[i]->request = handles[i];
    log_chat_event("task_admitted", id);
    auto operation = std::make_shared<HttpOperation>(
        std::move(owners), format, top_n, model_key_, id, std::move(lease),
        operations_);
    deliver_operation(request, response, std::move(operation), false, id);
  } catch (const std::exception &error) {
    json_error(response, 400, "INVALID_REQUEST", error.what());
  }
}

void WebChat::post_response(const httplib::Request &request,
                            std::string_view body, httplib::Response &response,
                            bool chat_completion) {
  if (options_.task != "generation") {
    json_error(
        response, 400, "UNSUPPORTED_TASK",
        "this server does not serve generation; select --task generation");
    return;
  }
  const bool measure_prompt = request.path == coding_prompt_usage_route;
  const auto trace_mode = measure_prompt ? 0 : options_.prefill_trace;
  const auto received_ns = trace_mode ? pref_trace_now_ns() : 0;
  std::string id;
  if (trace_mode)
    id = next_response_id();
  if (!measure_prompt)
    pref_web_event("request_received", id);
  struct RejectedTrace {
    bool enabled;
    bool accepted = false;
    std::string_view id;
    httplib::Response &response;
    ~RejectedTrace() {
      if (enabled && !accepted)
        vulformer::emit_diagnostic_printf(
        "PREF stage=request_rejected steady_ns=%lld client=%.*s "
                     "status=%d\n",
                     static_cast<long long>(pref_trace_now_ns()),
                     static_cast<int>(id.size()), id.data(), response.status);
    }
  } rejected_trace{trace_mode != 0, false, id, response};
  if (request.get_header_value_count("If-Match") > 1 ||
      (request.get_header_value_count("If-Match") == 1 &&
       request.get_header_value("If-Match") != etag_)) {
    json_error(response, 412, "MODEL_CHANGED", "the configured model changed");
    return;
  }
  if (!has_json_content_type(request)) {
    json_error(response, 400, "INVALID_REQUEST",
               "Content-Type must be application/json");
    return;
  }
  auto lease = begin_http_request(request, response);
  if (!lease)
    return;
  ParsedResponse parsed;
  bool include_usage = false;
  try {
    if (!chat_completion)
      pref_web_event("request_parse_begin", id);
    parsed = chat_completion ? parse_chat_completion(body, history_, model_key_,
                                                     options_.message_capacity,
                                                     id, include_usage,
                                                     native_->info().image_input && !measure_prompt,
                                                     native_->info().maximum_input_bytes)
                             : parse_response(vulformer::json::read_ordered(
                                                  body, true, vulformer::json::ReadLimits(
                                                    kRawBodyLimit, 64, kRawBodyLimit)),
                                              history_, model_key_,
                                              options_.message_capacity, id,
                                              request.path == vulformer_responses_route,
                                              native_->info().image_input,
                                              native_->info().maximum_input_bytes);
  } catch (const nlohmann::json::parse_error &) {
    json_error(response, 400, "INVALID_JSON", "request body is not valid JSON");
    return;
  } catch (const std::out_of_range &error) {
    const auto reason = std::string_view(error.what());
    const bool missing_history = reason.starts_with("previous_response_id");
    json_error(response, missing_history ? 404 : 400,
               !missing_history ? "INVALID_REQUEST"
               : reason.find("expired") != std::string_view::npos
                   ? "RESPONSE_EXPIRED"
                   : "RESPONSE_NOT_FOUND",
               error.what());
    return;
  } catch (const std::length_error &error) {
    json_error(response, 413, "REQUEST_TOO_LARGE", error.what());
    return;
  } catch (const std::exception &error) {
    json_error(response, 400, "INVALID_REQUEST", error.what());
    return;
  }
  const bool hosted_search_enabled =
      !parsed.has_tool_catalog && !parsed.has_images && search_;
  if (hosted_search_enabled && !parsed.parent)
    add_search_instruction(parsed.history);
  if (parsed.history.size() > native_->info().maximum_message_count ||
      parsed.messages.aggregate_bytes > native_->info().maximum_input_bytes) {
    json_error(response, 413, "REQUEST_TOO_LARGE",
               "message content exceeds native input capacity");
    return;
  }
  if (!trace_mode && !measure_prompt)
    id = next_response_id();
  VulformerChatNativeStatus status{};
  const auto &reuse_source = parsed.parent ? parsed.parent : parsed.prefix_candidate;
  auto prepare = [&](std::uint64_t *measured_prompt_tokens = nullptr) {
    return submit_parsed_response(
        native_->get(), parsed,
        reuse_source && !parsed.has_images ? reuse_source->continuation.get() : nullptr,
        !chat_completion && !parsed.has_images, id, trace_mode, received_ns, status,
        hosted_search_enabled, options_.search_max_calls, measured_prompt_tokens);
  };
  if (measure_prompt) {
    std::uint64_t prompt_tokens = 0;
    (void)prepare(&prompt_tokens);
    if (status.code != VULFORMER_STATUS_OK) {
      const auto [http_status, code] = status_mapping(status);
      json_error(response, http_status, code, status_reason(status));
      return;
    }
    response.set_header("Cache-Control", "no-store");
    response.set_content(Json({{"prompt_tokens", prompt_tokens}}).dump(),
                         "application/json; charset=utf-8");
    return;
  }
  log_chat_event("response_submit", id, nullptr, 0,
                 parsed.messages.aggregate_bytes);
  std::unique_ptr<VulformerChatNativeRequest, NativeRequestDeleter> owner;
  if (!submit_with_native_backpressure(
          request, id, [&] { return bool(owner); }, status,
          [&] { owner.reset(prepare()); }))
    return;
  if (!owner) {
    log_chat_event("response_admission_rejected", id, &status);
    const auto [http_status, code] = status_mapping(status);
    json_error(response, http_status, code, status_reason(status));
    return;
  }
  rejected_trace.accepted = true;
  log_chat_event("response_admitted", id, &status);
  vulformer_sampling_params effective{};
  effective.struct_size = sizeof(effective);
  vulformer_sampling_params_init(&effective);
  if (vulformer_chat_native_request_effective_sampling(
          owner.get(), &effective, &status) != VULFORMER_STATUS_OK) {
    json_error(response, 500, "INTERNAL_ERROR",
               "effective sampling is unavailable");
    return;
  }
  log_chat_sampling(id, effective);
  GenerationResponseInfo info{
      .id = id,
      .previous_id = parsed.previous_id,
      .model = model_key_,
      .sampling = effective,
      .created_at = static_cast<std::uint64_t>(std::time(nullptr)),
      .max_output_tokens = parsed.max_output_tokens
                               ? parsed.max_output_tokens
                               : options_.maximum_new_tokens.value_or(0),
      .history = &history_,
      .response_lease = parsed.response_lease,
      .server = native_->get(),
      .search = hosted_search_enabled ? search_ : nullptr,
      .max_search_calls = options_.search_max_calls,
      .protocol = chat_completion ? GenerationProtocol::ChatCompletions
                                  : GenerationProtocol::Responses,
      .include_usage = include_usage,
      .thinking_mode = parsed.thinking_mode,
      .observe_prefill = parsed.stream && request.path == vulformer_responses_route,
      .observe_reasoning = parsed.include_reasoning,
      .image_input = parsed.has_images,
      .client_functions = parsed.has_tool_catalog};
  if (parsed.has_images)
    parsed.history.clear();
  auto operation = std::make_shared<HttpOperation>(
      owner.get(), id, std::move(lease), operations_, std::move(info),
      std::move(parsed.history));
  (void)owner.release();
  deliver_operation(request, response, std::move(operation), parsed.stream, id);
}

volatile std::sig_atomic_t stop_requested = 0;

// The existing monitor owns this bounded mirror of captured program rows.
// A later completion observation can strengthen a previously reported lower
// bound even when no new lifecycle record appeared; emit that correction too.
using ProgramReportCursor = std::map<std::pair<std::uint64_t, std::uint64_t>,
                                     std::array<std::uint64_t, 2>>;

// One report per interval on the existing monitor worker. This does not wait
// for GPU completion. GPU totals contain completed samples; lifecycle rows
// additionally expose unfinished builds without treating them as zero time.
void log_kernel_timing_totals(
    const vulformer::ExecutionDiagnosticTimingSession &timing,
    ProgramReportCursor &program_reports, vulformer::web_chat::WebStatus &status) {
  const auto observed = timing.observation_snapshot();
  status.note_queue_timing(observed);
  struct Total {
    std::uint64_t count = 0, nanoseconds = 0;
  };
  using Key = std::tuple<std::uint64_t, unsigned, std::uint64_t>;
  std::map<Key, Total> totals;
  // Raw transfer timelines survive exhaustion of detailed workload keys.
  // The existing snapshot has already grouped them by runtime and direction.
  for (const auto &entry : observed.device_transfer_timelines) {
    if (!entry.occupied)
      continue;
    using D = vulformer::ExecutionDiagnosticTransferDirection;
    using K = vulformer::VulkanDeviceOperationKind;
    const auto kind = entry.direction == D::HostToDevice ? K::HostToDeviceCopy
                      : entry.direction == D::DeviceToHost
                          ? K::DeviceToHostCopy
                          : K::DeviceToDeviceCopy;
    auto &total =
        totals[{entry.runtime_identity, static_cast<unsigned>(kind), 0}];
    total.count += entry.timed_batches;
    total.nanoseconds += entry.summed_nanoseconds;
  }
#ifdef VULFORMER_ENABLE_VULKAN
  for (const auto &kernel : vulformer::live_vulkan_kernel_timing_snapshot()) {
    if (!kernel.captured_dispatches)
      continue;
    auto &total = totals[{kernel.key.runtime_identity, 0,
                          static_cast<unsigned>(kernel.key.kernel)}];
    total.count += kernel.captured_dispatches;
    total.nanoseconds += static_cast<std::uint64_t>(
        kernel.captured_elapsed_ticks *
        static_cast<double>(kernel.timestamp_period));
  }
#endif
  std::ostringstream output;
  output << "KERNEL_TIMING_TOTALS cumulative=1\n"
         << "runtime operation kernel_or_transfer count total_ms\n";
  for (const auto &[key, total] : totals) {
    const auto &[runtime, kind, id] = key;
    const auto operation =
        static_cast<vulformer::VulkanDeviceOperationKind>(kind);
    std::string_view name = "unknown";
    if (operation == vulformer::VulkanDeviceOperationKind::ComputeDispatch &&
        id != 0 && id <= vulformer::kVulkanKernelInventorySize)
      name = vulformer::vulkan_kernel_identity(
                 static_cast<vulformer::VulkanKernelId>(id))
                 .name();
    else if (operation ==
             vulformer::VulkanDeviceOperationKind::HostToDeviceCopy)
      name = "host_to_device";
    else if (operation ==
             vulformer::VulkanDeviceOperationKind::DeviceToHostCopy)
      name = "device_to_host";
    else if (operation ==
             vulformer::VulkanDeviceOperationKind::DeviceToDeviceCopy)
      name = "device_to_device";
    output << runtime << ' ' << kind << ' ' << name << ' ' << total.count << ' '
           << total.nanoseconds / 1e6 << '\n';
  }
  for (const auto &entry : observed.device_transfer_timelines)
    if (entry.occupied)
      output << "KERNEL_TIMING_TRANSFER runtime=" << entry.runtime_identity
             << " direction="
             << vulformer::execution_diagnostic_transfer_direction_name(
                    entry.direction)
             << " batches=" << entry.timed_batches
             << " regions=" << entry.copy_regions << " bytes=" << entry.bytes
             << " total_ms=" << entry.summed_nanoseconds / 1e6
             << " maximum_ms=" << entry.maximum_nanoseconds / 1e6 << '\n';
  output << "HOST_TIMING_TOTALS cumulative=1 scopes_overlap=1\n";
  for (const auto &entry : timing.snapshot())
    if (entry.count && entry.clock == vulformer::ExecutionDiagnosticClock::HostWall) {
      output << "HOST_TIMING stage="
             << vulformer::execution_diagnostic_stage_name(entry.stage)
             << " clock="
             << vulformer::execution_diagnostic_clock_name(entry.clock)
             << " count=" << entry.count
             << " total_ms=" << entry.total_nanoseconds / 1e6
             << " maximum_ms=" << entry.maximum_nanoseconds / 1e6
             << " thread_cpu_samples=" << entry.thread_cpu_samples
             << " thread_cpu_ms=";
      if (entry.thread_cpu_samples)
        output << entry.thread_cpu_nanoseconds / 1e6;
      else
        output << "unavailable";
      output << '\n';
    }
  for (const auto &entry : observed.fence_waits)
    if (entry.occupied)
      output << "HOST_FENCE_WAIT runtime=" << entry.runtime_identity << " role="
             << vulformer::execution_diagnostic_fence_role_name(entry.role)
             << " waits=" << entry.waits
             << " blocking_waits=" << entry.blocking_waits
             << " blocking_ms=" << entry.blocking_nanoseconds / 1e6
             << " blocking_union_ms=" << entry.blocking_union_nanoseconds / 1e6
             << " maximum_ms=" << entry.maximum_blocking_nanoseconds / 1e6
             << " overlap_gpu_ms="
             << entry.overlap_device_work_nanoseconds / 1e6
             << " overlap_uncertainty_ms="
             << entry.overlap_clock_uncertainty_nanoseconds / 1e6
             << " waits_with_ready_provider_work="
             << entry.blocking_waits_with_provider_ready_work << '\n';
  for (const auto &entry : observed.transfers)
    if (entry.occupied)
      output << "HOST_TRANSFER_TOTAL direction="
             << vulformer::execution_diagnostic_transfer_direction_name(
                    entry.direction)
             << " bridge_kind=" << entry.bridge_kind << " count=" << entry.count
             << " bytes=" << entry.bytes
             << " staged_count=" << entry.staged_count
             << " direct_write_ms=" << entry.direct_write_nanoseconds / 1e6
             << '\n';
  for (const auto &timeline : observed.device_timelines)
    if (timeline.occupied)
      output << "KERNEL_TIMING_QUEUE runtime=" << timeline.runtime_identity
             << " busy_ms=" << timeline.busy_nanoseconds / 1e6
             << " queue_empty_ms="
             << timeline.queue_empty_device_nanoseconds / 1e6
             << " definitely_empty_ms="
             << timeline.definitely_empty_queue_nanoseconds / 1e6
             << " empty_upper_bound_ms="
             << timeline.empty_queue_upper_bound_nanoseconds / 1e6 << '\n';
  // These are per-program observations, not a sum of disjoint critical-path
  // time. No execution lock, GPU query or fence wait occurs while formatting.
  for (const auto &program : observed.programs) {
    const auto &identity = program.identity;
    const std::array revision{program.last_record,
                              program.confirmed_empty_during_build_nanoseconds};
    auto [entry, inserted] = program_reports.try_emplace(
        std::pair{identity.runtime, identity.program}, revision);
    if (!inserted && entry->second == revision)
      continue;
    entry->second = revision;
    output << "EXECUTION_PROGRAM runtime=" << identity.runtime
           << " program=" << identity.program << " graph=" << identity.graph
           << " replaces_program=" << identity.replaces_program
           << " first_layer=" << identity.first_layer
           << " layers=" << identity.layers << " members=" << identity.members
           << " rows=" << identity.rows
           << " build_begin_ns=" << program.build_begin
           << " build_end_ns=" << program.build_end
           << " retired_at_ns=" << program.retired_host_nanoseconds << " build="
           << (!program.build_begin ? "not_captured"
               : !program.build_end ? "in_progress"
                                    : "closed");
    if (program.build_end) {
      output << " build_ms=" << (program.build_end - program.build_begin) / 1e6;
      if (program.build_cpu_available)
        output << " build_cpu_ms=" << program.build_cpu_nanoseconds / 1e6;
      else
        output << " build_cpu_ms=unavailable";
      output << " confirmed_queue_empty_during_build_ms="
             << program.confirmed_empty_during_build_nanoseconds / 1e6;
    } else {
      output << " build_ms=unavailable build_cpu_ms=unavailable"
                " confirmed_queue_empty_during_build_ms=unavailable";
    }
    output << " submitted=" << (identity.submitted_host_nanoseconds != 0)
           << " gap_measure=host_observed_lower_bound"
           << " runtime_queue_pairs=" << program.consecutive_queue_pairs
           << " runtime_pairs_without_completion="
           << program.queue_pairs_without_completion;
    if (program.retired_host_nanoseconds) {
      const auto &retired = program.retirement;
      output << " retirement="
             << vulformer::execution_diagnostic_program_retirement_reason_name(
                    retired.reason)
             << " invalidated_by="
             << vulformer::execution_diagnostic_program_retirement_reason_name(
                    retired.invalidated_by)
             << " workspace_slots_before=" << retired.workspace_slots
             << " workspace_capacity=" << retired.workspace_capacity
             << " program_workspace_slots=" << retired.program_workspace_slots
             << " claimed_slots=" << retired.claimed_slots
             << " overlapping_claim_slots=" << retired.overlapping_claim_slots
             << " bridge_banks_before=" << retired.bridge_banks
             << " bridge_capacity=" << retired.bridge_capacity;
    } else {
      output << " retirement=not_captured";
    }
    output << '\n';
  }
  output << "KERNEL_TIMING_COVERAGE dropped_device_intervals="
         << observed.dropped_device_intervals
         << " dropped_device_keys=" << observed.dropped_device_keys
         << " dropped_queue_submissions="
         << observed.dropped_queue_submission_events
         << " dropped_queue_completions="
         << observed.dropped_queue_completion_events
         << " dropped_transfer_keys=" << observed.dropped_transfer_keys
         << " dropped_host_transfer_intervals="
         << observed.dropped_host_transfer_intervals
         << " dropped_fence_wait_keys=" << observed.dropped_fence_wait_keys
         << " dropped_fence_wait_intervals="
         << observed.dropped_fence_wait_intervals
         << " dropped_host_recording_intervals="
         << observed.dropped_host_recording_intervals
         << " dropped_host_phase_intervals="
         << observed.dropped_host_phase_intervals << '\n';
  const auto text = output.str();
  emit_diagnostic_record(text);
  std::fflush(stderr);
}

// During initialization the listener outlives its HTTP workers and joins
// before any route owners are destroyed, including on a model-load failure.
class ChatListener {
public:
  explicit ChatListener(httplib::Server &server)
      : server_(server), result_(std::async(std::launch::async, [&server] {
          try {
            const bool listened = server.listen_after_bind();
            return std::pair{listened, errno};
          } catch (...) {
            server.decommission();
            throw;
          }
        })) {}

  ~ChatListener() {
    if (result_.valid()) {
      stop();
      result_.wait();
    }
  }

  void stop() {
    // The monitor calls this on shutdown. Startup unwinding can call it
    // before the monitor exists, or after the monitor has been joined.
    if (stopping_)
      return;
    server_.wait_until_ready();
    if (server_.is_running())
      server_.stop();
    stopping_ = true;
  }

  std::pair<bool, int> join() { return result_.get(); }

private:
  httplib::Server &server_;
  bool stopping_ = false;
  std::future<std::pair<bool, int>> result_;
};

httplib::Server::HandlerResponse serve_loading(
    const httplib::Request &request, httplib::Response &response) {
  response.set_header("Cache-Control", "no-store");
  if ((request.method == "GET" || request.method == "HEAD") &&
      (request.path == "/" || request.path == "/status")) {
    constexpr auto page = R"(<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="2">
<title>Loading model… · Vulformer</title>
<h1>Loading model…</h1>
<p>This page will refresh automatically.</p>
</html>
)";
    response.status = 200;
    response.set_content(page, "text/html; charset=utf-8");
  } else {
    response.set_header("Retry-After", "2");
    json_error(response, 503, "MODEL_LOADING", "Vulformer is loading the model");
  }
  return httplib::Server::HandlerResponse::Handled;
}

// A launch retains the storage of every borrowed load option through teardown.
// The Worker writes the prepared files once, before closing an existing model.
struct ModelLaunch {
  std::vector<std::string> command;
  Options options;
  mls::Selection selection;
  mls::Prepared held;
  Json settings;
  std::exception_ptr initial_error;
};

using InactiveStatus = std::atomic<std::shared_ptr<WebStatus>>;

struct WebInstance final : mls::Instance {
  InactiveStatus &inactive;
  std::shared_ptr<WebStatus> next_inactive;
  std::shared_ptr<const ModelLaunch> launch;
  std::optional<vulformer::ExecutionDiagnosticTimingSession> kernel_timing;
  std::optional<NativeServer> native;
  std::optional<WebChat> web_chat;
  std::optional<WebStatus> web_status;
  std::string display_name;
  std::string device_summary;
  vulformer_service_info previous_report{};
  std::chrono::steady_clock::time_point previous_report_at{};
  bool previous_http_requests = false;
  bool previous_interval_had_tokens = false;
  ProgramReportCursor program_reports;

  WebInstance(std::shared_ptr<const ModelLaunch> input, const mls::Identity &identity,
              std::shared_ptr<const WebSearch> search, std::string cpu_model_name,
              std::shared_ptr<ChatTopLogitsOutput> &logits,
              InactiveStatus &idle, std::shared_ptr<WebStatus> after)
      : inactive(idle), next_inactive(std::move(after)), launch(std::move(input)) {
    const auto &options = launch->options;
    package_id = launch->held.id;
    launch->held.check();
    if (options.log_level == 3)
      kernel_timing.emplace(true, static_cast<std::size_t>(options.kernel_timing_capacity), false);
    std::vector<std::shared_ptr<const vulformer::web_chat::GenerationMode>> modes;
    if (options.image_generation()) {
      auto image = vulformer::web_chat::load_diffusion_image_mode(
          options.model, options.backend, options.device, options.seed.value_or(0));
      display_name = image.mode->info().label;
      device_summary = std::move(image.device_label);
      if (managed_log)
        managed_log->system_field("model", {{"task", "image-generation"}, {"label", display_name}});
      modes.push_back(std::move(image.mode));
    } else {
      native.emplace(options, logits);
      chat_log_server.store(native->get(), std::memory_order_release);
      log_chat_event("kv_pools_initialized");
      const auto &info = native->info();
      display_name.assign(info.display_name, info.display_name_size);
      describe_chat_execution_configuration(
          *native->get(), &device_summary);
    }
    const auto *service = native ? native->get()->service : nullptr;
    web_chat.emplace(
        options, native ? &*native : nullptr, package_id, identity,
        std::move(search), GenerationModes(std::move(modes)));
    web_status.emplace(
        service, display_name,
        std::move(cpu_model_name), static_cast<std::size_t>(options.initial_request_slots()),
        options.status_period, options.status_map_period,
        kernel_timing ? &*kernel_timing : nullptr, status_log,
        options.diagnostic_log.file ? nullptr : managed_log,
        options.log_level);
    previous_report.struct_size = sizeof(previous_report);
    previous_report.api_version = VULFORMER_API_VERSION;
    if (service && chat_log_level >= 1)
      vulformer_service_get_info(service, &previous_report);
    previous_report_at = std::chrono::steady_clock::now();
    if (kernel_timing)
      kernel_timing->begin_capture();
    launch->held.check();
  }

  ~WebInstance() override { close(); }

  vulformer_service *service() const noexcept override {
    return native ? native->get()->service : nullptr;
  }
  void close_non_native_admission() noexcept override {
    web_chat->close_admission();
    // Status clients reject retired epochs, including earlier idle periods.
    // O(1) pointer exchange under the cutoff monitor. Prepare before ready
    // and release the old cache later, outside the monitor.
    next_inactive = inactive.exchange(std::move(next_inactive));
  }
  void draining() noexcept override { web_chat->drain(); }
  void interrupt() noexcept override { web_chat->shutdown(); }

  // Route readers are gone. Settle background conversations before dropping
  // continuation storage, status observers, timing, then the engine itself.
  mls::Status close() noexcept override {
    if (web_chat) {
      web_chat->wait_for_operations();
      web_chat->release_history();
      web_chat.reset();
    }
    web_status.reset();
    if (kernel_timing)
      kernel_timing->end_capture();
    const auto result = native ? native->close() : mls::Status{};
    native.reset();
    kernel_timing.reset();
    return result;
  }

  Json describe() const {
    const auto &inputs = launch->held.inputs;
    const auto &options = launch->options;
    Json summary{{"name", display_name}, {"device", device_summary},
                 {"model_key", web_chat->model_key()}, {"conversation_key", web_chat->conversation_key()},
                 {"base_id", inputs.front().package->id}, {"task", options.task},
                 {"settings", launch->settings}, {"threads", options.threads}};
    for (const auto &file : inputs) {
      if (file.package->role == mls::Role::Assistant)
        summary["assistant_id"] = file.package->id;
      if (file.package->role == mls::Role::Projector)
        summary["projector_id"] = file.package->id;
    }
    if (native) {
      const auto &info = native->info();
      summary["physical_rows"] = info.physical_rows;
      summary["kv_storage"] = storage_name(info.storage);
      summary["kv_placement"] = placement_name(info.placement);
      summary["max_vram_mib"] = native->get()->effective_maximum_vram_mib;
    }
    return summary;
  }

  // Only the process monitor calls this method. Its cursor belongs to the
  // current engine, so counters from different instances never mix.
  void monitor() {
    const auto &options = launch->options;
    auto &application = *web_chat;
    auto &status = *web_status;
    const auto *service = this->service();
    application.collect_expired_responses();
    if (options.log_level == 3 || options.prefill_trace == 2)
      status.log_cohort_rows();
    if (std::chrono::steady_clock::now() - previous_report_at < std::chrono::seconds(5))
      return;
    if (service && chat_log_level >= 1) {
      vulformer_service_info current{};
      current.struct_size = sizeof(current);
      current.api_version = VULFORMER_API_VERSION;
      if (vulformer_service_get_info(service, &current)
              .code == VULFORMER_STATUS_OK) {
        const bool http_requests_active = application.has_requests();
        const auto sampled_at = std::chrono::steady_clock::now();
        const bool had_requests =
            previous_http_requests || http_requests_active ||
            previous_report.active_requests || current.active_requests ||
            current.admitted_requests !=
                previous_report.admitted_requests;
        const ChatTokenInterval interval{
            current.generated_tokens - previous_report.generated_tokens,
            current.prefill_tokens - previous_report.prefill_tokens,
            std::chrono::duration<double>(sampled_at - previous_report_at)
                .count(),
            http_requests_active};
        // Advance on idle samples too; resumed work never includes an
        // earlier idle interval in its rate. No per-request scan/ledger.
        previous_report = current;
        previous_report_at = sampled_at;
        previous_http_requests = http_requests_active;
        const bool interval_had_tokens =
            interval.decode_tokens || interval.prefill_tokens;
        const bool report_reset = previous_interval_had_tokens;
        previous_interval_had_tokens = interval_had_tokens;
        if (had_requests || interval_had_tokens || report_reset) {
          log_chat_event("runtime_summary", {}, nullptr, 0, 0, 0, 0, {},
                         {}, {}, true, &current, &interval);
          if (kernel_timing)
            log_kernel_timing_totals(*kernel_timing, program_reports,
                                     status);
        }
      }
    }
  }
};

// The Web Controller shares the same transition owner and Worker cutoff as
// direct C clients. The listener never stores a pointer to an old assignment.
class WebHost {
public:
  WebHost(const Options &options, const LaunchDefaults &defaults,
          std::shared_ptr<const WebSearch> search, std::string cpu)
      : initial_(options), defaults_(defaults), search_(std::move(search)),
        cpu_(std::move(cpu)),
        idle_(make_idle_status()),
        inventory_(options.model_dir, std::vector<fs::path>{
            options.model, options.mtp_assistant, options.image_projector}) {}

  void startup() {
    if (!initial_.model.empty()) {
      auto launch = std::make_shared<ModelLaunch>();
      launch->options = initial_;
      launch->settings = Json::object();
      launch->selection.model = mls::local_path(initial_.model);
      if (!initial_.mtp_assistant.empty())
        launch->selection.assistant = mls::local_path(initial_.mtp_assistant);
      if (!initial_.image_projector.empty())
        launch->selection.projector = mls::local_path(initial_.image_projector);
      std::uint64_t operation{};
      auto status = session_.load(assignment(launch, true), operation);
      if (!status.code)
        status = session_.wait(operation, UINT64_MAX);
      if (launch->initial_error) {
        try {
          std::rethrow_exception(launch->initial_error);
        } catch (const std::exception &failure) {
          if (!launch->held.inputs.empty())
            throw;
          throw initialization_failure(initial_, failure.what());
        }
      }
      if (status.code)
        throw std::runtime_error(status.reason);
    }
    if (!initial_.model_dir.empty())
      inventory_.rescan();
  }

  mls::Assignment configure(mls::Selection selection, const Json &settings) {
    auto launch = std::make_shared<ModelLaunch>();
    launch->settings = settings;
    launch->selection = std::move(selection);
    if (!settings.contains("task")) {
      if (launch->selection.model->role == mls::Role::Image)
        launch->settings["task"] = "image-generation";
      else if (initial_.image_generation())
        launch->settings["task"] = "generation";
    }
    auto path = [](const mls::PackageRef &package) {
      return package ? package->path.string() : std::string{};
    };
    launch->command = vulformer::web_chat::model_arguments(
        defaults_, launch->settings, path(launch->selection.model),
        path(launch->selection.assistant), path(launch->selection.projector));
    std::vector<char *> args;
    for (auto &value : launch->command)
      args.push_back(value.data());
    launch->options = arguments(static_cast<int>(args.size()), args.data());
    if ((launch->selection.model->role == mls::Role::Image) != launch->options.image_generation())
      throw std::invalid_argument("model and task do not match");
    return assignment(launch, false);
  }

  std::shared_ptr<WebInstance> current() {
    auto view = session_.inspect();
    return view.serving ? borrow(std::move(*view.serving)) : nullptr;
  }

  void mount(httplib::Server &server) {
    vulformer::web_chat::ModelManagement{
      session_, inventory_,
      [this](auto selection, const auto &settings) {
        return configure(std::move(selection), settings);
      },
      [](const mls::Instance &instance) {
        return static_cast<const WebInstance &>(instance).describe();
      }}.mount(server);
    WebChat::mount({server, [this](const auto &request, auto &response, bool cancellation) {
                       return resolve(request, response, cancellation);
                     }, read_web_body});
    WebStatus::mount(server, [this]() -> std::shared_ptr<WebStatus> {
      if (auto view = current())
        return std::shared_ptr<WebStatus>(view, &*view->web_status);
      return idle_.load();
    });
  }

  void capture(httplib::Response &response) const {
    if (!response.user_data.get<mls::Identity>("worker"))
      response.user_data.set("worker", session_.snapshot().info.current);
  }
  void stop() noexcept {
    session_.request_stop();
    inventory_.stop();
  }
  mls::Status close() noexcept {
    stop();
    return session_.close();
  }

private:
  std::shared_ptr<WebStatus> make_idle_status() const {
    return std::make_shared<WebStatus>(
        nullptr, "No model loaded", cpu_, 0, initial_.status_period,
        initial_.status_map_period, nullptr, status_log,
        initial_.diagnostic_log.file ? nullptr : managed_log, initial_.log_level);
  }

  mls::Assignment assignment(const std::shared_ptr<ModelLaunch> &launch, bool initial) {
    return {launch->selection.model->path.filename().string(),
        [this, launch, initial] {
          try {
            launch->held = mls::prepare(
                launch->selection, session_.stop_token(),
                initial ? vulformer::file_io::FileLock::Wait : vulformer::file_io::FileLock::Try);
            inventory_.remember(launch->held, initial);
          } catch (...) {
            if (initial)
              launch->initial_error = std::current_exception();
            throw;
          }
        },
        [this, launch, initial](const mls::Identity &identity) {
          try {
            if (!initial)
              log_chat_options(launch->options);
            return std::make_unique<WebInstance>(launch, identity, search_, cpu_, logits_,
                                                 idle_, make_idle_status());
          } catch (...) {
            if (initial)
              launch->initial_error = std::current_exception();
            throw;
          }
        }};
  }

  static std::shared_ptr<WebInstance> borrow(mls::Session::Route reader) {
    auto route = std::make_shared<mls::Session::Route>(std::move(reader));
    return std::shared_ptr<WebInstance>(route, &static_cast<WebInstance &>(route->instance()));
  }

  WebChat *resolve(const httplib::Request &request, httplib::Response &response, bool cancellation) {
    const auto *original = response.user_data.get<mls::Identity>("worker");
    if (!original)
      vulformer::process_fatal_invariant("HTTP routing lost its Worker identity");
    try {
      auto view = borrow(session_.route(*original, cancellation));
      auto *application = &*view->web_chat;
      if (!application->supports(request.path)) {
        json_error(response, 404, "NOT_FOUND", "route not found");
        return nullptr;
      }
      response.user_data.set("instance", std::shared_ptr<const void>(std::move(view)));
      return application;
    } catch (const mls::LoadError &error) {
      if (error.status.code == VULFORMER_STATUS_INVALID_STATE)
        json_error(response, 412, "MODEL_CHANGED", "model instance changed before admission");
      else
        json_error(response, 503, "SERVICE_NOT_READY", "no model accepting requests");
      return nullptr;
    }
  }

  const Options &initial_;
  const LaunchDefaults &defaults_;
  std::shared_ptr<const WebSearch> search_;
  std::string cpu_;
  InactiveStatus idle_;
  std::shared_ptr<ChatTopLogitsOutput> logits_;
  mls::Inventory inventory_;
  mls::Session session_;
};

void signal_handler(int) { stop_requested = 1; }

} // namespace

int main(int argc, char **argv) {
  // Keep the process sink alive until all model and HTTP owners drain.
  std::unique_ptr<DiagnosticLog> diagnostic_log;
  struct StatusSinkLifetime {
    bool installed = false;
    ~StatusSinkLifetime() {
      if (installed)
        vulformer::diagnostic_record_sink.store(nullptr, std::memory_order_release);
    }
  } status_sink;
  try {
    VULFORMER_DEVELOPMENT_RESULT(configure_devices, (void)0);
    LaunchDefaults defaults;
    const auto options = arguments(argc, argv, &defaults);
    if (!options.diagnostic_log.directory.empty() || options.diagnostic_log.file) {
      diagnostic_log = std::make_unique<DiagnosticLog>(options.diagnostic_log);
      managed_log = diagnostic_log.get();
    } else {
      // Without a file destination the browser's bounded log owns reviewed
      // native records. Startup failures and fatal output retain their
      // explicit stderr paths. Install before model discovery and loading.
      vulformer::diagnostic_record_sink.store(
          [](std::string_view record) noexcept { status_log.append(record); },
          std::memory_order_release);
      status_sink.installed = true;
    }
    options.experiments.apply_cpu_instruction_ceiling();
    vulformer::set_execution_diagnostic_kv_trace_enabled(
        options.experiments.kv_trace());
    vulformer::set_execution_diagnostic_chunk_trace_enabled(
        options.prefill_trace == 2);
    vulformer::set_execution_diagnostic_command_trace_enabled(
        options.command_trace);
    vulformer::ServingSchedulerCore::set_cohort_plan_checks_enabled(
        vulformer::application::runtime_check_enabled(options.checks,
                                                      "cohort-plan"));
#ifdef VULFORMER_ENABLE_VULKAN
    vulformer::VulkanModelCapacity::set_checks_enabled(
        vulformer::application::runtime_check_enabled(options.checks,
                                                      "capacity-plan"));
    vulformer::set_attention_workspace_checks_enabled(
        vulformer::application::runtime_check_enabled(options.checks,
                                                      "attention-workspace"));
    vulformer::set_kv_placement_checks_enabled(
        vulformer::application::runtime_check_enabled(options.checks,
                                                      "kv-placement"));
#endif
    auto cpu_model_name = chat_cpu_model_name();
    std::optional<vulformer::ExecutionStartupDiagnosticScope> startup_diagnostics;
    if (managed_log) {
      chat_logging = true;
      // Level zero still retains native warnings; detailed tracing starts at2.
      vulformer::set_execution_diagnostic_log_level(std::max(1U, options.log_level));
      startup_diagnostics.emplace();
      chat_prefill_trace = options.prefill_trace != 0;
      log_chat_options(options);
      log_chat_machine(cpu_model_name);
      log_chat_build_configuration();
    }
    chat_log_start = std::chrono::steady_clock::now();
    chat_log_level = options.log_level;
    log_chat_event("startup");
    vulformer::execution_startup_diagnostic("chat", "bootstrap", "begin");
    // Retain the private immutable snapshot through server/operation teardown.
    // Loading keys alone does not enable a search provider or contact it.
    const auto api_keys = options.api_key_file
        ? vulformer::application::ProviderApiKeys::from_file(*options.api_key_file)
        : vulformer::application::ProviderApiKeys{};
    if (options.search_provider == "none" && !options.search_endpoint.empty())
      throw std::invalid_argument("--search-endpoint requires --search-provider serper");
    std::shared_ptr<const WebSearch> search;
    if (options.search_provider != "none")
      search = std::make_shared<WebSearch>(options.search_provider, api_keys, options.search_endpoint);
    vulformer::raise_application_file_descriptor_soft_limit();
    // Keep timestamp collection independent of per-operation text tracing.
    vulformer::set_execution_diagnostic_detail_logging_enabled(false);
    const auto &runtime_root = vulformer::application_runtime_root();
    WebShell shell(options, load_assets(runtime_root / fs::path(std::string(
        vulformer::templarity_integration::web_chat_assets_relative))));
    WebHost host(options, defaults, std::move(search), std::move(cpu_model_name));
    std::atomic<bool> starting{true};
    // These captured startup facts outlive the server. The callback is used
    // only by synchronous bind/listen setup and is removed before any HTTP
    // worker starts, so it cannot race with request handling.
    int listener_os_error = 0;
    auto listener_error = httplib::Error::Success;
    std::atomic<bool> web_shutdown{false};
    httplib::Server server;
    server.set_payload_max_length(kRawBodyLimit);
    server.set_exception_handler([](const httplib::Request &,
                                    httplib::Response &response,
                                    std::exception_ptr) {
      json_error(response, 500, "INTERNAL_ERROR",
                 "the native CHAT server rejected an internal failure");
    });
    server.set_error_handler([&](const httplib::Request &request,
                                  httplib::Response &response) {
      if (response.body.empty()) {
        const auto active = host.current();
        shell.route_error(active && active->launch->options.image_generation(), request, response);
      }
    });
    // An Expect client can defer its entire body after the acknowledgement.
    // Pin only the routing identity here. It carries no admission or reader.
    server.set_expect_100_continue_handler([&](const httplib::Request &, httplib::Response &response) {
      host.capture(response);
      return 100;
    });
    server.set_pre_routing_handler([&](const httplib::Request &request,
                                        httplib::Response &response) {
      // Keep the historical loading page at configured startup. Status data
      // and operation reads are available before readiness as well.
      if (starting.load(std::memory_order_acquire) &&
          request.path != "/vulformer/v1/lifecycle" &&
          request.path != "/vulformer/v1/status" &&
          request.path != "/vulformer/v1/models" &&
          request.path != "/vulformer/v1/shutdown")
        return serve_loading(request, response);
      host.capture(response);
      const bool numerical = options.model_dir.empty() &&
          options.task != "generation" && !options.image_generation();
      return shell.pre_route(numerical, request, response);
    });
    server.set_error_logger(
        [&](const httplib::Error &error, const httplib::Request *) {
          listener_os_error = errno;
          listener_error = error;
        });
    errno = 0;
    int port = 0;
    if (options.port == 0)
      port = server.bind_to_any_port(options.host);
    else if (server.bind_to_port(options.host, static_cast<int>(options.port)))
      port = static_cast<int>(options.port);
    if (!listener_os_error)
      listener_os_error = errno;
    server.set_error_logger({});
    if (port <= 0) {
      const auto operation =
          listener_error == httplib::Error::BindIPAddress
              ? "cannot bind the requested listener"
          : listener_error == httplib::Error::Listen
              ? "cannot start listening on the requested address"
              : "cannot open the requested HTTP listener";
      throw std::runtime_error(listener_failure_reason(
          operation, options.host, options.port, listener_os_error));
    }

    host.mount(server);
    server.Post("/vulformer/v1/shutdown",
                [&web_shutdown](const httplib::Request &request,
                                httplib::Response &response) {
      if (!vulformer::web_chat::management_origin_allowed(request) ||
          request.get_header_value_count("Origin") != 1 ||
          request.get_header_value_count("X-Vulformer-Shutdown") != 1 ||
          request.get_header_value("X-Vulformer-Shutdown") != "confirm") {
        json_error(response, 403, "FORBIDDEN",
                   "Confirm shutdown on this server's Status page");
        return;
      }
      response.status = 202;
      response.set_header("Cache-Control", "no-store");
      response.set_header("Connection", "close");
      response.set_content(R"({"shutdown":"requested"})", "application/json");
      web_shutdown.store(true, std::memory_order_release);
    });
    if (managed_log)
      managed_log->mount(server);
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    ChatListener listener(server);
    std::jthread monitor([&](std::stop_token stop) {
      auto next_report = std::chrono::steady_clock::now();
      while (!stop.stop_requested()) {
        if (stop_requested || web_shutdown.load(std::memory_order_acquire)) {
          host.stop();
          listener.stop();
          return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= next_report) {
          if (auto view = host.current())
            view->monitor();
          next_report = now + std::chrono::seconds(1);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    });
    host.startup();
    std::string display_name = "unloaded";
    std::string device_summary;
    if (const auto started = host.current()) {
      display_name = started->display_name;
      device_summary = started->device_summary;
    }
    const auto ready_json = json_bytes(
        {{"host", options.host}, {"port", port}, {"ready", true}});
    vulformer::execution_startup_diagnostic("chat", "bootstrap", "end");
    if (startup_diagnostics)
      startup_diagnostics->finish();
    if (auto instance = host.current())
      log_chat_event("ready");
    else
      log_chat_event("ready", {}, nullptr, 0, 0, 0, 0, {}, {}, {}, false);
    if (managed_log)
      managed_log->mark_ready();
    starting.store(false, std::memory_order_release);
    std::cout << ready_json << std::endl;
    if (options.verbosity) {
      const auto url_host = options.host == "::1" ? "[::1]" : "127.0.0.1";
#ifdef VULFORMER_ENTERPRISE_EDITION
      constexpr std::string_view edition = "Enterprise ";
#else
      constexpr std::string_view edition = "";
#endif
      if (options.task == "generation" || options.image_generation())
        std::cout << "Vulformer " << edition << "Chat is ready.\n  Open: http://"
                  << url_host << ':' << port << "/\n";
      else
        std::cout << "Vulformer " << edition << options.task
                  << " API is ready.\n  Base URL: http://" << url_host << ':'
                  << port << "/v1\n";
      std::cout << "  Status: http://" << url_host << ':' << port << "/status\n";
      std::cout << "  Model: " << display_name << '\n'
                << "  Device: "
                << (device_summary.empty() ? "unavailable" : device_summary)
                << '\n'
                << "  Web search: "
                << (options.search_provider == "none" ? "disabled"
                                                      : options.search_provider)
                << (options.search_endpoint.empty() ? "" : " (custom endpoint)")
                << '\n'
                << "  Listening: " << options.host << ':' << port << '\n';
      if (options.host == "0.0.0.0")
        std::cout << "  " << kListenerAccess << '\n';
      std::cout << std::flush;
    }
    const auto [listened, listen_error] = VULFORMER_DEVELOPMENT_RESULT(
        serve_concurrent_inputs, listener.join(), listener, host);
    monitor.request_stop();
    monitor.join();
    if (!listened && !stop_requested && !web_shutdown.load(std::memory_order_acquire))
      throw std::runtime_error(listener_failure_reason(
          "the HTTP listener failed", options.host, port, listen_error));
    // The shutdown thread may already have relinquished the last route.
    log_chat_event("shutdown_begin", {}, nullptr, 0, 0, 0, 0, {}, {}, {}, false);
    const auto closed = host.close();
    if (closed.code)
      throw std::runtime_error(closed.reason);
    log_chat_event("shutdown_end");
    if (managed_log)
      managed_log->mark_clean();
    return 0;
  } catch (const std::exception &error) {
    if (managed_log)
      emit_diagnostic_record(DiagnosticLog::startup_failure_record);
    std::cerr << "vulformer-server startup failed: " << error.what() << '\n';
    return 1;
  }
}
