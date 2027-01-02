#pragma once

#include "../cpu_placement_option.hpp"
#include "../chat_tool_history.hpp"

#include "core/checked/checked.hpp"
#include "kv/kv_layer_placement_plan.hpp"
#include <vulformer/vulformer.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::web_chat {

struct RetainedHistoryBudget {
  std::uint64_t entries = 0;
  std::uint64_t token_slots = 0;
};

// The HTTP owner may hold 32 completed response IDs while every active slot
// prepares a child. Each admitted turn can legally reserve the model context
// when its generation limit is left at the server's context-bound default.
inline std::optional<RetainedHistoryBudget>
plan_retained_history_budget(std::uint64_t context_tokens,
                             std::uint64_t active_requests) noexcept {
  if (!context_tokens || !active_requests)
    return std::nullopt;
  const auto entries = checked::try_add(active_requests, std::uint64_t{32});
  if (!entries)
    return std::nullopt;
  const auto slots = checked::try_multiply(context_tokens, entries.value());
  if (!slots)
    return std::nullopt;
  return RetainedHistoryBudget{entries.value(), slots.value()};
}

} // namespace vulformer::web_chat

#ifdef VULFORMER_ENABLE_VULKAN
namespace vulformer {
class VulkanRuntime;
}
#endif

using VulformerChatNativeStatus = vulformer_status_t;

class ChatTopLogitsOutput;

struct VulformerChatVramLimit {
  std::string_view device_id;
  std::int64_t mib;
};

struct VulformerChatNativeConfig {
  std::uint32_t version = 0;
  const char *model_path = nullptr;
  std::size_t model_path_size = 0;
  std::string_view image_projector_path;
  std::string_view mtp_assistant_path;
  std::string_view mtp_device;
  std::uint64_t mtp_draft_tokens = 0;
  std::uint64_t mtp_attention_rows = 4;
  const char *device_id = nullptr;
  std::size_t device_id_size = 0;
  std::uint32_t backend = 0;
  std::uint64_t worker_count = 0;
  std::uint64_t request_capacity = 0;
  std::uint64_t message_capacity = 0;
  bool search_enabled = false;
  vulformer_task_kind task_kind = VULFORMER_TASK_TEXT_GENERATION;
  std::uint64_t maximum_new_tokens = 0;
  std::uint64_t maximum_total_tokens = 0;
  std::uint64_t physical_rows = 0;
  std::uint64_t prefill_min_rows = 0;
  std::uint64_t prefill_max_rows = 0;
  bool pipeline_experiment_explicit = false;
  std::int64_t maximum_vram_mib = 0;
  std::span<const VulformerChatVramLimit> device_vram_limits;
  std::span<const vulformer::application::GpuMemoryLimit> layer_placement_limits;
  bool use_default_vram_ceiling = false;
  std::uint64_t gpu_memory_limit_bytes = 0;
  const vulformer::application::GpuMemoryLimit *gpu_memory_limits = nullptr;
  std::size_t gpu_memory_limit_count = 0;
  const vulformer::application::CpuPlacementRange *cpu_placements = nullptr;
  std::size_t cpu_placement_count = 0;
  const vulformer::application::GpuPlacementRange *gpu_placements = nullptr;
  std::size_t gpu_placement_count = 0;
  const std::string_view *gpu_devices = nullptr;
  std::size_t gpu_device_count = 0;
  bool auto_balance_selected_gpus = false;
  vulformer_computation_mode computation_mode =
      VULFORMER_COMPUTATION_MODE_PERFORMANCE;
  vulformer_cpu_gemm_input cpu_gemm_input = VULFORMER_CPU_GEMM_INPUT_AUTO;
  vulformer_kv_storage_mode kv_storage_mode = VULFORMER_KV_STORAGE_AUTO;
  vulformer_kv_placement kv_placement = VULFORMER_KV_PLACEMENT_ADAPTIVE;
  std::uint64_t kv_decode_headroom_tokens =
      vulformer::kDefaultKvDecodeHeadroomTokens;
  std::uint64_t kv_gpu_pool_tokens = 0;
  vulformer_split_kv_experiment split_kv_experiment{};
  std::uint32_t maximum_prefill_requests = 0;
  std::uint32_t execution_slot_idle_seconds = 0;
  std::uint32_t gpu_placement_forecast_requests =
      VULFORMER_DEFAULT_GPU_PLACEMENT_FORECAST_REQUESTS;
  std::uint32_t kv_command_capacity_granularity_pages = 0;
  std::uint32_t kv_fixed_cpu_layer_prefix = 0;
  std::uint32_t kv_fixed_cpu_layer_begin = 0;
  std::uint32_t kv_fixed_cpu_layer_end = 0;
  bool cpu_prefix_cache = false;
  bool vulkan_prefix_copy = false;
  bool anv_copy_workaround = true;
  bool full_drain_repair = false;
  bool kv_relocation = true;
  std::uint64_t host_arena_bytes = 0;
  std::uint64_t kv_defrag_scratch_bytes = 0;
  std::uint32_t relocation_plan = VULFORMER_DEFAULT_KV_RELOCATION_PLAN;
  std::uint32_t relocation_amplification = 0;
  std::uint32_t gemm_command_cache_entries = 0;
  std::uint32_t gemm_tuning_budget_ms = 0;
  const char *startup_cache_directory = nullptr;
  std::uint32_t attention_command_cache_entries = 0;
  vulformer_prefill_experiment prefill_experiment{};
  vulformer_gpip_experiment gpip_experiment{};
  bool gpip_prefill_overlap = false;
  bool extra_prefill_cohort_budget = false;
  bool defer_new_starts_with_cpu_kv = false;
  bool separate_cpu_kv_cohorts = true;
  bool spread_decode_only_cohorts = false;
  bool wait_for_gpu_kv_admission = false;
  std::uint64_t gpu_admission_extra_tokens = UINT64_MAX;
  bool wavefront_ahead_inputs = true;
  bool serial_prefill_input_conversion = false;
  bool serial_tiled_prefill_input_conversion = false;
  vulformer_sampling_params sampling_defaults{};
  vulformer_chat_thinking_mode thinking_mode = VULFORMER_CHAT_THINKING_ENABLED;
  std::string_view top_logits_path;
  std::shared_ptr<ChatTopLogitsOutput> shared_logits;
};

struct VulformerChatNativeInfo {
  std::uint32_t version = 0;
  std::uint64_t maximum_message_count = 0;
  std::uint64_t maximum_input_bytes = 0;
  bool image_input = false;
  vulformer_kv_placement placement{};
  vulformer_kv_storage_mode storage{};
  std::uint64_t physical_rows{};
  char model_key[1025]{};
  std::size_t model_key_size = 0;
  char display_name[1025]{};
  std::size_t display_name_size = 0;
};

struct VulformerChatNativeMessage {
  const char *role = nullptr;
  std::size_t role_size = 0;
  const char *content = nullptr;
  std::size_t content_size = 0;
  const vulformer::application::ChatMessage *details = nullptr;
};

inline VulformerChatNativeMessage native_message_view(
    const vulformer::application::ChatMessage &message) noexcept {
  return {message.role().data(), message.role().size(),
          message.content().data(), message.content().size(), &message};
}

struct VulformerChatNativeFragment {
  vulformer_output_fragment_kind kind = 0;
  std::uint64_t call_index = 0;
  std::string id, name, delta;
};

struct VulformerChatNativeEvent {
  std::uint32_t version = 0;
  std::int32_t kind = 0;
  std::uint64_t sequence = 0;
  std::uint64_t completion_token_delta = 0;
  std::int32_t terminal_state = 0;
  std::int32_t finish_reason = 0;
  std::uint64_t prompt_tokens = 0;
  std::uint64_t completion_tokens = 0;
  std::uint64_t total_tokens = 0;
  VulformerChatNativeStatus terminal_status{};
  char request_id[257]{};
  std::size_t request_id_size = 0;
  std::string text;
  std::optional<std::string> display_text;
  std::vector<VulformerChatNativeFragment> fragments;
};

struct VulformerChatNativeResult {
  std::uint32_t version = 0;
  std::int32_t terminal_state = 0;
  std::int32_t finish_reason = 0;
  std::uint64_t prompt_tokens = 0;
  std::uint64_t completion_tokens = 0;
  std::uint64_t total_tokens = 0;
  std::uint64_t reused_prompt_tokens = 0;
  VulformerChatNativeStatus terminal_status{};
  char request_id[257]{};
  std::size_t request_id_size = 0;
  std::string text;
  vulformer_continuation *continuation = nullptr;
  std::string content, reasoning;
  std::vector<vulformer::application::ToolCall> tool_calls;
};

struct VulformerChatNativeServer {
  // Capture startup template policy once; requests never borrow the caller's
  // mutable configuration or change another request's thinking setting.
  explicit VulformerChatNativeServer(vulformer_chat_thinking_mode mode =
                                         VULFORMER_CHAT_THINKING_ENABLED) noexcept
      : thinking_mode_(mode) {}
  vulformer_chat_thinking_mode thinking_mode() const noexcept {
    return thinking_mode_;
  }
  vulformer_task_kind task_kind = VULFORMER_TASK_TEXT_GENERATION;
  vulformer_model *model = nullptr;
  vulformer_service *service = nullptr;
  std::int64_t effective_maximum_vram_mib = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<vulformer::VulkanRuntime> capped_runtime;
  std::vector<std::shared_ptr<vulformer::VulkanRuntime>> capped_peer_runtimes;
#endif
  std::uint64_t maximum_new_tokens = 0;
  std::uint64_t maximum_total_tokens = 0;
  std::uint64_t gpu_only_physical_total_tokens = 0;
  std::shared_ptr<ChatTopLogitsOutput> top_logits_output;
  VulformerChatNativeInfo info{};
private:
  const vulformer_chat_thinking_mode thinking_mode_;
};

struct VulformerChatNativeRequest {
  vulformer_request *request = nullptr;
  std::uint64_t gpu_only_physical_total_tokens = 0;
  std::shared_ptr<ChatTopLogitsOutput> top_logits_output;
  std::string client_request_id;
  std::string native_request_id;
  std::atomic_flag cancellation_started = ATOMIC_FLAG_INIT;
};

extern "C" {

std::uint32_t vulformer_chat_native_version() noexcept;

VulformerChatNativeServer *
vulformer_chat_native_server_create(const VulformerChatNativeConfig *,
                                    VulformerChatNativeStatus *) noexcept;
std::int32_t
vulformer_chat_native_server_info(const VulformerChatNativeServer *,
                                  VulformerChatNativeInfo *,
                                  VulformerChatNativeStatus *) noexcept;
std::int32_t
vulformer_chat_native_server_close(VulformerChatNativeServer *,
                                   VulformerChatNativeStatus *) noexcept;

VulformerChatNativeRequest *
vulformer_chat_native_submit(VulformerChatNativeServer *,
                             const VulformerChatNativeMessage *, std::size_t,
                             VulformerChatNativeStatus *) noexcept;
VulformerChatNativeRequest *vulformer_chat_native_submit_with_sampling(
    VulformerChatNativeServer *, const VulformerChatNativeMessage *,
    std::size_t, const vulformer_sampling_params *,
    VulformerChatNativeStatus *) noexcept;
VulformerChatNativeRequest *vulformer_chat_native_submit_response(
    VulformerChatNativeServer *, const VulformerChatNativeMessage *,
    std::size_t, const vulformer_sampling_params *,
    const vulformer_continuation *, std::uint32_t, std::uint64_t, const char *,
    std::uint32_t, std::int64_t, VulformerChatNativeStatus *,
    const vulformer_tool_output_options * = nullptr,
    const vulformer_chat_tool_catalog * = nullptr,
    const vulformer_output_constraint_selection * = nullptr,
    std::optional<vulformer_chat_thinking_mode> = std::nullopt,
    bool observe_reasoning = false,
    std::uint64_t *measured_prompt_tokens = nullptr) noexcept;
std::int32_t
vulformer_chat_native_request_cancel(VulformerChatNativeRequest *,
                                     VulformerChatNativeStatus *) noexcept;
void vulformer_chat_native_request_log_stall(VulformerChatNativeRequest *,
                                            std::uint64_t elapsed_ms) noexcept;
std::int32_t vulformer_chat_native_request_effective_sampling(
    VulformerChatNativeRequest *, vulformer_sampling_params *,
    VulformerChatNativeStatus *) noexcept;
std::int32_t vulformer_chat_native_request_next_event(
    VulformerChatNativeRequest *, std::uint64_t, VulformerChatNativeEvent *,
    VulformerChatNativeStatus *) noexcept;
std::int32_t
vulformer_chat_native_request_take_result(VulformerChatNativeRequest *,
                                          VulformerChatNativeResult *,
                                          VulformerChatNativeStatus *) noexcept;
std::int32_t
vulformer_chat_native_request_release(VulformerChatNativeRequest *,
                                      VulformerChatNativeStatus *) noexcept;
std::int32_t vulformer_chat_native_request_cancel_drain_release(
    VulformerChatNativeRequest *, VulformerChatNativeStatus *) noexcept;
}
