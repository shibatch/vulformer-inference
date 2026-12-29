#include "core/diagnostic_record.hpp"
#include "native_chat_presentation.hpp"
#include "web_chat_native_adapter.hpp"
#include "../experiment_options.hpp"
#include "../selected_model_placement.hpp"
#include "../web_search_profile.hpp"
#include "core/native_status.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "native_model_service_internal.hpp"
#include <vulformer/output_constraint.hpp>
#include <nlohmann/json.hpp>

#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/placement/local_fixed_weight_assignment.hpp"
#include "place.hpp"
#include "vulkan_runtime.hpp"
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

class ChatTopLogitsOutput {
public:
  explicit ChatTopLogitsOutput(const std::string &path) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                          0600);
    if (fd < 0)
      throw std::system_error(errno, std::generic_category(),
                              "cannot create --top-logits-output file " + path);
    file_.reset(::fdopen(fd, "w"));
    if (!file_) {
      const int failure = errno;
      ::close(fd);
      throw std::system_error(failure, std::generic_category(),
                              "cannot open --top-logits-output stream " + path);
    }
  }

  void write(std::string_view request, std::string_view native_request,
             const vulformer::ChatTokenLogits &row) noexcept {
    if (failed_.test(std::memory_order_relaxed))
      return;
    try {
      using Json = nlohmann::json;
      auto candidates = Json::array();
      for (std::size_t index = 0; index < row.count; ++index) {
        const auto &candidate = row.candidates[index];
        candidates.push_back({{"token_id", candidate.token},
                              {"logit", candidate.score}});
      }
      const Json record{{"request_id", request.empty() ? native_request : request},
                        {"native_request_id", native_request},
                        {"generation_step", row.step},
                        {"logit_position", row.position},
                        {"selected_token_id", row.selected},
                        {"nonfinite_count", row.nonfinite_count},
                        {"top3", std::move(candidates)}};
      auto line = record.dump();
      line.push_back('\n');
      const std::lock_guard lock(mutex_);
      if (failed_.test(std::memory_order_relaxed))
        return;
      if (std::fwrite(line.data(), 1, line.size(), file_.get()) == line.size() &&
          std::fflush(file_.get()) == 0)
        return;
      if (failed_.test_and_set(std::memory_order_relaxed))
        return;
    } catch (...) {
      // Diagnostic serialization must not change an admitted response.
      if (failed_.test_and_set(std::memory_order_relaxed))
        return;
    }
    vulformer::emit_diagnostic_record(
        "CHAT_TOP_LOGITS severity=warning reason=output_write_failed\n");
  }

private:
  struct FileCloser {
    void operator()(std::FILE *file) const noexcept { std::fclose(file); }
  };
  std::unique_ptr<std::FILE, FileCloser> file_;
  std::mutex mutex_;
  std::atomic_flag failed_ = ATOMIC_FLAG_INIT;
};

namespace {

constexpr std::uint32_t kNativeAdapterVersion = 1;
constexpr std::size_t kMetadataCapacity = 1024;
constexpr std::size_t kRequestIdCapacity = 256;

using NativeStatus = VulformerChatNativeStatus;
using NativeConfig = VulformerChatNativeConfig;
using NativeInfo = VulformerChatNativeInfo;
using NativeMessage = VulformerChatNativeMessage;
using NativeEvent = VulformerChatNativeEvent;
using NativeResult = VulformerChatNativeResult;
using Server = VulformerChatNativeServer;
using Request = VulformerChatNativeRequest;

// Runs only at the existing slow-progress/drain reporting cadence. State is
// captured by its native/coordinator owner, not reconstructed by the adapter.
void log_request_execution_state(const Request &owner, const char *kind) noexcept {
  try {
    const auto detail = vulformer::native_model_service_request_diagnostics(owner.request);
    vulformer::emit_diagnostic_record(std::string(kind) + " " + detail + "\n");
  } catch (...) {
    vulformer::emit_diagnostic_printf("%s unavailable\n", kind);
  }
}

template <class Terminal>
void mark_exhausted_gpu_only_pool(Terminal &terminal,
                                  std::uint64_t physical_total_tokens) {
  if (!physical_total_tokens ||
      terminal.terminal_state != VULFORMER_REQUEST_SUCCEEDED ||
      terminal.finish_reason != VULFORMER_FINISH_LENGTH ||
      terminal.total_tokens < physical_total_tokens)
    return;
  terminal.terminal_state = VULFORMER_REQUEST_FAILED;
  terminal.finish_reason = VULFORMER_FINISH_ERROR;
  terminal.terminal_status = vulformer::make_native_status(
      VULFORMER_STATUS_CAPACITY_EXCEEDED,
      "GPU-only KV physical pool capacity was exhausted");
}

std::int32_t publish_status(NativeStatus *output,
                            NativeStatus status) noexcept {
  if (!output)
    return VULFORMER_STATUS_INVALID_ARGUMENT;
  *output = status;
  return status.code;
}

template <std::size_t Extent>
bool copy_view(vulformer_string_view source, char (&destination)[Extent],
               std::size_t &size) noexcept {
  static_assert(Extent > 0);
  constexpr std::size_t capacity = Extent - 1;
  if ((source.size != 0 && source.data == nullptr) || source.size > capacity)
    return false;
  if (source.size)
    std::memcpy(destination, source.data, source.size);
  destination[source.size] = '\0';
  size = source.size;
  return true;
}

// Copy borrowed native text before the event or result handle is released.
bool copy_text(vulformer_string_view source, std::string &destination) {
  if (source.size != 0 && source.data == nullptr)
    return false;
  if (source.size == 0)
    destination.clear();
  else
    destination.assign(source.data, source.size);
  return true;
}

vulformer_string_view view(const char *data, std::size_t size) noexcept {
  return {data, size};
}

void close_server(Server &server) noexcept {
  if (server.service) {
    const auto closed = vulformer_service_close(server.service);
    if (closed.code == VULFORMER_STATUS_OK)
      (void)vulformer_service_free(server.service);
    server.service = nullptr;
  }
  if (server.model) {
    vulformer_model_free(server.model);
    server.model = nullptr;
  }
#ifdef VULFORMER_ENABLE_VULKAN
  server.capped_peer_runtimes.clear();
  server.capped_runtime.reset();
#endif
}

void free_event(vulformer_event *event) noexcept {
  if (event)
    vulformer_event_free(event);
}

void free_result(vulformer_result *result) noexcept {
  if (result)
    vulformer_result_free(result);
}

} // namespace

#if defined(_WIN32)
#define VULFORMER_CHAT_NATIVE_EXPORT __declspec(dllexport)
#else
#define VULFORMER_CHAT_NATIVE_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

VULFORMER_CHAT_NATIVE_EXPORT std::uint32_t
vulformer_chat_native_version() noexcept {
  return kNativeAdapterVersion;
}

VULFORMER_CHAT_NATIVE_EXPORT Server *
vulformer_chat_native_server_create(const NativeConfig *config,
                                    NativeStatus *out_status) noexcept {
  if (!out_status)
    return nullptr;
  *out_status =
      vulformer::make_native_status(VULFORMER_STATUS_INVALID_ARGUMENT,
                                    "native CHAT configuration is invalid");
  if (!config || config->version != kNativeAdapterVersion ||
      !config->model_path || config->model_path_size == 0 ||
      ((config->device_id == nullptr) != (config->device_id_size == 0)) ||
      ((config->cpu_placements == nullptr) !=
       (config->cpu_placement_count == 0)) ||
      ((config->gpu_placements == nullptr) !=
       (config->gpu_placement_count == 0)) ||
      ((config->gpu_devices == nullptr) != (config->gpu_device_count == 0)) ||
      ((config->gpu_memory_limits == nullptr) !=
       (config->gpu_memory_limit_count == 0)) ||
      (config->gpu_device_count && config->backend == 1) ||
      config->backend > 2 ||
      (config->backend == 1 &&
       (config->gpu_memory_limit_bytes || config->gpu_memory_limit_count)) ||
      config->worker_count == 0 || config->request_capacity == 0 ||
      config->request_capacity >
          std::numeric_limits<std::uint64_t>::max() - 32 ||
      config->message_capacity == 0 || config->physical_rows == 0 ||
      (config->kv_placement != VULFORMER_KV_PLACEMENT_CPU &&
       config->kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY &&
       config->kv_placement != VULFORMER_KV_PLACEMENT_ADAPTIVE &&
       config->kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED &&
       config->kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD) ||
      (config->cpu_placement_count && config->backend == 1) ||
      (config->gpu_placement_count && config->backend == 1) ||
      (config->computation_mode != VULFORMER_COMPUTATION_MODE_PERFORMANCE &&
       config->computation_mode != VULFORMER_COMPUTATION_MODE_CORRECTNESS) ||
      (config->cpu_gemm_input != VULFORMER_CPU_GEMM_INPUT_AUTO &&
       config->cpu_gemm_input != VULFORMER_CPU_GEMM_INPUT_FLOATING) ||
      (config->kv_storage_mode != VULFORMER_KV_STORAGE_AUTO &&
       config->kv_storage_mode != VULFORMER_KV_STORAGE_F32 &&
       config->kv_storage_mode != VULFORMER_KV_STORAGE_Q8_32_F32 &&
       config->kv_storage_mode != VULFORMER_KV_STORAGE_Q10_32_F32 &&
       config->kv_storage_mode != VULFORMER_KV_STORAGE_Q4_16_F16) ||
      (config->thinking_mode != VULFORMER_CHAT_THINKING_ENABLED &&
       config->thinking_mode != VULFORMER_CHAT_THINKING_DISABLED))
    return nullptr;

  try {
    auto owner = std::make_unique<Server>(config->thinking_mode);
    if (!config->top_logits_path.empty())
      owner->top_logits_output = std::make_shared<ChatTopLogitsOutput>(
          std::string(config->top_logits_path));
    vulformer_model_load_options load{};
    load.struct_size = sizeof(load);
    vulformer_model_load_options_init(&load);
    load.image_projector_path = view(config->image_projector_path.data(),
                                    config->image_projector_path.size());
    load.mtp_assistant_path = view(config->mtp_assistant_path.data(),
                                   config->mtp_assistant_path.size());
    load.mtp_draft_tokens = config->mtp_draft_tokens;
    load.mtp_device_id = view(config->mtp_device.data(), config->mtp_device.size());
    std::optional<vulformer::application::SelectedModelPlacement> selection;
    static constexpr char kCpu[] = "cpu";
    static constexpr char kVulkanDefault[] = "dvulkan:0";
    // AUTO prefers a usable discrete Vulkan device from the native inventory.
    // Software/integrated devices are never selected implicitly, and an
    // explicit backend/device still takes precedence. This is one selection
    // before loading, not a failed GPU load followed by a CPU retry.
    std::string automatic_primary(kCpu);
#ifdef VULFORMER_ENABLE_VULKAN
    if (config->backend == 0 && !config->device_id) {
      std::size_t count = 0;
      const auto inventory_status = vulformer_device_count(&count);
      if (inventory_status.code != VULFORMER_STATUS_OK) {
        *out_status = inventory_status;
        return nullptr;
      }
      std::vector<std::string> available_vulkan;
      for (std::size_t index = 0; index < count; ++index) {
        vulformer_device_info info{};
        info.struct_size = sizeof(info);
        info.api_version = VULFORMER_API_VERSION;
        const auto queried = vulformer_device_get_info(index, &info);
        if (queried.code != VULFORMER_STATUS_OK) {
          *out_status = queried;
          return nullptr;
        }
        if (info.kind == VULFORMER_DEVICE_VULKAN)
          available_vulkan.emplace_back(info.device_id.data,
                                        info.device_id.size);
      }
      if (!available_vulkan.empty()) {
        std::size_t discrete = 0;
        for (const auto &device :
             vulformer::discover_vulkan_physical_devices()) {
          if (device.device_class !=
              vulformer::VulkanPhysicalDeviceClass::Discrete)
            continue;
          const auto canonical =
              "vulkan:" + std::to_string(device.physical_device_index);
          if (std::find(available_vulkan.begin(), available_vulkan.end(),
                        canonical) != available_vulkan.end()) {
            automatic_primary = "dvulkan:" + std::to_string(discrete);
            break;
          }
          ++discrete;
        }
      }
    }
#endif
    if (config->backend != 0 || config->device_id ||
        config->cpu_placement_count || config->gpu_placement_count ||
        config->gpu_device_count || config->gpu_memory_limit_bytes ||
        config->gpu_memory_limit_count || config->maximum_vram_mib ||
        !config->device_vram_limits.empty() || !config->layer_placement_limits.empty() ||
        automatic_primary != kCpu) {
      const std::string_view primary =
          config->device_id
              ? std::string_view(config->device_id, config->device_id_size)
          : config->backend == 1 ? std::string_view(kCpu)
          : config->backend == 0 && automatic_primary != kCpu
              ? std::string_view(automatic_primary)
              : std::string_view(kVulkanDefault);
      selection.emplace(
          primary, config->gpu_memory_limit_bytes,
          std::span(config->cpu_placements, config->cpu_placement_count),
          std::span(config->gpu_placements, config->gpu_placement_count),
          std::span(config->gpu_devices, config->gpu_device_count),
          config->auto_balance_selected_gpus,
          std::span(config->gpu_memory_limits, config->gpu_memory_limit_count));
      selection->apply(load);
    }
    auto status =
        vulformer_model_load(view(config->model_path, config->model_path_size),
                             &load, &owner->model);
    if (status.code != VULFORMER_STATUS_OK) {
      *out_status = status;
      return nullptr;
    }

    vulformer_model_info model_info{};
    model_info.struct_size = sizeof(model_info);
    model_info.api_version = VULFORMER_API_VERSION;
    status = vulformer_model_get_info(owner->model, &model_info);
    if (status.code != VULFORMER_STATUS_OK) {
      *out_status = status;
      close_server(*owner);
      return nullptr;
    }
    if (config->maximum_new_tokens && config->maximum_total_tokens) {
      *out_status = vulformer::make_native_status(
          VULFORMER_STATUS_INVALID_ARGUMENT,
          "maximum new tokens and maximum total tokens are mutually exclusive");
      close_server(*owner);
      return nullptr;
    }
    const bool default_token_budget =
        !config->maximum_new_tokens && !config->maximum_total_tokens;
    owner->maximum_new_tokens = config->maximum_new_tokens;
    owner->maximum_total_tokens = config->maximum_total_tokens;
    if (!owner->maximum_new_tokens && !owner->maximum_total_tokens)
      owner->maximum_total_tokens = model_info.context_limit;
    if (owner->maximum_new_tokens > model_info.context_limit) {
      *out_status = vulformer::make_native_status(
          VULFORMER_STATUS_CAPACITY_EXCEEDED,
          "maximum new token count exceeds the model context");
      close_server(*owner);
      return nullptr;
    }
    if (owner->maximum_total_tokens > model_info.context_limit) {
      *out_status = vulformer::make_native_status(
          VULFORMER_STATUS_CAPACITY_EXCEEDED,
          "maximum total token budget exceeds the model context");
      close_server(*owner);
      return nullptr;
    }

    vulformer_model_load_options effective_load{};
    effective_load.struct_size = sizeof(effective_load);
    effective_load.api_version = VULFORMER_API_VERSION;
    status = vulformer_model_get_effective_load_options(owner->model,
                                                        &effective_load);
    if (status.code != VULFORMER_STATUS_OK) {
      *out_status = status;
      close_server(*owner);
      return nullptr;
    }
    const std::string_view selected_device =
        effective_load.device_count && effective_load.devices
            ? std::string_view(effective_load.devices[0].device_id.data,
                               effective_load.devices[0].device_id.size)
            : std::string_view{};
    const bool selected_vulkan_device = selected_device.starts_with("vulkan:");
    const bool selected_supported_device =
        selected_device == std::string_view(kCpu, sizeof(kCpu) - 1) ||
        selected_vulkan_device;
    const bool selected_required_device =
        config->backend == 0 ? selected_supported_device
        : config->backend == 1
            ? selected_device == std::string_view(kCpu, sizeof(kCpu) - 1)
            : selected_vulkan_device;
    if (effective_load.device_count !=
            (selection ? selection->devices().size() : 1U) ||
        !effective_load.devices || !selected_required_device ||
        ((config->cpu_placement_count || config->gpu_placement_count ||
          config->gpu_device_count || config->gpu_memory_limit_bytes ||
          config->gpu_memory_limit_count) &&
         !selected_vulkan_device)) {
      *out_status = vulformer::make_native_status(
          VULFORMER_STATUS_BACKEND_UNAVAILABLE,
          "the required execution backend was not selected");
      close_server(*owner);
      return nullptr;
    }
    if ((config->gpu_memory_limit_bytes &&
         effective_load.devices[0].memory_limit_bytes !=
             config->gpu_memory_limit_bytes) ||
        effective_load.placement_rule_count != load.placement_rule_count ||
        effective_load.auto_balance_selected_gpus !=
            load.auto_balance_selected_gpus ||
        (load.placement_rule_count && !effective_load.placement_rules)) {
      *out_status =
          vulformer::make_native_status(VULFORMER_STATUS_BACKEND_UNAVAILABLE,
                                        "model load changed CPU/GPU placement");
      close_server(*owner);
      return nullptr;
    }
    if (selection) {
      for (std::size_t index = 0; index < selection->devices().size();
           ++index) {
        const auto requested = selection->devices()[index].memory_limit_bytes;
        if (requested &&
            effective_load.devices[index].memory_limit_bytes != requested) {
          *out_status = vulformer::make_native_status(
              VULFORMER_STATUS_BACKEND_UNAVAILABLE,
              "model load changed a selected GPU memory budget");
          close_server(*owner);
          return nullptr;
        }
      }
    }
    for (std::size_t index = 0; index < load.placement_rule_count; ++index) {
      const auto &expected = load.placement_rules[index];
      const auto &actual = effective_load.placement_rules[index];
      if (actual.target_kind != expected.target_kind ||
          actual.layer_begin != expected.layer_begin ||
          actual.layer_end != expected.layer_end ||
          actual.expert_begin != expected.expert_begin ||
          actual.expert_end != expected.expert_end ||
          actual.device_selection_index != expected.device_selection_index) {
        *out_status = vulformer::make_native_status(
            VULFORMER_STATUS_BACKEND_UNAVAILABLE,
            "model load changed a placement rule");
        close_server(*owner);
        return nullptr;
      }
    }
    for (std::size_t index = config->cpu_placement_count ? 2U : 1U;
         index < (selection ? selection->devices().size() : 0U); ++index) {
      const auto selected_peer =
          std::string_view(effective_load.devices[index].device_id.data,
                           effective_load.devices[index].device_id.size);
      if (!selected_peer.starts_with("vulkan:")) {
        *out_status =
            vulformer::make_native_status(VULFORMER_STATUS_BACKEND_UNAVAILABLE,
                                          "model load changed a selected GPU");
        close_server(*owner);
        return nullptr;
      }
    }

#ifdef VULFORMER_ENABLE_VULKAN
    const auto selected_index = [](std::string_view id) {
      int index = -1;
      if (!id.starts_with("vulkan:"))
        return index;
      const auto first = id.data() + sizeof("vulkan:") - 1;
      const auto parsed = std::from_chars(first, id.data() + id.size(), index);
      if (parsed.ec != std::errc{} || parsed.ptr != id.data() + id.size() || index < 0)
        return -1;
      return index;
    };
    const auto selected_vulkan_index = selected_index(selected_device);
    std::vector<std::optional<std::int64_t>> device_vram_limits(effective_load.device_count);
    std::vector<vulformer::LocalGpuPlacementBudget> layer_placement_limits;
    if (!config->device_vram_limits.empty() || !config->layer_placement_limits.empty()) {
      if (!config->layer_placement_limits.empty() && !effective_load.auto_balance_selected_gpus)
        throw std::invalid_argument("--layer-placement-vram-mib requires automatic placement across GPUs");
      const auto physical_devices = vulformer::discover_vulkan_physical_devices();
      const auto resolve = [&](std::string_view selector) {
        const auto physical = vulformer::resolve_vulkan_device_selector(physical_devices, selector);
        if (physical) {
          for (std::size_t device = 0; device < effective_load.device_count; ++device) {
            const auto id = effective_load.devices[device].device_id;
            const auto index = selected_index({id.data, id.size});
            if (index >= 0 && static_cast<std::size_t>(index) == *physical)
              return std::pair{device, *physical};
          }
        }
        throw std::invalid_argument("GPU budget override does not name a selected device");
      };
      for (const auto &limit : config->device_vram_limits) {
        const auto [device, physical] = resolve(limit.device_id);
        if (!limit.mib || device_vram_limits[device])
          throw std::invalid_argument("--max-vram-mib GPU override is zero or duplicated");
        device_vram_limits[device] = limit.mib;
      }
      for (const auto &limit : config->layer_placement_limits) {
        const auto [device, physical] = resolve(limit.device_id);
        if (!limit.bytes || std::ranges::find(layer_placement_limits, physical,
                &vulformer::LocalGpuPlacementBudget::physical_device_index) !=
                layer_placement_limits.end())
          throw std::invalid_argument("--layer-placement-vram-mib GPU override is zero or duplicated");
        layer_placement_limits.push_back({physical, limit.bytes});
      }
    }
#endif

    if (config->maximum_vram_mib || !config->device_vram_limits.empty()) {
      if (!selected_vulkan_device) {
        *out_status = vulformer::make_native_status(
            VULFORMER_STATUS_INVALID_ARGUMENT,
            "--max-vram-mib requires a Vulkan device");
        close_server(*owner);
        return nullptr;
      }
    }
#ifdef VULFORMER_ENABLE_VULKAN
    if (selected_vulkan_device &&
        (config->maximum_vram_mib || config->use_default_vram_ceiling ||
         !config->device_vram_limits.empty())) {
      if (selected_vulkan_index < 0) {
        *out_status = vulformer::make_native_status(
            VULFORMER_STATUS_INVALID_ARGUMENT,
            "invalid Vulkan device or VRAM limit");
        close_server(*owner);
        return nullptr;
      }
      try {
        owner->effective_maximum_vram_mib =
            device_vram_limits.front().value_or(config->maximum_vram_mib);
        for (std::size_t device = 0; device < effective_load.device_count;
             ++device) {
          const auto id =
              std::string_view(effective_load.devices[device].device_id.data,
                               effective_load.devices[device].device_id.size);
          if (!id.starts_with("vulkan:"))
            continue;
          const auto index = selected_index(id);
          if (index < 0)
            throw std::invalid_argument("invalid selected Vulkan device");
          const auto ceiling = device_vram_limits[device].value_or(config->maximum_vram_mib);
          if (!ceiling && !config->use_default_vram_ceiling)
            continue;
          auto runtime = vulformer::get_vulkan_runtime_for_place(
              vulformer::Place::local_gpu(index));
          if (ceiling)
            runtime->set_selected_device_local_heap_ceiling_mib(ceiling);
          else
            runtime->defer_default_selected_heap_submission_headroom();
          if (!device)
            owner->capped_runtime = std::move(runtime);
          else
            owner->capped_peer_runtimes.push_back(std::move(runtime));
        }
      } catch (const std::invalid_argument &error) {
        *out_status = vulformer::make_native_status(
            VULFORMER_STATUS_CAPACITY_EXCEEDED, error.what());
        close_server(*owner);
        return nullptr;
      }
    }
#endif

    const bool generation = config->task_kind == VULFORMER_TASK_TEXT_GENERATION;
    owner->task_kind = config->task_kind;
    if (!generation && config->search_enabled) {
      *out_status = vulformer::make_native_status(
          VULFORMER_STATUS_INVALID_ARGUMENT,
          "Web search requires the generation task");
      close_server(*owner);
      return nullptr;
    }
    std::optional<vulformer::output_constraint_registry> constraints;
    if (generation) {
      constraints.emplace();
      constraints->register_json_schema();
    }
    vulformer_service_params params{};
    params.struct_size = sizeof(params);
    vulformer_service_params_init(&params);
    namespace profile = vulformer::application::search_profile;
    const vulformer_service_tool_definition search_tool{
        sizeof(vulformer_service_tool_definition), VULFORMER_API_VERSION,
        view(profile::name.data(), profile::name.size()),
        view(profile::description.data(), profile::description.size()),
        {reinterpret_cast<const std::uint8_t *>(profile::parameters.data()), profile::parameters.size()}};
    if (config->search_enabled) {
      params.chat_tools = &search_tool;
      params.chat_tool_count = 1;
      params.tool_profile = VULFORMER_TOOL_PROFILE_GEMMA4_NATIVE;
    }
    if (constraints)
      params.output_constraint_registry = constraints->get();
    params.worker_count = config->worker_count;
    params.active_request_capacity = config->request_capacity;
    params.pending_admission_capacity = config->request_capacity;
    // The first slot is only the bootstrap allocation. Size shared physical
    // rows for a full decode cohort before any request-specific growth.
    params.physical_batch_member_limit = generation ? config->physical_rows
                                                    : config->request_capacity;
    params.ready_work_capacity = params.physical_batch_member_limit;
    params.retained_result_capacity = generation ? 0 : config->request_capacity;
    if (generation)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_DYNAMIC_EXECUTION_SLOTS;
    params.physical_batch_token_limit = config->physical_rows;
    if (generation) {
      params.physical_prefill_minimum_rows = config->prefill_min_rows;
      params.physical_prefill_maximum_rows = config->prefill_max_rows;
    }
    params.maximum_message_count = generation ? config->message_capacity : 0;
    params.maximum_input_bytes = 8388608;
    params.maximum_prompt_tokens = model_info.context_limit;
    params.maximum_completion_tokens =
        generation ? model_info.context_limit : 0;
    params.stream_event_capacity_per_request = 8;
    params.computation_mode = config->computation_mode;
    params.cpu_gemm_input = config->cpu_gemm_input;
    params.kv_storage_mode = config->kv_storage_mode;
    // Adaptive Web placement uses the selected device's available domains.
    // CPU has only CPU KV. Explicit GPU-only remains a hard service
    // requirement.
    params.kv_placement =
        !selected_vulkan_device &&
                config->kv_placement == VULFORMER_KV_PLACEMENT_ADAPTIVE
            ? VULFORMER_KV_PLACEMENT_CPU
            : config->kv_placement;
    params.kv_decode_headroom_tokens = config->kv_decode_headroom_tokens;
    if (selected_vulkan_device)
      params.gpu_admission_extra_tokens = config->gpu_admission_extra_tokens;
    params.kv_gpu_pool_tokens = config->kv_gpu_pool_tokens;
    params.split_kv_experiment = config->split_kv_experiment;
    params.maximum_prefill_requests = config->maximum_prefill_requests;
    params.gpu_placement_forecast_requests = config->gpu_placement_forecast_requests;
    params.execution_slot_idle_seconds = config->execution_slot_idle_seconds;
    params.kv_command_capacity_granularity_pages =
        config->kv_command_capacity_granularity_pages;
    params.kv_fixed_cpu_layer_prefix = config->kv_fixed_cpu_layer_prefix;
    params.kv_fixed_cpu_layer_begin = config->kv_fixed_cpu_layer_begin;
    params.kv_fixed_cpu_layer_end = config->kv_fixed_cpu_layer_end;
    if (config->cpu_prefix_cache)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_CPU_KV_PREFIX;
    if (config->vulkan_prefix_copy)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_VULKAN_KV_PREFIX_COPY;
    if (config->full_drain_repair)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_KV_REPAIR_FULL_DRAIN;
    if (!config->kv_relocation)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_DISABLE_KV_RELOCATION;
    if (!config->anv_copy_workaround)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_DISABLE_ANV_KV_COPY_WORKAROUND;
    params.gemm_command_cache_entries = config->gemm_command_cache_entries;
    params.vulkan_gemm_tuning_budget_ms = config->gemm_tuning_budget_ms;
    params.vulkan_startup_cache_directory = config->startup_cache_directory;
    params.vulkan_host_arena_bytes = config->host_arena_bytes;
    params.vulkan_kv_defrag_scratch_bytes = config->kv_defrag_scratch_bytes;
    params.relocation_plan = config->relocation_plan;
    params.relocation_amplification = config->relocation_amplification;
    params.mtp_attention_rows = config->mtp_attention_rows;
    params.attention_command_cache_entries = config->attention_command_cache_entries;
    params.prefill_experiment = config->prefill_experiment;
    if (!config->wavefront_ahead_inputs)
      params.experimental_features |=
          VULFORMER_EXPERIMENTAL_DISABLE_WAVEFRONT_AHEAD_INPUT;
    if (config->serial_tiled_prefill_input_conversion)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_SERIAL_TILED_PREFILL_INPUT_CONVERSION;
    if (config->serial_prefill_input_conversion)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_SERIAL_PREFILL_INPUT_CONVERSION;
    if (config->extra_prefill_cohort_budget)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_PREFILL_EXTRA_COHORT_BUDGET;
    if (!config->separate_cpu_kv_cohorts)
      params.experimental_features &= ~static_cast<vulformer_experimental_features>(
          VULFORMER_EXPERIMENTAL_SEPARATE_CPU_KV_COHORTS);
    if (config->spread_decode_only_cohorts)
      params.experimental_features |=
          VULFORMER_EXPERIMENTAL_SPREAD_DECODE_ONLY_COHORTS;
    if (config->defer_new_starts_with_cpu_kv)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_DEFER_NEW_STARTS_WITH_CPU_KV;
    if (config->wait_for_gpu_kv_admission &&
        params.kv_placement == VULFORMER_KV_PLACEMENT_ADAPTIVE)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_WAIT_FOR_GPU_KV_ADMISSION;

    if (config->gpip_experiment.core_banks == 2)
      params.experimental_features |= VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS;
    if (config->gpip_experiment.multi_member_layer_composition)
      params.experimental_features |=
          VULFORMER_EXPERIMENTAL_GPIP_LAYER_COMPOSITION;
    if (config->gpip_prefill_overlap)
      params.experimental_features |=
          VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP;
    const auto selected_gpu_count = std::count_if(
        effective_load.devices,
        effective_load.devices + effective_load.device_count,
        [](const auto &device) {
          return std::string_view(device.device_id.data, device.device_id.size)
              .starts_with("vulkan:");
        });
    if (vulformer::application::default_gpip_eligible(
            selected_gpu_count, config->pipeline_experiment_explicit, params))
      vulformer::application::apply_default_gpip(params);
    params.idle_gpu_kv_eviction =
        generation && config->kv_relocation && !config->vulkan_prefix_copy &&
        (params.kv_placement == VULFORMER_KV_PLACEMENT_GPU_ONLY ||
                       params.kv_placement == VULFORMER_KV_PLACEMENT_ADAPTIVE);
    const auto history_budget =
        vulformer::web_chat::plan_retained_history_budget(
            model_info.context_limit, config->request_capacity);
    if (!history_budget) {
      *out_status = vulformer::make_native_status(
          VULFORMER_STATUS_CAPACITY_EXCEEDED,
          "Responses history budget is not representable");
      close_server(*owner);
      return nullptr;
    }
    params.retained_continuation_capacity =
        generation ? history_budget->entries : 0;
    params.retained_history_token_capacity =
        generation ? history_budget->token_slots : 0;
    if (generation && config->sampling_defaults.struct_size)
      params.sampling_defaults = config->sampling_defaults;
    {
#ifdef VULFORMER_ENABLE_VULKAN
      const vulformer::ScopedLocalGpuPlacementBudgets placement(layer_placement_limits);
#endif
      status = vulformer_service_create_for_task(owner->model, config->task_kind,
                                                 &params, &owner->service);
    }
    if (status.code != VULFORMER_STATUS_OK) {
      *out_status = status;
      close_server(*owner);
      return nullptr;
    }
    if (default_token_budget &&
        params.kv_placement == VULFORMER_KV_PLACEMENT_GPU_ONLY) {
      vulformer_service_info info{};
      info.struct_size = sizeof(info);
      info.api_version = VULFORMER_API_VERSION;
      status = vulformer_service_get_info(owner->service, &info);
      if (status.code != VULFORMER_STATUS_OK) {
        *out_status = status;
        close_server(*owner);
        return nullptr;
      }
      if (info.gpu_only_default_total_tokens)
        if (info.gpu_only_default_total_tokens < owner->maximum_total_tokens)
          owner->gpu_only_physical_total_tokens =
              info.gpu_only_default_total_tokens;
    }
#ifdef VULFORMER_ENABLE_VULKAN
    if (owner->capped_runtime && config->use_default_vram_ceiling &&
        !owner->effective_maximum_vram_mib)
      owner->effective_maximum_vram_mib = -static_cast<std::int64_t>(
          owner->capped_runtime->selected_heap_submission_headroom_mib());
#endif

    std::size_t model_count = 0;
    vulformer_service_params effective{};
    effective.struct_size = sizeof(effective);
    effective.api_version = VULFORMER_API_VERSION;
    vulformer_service_info service_info{};
    service_info.struct_size = sizeof(service_info);
    service_info.api_version = VULFORMER_API_VERSION;
    status = vulformer_service_model_count(owner->service, &model_count);
    if (status.code == VULFORMER_STATUS_OK)
      status = vulformer_service_model_info(owner->service, 0, &model_info);
    if (status.code == VULFORMER_STATUS_OK)
      status =
          vulformer_service_get_effective_params(owner->service, &effective);
    if (status.code == VULFORMER_STATUS_OK)
      status = vulformer_service_get_info(owner->service, &service_info);
    if (status.code != VULFORMER_STATUS_OK) {
      *out_status = status;
      close_server(*owner);
      return nullptr;
    }
    owner->info.version = kNativeAdapterVersion;
    owner->info.maximum_message_count = effective.maximum_message_count;
    owner->info.maximum_input_bytes = effective.maximum_input_bytes;
    owner->info.image_input = effective_load.image_projector_path.size != 0;
    if (model_count != 1 ||
        effective.computation_mode != config->computation_mode ||
        effective.cpu_gemm_input != config->cpu_gemm_input ||
        (config->kv_storage_mode != VULFORMER_KV_STORAGE_AUTO &&
         effective.kv_storage_mode != config->kv_storage_mode) ||
        effective.kv_placement != params.kv_placement ||
        (generation &&
         (!vulformer_has_capability(VULFORMER_CAPABILITY_CHAT_TEMPLATE) ||
          !model_info.has_chat_template ||
          effective.maximum_message_count == 0)) ||
        !model_info.loaded || !model_info.ready ||
        service_info.lifecycle != VULFORMER_SERVICE_RUNNING ||
        !service_info.admission_enabled || !service_info.ready ||
        !copy_view(model_info.model_key, owner->info.model_key,
                   owner->info.model_key_size) ||
        !copy_view(model_info.display_name, owner->info.display_name,
                   owner->info.display_name_size) ||
        owner->info.model_key_size == 0 || owner->info.display_name_size == 0) {
      *out_status = vulformer::make_native_status(
          VULFORMER_STATUS_NOT_READY,
          "the configured model service is not ready for the selected task");
      close_server(*owner);
      return nullptr;
    }
#ifdef VULFORMER_ENABLE_VULKAN
    if (selected_vulkan_index >= 0) {
      const bool trace = vulformer::execution_diagnostic_kv_trace_enabled();
      if (trace) {
        try {
          const auto runtime =
              owner->capped_runtime
                  ? owner->capped_runtime
                  : vulformer::get_vulkan_runtime_for_place(
                        vulformer::Place::local_gpu(selected_vulkan_index));
          const auto snapshot = runtime->allocation_trace_snapshot();
          if (snapshot.enabled) {
            vulformer::emit_diagnostic_printf(
                "VMEM publication: runtime=%llu complete=%d "
                "allocations=%llu releases=%llu live_count=%llu "
                "live=%llu\n",
                static_cast<unsigned long long>(runtime->runtime_identity()),
                snapshot.complete ? 1 : 0,
                static_cast<unsigned long long>(snapshot.allocations),
                static_cast<unsigned long long>(snapshot.releases),
                static_cast<unsigned long long>(snapshot.live_allocations),
                static_cast<unsigned long long>(snapshot.live_bytes));
            for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap)
              if (snapshot.live_by_heap[heap])
                vulformer::emit_diagnostic_printf(
                             "VMEM publication heap: runtime=%llu heap=%u "
                             "live=%llu\n",
                             static_cast<unsigned long long>(
                                 runtime->runtime_identity()),
                             heap,
                             static_cast<unsigned long long>(
                                 snapshot.live_by_heap[heap]));
          }
        } catch (...) {
          vulformer::emit_diagnostic_printf("VMEM publication: incomplete diagnostic\n");
        }
      }
    }
#endif
    *out_status = vulformer::make_native_status(VULFORMER_STATUS_OK, "");
    return owner.release();
  } catch (const std::bad_alloc &) {
    *out_status = vulformer::make_native_status(
        VULFORMER_STATUS_OUT_OF_MEMORY,
        "native CHAT server construction ran out of memory");
  } catch (const std::system_error &error) {
    *out_status = vulformer::make_native_status(VULFORMER_STATUS_IO_ERROR,
                                                error.what());
  } catch (const std::invalid_argument &error) {
    *out_status = vulformer::make_native_status(VULFORMER_STATUS_INVALID_ARGUMENT,
                                                error.what());
  } catch (...) {
    *out_status =
        vulformer::make_native_status(VULFORMER_STATUS_INTERNAL_ERROR,
                                      "native CHAT server construction failed");
  }
  return nullptr;
}

VULFORMER_CHAT_NATIVE_EXPORT std::int32_t
vulformer_chat_native_server_info(const Server *server, NativeInfo *out_info,
                                  NativeStatus *out_status) noexcept {
  if (!server || !out_info || out_info->version != kNativeAdapterVersion)
    return publish_status(
        out_status,
        vulformer::make_native_status(VULFORMER_STATUS_INVALID_ARGUMENT,
                                      "native CHAT info output is invalid"));
  *out_info = server->info;
  return publish_status(out_status,
                        vulformer::make_native_status(VULFORMER_STATUS_OK, ""));
}

VULFORMER_CHAT_NATIVE_EXPORT std::int32_t
vulformer_chat_native_server_close(Server *server,
                                   NativeStatus *out_status) noexcept {
  if (!server)
    return publish_status(out_status, vulformer::make_native_status(
                                          VULFORMER_STATUS_INVALID_ARGUMENT,
                                          "native CHAT server is null"));
  if (server->service) {
    auto status = vulformer_service_close(server->service);
    if (status.code != VULFORMER_STATUS_OK)
      return publish_status(out_status, status);
    status = vulformer_service_free(server->service);
    if (status.code != VULFORMER_STATUS_OK)
      return publish_status(out_status, status);
    server->service = nullptr;
  }
  if (server->model) {
    vulformer_model_free(server->model);
    server->model = nullptr;
  }
  delete server;
  return publish_status(out_status,
                        vulformer::make_native_status(VULFORMER_STATUS_OK, ""));
}

VULFORMER_CHAT_NATIVE_EXPORT Request *vulformer_chat_native_submit_response(
    Server *server, const NativeMessage *messages, std::size_t message_count,
    const vulformer_sampling_params *sampling,
    const vulformer_continuation *parent, std::uint32_t retain_history,
    std::uint64_t maximum_new_tokens, const char *client_request_id,
    std::uint32_t prefill_trace, std::int64_t prefill_trace_received_ns,
    NativeStatus *out_status, const vulformer_tool_output_options *tool_output,
    const vulformer_chat_tool_catalog *tool_catalog,
    const vulformer_output_constraint_selection *output_constraint,
    std::optional<vulformer_chat_thinking_mode> thinking_mode,
    bool observe_reasoning, std::uint64_t *measured_prompt_tokens) noexcept {
  if (!out_status)
    return nullptr;
  *out_status = vulformer::make_native_status(
      VULFORMER_STATUS_INVALID_ARGUMENT, "native CHAT submission is invalid");
  if (!server || !server->service || !messages || message_count == 0 ||
      (server->maximum_new_tokens == 0 && server->maximum_total_tokens == 0))
    return nullptr;
  try {
    std::vector<vulformer_service_chat_message> native_messages(message_count);
    std::vector<vulformer_service_chat_message_details> details(message_count);
    std::vector<std::vector<vulformer_service_tool_call>> calls(message_count);
    std::vector<vulformer_chat_image> images;
    bool has_details = false;
    for (std::size_t index = 0; index < message_count; ++index) {
      const auto &source = messages[index];
      auto &destination = native_messages[index];
      destination.struct_size = sizeof(destination);
      destination.api_version = VULFORMER_API_VERSION;
      destination.role = view(source.role, source.role_size);
      destination.content = view(source.content, source.content_size);
      auto &detail = details[index];
      detail.struct_size = sizeof(detail);
      detail.api_version = VULFORMER_API_VERSION;
      if (source.details) {
        has_details = true;
        const auto &message = *source.details;
        if (!message.reasoning().empty())
          detail.reasoning_content = view(message.reasoning().data(), message.reasoning().size());
        if (!message.call_id().empty())
          detail.tool_call_id = view(message.call_id().data(), message.call_id().size());
        if (!message.response_json().empty())
          detail.response_json = {reinterpret_cast<const std::uint8_t *>(message.response_json().data()), message.response_json().size()};
        for (const auto &call : message.calls())
          calls[index].push_back({sizeof(vulformer_service_tool_call), VULFORMER_API_VERSION,
              view(call.id().data(), call.id().size()), view(call.name().data(), call.name().size()),
              {reinterpret_cast<const std::uint8_t *>(call.arguments().data()), call.arguments().size()}});
        detail.tool_calls = calls[index].data();
        detail.tool_call_count = calls[index].size();
        for (const auto &image : message.images())
          images.push_back({sizeof(vulformer_chat_image), VULFORMER_API_VERSION,
                            index, image.text_byte_offset, image.width,
                            image.height, {image.rgb.data(), image.rgb.size()}});
      }
    }
    vulformer_generation_request input{};
    input.struct_size = sizeof(input);
    vulformer_generation_request_init(&input);
    input.input_kind = VULFORMER_GENERATION_INPUT_CHAT;
    input.chat_thinking_mode = thinking_mode.value_or(server->thinking_mode());
    input.output_mode = VULFORMER_GENERATION_STREAM_AND_RESULT;
    input.messages = native_messages.data();
    input.message_count = native_messages.size();
    input.images = images.empty() ? nullptr : images.data();
    input.image_count = images.size();
    input.message_details = has_details ? details.data() : nullptr;
    input.message_detail_count = has_details ? details.size() : 0;
    input.tool_output = tool_output;
    input.chat_tool_catalog = tool_catalog;
    input.output_constraint = output_constraint;
    input.retain_history = retain_history;
    input.parent_continuation = parent;
    input.prefill_trace = prefill_trace;
    input.prefill_trace_received_ns = prefill_trace_received_ns;
    if (client_request_id)
      input.client_request_id =
          view(client_request_id, std::strlen(client_request_id));
    input.sampling.max_new_tokens = server->maximum_new_tokens;
    input.sampling.max_total_tokens =
        server->gpu_only_physical_total_tokens
            ? server->gpu_only_physical_total_tokens
            : server->maximum_total_tokens;
    if (maximum_new_tokens) {
      input.sampling.max_new_tokens = maximum_new_tokens;
      input.sampling.max_total_tokens = 0;
    }
    if (sampling) {
      input.sampling.temperature = sampling->temperature;
      input.sampling.top_p = sampling->top_p;
      input.sampling.top_k = sampling->top_k;
      input.sampling.has_seed = sampling->has_seed;
      input.sampling.seed = sampling->seed;
      input.sampling.explicit_fields = sampling->explicit_fields;
    }
    if (measured_prompt_tokens) {
      *out_status = vulformer::measure_chat_prompt(server->service, &input,
                                                   *measured_prompt_tokens);
      return nullptr;
    }
    auto owner = std::make_unique<Request>();
    // Only classify a length stop against the implicit bound actually
    // supplied to native generation. An explicit output limit replaces it.
    if (!maximum_new_tokens)
      owner->gpu_only_physical_total_tokens = server->gpu_only_physical_total_tokens;
    owner->top_logits_output = server->top_logits_output;
    if (owner->top_logits_output && client_request_id)
      owner->client_request_id.assign(client_request_id);
    const auto status = vulformer::submit_chat_with_presentation(
        server->service, &input, &owner->request, observe_reasoning,
        static_cast<bool>(owner->top_logits_output));
    *out_status = status;
    if (status.code != VULFORMER_STATUS_OK || !owner->request)
      return nullptr;
    return owner.release();
  } catch (const std::bad_alloc &) {
    *out_status = vulformer::make_native_status(
        VULFORMER_STATUS_OUT_OF_MEMORY,
        "native CHAT submission ran out of memory");
  } catch (...) {
    *out_status = vulformer::make_native_status(
        VULFORMER_STATUS_INTERNAL_ERROR, "native CHAT submission failed");
  }
  return nullptr;
}

VULFORMER_CHAT_NATIVE_EXPORT Request *
vulformer_chat_native_submit_with_sampling(
    Server *server, const NativeMessage *messages, std::size_t message_count,
    const vulformer_sampling_params *sampling,
    NativeStatus *out_status) noexcept {
  return vulformer_chat_native_submit_response(server, messages, message_count,
                                               sampling, nullptr, 0, 0, nullptr,
                                               false, 0, out_status);
}

VULFORMER_CHAT_NATIVE_EXPORT Request *
vulformer_chat_native_submit(Server *server, const NativeMessage *messages,
                             std::size_t message_count,
                             NativeStatus *out_status) noexcept {
  return vulformer_chat_native_submit_with_sampling(
      server, messages, message_count, nullptr, out_status);
}

VULFORMER_CHAT_NATIVE_EXPORT std::int32_t
vulformer_chat_native_request_effective_sampling(
    Request *owner, vulformer_sampling_params *sampling,
    NativeStatus *out_status) noexcept {
  if (!owner || !owner->request || !sampling)
    return publish_status(out_status, vulformer::make_native_status(
                                          VULFORMER_STATUS_INVALID_ARGUMENT,
                                          "native sampling output is invalid"));
  return publish_status(out_status, vulformer_request_get_effective_sampling(
                                        owner->request, sampling));
}

VULFORMER_CHAT_NATIVE_EXPORT std::int32_t
vulformer_chat_native_request_cancel(Request *owner,
                                     NativeStatus *out_status) noexcept {
  if (!owner || !owner->request)
    return publish_status(out_status, vulformer::make_native_status(
                                          VULFORMER_STATUS_INVALID_ARGUMENT,
                                          "native CHAT request is null"));
  if (owner->cancellation_started.test_and_set())
    return publish_status(
        out_status, vulformer::make_native_status(VULFORMER_STATUS_OK, ""));
  return publish_status(out_status, vulformer_request_cancel(owner->request));
}

VULFORMER_CHAT_NATIVE_EXPORT void
vulformer_chat_native_request_log_stall(Request *owner,
                                       std::uint64_t elapsed_ms) noexcept {
  if (!owner || !owner->request)
    return;
  vulformer_request_info info{};
  info.struct_size = sizeof(info);
  info.api_version = VULFORMER_API_VERSION;
  const auto status = vulformer_request_get_info(owner->request, &info);
  if (status.code != VULFORMER_STATUS_OK) {
    vulformer::emit_diagnostic_printf(
            "CHAT_STALL elapsed_ms=%llu info_status=%d\n",
                 static_cast<unsigned long long>(elapsed_ms), status.code);
    return;
  }
  vulformer::emit_diagnostic_printf(
            "CHAT_STALL elapsed_ms=%llu request=%.*s state=%d "
               "cancelling=%u cleanup_blocked=%u generated=%llu\n",
               static_cast<unsigned long long>(elapsed_ms),
               static_cast<int>(info.request_id.size),
               info.request_id.data ? info.request_id.data : "",
               static_cast<int>(info.state), info.cancelling,
               info.cleanup_blocked,
               static_cast<unsigned long long>(info.generated_tokens));
  log_request_execution_state(*owner, "CHAT_STALL_DETAIL");
}

VULFORMER_CHAT_NATIVE_EXPORT std::int32_t
vulformer_chat_native_request_next_event(Request *owner,
                                         std::uint64_t timeout_ms,
                                         NativeEvent *out_event,
                                         NativeStatus *out_status) noexcept {
  if (!owner || !owner->request || !out_event ||
      out_event->version != kNativeAdapterVersion)
    return publish_status(
        out_status,
        vulformer::make_native_status(VULFORMER_STATUS_INVALID_ARGUMENT,
                                      "native CHAT event output is invalid"));
  vulformer_event *native_event = nullptr;
  const auto next =
      vulformer_request_next_event(owner->request, timeout_ms, &native_event);
  if (next.code != VULFORMER_STATUS_OK)
    return publish_status(out_status, next);
  std::unique_ptr<vulformer_event, decltype(&free_event)> event(native_event,
                                                                free_event);
  vulformer_event_info info{};
  info.struct_size = sizeof(info);
  info.api_version = VULFORMER_API_VERSION;
  const auto inspected = vulformer_event_get_info(event.get(), &info);
  if (inspected.code != VULFORMER_STATUS_OK)
    return publish_status(out_status, inspected);
  NativeEvent result{};
  result.version = kNativeAdapterVersion;
  result.kind = info.kind;
  result.sequence = info.sequence_number;
  result.completion_token_delta = info.completion_token_delta;
  result.terminal_state = info.terminal_state;
  result.finish_reason = info.finish_reason;
  result.prompt_tokens = info.usage.prompt_tokens;
  result.completion_tokens = info.usage.completion_tokens;
  result.total_tokens = info.usage.total_tokens;
  result.terminal_status = info.terminal_status;
  if (info.kind == VULFORMER_EVENT_TERMINAL)
    mark_exhausted_gpu_only_pool(result, owner->gpu_only_physical_total_tokens);
  if (info.kind == VULFORMER_EVENT_TERMINAL || info.sequence_number == 0) {
    vulformer_request_info request_info{};
    request_info.struct_size = sizeof(request_info);
    request_info.api_version = VULFORMER_API_VERSION;
    const auto request_status =
        vulformer_request_get_info(owner->request, &request_info);
    if (request_status.code != VULFORMER_STATUS_OK)
      return publish_status(out_status, request_status);
    if (!copy_view(request_info.request_id, result.request_id,
                   result.request_id_size))
      return publish_status(
          out_status,
          vulformer::make_native_status(
              VULFORMER_STATUS_BUFFER_TOO_SMALL,
              "native request identity exceeds the Web profile bound"));
  }
  try {
    if (owner->top_logits_output) {
      if (info.sequence_number == 0)
        owner->native_request_id.assign(result.request_id, result.request_id_size);
      const auto row = vulformer::chat_token_logits(event.get());
      if (row)
        owner->top_logits_output->write(
            owner->client_request_id, owner->native_request_id, *row);
    }
    if (info.output_fragments || info.tool_profile != VULFORMER_TOOL_PROFILE_NONE) {
      result.display_text.emplace();
      for (std::size_t index = 0; index < info.output_fragment_count; ++index) {
        const auto &fragment = info.output_fragments[index];
        result.fragments.push_back(
            {fragment.kind, fragment.call_index,
             fragment.id.size ? std::string(fragment.id.data, fragment.id.size)
                              : std::string(),
             fragment.name.size
                 ? std::string(fragment.name.data, fragment.name.size)
                 : std::string(),
             fragment.delta.size
                 ? std::string(fragment.delta.data, fragment.delta.size)
                 : std::string()});
        if (fragment.kind == VULFORMER_OUTPUT_FRAGMENT_TEXT && fragment.delta.size)
          result.display_text->append(fragment.delta.data, fragment.delta.size);
      }
    }
    if (!copy_text(info.text_delta, result.text))
      return publish_status(
          out_status,
          vulformer::make_native_status(VULFORMER_STATUS_INTERNAL_ERROR,
                                        "native event text view is invalid"));
  } catch (const std::bad_alloc &) {
    return publish_status(out_status,
                          vulformer::make_native_status(
                              VULFORMER_STATUS_OUT_OF_MEMORY,
                              "native event text copy ran out of memory"));
  } catch (const std::length_error &) {
    return publish_status(out_status,
                          vulformer::make_native_status(
                              VULFORMER_STATUS_CAPACITY_EXCEEDED,
                              "native event text is not representable"));
  }
  *out_event = std::move(result);
  return publish_status(out_status,
                        vulformer::make_native_status(VULFORMER_STATUS_OK, ""));
}

VULFORMER_CHAT_NATIVE_EXPORT std::int32_t
vulformer_chat_native_request_take_result(Request *owner,
                                          NativeResult *out_result,
                                          NativeStatus *out_status) noexcept {
  if (!owner || !owner->request || !out_result ||
      out_result->version != kNativeAdapterVersion)
    return publish_status(
        out_status,
        vulformer::make_native_status(VULFORMER_STATUS_INVALID_ARGUMENT,
                                      "native CHAT result output is invalid"));
  vulformer_result *native_result = nullptr;
  const auto taken =
      vulformer_request_take_result(owner->request, &native_result);
  if (taken.code != VULFORMER_STATUS_OK)
    return publish_status(out_status, taken);
  std::unique_ptr<vulformer_result, decltype(&free_result)> result_owner(
      native_result, free_result);
  vulformer_result_info info{};
  info.struct_size = sizeof(info);
  info.api_version = VULFORMER_API_VERSION;
  const auto inspected = vulformer_result_get_info(result_owner.get(), &info);
  if (inspected.code != VULFORMER_STATUS_OK)
    return publish_status(out_status, inspected);
  NativeResult result{};
  result.version = kNativeAdapterVersion;
  result.terminal_state = info.terminal_state;
  result.finish_reason = info.finish_reason;
  result.prompt_tokens = info.usage.prompt_tokens;
  result.completion_tokens = info.usage.completion_tokens;
  result.total_tokens = info.usage.total_tokens;
  result.reused_prompt_tokens = info.reused_prompt_tokens;
  result.terminal_status = info.terminal_status;
  mark_exhausted_gpu_only_pool(result, owner->gpu_only_physical_total_tokens);
  if (!copy_view(info.request_id, result.request_id, result.request_id_size))
    return publish_status(
        out_status,
        vulformer::make_native_status(
            VULFORMER_STATUS_BUFFER_TOO_SMALL,
            "native request identity exceeds the Web profile bound"));
  try {
    if (info.text_content.data) {
      if (!copy_text(info.text_content, result.content) ||
          !copy_text(info.reasoning_content, result.reasoning))
        return publish_status(out_status,
                              vulformer::make_native_status(
                                  VULFORMER_STATUS_INTERNAL_ERROR,
                                  "native structured result view is invalid"));
      for (std::size_t index = 0; index < info.tool_call_count; ++index) {
        const auto &call = info.tool_calls[index];
        result.tool_calls.emplace_back(
            std::string(call.id.data, call.id.size),
            std::string(call.name.data, call.name.size),
            std::string(reinterpret_cast<const char *>(call.arguments_json.data), call.arguments_json.size));
      }
    } else {
      if (!copy_text(info.text, result.content))
        return publish_status(out_status,
                              vulformer::make_native_status(
                                  VULFORMER_STATUS_INTERNAL_ERROR,
                                  "native result content view is invalid"));
    }
    if (!copy_text(info.text, result.text))
      return publish_status(
          out_status,
          vulformer::make_native_status(VULFORMER_STATUS_INTERNAL_ERROR,
                                        "native result text view is invalid"));
  } catch (const std::bad_alloc &) {
    return publish_status(out_status,
                          vulformer::make_native_status(
                              VULFORMER_STATUS_OUT_OF_MEMORY,
                              "native result text copy ran out of memory"));
  } catch (const std::length_error &) {
    return publish_status(out_status,
                          vulformer::make_native_status(
                              VULFORMER_STATUS_CAPACITY_EXCEEDED,
                              "native result text is not representable"));
  }
  if (info.terminal_state == VULFORMER_REQUEST_SUCCEEDED) {
    const auto continuation_status = vulformer_result_get_continuation(
        result_owner.get(), &result.continuation);
    if (continuation_status.code != VULFORMER_STATUS_OK &&
        continuation_status.code != VULFORMER_STATUS_INVALID_STATE)
      return publish_status(out_status, continuation_status);
  }
  *out_result = std::move(result);
  return publish_status(out_status,
                        vulformer::make_native_status(VULFORMER_STATUS_OK, ""));
}

VULFORMER_CHAT_NATIVE_EXPORT std::int32_t
vulformer_chat_native_request_release(Request *owner,
                                      NativeStatus *out_status) noexcept {
  if (!owner)
    return publish_status(out_status, vulformer::make_native_status(
                                          VULFORMER_STATUS_INVALID_ARGUMENT,
                                          "native CHAT request is null"));
  if (owner->request) {
    vulformer_request_free(owner->request);
    owner->request = nullptr;
  }
  delete owner;
  return publish_status(out_status,
                        vulformer::make_native_status(VULFORMER_STATUS_OK, ""));
}

VULFORMER_CHAT_NATIVE_EXPORT std::int32_t
vulformer_chat_native_request_cancel_drain_release(
    Request *owner, NativeStatus *out_status) noexcept {
  if (!owner || !owner->request)
    return publish_status(out_status, vulformer::make_native_status(
                                          VULFORMER_STATUS_INVALID_ARGUMENT,
                                          "native CHAT request is null"));
  NativeStatus first_failure{};
  (void)vulformer_chat_native_request_cancel(owner, &first_failure);
  const auto drain_started = std::chrono::steady_clock::now();
  auto next_diagnostic = drain_started + std::chrono::seconds(15);
  const auto report_slow_drain = [&](const char *stage) noexcept {
    // Basic cancel begin/end is logged by the HTTP owner at every level.
    // Optional stalled-drain snapshots share its detailed-log policy; do not
    // leak backend inventories into level0/1 or unconfigured stderr.
    if (!vulformer::execution_diagnostic_logging_enabled())
      return;
    const auto now = std::chrono::steady_clock::now();
    if (now < next_diagnostic)
      return;
    next_diagnostic = now + std::chrono::seconds(15);
    vulformer_request_info info{};
    info.struct_size = sizeof(info);
    info.api_version = VULFORMER_API_VERSION;
    const auto status = vulformer_request_get_info(owner->request, &info);
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::seconds>(now - drain_started)
            .count();
    if (status.code == VULFORMER_STATUS_OK) {
      std::fprintf(stderr,
                   "CHAT_CANCEL_DRAIN stage=%s elapsed_s=%lld request=%.*s "
                   "state=%d cancelling=%u cleanup_blocked=%u generated=%llu\n",
                   stage, static_cast<long long>(elapsed),
                   static_cast<int>(info.request_id.size),
                   info.request_id.data ? info.request_id.data : "",
                   static_cast<int>(info.state), info.cancelling,
                   info.cleanup_blocked,
                   static_cast<unsigned long long>(info.generated_tokens));
      log_request_execution_state(*owner, "CHAT_CANCEL_DRAIN_DETAIL");
    } else {
      std::fprintf(stderr,
                   "CHAT_CANCEL_DRAIN stage=%s elapsed_s=%lld info_status=%d\n",
                   stage, static_cast<long long>(elapsed), status.code);
    }
  };
  for (;;) {
    vulformer_event *event = nullptr;
    const auto next =
        vulformer_request_next_event(owner->request, 5000, &event);
    if (next.code == VULFORMER_STATUS_OK) {
      vulformer_event_free(event);
      continue;
    }
    if (next.code == VULFORMER_STATUS_TIMEOUT) {
      report_slow_drain("events");
      continue;
    }
    if (next.code != VULFORMER_STATUS_END_OF_STREAM &&
        first_failure.code == VULFORMER_STATUS_OK)
      first_failure = next;
    break;
  }
  vulformer_status_t waited{};
  do {
    waited = vulformer_request_wait(owner->request, 5000);
    if (waited.code == VULFORMER_STATUS_TIMEOUT)
      report_slow_drain("result");
  } while (waited.code == VULFORMER_STATUS_TIMEOUT);
  if (waited.code != VULFORMER_STATUS_OK &&
      first_failure.code == VULFORMER_STATUS_OK)
    first_failure = waited;
  vulformer_result *result = nullptr;
  const auto taken = vulformer_request_take_result(owner->request, &result);
  if (taken.code == VULFORMER_STATUS_OK)
    vulformer_result_free(result);
  else if (taken.code != VULFORMER_STATUS_NOT_FOUND &&
           first_failure.code == VULFORMER_STATUS_OK)
    first_failure = taken;
  vulformer_request_free(owner->request);
  owner->request = nullptr;
  delete owner;
  return publish_status(out_status, first_failure);
}

} // extern "C"
