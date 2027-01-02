#include "core/diagnostic_record.hpp"
#include <vulformer/vulformer.h>
#include <vulformer/output_constraint.hpp>

#include "core/bytes/little_endian.hpp"
#include "core/checked/checked.hpp"
#include "core/json/json_document.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/deepseek/deepseek_v2_model_package.hpp"
#include "execution/architectures/deepseek/deepseek_v3_model_package.hpp"
#include "execution/architectures/diffusion_gemma/diffusion_gemma_service.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_capacity.hpp"
#include "execution/architectures/paged_transformer/common/transformer_mla_cpu_workspace.hpp"
#include "execution/architectures/paged_transformer/gemma3/gemma3_dense_production_assets.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/gemma4_mtp_assistant.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/qwen4_mtp_request.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/gemma4_mtp_vulkan_projection.hpp"
#endif
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_execution_adapter.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_model_loader.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_vulkan_profile_adapter.hpp"
#include "execution/architectures/paged_transformer/gemma4/moe/gemma4_moe_m17_execution.hpp"
#include "execution/architectures/paged_transformer/gemma4/moe/gemma4_moe_production_assets.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_complete_model_execution.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_packed_cpu_model_package.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_production_assets.hpp"
#include "execution/architectures/paged_transformer/llama_dense/llama_dense_vulkan_profile_adapter.hpp"
#include "execution/architectures/paged_transformer/mixtral/mixtral_production_assets.hpp"
#include "execution/architectures/paged_transformer/qwen2_moe/qwen2_moe_model_package.hpp"
#include "execution/architectures/paged_transformer/smollm3/smollm3_hf_adapter.hpp"
#include "execution/architectures/paged_transformer/smollm3/smollm3_model_package.hpp"
#include "execution/architectures/paged_transformer/smollm3/smollm3_vulkan_profile_adapter.hpp"
#include "execution/architectures/vision/gemma4_unified_vision.hpp"
#include "execution/architectures/vision/gemma4_vision_transformer.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_block32_int16.hpp"
#include "execution/cpu_provider/cpu_ple_workspace.hpp"
#include "execution/cpu_provider/cpu_routed_workspace.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/facade/production_engine_backend_config.hpp"
#include "execution/facade/production_engine_facade.hpp"
#include "execution/model_instance/packed_gguf_model_package.hpp"
#include "execution/observability/paged_transformer_observation.hpp"
#include "execution/placement/local_device_inventory.hpp"
#include "execution/service_runtime/cached_token_capacity.hpp"
#include "kv/kv_layer_placement_plan.hpp"
#include "model/gguf/gguf_tokenizer.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/deepseek/deepseek_v2_vulkan_profile_adapter.hpp"
#include "execution/architectures/paged_transformer/common/local_prepared_vulkan_weight_group.hpp"
#include "execution/architectures/paged_transformer/common/local_vulkan_request_resource_group.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_recurrent_storage.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_service_allocation.hpp"
#include "execution/vulkan_provider/vulkan_model_capacity.hpp"
#include "execution/placement/fixed_weight_aligned_kv_plan.hpp"
#include "execution/placement/fixed_weight_gguf_inventory.hpp"
#include "execution/placement/fixed_weight_hf_inventory.hpp"
#include "execution/vulkan_provider/single_gpu_paged_attention.hpp"
#include "execution/vulkan_provider/vulkan_activation_storage.hpp"
#include "execution/vulkan_provider/vulkan_kv_layer_movement.hpp"
#include "execution/vulkan_provider/vulkan_kv_page_storage.hpp"
#include "vulkan_runtime.hpp"
#include "execution/vulkan_provider/vulkan_startup_cache.hpp"
#endif
#include "chat_tool_profile.hpp"
#include "native_chat_presentation.hpp"
#include "core/native_status.hpp"
#include "execution/architectures/paged_transformer/common/transformer_recurrent_state.hpp"
#include "execution/architectures/paged_transformer/qwen3_dense/qwen3_dense_production_assets.hpp"
#include "execution/architectures/paged_transformer/qwen3_moe/qwen3_moe_production_assets.hpp"
#include "execution/architectures/paged_transformer/qwen_hybrid/qwen_hybrid_model_package.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"
#include "format/safetensors/safetensors.hpp"
#include "gguf_model.hpp"
#include "io/file/file_io.hpp"
#include "model/gguf/gguf_encoding_plan.hpp"
#include "model/gguf/packed_gguf_model_package.hpp"
#include "model/hf/hf_encoding_plan.hpp"
#include "model/hf/hf_model.hpp"
#include "model/hf/hf_tokenizer.hpp"
#include "model/model_sampling_defaults.hpp"
#include "model/qwen3_relevance_profile.hpp"
#include "model_utils.hpp"
#include "native_model_service_internal.hpp"
#include "native_model_service_test_access.hpp"
#include "nlohmann/json.hpp"
#include "output_constraint_registry.hpp"
#include "output_constraint_runtime.hpp"
#include "templarity_chat_host.hpp"
#include "text/utf8/utf8.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <sys/sysinfo.h>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

struct vulformer_model {};
struct vulformer_service {};
struct vulformer_request {};
struct vulformer_result {};
struct vulformer_event {};
struct vulformer_continuation {};
struct vulformer_output_constraint_definition {};
struct vulformer_output_constraint_registry {};

namespace {

constexpr std::size_t kNativeRequestIdentityDigits =
    std::numeric_limits<std::uint64_t>::digits10 + 1;

using ModelPackage = std::variant<
    std::shared_ptr<const vulformer::Gemma4DenseModelPackage>,
    std::shared_ptr<const vulformer::LlamaDenseModelPackage>,
    std::shared_ptr<const vulformer::SmolLM3ModelPackage>,
    std::shared_ptr<const vulformer::RoutedGgufModelPackage>,
    std::shared_ptr<const vulformer::Qwen3DenseModelPackage>,
    std::shared_ptr<const vulformer::Gemma3DenseModelPackage>,
    std::shared_ptr<const vulformer::MixtralModelPackage>,
    std::shared_ptr<const vulformer::Gemma4MoeModelPackage>,
    std::shared_ptr<const vulformer::Qwen3MoeModelPackage>,
    std::shared_ptr<const vulformer::GptOssModelPackage>,
    std::shared_ptr<const vulformer::DeepSeekV2ModelPackage>,
    std::shared_ptr<const vulformer::DeepSeekV3ModelPackage>,
    std::shared_ptr<const vulformer::QwenHybridModelPackage>,
    std::shared_ptr<const vulformer::DenseTransformerExecutionModel>,
    std::shared_ptr<const vulformer::diffusion_gemma::ModelPackage>>;

// Shared adapters expose the retained common weights/config for both capacity
// planning and task-head binding; no task creates another model executor.
std::shared_ptr<const vulformer::DenseTransformerExecutionModel>
common_execution_model(const ModelPackage &);

struct OwnedDevice {
  std::string id;
  std::uint64_t memory_limit = 0;
  std::uint32_t required = 0;
  vulformer::LocalDeviceHandle handle;
};

struct OwnedRule {
  vulformer_placement_target_kind kind = 0;
  std::uint64_t layer_begin = 0;
  std::uint64_t layer_end = 0;
  std::string prefix;
  std::size_t device_index = 0;
  std::uint64_t expert_begin = 0;
  std::uint64_t expert_end = 0;
};

struct DeviceAuthority {
  std::string id;
  std::string name;
  vulformer_device_kind kind = 0;
  std::uint64_t capability_bits = 0;
  std::uint64_t memory_capacity_bytes = 0;
};

constexpr std::string_view kGemma4ImagePlaceholder = "<|image|>";

struct Gemma4ChatImageModel {
  std::string projector_path;
  std::shared_ptr<const vulformer::Gemma4UnifiedVisionPackage> projector;
  int placeholder;
  int begin;
  int end;
  std::size_t embedded_soft_tokens = 0;
};

struct ModelState {
  ModelPackage package;
  std::shared_ptr<const vulformer::PackedGgufModelPackage> dense_gemma4_gguf;
  std::optional<Gemma4ChatImageModel> chat_image_model;
  std::shared_ptr<const vulformer::Gemma4MtpAssistant> mtp_assistant;
  std::string mtp_assistant_path;
  std::string mtp_device_id;
  std::size_t mtp_draft_tokens = 0;
  bool qwen4_mtp_auto = false;
  std::filesystem::path source_path;
  vulformer::BasicSamplingOverrides sampling_defaults;
  std::shared_ptr<Tokenizer> tokenizer;
  std::shared_ptr<const vulformer::Qwen3RelevanceProfile> relevance_profile;
  bool exact_tokenizer = false;
  vulformer::ProductionEngineModelKind kind;
  std::string model_id;
  std::string format;
  std::string architecture;
  std::string model_key;
  std::string display_name;
  std::uint64_t context_limit = 0;
  std::uint64_t vocabulary_size = 0;
  std::uint64_t tokenizer_vocabulary_size = 0;
  std::uint64_t layer_count = 0;
  bool has_chat_template = false;
  std::optional<vulformer::TemplarityChatModelFacts> chat_facts;
  std::size_t maximum_decoded_token_bytes = 0;
  std::size_t maximum_utf8_text_bytes_per_token = 0;
  std::vector<std::string> decoded_token_bytes;
  std::set<std::int64_t> eos_token_ids;
  std::set<std::int64_t> suppressed_token_ids;
  std::uint32_t use_mmap = 0;
  std::uint32_t use_mlock = 0;
  std::uint32_t verify_tensors = 1;
  std::vector<OwnedDevice> devices;
  std::vector<vulformer_device_selection> device_views;
  std::vector<OwnedRule> rules;
  std::vector<vulformer_tensor_placement_rule> rule_views;
  std::size_t selected_device_index = 0;
  bool auto_balance_selected_gpus = false;
};

struct RequestState;
struct ResultState;
struct EventState;

using RequestRegistry =
    std::map<const vulformer_request *, std::shared_ptr<RequestState>>;
using ResultRegistry =
    std::map<const vulformer_result *, std::shared_ptr<ResultState>>;
using EventRegistry =
    std::map<const vulformer_event *, std::shared_ptr<EventState>>;

struct ServiceState {
  vulformer_task_kind task_kind = VULFORMER_TASK_TEXT_GENERATION;
  std::shared_ptr<ModelState> model;
  vulformer::LocalDeviceHandle selected_device_handle;
  vulformer_service_params params{};
  // Owns optional tuning paths before effective-parameter publication.
  std::string vulkan_gemm_tuning_save_path;
  std::string vulkan_gemm_tuning_load_path;
  std::string vulkan_startup_cache_directory;
  // Retains the checked device plan even when service construction fails
  // before a live service exists for snapshot inspection.
  std::string preallocation_failure_diagnostic;
  std::size_t planned_vulkan_device_requirement_bytes = 0;
  std::optional<vulformer::NativeMtpConfiguration> mtp_configuration;
#ifdef VULFORMER_ENABLE_VULKAN
  std::weak_ptr<vulformer::TransformerVulkanBackend> selected_weight_backend;
#endif
  std::unique_ptr<vulformer::ProductionEngineFacade> engine;
  std::unique_ptr<vulformer::TemplarityChatHost> chat_host;
  std::shared_ptr<const vulformer::Gemma4VisionTransformerPackage>
      embedded_vision;
  std::mutex mutex;
  std::condition_variable lifecycle_changed;
  std::mutex tokenizer_mutex;
  std::map<std::uint64_t, std::shared_ptr<RequestState>> requests;
  std::size_t active_admissions = 0;
  bool close_in_progress = false;
  bool admission_closed = false;
  bool cleanup_blocked = false;
  bool closed = false;
  bool chat_cleanup_attempted = false;
  bool chat_cleanup_succeeded = true;
  bool test_hold_close = false;
  bool test_close_entered = false;
  std::size_t test_close_waiters = 0;
  bool test_hold_progress_resume = false;

  void record_constraint_terminal(
      const vulformer::constraints::RequestConstraint::Statistics &stats) noexcept {
    // O(1) numerical publication. A reader may try this lock independently
    // of the request, backend, callback and native service lifecycle locks.
    std::lock_guard lock(constraint_observation_mutex_);
    const auto add = [](std::uint64_t &target, std::uint64_t value) {
      target += std::min(value, std::numeric_limits<std::uint64_t>::max() - target);
    };
    add(constraint_observation_.requests, 1);
    add(constraint_observation_.queries, stats.queries);
    add(constraint_observation_.inspected_tokens, stats.inspected_tokens);
    add(constraint_observation_.callback_nanoseconds, stats.callback_nanoseconds);
    if (stats.representation < constraint_observation_.terminal_mask_representations.size())
      add(constraint_observation_.terminal_mask_representations[stats.representation], 1);
  }
  std::optional<vulformer::NativeConstraintObservation>
  try_observe_constraints() const {
    // O(1): bounded numeric metadata only.
    std::unique_lock lock(constraint_observation_mutex_, std::try_to_lock);
    if (!lock.owns_lock())
      return std::nullopt;
    auto result = constraint_observation_;
    result.captured_at = std::chrono::steady_clock::now();
    return result;
  }

  std::shared_ptr<const vulformer::PagedTransformerSchedulingObservation>
  try_observe_prefill() {
    std::shared_ptr<const vulformer::PagedTransformerSchedulingObservation> retired;
    // O(1) cadence and pointer work. The facade try-lock nests short
    // mailbox locks for an async refresh, without waiting for capture.
    std::unique_lock lock(prefill_observation_mutex_, std::try_to_lock);
    if (!lock.owns_lock())
      return {};
    const auto now = std::chrono::steady_clock::now();
    if (now >= next_prefill_observation_) {
      next_prefill_observation_ = now + vulformer::native_prefill_observation_period;
      auto observation = engine->request_observation(false);
      if (observation.value) {
        retired.swap(prefill_observation_);
        prefill_observation_ = std::move(observation.value);
      }
    }
    return prefill_observation_;
  }

  // Keep OC1 registration ownership encapsulated; no factory callback executes
  // while this legacy native service's metadata mutex is held.
  void retain_output_constraint_registry(
      std::shared_ptr<vulformer::constraints::Registry> registry) noexcept {
    output_constraints_ = std::move(registry);
  }
  const std::shared_ptr<vulformer::constraints::Registry> &
  output_constraint_registry() const noexcept { return output_constraints_; }
  void retain_chat_tools(std::vector<vulformer::TemplarityChatTool> tools) {
    chat_tools_ = std::move(tools);
  }
  const std::vector<vulformer::TemplarityChatTool> &chat_tools() const noexcept {
    return chat_tools_;
  }
  void retain_output_constraint_policy(vulformer::constraints::PreparedSelection policy) {
    output_policy_.emplace(std::move(policy));
  }
  const std::optional<vulformer::constraints::PreparedSelection> &
  output_constraint_policy() const noexcept { return output_policy_; }
  void retain_tool_binding(std::shared_ptr<const vulformer::ChatToolModelBinding> binding) {
    tool_binding_ = std::move(binding);
  }
  const std::shared_ptr<const vulformer::ChatToolModelBinding> &tool_binding() const noexcept {
    return tool_binding_;
  }
private:
  mutable std::mutex constraint_observation_mutex_;
  vulformer::NativeConstraintObservation constraint_observation_;
  std::mutex prefill_observation_mutex_;
  std::chrono::steady_clock::time_point next_prefill_observation_{};
  std::shared_ptr<const vulformer::PagedTransformerSchedulingObservation> prefill_observation_;
  std::shared_ptr<vulformer::constraints::Registry> output_constraints_;
  std::optional<vulformer::constraints::PreparedSelection> output_policy_;
  std::vector<vulformer::TemplarityChatTool> chat_tools_;
  std::shared_ptr<const vulformer::ChatToolModelBinding> tool_binding_;
};

class ServiceAdmissionClaim {
public:
  explicit ServiceAdmissionClaim(std::shared_ptr<ServiceState> owner) noexcept
      : owner_(std::move(owner)) {
    ++owner_->active_admissions;
  }
  ~ServiceAdmissionClaim() {
    if (!owner_)
      return;
    std::lock_guard lock(owner_->mutex);
    if (!owner_->active_admissions)
      vulformer::process_fatal_invariant("native model service");
    --owner_->active_admissions;
    owner_->lifecycle_changed.notify_all();
  }
  ServiceAdmissionClaim(const ServiceAdmissionClaim &) = delete;
  ServiceAdmissionClaim &operator=(const ServiceAdmissionClaim &) = delete;

private:
  std::shared_ptr<ServiceState> owner_;
};

// Public references borrow the common continuation owner. They neither own a
// second cache nor extend service lifetime; Close withdraws all references.
struct ContinuationState {
  std::weak_ptr<ServiceState> service;
  vulformer::RetainedContinuationStore::Handle reference;
};

// One immutable projection of the result owner's approved canonical bytes.
// Construction is outside metadata locks; borrowed C views never outlive it.
class NativeToolResult final {
public:
  NativeToolResult(const vulformer::ChatToolModelBinding &binding,
                   std::span<const vulformer::TemplarityChatTool> catalog,
                   std::string_view canonical, std::string_view id_prefix,
                   std::size_t maximum_calls,
                   bool initial_reasoning)
      : profile_(binding.kind()), parsed_(vulformer::parse_chat_tool_output(
          *binding.output_wire(maximum_calls != 0), catalog, canonical, id_prefix, maximum_calls,
          vulformer::json::ReadLimits(canonical.size(), canonical.size(),
                                     canonical.size()), initial_reasoning)) {
    arguments_.reserve(parsed_.calls.size());
    views_.reserve(parsed_.calls.size());
    for (const auto &call : parsed_.calls)
      arguments_.push_back(call.template_value().at("function").at("arguments").dump());
    for (std::size_t i = 0; i < parsed_.calls.size(); ++i) {
      const auto &call = parsed_.calls[i];
      views_.push_back({sizeof(vulformer_service_tool_call), VULFORMER_API_VERSION,
          {call.id().data(), call.id().size()}, {call.name().data(), call.name().size()},
          {reinterpret_cast<const uint8_t *>(arguments_[i].data()), arguments_[i].size()}});
    }
  }
  bool has_calls() const noexcept { return !views_.empty(); }
  template <class Output> void describe(Output &out) const noexcept {
    out.tool_profile = profile_;
    out.text_content = {parsed_.text.data(), parsed_.text.size()};
    out.has_reasoning = parsed_.reasoning.has_value();
    if (parsed_.reasoning)
      out.reasoning_content = {parsed_.reasoning->data(), parsed_.reasoning->size()};
    out.tool_calls = views_.data();
    out.tool_call_count = views_.size();
  }
private:
  const vulformer_tool_profile profile_;
  const vulformer::ParsedChatToolOutput parsed_;
  std::vector<std::string> arguments_;
  std::vector<vulformer_service_tool_call> views_;
};

// Prepared derived-output storage. Vector shapes never change after admission;
// the producer writes only new disjoint bytes/records and events borrow fixed
// ranges. No service/catalog/request reference survives in transferred events.
class NativeToolStreamStorage final {
public:
  NativeToolStreamStorage(vulformer_tool_profile profile, std::string call_namespace,
      std::size_t bytes, std::size_t records, std::size_t calls,
      std::size_t id_width, std::size_t id_bytes)
      : profile_(profile), call_namespace_(std::move(call_namespace)),
        bytes_(bytes), records_(records), ids_(id_bytes), call_ids_(calls), id_width_(id_width) {}
  void bind_identity(uint64_t identity) noexcept {
    if (!identity || (identity_ && identity_ != identity))
      vulformer::process_fatal_invariant("native tool stream identity");
    identity_ = identity;
  }
  std::size_t size() const noexcept { return record_count_; }
  // Copy one synchronous representation fragment into prepared immutable
  // backing. IDs are written once per call; no JSON parse or user callback.
  void append(const vulformer::ChatToolFragment &fragment) noexcept {
    using Kind = vulformer::ChatToolFragmentKind;
    if (record_count_ == records_.size())
      vulformer::process_fatal_invariant("native tool stream record capacity");
    vulformer_output_fragment value{};
    value.struct_size = sizeof(value); value.api_version = VULFORMER_API_VERSION;
    value.call_index = UINT64_MAX;
    switch (fragment.kind) {
    case Kind::Text: value.kind = VULFORMER_OUTPUT_FRAGMENT_TEXT; break;
    case Kind::Reasoning: value.kind = VULFORMER_OUTPUT_FRAGMENT_REASONING; break;
    case Kind::CallBegin: value.kind = VULFORMER_OUTPUT_FRAGMENT_CALL_BEGIN; break;
    case Kind::Arguments: value.kind = VULFORMER_OUTPUT_FRAGMENT_ARGUMENTS_JSON; break;
    case Kind::CallEnd: value.kind = VULFORMER_OUTPUT_FRAGMENT_CALL_END; break;
    }
    if (fragment.kind == Kind::CallBegin || fragment.kind == Kind::Arguments || fragment.kind == Kind::CallEnd) {
      const auto index = fragment.call_index;
      if (index >= call_ids_.size())
        vulformer::process_fatal_invariant("native tool stream call capacity");
      if (fragment.kind == Kind::CallBegin) {
        if (call_ids_[index].size || !identity_)
          vulformer::process_fatal_invariant("native tool stream call identity");
        auto *begin = ids_.data() + index * id_width_;
        auto *end = begin + id_width_;
        auto *cursor = std::copy(call_namespace_.begin(), call_namespace_.end(), begin);
        const auto request = std::to_chars(cursor, end, identity_);
        if (request.ec != std::errc{} || request.ptr == end)
          vulformer::process_fatal_invariant("native tool stream request ID extent");
        cursor = request.ptr; *cursor++ = '-';
        const auto call = std::to_chars(cursor, end, static_cast<uint64_t>(index));
        if (call.ec != std::errc{})
          vulformer::process_fatal_invariant("native tool stream call ID extent");
        call_ids_[index] = {begin, static_cast<std::size_t>(call.ptr - begin)};
        value.name = copy(fragment.bytes);
      }
      if (!call_ids_[index].size)
        vulformer::process_fatal_invariant("native tool stream fragment without call");
      value.call_index = index; value.id = call_ids_[index];
    }
    if (fragment.kind == Kind::Text || fragment.kind == Kind::Reasoning || fragment.kind == Kind::Arguments)
      value.delta = copy(fragment.bytes);
    records_[record_count_++] = value;
  }
  // Readers inspect only their event's immutable range, never the concurrently
  // changing producer count. Backing vectors retain their constructor sizes.
  void describe(vulformer_event_info &out, std::size_t begin, std::size_t count) const noexcept {
    if (begin > records_.size() || count > records_.size() - begin)
      vulformer::process_fatal_invariant("native tool stream event range");
    out.tool_profile = profile_;
    out.output_fragments = records_.data() + begin;
    out.output_fragment_count = count;
  }
private:
  // Append an immutable semantic slice; capacity was prepared before admission.
  // Empty reasoning markers need a record but consume no byte storage.
  vulformer_string_view copy(std::string_view source) noexcept {
    if (source.empty()) return {};
    if (source.size() > bytes_.size() - byte_count_)
      vulformer::process_fatal_invariant("native tool stream byte capacity");
    auto *begin = bytes_.data() + byte_count_;
    std::copy(source.begin(), source.end(), begin);
    byte_count_ += source.size();
    return {begin, source.size()};
  }
  const vulformer_tool_profile profile_;
  const std::string call_namespace_;
  std::vector<char> bytes_;
  std::vector<vulformer_output_fragment> records_;
  std::vector<char> ids_;
  std::vector<vulformer_string_view> call_ids_;
  const std::size_t id_width_;
  std::size_t byte_count_ = 0, record_count_ = 0;
  uint64_t identity_ = 0;
};

struct ResultState {
  vulformer_task_kind task_kind = VULFORMER_TASK_TEXT_GENERATION;
  std::weak_ptr<ServiceState> service;
  vulformer::RetainedContinuationStore::Handle continuation;
  vulformer_continuation *public_continuation = nullptr;
  std::size_t reused_prompt_tokens = 0;
  std::string request_id;
  std::string model_id;
  std::string text;
  // The container shape is immutable after admission. Transferred events read
  // only committed elements while the producer writes later disjoint elements.
  std::shared_ptr<std::vector<char>> hf_text;
  std::size_t hf_text_size = 0;
  std::size_t hf_text_written_size = 0;
  std::vector<vulformer_token> generated_tokens;
  std::vector<float> embedding;
  vulformer_reranking_result reranking{};
  vulformer_finish_reason finish_reason = VULFORMER_FINISH_NONE;
  vulformer_request_state terminal_state = VULFORMER_REQUEST_PENDING;
  vulformer_status_t terminal_status{};
  vulformer_usage usage{};
  void retain_tool_result(std::shared_ptr<const NativeToolResult> value) noexcept {
    tool_result_ = std::move(value);
  }
  const NativeToolResult *tool_result() const noexcept { return tool_result_.get(); }
  const std::shared_ptr<const NativeToolResult> &tool_result_owner() const noexcept {
    return tool_result_;
  }
private:
  std::shared_ptr<const NativeToolResult> tool_result_;
};

struct RequestTerminalObservation {
  vulformer_request_state state = VULFORMER_REQUEST_PENDING;
  vulformer_finish_reason finish_reason = VULFORMER_FINISH_NONE;
  vulformer_status_t status{};
  std::uint64_t generated_tokens = 0;
};

struct EventState {
  std::vector<float> logits;
  std::unique_ptr<vulformer::ChatTokenLogits> top_logits;
  std::uint64_t generation_step = 0;
  std::uint64_t logit_position = 0;
  vulformer_token selected_token = 0;
  vulformer_event_kind kind = VULFORMER_EVENT_TEXT_DELTA;
  std::uint64_t sequence_number = 0;
  std::string text_delta;
  std::shared_ptr<std::vector<char>> hf_text;
  std::size_t hf_text_offset = 0;
  std::size_t hf_text_size = 0;
  bool text_committed = false;
  std::uint64_t completion_token_delta = 0;
  vulformer_request_state terminal_state = VULFORMER_REQUEST_PENDING;
  vulformer_finish_reason finish_reason = VULFORMER_FINISH_NONE;
  vulformer_usage usage{};
  vulformer_status_t terminal_status{};
  vulformer_event *handle = nullptr;
  void retain_tool_result(std::shared_ptr<const NativeToolResult> value) noexcept {
    tool_result_ = std::move(value);
  }
  const NativeToolResult *tool_result() const noexcept { return tool_result_.get(); }
  void retain_tool_fragments(std::shared_ptr<const NativeToolStreamStorage> owner,
                             std::size_t begin, std::size_t count) noexcept {
    fragments_ = std::move(owner); fragment_begin_ = begin; fragment_count_ = count;
  }
  void describe_tool_fragments(vulformer_event_info &out) const noexcept {
    if (fragments_) fragments_->describe(out, fragment_begin_, fragment_count_);
  }
private:
  std::shared_ptr<const NativeToolResult> tool_result_;
  std::shared_ptr<const NativeToolStreamStorage> fragments_;
  std::size_t fragment_begin_ = 0, fragment_count_ = 0;
};

struct RequestState {
  vulformer_task_kind task_kind = VULFORMER_TASK_TEXT_GENERATION;
  std::shared_ptr<ServiceState> service;
  vulformer::ProductionEngineRequestHandle engine_handle;
  std::uint64_t identity = 0;
  std::string request_id;
  std::string client_request_id;
  bool prefill_trace = false;
  bool first_token_traced = false;
  std::string model_id;
  vulformer_sampling_params sampling{};
  std::vector<std::int64_t> prompt_tokens;
  std::shared_ptr<ResultState> prepared_result;
  ResultRegistry::node_type prepared_result_node;
  vulformer_result *result_handle = nullptr;
  std::shared_ptr<const vulformer::ProductionEngineResult> terminal;
  std::optional<RequestTerminalObservation> terminal_observation;
  bool streaming = false;
  bool normalize_embedding = true;
  // Preallocated last-token scratch for the immutable two-row scoring head.
  std::vector<float> relevance_hidden;
  bool output_logits = false;
  bool output_top_logits = false;
  bool logits_pending = false;
  std::size_t next_logit_step = 0;
  std::vector<std::shared_ptr<EventState>> prepared_events;
  std::vector<EventRegistry::node_type> prepared_event_nodes;
  std::vector<std::size_t> event_ring;
  std::size_t event_head = 0;
  std::size_t event_count = 0;
  std::size_t next_event_slot = 0;
  std::optional<std::size_t> blocked_event;
  std::optional<std::size_t> pending_terminal_event;
  std::uint64_t next_event_sequence = 0;
  bool terminal_event_consumed = false;
  bool stream_discarded = false;
  bool event_consumer_active = false;
  std::string pending_text_delta;
  std::vector<vulformer_token> pending_tokens;
  std::unique_ptr<vulformer::ExactDecodedTextState> exact_decoder;
  std::size_t exact_source_bytes = 0;
  vulformer::text::utf8::IncrementalDecoder incremental_decoder;
  bool cancelling = false;
  bool result_taken = false;
  bool public_released = false;
  std::size_t active_waiters = 0;
  std::mutex mutex;
  std::condition_variable changed;

  void prepare_constraint_decoder(std::size_t capacity);
  vulformer::ExactTokenPreview preview_constraint_token(int token);
  vulformer::ExactTokenPreview visible_constraint_preview(vulformer::ExactTokenPreview);
  bool prepare_constraint_candidates();
  bool visit_constraint_candidates(const vulformer::CanonicalCandidateVisitor &);
  void commit_constraint_token(int token);
  bool constraint_decoder_can_end() const noexcept;
  uint64_t constraint_decoder_generation() const noexcept;
  void retain_output_constraint(
      std::unique_ptr<vulformer::constraints::RequestConstraint>
          value) noexcept {
    output_constraint_ = std::move(value);
  }
  vulformer::constraints::RequestConstraint *
  output_constraint() const noexcept {
    return output_constraint_.get();
  }
  void prepare_tool_output(std::shared_ptr<const vulformer::ChatToolModelBinding> binding,
                           std::size_t maximum_calls, bool initial_reasoning,
                           std::string call_namespace) noexcept {
    tool_binding_ = std::move(binding);
    maximum_tool_calls_ = maximum_calls;
    initial_tool_reasoning_ = initial_reasoning;
    tool_call_namespace_ = std::move(call_namespace);
  }
  void retain_request_chat_tools(
      std::optional<std::vector<vulformer::TemplarityChatTool>> tools) {
    request_chat_tools_ = std::move(tools);
  }
  const std::vector<vulformer::TemplarityChatTool> &
  chat_tools() const noexcept {
    return request_chat_tools_ ? *request_chat_tools_ : service->chat_tools();
  }
  const vulformer::ChatToolModelBinding *tool_binding() const noexcept { return tool_binding_.get(); }
  std::size_t maximum_tool_calls() const noexcept { return maximum_tool_calls_; }
  bool initial_tool_reasoning() const noexcept { return initial_tool_reasoning_; }
  const std::string &tool_call_namespace() const noexcept { return tool_call_namespace_; }
  vulformer_status_t prepare_tool_stream(std::size_t raw_bytes, std::size_t events);
  void bind_tool_stream_identity(uint64_t identity) noexcept {
    if (tool_stream_storage_) tool_stream_storage_->bind_identity(identity);
  }
  void project_tool_stream(EventState &, bool final = false) noexcept;


private:
  // These optional decoder resources have the same lifetime as this request's
  // existing engine observers. Ordinary generation never allocates them.
  std::string constraint_preview_;
  std::array<char, 4> constraint_pending_utf8_{};
  uint64_t constraint_decoder_generation_ = 0;
  std::unique_ptr<vulformer::constraints::RequestConstraint> output_constraint_;
  std::optional<std::vector<vulformer::TemplarityChatTool>> request_chat_tools_;
  std::shared_ptr<const vulformer::ChatToolModelBinding> tool_binding_;
  std::size_t maximum_tool_calls_ = 0;
  bool initial_tool_reasoning_ = false;
  std::string tool_call_namespace_;
  std::unique_ptr<vulformer::ChatToolOutputReader> tool_stream_reader_;
  std::shared_ptr<NativeToolStreamStorage> tool_stream_storage_;
};

// Prepare all eager storage before engine admission. P event publications plus
// C call beginnings yield at most3P+3C+1 fragments: body<=2P+1,
// argument chunks<=P+C, and call begin/end<=2C. Each call needs a complete
// nonempty opener, even when its final frame remains unfinished.
vulformer_status_t RequestState::prepare_tool_stream(std::size_t raw_bytes, std::size_t events) {
  const auto &wire = *tool_binding_->output_wire(maximum_tool_calls_ != 0);
  if (wire.call_open.empty())
    vulformer::process_fatal_invariant("native tool stream empty call opener");
  const auto calls = std::min(maximum_tool_calls_, raw_bytes / wire.call_open.size());
  const auto bytes = vulformer::checked::try_multiply(
      raw_bytes, maximum_tool_calls_ ? std::size_t{6} : std::size_t{1});
  const auto groups = vulformer::checked::try_add(events, calls);
  const auto records = groups ? vulformer::checked::try_multiply(groups.value(), std::size_t{3})
                             : vulformer::checked::Result<std::size_t>::failure();
  const auto record_capacity = records ? vulformer::checked::try_add(records.value(), std::size_t{1})
                                     : vulformer::checked::Result<std::size_t>::failure();
  constexpr auto decimal_suffix = std::size_t{2} * (std::numeric_limits<uint64_t>::digits10 + 1) + 1;
  const auto id_width = vulformer::checked::try_add(tool_call_namespace_.size(), decimal_suffix);
  const auto id_bytes = id_width ? vulformer::checked::try_multiply(id_width.value(), calls)
                                : vulformer::checked::Result<std::size_t>::failure();
  if (!bytes || !record_capacity || !id_bytes)
    return vulformer::make_native_status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                                          "tool stream derived storage overflows");
  tool_stream_storage_ = std::make_shared<NativeToolStreamStorage>(tool_binding_->kind(),
      tool_call_namespace_, bytes.value(), record_capacity.value(), calls, id_width.value(), id_bytes.value());
  tool_stream_reader_ = std::make_unique<vulformer::ChatToolOutputReader>(
      wire, chat_tools(), maximum_tool_calls_,
      vulformer::json::ReadLimits(raw_bytes, raw_bytes, raw_bytes),
      initial_tool_reasoning_);
  return vulformer::make_native_status(VULFORMER_STATUS_OK);
}

// Called once at raw-event commit, under request metadata ownership. Work is
// O(new canonical bytes + emitted derived bytes + prepared-name comparisons);
// no allocation, user callback, I/O, nested locking or completion wait.
void RequestState::project_tool_stream(EventState &event, bool final) noexcept {
  if (!tool_stream_reader_) return;
  const auto begin = tool_stream_storage_->size();
  const auto &result = *prepared_result;
  const std::string_view canonical(result.hf_text->data(), result.hf_text_size);
  try {
    tool_stream_reader_->advance(canonical, {tool_stream_storage_.get(),
        [](void *context, const vulformer::ChatToolFragment &fragment) {
          static_cast<NativeToolStreamStorage *>(context)->append(fragment);
        }}, final);
  } catch (...) {
    const std::array<vulformer::ProcessFatalContextValue, 3> facts{{
        {"request", identity}, {"canonical_bytes", canonical.size()},
        {"profile", static_cast<uint64_t>(tool_binding_->kind())}}};
    vulformer::process_fatal_current_exception("native tool stream projection", facts);
  }
  event.retain_tool_fragments(tool_stream_storage_, begin, tool_stream_storage_->size() - begin);
}


bool request_is_terminal(const RequestState &owner) noexcept {
  return owner.terminal_observation.has_value();
}

class LoadFailure final : public std::runtime_error {
public:
  LoadFailure(vulformer_status_code_t code, const char *reason)
      : std::runtime_error(reason), code_(code) {}
  vulformer_status_code_t code() const noexcept { return code_; }

private:
  vulformer_status_code_t code_;
};

class SelectedPlacementUnsupported final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

bool supports_selected_dense_weight_execution(
    vulformer::ProductionEngineModelKind kind) noexcept {
  return kind == vulformer::ProductionEngineModelKind::DenseLlama ||
         kind == vulformer::ProductionEngineModelKind::DenseQwen2 ||
         kind == vulformer::ProductionEngineModelKind::DenseQwen3 ||
         kind == vulformer::ProductionEngineModelKind::SmolLM3 ||
         kind == vulformer::ProductionEngineModelKind::DenseGemma2 ||
         kind == vulformer::ProductionEngineModelKind::DenseGemma3 ||
         kind == vulformer::ProductionEngineModelKind::DenseGemma4 ||
         kind == vulformer::ProductionEngineModelKind::Mixtral ||
         kind == vulformer::ProductionEngineModelKind::Qwen3Moe ||
         (kind == vulformer::ProductionEngineModelKind::Qwen3Next || kind == vulformer::ProductionEngineModelKind::Qwen35Dense) ||
         kind == vulformer::ProductionEngineModelKind::Gemma4Moe ||
         kind == vulformer::ProductionEngineModelKind::GptOss ||
         kind == vulformer::ProductionEngineModelKind::DeepSeekV2;
}

std::mutex handle_mutex;
std::unordered_map<const vulformer_model *, std::shared_ptr<ModelState>> models;
std::unordered_map<const vulformer_service *, std::shared_ptr<ServiceState>>
    services;
RequestRegistry requests;
ResultRegistry results;
std::unordered_map<const vulformer_continuation *, ContinuationState>
    continuations;
EventRegistry events;
std::unordered_map<const vulformer_output_constraint_definition *,
    std::shared_ptr<const vulformer::constraints::Definition>> constraint_definitions;
std::unordered_map<const vulformer_output_constraint_registry *,
    std::shared_ptr<vulformer::constraints::Registry>> constraint_registries;

constexpr std::uintptr_t kOpaqueHandleStride = 16;
constexpr std::uintptr_t kFirstRequestHandle = 0x10001;
constexpr std::uintptr_t kFirstResultHandle = 0x10002;
constexpr std::uintptr_t kFirstEventHandle = 0x10003;
constexpr std::uintptr_t kFirstModelHandle = 0x10004;
constexpr std::uintptr_t kFirstServiceHandle = 0x10005;
constexpr std::uintptr_t kFirstContinuationHandle = 0x10006;
constexpr std::uintptr_t kFirstConstraintDefinitionHandle = 0x10007;
constexpr std::uintptr_t kFirstConstraintRegistryHandle = 0x10008;
static_assert(kFirstConstraintDefinitionHandle % kOpaqueHandleStride >
              kFirstContinuationHandle % kOpaqueHandleStride);
static_assert(kFirstConstraintRegistryHandle % kOpaqueHandleStride >
              kFirstConstraintDefinitionHandle % kOpaqueHandleStride);

static_assert(kFirstContinuationHandle % kOpaqueHandleStride >
              kFirstServiceHandle % kOpaqueHandleStride);
static_assert(kFirstRequestHandle % kOpaqueHandleStride !=
              kFirstResultHandle % kOpaqueHandleStride);
static_assert(kFirstRequestHandle % kOpaqueHandleStride !=
              kFirstEventHandle % kOpaqueHandleStride);
static_assert(kFirstRequestHandle % kOpaqueHandleStride !=
              kFirstModelHandle % kOpaqueHandleStride);
static_assert(kFirstRequestHandle % kOpaqueHandleStride !=
              kFirstServiceHandle % kOpaqueHandleStride);
static_assert(kFirstResultHandle % kOpaqueHandleStride !=
              kFirstEventHandle % kOpaqueHandleStride);
static_assert(kFirstResultHandle % kOpaqueHandleStride !=
              kFirstModelHandle % kOpaqueHandleStride);
static_assert(kFirstResultHandle % kOpaqueHandleStride !=
              kFirstServiceHandle % kOpaqueHandleStride);
static_assert(kFirstEventHandle % kOpaqueHandleStride !=
              kFirstModelHandle % kOpaqueHandleStride);
static_assert(kFirstEventHandle % kOpaqueHandleStride !=
              kFirstServiceHandle % kOpaqueHandleStride);
static_assert(kFirstModelHandle % kOpaqueHandleStride !=
              kFirstServiceHandle % kOpaqueHandleStride);
std::atomic<std::uintptr_t> next_model_handle{kFirstModelHandle};
std::atomic<std::uintptr_t> next_service_handle{kFirstServiceHandle};
std::atomic<std::uintptr_t> next_request_handle{kFirstRequestHandle};
std::atomic<std::uintptr_t> next_result_handle{kFirstResultHandle};
std::atomic<std::uintptr_t> next_event_handle{kFirstEventHandle};
std::atomic<std::uintptr_t> next_continuation_handle{kFirstContinuationHandle};
std::atomic<std::uintptr_t> next_constraint_definition_handle{kFirstConstraintDefinitionHandle};
std::atomic<std::uintptr_t> next_constraint_registry_handle{kFirstConstraintRegistryHandle};

std::mutex test_trace_mutex;
bool test_trace_enabled = false;
std::optional<vulformer::NativeModelServiceTestTrace> test_trace;
std::mutex source_load_test_hook_mutex;
std::function<void()> source_load_test_hook;
std::mutex chat_readiness_test_hook_mutex;
std::function<void()> chat_readiness_test_hook;
std::atomic<bool> force_vulkan_discovery_unavailable_for_test{false};

constexpr std::size_t kInfoPrefix = offsetof(vulformer_model_info, model_key);
constexpr std::size_t kLoadOptionsPrefix =
    offsetof(vulformer_model_load_options, placement_rule_count) +
    sizeof(vulformer_model_load_options::placement_rule_count);
constexpr std::size_t kServiceParamsPrefix =
    offsetof(vulformer_service_params, stream_event_capacity_per_request) +
    sizeof(vulformer_service_params::stream_event_capacity_per_request);
constexpr std::size_t kSamplingPrefix =
    offsetof(vulformer_sampling_params, stop_string_count) +
    sizeof(vulformer_sampling_params::stop_string_count);
constexpr std::uint32_t kBasicSamplingPresenceMask =
    VULFORMER_SAMPLING_EXPLICIT_TEMPERATURE |
    VULFORMER_SAMPLING_EXPLICIT_TOP_P | VULFORMER_SAMPLING_EXPLICIT_TOP_K |
    VULFORMER_SAMPLING_EXPLICIT_SEED;
constexpr std::size_t kGenerationRequestPrefix =
    offsetof(vulformer_generation_request, client_request_id) +
    sizeof(vulformer_generation_request::client_request_id);
constexpr std::size_t kChatMessagePrefix =
    offsetof(vulformer_service_chat_message, content) +
    sizeof(vulformer_service_chat_message::content);
constexpr std::size_t kRequestInfoPrefix =
    offsetof(vulformer_request_info, cleanup_blocked) +
    sizeof(vulformer_request_info::cleanup_blocked);
constexpr std::size_t kResultInfoPrefix =
    offsetof(vulformer_result_info, terminal_status) +
    sizeof(vulformer_result_info::terminal_status);
constexpr std::size_t kEventInfoPrefix =
    offsetof(vulformer_event_info, terminal_status) +
    sizeof(vulformer_event_info::terminal_status);

bool valid_utf8(std::string_view value) {
  return vulformer::text::utf8::validate(value) &&
         value.find('\0') == std::string_view::npos;
}

template <class Handle>
Handle *acquire_opaque_handle(std::atomic<std::uintptr_t> &next) noexcept {
  auto current = next.load(std::memory_order_relaxed);
  for (;;) {
    if (current == 0)
      return nullptr;
    const auto candidate =
        vulformer::checked::try_add(current, kOpaqueHandleStride);
    if (!candidate)
      return nullptr;
    if (next.compare_exchange_weak(current, candidate.value(),
                                   std::memory_order_relaxed))
      return reinterpret_cast<Handle *>(current);
  }
}

void exhaust_opaque_handle_identity(
    std::atomic<std::uintptr_t> &next) noexcept {
  auto current = next.load(std::memory_order_relaxed);
  const auto exhausted = std::numeric_limits<std::uintptr_t>::max();
  while (current != exhausted &&
         !next.compare_exchange_weak(current, exhausted,
                                     std::memory_order_relaxed)) {
  }
}

void append_preallocated(std::string &output, const char *data,
                         std::size_t size) noexcept {
  if (size > output.capacity() - output.size())
    vulformer::process_fatal_invariant("native model service");
  output.append(data, size);
}

void append_hf_text_preallocated(ResultState &result, const char *data,
                                 std::size_t size) noexcept {
  if (!result.hf_text || result.hf_text_written_size > result.hf_text->size() ||
      size > result.hf_text->size() - result.hf_text_written_size)
    vulformer::process_fatal_invariant("native model service");
  std::copy_n(data, size, result.hf_text->data() + result.hf_text_written_size);
  result.hf_text_written_size += size;
}

void append_replacement_character(std::string &output) noexcept {
  const auto replacement = vulformer::text::utf8::replacement_character();
  append_preallocated(output, replacement.data(), replacement.size());
}

void append_native_utf8_emission(
    void *context, const vulformer::text::utf8::Emission &emission) noexcept {
  auto &output = *static_cast<std::string *>(context);
  if (emission.kind == vulformer::text::utf8::EmissionKind::Replacement ||
      emission.scalar.value == 0) {
    append_replacement_character(output);
    return;
  }
  append_preallocated(output, emission.bytes.data(), emission.bytes.size());
}

void RequestState::prepare_constraint_decoder(std::size_t capacity) {
  if (exact_decoder)
    exact_decoder->enable_previews();
  constraint_preview_.reserve(capacity);
}
vulformer::ExactTokenPreview RequestState::visible_constraint_preview(
    vulformer::ExactTokenPreview preview) {
  constraint_preview_.clear();
  // The native visible-string policy, including NUL replacement, applies to
  // both complete candidate tokens and indexed prefixes through this one owner.
  vulformer::text::utf8::IncrementalDecoder native;
  native.append(preview.bytes(), &constraint_preview_, append_native_utf8_emission);
  native.finish(&constraint_preview_, append_native_utf8_emission);
  return {constraint_preview_, preview.can_end(), preview.pending_utf8(),
          preview.pending_utf8_known()};
}
bool RequestState::prepare_constraint_candidates() {
  return exact_decoder && exact_decoder->prepare_candidate_index();
}
bool RequestState::visit_constraint_candidates(
    const vulformer::CanonicalCandidateVisitor &visitor) {
  struct Context {
    RequestState &owner;
    const vulformer::CanonicalCandidateVisitor &visitor;
  } context{*this, visitor};
  return exact_decoder->visit_candidates({&context,
      [](void *data, vulformer::ExactTokenPreview preview) {
        auto &ctx = *static_cast<Context *>(data);
        return ctx.visitor.prefix(ctx.visitor.context,
                                  ctx.owner.visible_constraint_preview(preview));
      }, [](void *data, int token) {
        auto &ctx = *static_cast<Context *>(data);
        return ctx.visitor.token(ctx.visitor.context, token);
      }});
}
vulformer::ExactTokenPreview RequestState::preview_constraint_token(int token) {
  if (exact_decoder)
    return visible_constraint_preview(exact_decoder->preview(token));
  // The legacy native stream already uses M06 on these load-time pieces.
  // Preview its bounded UTF-8 state copy, including pending bytes and NUL
  // policy.
  auto candidate = incremental_decoder;
  constraint_preview_.clear();
  candidate.append(
      service->model->decoded_token_bytes[static_cast<std::size_t>(token)],
      &constraint_preview_, append_native_utf8_emission);
  const auto pending = candidate.pending_bytes();
  std::copy(pending.begin(), pending.end(), constraint_pending_utf8_.begin());
  return {constraint_preview_, candidate.pending_size() == 0,
          std::string_view(constraint_pending_utf8_.data(), pending.size()),
          true};
}
void RequestState::commit_constraint_token(int token) {
  if (exact_decoder) {
    exact_decoder->append(token);
    return;
  }
  // Publication consumes the previewed bytes; this operation advances only
  // the actual M06 state, avoiding a second decode during the progress
  // callback.
  incremental_decoder.append(
      service->model->decoded_token_bytes[static_cast<std::size_t>(token)],
      nullptr, [](void *, const vulformer::text::utf8::Emission &) {});
  ++constraint_decoder_generation_;
}
bool RequestState::constraint_decoder_can_end() const noexcept {
  return exact_decoder ? exact_decoder->can_end()
                       : incremental_decoder.pending_size() == 0;
}
uint64_t RequestState::constraint_decoder_generation() const noexcept {
  return exact_decoder ? exact_decoder->generation()
                       : constraint_decoder_generation_;
}

vulformer_status_t status(vulformer_status_code_t code,
                          std::string_view reason = {}) noexcept {
  return vulformer::make_native_status(code, reason);
}

vulformer_status_t invalid(std::string_view reason) noexcept {
  return status(VULFORMER_STATUS_INVALID_ARGUMENT, reason);
}

// Normalize provider diagnostics through the existing bounded UTF-8 status
// builder. Keep the failed callback phase even when its returned reason is
// empty.
vulformer_status_t constraint_status(
    const vulformer::constraints::RequestConstraint &owner) noexcept {
  std::array<char, 256> reason{};
  std::snprintf(reason.data(), reason.size(),
                "output constraint '%s' %s: %.128s", owner.name().c_str(),
                owner.failure_phase(), owner.failure().reason);
  return status(owner.failure().code, reason.data());
}

vulformer_status_t
templarity_status(const vulformer::TemplarityChatError &error) noexcept {
  using Failure = vulformer::TemplarityChatFailure;
  switch (error.failure()) {
  case Failure::InvalidModel:
  case Failure::Unsupported:
    return status(VULFORMER_STATUS_UNSUPPORTED, error.what());
  case Failure::InvalidRequest:
    return invalid(error.what());
  case Failure::ServiceClosing:
    return status(VULFORMER_STATUS_INVALID_STATE, error.what());
  case Failure::FallbackUnavailable:
    return status(VULFORMER_STATUS_BACKEND_UNAVAILABLE, error.what());
  case Failure::DeadlineExpired:
    return status(VULFORMER_STATUS_TIMEOUT, error.what());
  case Failure::ResourceLimit:
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED, error.what());
  case Failure::OutOfMemory:
    return status(VULFORMER_STATUS_OUT_OF_MEMORY, error.what());
  case Failure::Internal:
    return status(VULFORMER_STATUS_INTERNAL_ERROR, error.what());
  }
  return status(VULFORMER_STATUS_INTERNAL_ERROR,
                "unclassified Templarity failure");
}

vulformer_status_t
terminal_service_close_status(const ServiceState &owner) noexcept {
  if (owner.chat_cleanup_attempted && !owner.chat_cleanup_succeeded)
    return status(VULFORMER_STATUS_BACKEND_ERROR,
                  "Templarity renderer cleanup did not complete cleanly");
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t finalize_service_creation_failure(
    std::shared_ptr<ServiceState> &state,
    vulformer_status_t intended_failure) noexcept {
  const bool cleanup_succeeded =
      !state || !state->chat_host || state->chat_host->close();
  state.reset();
  if (!cleanup_succeeded)
    return status(VULFORMER_STATUS_BACKEND_ERROR,
                  "Templarity renderer cleanup did not complete cleanly");
  return intended_failure;
}

std::optional<std::string> copy_view(vulformer_string_view view,
                                     bool utf8 = true) {
  if (view.size && !view.data)
    return std::nullopt;
  std::string result(view.data ? view.data : "", view.size);
  if ((utf8 && !valid_utf8(result)) || result.find('\0') != std::string::npos)
    return std::nullopt;
  return result;
}

vulformer_string_view view(const std::string &value) noexcept {
  return {value.data(), value.size()};
}

const DeviceAuthority &cpu_device_authority() {
  static const DeviceAuthority authority = [] {
    struct sysinfo information{};
    if (::sysinfo(&information) != 0 || information.mem_unit == 0)
      throw std::runtime_error("CPU memory capacity is unavailable");
    const auto unit = static_cast<std::uint64_t>(information.mem_unit);
    const auto total = static_cast<std::uint64_t>(information.totalram);
    const auto bytes = vulformer::checked::try_multiply(total, unit);
    if (total == 0 || !bytes)
      throw std::runtime_error("CPU memory capacity is not representable");
    return DeviceAuthority{"cpu", "CPU Float32", VULFORMER_DEVICE_CPU,
                           VULFORMER_CAPABILITY_CPU, bytes.value()};
  }();
  return authority;
}

#ifdef VULFORMER_ENABLE_VULKAN
struct VulkanDeviceAuthorities {
  std::vector<DeviceAuthority> entries;
  std::vector<vulformer::VulkanPhysicalDeviceSnapshot> selectable_devices;
};

const VulkanDeviceAuthorities &vulkan_device_authorities() {
  static const VulkanDeviceAuthorities authorities = [] {
    const auto snapshots = vulformer::discover_vulkan_physical_devices();
    VulkanDeviceAuthorities result;
    result.entries.reserve(snapshots.size());
    result.selectable_devices.reserve(snapshots.size());
    for (const auto &snapshot : snapshots) {
      try {
        if (snapshot.physical_device_index >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
          continue;
        auto runtime =
            vulformer::get_vulkan_runtime_for_place(vulformer::Place::local_gpu(
                static_cast<int>(snapshot.physical_device_index)));
        const auto capacity =
            runtime->capability_snapshot().device_local_capacity_bytes;
        if (capacity == 0)
          continue;
        result.entries.push_back(
            {"vulkan:" + std::to_string(snapshot.physical_device_index),
             snapshot.name, VULFORMER_DEVICE_VULKAN,
             VULFORMER_CAPABILITY_VULKAN, capacity});
        result.selectable_devices.push_back(snapshot);
      } catch (const std::exception &) {
        // Discovery advertises only devices that satisfy the production
        // runtime's immutable capability and logical-device requirements.
      }
    }
    return result;
  }();
  return authorities;
}
#endif

struct DiscoveredDeviceAuthorities {
  const DeviceAuthority *cpu = nullptr;
#ifdef VULFORMER_ENABLE_VULKAN
  const VulkanDeviceAuthorities *vulkan = nullptr;
  std::string vulkan_unavailable_reason;
#endif
  std::shared_ptr<const vulformer::LocalDeviceInventory> inventory;
};

const DiscoveredDeviceAuthorities &discovered_device_authorities() {
  static const DiscoveredDeviceAuthorities authorities = [] {
    DiscoveredDeviceAuthorities result;
    result.cpu = &cpu_device_authority();
#ifdef VULFORMER_ENABLE_VULKAN
    if (force_vulkan_discovery_unavailable_for_test.load(
            std::memory_order_relaxed)) {
      result.vulkan_unavailable_reason =
          "Vulkan device discovery is unavailable for this process";
    } else {
      try {
        result.vulkan = &vulkan_device_authorities();
      } catch (const std::exception &error) {
        result.vulkan_unavailable_reason = error.what();
      }
    }
#endif
    std::vector<vulformer::LocalDeviceDescriptor> devices;
    devices.push_back(
        {result.cpu->id, result.cpu->name, vulformer::LocalDeviceKind::Cpu,
         result.cpu->capability_bits, result.cpu->memory_capacity_bytes});
#ifdef VULFORMER_ENABLE_VULKAN
    if (result.vulkan)
      for (const auto &device : result.vulkan->entries)
        devices.push_back(
            {device.id, device.name, vulformer::LocalDeviceKind::Vulkan,
             device.capability_bits, device.memory_capacity_bytes});
#endif
    result.inventory =
        std::make_shared<vulformer::LocalDeviceInventory>(std::move(devices));
    return result;
  }();
  return authorities;
}

OwnedDevice selected_owned_device(std::string_view canonical_id,
                                  std::uint64_t memory_limit,
                                  std::uint32_t required) {
  const auto &inventory = *discovered_device_authorities().inventory;
  const auto handle = inventory.select(canonical_id);
  return {inventory.device(handle).id, memory_limit, required, handle};
}

#ifdef VULFORMER_ENABLE_VULKAN
// Retain only the runtime selected by the service, not every discovered GPU.
std::shared_ptr<vulformer::VulkanRuntime>
transformer_service_vulkan_runtime(std::size_t device_index) {
  if (vulformer::execution_diagnostic_timing_enabled())
    return {};
  const auto id = "vulkan:" + std::to_string(device_index);
  const auto &inventory = *discovered_device_authorities().inventory;
  if (device_index > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("selected Vulkan runtime is unavailable");
  try {
    if (inventory.device(inventory.select(id)).kind !=
        vulformer::LocalDeviceKind::Vulkan)
      throw std::invalid_argument("not a Vulkan device");
  } catch (const std::invalid_argument &) {
    throw std::runtime_error("selected Vulkan runtime is unavailable");
  }
  return vulformer::get_vulkan_runtime_for_place(
      vulformer::Place::local_gpu(static_cast<int>(device_index)));
}
#endif

// Parse the public canonical Vulkan device identifier without aliases.
std::optional<std::size_t> vulkan_device_index(std::string_view id) noexcept {
  constexpr std::string_view prefix = "vulkan:";
  if (!id.starts_with(prefix) || id.size() == prefix.size())
    return std::nullopt;
  std::size_t index = 0;
  const auto *begin = id.data() + prefix.size();
  const auto *end = id.data() + id.size();
  const auto [parsed_end, error] = std::from_chars(begin, end, index);
  if (error != std::errc() || parsed_end != end ||
      id.substr(prefix.size()) != std::to_string(index))
    return std::nullopt;
  return index;
}

const vulformer::LocalDeviceDescriptor &
checked_selected_device(const ModelState &model) {
  const auto &selected = model.devices.at(model.selected_device_index);
  const auto &inventory = *discovered_device_authorities().inventory;
  inventory.require(selected.handle, selected.id);
  return inventory.device(selected.handle);
}

bool has_cpu_weight_execution(const ModelState &model) {
  if (model.devices.empty() ||
      !vulkan_device_index(model.devices.at(model.selected_device_index).id))
    return true;
  // First-match placement makes every rule after the first ALL unreachable.
  for (const auto &rule : model.rules) {
    if (rule.kind == VULFORMER_PLACEMENT_ALL)
      break;
    if (!vulkan_device_index(model.devices.at(rule.device_index).id))
      return true;
  }
  return false;
}

bool automatic_adaptive_cpu_layers(const ModelState &model,
                                   const vulformer_service_params &params) {
  return params.kv_placement == VULFORMER_KV_PLACEMENT_ADAPTIVE &&
         model.rules.empty() && !model.chat_image_model &&
         (model.auto_balance_selected_gpus ||
          std::ranges::count_if(model.devices, [](const OwnedDevice &device) {
            return vulkan_device_index(device.id).has_value();
          }) == 1);
}

bool may_execute_cpu_weights(const ModelState &model,
                             const vulformer_service_params &params) {
  return params.kv_placement == VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD ||
         automatic_adaptive_cpu_layers(model, params) || has_cpu_weight_execution(model);
}

bool supports_chat_images(const ModelState &model) {
  if (!model.chat_image_model)
    return false;
  switch (checked_selected_device(model).kind) {
  case vulformer::LocalDeviceKind::Cpu:
    return true;
#ifdef VULFORMER_ENABLE_VULKAN
  case vulformer::LocalDeviceKind::Vulkan:
    return !has_cpu_weight_execution(model) &&
           std::count_if(model.devices.begin(), model.devices.end(),
                         [](const OwnedDevice &device) {
                           return vulkan_device_index(device.id).has_value();
                         }) == 1;
#endif
  default:
    return false;
  }
}

void commit_pending_text_locked(RequestState &owner,
                                EventState &event) noexcept {
  if (event.text_committed) {
    if (!owner.pending_tokens.empty() || !owner.pending_text_delta.empty())
      vulformer::process_fatal_invariant("native model service");
    return;
  }
  auto &result = *owner.prepared_result;
  if (event.hf_text) {
    if (event.hf_text != result.hf_text ||
        event.hf_text_offset != result.hf_text_size ||
        event.hf_text_offset > result.hf_text_written_size ||
        event.hf_text_size > result.hf_text_written_size - event.hf_text_offset)
      vulformer::process_fatal_invariant("native model service");
    result.hf_text_size += event.hf_text_size;
  } else {
    append_preallocated(result.text, event.text_delta.data(),
                        event.text_delta.size());
  }
  if (owner.pending_tokens.size() >
      result.generated_tokens.capacity() - result.generated_tokens.size())
    vulformer::process_fatal_invariant("native model service");
  result.generated_tokens.insert(result.generated_tokens.end(),
                                 owner.pending_tokens.begin(),
                                 owner.pending_tokens.end());
  owner.project_tool_stream(event);
  event.text_committed = true;
  owner.pending_tokens.clear();
  owner.pending_text_delta.clear();
}

void enqueue_event_locked(RequestState &owner, std::size_t index) noexcept {
  if (owner.event_count >= owner.event_ring.size())
    vulformer::process_fatal_invariant("native model service");
  const auto tail =
      (owner.event_head + owner.event_count) % owner.event_ring.size();
  owner.event_ring[tail] = index;
  ++owner.event_count;
  owner.changed.notify_all();
}

std::size_t prepare_text_event_locked(RequestState &owner) noexcept {
  if (owner.next_event_slot >= owner.prepared_events.size() ||
      (owner.pending_text_delta.empty() && !owner.logits_pending))
    vulformer::process_fatal_invariant("native model service");
  const auto index = owner.next_event_slot++;
  auto &event = *owner.prepared_events[index];
  event.kind = owner.logits_pending && owner.output_logits
                   ? VULFORMER_EVENT_LOGITS
                   : VULFORMER_EVENT_TEXT_DELTA;
  owner.logits_pending = false;
  event.sequence_number = owner.next_event_sequence++;
  event.text_committed = false;
  if (owner.exact_decoder) {
    auto &result = *owner.prepared_result;
    event.hf_text = owner.prepared_result->hf_text;
    event.hf_text_offset = result.hf_text_written_size;
    append_hf_text_preallocated(result, owner.pending_text_delta.data(),
                                owner.pending_text_delta.size());
    event.hf_text_size = owner.pending_text_delta.size();
    event.text_delta.clear();
  } else {
    event.hf_text.reset();
    event.hf_text_offset = 0;
    event.hf_text_size = 0;
    event.text_delta.assign(owner.pending_text_delta.data(),
                            owner.pending_text_delta.size());
  }
  event.completion_token_delta = owner.pending_tokens.size();
  event.terminal_state = VULFORMER_REQUEST_PENDING;
  event.finish_reason = VULFORMER_FINISH_NONE;
  event.usage = {};
  event.terminal_status = status(VULFORMER_STATUS_OK);
  return index;
}

void native_bind_identity(void *context, std::uint64_t identity) noexcept {
  try {
    auto &owner = *static_cast<RequestState *>(context);
    // O(1) scalar identity binding under request metadata ownership. No ID
    // strings, allocation, callbacks, nested locks or completion waits here.
    std::lock_guard lock(owner.mutex);
    if (!identity || (owner.identity && owner.identity != identity))
      vulformer::process_fatal_invariant("native model service");
    owner.identity = identity;
    owner.bind_tool_stream_identity(identity);
  } catch (...) {
    vulformer::process_fatal_invariant("native model service");
  }
}

vulformer::ChatTokenLogits rank_chat_logits(std::span<const float> row) noexcept {
  vulformer::ChatTokenLogits ranked;
  for (std::size_t index = 0; index < row.size(); ++index) {
    const float score = row[index];
    if (!std::isfinite(score)) {
      ++ranked.nonfinite_count;
      continue;
    }
    auto &candidates = ranked.candidates;
    if (ranked.count == candidates.size() && score <= candidates.back().score)
      continue;
    ranked.count = std::min(ranked.count + 1, candidates.size());
    auto slot = ranked.count - 1;
    // Visit token IDs in ascending order and keep earlier IDs on ties.
    while (slot && score > candidates[slot - 1].score) {
      candidates[slot] = candidates[slot - 1];
      --slot;
    }
    candidates[slot] = {static_cast<vulformer_token>(index), score};
  }
  return ranked;
}

// Populate admission-prepared storage before the token callback publishes
// the event. The Web mode scans the row outside the request metadata lock.
void native_capture_logits(void *context, std::int64_t token,
                           std::span<const float> row) noexcept {
  auto &owner = *static_cast<RequestState *>(context);
  const auto ranked = owner.output_top_logits ? rank_chat_logits(row)
                                             : vulformer::ChatTokenLogits{};
  std::lock_guard lock(owner.mutex);
  if (owner.stream_discarded || owner.cancelling)
    return;
  if ((!owner.output_logits && !owner.output_top_logits) || owner.logits_pending ||
      owner.next_event_slot >= owner.prepared_events.size())
    vulformer::process_fatal_invariant("native logit event preparation state");
  auto &event = *owner.prepared_events[owner.next_event_slot];
  if (owner.output_logits) {
    if (row.size() != event.logits.size())
      vulformer::process_fatal_invariant("native logit event vocabulary shape");
    std::copy(row.begin(), row.end(), event.logits.begin());
  } else {
    if (!event.top_logits)
      vulformer::process_fatal_invariant("native ranked logit event storage");
    *event.top_logits = ranked;
  }
  event.generation_step = owner.next_logit_step++;
  event.logit_position = owner.prompt_tokens.size() - 1 + event.generation_step;
  event.selected_token = static_cast<vulformer_token>(token);
  if (event.top_logits) {
    event.top_logits->step = event.generation_step;
    event.top_logits->position = event.logit_position;
    event.top_logits->selected = event.selected_token;
  }
  owner.logits_pending = true;
}

// Called only on a detected decoder publication fault, with owner.mutex held.
// Work is O(1) metadata plus bounded token/byte tails, with no allocation,
// decoding, other serving lock, callback or completion wait before reporting.
[[noreturn]] void fatal_native_decoder_progress(
    const RequestState &owner, const char *phase,
    std::optional<std::int64_t> token = std::nullopt,
    vulformer::SourceLocation location = vulformer::SourceLocation::current()) noexcept {
  constexpr std::size_t kTokenTailCount = 16;
  constexpr std::size_t kByteTailCount = 64;
  const auto &decoder = *owner.exact_decoder;
  const auto &result = *owner.prepared_result;
  const auto token_tail = [&](const char *label, const auto &tokens) {
    const auto begin = tokens.size() > kTokenTailCount
        ? tokens.size() - kTokenTailCount : 0;
    std::fprintf(stderr, " %s_begin=%zu %s=[", label, begin, label);
    for (auto index = begin; index < tokens.size(); ++index)
      std::fprintf(stderr, "%s%lld", index == begin ? "" : ",",
                   static_cast<long long>(tokens[index]));
    std::fputc(']', stderr);
  };
  const auto byte_tail = [&](const char *label, std::string_view text) {
    const auto begin = text.size() > kByteTailCount ? text.size() - kByteTailCount : 0;
    std::fprintf(stderr, " %s_begin=%zu %s=", label, begin, label);
    for (const unsigned char byte : text.substr(begin))
      std::fprintf(stderr, "%02x", static_cast<unsigned>(byte));
  };
  const auto published_available = result.hf_text &&
      result.hf_text_size <= result.hf_text->size();
  std::fprintf(stderr, "NATIVE_DECODER_FAILURE phase=%s request=%llu token_present=%d token=%lld",
               phase, static_cast<unsigned long long>(owner.identity), bool(token),
               static_cast<long long>(token.value_or(-1)));
  token_tail("committed_tokens", result.generated_tokens);
  token_tail("pending_tokens", owner.pending_tokens);
  byte_tail("official_tail_hex", decoder.official_text());
  byte_tail("stable_tail_hex", decoder.stable_text());
  if (published_available)
    byte_tail("published_tail_hex",
              std::string_view(result.hf_text->data(), result.hf_text_size));
  std::fprintf(stderr, " published_tail_available=%d\n", published_available);
  const std::array context{
      vulformer::ProcessFatalContextValue{"request", owner.identity},
      vulformer::ProcessFatalContextValue{"decoder_generation", decoder.generation()},
      vulformer::ProcessFatalContextValue{"stable_bytes", decoder.stable_text().size()},
      vulformer::ProcessFatalContextValue{"official_bytes", decoder.official_text().size()},
      vulformer::ProcessFatalContextValue{"exact_source_bytes", owner.exact_source_bytes},
      vulformer::ProcessFatalContextValue{"result_text_bytes", result.hf_text_size},
      vulformer::ProcessFatalContextValue{"result_written_bytes", result.hf_text_written_size},
      vulformer::ProcessFatalContextValue{"result_token_count", result.generated_tokens.size()},
      vulformer::ProcessFatalContextValue{"pending_token_count", owner.pending_tokens.size()},
      vulformer::ProcessFatalContextValue{"pending_text_bytes", owner.pending_text_delta.size()},
      vulformer::ProcessFatalContextValue{"event_count", owner.event_count},
      vulformer::ProcessFatalContextValue{"event_capacity", owner.event_ring.size()},
      vulformer::ProcessFatalContextValue{"next_event_slot", owner.next_event_slot},
      vulformer::ProcessFatalContextValue{"blocked_event", owner.blocked_event.has_value()},
      vulformer::ProcessFatalContextValue{"blocked_event_slot", owner.blocked_event.value_or(0)},
      vulformer::ProcessFatalContextValue{"streaming", owner.streaming},
      vulformer::ProcessFatalContextValue{"stream_discarded", owner.stream_discarded},
      vulformer::ProcessFatalContextValue{"cancelling", owner.cancelling}};
  vulformer::process_fatal_invariant_with_context(
      "native stable decoder text is shorter than published byte count", context, location);
}

// The tokenizer preserves U+0000. Native API text represents it as U+FFFD.
// Track consumed tokenizer bytes independently from expanded result bytes and
// from whether an already prepared stream event has reached the reader.
void prepare_exact_text_delta(RequestState &owner, const char *phase,
                              std::optional<std::int64_t> token = std::nullopt) noexcept {
  const auto stable = owner.exact_decoder->stable_text();
  if (stable.size() < owner.exact_source_bytes)
    fatal_native_decoder_progress(owner, phase, token);
  auto suffix = stable.substr(owner.exact_source_bytes);
  auto &delta = owner.pending_text_delta;
  delta.clear();
  while (!suffix.empty()) {
    const auto nul = suffix.find('\0');
    const auto literal = suffix.substr(0, nul);
    append_preallocated(delta, literal.data(), literal.size());
    if (nul == suffix.npos) break;
    append_replacement_character(delta);
    suffix.remove_prefix(nul + 1);
  }
  owner.exact_source_bytes = stable.size();
}

bool native_publish_token(void *context, std::uint64_t identity,
                          std::int64_t token) noexcept {
  try {
    auto &owner = *static_cast<RequestState *>(context);
    // Protect decoder/event commit. Typed projection adds O(B*K + D) work:
    // B newly committed bytes, K prepared name candidates, D copied derived
    // bytes. Reasoning-only output checks E stop IDs in O(log E).
    // Its storage is prepared; existing decoder cost is unmeasured here.
    // No user callback/wait; opt-in prefill tracing below can perform stderr
    // I/O.
    std::lock_guard lock(owner.mutex);
    const bool publish_stream = owner.streaming && !owner.stream_discarded;
    if (owner.identity != identity || request_is_terminal(owner) ||
        (publish_stream && owner.blocked_event))
      vulformer::process_fatal_invariant("native model service");
    if (token < 0 ||
        static_cast<std::uint64_t>(token) >=
            owner.service->model->tokenizer_vocabulary_size ||
        (owner.service->model->exact_tokenizer &&
         !owner.service->model->tokenizer->contains_exact_token(
             static_cast<int>(token)))) {
      const std::array context{
          vulformer::ProcessFatalContextValue{"request", identity},
          vulformer::ProcessFatalContextValue{"token", static_cast<std::uint64_t>(token)},
          vulformer::ProcessFatalContextValue{"tokenizer_vocabulary",
              owner.service->model->tokenizer_vocabulary_size}};
      vulformer::process_fatal_invariant_with_context(
          "native model service selected an undecodable token", context);
    }
    if (owner.prefill_trace && !owner.first_token_traced) {
      owner.first_token_traced = true;
      const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
      vulformer::emit_diagnostic_printf(
        "PREF stage=first_token_published steady_ns=%lld client=%s "
                   "native=%llu\n",
                   static_cast<long long>(now), owner.client_request_id.c_str(),
                   static_cast<unsigned long long>(identity));
    }
    if (auto *constraint = owner.output_constraint()) {
      const auto bytes = constraint->acknowledge_publication(token);
      if (bytes.empty())
        owner.pending_text_delta.clear();
      else
        owner.pending_text_delta.assign(bytes.data(), bytes.size());
    } else if (owner.exact_decoder) {
      // Keep reasoning delimiters for projection. The request's EOS belongs
      // to the token result and retained history, with no display bytes.
      const bool reasoning_eos =
          owner.tool_binding() && owner.maximum_tool_calls() == 0 &&
          owner.service->model->eos_token_ids.contains(token);
      if (!reasoning_eos)
        owner.exact_decoder->append(static_cast<int>(token));
      prepare_exact_text_delta(owner, "token_append", token);
    } else {
      owner.incremental_decoder.append(
          owner.service->model
              ->decoded_token_bytes[static_cast<std::size_t>(token)],
          &owner.pending_text_delta, append_native_utf8_emission);
    }
    if (!publish_stream) {
      auto &result = *owner.prepared_result;
      if (result.generated_tokens.size() == result.generated_tokens.capacity())
        vulformer::process_fatal_invariant("native model service");
      result.generated_tokens.push_back(static_cast<vulformer_token>(token));
      if (owner.exact_decoder) {
        append_hf_text_preallocated(result, owner.pending_text_delta.data(),
                                    owner.pending_text_delta.size());
        result.hf_text_size += owner.pending_text_delta.size();
      } else {
        append_preallocated(result.text, owner.pending_text_delta.data(),
                            owner.pending_text_delta.size());
      }
      owner.pending_text_delta.clear();
      return true;
    }
    if (owner.pending_tokens.size() == owner.pending_tokens.capacity())
      vulformer::process_fatal_invariant("native model service");
    owner.pending_tokens.push_back(static_cast<vulformer_token>(token));
    if (owner.pending_text_delta.empty() && !owner.logits_pending)
      return true;
    const auto index = prepare_text_event_locked(owner);
    if (owner.event_count == owner.event_ring.size()) {
      owner.blocked_event = index;
      // The existing request condition also exposes backpressure to
      // deterministic lifecycle tests; ordinary consumers still select their
      // own predicate.
      owner.changed.notify_all();
      return false;
    }
    commit_pending_text_locked(owner, *owner.prepared_events[index]);
    enqueue_event_locked(owner, index);
    return true;
  } catch (...) {
    const std::array context{
        vulformer::ProcessFatalContextValue{"request", identity},
        vulformer::ProcessFatalContextValue{"token_bits", static_cast<std::uint64_t>(token)}};
    vulformer::process_fatal_current_exception("native token publication", context);
  }
}

void native_publish_terminal(
    void *context,
    const std::shared_ptr<const vulformer::ProductionEngineResult>
        &terminal) noexcept {
  try {
    auto &owner = *static_cast<RequestState *>(context);
    // O(generated tokens + canonical bytes), or O(hidden width) for numerical
    // terminal materialization and its two-row CPU projection. No GPU wait is
    // performed under this request lock; tool profile
    // JSON construction below explicitly releases this metadata lock.
    std::unique_lock lock(owner.mutex);
    if (!terminal || request_is_terminal(owner) || owner.terminal)
      vulformer::process_fatal_invariant("native model service");
    owner.terminal = terminal;
    const auto &constraint = owner.output_constraint();
    const auto stats = constraint ? constraint->statistics()
                                  : vulformer::constraints::RequestConstraint::Statistics{};
    if (constraint)
      owner.service->record_constraint_terminal(stats);
    if (owner.prefill_trace) {
      const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
      vulformer::emit_diagnostic_printf(
        "PREF stage=terminal steady_ns=%lld client=%s native=%llu "
                   "cancelled=%d reused_kv_tokens=%zu completion_tokens=%zu "
                   "constraint_queries=%llu constraint_inspected_tokens=%llu "
                   "constraint_callback_ns=%llu\n",
                   static_cast<long long>(now), owner.client_request_id.c_str(),
                   static_cast<unsigned long long>(owner.identity),
                   terminal->cancelled ? 1 : 0, terminal->reused_prompt_tokens,
                   terminal->generated_token_ids.size(),
                   static_cast<unsigned long long>(stats.queries),
                   static_cast<unsigned long long>(stats.inspected_tokens),
                   static_cast<unsigned long long>(stats.callback_nanoseconds));
    }
    auto &result = *owner.prepared_result;
    const bool cancelled = terminal->cancelled;
    const bool constraint_failed =
        !cancelled &&
        terminal->stop_reason ==
            vulformer::GreedyGenerationStopReason::OutputConstraintFailure;
    if (constraint_failed && !owner.output_constraint())
      vulformer::process_fatal_invariant(
          "native constraint terminal ownership");
    std::uint64_t terminal_completion_delta = 0;
    if (cancelled) {
      if (!owner.streaming) {
        result.generated_tokens.clear();
        if (result.hf_text) {
          result.hf_text_size = 0;
          result.hf_text_written_size = 0;
        } else {
          result.text.clear();
        }
        owner.exact_source_bytes = 0;
      }
      owner.pending_tokens.clear();
      owner.pending_text_delta.clear();
      owner.incremental_decoder.reset();
      if (owner.blocked_event) {
        owner.prepared_events[*owner.blocked_event].reset();
        owner.blocked_event.reset();
      }
    } else if (owner.task_kind == VULFORMER_TASK_EMBEDDING) {
      const auto &hidden = terminal->normalized_hidden_states;
      if (!hidden.is_valid() || result.embedding.empty() ||
          hidden.desc().shape.empty() || hidden.desc().shape.back() <= 0)
        vulformer::process_fatal_invariant("native embedding output geometry");
      const auto width = static_cast<std::size_t>(hidden.desc().shape.back());
      const auto elements = hidden.desc().element_count;
      if (result.embedding.size() > width || elements < width || elements % width)
        vulformer::process_fatal_invariant("native embedding output dimensions");
      vulformer::load_cpu_activation_range(
          vulformer::ModelExecutionTensorBinding::input(hidden),
          elements - width, result.embedding);
      if (owner.normalize_embedding) {
        double squared = 0;
        for (const auto value : result.embedding) squared += double(value) * value;
        constexpr double minimum_norm = 1e-12;
        const auto norm = std::max(std::sqrt(squared), minimum_norm);
        for (auto &value : result.embedding) value = static_cast<float>(value / norm);
      }
    } else if (owner.task_kind == VULFORMER_TASK_RERANKING) {
      const auto &hidden = terminal->normalized_hidden_states;
      const auto width = owner.relevance_hidden.size();
      if (!hidden.is_valid() || !width || hidden.desc().element_count < width ||
          hidden.desc().element_count % width ||
          !owner.service->model->relevance_profile)
        vulformer::process_fatal_invariant("native reranking output geometry");
      vulformer::load_cpu_activation_range(
          vulformer::ModelExecutionTensorBinding::input(hidden),
          hidden.desc().element_count - width, owner.relevance_hidden);
      const auto score = owner.service->model->relevance_profile->score(
          owner.relevance_hidden);
      result.reranking.no_logit = score.no_logit;
      result.reranking.yes_logit = score.yes_logit;
      result.reranking.score = score.probability;
    } else if (constraint_failed) {
      // Retain successful tokens without flushing unapproved decoder bytes.
      if (owner.pending_tokens.size() >
          result.generated_tokens.capacity() - result.generated_tokens.size())
        vulformer::process_fatal_invariant(
            "native constraint terminal capacity");
      result.generated_tokens.insert(result.generated_tokens.end(),
                                     owner.pending_tokens.begin(),
                                     owner.pending_tokens.end());
      terminal_completion_delta = owner.pending_tokens.size();
      owner.pending_tokens.clear();
      owner.pending_text_delta.clear();
    } else if (owner.output_constraint()) {
      // Every successful terminal byte was already approved and published;
      // never append a second canonical decode or flush an unapproved suffix.
      if (!owner.constraint_decoder_can_end() ||
          !owner.pending_text_delta.empty())
        vulformer::process_fatal_invariant(
            "native constraint terminal decoder");
      if (owner.pending_tokens.size() >
          result.generated_tokens.capacity() - result.generated_tokens.size())
        vulformer::process_fatal_invariant(
            "native constraint terminal capacity");
      result.generated_tokens.insert(result.generated_tokens.end(),
                                     owner.pending_tokens.begin(),
                                     owner.pending_tokens.end());
      terminal_completion_delta = owner.pending_tokens.size();
      owner.pending_tokens.clear();
    } else if (owner.streaming && !owner.stream_discarded) {
      if (owner.exact_decoder) {
        owner.exact_decoder->finish();
        prepare_exact_text_delta(owner, "stream_finish");
      } else {
        owner.incremental_decoder.finish(&owner.pending_text_delta,
                                         append_native_utf8_emission);
      }
      if (!owner.pending_text_delta.empty() && owner.blocked_event) {
        auto &blocked = *owner.prepared_events[*owner.blocked_event];
        if (owner.exact_decoder) {
          if (blocked.hf_text != result.hf_text ||
              blocked.hf_text_offset > result.hf_text_written_size ||
              blocked.hf_text_size !=
                  result.hf_text_written_size - blocked.hf_text_offset)
            vulformer::process_fatal_invariant("native model service");
          append_hf_text_preallocated(result, owner.pending_text_delta.data(),
                                      owner.pending_text_delta.size());
          blocked.hf_text_size += owner.pending_text_delta.size();
        } else {
          append_preallocated(blocked.text_delta,
                              owner.pending_text_delta.data(),
                              owner.pending_text_delta.size());
        }
        blocked.completion_token_delta = owner.pending_tokens.size();
        owner.pending_text_delta.clear();
      } else if (!owner.pending_text_delta.empty()) {
        const auto index = prepare_text_event_locked(owner);
        if (owner.event_count == owner.event_ring.size()) {
          owner.blocked_event = index;
        } else {
          commit_pending_text_locked(owner, *owner.prepared_events[index]);
          enqueue_event_locked(owner, index);
        }
      }
      if (owner.blocked_event) {
        commit_pending_text_locked(
            owner, *owner.prepared_events[*owner.blocked_event]);
      } else if (!owner.pending_tokens.empty()) {
        if (owner.pending_tokens.size() >
            result.generated_tokens.capacity() - result.generated_tokens.size())
          vulformer::process_fatal_invariant("native model service");
        result.generated_tokens.insert(result.generated_tokens.end(),
                                       owner.pending_tokens.begin(),
                                       owner.pending_tokens.end());
        terminal_completion_delta = owner.pending_tokens.size();
        owner.pending_tokens.clear();
      }
    } else if (!owner.exact_decoder) {
      if (owner.stream_discarded) {
        result.generated_tokens.clear();
        result.text.clear();
      }
      vulformer::text::utf8::IncrementalDecoder decoder;
      for (const auto generated : terminal->generated_token_ids) {
        if (generated < 0 ||
            static_cast<std::size_t>(generated) >=
                owner.service->model->decoded_token_bytes.size())
          vulformer::process_fatal_invariant("native model service");
        result.generated_tokens.push_back(
            static_cast<vulformer_token>(generated));
        decoder.append(
            owner.service->model
                ->decoded_token_bytes[static_cast<std::size_t>(generated)],
            &result.text, append_native_utf8_emission);
      }
      decoder.finish(&result.text, append_native_utf8_emission);
    } else {
      owner.exact_decoder->finish();
      prepare_exact_text_delta(owner, "result_finish");
      append_hf_text_preallocated(result, owner.pending_text_delta.data(),
                                  owner.pending_text_delta.size());
      result.hf_text_size = result.hf_text_written_size;
      owner.pending_text_delta.clear();
    }
    if (!cancelled &&
        result.generated_tokens.size() != terminal->generated_token_ids.size())
      vulformer::process_fatal_invariant("native model service");
    if (!cancelled && result.hf_text &&
        result.hf_text_written_size != result.hf_text_size)
      vulformer::process_fatal_invariant("native model service");
    if (cancelled &&
        result.generated_tokens.size() > terminal->generated_token_ids.size())
      vulformer::process_fatal_invariant("native model service");
    vulformer_status_t projection_status{};
    if (!cancelled && !constraint_failed && owner.tool_binding()) {
      // O(output bytes + calls), with bounded JSON allocation. Canonical bytes
      // are complete and no longer written; no terminal observation is visible
      // until this immutable projection is installed. Stream consumers may
      // retire already committed events while this metadata lock is released.
      const std::string_view canonical(result.hf_text->data(), result.hf_text_size);
      lock.unlock();
      std::shared_ptr<const NativeToolResult> projection;
      try {
        projection = std::make_shared<const NativeToolResult>(
            *owner.tool_binding(), owner.chat_tools(), canonical,
            owner.tool_call_namespace() + std::to_string(owner.identity) + "-",
            owner.maximum_tool_calls(), owner.initial_tool_reasoning());
      } catch (const vulformer::json::ReadError &error) {
        std::array<char, 256> reason{};
        std::snprintf(reason.data(), reason.size(),
                      "tool result JSON projection: %.200s", error.what());
        projection_status = status(VULFORMER_STATUS_BACKEND_ERROR, reason.data());
      } catch (...) {
        const std::array<vulformer::ProcessFatalContextValue, 3> facts{{
            {"request", owner.identity}, {"canonical_bytes", canonical.size()},
            {"profile", static_cast<uint64_t>(owner.tool_binding()->kind())}}};
        vulformer::process_fatal_current_exception("native tool result projection", facts);
      }
      if (projection_status.code && terminal->continuation)
        owner.service->engine->release_continuation(terminal->continuation);
      lock.lock();
      result.retain_tool_result(std::move(projection));
    }
    result.terminal_state =
        cancelled ? VULFORMER_REQUEST_CANCELLED
                  : (constraint_failed ? VULFORMER_REQUEST_FAILED
                                       : VULFORMER_REQUEST_SUCCEEDED);
    result.finish_reason =
        cancelled
            ? VULFORMER_FINISH_CANCELLED
            : (constraint_failed
                   ? VULFORMER_FINISH_ERROR
                   : (owner.task_kind == VULFORMER_TASK_EMBEDDING ||
                              owner.task_kind == VULFORMER_TASK_RERANKING ||
                              terminal->stop_reason ==
                                  vulformer::GreedyGenerationStopReason::
                                      EndOfSequence
                          ? VULFORMER_FINISH_STOP
                          : VULFORMER_FINISH_LENGTH));
    result.terminal_status =
        cancelled
            ? status(VULFORMER_STATUS_CANCELLED, "request was cancelled")
            : (constraint_failed ? constraint_status(*owner.output_constraint())
                                 : status(VULFORMER_STATUS_OK));
    if (projection_status.code) {
      result.terminal_state = VULFORMER_REQUEST_FAILED;
      result.finish_reason = VULFORMER_FINISH_ERROR;
      result.terminal_status = projection_status;
    } else if (result.tool_result() && result.tool_result()->has_calls() &&
               terminal->stop_reason == vulformer::GreedyGenerationStopReason::EndOfSequence)
      result.finish_reason = VULFORMER_FINISH_TOOL_CALLS;
    if (!projection_status.code) result.continuation = terminal->continuation;
    result.reused_prompt_tokens = terminal->reused_prompt_tokens;
    result.usage.prompt_tokens = terminal->prompt_token_count;
    result.usage.completion_tokens = result.generated_tokens.size();
    const auto total_tokens = vulformer::checked::try_add(
        result.usage.prompt_tokens, result.usage.completion_tokens);
    if (!total_tokens)
      vulformer::process_fatal_invariant("native model service");
    result.usage.total_tokens = total_tokens.value();
    if (owner.terminal_observation)
      vulformer::process_fatal_invariant("native model service");
    owner.terminal_observation = RequestTerminalObservation{
        result.terminal_state, result.finish_reason, result.terminal_status,
        static_cast<std::uint64_t>(result.generated_tokens.size())};
    vulformer::record_execution_diagnostic_request_terminal(owner.identity);
    owner.cancelling = false;

    if (owner.streaming && !owner.stream_discarded) {
      if (owner.next_event_slot >= owner.prepared_events.size())
        vulformer::process_fatal_invariant("native model service");
      const auto index = owner.next_event_slot++;
      auto &event = *owner.prepared_events[index];
      event.kind = VULFORMER_EVENT_TERMINAL;
      event.sequence_number = owner.next_event_sequence++;
      event.text_delta.clear();
      event.hf_text.reset();
      event.hf_text_offset = 0;
      event.hf_text_size = 0;
      event.text_committed = false;
      event.completion_token_delta = terminal_completion_delta;
      event.terminal_state = result.terminal_state;
      event.finish_reason = result.finish_reason;
      event.usage = result.usage;
      event.terminal_status = result.terminal_status;
      event.retain_tool_result(result.tool_result_owner());
      if (!cancelled && !constraint_failed && !projection_status.code)
        owner.project_tool_stream(event, true);
      if (!owner.blocked_event && owner.event_count < owner.event_ring.size())
        enqueue_event_locked(owner, index);
      else
        owner.pending_terminal_event = index;
    }
    owner.changed.notify_all();
  } catch (...) {
    vulformer::process_fatal_invariant("native model service");
  }
}

template <typename T>
bool valid_versioned_input(const T *value, std::size_t prefix) noexcept {
  return value && value->api_version == VULFORMER_API_VERSION &&
         value->struct_size >= prefix;
}

// One bounded-prefix/version publisher serves native option initializers.
// Callers supply semantic defaults; zero struct_size requests the full value.
template <class T>
void initialize_versioned_value(T *out, T value = {}) noexcept {
  if (!out) return;
  const auto declared = out->struct_size ? out->struct_size : sizeof(T);
  value.struct_size = declared;
  value.api_version = VULFORMER_API_VERSION;
  std::memcpy(out, &value, std::min(declared, sizeof(T)));
}

template <typename T>
bool valid_versioned_output(const T *value, std::size_t prefix) noexcept {
  return valid_versioned_input(value, prefix);
}

std::shared_ptr<ModelState> find_model(const vulformer_model *model) {
  std::lock_guard lock(handle_mutex);
  const auto found = models.find(model);
  return found == models.end() ? nullptr : found->second;
}

std::shared_ptr<ServiceState> find_service(const vulformer_service *service) {
  std::lock_guard lock(handle_mutex);
  const auto found = services.find(service);
  return found == services.end() ? nullptr : found->second;
}

std::shared_ptr<RequestState> find_request(const vulformer_request *request) {
  std::lock_guard lock(handle_mutex);
  const auto found = requests.find(request);
  return found == requests.end() ? nullptr : found->second;
}

std::shared_ptr<ResultState> find_result(const vulformer_result *result) {
  std::lock_guard lock(handle_mutex);
  const auto found = results.find(result);
  return found == results.end() ? nullptr : found->second;
}

std::shared_ptr<EventState> find_event(const vulformer_event *event) {
  std::lock_guard lock(handle_mutex);
  const auto found = events.find(event);
  return found == events.end() ? nullptr : found->second;
}

std::string read_text_file(const std::filesystem::path &path) {
  auto payload = vulformer::file_io::read_binary_until_stream_stop(path);
  if (!payload)
    throw std::ios_base::failure("cannot open model metadata");
  return std::move(payload).value();
}

void require_hf_assets(const std::filesystem::path &path) {
  static constexpr std::array<const char *, 2> required{
      "config.json", "tokenizer_config.json"};
  std::error_code error;
  for (const auto *name : required) {
    if (!std::filesystem::is_regular_file(path / name, error) || error)
      throw LoadFailure(VULFORMER_STATUS_MODEL_INCOMPLETE,
                        "model directory is incomplete");
  }
  if (!std::filesystem::is_regular_file(path / "tokenizer.json", error) &&
      !std::filesystem::is_regular_file(path / "tokenizer.model", error))
    throw LoadFailure(VULFORMER_STATUS_MODEL_INCOMPLETE,
                      "model directory is incomplete");
  const bool has_weights =
      std::filesystem::is_regular_file(path / "model.safetensors") ||
      std::filesystem::is_regular_file(path / "model.safetensors.index.json") ||
      std::filesystem::is_regular_file(path / "original/model.safetensors");
  if (!has_weights &&
      (std::filesystem::is_regular_file(path / "pytorch_model.bin") ||
       std::filesystem::is_regular_file(path / "pytorch_model.bin.index.json")))
    throw LoadFailure(
        VULFORMER_STATUS_UNSUPPORTED,
        "PyTorch pickle weights are unsupported; convert them to Safetensors");
  if (!has_weights)
    throw LoadFailure(VULFORMER_STATUS_MODEL_INCOMPLETE,
                      "model directory is incomplete");
}

void validate_hf_tokenizer_shape(const std::filesystem::path &path) {
  try {
    if (!std::filesystem::is_regular_file(path / "tokenizer.json")) {
      std::error_code error;
      const auto size =
          std::filesystem::file_size(path / "tokenizer.model", error);
      if (error || size == 0)
        throw std::runtime_error("model tokenizer metadata is malformed");
      return;
    }
    const auto tokenizer =
        nlohmann::json::parse(read_text_file(path / "tokenizer.json"));
    if (!tokenizer.is_object() || !tokenizer.contains("model") ||
        !tokenizer["model"].is_object() ||
        !tokenizer["model"].contains("type") ||
        !tokenizer["model"]["type"].is_string())
      throw std::runtime_error("model tokenizer metadata is malformed");
    const auto type = tokenizer["model"]["type"].get<std::string>();
    if (type != "BPE" && type != "WordLevel")
      throw LoadFailure(VULFORMER_STATUS_TOKENIZER_UNSUPPORTED,
                        "model tokenizer is unsupported");
  } catch (const LoadFailure &) {
    throw;
  } catch (const std::exception &) {
    throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                      "model tokenizer metadata is invalid");
  }
}

void validate_safetensors_dtype_file(const std::filesystem::path &path,
                                     bool allow_f16, bool allow_bf16) {
  std::ifstream input(path, std::ios::binary);
  std::array<unsigned char, 8> length_bytes{};
  if (vulformer::file_io::read_exact(
          vulformer::file_io::BorrowedSeekableInput(input),
          std::as_writable_bytes(std::span(length_bytes))) !=
      vulformer::file_io::FileReadFailure::None)
    throw LoadFailure(VULFORMER_STATUS_MODEL_INCOMPLETE,
                      "model weights are incomplete");
  const std::uint64_t length = vulformer::bytes::load_little_u64(
      std::span<const std::uint8_t, 8>(length_bytes));
  std::string header;
  const auto header_size = vulformer::checked::try_narrow<std::size_t>(length);
  const auto stream_size =
      vulformer::checked::try_narrow<std::streamsize>(length);
  if (length == 0 || !header_size || length > header.max_size() || !stream_size)
    throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                      "model weights header is invalid");
  const auto file_size = std::filesystem::file_size(path);
  if (file_size < length_bytes.size() ||
      length > file_size - length_bytes.size())
    throw LoadFailure(VULFORMER_STATUS_MODEL_INCOMPLETE,
                      "model weights are incomplete");
  header.resize(header_size.value());
  if (vulformer::file_io::read_exact(
          vulformer::file_io::BorrowedSeekableInput(input),
          std::as_writable_bytes(std::span(header))) !=
      vulformer::file_io::FileReadFailure::None)
    throw LoadFailure(VULFORMER_STATUS_MODEL_INCOMPLETE,
                      "model weights are incomplete");
  try {
    const auto metadata = vulformer::safetensors::parse_json(header, false);
    for (const auto &[name, tensor] : metadata.items()) {
      if (name == "__metadata__")
        continue;
      if (!tensor.is_object() || !tensor.contains("dtype") ||
          !tensor["dtype"].is_string())
        throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                          "model tensor metadata is invalid");
      const auto dtype = tensor["dtype"].get<std::string>();
      if (dtype != "F32" && !(allow_f16 && dtype == "F16") &&
          !(allow_bf16 && dtype == "BF16"))
        throw LoadFailure(VULFORMER_STATUS_WEIGHT_TYPE_UNSUPPORTED,
                          "model weight type is unsupported");
    }
  } catch (const LoadFailure &) {
    throw;
  } catch (const std::exception &) {
    throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                      "model weights header is invalid");
  }
}

std::set<std::filesystem::path>
indexed_weight_shards(const std::filesystem::path &directory) {
  nlohmann::json index;
  try {
    index = nlohmann::json::parse(
        read_text_file(directory / "model.safetensors.index.json"));
  } catch (const std::exception &) {
    throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                      "model weights index is invalid");
  }
  if (!index.contains("weight_map") || !index["weight_map"].is_object())
    throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                      "model weights index is invalid");
  std::set<std::filesystem::path> shards;
  for (const auto &[name, value] : index["weight_map"].items()) {
    (void)name;
    if (!value.is_string())
      throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                        "model weights index is invalid");
    const std::filesystem::path shard(value.get<std::string>());
    if (shard.empty() || shard.native().find('\0') != std::string::npos ||
        shard.is_absolute() ||
        std::any_of(shard.begin(), shard.end(),
                    [](const auto &part) { return part == ".."; }))
      throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                        "model weights index is invalid");
    shards.insert(shard.lexically_normal());
  }
  if (shards.empty())
    throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                      "model weights index is invalid");
  return shards;
}

void validate_safetensors_dtypes(const std::filesystem::path &directory,
                                 bool allow_f16, bool allow_bf16) {
  const auto single = directory / "model.safetensors";
  if (std::filesystem::is_regular_file(single)) {
    validate_safetensors_dtype_file(single, allow_f16, allow_bf16);
    return;
  }
  const auto shards = indexed_weight_shards(directory);
  for (const auto &shard : shards) {
    const auto path = directory / shard;
    if (!std::filesystem::is_regular_file(path))
      throw LoadFailure(VULFORMER_STATUS_MODEL_INCOMPLETE,
                        "model weights are incomplete");
    validate_safetensors_dtype_file(path, allow_f16, allow_bf16);
  }
}

std::string final_component(const std::filesystem::path &path) {
  auto normalized = path.lexically_normal();
  auto name = normalized.filename().string();
  if (name.empty())
    name = normalized.parent_path().filename().string();
  return name;
}

enum class DetectedKind {
  DenseGemma4,
  DenseLlama,
  SmolLM3,
  Qwen2Moe,
  DenseQwen2,
  DenseQwen3,
  DenseGemma2,
  DenseGemma3,
  Mixtral,
  LlamaMoe,
  Gemma4Moe,
  Qwen3Moe,
  Qwen3Next,
  Qwen35Dense,
  Qwen4Moe,
  GptOss,
  DeepSeekV2,
  DeepSeekV3,
  DiffusionGemma
};

std::string rejection_detail(std::string_view outlook,
                             std::string_view detail) {
  std::string result;
  result.reserve(outlook.size() + detail.size() + 2);
  result.append(outlook);
  result.append(": ");
  result.append(detail);
  return result;
}

std::string permanent_input_rejection(std::string_view detail) {
  return rejection_detail(
      "permanent rejection; unsafe, malformed, or incomplete input", detail);
}

std::string unscheduled_support_rejection(std::string_view detail) {
  return rejection_detail("support not planned; expected to remain unsupported",
                          detail);
}

std::string planned_support_rejection(std::string_view owner,
                                      std::string_view detail) {
  return rejection_detail(std::string("support planned: ") + std::string(owner),
                          detail);
}

std::string architecture_rejection(std::string_view architecture) {
  if (architecture == "vit")
    return unscheduled_support_rejection(
        "standalone ViT packages have no native inference provider");
  if (architecture == "gemma3" || architecture == "gemma3_text" ||
      architecture == "gemma4" || architecture == "gemma4_text" ||
      architecture == "mixtral" || architecture == "gemma4_moe" ||
      architecture == "qwen3_moe" || architecture == "qwen3moe" ||
      architecture == "qwen3_next" || architecture == "qwen3next" ||
      architecture == "qwen3_5" || architecture == "qwen3_5_text" || architecture == "qwen35" ||
      architecture == "gpt_oss" || architecture == "gpt-oss")
    return unscheduled_support_rejection(
        "this architecture/container combination has no production provider");
  return unscheduled_support_rejection(
      "model architecture is not on the current roadmap");
}

std::string vulkan_packed_provider_rejection(
    const vulformer::PackedGgufModelPackage &package) {
  return unscheduled_support_rejection(
      "Vulkan packed GGUF semantic provider is unavailable for " +
      package.model_config().architecture);
}

std::string vulkan_packed_provider_rejection(
    const vulformer::TransformerVulkanExecutionProfile &profile) {
  if (!vulformer::transformer_vulkan_packed_embedding_supported(profile))
    return unscheduled_support_rejection(
        "Vulkan packed token embedding representation provider is "
        "unavailable for " +
        std::string(profile.global()
                        .token_embedding.packed_binding()
                        .physical_format()));
  if (profile.packed_source())
    return vulkan_packed_provider_rejection(*profile.packed_source());
  std::set<std::string> formats;
  const auto add = [&](const vulformer::TransformerWeightParameter &weight) {
    if (weight.is_packed())
      formats.emplace(weight.packed_binding().physical_format());
  };
  add(profile.global().token_embedding);
  add(profile.global().lm_head);
  for (std::size_t layer = 0; layer < profile.config().layer_count; ++layer) {
    const auto &parameters = profile.layer(layer);
    add(parameters.query_weight);
    add(parameters.key_weight);
    if (parameters.value_weight)
      add(*parameters.value_weight);
    add(parameters.output_weight);
    add(parameters.gate_weight);
    add(parameters.up_weight);
    add(parameters.down_weight);
  }
  std::string missing;
  for (const auto &format : formats) {
    if (!missing.empty())
      missing += ", ";
    missing += format;
  }
  if (!missing.empty())
    return unscheduled_support_rejection(
        "Vulkan packed GGUF representation provider is unavailable for " +
        missing);
  return unscheduled_support_rejection(
      "Vulkan dense-model representation provider is unavailable");
}

std::string detected_feature_rejection(DetectedKind kind,
                                       std::string_view detail) {
  static_cast<void>(kind);
  return unscheduled_support_rejection(
      std::string(detail) +
      "; malformed inputs will remain permanently invalid");
}

struct Detection {
  DetectedKind kind;
  std::string format;
  std::uint64_t layer_count;
  // Preserve existing reduced-activation family compatibility for actual F32
  // sources. Packed sources choose the common binding from physical metadata.
  bool all_float32_tensors = false;
};

Detection detect_model(const std::filesystem::path &path,
                       const vulformer::gguf::Document *header = nullptr) {
  std::error_code error;
  const auto exists = std::filesystem::exists(path, error);
  // Keep inaccessible mounts/paths distinct from a genuinely missing input;
  // both retain the existing public I/O status and include the selected path.
  if (error)
    throw std::filesystem::filesystem_error("cannot inspect model path", path,
                                            error);
  if (!exists)
    throw std::filesystem::filesystem_error(
        "model path does not exist", path,
        std::make_error_code(std::errc::no_such_file_or_directory));
  const auto regular_file = std::filesystem::is_regular_file(path, error);
  if (error)
    throw std::filesystem::filesystem_error("failed to inspect model path",
                                            path, error);
  if (regular_file) {
    auto prefix = vulformer::file_io::read_prefix_at_most(path, 8);
    if (!prefix) {
      if (prefix.failure() == vulformer::file_io::FileReadFailure::Open)
        throw std::ios_base::failure("failed to open model file: " +
                                     path.string());
      throw std::ios_base::failure("failed to read model file: " +
                                   path.string());
    }
    std::array<unsigned char, 8> magic{};
    std::copy(prefix.value().begin(), prefix.value().end(), magic.begin());
    if (prefix.value().size() < magic.size()) {
      if (prefix.value().size() >= 4 &&
          std::equal(magic.begin(), magic.begin() + 4,
                     std::array<unsigned char, 4>{'G', 'G', 'U', 'F'}.begin()))
        throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                          permanent_input_rejection(
                              "invalid GGUF header: truncated GGUF version")
                              .c_str());
      throw LoadFailure(
          VULFORMER_STATUS_MODEL_INCOMPLETE,
          permanent_input_rejection("model file is incomplete").c_str());
    }
    if (std::equal(magic.begin(), magic.begin() + 4,
                   std::array<unsigned char, 4>{'G', 'G', 'U', 'F'}.begin())) {
      if (vulformer::bytes::load_little_u32(
              std::span<const std::uint8_t, 4>(magic.data() + 4, 4)) != 3)
        throw LoadFailure(
            VULFORMER_STATUS_FORMAT_VERSION_UNSUPPORTED,
            unscheduled_support_rejection("only GGUF v3 is implemented")
                .c_str());
      // The inventory has already parsed the primary shard. Keep the same
      // signature, version and family checks for both probe and native load.
      GGUFModel from_file;
      try {
        if (!header)
          from_file.load_header(path.string());
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::ios_base::failure &) {
        throw;
      } catch (const std::filesystem::filesystem_error &) {
        throw;
      } catch (const std::exception &error) {
        throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                          permanent_input_rejection(error.what()).c_str());
      }
      const auto &metadata = header ? *header : from_file;
      const auto *architecture =
          metadata.get_metadata_value<std::string>("general.architecture");
      if (!architecture)
        throw LoadFailure(
            VULFORMER_STATUS_MODEL_INVALID,
            permanent_input_rejection("GGUF architecture is missing").c_str());
      if (*architecture != "llama" && *architecture != "qwen2" &&
          *architecture != "qwen3" && *architecture != "smollm3" &&
          *architecture != "qwen2moe" && *architecture != "qwen3moe" &&
          *architecture != "deepseek2" && *architecture != "gemma2" &&
          *architecture != "gemma3" && *architecture != "gemma4" &&
          *architecture != "gpt-oss" && *architecture != "qwen3next" && *architecture != "qwen35" &&
          *architecture != "qwen4exp")
        throw LoadFailure(VULFORMER_STATUS_ARCHITECTURE_UNSUPPORTED,
                          architecture_rejection(*architecture).c_str());
      const auto layers = metadata.get_int(*architecture + ".block_count", 0);
      if (layers <= 0)
        throw LoadFailure(
            VULFORMER_STATUS_MODEL_INVALID,
            permanent_input_rejection("GGUF layer count is missing or invalid")
                .c_str());
      const bool llama_moe = *architecture == "llama" &&
                             metadata.get_int("llama.expert_count") > 0;
      const bool gemma4_moe = *architecture == "gemma4" &&
                              metadata.get_int("gemma4.expert_count") > 0;
      return {llama_moe                      ? DetectedKind::LlamaMoe
              : gemma4_moe                   ? DetectedKind::Gemma4Moe
              : *architecture == "llama"     ? DetectedKind::DenseLlama
              : *architecture == "smollm3"   ? DetectedKind::SmolLM3
              : *architecture == "qwen3moe"  ? DetectedKind::Qwen3Moe
              : *architecture == "qwen2moe"  ? DetectedKind::Qwen2Moe
              : *architecture == "qwen2"     ? DetectedKind::DenseQwen2
              : *architecture == "gemma2"    ? DetectedKind::DenseGemma2
              : *architecture == "gemma3"    ? DetectedKind::DenseGemma3
              : *architecture == "gemma4"    ? DetectedKind::DenseGemma4
              : *architecture == "qwen3next" ? DetectedKind::Qwen3Next
              : *architecture == "qwen35"    ? DetectedKind::Qwen35Dense
              : *architecture == "qwen4exp"  ? DetectedKind::Qwen4Moe
              : *architecture == "gpt-oss"   ? DetectedKind::GptOss
              : *architecture == "deepseek2" ? DetectedKind::DeepSeekV2
                                             : DetectedKind::DenseQwen3,
              "gguf", static_cast<std::uint64_t>(layers),
              std::all_of(
                  metadata.get_tensors().begin(), metadata.get_tensors().end(),
                  [](const auto &entry) { return entry.second.type == 0; })};
    }
    throw LoadFailure(
        VULFORMER_STATUS_FORMAT_UNRECOGNIZED,
        unscheduled_support_rejection(
            "model format is unrecognized; use GGUF v3 or Safetensors")
            .c_str());
  }
  const auto directory = std::filesystem::is_directory(path, error);
  if (error)
    throw std::filesystem::filesystem_error("failed to inspect model path",
                                            path, error);
  if (!directory)
    throw std::invalid_argument("model source is not a file or directory");
  const auto config_path = path / "config.json";
  if (!std::filesystem::exists(config_path, error) || error)
    throw LoadFailure(
        VULFORMER_STATUS_MODEL_INCOMPLETE,
        permanent_input_rejection("model directory is incomplete").c_str());
  nlohmann::json config;
  try {
    config = nlohmann::json::parse(read_text_file(config_path));
  } catch (const nlohmann::json::exception &) {
    throw LoadFailure(
        VULFORMER_STATUS_MODEL_INVALID,
        permanent_input_rejection("model configuration is invalid").c_str());
  }
  if (!config.contains("model_type") || !config["model_type"].is_string())
    throw LoadFailure(
        VULFORMER_STATUS_MODEL_INVALID,
        permanent_input_rejection("model architecture is missing").c_str());
  const auto type = config["model_type"].get<std::string>();
  std::uint64_t layers = 0;
  if (type == "smollm3") {
    try {
      layers =
          vulformer::resolve_transformers_4_53_0_smollm3_layer_count(config);
    } catch (const std::bad_alloc &) {
      throw;
    } catch (const std::exception &) {
      throw LoadFailure(
          VULFORMER_STATUS_MODEL_INVALID,
          permanent_input_rejection("model configuration is invalid").c_str());
    }
  } else if (type == "qwen3_5_text" || type == "qwen3_5") {
    layers = vulformer::resolve_qwen35_execution_config(config).layer_count;
  } else if (type == "qwen3_next") {
    layers = vulformer::resolve_qwen3_next_execution_config(config).layer_count;
  } else if (type == "diffusion_gemma" || type == "qwen4_moe") {
    const auto text = config.find("text_config");
    if (text == config.end() || !text->is_object())
      throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                        "model text_config is missing");
    const auto count = text->find("num_hidden_layers");
    if (count == text->end() || !count->is_number_integer() ||
        count->get<std::int64_t>() <= 0)
      throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                        "model text layer count is invalid");
    layers = count->get<std::uint64_t>();
  } else {
    if (!config.contains("num_hidden_layers") ||
        !config["num_hidden_layers"].is_number_integer())
      throw LoadFailure(
          VULFORMER_STATUS_MODEL_INVALID,
          permanent_input_rejection("model layer count is missing or invalid")
              .c_str());
    const auto signed_layers = config["num_hidden_layers"].get<std::int64_t>();
    if (signed_layers <= 0)
      throw LoadFailure(
          VULFORMER_STATUS_MODEL_INVALID,
          permanent_input_rejection("model layer count is missing or invalid")
              .c_str());
    layers = static_cast<std::uint64_t>(signed_layers);
  }
  try {
    require_hf_assets(path);
  } catch (const LoadFailure &failure) {
    if (failure.code() == VULFORMER_STATUS_UNSUPPORTED)
      throw LoadFailure(failure.code(),
                        unscheduled_support_rejection(failure.what()).c_str());
    throw LoadFailure(failure.code(),
                      permanent_input_rejection(failure.what()).c_str());
  }
  DetectedKind kind;
  if (type == "llama")
    kind = DetectedKind::DenseLlama;
  else if (type == "smollm3")
    kind = DetectedKind::SmolLM3;
  else if (type == "qwen2")
    kind = DetectedKind::DenseQwen2;
  else if (type == "qwen3")
    kind = DetectedKind::DenseQwen3;
  else if (type == "diffusion_gemma")
    kind = DetectedKind::DiffusionGemma;
  else if (type == "gemma3_text")
    kind = DetectedKind::DenseGemma3;
  else if (type == "gemma2")
    kind = DetectedKind::DenseGemma2;
  else if (type == "mixtral")
    kind = DetectedKind::Mixtral;
  else if (type == "qwen3_moe")
    kind = DetectedKind::Qwen3Moe;
  else if (type == "qwen3_next")
    kind = DetectedKind::Qwen3Next;
  else if (type == "qwen3_5_text" || type == "qwen3_5")
    kind = DetectedKind::Qwen35Dense;
  else if (type == "qwen4_moe" || type == "qwen4_moe_text")
    kind = DetectedKind::Qwen4Moe;
  else if (type == "gpt_oss")
    kind = DetectedKind::GptOss;
  else if (type == "deepseek_v2" || type == "deepseek2")
    kind = DetectedKind::DeepSeekV2;
  else if (type == "deepseek_v3" || type == "deepseek3")
    kind = DetectedKind::DeepSeekV3;
  else if (type == "gemma4_text") {
    std::uint64_t expert_count = 0;
    for (const auto *key : {"num_experts", "num_local_experts"}) {
      if (!config.contains(key) || config.at(key).is_null())
        continue;
      if (!config.at(key).is_number_integer())
        throw LoadFailure(
            VULFORMER_STATUS_MODEL_INVALID,
            permanent_input_rejection("Gemma 4 expert count is invalid")
                .c_str());
      std::uint64_t value = 0;
      if (config.at(key).is_number_unsigned()) {
        value = config.at(key).get<std::uint64_t>();
      } else {
        const auto signed_value = config.at(key).get<std::int64_t>();
        if (signed_value < 0)
          throw LoadFailure(
              VULFORMER_STATUS_MODEL_INVALID,
              permanent_input_rejection("Gemma 4 expert count is invalid")
                  .c_str());
        value = static_cast<std::uint64_t>(signed_value);
      }
      expert_count = std::max(expert_count, value);
    }
    kind =
        expert_count == 0 ? DetectedKind::DenseGemma4 : DetectedKind::Gemma4Moe;
  } else
    throw LoadFailure(VULFORMER_STATUS_ARCHITECTURE_UNSUPPORTED,
                      architecture_rejection(type).c_str());
  try {
    validate_hf_tokenizer_shape(path);
    // The DiffusionGemma loader checks the text tensor inventory in the
    // multimodal shard set, including the two independent layer scalars.
    // These role-aware loaders also consume typed non-Float32 metadata tensors.
    if (kind == DetectedKind::DiffusionGemma || kind == DetectedKind::Qwen4Moe)
      return {kind, "hf-directory", layers};
    if (kind != DetectedKind::GptOss ||
        !std::filesystem::is_regular_file(path / "original/model.safetensors"))
      validate_safetensors_dtypes(
          path,
          kind == DetectedKind::DenseLlama || kind == DetectedKind::SmolLM3 ||
              kind == DetectedKind::DenseQwen2 ||
              kind == DetectedKind::DenseQwen3 || kind == DetectedKind::Mixtral,
          kind == DetectedKind::DenseLlama || kind == DetectedKind::SmolLM3 ||
              kind == DetectedKind::DenseQwen2 ||
              kind == DetectedKind::DenseQwen3 ||
              kind == DetectedKind::DenseGemma4 ||
              kind == DetectedKind::Mixtral);
  } catch (const LoadFailure &failure) {
    if (failure.code() == VULFORMER_STATUS_MODEL_INVALID ||
        failure.code() == VULFORMER_STATUS_MODEL_INCOMPLETE)
      throw LoadFailure(failure.code(),
                        permanent_input_rejection(failure.what()).c_str());
    throw LoadFailure(failure.code(),
                      detected_feature_rejection(kind, failure.what()).c_str());
  }
  return {kind, "hf-directory", layers};
}

template <typename Config>
void assign_common_config(ModelState &state, const Config &config) {
  state.context_limit = config.maximum_sequence_length;
  state.vocabulary_size = config.vocabulary_size;
  state.layer_count = config.layer_count;
}

bool ascii(std::string_view value) {
  return std::all_of(value.begin(), value.end(), [](unsigned char byte) {
    return byte > 0 && byte <= 0x7f;
  });
}

vulformer::ModelInstanceAuthority
model_package_instance(const ModelPackage &package) {
  return std::visit(
      [](const auto &typed_package) {
        if (!typed_package)
          throw std::logic_error("loaded model package is absent");
        if constexpr (requires { typed_package->identity().model_instance; }) {
          return typed_package->identity().model_instance;
        } else {
          return typed_package->model_instance();
        }
      },
      package);
}

// Identifies one loaded model instance without inferring equality between
// separate loads from paths, metadata, or sampled source bytes.
std::string loaded_model_key(std::string_view architecture,
                             vulformer::ModelInstanceAuthority model_instance) {
  if (!model_instance.is_valid())
    throw std::logic_error("loaded model instance authority is invalid");
  return std::string(architecture) +
         ":instance:" + vulformer::model_instance_opaque_key(model_instance);
}

void run_source_load_test_hook() {
  std::function<void()> hook;
  {
    std::lock_guard lock(source_load_test_hook_mutex);
    hook = std::move(source_load_test_hook);
  }
  if (hook)
    hook();
}

void run_chat_readiness_test_hook() {
  std::function<void()> hook;
  {
    std::lock_guard lock(chat_readiness_test_hook_mutex);
    hook = std::move(chat_readiness_test_hook);
  }
  if (hook)
    hook();
}

std::shared_ptr<ModelState>
load_production_model(const std::filesystem::path &path,
                      const Detection &detected) {
  auto state = std::make_shared<ModelState>();
  state->format = detected.format;
  state->has_chat_template = false;
  const auto load_dense_family = []<typename Loader>(Loader &&loader) {
    try {
      return std::forward<Loader>(loader)();
    } catch (const LoadFailure &) {
      throw;
    } catch (const std::bad_alloc &) {
      throw;
    } catch (const std::ios_base::failure &) {
      throw;
    } catch (const vulformer::HFTokenizerUnsupported &) {
      throw;
    } catch (const vulformer::GGUFTokenizerUnsupported &) {
      throw;
    } catch (const vulformer::GGUFTokenizerInvalid &) {
      throw;
    } catch (const vulformer::PackedGgufRepresentationUnsupported &) {
      throw;
    } catch (const vulformer::PackedGgufModelInvalid &) {
      throw;
    } catch (const vulformer::ModelInstanceAuthorityExhausted &) {
      throw;
    } catch (const std::exception &error) {
      throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID, error.what());
    }
  };
  switch (detected.kind) {
  case DetectedKind::DiffusionGemma: {
    auto package =
        std::make_shared<const vulformer::diffusion_gemma::ModelPackage>(
            load_dense_family([&] {
              return vulformer::diffusion_gemma::load_model_package(path);
            }));
    state->tokenizer = std::make_shared<HFTokenizer>(
        path.string(), HFTokenizer::Admission::ExactProduction);
    state->package = package;
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::DiffusionGemma;
    state->architecture = "diffusion_gemma";
    state->display_name = final_component(path);
    assign_common_config(*state, package->config());
    break;
  }
  case DetectedKind::DenseLlama: {
    auto loaded = load_dense_family([&] {
      return detected.format == "gguf"
                 ? vulformer::load_q3_2_llama_dense_production_assets(
                       path.string())
                 : vulformer::load_hf_llama_dense_production_assets(
                       path.string());
    });
    state->package = loaded.package;
    state->tokenizer = std::move(loaded.tokenizer);
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::DenseLlama;
    state->architecture = "llama";
    state->display_name = loaded.package->identity().model_id;
    assign_common_config(*state, loaded.package->config());
    break;
  }
  case DetectedKind::SmolLM3: {
    auto loaded = load_dense_family([&] {
      return detected.format == "gguf"
                 ? vulformer::load_smollm3_gguf_production_assets(path.string())
                 : vulformer::load_smollm3_hf_production_assets(path.string());
    });
    state->package = loaded.package;
    state->tokenizer = std::move(loaded.tokenizer);
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::SmolLM3;
    state->architecture = "smollm3";
    state->display_name = loaded.package->identity().model_id;
    assign_common_config(*state, loaded.package->config());
    break;
  }
  case DetectedKind::Qwen2Moe: {
    auto loaded = load_dense_family([&] {
      return vulformer::load_qwen2_moe_gguf_production_assets(path.string());
    });
    state->package = loaded.package;
    state->tokenizer = std::move(loaded.tokenizer);
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::Qwen2Moe;
    state->architecture = "qwen2moe";
    state->display_name = loaded.package->identity().model_id;
    assign_common_config(*state, loaded.package->config());
    break;
  }
  case DetectedKind::DenseQwen2:
  case DetectedKind::DenseQwen3: {
    auto loaded =
        detected.format == "gguf"
            ? vulformer::load_dense_qwen_gguf_production_assets(path.string())
            : vulformer::load_dense_qwen_hf_production_assets(path.string());
    state->package = loaded.model;
    state->tokenizer = std::move(loaded.tokenizer);
    run_source_load_test_hook();
    const bool qwen2 = loaded.model->config().architecture ==
                       vulformer::DenseQwenArchitecture::Qwen2;
    state->kind = qwen2 ? vulformer::ProductionEngineModelKind::DenseQwen2
                        : vulformer::ProductionEngineModelKind::DenseQwen3;
    state->architecture = qwen2 ? "qwen2" : "qwen3";
    state->display_name = loaded.model->identity().model_id;
    assign_common_config(*state, loaded.model->config());
    break;
  }
  case DetectedKind::DenseGemma2:
  case DetectedKind::DenseGemma3: {
    auto loaded =
        detected.kind == DetectedKind::DenseGemma2
            ? (detected.format == "gguf"
                   ? vulformer::load_gemma2_dense_gguf_production_assets(
                         path.string())
                   : vulformer::load_gemma2_dense_hf_production_assets(
                         path.string()))
            : (detected.format == "gguf"
                   ? vulformer::load_gemma3_dense_gguf_production_assets(
                         path.string())
                   : vulformer::load_r6_2_gemma3_dense_production_assets(
                         path.string()));
    state->package = loaded.model;
    state->tokenizer = std::move(loaded.tokenizer);
    run_source_load_test_hook();
    const bool gemma2 = loaded.model->config().architecture ==
                        vulformer::GemmaDenseArchitecture::Gemma2;
    state->kind = gemma2 ? vulformer::ProductionEngineModelKind::DenseGemma2
                         : vulformer::ProductionEngineModelKind::DenseGemma3;
    state->architecture = gemma2 ? "gemma2" : "gemma3";
    state->display_name = loaded.model->identity().model_id;
    assign_common_config(*state, loaded.model->config());
    break;
  }
  case DetectedKind::LlamaMoe: {
    if (detected.all_float32_tensors) {
      auto loaded =
          vulformer::load_llama_moe_gguf_production_assets(path.string());
      state->package = loaded.model;
      state->tokenizer = std::move(loaded.tokenizer);
      state->display_name = loaded.model->identity().model_id;
      assign_common_config(*state, loaded.model->config());
    } else {
      auto loaded = load_dense_family([&] {
        return vulformer::load_routed_gguf_production_assets(path.string());
      });
      state->package = loaded.package;
      state->tokenizer = std::move(loaded.tokenizer);
      state->display_name = loaded.package->identity().model_id;
      assign_common_config(*state, loaded.package->config());
    }
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::Mixtral;
    state->architecture = "llama-moe";
    break;
  }
  case DetectedKind::Mixtral: {
    auto loaded = vulformer::load_r6_4_mixtral_production_assets(path.string());
    state->package = loaded.model;
    state->tokenizer = std::move(loaded.tokenizer);
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::Mixtral;
    state->architecture = "mixtral";
    state->display_name = loaded.model->identity().model_id;
    assign_common_config(*state, loaded.model->config());
    break;
  }
  case DetectedKind::Gemma4Moe: {
    auto loaded =
        vulformer::load_r8_2_gemma4_moe_production_assets(path.string());
    state->package = loaded.model;
    state->tokenizer = std::move(loaded.tokenizer);
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::Gemma4Moe;
    state->architecture = "gemma4-moe";
    state->display_name = loaded.model->model_id();
    assign_common_config(*state, loaded.model->config());
    break;
  }
  case DetectedKind::Qwen3Moe: {
    if (detected.format == "gguf") {
      auto loaded = load_dense_family([&] {
        return vulformer::load_routed_gguf_production_assets(path.string());
      });
      state->package = loaded.package;
      state->tokenizer = std::move(loaded.tokenizer);
      state->display_name = loaded.package->identity().model_id;
      assign_common_config(*state, loaded.package->config());
    } else {
      auto loaded =
          vulformer::load_r7_2_qwen3_moe_production_assets(path.string());
      state->package = loaded.model;
      state->tokenizer = std::move(loaded.tokenizer);
      state->display_name = loaded.model->identity().model_id;
      assign_common_config(*state, loaded.model->config());
    }
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::Qwen3Moe;
    state->architecture = "qwen3-moe";
    break;
  }
  case DetectedKind::Qwen3Next:
  case DetectedKind::Qwen35Dense: {
    const bool dense35 = detected.kind == DetectedKind::Qwen35Dense;
    auto package = std::make_shared<const vulformer::QwenHybridModelPackage>(
        detected.format == "gguf"
            ? (dense35 ? vulformer::load_qwen35_gguf_model_package(path.string())
                       : vulformer::load_qwen3_next_gguf_model_package(path.string()))
            : (dense35 ? vulformer::load_qwen35_hf_model_package(path.string())
                       : vulformer::load_qwen3_next_hf_model_package(path.string())));
    if (detected.format == "gguf") {
      GGUFModel reader;
      reader.load(package->execution->packed_source()->storage_view(), package->source_identity);
      state->tokenizer = std::make_shared<GGUFTokenizer>(reader, GGUFTokenizer::Admission::ExactProduction);
    } else {
      state->tokenizer = std::make_shared<HFTokenizer>(
          path.string(), HFTokenizer::Admission::ExactProduction);
    }
    state->package = package;
    run_source_load_test_hook();
    state->kind = dense35 ? vulformer::ProductionEngineModelKind::Qwen35Dense
                          : vulformer::ProductionEngineModelKind::Qwen3Next;
    state->architecture = dense35 ? "qwen3.5-dense" : "qwen3-next";
    state->display_name = final_component(path);
    assign_common_config(*state, package->config());
    break;
  }
  case DetectedKind::Qwen4Moe: {
    const bool gguf = detected.format == "gguf";
    auto execution = load_dense_family([&] {
      return vulformer::prepare_qwen4_moe_execution_model(
          vulformer::issue_model_instance_authority(),
          gguf ? vulformer::load_qwen4_moe_gguf_model_package(path.string())
               : vulformer::load_qwen4_moe_hf_model_package(path.string()));
    });
    if (gguf) {
      GGUFModel metadata;
      metadata.load_header(path.string());
      state->tokenizer = std::make_shared<GGUFTokenizer>(
          metadata, GGUFTokenizer::Admission::ExactProduction);
    } else {
      state->tokenizer = std::make_shared<HFTokenizer>(
          path.string(), HFTokenizer::Admission::ExactProduction);
    }
    assign_common_config(*state, execution->config());
    state->package = std::move(execution);
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::Qwen4Moe;
    state->architecture = "qwen4-moe";
    state->display_name = final_component(path);
    break;
  }
  case DetectedKind::GptOss: {
    auto loaded = vulformer::load_r3_2_gpt_oss_production_assets(path.string());
    state->package = loaded.model;
    state->tokenizer = std::move(loaded.tokenizer);
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::GptOss;
    state->architecture = "gpt-oss";
    state->display_name = loaded.model->identity().model_id;
    assign_common_config(*state, loaded.model->config());
    break;
  }
  case DetectedKind::DeepSeekV2: {
    auto loaded =
        detected.format == "gguf"
            ? vulformer::load_deepseek_v2_gguf_production_assets(path.string())
            : vulformer::load_r10_1b_deepseek_v2_production_assets(
                  path.string());
    state->package = loaded.model;
    state->tokenizer = std::move(loaded.tokenizer);
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::DeepSeekV2;
    state->architecture = "deepseek-v2";
    state->display_name = loaded.model->identity().model_id;
    assign_common_config(*state, loaded.model->config());
    break;
  }
  case DetectedKind::DeepSeekV3: {
    auto loaded =
        vulformer::load_r10_2b_deepseek_v3_production_assets(path.string());
    state->package = loaded.model;
    state->tokenizer = std::move(loaded.tokenizer);
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::DeepSeekV3;
    state->architecture = "deepseek-v3";
    state->display_name = loaded.model->identity().model_id;
    assign_common_config(*state, loaded.model->config());
    break;
  }
  case DetectedKind::DenseGemma4: {
    if (std::filesystem::is_directory(path)) {
      auto loaded =
          vulformer::load_production_gemma4_dense_model_package(path.string());
      if (loaded.status != vulformer::Gemma4DenseLoadStatus::Supported ||
          !loaded.package)
        throw std::runtime_error(loaded.reason);
      state->package = loaded.package;
      auto tokenizer = std::make_shared<HFTokenizer>(
          path.string(), HFTokenizer::Admission::ExactProduction);
      state->tokenizer = std::move(tokenizer);
    } else {
      auto loaded = vulformer::load_production_gemma4_dense_gguf(path.string());
      state->package = loaded.package;
      state->tokenizer = std::move(loaded.tokenizer);
      state->dense_gemma4_gguf = std::move(loaded.packed_source);
    }
    run_source_load_test_hook();
    state->kind = vulformer::ProductionEngineModelKind::DenseGemma4;
    state->architecture = "gemma4";
    const auto &package =
        std::get<std::shared_ptr<const vulformer::Gemma4DenseModelPackage>>(
            state->package);
    state->display_name = package->identity().model_id;
    assign_common_config(*state, package->config());
    break;
  }
  }
  if (detected.format == "gguf") {
    GGUFModel metadata;
    metadata.load_header(path.string());
    state->sampling_defaults = vulformer::read_gguf_sampling_defaults(metadata);
  } else {
    state->sampling_defaults = vulformer::read_hf_sampling_defaults(path);
  }
  state->model_key = loaded_model_key(state->architecture,
                                      model_package_instance(state->package));
  if (!state->tokenizer)
    throw std::runtime_error("validated tokenizer construction failed");
  const auto vocabulary = state->tokenizer->get_vocab_size();
  if (vocabulary <= 0 ||
      static_cast<std::uint64_t>(vocabulary) > state->vocabulary_size)
    throw std::runtime_error("validated tokenizer vocabulary is invalid");
  state->tokenizer_vocabulary_size = static_cast<std::uint64_t>(vocabulary);
  state->exact_tokenizer = state->tokenizer->owns_exact_semantics();
  if (state->exact_tokenizer) {
    state->maximum_decoded_token_bytes =
        state->tokenizer->maximum_decoded_bytes_per_token();
    for (const int token : state->tokenizer->exact_eos_ids())
      state->eos_token_ids.insert(token);
    for (const int token : state->tokenizer->exact_suppressed_ids())
      state->suppressed_token_ids.insert(token);
  } else {
    state->decoded_token_bytes.reserve(static_cast<std::size_t>(vocabulary));
    for (int token = 0; token < vocabulary; ++token) {
      auto piece = state->tokenizer->decode(0, token);
      state->maximum_decoded_token_bytes =
          std::max(state->maximum_decoded_token_bytes, piece.size());
      state->decoded_token_bytes.push_back(std::move(piece));
      if (state->tokenizer->is_eos(token))
        state->eos_token_ids.insert(token);
    }
  }
  if (state->maximum_decoded_token_bytes == 0 || state->eos_token_ids.empty())
    throw std::runtime_error(
        "validated tokenizer generation metadata is invalid");
  const auto maximum_utf8_text_bytes = vulformer::checked::try_multiply(
      state->maximum_decoded_token_bytes, std::size_t{3});
  if (!maximum_utf8_text_bytes)
    throw std::runtime_error(
        "validated tokenizer decoded-text bound overflows");
  state->maximum_utf8_text_bytes_per_token =
      state->exact_tokenizer ? state->maximum_decoded_token_bytes
                             : maximum_utf8_text_bytes.value();
  auto chat_template = state->tokenizer->get_chat_template();
  state->has_chat_template = !chat_template.empty();
  if (state->has_chat_template && state->exact_tokenizer) {
    auto tokenizer_source = state->tokenizer->loaded_semantic_identity();
    if (tokenizer_source.empty())
      tokenizer_source = state->model_key + "\n" + std::to_string(vocabulary);
    const auto tokenizer_digest =
        tokenizer_source.starts_with("sha256:")
            ? tokenizer_source
            : vulformer::templarity_sha256_identity(tokenizer_source);
    state->chat_facts = vulformer::TemplarityChatModelFacts{
        std::move(chat_template),
        "urn:templarity:tokenizer:" + tokenizer_digest,
        state->tokenizer->chat_template_special_tokens(),
        {}};
    state->chat_facts->expected_template_hash =
        vulformer::templarity_sha256_identity(state->chat_facts->raw_template);
    const auto chat_semantics =
        vulformer::templarity_chat_semantic_identity(*state->chat_facts);
    state->model_key += ":chat:" + chat_semantics;
  }
  if (state->kind != vulformer::ProductionEngineModelKind::DeepSeekV2 &&
      state->kind != vulformer::ProductionEngineModelKind::DeepSeekV3) {
    const auto execution = common_execution_model(state->package);
    if (execution)
      state->relevance_profile = vulformer::Qwen3RelevanceProfile::bind(
          *state->tokenizer, execution->global().lm_head,
          execution->config().final_logit_softcap);
  }
  return state;
}

std::optional<Gemma4ChatImageModel>
diffusion_gemma_image_model(const ModelState &model) {
  if (!model.chat_facts)
    return std::nullopt;
  const auto &root = model.source_path;
  const auto processor_path = root / "processor_config.json";
  if (!std::filesystem::is_regular_file(processor_path))
    return std::nullopt;
  const auto processor = nlohmann::json::parse(read_text_file(processor_path));
  const auto vision = processor.find("image_processor");
  if (vision == processor.end() || !vision->is_object())
    return std::nullopt;
  const auto shape =
      nlohmann::json::parse(read_text_file(root / "config.json"));
  const auto &geometry = shape.at("vision_config");
  if (vision->value("image_processor_type", "") != "Gemma4ImageProcessor" ||
      vision->value("do_normalize", false) ||
      !vision->value("do_rescale", true) || !vision->value("do_resize", true) ||
      vision->value("resample", 3) != 3 || // Pillow BICUBIC
      std::abs(vision->value("rescale_factor", 1.0 / 255.0) - 1.0 / 255.0) >
          std::numeric_limits<float>::epsilon() ||
      vision->at("patch_size") != geometry.at("patch_size") ||
      vision->at("pooling_kernel_size") != geometry.at("pooling_kernel_size") ||
      shape.at("text_config")
              .value("use_bidirectional_attention", nlohmann::json(nullptr)) !=
          "vision")
    return std::nullopt;
  const auto soft_tokens = vision->value("max_soft_tokens", 0);
  if (soft_tokens <= 0 ||
      static_cast<std::size_t>(soft_tokens) >= model.context_limit)
    return std::nullopt;
  const auto placeholder = shape.at("image_token_id").get<int>();
  const auto begin = shape.at("boi_token_id").get<int>();
  const auto end = shape.at("eoi_token_id").get<int>();
  for (const auto marker : {placeholder, begin, end})
    if (marker < 0 ||
        static_cast<std::size_t>(marker) >= model.tokenizer_vocabulary_size ||
        !model.tokenizer->token_is_special(marker))
      return std::nullopt;
  const auto encoded = model.tokenizer->encode_chat_template(
      std::string(kGemma4ImagePlaceholder), false);
  if (encoded.size() != 1 || encoded.front() != placeholder)
    return std::nullopt;
  return Gemma4ChatImageModel{
      root.string(), {},  placeholder,
      begin,         end, static_cast<std::size_t>(soft_tokens)};
}

std::shared_ptr<ModelState>
load_production_model_with_outlook(const std::filesystem::path &path,
                                   const Detection &detected) {
  try {
    return load_production_model(path, detected);
  } catch (const vulformer::ModelInstanceAuthorityExhausted &) {
    throw;
  } catch (const std::bad_alloc &) {
    throw;
  } catch (const std::ios_base::failure &) {
    throw;
  } catch (const std::filesystem::filesystem_error &) {
    throw;
  } catch (const vulformer::HFTokenizerUnsupported &error) {
    throw LoadFailure(VULFORMER_STATUS_TOKENIZER_UNSUPPORTED, error.what());
  } catch (const vulformer::GGUFTokenizerUnsupported &error) {
    throw LoadFailure(VULFORMER_STATUS_TOKENIZER_UNSUPPORTED, error.what());
  } catch (const vulformer::GGUFTokenizerInvalid &error) {
    throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                      permanent_input_rejection(error.what()).c_str());
  } catch (const vulformer::PackedGgufRepresentationUnsupported &error) {
    throw LoadFailure(
        VULFORMER_STATUS_WEIGHT_TYPE_UNSUPPORTED,
        (detected.kind == DetectedKind::GptOss
             ? planned_support_rejection(
                   "GPT-OSS retained GGUF expert provider extension",
                   error.what())
             : unscheduled_support_rejection(error.what()))
            .c_str());
  } catch (const vulformer::PackedGgufModelInvalid &error) {
    throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                      permanent_input_rejection(error.what()).c_str());
  } catch (const vulformer::Qwen3MoeInvalid &error) {
    throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                      permanent_input_rejection(error.what()).c_str());
  } catch (const vulformer::Qwen3MoeUnsupported &error) {
    throw LoadFailure(VULFORMER_STATUS_UNSUPPORTED,
                      unscheduled_support_rejection(error.what()).c_str());
  } catch (const vulformer::DeepSeekV2Invalid &error) {
    throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                      permanent_input_rejection(error.what()).c_str());
  } catch (const vulformer::DeepSeekV2Unsupported &error) {
    throw LoadFailure(VULFORMER_STATUS_UNSUPPORTED,
                      unscheduled_support_rejection(error.what()).c_str());
  } catch (const vulformer::DeepSeekV3Invalid &error) {
    throw LoadFailure(VULFORMER_STATUS_MODEL_INVALID,
                      permanent_input_rejection(error.what()).c_str());
  } catch (const vulformer::DeepSeekV3Unsupported &error) {
    throw LoadFailure(VULFORMER_STATUS_UNSUPPORTED,
                      unscheduled_support_rejection(error.what()).c_str());
  } catch (const LoadFailure &failure) {
    throw LoadFailure(
        failure.code(),
        detected_feature_rejection(detected.kind, failure.what()).c_str());
  } catch (const std::exception &error) {
    throw LoadFailure(
        VULFORMER_STATUS_MODEL_INVALID,
        detected_feature_rejection(detected.kind, error.what()).c_str());
  }
}

void rebuild_option_views(ModelState &model) {
  model.device_views.clear();
  model.device_views.reserve(model.devices.size());
  for (const auto &device : model.devices) {
    vulformer_device_selection value{};
    value.struct_size = sizeof(value);
    value.api_version = VULFORMER_API_VERSION;
    value.device_id = view(device.id);
    value.memory_limit_bytes = device.memory_limit;
    value.required = device.required;
    model.device_views.push_back(value);
  }
  model.rule_views.clear();
  model.rule_views.reserve(model.rules.size());
  for (const auto &rule : model.rules) {
    vulformer_tensor_placement_rule value{};
    value.struct_size = sizeof(value);
    value.api_version = VULFORMER_API_VERSION;
    value.target_kind = rule.kind;
    value.layer_begin = rule.layer_begin;
    value.layer_end = rule.layer_end;
    value.tensor_name_prefix = view(rule.prefix);
    value.device_selection_index = rule.device_index;
    value.expert_begin = rule.expert_begin;
    value.expert_end = rule.expert_end;
    model.rule_views.push_back(value);
  }
}

// Loaded generation packages share this capability owner. A task bit is
// enabled only with its native numerical/result path; future kind declarations
// never advertise execution. CHAT additionally needs the loaded template.
vulformer_task_capability_bits model_task_capabilities(const ModelState &model) {
  const bool forward_head =
      model.kind != vulformer::ProductionEngineModelKind::DeepSeekV2 &&
      model.kind != vulformer::ProductionEngineModelKind::DeepSeekV3 &&
      model.kind != vulformer::ProductionEngineModelKind::DiffusionGemma;
  return VULFORMER_TASK_CAPABILITY_TEXT_GENERATION |
         (model.chat_facts ? VULFORMER_TASK_CAPABILITY_CHAT_GENERATION : 0) |
         (forward_head ? VULFORMER_TASK_CAPABILITY_EMBEDDING : 0) |
         (model.relevance_profile ? VULFORMER_TASK_CAPABILITY_RERANKING : 0);
}

// One predicate serves public preflight and typed submission before admission.
// It reports semantic support only; service/request capacity remains owned by
// the existing admission path, and no resources are reserved here.
vulformer_status_t check_model_task(const ModelState &model,
                                    vulformer_task_kind task) {
  if (task < VULFORMER_TASK_TEXT_GENERATION ||
      task > VULFORMER_TASK_DIFFUSION_GENERATION)
    return invalid("task kind is unknown");
  const auto bit = UINT64_C(1) << (task - VULFORMER_TASK_TEXT_GENERATION);
  if (!(model_task_capabilities(model) & bit))
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "the loaded model does not implement the requested native task");
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t fill_model_info(const ModelState &model, bool ready,
                                   vulformer_model_info *out) {
  if (!valid_versioned_output(out, kInfoPrefix))
    return invalid("model info has an invalid structure size or version");
  vulformer_model_info value{};
  value.struct_size = out->struct_size;
  value.api_version = VULFORMER_API_VERSION;
  value.model_id = view(model.model_id);
  value.format = view(model.format);
  value.architecture = view(model.architecture);
  value.context_limit = model.context_limit;
  value.vocabulary_size = model.vocabulary_size;
  value.task_capability_bits = model_task_capabilities(model);
  value.has_chat_template = model.has_chat_template ? 1u : 0u;
  value.loaded = 1;
  value.ready = ready ? 1u : 0u;
  value.model_key = view(model.model_key);
  value.display_name = view(model.display_name);
  std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
  return status(VULFORMER_STATUS_OK);
}

template <typename Package> const Package &package_as(const ModelState &model) {
  return *std::get<std::shared_ptr<const Package>>(model.package);
}

vulformer::DeepSeekV3M17Requirements maximum_deepseek_v3_request_requirements(
    const vulformer::DeepSeekV3ModelPackage &model,
    std::size_t requested_physical_rows, std::size_t maximum_request_tokens) {
  if (!requested_physical_rows || !maximum_request_tokens)
    throw std::invalid_argument("DeepSeek V3 service capacity is zero");
  const auto rows = std::min(requested_physical_rows, maximum_request_tokens);
  const auto prefill = vulformer::plan_r10_2b_deepseek_v3_step(
      model, rows, maximum_request_tokens - rows, maximum_request_tokens);
  const auto decode = vulformer::plan_r10_2b_deepseek_v3_step(
      model, 1, maximum_request_tokens - 1, maximum_request_tokens);
  return {std::max(prefill.tensor_arena_float_capacity,
                   decode.tensor_arena_float_capacity),
          std::max(prefill.workspace_float_capacity,
                   decode.workspace_float_capacity),
          std::max(prefill.expert_selection_capacity,
                   decode.expert_selection_capacity),
          std::max(prefill.logit_float_capacity, decode.logit_float_capacity),
          std::max(prefill.continuation_capacity, decode.continuation_capacity),
          std::max(prefill.completion_capacity, decode.completion_capacity),
          std::max(prefill.group_capacity, decode.group_capacity),
          std::max(prefill.producer_capacity, decode.producer_capacity)};
}

// Runtime planning supplies selected KV placement. Model-only queries retain
// the conservative CPU-KV ceiling until the caller selects that placement.
std::shared_ptr<const vulformer::DenseTransformerExecutionModel>
common_execution_model(const ModelPackage &package) {
  return std::visit(
      [](const auto &owner)
          -> std::shared_ptr<const vulformer::DenseTransformerExecutionModel> {
        using Owner = std::remove_cv_t<
            typename std::decay_t<decltype(owner)>::element_type>;
        if constexpr (std::is_same_v<Owner,
                                     vulformer::LlamaDenseModelPackage> ||
                      std::is_same_v<Owner, vulformer::SmolLM3ModelPackage> ||
                      std::is_same_v<Owner, vulformer::RoutedGgufModelPackage>)
          return owner->execution_model();
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::Qwen3DenseModelPackage>)
          return vulformer::adapt_qwen3_dense_for_common_execution(owner);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::Gemma3DenseModelPackage>)
          return vulformer::adapt_gemma3_dense_for_common_execution(owner);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::Gemma4DenseModelPackage>)
          return vulformer::adapt_gemma4_dense_for_common_execution(owner);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::MixtralModelPackage>)
          return vulformer::adapt_mixtral_for_common_execution(owner);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::Gemma4MoeModelPackage>)
          return vulformer::adapt_gemma4_moe_for_common_execution(owner);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::Qwen3MoeModelPackage>)
          return vulformer::adapt_qwen3_moe_for_common_execution(owner);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::QwenHybridModelPackage>)
          return vulformer::adapt_qwen_hybrid_for_common_execution(owner);
        else if constexpr (std::is_same_v<Owner, vulformer::DenseTransformerExecutionModel>)
          return owner;
        else if constexpr (std::is_same_v<Owner, vulformer::GptOssModelPackage>)
          return vulformer::adapt_gpt_oss_for_common_execution(owner);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::DeepSeekV2ModelPackage>)
          return vulformer::adapt_deepseek_v2_for_common_execution(owner);
        else
          return {};
      },
      package);
}

vulformer::ServiceCapacityStructure service_capacity_structure(
    const ModelState &model, std::size_t maximum_prompt_tokens = 1,
    std::size_t requested_physical_rows = 1,
    std::size_t maximum_request_tokens = 0,
    std::size_t maximum_completion_tokens = 1, bool cpu_paged = true,
    vulformer::CpuTransformerGemmPolicy cpu_gemm_policy = {},
    vulformer::DenseTransformerOutputDemand output_demand =
        vulformer::DenseTransformerOutputDemand::FullLogits,
    bool allow_automatic_cpu_weights = false) {
  maximum_prompt_tokens = std::max(maximum_prompt_tokens, std::size_t{1});
  requested_physical_rows = std::max(requested_physical_rows, std::size_t{1});
  maximum_request_tokens =
      std::max(maximum_request_tokens, maximum_prompt_tokens);
  // A GPU-selected model can still execute an explicitly CPU-placed region.
  // Charge its common CPU batcher before validating the caller's workspace
  // limit; the selected service constructs that batcher at publication.
  const bool cpu_math = allow_automatic_cpu_weights ||
                        has_cpu_weight_execution(model);
  auto structure = std::visit(
      [maximum_prompt_tokens, requested_physical_rows, maximum_request_tokens,
       maximum_completion_tokens, cpu_math, cpu_paged, output_demand](
          const auto &owner) -> vulformer::ServiceCapacityStructure {
        using Owner = std::remove_cv_t<
            typename std::decay_t<decltype(owner)>::element_type>;
        if (!owner)
          throw std::invalid_argument("service model package is absent");
        const auto &value = owner->config();
        const auto terminal_width =
            vulformer::transformer_terminal_output_width(
                value.hidden_width, value.vocabulary_size, output_demand);
        const auto bytes = [](std::size_t floats) {
          const auto product = vulformer::checked_mul(floats, sizeof(float));
          const auto represented =
              vulformer::checked::try_narrow<std::uint64_t>(product);
          if (!represented)
            throw std::runtime_error("Size multiplication overflow");
          return represented.value();
        };
        const auto add = [](std::size_t left, std::size_t right) {
          return vulformer::checked_add(left, right);
        };
        const auto twice = [](std::size_t value) {
          return vulformer::checked_mul(value, std::size_t{2});
        };
        const auto qkv_conversion_per_row = [&](vulformer::ActivationStorageMode
                                                    mode,
                                                std::size_t layer_count,
                                                std::size_t query_head_count,
                                                std::size_t kv_head_count,
                                                std::size_t head_dimension) {
          return vulformer::activation_qkv_conversion_scratch_float_elements(
              mode, layer_count, 1,
              vulformer::checked_mul(query_head_count, head_dimension),
              vulformer::checked_mul(kv_head_count, head_dimension));
        };

        // The selected common CPU consumer owns one typed expert arena per
        // admitted request. Query that inventory instead of the superseded
        // family service's per-layer or per-selected-row scratch formula.
        if constexpr (std::is_same_v<Owner, vulformer::MixtralModelPackage> ||
                      std::is_same_v<Owner, vulformer::Qwen3MoeModelPackage> ||
                      std::is_same_v<Owner, vulformer::Gemma4MoeModelPackage> ||
                      std::is_same_v<Owner, vulformer::GptOssModelPackage> ||
                      std::is_same_v<Owner,
                                     vulformer::DeepSeekV2ModelPackage>) {
          if (cpu_math) {
            auto common = [&] {
              if constexpr (std::is_same_v<Owner,
                                           vulformer::MixtralModelPackage>)
                return vulformer::common_mixtral_execution_config(*owner);
              else if constexpr (std::is_same_v<
                                     Owner, vulformer::Qwen3MoeModelPackage>)
                return vulformer::common_qwen3_moe_execution_config(*owner);
              else if constexpr (std::is_same_v<
                                     Owner, vulformer::Gemma4MoeModelPackage>)
                return vulformer::common_gemma4_moe_execution_config(*owner);
              else if constexpr (std::is_same_v<Owner,
                                                vulformer::GptOssModelPackage>)
                return vulformer::common_gpt_oss_execution_config(*owner);
              else
                return vulformer::common_deepseek_v2_execution_config(*owner);
            }();
            common.resolve_layer_geometry();
            const auto arena_bytes =
                common.has_routed_experts()
                    ? vulformer::plan_dense_transformer_cpu_routed_workspace(
                          common,
                          std::min(maximum_prompt_tokens,
                                   requested_physical_rows),
                          owner->activation_storage())
                          .bytes()
                    : 0;
            const auto physical = [&] {
              if constexpr (std::is_same_v<Owner,
                                           vulformer::GptOssModelPackage>)
                return vulformer::plan_dense_transformer_cpu_physical_batcher(
                    common, 1, 1, 1, owner->packed_cpu_authority(), {},
                    output_demand);
              else
                return vulformer::plan_dense_transformer_cpu_physical_batcher(
                    common, 1, 1, 1, output_demand);
            }();
            const auto conversion =
                common.mla_attention
                    ? 0
                    : vulformer::
                          dense_transformer_conversion_scratch_float_elements(
                              common, 1, owner->activation_storage());
            const auto ple =
                common.ple_enabled
                    ? bytes(vulformer::CpuPleWorkspacePlan(
                                std::min(maximum_prompt_tokens,
                                         requested_physical_rows),
                                common.layer_count, common.hidden_width,
                                common.ple_width, owner->activation_storage(),
                                common.ple_conditioning_final_store_only)
                                .float_elements())
                    : 0;
            const auto mla = common.mla_attention
                                 ? vulformer::TransformerMlaCpuWorkspacePlan(
                                       std::min(maximum_prompt_tokens,
                                                requested_physical_rows),
                                       *common.mla_attention)
                                       .bytes()
                                 : 0;
            // Terminal rows and conversion scratch belong to every retained
            // request, not to the smaller shared physical GEMM cohort.
            const auto provisional = bytes(vulformer::checked_mul(
                std::min(maximum_prompt_tokens, requested_physical_rows),
                add(terminal_width, conversion)));
            return {0,
                    bytes(physical.workspace_float_elements()),
                    0,
                    std::max(common.active_expert_count, std::size_t{1}),
                    static_cast<std::uint64_t>(arena_bytes),
                    false,
                    add(add(provisional, ple), mla)};
          }
        }
        if constexpr (std::is_same_v<Owner, vulformer::QwenHybridModelPackage> ||
                      std::is_same_v<Owner, vulformer::DenseTransformerExecutionModel>) {
          const auto &execution = [&]() -> const vulformer::DenseTransformerExecutionModel & {
            if constexpr (std::is_same_v<Owner, vulformer::QwenHybridModelPackage>)
              return *owner->execution;
            else
              return *owner;
          }();
          auto geometry =
              vulformer::plan_dense_transformer_paged_kv_geometry(value);
          constexpr int kNativeCpuKvTokensPerPage = 16;
          geometry.tokens_per_page = kNativeCpuKvTokensPerPage;
          if (!cpu_paged) {
            geometry.residency = vulformer::KvPageResidencyTier::Gpu;
            geometry.backing = vulformer::KvPageBackingKind::GpuMemory;
          }
          const auto requirements =
              vulformer::plan_dense_transformer_service_request(
                  execution, geometry.layer_count ? &geometry : nullptr,
                  maximum_prompt_tokens, maximum_completion_tokens,
                  requested_physical_rows, 1, output_demand, cpu_math);
          const auto physical = cpu_math
              ? vulformer::plan_dense_transformer_cpu_physical_batcher(
                    execution, 1, 1, 1, {}, output_demand).workspace_float_elements()
              : 0;
          return {
              0,
              bytes(physical),
              0,
              std::max(value.active_expert_count, std::size_t{1}),
              vulformer::TransformerRecurrentState::required_host_bytes(
                  execution, maximum_request_tokens),
              false,
              bytes(requirements.provisional_float_capacity)};
        } else if constexpr (std::is_same_v<
                                 Owner, vulformer::Gemma4DenseModelPackage>) {
          const auto common =
              vulformer::common_gemma4_dense_execution_config(*owner);
          const auto conversion =
              vulformer::dense_transformer_conversion_scratch_float_elements(
                  common, 1, owner->activation_storage());
          const auto physical =
              cpu_math ? vulformer::plan_dense_transformer_cpu_physical_batcher(
                             common, 1, 1, 1, output_demand)
                             .workspace_float_elements()
                       : 0;
          const auto ple =
              cpu_math && common.ple_enabled
                  ? vulformer::CpuPleWorkspacePlan(
                        std::min(maximum_prompt_tokens,
                                 requested_physical_rows),
                        common.layer_count, common.hidden_width,
                        common.ple_width, owner->activation_storage())
                        .bytes()
                  : 0;
          return {bytes(add(terminal_width, conversion)), bytes(physical), 0, 1,
                  static_cast<std::uint64_t>(ple)};
        } else if constexpr (std::is_same_v<
                                 Owner, vulformer::LlamaDenseModelPackage> ||
                             std::is_same_v<Owner,
                                            vulformer::SmolLM3ModelPackage>) {
          const auto conversion = qkv_conversion_per_row(
              owner->execution_model()->activation_storage(), value.layer_count,
              value.query_head_count, value.kv_head_count,
              value.head_dimension);
          const auto physical =
              cpu_math
                  ? bytes(
                        vulformer::plan_dense_transformer_cpu_physical_batcher(
                            owner->execution_model()->config(), 1, 1, 1,
                            output_demand)
                            .workspace_float_elements())
                  : 0;
          return {bytes(add(terminal_width, conversion)), physical, 0, 1, 0};
        } else if constexpr (std::is_same_v<
                                 Owner, vulformer::RoutedGgufModelPackage>) {
          const auto rows =
              std::min(maximum_prompt_tokens, requested_physical_rows);
          const auto request =
              cpu_math ? vulformer::plan_dense_transformer_cpu_routed_workspace(
                             value, rows, owner->activation_storage())
                             .bytes()
                       : std::size_t{0};
          const auto physical =
              cpu_math
                  ? bytes(
                        vulformer::plan_dense_transformer_cpu_physical_batcher(
                            value, 1, 1, 1, output_demand)
                            .workspace_float_elements())
                  : 0;
          return {bytes(terminal_width), physical, 0, 1,
                  static_cast<std::uint64_t>(request)};
        } else if constexpr (std::is_same_v<
                                 Owner, vulformer::Qwen3DenseModelPackage> ||
                             std::is_same_v<
                                 Owner, vulformer::Gemma3DenseModelPackage>) {
          const auto common = [&] {
            if constexpr (std::is_same_v<Owner,
                                         vulformer::Qwen3DenseModelPackage>)
              return vulformer::common_qwen3_dense_execution_config(*owner);
            else
              return vulformer::common_gemma3_dense_execution_config(*owner);
          }();
          const auto physical =
              cpu_math
                  ? bytes(
                        vulformer::plan_dense_transformer_cpu_physical_batcher(
                            common, 1, 1, 1, output_demand)
                            .workspace_float_elements())
                  : 0;
          const auto conversion =
              qkv_conversion_per_row(owner->activation_storage(),
                                     value.layer_count, value.query_head_count,
                                     value.kv_head_count, value.head_dimension);
          return {bytes(add(terminal_width, conversion)), physical, 0, 1, 0};
        } else if constexpr (std::is_same_v<Owner,
                                            vulformer::MixtralModelPackage>) {
          const auto routed =
              add(std::max(value.hidden_width, value.intermediate_width),
                  std::max({terminal_width, value.hidden_width,
                            value.intermediate_width}));
          const auto expert = add(
              twice(value.hidden_width),
              vulformer::checked_mul(value.intermediate_width, std::size_t{3}));
          const auto conversion =
              qkv_conversion_per_row(owner->activation_storage(),
                                     value.layer_count, value.query_head_count,
                                     value.kv_head_count, value.head_dimension);
          return {bytes(add(std::max(terminal_width, expert), conversion)),
                  cpu_math ? bytes(vulformer::checked_mul(
                                 routed, value.active_expert_count))
                           : 0,
                  cpu_math ? bytes(expert) : 0, value.active_expert_count, 0};
        } else if constexpr (std::is_same_v<Owner,
                                            vulformer::Gemma4MoeModelPackage>) {
          // CPU work was resolved above. Selected GPU math owns no host FFN
          // or expert arena; its common service retains terminal/conversion
          // work.
          const auto common =
              vulformer::common_gemma4_moe_execution_config(*owner);
          const auto conversion =
              vulformer::dense_transformer_conversion_scratch_float_elements(
                  common, 1, owner->activation_storage());
          return {bytes(add(terminal_width, conversion)), 0, 0,
                  common.active_expert_count, 0};
        } else if constexpr (std::is_same_v<Owner,
                                            vulformer::Qwen3MoeModelPackage>) {
          const auto routed =
              add(std::max(value.hidden_width, value.intermediate_width),
                  std::max({terminal_width, value.hidden_width,
                            value.intermediate_width}));
          const auto query_width = vulformer::checked_mul(
              value.query_head_count, value.head_dimension);
          const auto kv_width =
              vulformer::checked_mul(value.kv_head_count, value.head_dimension);
          const auto layer_per_row = add(
              vulformer::checked_mul(value.hidden_width, std::size_t{8}),
              add(vulformer::checked_mul(query_width, std::size_t{5}),
                  add(vulformer::checked_mul(kv_width, std::size_t{5}),
                      add(vulformer::checked_mul(value.intermediate_width,
                                                 std::size_t{3}),
                          add(value.expert_count,
                              vulformer::checked_mul(value.active_expert_count,
                                                     value.hidden_width))))));
          const auto per_row = add(
              vulformer::checked_mul(value.layer_count, layer_per_row),
              add(vulformer::checked_mul(value.hidden_width, std::size_t{2}),
                  terminal_width));
          constexpr int tokens_per_page = 16;
          const std::array position{
              static_cast<int>(std::min(maximum_prompt_tokens,
                                        static_cast<std::size_t>(
                                            std::numeric_limits<int>::max())) -
                               1)};
          const auto attention_roots =
              vulformer::paged_cached_attention_task_count(
                  {1, static_cast<int>(value.query_head_count),
                   static_cast<int>(value.kv_head_count),
                   static_cast<int>(value.head_dimension),
                   static_cast<int>(value.head_dimension),
                   vulformer::PagedCachedAttentionVisibility::FullCausal, 0,
                   1.0f / std::sqrt(static_cast<float>(value.head_dimension)),
                   vulformer::AttentionScoreTransform::None, 0.0f,
                   tokens_per_page},
                  position);
          const auto tensor_arena_per_row = add(
              twice(per_row),
              vulformer::checked_mul(
                  vulformer::checked_mul(value.layer_count, attention_roots),
                  add(value.head_dimension, std::size_t{2})));
          const auto expert_per_row =
              add(add(twice(value.hidden_width),
                      vulformer::checked_mul(value.intermediate_width,
                                             std::size_t{3})),
                  vulformer::checked_mul(value.active_expert_count,
                                         value.hidden_width));
          const auto conversion =
              qkv_conversion_per_row(owner->activation_storage(),
                                     value.layer_count, value.query_head_count,
                                     value.kv_head_count, value.head_dimension);
          return {bytes(add(std::max(tensor_arena_per_row, expert_per_row),
                            conversion)),
                  cpu_math ? bytes(vulformer::checked_mul(
                                 routed, value.active_expert_count))
                           : 0,
                  cpu_math ? bytes(expert_per_row) : 0,
                  value.active_expert_count, 0};
        } else if constexpr (std::is_same_v<Owner,
                                            vulformer::GptOssModelPackage>) {
          const auto common =
              vulformer::common_gpt_oss_execution_config(*owner);
          const auto conversion =
              vulformer::dense_transformer_conversion_scratch_float_elements(
                  common, 1, owner->activation_storage());
          return {bytes(add(terminal_width, conversion)), 0, 0,
                  common.active_expert_count, 0};
        } else if constexpr (std::is_same_v<
                                 Owner, vulformer::DeepSeekV2ModelPackage>) {
          const auto common =
              vulformer::common_deepseek_v2_execution_config(*owner);
          const auto conversion =
              vulformer::dense_transformer_conversion_scratch_float_elements(
                  common, 1, owner->activation_storage());
          return {bytes(add(terminal_width, conversion)), 0, 0,
                  std::max(common.active_expert_count, std::size_t{1}), 0};
        } else if constexpr (std::is_same_v<
                                 Owner,
                                 vulformer::diffusion_gemma::ModelPackage>) {
          return vulformer::diffusion_gemma::cpu_service_capacity_structure(
              *owner, requested_physical_rows);
        } else {
          static_assert(
              std::is_same_v<Owner, vulformer::DeepSeekV3ModelPackage>);
          const auto physical = bytes(
              vulformer::deepseek_v3_physical_workspace_floats_per_row(value));
          const auto planned = maximum_deepseek_v3_request_requirements(
              *owner, requested_physical_rows, maximum_request_tokens);
          const auto request_float_bytes =
              bytes(vulformer::checked_add(planned.tensor_arena_float_capacity,
                                           planned.workspace_float_capacity));
          const auto selection_bytes = vulformer::checked_mul(
              planned.expert_selection_capacity,
              std::max(sizeof(std::pair<float, std::size_t>),
                       sizeof(std::size_t)));
          return {0,
                  static_cast<std::uint64_t>(vulformer::checked_mul(
                      physical, value.selected_expert_count)),
                  0, value.selected_expert_count,
                  vulformer::checked_service_capacity_add(request_float_bytes,
                                                          selection_bytes)};
        }

      },
      model.package);
  // Query the same selected physical bank owner used at service construction.
  // Only a selected candidate needs the additional converted input; model-only
  // capacity queries keep their existing floating default.
  if (cpu_math &&
      cpu_gemm_policy.mode == vulformer::ComputationMode::Performance &&
      cpu_gemm_policy.input !=
          vulformer::CpuPackedGemmInputPolicy::FloatingOnly &&
      vulformer::cpu_vnni_capabilities().supports_block32_int16()) {
    const auto execution_model = common_execution_model(model.package);
    if (execution_model) {
      const auto physical =
          vulformer::plan_dense_transformer_cpu_physical_batcher(
              *execution_model, 1, 1, 1, cpu_gemm_policy, output_demand);
      structure.physical_bytes_per_physical_row = vulformer::checked_mul(
          physical.workspace_float_elements(), sizeof(float));
    }
  }
  return structure;
}

std::size_t physical_workspace_floats_per_row(
    const ModelState &model, std::size_t maximum_prompt_tokens,
    vulformer::CpuTransformerGemmPolicy policy,
    vulformer::DenseTransformerOutputDemand output_demand) {
  const auto bytes =
      service_capacity_structure(model, maximum_prompt_tokens, 1, 0, 1, true,
                                 policy, output_demand)
          .physical_bytes_per_physical_row;
  if (bytes % sizeof(float))
    throw std::logic_error("service workspace is not Float32 aligned");
  const auto floats =
      vulformer::checked::try_narrow<std::size_t>(bytes / sizeof(float));
  if (!floats)
    throw std::overflow_error("service workspace is not representable");
  return floats.value();
}

template <class Config>
std::size_t maximum_full_attention_roots(const Config &config,
                                         std::size_t maximum_prompt_tokens,
                                         std::size_t maximum_completion_tokens,
                                         std::size_t maximum_request_tokens,
                                         std::size_t prefill_chunk_tokens) {
  const auto rows = std::min(maximum_prompt_tokens, prefill_chunk_tokens);
  const auto prompt =
      vulformer::checked::try_narrow<int>(maximum_prompt_tokens);
  const auto row_count = vulformer::checked::try_narrow<int>(rows);
  const auto query_heads =
      vulformer::checked::try_narrow<int>(config.query_head_count);
  const auto kv_heads =
      vulformer::checked::try_narrow<int>(config.kv_head_count);
  const auto head_dimension =
      vulformer::checked::try_narrow<int>(config.head_dimension);
  const auto request_tokens =
      vulformer::checked::try_narrow<int>(maximum_request_tokens);
  if (!rows || !prompt || !row_count || !query_heads || !kv_heads ||
      !head_dimension || !request_tokens)
    throw std::overflow_error(
        "service attention geometry is not representable");
  std::vector<int> positions(rows);
  std::iota(positions.begin(), positions.end(),
            prompt.value() - row_count.value());
  constexpr int tokens_per_page = 16;
  vulformer::CpuFloat32PagedCachedAttentionConfig attention{
      row_count.value(),
      query_heads.value(),
      kv_heads.value(),
      head_dimension.value(),
      head_dimension.value(),
      vulformer::PagedCachedAttentionVisibility::FullCausal,
      0,
      1.0f / std::sqrt(static_cast<float>(config.head_dimension)),
      vulformer::AttentionScoreTransform::None,
      0.0f,
      tokens_per_page};
  auto peak =
      vulformer::paged_cached_attention_task_count(attention, positions);
  if (maximum_completion_tokens > 1 && maximum_request_tokens > 1) {
    // The last cached-decode row can outgrow every prefill root, particularly
    // when the user permits a short prompt and a long completion.
    attention.query_rows = 1;
    const std::array decode_position{request_tokens.value() - 2};
    peak = std::max(peak, vulformer::paged_cached_attention_task_count(
                              attention, decode_position));
  }
  return peak;
}

vulformer::ActivationStorageMode
activation_storage_mode(vulformer_activation_storage mode);
vulformer::ComputationMode
computation_mode(vulformer_computation_mode computation_mode);
vulformer::CpuTransformerGemmPolicy
cpu_gemm_policy(const vulformer_service_params &params);

// Resolves only the representation and computation pair needed to build the
// immutable service-private package; capacity depends on that bound package.
void resolve_service_numeric_params(const ModelState &model,
                                    vulformer_service_params &params) {
  const auto selected_vulkan =
      vulkan_device_index(model.devices.at(model.selected_device_index).id);
  if (params.activation_storage == VULFORMER_ACTIVATION_STORAGE_DEFAULT)
    params.activation_storage = VULFORMER_ACTIVATION_STORAGE_FLOAT32;
#ifdef VULFORMER_ENABLE_VULKAN
  if (selected_vulkan) {
    const auto runtime = vulformer::get_vulkan_runtime_for_place(
        vulformer::Place::local_gpu(static_cast<int>(*selected_vulkan)));
    (void)vulformer::select_vulkan_activation_storage(
        activation_storage_mode(params.activation_storage),
        computation_mode(params.computation_mode),
        runtime->capability_snapshot());
    if ((params.experimental_features &
         VULFORMER_EXPERIMENTAL_GPU_FUSED_ATTENTION) != 0 &&
        !vulformer::supports_fused_gpu_resident_attention(
            runtime->capability_snapshot(), 16))
      throw std::invalid_argument(
          "selected Vulkan device does not support gpu-fused-attention");
    if ((params.experimental_features &
         VULFORMER_EXPERIMENTAL_GPU_INT8_PROJECTIONS) != 0 &&
        !runtime->capability_snapshot().integer_dot)
      throw std::invalid_argument(
          "selected Vulkan device does not support gpu-int8-projections");
    if ((params.experimental_features &
         VULFORMER_EXPERIMENTAL_GPU_FLOAT16_PROJECTIONS) != 0 &&
        (!runtime->capability_snapshot().float16 ||
         !runtime->capability_snapshot().storage_buffer_16bit))
      throw std::invalid_argument(
          "selected Vulkan device does not support gpu-float16-projections");
  }
#else
  (void)selected_vulkan;
#endif
}

std::uint64_t maximum_retained_text_capacity(const ModelState &model,
                                           std::uint64_t maximum_tokens) {
  return vulformer::checked_service_capacity_multiply(
      maximum_tokens, model.maximum_utf8_text_bytes_per_token);
}

bool has_dynamic_execution_slots(const vulformer_service_params &params) noexcept {
  return (params.experimental_features & VULFORMER_EXPERIMENTAL_DYNAMIC_EXECUTION_SLOTS) != 0;
}

// O(1) optional admission read from an already retained service. Both public
// readback and detached Status use this projection without another handle lock.
std::optional<vulformer::NativeAdmissionObservation>
try_observe_service_admission(const ServiceState &owner) {
  if (owner.task_kind != VULFORMER_TASK_TEXT_GENERATION)
    return std::nullopt;
  const auto admission = owner.engine->try_admission();
  if (!admission)
    return std::nullopt;
  const auto capacity = has_dynamic_execution_slots(owner.params)
      ? admission->allocated_slots : owner.params.active_request_capacity;
  const auto limit = admission->limit ? admission->limit : capacity;
  return vulformer::NativeAdmissionObservation{limit, limit, capacity, admission->in_use};
}

// Normalizes non-representation limits and admits the caller budget against
// the final service-private package exactly once.
vulformer::ServiceCapacityPlan
resolve_service_capacity_params(const ModelState &model,
                                vulformer_service_params &params,
                                bool forward_only = false) {
  params.maximum_prompt_tokens =
      std::min(params.maximum_prompt_tokens, model.context_limit);
  params.maximum_completion_tokens = forward_only ? 0 :
      std::min(params.maximum_completion_tokens, model.context_limit);
  if (forward_only) params.maximum_retained_text_bytes = 0;
  else if (params.maximum_retained_text_bytes == 0)
    params.maximum_retained_text_bytes =
        maximum_retained_text_capacity(model, params.maximum_completion_tokens);
  if (const auto *diffusion = std::get_if<
          std::shared_ptr<const vulformer::diffusion_gemma::ModelPackage>>(
          &model.package))
    params.physical_batch_token_limit = std::max<std::uint64_t>(
        params.physical_batch_token_limit, (*diffusion)->canvas_length);
  if (params.maximum_message_count && model.chat_image_model)
    params.physical_batch_token_limit =
        std::max<std::uint64_t>(params.physical_batch_token_limit,
                                model.chat_image_model->embedded_soft_tokens);
  const auto serving_width = has_dynamic_execution_slots(params)
      ? std::max(params.active_request_capacity, params.physical_batch_token_limit)
      : params.active_request_capacity;
  params.ready_work_capacity =
      std::min({params.ready_work_capacity, serving_width,
                static_cast<std::uint64_t>(std::numeric_limits<int>::max())});
  params.physical_batch_member_limit =
      std::min({params.physical_batch_member_limit,
                serving_width, params.ready_work_capacity});
  const bool shared_gemma_vulkan_pipeline =
      (model.kind == vulformer::ProductionEngineModelKind::DenseGemma2 ||
       model.kind == vulformer::ProductionEngineModelKind::DenseGemma3) &&
      vulkan_device_index(model.devices.at(model.selected_device_index).id)
          .has_value();
  const bool selected_vulkan =
      vulkan_device_index(model.devices.at(model.selected_device_index).id)
          .has_value();
  // Explicit table creation is an offline measurement request. Give each
  // executed shape enough time for interleaved rounds without delaying an
  // ordinary service whose tuning budget was omitted.
  if (params.vulkan_gemm_tuning_budget_ms == 0 && selected_vulkan)
    params.vulkan_gemm_tuning_budget_ms =
        params.vulkan_gemm_tuning_save_path != nullptr ? 120000 : 500;
  if (params.vulkan_gemm_tuning_budget_ms != 0 && !selected_vulkan)
    throw std::invalid_argument(
        "Vulkan GEMM tuning budget requires a Vulkan service");
  if ((params.vulkan_gemm_tuning_save_path != nullptr ||
       params.vulkan_gemm_tuning_load_path != nullptr) &&
      !selected_vulkan)
    throw std::invalid_argument(
        "Vulkan GEMM tuning options require a Vulkan service");
  if (params.vulkan_startup_cache_directory && !selected_vulkan)
    throw std::invalid_argument("Vulkan startup cache requires a Vulkan service");
  // Omission retains one preparation and finalization lane until
  // diagnostic-off evidence justifies wider defaults. Smaller services remain
  // bounded by active-request capacity.
  constexpr std::uint64_t default_vulkan_preparation_lanes = 1;
  constexpr std::uint64_t default_vulkan_finalization_lanes = 1;
  const auto resolve_vulkan_lane_capacity = [&](std::uint64_t &value,
                                                std::uint64_t initial_default,
                                                std::string_view name) {
    if (value == 0) {
      value = shared_gemma_vulkan_pipeline
                  ? std::min(initial_default, params.active_request_capacity)
                  : 0;
      return;
    }
    if (!shared_gemma_vulkan_pipeline)
      throw std::invalid_argument(std::string(name) +
                                  " requires a dense Gemma 2/3 Vulkan "
                                  "service");
    if (value > params.active_request_capacity)
      throw std::invalid_argument(std::string(name) +
                                  " exceeds active request capacity");
  };
  resolve_vulkan_lane_capacity(params.vulkan_layer_preparation_lane_count,
                               default_vulkan_preparation_lanes,
                               "Vulkan preparation lane count");
  resolve_vulkan_lane_capacity(params.vulkan_finalization_lane_count,
                               default_vulkan_finalization_lanes,
                               "Vulkan finalization lane count");
  const auto requested_token_capacity = vulformer::checked::try_add(
      params.maximum_prompt_tokens,
      vulformer::cached_generated_input_count(params.maximum_completion_tokens));
  if (!requested_token_capacity)
    throw std::overflow_error("service execution workspace overflows");
  const auto maximum_request_tokens = std::min<std::uint64_t>(
      model.context_limit, requested_token_capacity.value());
  const auto prompt =
      vulformer::checked::try_narrow<std::size_t>(params.maximum_prompt_tokens);
  const auto rows = vulformer::checked::try_narrow<std::size_t>(
      params.physical_batch_token_limit);
  const auto request =
      vulformer::checked::try_narrow<std::size_t>(maximum_request_tokens);
  const auto completion = vulformer::checked::try_narrow<std::size_t>(
      params.maximum_completion_tokens);
  if (!prompt || !rows || !request || !completion)
    throw std::overflow_error(
        "service parameter capacity is not representable");
  const auto structure = service_capacity_structure(
      model, prompt.value(), rows.value(), request.value(), completion.value(),
      params.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY,
      cpu_gemm_policy(params),
      forward_only
          ? vulformer::DenseTransformerOutputDemand::NormalizedHiddenStates
          : vulformer::DenseTransformerOutputDemand::FullLogits,
      may_execute_cpu_weights(model, params));
  const auto planned = vulformer::plan_service_capacity(
      structure, params.physical_batch_token_limit,
      params.maximum_prompt_tokens, params.active_request_capacity);
  if (params.physical_batch_token_limit >
      static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
    throw std::overflow_error(
        "physical execution row count is not representable");
  const auto configured_budget = params.workspace_limit_bytes;
  if (configured_budget && configured_budget < planned.required_workspace_bytes)
    throw vulformer::ServiceCapacityRejection(
        vulformer::ServiceCapacityCause::Permanent,
        "execution workspace capacity exceeded: requested_rows=" +
            std::to_string(params.physical_batch_token_limit) +
            " required_workspace_bytes=" +
            std::to_string(planned.required_workspace_bytes) +
            " workspace_budget_bytes=" + std::to_string(configured_budget));
  // Effective readback reports the amount actually owned.  A larger caller
  // budget is only an admission ceiling and is never allocated in full.
  params.workspace_limit_bytes = planned.required_workspace_bytes;
  return planned;
}

vulformer_service_params
normalized_service_params(const vulformer_service_params &input) {
  vulformer_service_params result{};
  result.struct_size = sizeof(result);
  vulformer_service_params_init(&result);
  std::memcpy(&result, &input, std::min(input.struct_size, sizeof(result)));
  if (input.struct_size < offsetof(vulformer_service_params, kv_storage_mode) +
                              sizeof(input.kv_storage_mode))
    result.kv_storage_mode = VULFORMER_KV_STORAGE_F32;
  result.struct_size = sizeof(result);
  result.api_version = VULFORMER_API_VERSION;
  if (!result.mtp_attention_rows)
    result.mtp_attention_rows = 4;
  if (!result.execution_slot_idle_seconds)
    result.execution_slot_idle_seconds =
        vulformer::ExecutionSlotIdlePeriod::default_interval.count();
  if (!result.gpu_placement_forecast_requests)
    result.gpu_placement_forecast_requests =
        VULFORMER_DEFAULT_GPU_PLACEMENT_FORECAST_REQUESTS;
  return result;
}

vulformer::BasicSamplingOverrides
sampling_overrides_from_c(const vulformer_sampling_params &input) {
  const bool has_presence =
      input.struct_size >=
      offsetof(vulformer_sampling_params, explicit_fields) +
          sizeof(input.explicit_fields);
  const auto explicit_fields = has_presence ? input.explicit_fields : 0U;
  if ((explicit_fields & ~kBasicSamplingPresenceMask) != 0)
    throw std::invalid_argument("unknown basic sampling presence flag");
  vulformer::BasicSamplingOverrides result;
  if (!has_presence ||
      (explicit_fields & VULFORMER_SAMPLING_EXPLICIT_TEMPERATURE) ||
      input.temperature != 0.0f)
    result.temperature = input.temperature;
  if (!has_presence || (explicit_fields & VULFORMER_SAMPLING_EXPLICIT_TOP_P) ||
      input.top_p != 1.0f)
    result.top_p = input.top_p;
  if (!has_presence || (explicit_fields & VULFORMER_SAMPLING_EXPLICIT_TOP_K) ||
      input.top_k != 0)
    result.top_k = input.top_k;
  if (input.has_seed || (explicit_fields & VULFORMER_SAMPLING_EXPLICIT_SEED))
    result.seed = input.seed;
  return result;
}

std::optional<vulformer_status_t>
validate_service_params(const vulformer_service_params &params, bool forward_only = false) {
  if (forward_only &&
      (params.maximum_message_count || params.retained_continuation_capacity ||
       params.retained_history_token_capacity ||
       params.output_constraint_policy || params.chat_tool_count))
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "numerical task services do not support CHAT, generation "
                  "history or output constraints");
  if (bool(params.retained_continuation_capacity) !=
      bool(params.retained_history_token_capacity))
    return invalid("retained history requires both entry and token budgets");
  if (has_dynamic_execution_slots(params) && (forward_only || params.retained_result_capacity))
    return invalid("dynamic execution slots require generation with host-retained results");
  if (params.idle_gpu_kv_eviction > 1)
    return invalid("idle GPU KV eviction flag is invalid");
  if (params.idle_gpu_kv_eviction && !params.retained_continuation_capacity)
    return invalid("idle GPU KV eviction requires retained history");
  constexpr vulformer_experimental_features known_experiments =
      VULFORMER_EXPERIMENTAL_GPU_FUSED_ATTENTION |
      VULFORMER_EXPERIMENTAL_GPU_FLOAT32_PROJECTIONS |
      VULFORMER_EXPERIMENTAL_GPU_INT8_PROJECTIONS |
      VULFORMER_EXPERIMENTAL_GPU_FLOAT16_PROJECTIONS |
      VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS |
      VULFORMER_EXPERIMENTAL_GPIP_LAYER_COMPOSITION |
      VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP |
      VULFORMER_EXPERIMENTAL_KV_DEMOTION_SINGLE_BUFFER |
      VULFORMER_EXPERIMENTAL_PREFILL_EXTRA_COHORT_BUDGET |
      VULFORMER_EXPERIMENTAL_DISABLE_WAVEFRONT_AHEAD_INPUT |
      VULFORMER_EXPERIMENTAL_DYNAMIC_EXECUTION_SLOTS |
      VULFORMER_EXPERIMENTAL_CPU_KV_PREFIX |
      VULFORMER_EXPERIMENTAL_VULKAN_KV_PREFIX_COPY |
      VULFORMER_EXPERIMENTAL_SERIAL_PREFILL_INPUT_CONVERSION |
      VULFORMER_EXPERIMENTAL_SERIAL_TILED_PREFILL_INPUT_CONVERSION |
      VULFORMER_EXPERIMENTAL_DISABLE_ANV_KV_COPY_WORKAROUND |
      VULFORMER_EXPERIMENTAL_KV_REPAIR_FULL_DRAIN |
      VULFORMER_EXPERIMENTAL_DISABLE_KV_RELOCATION |
      VULFORMER_EXPERIMENTAL_DEFER_NEW_STARTS_WITH_CPU_KV |
      VULFORMER_EXPERIMENTAL_WAIT_FOR_GPU_KV_ADMISSION |
      VULFORMER_EXPERIMENTAL_SEPARATE_CPU_KV_COHORTS |
      VULFORMER_EXPERIMENTAL_SPREAD_DECODE_ONLY_COHORTS;
  if ((params.experimental_features & ~known_experiments) != 0)
    return invalid("experimental feature bits are invalid");
  if (params.gpu_admission_extra_tokens != UINT64_MAX &&
      (params.gpu_admission_extra_tokens > UINT32_MAX || forward_only ||
       (params.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY &&
        !(params.experimental_features & VULFORMER_EXPERIMENTAL_WAIT_FOR_GPU_KV_ADMISSION))))
    return invalid("GPU admission extra tokens require GPU-only or queued adaptive generation");
  if ((params.experimental_features & VULFORMER_EXPERIMENTAL_WAIT_FOR_GPU_KV_ADMISSION) &&
      (forward_only || params.kv_placement != VULFORMER_KV_PLACEMENT_ADAPTIVE))
    return invalid("GPU KV admission forecasting requires adaptive generation");
  if ((params.experimental_features & VULFORMER_EXPERIMENTAL_DISABLE_KV_RELOCATION) &&
      (forward_only || params.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY ||
       params.idle_gpu_kv_eviction ||
       (params.experimental_features & VULFORMER_EXPERIMENTAL_VULKAN_KV_PREFIX_COPY)))
    return invalid("disabled KV relocation requires GPU-only generation with cold retained history");
  if ((params.experimental_features & VULFORMER_EXPERIMENTAL_CPU_KV_PREFIX) &&
      (forward_only || params.kv_placement != VULFORMER_KV_PLACEMENT_CPU ||
       !params.retained_continuation_capacity))
    return invalid("shared CPU KV prefixes require CPU generation with retained history");
  if ((params.experimental_features & VULFORMER_EXPERIMENTAL_VULKAN_KV_PREFIX_COPY) &&
      (forward_only ||
       (params.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY &&
        params.kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD) ||
       !params.retained_continuation_capacity || params.idle_gpu_kv_eviction))
    return invalid("Vulkan prefix copy requires GPU-only or weight-offload generation and retained history without idle eviction");
  if (!has_dynamic_execution_slots(params) &&
      params.maximum_prefill_requests > params.active_request_capacity)
    return invalid("pref.max-concurrency exceeds active_request_capacity");
  const auto &split = params.split_kv_experiment;
  if (params.prefill_experiment.selection > 3 ||
      params.prefill_experiment.row_batch > 1 ||
      params.prefill_experiment.compiled_reader > 1)
    return invalid("prefill experiment selection is invalid");
  if ((params.experimental_features &
       VULFORMER_EXPERIMENTAL_GPIP_LAYER_COMPOSITION) &&
      !(params.experimental_features & VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS))
    return invalid("GPIP experiment requires two banks for layer composition");
  if ((params.experimental_features &
       VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP) &&
      (!(params.experimental_features &
         VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS) ||
       (params.prefill_experiment.selection != 1 &&
        params.prefill_experiment.selection != 3)))
    return invalid("GPIP prefill overlap requires two banks and retained or "
                   "unified prefill");
  if ((split.selection != 0 && split.selection != 1 && split.selection != 2 &&
       split.selection != 4 && split.selection != 8 && split.selection != 16 &&
       split.selection != 32) ||
      (split.minimum_visible_tokens && (split.minimum_visible_tokens < 128 ||
                                        split.minimum_visible_tokens > 8192)) ||
      (split.tokens_per_partition && (split.tokens_per_partition < 64 ||
                                      split.tokens_per_partition > 4096)) ||
      (split.maximum_partitions &&
       (split.maximum_partitions < 2 || split.maximum_partitions > 32)) ||
      (split.maximum_base_workgroups && (split.maximum_base_workgroups < 16 ||
                                         split.maximum_base_workgroups > 2048)))
    return invalid("split KV experiment setting is invalid");
  if (params.kv_placement != VULFORMER_KV_PLACEMENT_CPU &&
      params.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY &&
      params.kv_placement != VULFORMER_KV_PLACEMENT_ADAPTIVE &&
      params.kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED &&
      params.kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD)
    return invalid("KV placement mode is invalid");
  if (params.kv_gpu_pool_tokens &&
      params.kv_placement != VULFORMER_KV_PLACEMENT_ADAPTIVE &&
      params.kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD)
    return invalid("KV pool size requires adaptive or weight-offload placement");
  if (params.kv_cpu_threshold_tokens &&
      params.kv_placement != VULFORMER_KV_PLACEMENT_ADAPTIVE)
    return invalid("KV CPU context threshold requires adaptive placement");
  if ((params.kv_fixed_cpu_layer_prefix || params.kv_fixed_cpu_layer_end ||
       params.kv_fixed_cpu_layer_begin) &&
      params.kv_placement != VULFORMER_KV_PLACEMENT_ADAPTIVE)
    return invalid("fixed CPU KV layers require adaptive placement");
  if (params.kv_fixed_cpu_layer_prefix > INT32_MAX ||
      params.kv_fixed_cpu_layer_begin > INT32_MAX ||
      params.kv_fixed_cpu_layer_end > INT32_MAX ||
      params.kv_fixed_cpu_layer_begin > params.kv_fixed_cpu_layer_end ||
      (params.kv_fixed_cpu_layer_begin && !params.kv_fixed_cpu_layer_end) ||
      (params.kv_fixed_cpu_layer_prefix && params.kv_fixed_cpu_layer_end))
    return invalid("fixed CPU KV layer range is invalid");
  if (params.kv_gpu_pool_tokens > std::numeric_limits<int>::max() ||
      params.kv_cpu_threshold_tokens > std::numeric_limits<int>::max() ||
      params.kv_decode_headroom_tokens > std::numeric_limits<int>::max())
    return invalid("KV token setting is not representable");
  switch (params.activation_storage) {
  case VULFORMER_ACTIVATION_STORAGE_DEFAULT:
  case VULFORMER_ACTIVATION_STORAGE_FLOAT32:
  case VULFORMER_ACTIVATION_STORAGE_FLOAT16:
  case VULFORMER_ACTIVATION_STORAGE_BFLOAT16:
    break;
  default:
    return invalid("activation storage mode is invalid");
  }
  switch (params.computation_mode) {
  case VULFORMER_COMPUTATION_MODE_PERFORMANCE:
  case VULFORMER_COMPUTATION_MODE_CORRECTNESS:
    break;
  default:
    return invalid("computation mode is invalid");
  }
  if (params.cpu_gemm_input != VULFORMER_CPU_GEMM_INPUT_AUTO &&
      params.cpu_gemm_input != VULFORMER_CPU_GEMM_INPUT_FLOATING)
    return invalid("CPU GEMM input selection is invalid");
  if (params.kv_storage_mode != VULFORMER_KV_STORAGE_F32 &&
      params.kv_storage_mode != VULFORMER_KV_STORAGE_Q8_32_F32 &&
      params.kv_storage_mode != VULFORMER_KV_STORAGE_Q10_32_F32 &&
      params.kv_storage_mode != VULFORMER_KV_STORAGE_Q4_16_F16)
    return invalid("KV storage mode is invalid");
  const auto storage =
      params.activation_storage == VULFORMER_ACTIVATION_STORAGE_DEFAULT
          ? vulformer::ActivationStorageMode::Float32
          : activation_storage_mode(params.activation_storage);
  if (!vulformer::supported_activation_computation_pair(
          storage, computation_mode(params.computation_mode)))
    return invalid(
        "Correctness computation mode requires Float32 activation storage");
  const bool fused_attention_experiment =
      (params.experimental_features &
       VULFORMER_EXPERIMENTAL_GPU_FUSED_ATTENTION) != 0;
  const auto projection_experiments =
      params.experimental_features &
      (VULFORMER_EXPERIMENTAL_GPU_FLOAT32_PROJECTIONS |
       VULFORMER_EXPERIMENTAL_GPU_INT8_PROJECTIONS |
       VULFORMER_EXPERIMENTAL_GPU_FLOAT16_PROJECTIONS);
  if (projection_experiments != 0 &&
      (projection_experiments & (projection_experiments - 1)) != 0)
    return invalid("GPU projection experiments are mutually exclusive");
  const bool int8_projection_experiment =
      (params.experimental_features &
       VULFORMER_EXPERIMENTAL_GPU_INT8_PROJECTIONS) != 0;
  const bool float16_projection_experiment =
      (params.experimental_features &
       VULFORMER_EXPERIMENTAL_GPU_FLOAT16_PROJECTIONS) != 0;
  if (int8_projection_experiment &&
      (params.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY ||
       params.computation_mode != VULFORMER_COMPUTATION_MODE_PERFORMANCE))
    return invalid(
        "gpu-int8-projections requires GPU-only KV and Performance mode");
  if (int8_projection_experiment &&
      storage != vulformer::ActivationStorageMode::Float32)
    return invalid("gpu-int8-projections requires Float32 activation storage");
  if (float16_projection_experiment &&
      storage != vulformer::ActivationStorageMode::Float16)
    return invalid(
        "gpu-float16-projections requires Float16 activation storage");
  if (float16_projection_experiment && fused_attention_experiment)
    return invalid("gpu-float16-projections does not yet support the compiled "
                   "gpu-fused-attention path");
  if (float16_projection_experiment &&
      (params.kv_placement != VULFORMER_KV_PLACEMENT_CPU ||
       params.computation_mode != VULFORMER_COMPUTATION_MODE_PERFORMANCE))
    return invalid(
        "gpu-float16-projections currently requires CPU KV and Performance "
        "mode");
  if (fused_attention_experiment &&
      (params.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY ||
       params.computation_mode != VULFORMER_COMPUTATION_MODE_PERFORMANCE ||
       storage != vulformer::ActivationStorageMode::Float32))
    return invalid(
        "gpu-fused-attention requires GPU-only KV, Performance mode, and "
        "Float32 activation storage");
  // Numeric availability belongs to the selected physical backend and device,
  // including the completed common attention kernels in both modes.
  if (params.failure_diagnostic_capacity != 0)
    return invalid("failure_diagnostic_capacity is reserved and must be zero");
  if (params.tool_profile < VULFORMER_TOOL_PROFILE_NONE ||
      params.tool_profile > VULFORMER_TOOL_PROFILE_QWEN3_CODER)
    return invalid("unknown tool_profile");
  if (params.maximum_message_count == 0 &&
      params.tool_profile != VULFORMER_TOOL_PROFILE_NONE &&
      params.tool_profile != VULFORMER_TOOL_PROFILE_AUTO)
    return invalid("an explicit tool_profile requires nonzero maximum_message_count");
  if (params.maximum_message_count >
      vulformer::TemplarityChatHost::templarity_message_limit)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "maximum_message_count exceeds the Templarity limit");
  if (params.maximum_message_count > std::numeric_limits<std::size_t>::max())
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "maximum_message_count is not representable");
  if (params.maximum_chat_json_nesting >
          std::numeric_limits<std::size_t>::max() ||
      params.maximum_chat_tool_bytes > std::numeric_limits<std::size_t>::max())
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "CHAT JSON/catalog capacity is not representable");
  if (params.batch_wait_timeout_ms >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::chrono::milliseconds::rep>::max()))
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "batch wait timeout is not representable");
  if (params.vulkan_layer_preparation_lane_count >
      std::numeric_limits<std::size_t>::max())
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "Vulkan preparation lane count is not representable");
  if (params.vulkan_finalization_lane_count >
      std::numeric_limits<std::size_t>::max())
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "Vulkan finalization lane count is not representable");
  if (params.execution_slot_idle_seconds >
      std::numeric_limits<std::uint32_t>::max())
    return invalid("execution slot idle seconds exceed the supported range");
  const auto prefill_maximum = params.physical_prefill_maximum_rows
      ? params.physical_prefill_maximum_rows : params.physical_batch_token_limit;
  if (prefill_maximum > params.physical_batch_token_limit)
    return invalid("maximum prefill rows exceed the physical batch token limit");
  if (params.physical_prefill_minimum_rows > prefill_maximum)
    return invalid("minimum prefill rows exceed the maximum prefill rows");
  if (params.vulkan_gemm_tuning_budget_ms >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::chrono::nanoseconds::rep>::max() / 1000000))
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "Vulkan GEMM tuning budget is not representable");
  if (params.vulkan_gemm_tuning_verbose > 1)
    return invalid("Vulkan GEMM tuning verbose flag is invalid");
  if (params.vulkan_gemm_tuning_save_path &&
      params.vulkan_gemm_tuning_load_path)
    return invalid("Vulkan GEMM tuning save and load are mutually exclusive");
  if ((params.vulkan_gemm_tuning_save_path &&
       !*params.vulkan_gemm_tuning_save_path) ||
      (params.vulkan_gemm_tuning_load_path &&
       !*params.vulkan_gemm_tuning_load_path))
    return invalid("Vulkan GEMM tuning path is empty");
  if (params.vulkan_startup_cache_directory && !*params.vulkan_startup_cache_directory)
    return invalid("Vulkan startup cache directory is empty");
  const std::array live_values{
      params.worker_count,
      params.active_request_capacity,
      params.pending_admission_capacity,
      params.ready_work_capacity,
      params.physical_batch_member_limit,
      params.physical_batch_token_limit,
      params.stream_event_capacity_per_request,
      params.maximum_input_bytes,
      params.maximum_client_request_id_bytes,
      params.maximum_model_id_bytes,
      params.maximum_stop_string_bytes,
      params.maximum_stop_string_count,
      params.maximum_prompt_tokens,
  };
  if (forward_only && !params.retained_result_capacity)
    return invalid("host result retention requires a generation service");
  if ((!forward_only && params.maximum_completion_tokens == 0) ||
      std::any_of(live_values.begin(), live_values.end(),
                  [](std::uint64_t value) { return value == 0; }))
    return invalid("live service parameter values must be nonzero");
  if ((!forward_only && params.maximum_completion_tokens > std::numeric_limits<std::size_t>::max()) ||
      params.retained_result_capacity > std::numeric_limits<std::size_t>::max() ||
      std::any_of(live_values.begin(), live_values.end(),
                  [](std::uint64_t value) {
                    return value > std::numeric_limits<std::size_t>::max();
                  }))
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "service parameter capacity is not representable");
  if (params.workspace_limit_bytes > std::numeric_limits<std::size_t>::max())
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "execution workspace planning budget is not representable");
  if (params.maximum_retained_text_bytes >
      std::numeric_limits<std::size_t>::max())
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "retained generated-text capacity is not representable");
  return std::nullopt;
}

// Maps the public service choice once into the canonical internal storage
// authority; arithmetic and conversion remain owned by the selected package.
vulformer::ActivationStorageMode
activation_storage_mode(vulformer_activation_storage mode) {
  switch (mode) {
  case VULFORMER_ACTIVATION_STORAGE_FLOAT32:
    return vulformer::ActivationStorageMode::Float32;
  case VULFORMER_ACTIVATION_STORAGE_FLOAT16:
    return vulformer::ActivationStorageMode::Float16;
  case VULFORMER_ACTIVATION_STORAGE_BFLOAT16:
    return vulformer::ActivationStorageMode::BFloat16;
  }
  throw std::invalid_argument("activation storage mode is invalid");
}

// Maps the public arithmetic choice once into the engine's immutable mode;
// each backend remains responsible for selecting its matching implementation.
vulformer::ComputationMode
computation_mode(vulformer_computation_mode computation_mode) {
  switch (computation_mode) {
  case VULFORMER_COMPUTATION_MODE_PERFORMANCE:
    return vulformer::ComputationMode::Performance;
  case VULFORMER_COMPUTATION_MODE_CORRECTNESS:
    return vulformer::ComputationMode::Correctness;
  }
  throw std::invalid_argument("computation mode is invalid");
}

vulformer::CpuTransformerGemmPolicy
cpu_gemm_policy(const vulformer_service_params &params) {
  auto policy = vulformer::ordinary_cpu_transformer_gemm_policy(
      computation_mode(params.computation_mode));
  if (params.cpu_gemm_input == VULFORMER_CPU_GEMM_INPUT_FLOATING)
    policy.input = vulformer::CpuPackedGemmInputPolicy::FloatingOnly;
  return policy;
}

// Rebuilds one service-private package through its existing family factory so
// multiple services can select different storage from the same model handle.
ModelPackage bind_activation_storage(const ModelPackage &package,
                                     vulformer::ActivationStorageMode mode) {
  return std::visit(
      [mode](const auto &owner) -> ModelPackage {
        using Owner = std::remove_cv_t<
            typename std::decay_t<decltype(owner)>::element_type>;
        if (mode == vulformer::ActivationStorageMode::Float32)
          return owner;
        if constexpr (std::is_same_v<Owner, vulformer::Gemma4DenseModelPackage>)
          return vulformer::make_gemma4_dense_activation_storage_package(*owner,
                                                                         mode);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::LlamaDenseModelPackage>)
          return vulformer::make_llama_dense_activation_storage_package(*owner,
                                                                        mode);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::SmolLM3ModelPackage>)
          return vulformer::make_smollm3_activation_storage_package(*owner,
                                                                    mode);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::RoutedGgufModelPackage>)
          throw std::invalid_argument(
              "routed GGUF activation storage requires Float32");
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::Qwen3DenseModelPackage>)
          return vulformer::make_qwen3_dense_activation_storage_package(*owner,
                                                                        mode);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::Gemma3DenseModelPackage>)
          return vulformer::make_gemma3_dense_activation_storage_package(*owner,
                                                                         mode);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::MixtralModelPackage>)
          return vulformer::make_mixtral_activation_storage_package(*owner,
                                                                    mode);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::Gemma4MoeModelPackage>)
          return vulformer::make_gemma4_moe_activation_storage_package(*owner,
                                                                       mode);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::Qwen3MoeModelPackage>)
          return vulformer::make_qwen3_moe_activation_storage_package(*owner,
                                                                      mode);
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::QwenHybridModelPackage>)
          throw SelectedPlacementUnsupported(
              "Qwen hybrid recurrence requires Float32 activation storage");
        else if constexpr (std::is_same_v<Owner, vulformer::DenseTransformerExecutionModel>)
          throw SelectedPlacementUnsupported("Qwen 4 requires Float32 activation storage");
        else if constexpr (std::is_same_v<Owner, vulformer::GptOssModelPackage>)
          return vulformer::make_gpt_oss_activation_storage_package(*owner,
                                                                    mode);
        else if constexpr (std::is_same_v<
                               Owner, vulformer::diffusion_gemma::ModelPackage>)
          throw SelectedPlacementUnsupported(
              "DiffusionGemma requires Float32 activation storage");
        else if constexpr (std::is_same_v<Owner,
                                          vulformer::DeepSeekV2ModelPackage>)
          return vulformer::make_deepseek_v2_activation_storage_package(*owner,
                                                                        mode);
        else {
          static_assert(
              std::is_same_v<Owner, vulformer::DeepSeekV3ModelPackage>);
          return vulformer::make_deepseek_v3_activation_storage_package(*owner,
                                                                        mode);
        }
      },
      package);
}

template <class Limits>
void set_forward_head(Limits &limits, bool forward_only) {
  if constexpr (requires { limits.output_demand; })
    limits.output_demand = forward_only
        ? vulformer::DenseTransformerOutputDemand::NormalizedHiddenStates
        : vulformer::DenseTransformerOutputDemand::FullLogits;
  else if (forward_only)
    throw std::invalid_argument("selected service does not implement a forward head");
}

vulformer::ProductionEngineConstruction
make_diffusion_gemma_engine(const ModelState &model,
                            const vulformer_service_params &params,
                            const vulformer::ServiceCapacityPlan &capacity) {
  const auto &package = *std::get<
      std::shared_ptr<const vulformer::diffusion_gemma::ModelPackage>>(
      model.package);
  const auto active = static_cast<std::size_t>(params.active_request_capacity);
  const auto pending =
      static_cast<std::size_t>(params.pending_admission_capacity);
  const auto rows = static_cast<std::size_t>(params.physical_batch_token_limit);
  const auto batch = std::min<std::size_t>(params.physical_batch_member_limit,
                                           rows / package.canvas_length);
  const auto history_entries = params.retained_continuation_capacity;
  constexpr auto identity_bytes_per_entry =
      std::string_view("native:3:1").size() + std::string_view("model").size();
  const auto identity_bytes = vulformer::checked_mul(
      static_cast<std::size_t>(history_entries), identity_bytes_per_entry);
  return vulformer::diffusion_gemma::make_cpu_service_construction(
      {package,
       {static_cast<std::size_t>(model.context_limit),
        std::min(static_cast<std::size_t>(capacity.prefill_chunk_tokens),
                 std::max(package.canvas_length,
                          params.maximum_message_count && model.chat_image_model
                              ? model.chat_image_model->embedded_soft_tokens
                              : 0)),
        static_cast<std::size_t>(params.worker_count)},
       {static_cast<std::size_t>(params.ready_work_capacity), batch, rows,
        static_cast<std::size_t>(capacity.required_workspace_bytes)},
       active,
       pending,
       std::max({active, pending,
                 static_cast<std::size_t>(params.retained_result_capacity)}),
       {static_cast<std::size_t>(history_entries),
        static_cast<std::size_t>(params.retained_history_token_capacity),
        identity_bytes},
       params.retained_result_capacity == 0,
       has_dynamic_execution_slots(params),
       std::chrono::seconds(params.execution_slot_idle_seconds)},
      model.tokenizer);
}

vulformer::ProductionEngineConfig make_engine_config(
    const ModelState &model, const vulformer_service_params &params,
    bool forward_only, const vulformer::ServiceCapacityPlan &capacity_plan,
    std::string *preallocation_failure_diagnostic,
    std::size_t *planned_vulkan_device_requirement_bytes,
    std::optional<vulformer::NativeMtpConfiguration> &mtp_configuration
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    std::weak_ptr<vulformer::TransformerVulkanBackend> *selected_weight_backend
#endif
) {
  (void)checked_selected_device(model);
  if (model.mtp_assistant && !forward_only)
    mtp_configuration.emplace().draft_tokens = model.mtp_draft_tokens;
  constexpr std::size_t tokens_per_page = 16;
  const auto size_parameter = [](std::uint64_t value) {
    const auto represented = vulformer::checked::try_narrow<std::size_t>(value);
    if (!represented)
      throw std::overflow_error(
          "service parameter capacity is not representable");
    return represented.value();
  };
  const auto active_capacity = size_parameter(params.active_request_capacity);
  const auto selected_kv_format = [&]() -> std::optional<vulformer::KvBlockFormat> {
    switch (params.kv_storage_mode) {
    case VULFORMER_KV_STORAGE_F32:
      return std::nullopt;
    case VULFORMER_KV_STORAGE_Q4_16_F16:
      return vulformer::KvBlockFormat::Q4_16_F16;
    case VULFORMER_KV_STORAGE_Q8_32_F32:
      return vulformer::KvBlockFormat::Q8_32_F32;
    case VULFORMER_KV_STORAGE_Q10_32_F32:
      return vulformer::KvBlockFormat::Q10_32_F32;
    default:
      throw std::logic_error("service KV storage mode was not resolved");
    }
  }();
  std::shared_ptr<vulformer::CpuLayeredKvPageManager> page_manager;
  const auto make_cpu_page_manager = [&](std::span<const int> resident_layers)
      -> std::shared_ptr<vulformer::CpuLayeredKvPageManager> {
    const auto maximum_cached = vulformer::cached_token_capacity_requirement(
        size_parameter(params.maximum_prompt_tokens),
        size_parameter(params.maximum_completion_tokens), tokens_per_page);
    const auto token_capacity = size_parameter(
        std::min<std::uint64_t>(model.context_limit, maximum_cached.tokens));
    const auto pages_per_request =
        std::max<std::size_t>(1, vulformer::checked_cached_token_page_count(
                                     token_capacity, tokens_per_page));
    const auto page_capacity =
        vulformer::checked::try_multiply(pages_per_request, active_capacity);
    if (!page_capacity)
      throw std::overflow_error("service KV page capacity overflows");
    const auto pages = page_capacity.value();
    std::size_t layers = 0;
    std::size_t kv_width = 0;
    std::size_t value_width = 0;
    std::size_t kv_head_count = 0;
    std::optional<vulformer::RequestPagedKvConfig> heterogeneous_kv;
    std::visit(
        [&](const auto &owner) {
          using Owner = std::remove_cv_t<
              typename std::decay_t<decltype(owner)>::element_type>;
          if constexpr (std::is_same_v<Owner,
                                       vulformer::DeepSeekV2ModelPackage>) {
            layers = owner->config().layer_count;
            kv_head_count = 1;
            kv_width = owner->config().kv_low_rank_width;
            value_width = owner->config().query_key_rotary_width;
          } else if constexpr (!std::is_same_v<
                                   Owner, vulformer::DeepSeekV2ModelPackage> &&
                               !std::is_same_v<
                                   Owner, vulformer::DeepSeekV3ModelPackage>) {
            const auto &owner_config = owner->config();
            layers = owner_config.layer_count;
            if constexpr (std::is_same_v<Owner,
                                         vulformer::QwenHybridModelPackage> ||
                          std::is_same_v<Owner, vulformer::DenseTransformerExecutionModel>) {
              heterogeneous_kv =
                  vulformer::plan_dense_transformer_paged_kv_geometry(
                      owner_config);
              if (!heterogeneous_kv->layer_count) {
                heterogeneous_kv.reset();
                layers = 0;
              } else {
                heterogeneous_kv->request = vulformer::RequestId{1};
                heterogeneous_kv->tokens_per_page =
                    static_cast<int>(tokens_per_page);
              }
            } else if constexpr (std::is_same_v<
                                     Owner,
                                     vulformer::Gemma4DenseModelPackage>) {
              heterogeneous_kv = vulformer::gemma4_dense_paged_kv_config(
                  owner_config, vulformer::RequestId{1},
                  static_cast<int>(tokens_per_page));
            } else if constexpr (std::is_same_v<
                                     Owner, vulformer::Gemma4MoeModelPackage>) {
              heterogeneous_kv =
                  vulformer::plan_dense_transformer_paged_kv_geometry(
                      vulformer::common_gemma4_moe_execution_config(*owner));
              heterogeneous_kv->request = vulformer::RequestId{1};
              heterogeneous_kv->tokens_per_page =
                  static_cast<int>(tokens_per_page);
            } else {
              kv_head_count = owner_config.kv_head_count;
              const auto width = vulformer::checked::try_multiply(
                  owner_config.kv_head_count, owner_config.head_dimension);
              if (!width)
                throw std::overflow_error("service KV width overflows");
              kv_width = width.value();
            }
          }
        },
        model.package);
    if (!layers && !heterogeneous_kv)
      return {};
    if (heterogeneous_kv) {
      heterogeneous_kv->resolve_layer_geometry();
      heterogeneous_kv->validate();
      const auto &declaration = *heterogeneous_kv;
      std::vector<vulformer::KvLayerByteGeometry> physical(
          static_cast<size_t>(declaration.physical_layer_count()));
      std::vector<int> owners;
      for (int layer = 0; layer < declaration.layer_count; ++layer) {
        const int owner = declaration.storage_layer(layer);
        if (owner != layer)
          continue;
        const auto &shape = declaration.layer(layer);
        physical[static_cast<size_t>(owner)] = {
            -1, shape.kv_head_count, shape.key_head_dim, shape.value_head_dim};
        owners.push_back(owner);
      }
      for (int layer = 0; layer < declaration.physical_layer_count(); ++layer) {
        if (physical[static_cast<size_t>(layer)].kv_head_count != 0)
          continue;
        physical[static_cast<size_t>(layer)] =
            physical[static_cast<size_t>(declaration.storage_layer(layer))];
      }
      const auto selected_owners = resident_layers.empty()
                                       ? std::span<const int>(owners)
                                       : resident_layers;
      const auto represented_physical =
          vulformer::checked::try_narrow<int>(physical.size());
      const auto represented_pages = vulformer::checked::try_narrow<int>(pages);
      if (!represented_physical || !represented_pages)
        throw std::overflow_error("service layered KV extent overflows");
      return std::make_shared<vulformer::CpuLayeredKvPageManager>(
          represented_physical.value(), represented_pages.value(),
          static_cast<int>(tokens_per_page), physical, selected_owners,
          selected_kv_format);
    }
    const auto represented_layers = vulformer::checked::try_narrow<int>(layers);
    const auto represented_pages = vulformer::checked::try_narrow<int>(pages);
    const auto represented_width =
        vulformer::checked::try_narrow<int>(kv_width);
    const auto represented_value_width = vulformer::checked::try_narrow<int>(
        value_width ? value_width : kv_width);
    if (!represented_layers || !represented_pages || !represented_width ||
        !represented_value_width)
      throw std::overflow_error("service KV geometry is not representable");
    const auto heads = vulformer::checked::try_narrow<int>(kv_head_count);
    if (!heads || heads.value() <= 0 || represented_width.value() % heads.value() ||
        represented_value_width.value() % heads.value())
      throw std::invalid_argument("CPU KV row widths do not match the physical head count");
    const std::vector<vulformer::KvLayerByteGeometry> owners(layers, {
        -1, heads.value(), represented_width.value() / heads.value(),
        represented_value_width.value() / heads.value()});
    const bool encoded_latent =
        model.kind == vulformer::ProductionEngineModelKind::DeepSeekV2 && selected_kv_format;
    return std::make_shared<vulformer::CpuLayeredKvPageManager>(
        represented_layers.value(), represented_pages.value(),
        static_cast<int>(tokens_per_page), owners, resident_layers,
        selected_kv_format, encoded_latent);
  };
  if (params.kv_placement == VULFORMER_KV_PLACEMENT_CPU &&
      model.kind != vulformer::ProductionEngineModelKind::DeepSeekV3)
    page_manager = make_cpu_page_manager({});

  vulformer::ProductionEngineConfig config;
  config.tokenizer = model.tokenizer;
  config.activation_storage =
      activation_storage_mode(params.activation_storage);
  config.computation_mode = computation_mode(params.computation_mode);
  config.cpu_gemm_input = cpu_gemm_policy(params).input;
  config.batch_wait_timeout =
      std::chrono::milliseconds(static_cast<std::chrono::milliseconds::rep>(
          params.batch_wait_timeout_ms));
  config.immediate_prefill_start = params.prefill_experiment.selection != 0;
  const auto active = size_parameter(params.active_request_capacity);
  const auto pending = size_parameter(params.pending_admission_capacity);
  config.host_result_retention = params.retained_result_capacity == 0;
  config.dynamic_execution_slots = has_dynamic_execution_slots(params);
  config.wait_for_occupied_execution_slots =
      (params.experimental_features & VULFORMER_EXPERIMENTAL_WAIT_FOR_GPU_KV_ADMISSION) != 0;
  config.execution_slot_idle_interval =
      std::chrono::seconds(params.execution_slot_idle_seconds);
  // Terminal host records live outside the backend handoff. Reserve bounded
  // handoff entries for the native execution and pending-admission windows.
  const auto retained = config.host_result_retention
                            ? std::max(active, pending)
                            : size_parameter(params.retained_result_capacity);
  const auto workers = size_parameter(params.worker_count);
  const auto ready = size_parameter(params.ready_work_capacity);
  const auto batch_members = size_parameter(params.physical_batch_member_limit);
  const auto batch_tokens = size_parameter(params.physical_batch_token_limit);
  const auto continuation_producers =
      vulformer::checked_add(active, std::size_t{1});
  const auto history_entries =
      size_parameter(params.retained_continuation_capacity);
  const auto history_tokens =
      size_parameter(params.retained_history_token_capacity);
  // The native renderer key has one validated input-kind digit and one
  // thinking-mode digit; positional semantics are fixed by the loaded model.
  constexpr auto identity_bytes_per_entry =
      std::string_view("native:3:1").size() + std::string_view("model").size();
  const auto identity_bytes = vulformer::checked::try_multiply(
      history_entries, identity_bytes_per_entry);
  if (!identity_bytes)
    throw std::overflow_error("retained identity capacity overflows");
  // Resource-affecting history policy is resolved before any backend planning
  // or allocation. The same actual service limits reach the cold inventory.
  const auto configure_service_history = [&](auto &limits) {
    if constexpr (requires { limits.retained_continuations; }) {
      limits.retained_continuations = {
          history_entries, history_tokens, identity_bytes.value()};
      if (params.experimental_features & VULFORMER_EXPERIMENTAL_CPU_KV_PREFIX) {
        if constexpr (requires { limits.cpu_kv_prefix_reuse; })
          limits.cpu_kv_prefix_reuse = vulformer::CpuKvPrefixReuse::Shared;
        else
          throw std::invalid_argument(
              "shared CPU KV prefixes are unavailable for this execution service");
      }
      if (params.experimental_features & VULFORMER_EXPERIMENTAL_VULKAN_KV_PREFIX_COPY) {
        if constexpr (requires { limits.copy_shared_vulkan_prefix; })
          limits.copy_shared_vulkan_prefix = true;
        else
          throw std::invalid_argument(
              "Vulkan prefix copy is unavailable for this execution service");
      }
      if constexpr (requires { limits.idle_gpu_kv_eviction; })
        limits.idle_gpu_kv_eviction = params.idle_gpu_kv_eviction != 0;
    } else if (history_entries)
      throw std::invalid_argument("continuation is not integrated for this service");
  };
#ifdef VULFORMER_ENABLE_VULKAN
  const auto common_service_limits = [](const auto &limits) {
    if constexpr (requires { limits.for_common_service(); })
      return limits.for_common_service();
    else
      return limits;
  };
#endif
  const auto prompt = size_parameter(std::min<std::uint64_t>(
      params.maximum_prompt_tokens, model.context_limit));
  const auto completion = size_parameter(std::min<std::uint64_t>(
      params.maximum_completion_tokens, model.context_limit));
  const auto maximum_request_tokens = size_parameter(std::min<std::uint64_t>(
      model.context_limit,
      vulformer::checked_service_capacity_add(params.maximum_prompt_tokens,
                                              vulformer::cached_generated_input_count(params.maximum_completion_tokens))));
  const auto floats = [](std::uint64_t bytes) {
    const auto represented =
        vulformer::checked::try_narrow<std::size_t>(bytes / sizeof(float));
    if (bytes % sizeof(float) || !represented)
      throw std::overflow_error(
          "service execution workspace is not Float32 representable");
    return represented.value();
  };
  const auto provisional_floats =
      floats(vulformer::checked_service_capacity_add(
          capacity_plan.provisional_workspace_bytes,
          capacity_plan.request_workspace_bytes));
  const auto physical_workspace_floats =
      floats(capacity_plan.physical_workspace_bytes);
  const auto expert_workspace_floats =
      floats(capacity_plan.expert_workspace_bytes);
  const bool common_routed_cpu =
      (model.kind == vulformer::ProductionEngineModelKind::Mixtral ||
       model.kind == vulformer::ProductionEngineModelKind::Qwen3Moe ||
       model.kind == vulformer::ProductionEngineModelKind::Gemma4Moe ||
       model.kind == vulformer::ProductionEngineModelKind::GptOss) &&
      !std::holds_alternative<
          std::shared_ptr<const vulformer::RoutedGgufModelPackage>>(
          model.package) &&
      may_execute_cpu_weights(model, params);
  const auto cpu_routed_provisional_floats =
      floats(capacity_plan.provisional_workspace_bytes);
  const auto cpu_routed_arena_floats =
      floats(capacity_plan.request_workspace_bytes);

  vulformer::execution_startup_diagnostic("native", "workspace-structure", "begin");
  const auto physical_workspace = physical_workspace_floats_per_row(
      model, prompt, cpu_gemm_policy(params),
      forward_only
          ? vulformer::DenseTransformerOutputDemand::NormalizedHiddenStates
          : vulformer::DenseTransformerOutputDemand::FullLogits);
  vulformer::execution_startup_diagnostic("native", "workspace-structure", "end");
  const auto roots_from_workspace =
      vulformer::checked_ceil_div(physical_workspace, 1024);
  const auto gemm_roots =
      std::max(workers, std::max<std::size_t>(4, roots_from_workspace));
  const auto prefill_maximum_rows = params.physical_prefill_maximum_rows
      ? size_parameter(params.physical_prefill_maximum_rows) : batch_tokens;
  const auto prefill_tokens = std::min(prompt, prefill_maximum_rows);
  config.execution_workspace_bytes =
      static_cast<std::size_t>(capacity_plan.required_workspace_bytes);
  config.physical_execution_rows = batch_tokens;
#ifdef VULFORMER_ENABLE_VULKAN
  const vulformer::TransformerVulkanGemmTuning gemm_tuning{
      std::chrono::milliseconds(params.vulkan_gemm_tuning_budget_ms),
      params.vulkan_gemm_tuning_verbose != 0,
      params.vulkan_gemm_tuning_save_path ? params.vulkan_gemm_tuning_save_path : "",
      params.vulkan_gemm_tuning_load_path ? params.vulkan_gemm_tuning_load_path : "",
      {}};
  vulformer::Gemma4MtpVulkanProjectionAllocation startup_mtp;
  std::shared_ptr<vulformer::VulkanRuntime> startup_mtp_runtime;
  std::optional<vulformer::LocalDeviceHandle> startup_mtp_device;
  std::shared_ptr<const vulformer::Qwen4MtpVulkanPlan> startup_qwen4_mtp;
  // The same runtime must own the early assistant and the eventual target
  // backend, including diagnostic timing mode's otherwise uncached runtimes.
  std::shared_ptr<const vulformer::VulkanStartupCache> startup_cache;
  std::map<std::size_t, std::shared_ptr<vulformer::VulkanRuntime>> cache_runtimes;
  if (params.vulkan_startup_cache_directory) {
    std::filesystem::create_directories(params.vulkan_startup_cache_directory);
    startup_cache = std::make_shared<const vulformer::VulkanStartupCache>(
        params.vulkan_startup_cache_directory, vulformer::execution_diagnostic_logging_enabled());
  }
  const auto service_runtime = [&](std::size_t index) {
    if (startup_mtp_runtime && startup_mtp_runtime->place() ==
        vulformer::Place::local_gpu(static_cast<int>(index)))
      return startup_mtp_runtime;
    if (!startup_cache)
      return transformer_service_vulkan_runtime(index);
    auto &runtime = cache_runtimes[index];
    if (!runtime) {
      vulformer::VulkanRuntimeOptions options;
      options.startup_cache = startup_cache;
      options.startup_cache_directory = params.vulkan_startup_cache_directory;
      runtime = std::make_shared<vulformer::VulkanRuntime>(static_cast<int>(index), std::move(options));
    }
    return runtime;
  };
  const auto mtp_charge = [&](vulformer::LocalDeviceHandle device) {
    return startup_mtp_device && device == *startup_mtp_device
        ? startup_mtp.device_bytes : std::uint64_t{0};
  };
  const auto target_model_budget = [&](const OwnedDevice &device) {
    return device.memory_limit - std::min(device.memory_limit, mtp_charge(device.handle));
  };
  const auto selected_gpu_count =
      std::count_if(model.devices.begin(), model.devices.end(),
                    [](const OwnedDevice &device) {
                      return vulkan_device_index(device.id).has_value();
                    });
  // A cross-device cyclic Visit may hold a separate singleton layer for
  // every admitted request until all provider routes are ready to submit.
  // Charge one core generation per possible holder before admission; two
  // banks suffice for the original single-device two-live experiment.
  const std::size_t gpip_banks =
      (params.experimental_features & VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS)
          ? selected_gpu_count > 1 ? std::max(std::size_t{2}, active)
                                   : std::size_t{2}
          : std::size_t{1};
  // The provisional multi-device plan precedes per-device placement, but its
  // shared arena still belongs to the already selected Vulkan devices. Using
  // the portable 128 MiB fallback here can reject a valid larger physical
  // workspace before the selected-runtime replan is reached.
  std::optional<std::uint64_t> selected_shared_descriptor_range;
  for (const auto &device : model.devices) {
    const auto index = vulkan_device_index(device.id);
    if (!index)
      continue;
    const auto runtime = service_runtime(*index);
    if (!runtime)
      continue;
    const auto range = runtime->capability_snapshot()
                           .single_storage_buffer_limit();
    selected_shared_descriptor_range = selected_shared_descriptor_range
                                           ? std::min(*selected_shared_descriptor_range,
                                                      range)
                                           : range;
  }
  const bool weight_offloading =
      params.kv_placement == VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD;
  const bool weight_aligned_kv = weight_offloading ||
      params.kv_placement == VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED;
  const bool automatic_gpu_placement =
      model.auto_balance_selected_gpus || weight_offloading;
  const bool adaptive_cpu_placement =
      automatic_adaptive_cpu_layers(model, params);
  using ServiceAllocation = vulformer::TransformerVulkanServiceAllocation;
  const auto selected_kv_mode =
      params.kv_placement == VULFORMER_KV_PLACEMENT_CPU
          ? ServiceAllocation::KvMode::Cpu
      : params.kv_placement == VULFORMER_KV_PLACEMENT_ADAPTIVE
          ? ServiceAllocation::KvMode::AdaptiveGpu
          : ServiceAllocation::KvMode::FixedGpu;
  const auto service_kv_geometry = [&](const auto &configuration) {
    auto geometry = vulformer::plan_dense_transformer_paged_kv_geometry(configuration);
    geometry.tokens_per_page = static_cast<int>(tokens_per_page);
    geometry.block_format = selected_kv_format;
    geometry.encoded_key_only = configuration.mla_attention && selected_kv_format.has_value();
    return geometry;
  };
  const auto uses_live_weight_offload = [&](const auto &configuration) {
    return weight_offloading && configuration.paged_attention_layer_count();
  };
  const auto uses_cold_weight_home = [&](const auto &configuration) {
    return uses_live_weight_offload(configuration) &&
        vulformer::TransformerVulkanColdWeightPlan::supports(configuration);
  };
  const auto uses_primary_weight_offload = [&](const auto &configuration) {
    return uses_live_weight_offload(configuration) &&
        configuration.activation_storage == vulformer::ActivationStorageMode::Float32 &&
        !configuration.ple_enabled && !configuration.gated_delta &&
        std::ranges::count_if(model.devices, [&](const auto &device) {
          return vulkan_device_index(device.id).has_value();
        }) == 1;
  };
  const auto select_local_service = [&](const auto &profile, const auto &runtime,
      const auto &assignment, const auto handle) {
    const auto places = assignment.dense_layer_places();
    const bool has_cpu_layer = std::any_of(places.begin(), places.end(),
        [&](const auto place) {
          return assignment.inventory().device(place).kind == vulformer::LocalDeviceKind::Cpu;
        });
    const bool cpu_layers_use_gpu_attention =
        params.kv_placement != VULFORMER_KV_PLACEMENT_CPU &&
        (!(weight_aligned_kv && has_cpu_layer) ||
         uses_cold_weight_home(profile.config()));
    auto selection = uses_primary_weight_offload(profile.config())
        ? ServiceAllocation::primary_selection(
              runtime, profile.model_instance(), profile.config(),
              service_kv_geometry(profile.config()), {}, selected_kv_mode, true,
              profile.qwen4_source().get())
        : ServiceAllocation::local_selection(
              runtime, profile.model_instance(), profile.config(),
              service_kv_geometry(profile.config()), assignment, handle,
              selected_kv_mode, cpu_layers_use_gpu_attention, profile.qwen4_source().get());
    selection.reloadable_weights = uses_live_weight_offload(profile.config());
    if (params.kv_gpu_pool_tokens && selection.kv_mode != ServiceAllocation::KvMode::Cpu)
      selection.exact_kv_pages = vulformer::checked_cached_token_page_count(
          size_parameter(params.kv_gpu_pool_tokens), tokens_per_page);
    return selection;
  };
  using PrefillWorkspaceShape = vulformer::TransformerPrefillWorkspaceShape;
  const bool serial_prefill_conversion =
      (params.experimental_features &
       VULFORMER_EXPERIMENTAL_SERIAL_PREFILL_INPUT_CONVERSION) != 0;
  const bool serial_tiled_conversion =
      (params.experimental_features &
       VULFORMER_EXPERIMENTAL_SERIAL_TILED_PREFILL_INPUT_CONVERSION) != 0;
  const auto plan_common_vulkan_backend =
      [&](const vulformer::TransformerVulkanExecutionProfile &profile,
          PrefillWorkspaceShape shape, std::size_t resident_mla_rows) {
        // Independent singleton programs need two precharged command/graph
        // lanes before either request is admitted. The explicit two-bank
        // experiment is the only production selector for this mode.
        const bool two_live_direct =
            gpip_banks == 2 && active >= 2 &&
            !profile.config().has_routed_experts() &&
            !profile.config().ple_enabled &&
            profile.supports_decode_cohort_evaluation(1, 1);
        // Diagnostic timing constructs an isolated selected runtime below.
        // Its provisional plan must not reject legal backing extents using
        // Vulkan's 128 MiB minimum before that runtime can supply the actual
        // descriptor range. The selected-runtime replan remains authoritative.
        const auto provisional_shared_descriptor_range =
            selected_shared_descriptor_range.value_or(
                vulformer::execution_diagnostic_timing_enabled()
                    ? static_cast<std::uint64_t>(UINT32_MAX)
                    : 128ULL * 1024ULL * 1024ULL);
        const bool native_qwen4_draft = profile.qwen4_source() && !forward_only &&
            (model.mtp_draft_tokens || model.qwen4_mtp_auto);
        const auto verification_rows = model.mtp_assistant || native_qwen4_draft
            ? std::min({batch_tokens, profile.config().maximum_sequence_length,
                        model.mtp_draft_tokens ? model.mtp_draft_tokens + 1
                            : model.qwen4_mtp_auto ? batch_tokens
                                                   : vulformer::kGemma4MtpVerificationRows})
            : 1;
        const auto qwen4_feedback_rows = native_qwen4_draft
            ? std::max(verification_rows,
                       std::min({batch_tokens, prefill_maximum_rows,
                                 profile.config().maximum_sequence_length}))
            : 0;
        auto planned = vulformer::plan_transformer_vulkan_backend(
            profile, active, shape.request_rows, batch_members,
            shape.batch_rows,
            std::max(two_live_direct ? std::size_t{2} : std::size_t{1},
                     size_parameter(params.vulkan_finalization_lane_count)),
            std::max(
                two_live_direct ? std::size_t{2} : std::size_t{1},
                size_parameter(params.vulkan_layer_preparation_lane_count)),
            0, params.kv_gpu_pool_tokens != 0 ||
                   uses_live_weight_offload(profile.config()), nullptr, nullptr,
            tokens_per_page, gpip_banks,
            (params.experimental_features &
             VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP) != 0,
            params.prefill_experiment.selection == 3, UINT32_MAX,
            provisional_shared_descriptor_range,
            params.kv_command_capacity_granularity_pages,
            forward_only ? vulformer::DenseTransformerOutputDemand::
                               NormalizedHiddenStates
                         : vulformer::DenseTransformerOutputDemand::FullLogits,
            has_dynamic_execution_slots(params),
            shape.serial_native, shape.serial_tiled, resident_mla_rows,
            !forward_only, verification_rows, qwen4_feedback_rows);
        if (two_live_direct)
          planned.program_concurrency = vulformer::
              TransformerVulkanProgramConcurrency::TwoLiveExperimental;
        planned.gemm_command_cache_entries = size_parameter(params.gemm_command_cache_entries);
        planned.attention_command_cache_entries = size_parameter(params.attention_command_cache_entries);
        planned.prefill_compiled_parameter_bank =
            params.prefill_experiment.compiled_reader != 0;
        planned.multi_member_layer_composition =
            (params.experimental_features &
             VULFORMER_EXPERIMENTAL_GPIP_LAYER_COMPOSITION) != 0;
        planned.independent_prefill_overlap =
            (params.experimental_features &
             VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP) != 0;
        // Resolve original model tensor identities against the very resident
        // traversal used by this backend before any Vulkan weight allocation.
        // The loaded CPU package and validated whole-GPU profile establish the
        // two current provider capabilities; mixed selection remains separate.
        std::vector<vulformer::FixedWeightUnit> source_units;
        const auto supported = [](const auto &) { return true; };
        if (model.format == "gguf") {
          const auto &qwen4 = profile.qwen4_source();
          const auto packed = qwen4 ? qwen4->gguf_source
              : profile.packed_source() ? profile.packed_source()
              : vulformer::load_packed_gguf_model_package(model.source_path);
          if (!packed)
            vulformer::process_fatal_invariant("validated GGUF package has no placement source");
          const auto tensors = std::span(packed->tensors());
          if (qwen4 && (!qwen4->gguf_backbone_tensor_count ||
                        qwen4->gguf_backbone_tensor_count > tensors.size()))
            vulformer::process_fatal_invariant("GGUF backbone inventory differs from its source");
          source_units = vulformer::fixed_weight_gguf_inventory(
              qwen4 ? tensors.first(qwen4->gguf_backbone_tensor_count) : tensors,
              profile.config().layer_count, profile.config().expert_count, supported, supported);
        } else {
          HFModel source;
          auto metadata_path = model.source_path;
          // Follow the selected package, not mere file presence: tiny GPT-OSS
          // fixtures can contain both a top-level model and original/ weights.
          if (model.kind == vulformer::ProductionEngineModelKind::GptOss) {
            const auto &gpt =
                std::get<std::shared_ptr<const vulformer::GptOssModelPackage>>(
                    model.package);
            if (gpt->packed_cpu_authority())
              metadata_path /= "original";
          }
          if (!source.load_tensor_metadata(metadata_path.string()))
            throw std::invalid_argument(
                "fixed weight source metadata is unavailable");
          source_units = vulformer::fixed_weight_hf_inventory(
              source.tensor_infos(), profile.config().layer_count, supported,
              supported);
        }
        auto resident_roles =
            vulformer::transformer_vulkan_resident_source_roles(
                profile, std::max(shape.batch_rows, planned.resident_mla_rows));
        if (model.format == "gguf" &&
            model.kind == vulformer::ProductionEngineModelKind::GptOss)
          vulformer::restore_gpt_oss_gguf_source_roles(resident_roles);
        planned.fixed_weight_sources =
            std::make_shared<const vulformer::FixedWeightSourceManifest>(
                std::move(source_units), std::move(resident_roles));
        return planned;
      };
  const auto common_vulkan_memory_diagnostic =
      [](std::string_view prefix,
         const vulformer::TransformerVulkanBackendLimits &planned,
         const vulformer::TransformerVulkanDeviceMemoryRequirement &requirement,
         const OwnedDevice &selected) {
        const auto shared =
            vulformer::checked_add(planned.request_workspace_bytes,
                                   planned.attention_bridge.device_bytes);
        const auto capacity = [&]() {
          if (!planned.service_allocation)
            return std::string("service_projection=not_resolved ");
          const auto heap = planned.service_allocation->selection.runtime
              ->selected_device_local_heap_index();
          return vulformer::VulkanModelCapacity(
              {requirement.model_construction_peak_bytes, requirement.execution_peak_bytes},
              planned.service_allocation->fixed_charge_by_heap()[heap],
              selected.memory_limit).diagnostic() + " ";
        }();
        return std::string(prefix) + capacity +
               "resident=" + std::to_string(planned.resident_bytes) +
               " weights=" +
               std::to_string(planned.weight_resident_device_bytes) +
               " shared=" + std::to_string(shared) + " request_per_slot=" +
               std::to_string(planned.maximum_per_request_workspace_bytes) +
               " request=" +
               std::to_string(planned.maximum_request_workspace_bytes) +
               " transient=" +
               std::to_string(planned.packed_gemm.transient_device_bytes) +
               " staging=" +
               std::to_string(planned.attention_bridge.staging_bytes) +
               " request_transfer_staging=" +
               std::to_string(planned.maximum_request_transfer_staging_bytes) +
               " build_peak=" +
               std::to_string(requirement.model_construction_peak_bytes) +
               " run_peak=" + std::to_string(requirement.execution_peak_bytes) +
               " available=" + std::to_string(selected.memory_limit) +
               " run_workspace=" +
               std::to_string(requirement.execution_workspace_bytes);
      };
  const auto startup_kv_pages = [](const auto &runtime, const auto &geometry,
                                   const auto &available, std::size_t workspace_roots) {
    using Registry = vulformer::VulkanKvFixedBufferRegistry;
    const auto layout = workspace_roots ? Registry::KvBackingLayout::SharedByteRanges
                                        : Registry::KvBackingLayout::SeparateStreams;
    return Registry::page_capacity_for_budget(runtime, geometry, available,
        std::numeric_limits<int>::max(), {}, layout, workspace_roots);
  };
  // Retains the checked pre-allocation plan in the public failure diagnostic;
  // otherwise a device allocation failure loses the only useful byte
  // breakdown before a service snapshot can exist.
  const auto make_common_vulkan_backend =
      [&](std::shared_ptr<const vulformer::TransformerVulkanExecutionProfile>
              profile,
          vulformer::TransformerVulkanBackendLimits planned,
          const OwnedDevice &selected, std::size_t device_index,
          const vulformer::PagedTransformerMultiRequestLimits &service_limits) {
        auto requirement =
            vulformer::transformer_vulkan_device_memory_requirement(planned);
        auto failure_diagnostic = common_vulkan_memory_diagnostic(
            "Vulkan OOM plan: ", planned, requirement, selected);
        if (preallocation_failure_diagnostic)
          *preallocation_failure_diagnostic = failure_diagnostic;
        try {
          auto runtime = service_runtime(device_index);
          // Diagnostic timing uses an isolated runtime. Construct that owner
          // before projecting weights so candidate and executable plans use
          // the same physical heap requirements, not nominal fallback bytes.
          if (!runtime)
            runtime = std::make_shared<vulformer::VulkanRuntime>(device_index);
          const auto &authority =
              discovered_device_authorities().inventory->device(
                  selected.handle);
          if (authority.kind != vulformer::LocalDeviceKind::Vulkan ||
              authority.id != selected.id ||
              runtime->place() !=
                  vulformer::Place::local_gpu(static_cast<int>(device_index)))
            throw std::invalid_argument(
                "selected Vulkan runtime differs from model device authority");
          // This provisional whole-GPU plan precedes placement resolution.
          // Candidate and selected plans below split oversized physical
          // resident groups before querying their exact buffer requirements.
          const auto resident_buffer_limit = runtime->capability_snapshot()
                                                 .model_resident_buffer_limit();
          bool provisional_resident_fits = true;
          for (std::size_t group = 0;
               group < planned.arenas->resident_buffer_count(); ++group)
            provisional_resident_fits &=
                planned.arenas->resident_group_bytes(group) <=
                resident_buffer_limit;
          if (provisional_resident_fits)
            requirement = vulformer::transformer_vulkan_device_memory_requirement(
                planned, *runtime);
          failure_diagnostic = common_vulkan_memory_diagnostic(
              "Vulkan OOM plan: ", planned, requirement, selected);
          if (preallocation_failure_diagnostic)
            *preallocation_failure_diagnostic = failure_diagnostic;
          std::vector<vulformer::FixedWeightRule> placement_rules;
          placement_rules.reserve(model.rules.size());
          for (const auto &rule : model.rules) {
            vulformer::FixedWeightRuleKind kind;
            switch (rule.kind) {
            case VULFORMER_PLACEMENT_ALL:
              kind = vulformer::FixedWeightRuleKind::All;
              break;
            case VULFORMER_PLACEMENT_LAYER_RANGE:
              kind = vulformer::FixedWeightRuleKind::LayerRange;
              break;
            case VULFORMER_PLACEMENT_TENSOR_PREFIX:
              kind = vulformer::FixedWeightRuleKind::TensorPrefix;
              break;
            case VULFORMER_PLACEMENT_EXPERT_RANGE:
              kind = vulformer::FixedWeightRuleKind::ExpertRange;
              break;
            default:
              throw std::invalid_argument("unknown native fixed weight rule");
            }
            const auto rule_gpu =
                vulkan_device_index(model.devices.at(rule.device_index).id);
            const auto place = rule_gpu ? vulformer::FixedWeightPlace::Gpu
                                        : vulformer::FixedWeightPlace::Cpu;
            placement_rules.push_back(
                {kind, static_cast<std::size_t>(rule.layer_begin),
                 static_cast<std::size_t>(rule.layer_end), rule.prefix, place,
                 static_cast<std::size_t>(rule.expert_begin),
                 static_cast<std::size_t>(rule.expert_end)});
          }
          planned.fixed_weight_plan = std::make_shared<
              const vulformer::FixedWeightPlacementPlan>(
              vulformer::resolve_fixed_weight_placement(
                  planned.fixed_weight_sources->units(), placement_rules,
                  vulformer::FixedWeightPlace::Gpu,
                  std::numeric_limits<std::uint64_t>::max(),
                  [&](std::span<const vulformer::FixedWeightPlace> places) {
                    const vulformer::FixedWeightPlacementPlan candidate(
                        {places.begin(), places.end()}, {},
                        {planned.fixed_weight_sources->links().begin(),
                         planned.fixed_weight_sources->links().end()});
                    const auto candidate_limits =
                        vulformer::plan_transformer_vulkan_backend(
                            *profile, planned.request_slots,
                            planned.maximum_rows, planned.maximum_batch_members,
                            planned.maximum_batch_rows,
                            planned.finalization_lanes,
                            planned.preparation_lanes,
                            planned.submitted_wave_window,
                            planned.partition_resident_buffers,
                            planned.fixed_weight_sources.get(), &candidate,
                            tokens_per_page, gpip_banks,
                            (params.experimental_features &
                             VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP) != 0,
                            params.prefill_experiment.selection == 3,
                            resident_buffer_limit,
                            runtime->capability_snapshot()
                                .single_storage_buffer_limit(),
                            params.kv_command_capacity_granularity_pages,
                            forward_only
                                ? vulformer::DenseTransformerOutputDemand::
                                      NormalizedHiddenStates
                                : vulformer::DenseTransformerOutputDemand::
                                      FullLogits,
                            planned.dynamic_execution_slots,
                            planned.serial_prefill_input_conversion,
                            planned.serial_tiled_prefill_input_conversion,
                            planned.resident_mla_rows,
                            planned.sampling_only_logits,
                            planned.maximum_sampled_logit_rows, planned.qwen4_target_feedback_rows);
                    auto selected_candidate = candidate_limits;
                    selected_candidate.program_concurrency =
                        planned.program_concurrency;
                    selected_candidate.prefill_compiled_parameter_bank =
                        params.prefill_experiment.compiled_reader != 0;
                    selected_candidate.register_switchable_workspace =
                        planned.register_switchable_workspace;
                    const auto candidate_requirement =
                        vulformer::transformer_vulkan_device_memory_requirement(
                            selected_candidate, *runtime);
                    return vulformer::FixedWeightResourceProjection{
                        candidate_limits.weight_resident_device_bytes,
                        candidate_requirement.model_construction_peak_bytes,
                        candidate_requirement.execution_peak_bytes};
                  },
                  planned.fixed_weight_sources->links()));
          auto selected_plan = vulformer::plan_transformer_vulkan_backend(
              *profile, planned.request_slots, planned.maximum_rows,
              planned.maximum_batch_members, planned.maximum_batch_rows,
              planned.finalization_lanes, planned.preparation_lanes,
              planned.submitted_wave_window, planned.partition_resident_buffers,
              planned.fixed_weight_sources.get(),
              planned.fixed_weight_plan.get(), tokens_per_page, gpip_banks,
              (params.experimental_features &
               VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP) != 0,
              params.prefill_experiment.selection == 3, resident_buffer_limit,
              runtime->capability_snapshot().single_storage_buffer_limit(),
              params.kv_command_capacity_granularity_pages,
              forward_only
                  ? vulformer::DenseTransformerOutputDemand::
                        NormalizedHiddenStates
                  : vulformer::DenseTransformerOutputDemand::FullLogits,
              planned.dynamic_execution_slots,
              planned.serial_prefill_input_conversion,
              planned.serial_tiled_prefill_input_conversion,
              planned.resident_mla_rows, planned.sampling_only_logits,
              planned.maximum_sampled_logit_rows, planned.qwen4_target_feedback_rows);
          selected_plan.fixed_weight_sources = planned.fixed_weight_sources;
          selected_plan.fixed_weight_plan = planned.fixed_weight_plan;
          selected_plan.program_concurrency = planned.program_concurrency;
          selected_plan.prefill_compiled_parameter_bank =
              params.prefill_experiment.compiled_reader != 0;
          selected_plan.register_switchable_workspace =
              planned.register_switchable_workspace;
          selected_plan.multi_member_layer_composition =
              (params.experimental_features &
               VULFORMER_EXPERIMENTAL_GPIP_LAYER_COMPOSITION) != 0;
          selected_plan.independent_prefill_overlap =
              (params.experimental_features &
               VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP) != 0;
          planned = std::move(selected_plan);
          planned.prefill_attention_row_batch =
              params.prefill_experiment.row_batch != 0;
          planned.fixed_weight_resident_places =
              std::make_shared<const std::vector<vulformer::FixedWeightPlace>>(
                  vulformer::select_fixed_weight_resident_places(
                      *planned.fixed_weight_sources,
                      *planned.fixed_weight_plan));
          requirement = vulformer::transformer_vulkan_device_memory_requirement(
              planned, *runtime);
          if (planned_vulkan_device_requirement_bytes)
            *planned_vulkan_device_requirement_bytes =
                requirement.required_bytes;
          failure_diagnostic = common_vulkan_memory_diagnostic(
              "Vulkan OOM plan: ", planned, requirement, selected);
          const bool mixed_weights = std::any_of(
              planned.fixed_weight_plan->places().begin(),
              planned.fixed_weight_plan->places().end(), [](auto place) {
                return place != vulformer::FixedWeightPlace::Gpu;
              });
          const auto projection_policy =
              (params.experimental_features &
               VULFORMER_EXPERIMENTAL_GPU_INT8_PROJECTIONS) != 0
                  ? vulformer::QuantizedVulkanConvertedInputPolicy::
                        ExperimentalInt8
              : (params.experimental_features &
                 (VULFORMER_EXPERIMENTAL_GPU_FLOAT32_PROJECTIONS |
                  VULFORMER_EXPERIMENTAL_GPU_FLOAT16_PROJECTIONS)) != 0
                  ? vulformer::QuantizedVulkanConvertedInputPolicy::FloatingOnly
                  : vulformer::QuantizedVulkanConvertedInputPolicy::
                        QualityQualifiedInt16;
          if (mixed_weights) {
            if (!supports_selected_dense_weight_execution(model.kind) ||
                (params.kv_placement != VULFORMER_KV_PLACEMENT_CPU &&
                 params.kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED &&
                 params.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY &&
                 params.kv_placement != VULFORMER_KV_PLACEMENT_ADAPTIVE) ||
                params.activation_storage !=
                    VULFORMER_ACTIVATION_STORAGE_FLOAT32 ||
                (params.experimental_features &
                 ~(VULFORMER_EXPERIMENTAL_GPU_FLOAT32_PROJECTIONS |
                   VULFORMER_EXPERIMENTAL_GPU_FUSED_ATTENTION |
                   VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS |
                   VULFORMER_EXPERIMENTAL_GPIP_LAYER_COMPOSITION |
                   VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP |
                   VULFORMER_EXPERIMENTAL_KV_DEMOTION_SINGLE_BUFFER |
                   VULFORMER_EXPERIMENTAL_PREFILL_EXTRA_COHORT_BUDGET |
                   VULFORMER_EXPERIMENTAL_DISABLE_WAVEFRONT_AHEAD_INPUT |
               VULFORMER_EXPERIMENTAL_DYNAMIC_EXECUTION_SLOTS |
               VULFORMER_EXPERIMENTAL_VULKAN_KV_PREFIX_COPY |
               VULFORMER_EXPERIMENTAL_SERIAL_PREFILL_INPUT_CONVERSION |
               VULFORMER_EXPERIMENTAL_SERIAL_TILED_PREFILL_INPUT_CONVERSION |
               VULFORMER_EXPERIMENTAL_DISABLE_ANV_KV_COPY_WORKAROUND |
               VULFORMER_EXPERIMENTAL_KV_REPAIR_FULL_DRAIN |
               VULFORMER_EXPERIMENTAL_DISABLE_KV_RELOCATION |
               VULFORMER_EXPERIMENTAL_DEFER_NEW_STARTS_WITH_CPU_KV |
               VULFORMER_EXPERIMENTAL_WAIT_FOR_GPU_KV_ADMISSION |
               VULFORMER_EXPERIMENTAL_SEPARATE_CPU_KV_COHORTS |
               VULFORMER_EXPERIMENTAL_SPREAD_DECODE_ONLY_COHORTS)) != 0)
              throw SelectedPlacementUnsupported(
                  "selected layer placement currently requires Llama, Qwen2/3, "
                  "SmolLM3, Gemma 2/3/4, Mixtral, Qwen3 MoE, Gemma 4 MoE, "
                  "GPT-OSS or DeepSeek V2, CPU or GPU/adaptive KV, "
                  "Float32 activation, default or gpu-float32 projections, "
                  "and GPU-only Performance for gpu-fused-attention");
            try {
              vulformer::TransformerVulkanBackend::
                  validate_selected_dense_backend_plan(*profile, planned);
            } catch (const std::invalid_argument &error) {
              throw SelectedPlacementUnsupported(error.what());
            }
          }
          if (preallocation_failure_diagnostic)
            *preallocation_failure_diagnostic = failure_diagnostic;
          if (requirement.required_bytes > selected.memory_limit)
            throw vulformer::ServiceCapacityRejection(
                vulformer::ServiceCapacityCause::Permanent,
                common_vulkan_memory_diagnostic("Vulkan memory: ", planned,
                                                requirement, selected));
          const auto dense_places = vulformer::select_fixed_weight_dense_layer_places(
              *planned.fixed_weight_sources, *planned.fixed_weight_plan,
              profile->config().layer_count);
          auto service_geometry = service_kv_geometry(profile->config());
          if (params.kv_placement == VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED)
            service_geometry.physical_layer_residency =
                vulformer::plan_fixed_weight_aligned_kv(service_geometry, dense_places)
                    .physical_layer_residency;
          const bool reloadable_weights = planned.partition_resident_buffers &&
              params.kv_gpu_pool_tokens &&
              params.kv_placement != VULFORMER_KV_PLACEMENT_CPU &&
              params.kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED &&
              profile->config().paged_attention_layer_count();
          if (reloadable_weights && model.chat_image_model)
            throw SelectedPlacementUnsupported(
                "Gemma 4 image chat requires resident Vulkan weights; omit the explicit GPU KV pool size on this device");
          auto service_selection = ServiceAllocation::primary_selection(
              runtime, profile->model_instance(), profile->config(),
              std::move(service_geometry), dense_places, selected_kv_mode,
              reloadable_weights, profile->qwen4_source().get());
          if (params.kv_gpu_pool_tokens && service_selection.kv_mode != ServiceAllocation::KvMode::Cpu &&
              params.kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED)
            service_selection.exact_kv_pages = vulformer::checked_cached_token_page_count(
                size_parameter(params.kv_gpu_pool_tokens), tokens_per_page);
          planned.service_allocation = std::make_shared<const ServiceAllocation>(
              ServiceAllocation::resolve(std::move(service_selection), profile->config(),
                  service_limits, std::min(prefill_tokens, planned.maximum_rows),
                  profile->qwen4_source().get()));
          // Explicit per-model limits and the live physical heap are separate
          // ceilings. In particular, Chat's --max-vram-mib constrains the
          // runtime heap even when the model retains its discovered limit.
          const auto heap = runtime->selected_device_local_heap_index();
          auto heap_budget = runtime->available_device_heap_bytes();
          const auto available = std::min(target_model_budget(selected), heap_budget.at(heap));
          const vulformer::VulkanModelCapacity capacity(
              {requirement.model_construction_peak_bytes, requirement.execution_peak_bytes},
              planned.service_allocation->fixed_charge_by_heap()[heap], available);
          if (!capacity.fits())
            throw vulformer::ServiceCapacityRejection(
                vulformer::ServiceCapacityCause::Permanent,
                "Vulkan model/service capacity on " + selected.id + ": " + capacity.diagnostic());
          // A fitting upload can still leave no usable KV page. Use the
          // same descriptor and backing calculation as the interval solver.
          if (adaptive_cpu_placement && planned.service_allocation->owns_gpu_kv() &&
              !planned.service_allocation->selection.exact_kv_pages) {
            heap_budget[heap] = capacity.remaining_bytes();
            if (!startup_kv_pages(runtime, planned.service_allocation->selection.geometry,
                                  heap_budget, planned.shared_kv_workspace_roots(*runtime)))
              throw vulformer::ServiceCapacityRejection(
                  vulformer::ServiceCapacityCause::Permanent,
                  "No capacity for initial adaptive GPU KV on " + selected.id);
          }
          failure_diagnostic = common_vulkan_memory_diagnostic(
              "Vulkan OOM plan: ", planned, requirement, selected);
          planned.selected_device_memory_limit_bytes = selected.memory_limit;
          planned.gemm_command_cache_entries = size_parameter(params.gemm_command_cache_entries);
          planned.attention_command_cache_entries = size_parameter(params.attention_command_cache_entries);
          if (mixed_weights) {
            std::shared_ptr<vulformer::TransformerVulkanBackend> backend;
            try {
              backend = vulformer::TransformerVulkanBackend::
                  prepare_selected_dense_backend(
                      std::move(profile), std::move(planned), device_index,
                      std::move(runtime), config.computation_mode,
                      projection_policy, gemm_tuning);
            } catch (const std::invalid_argument &error) {
              throw SelectedPlacementUnsupported(error.what());
            }
            if (preallocation_failure_diagnostic)
              preallocation_failure_diagnostic->clear();
            if (selected_weight_backend)
              *selected_weight_backend = backend;
            return backend;
          }
          auto backend = std::make_shared<vulformer::TransformerVulkanBackend>(
              std::move(profile), planned, device_index, std::move(runtime),
              config.computation_mode,
              gemm_tuning.budget, gemm_tuning.verbose, gemm_tuning.save_path,
              gemm_tuning.load_path,
              params.kv_placement != VULFORMER_KV_PLACEMENT_CPU
                  ? vulformer::TransformerVulkanResidentAttentionTiming::
                        Included
                  : vulformer::TransformerVulkanResidentAttentionTiming::
                        Excluded,
              projection_policy);
          // A later service-owner allocation is not a Vulkan preallocation
          // failure and must not inherit this device-specific diagnosis.
          if (preallocation_failure_diagnostic)
            preallocation_failure_diagnostic->clear();
          return backend;
        } catch (const std::bad_alloc &) {
          throw vulformer::ServiceCapacityRejection(
              vulformer::ServiceCapacityCause::Transient, failure_diagnostic);
        }
      };
#endif

#ifdef VULFORMER_ENABLE_VULKAN
  const auto configure_vulkan_kv = [&](auto &backend) {
    if (params.kv_placement == VULFORMER_KV_PLACEMENT_CPU ||
        !backend.vulkan_backend->profile()->config().paged_attention_layer_count())
      return;
    if (params.kv_placement == VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED) {
      const auto places = backend.vulkan_backend->selected_dense_layer_places();
      if (places.empty())
        throw SelectedPlacementUnsupported(
            "weight-aligned KV requires selected mixed dense layers");
      const auto geometry = vulformer::plan_dense_transformer_paged_kv_geometry(
          backend.vulkan_backend->profile()->config());
      vulformer::FixedWeightAlignedKvPlan kv_plan;
      try {
        kv_plan = vulformer::plan_fixed_weight_aligned_kv(geometry, places);
      } catch (const std::invalid_argument &error) {
        throw SelectedPlacementUnsupported(error.what());
      }
      backend.page_manager = make_cpu_page_manager(kv_plan.cpu_storage_layers);
      backend.fixed_physical_layer_residency =
          std::move(kv_plan.physical_layer_residency);
      backend.gpu_kv_runtime = backend.vulkan_backend->selected_runtime();
      backend.gpu_kv_tokens_per_page = static_cast<int>(tokens_per_page);
      backend.kv_decode_headroom_tokens =
          size_parameter(params.kv_decode_headroom_tokens);
      return;
    }
    backend.kv_decode_headroom_tokens =
        size_parameter(params.kv_decode_headroom_tokens);
    backend.gpu_kv_runtime = backend.vulkan_backend->selected_runtime();
    backend.gpu_kv_tokens_per_page = static_cast<int>(tokens_per_page);
    if (params.kv_placement == VULFORMER_KV_PLACEMENT_ADAPTIVE) {
      backend.kv_placement_strategy =
          std::make_shared<vulformer::SmallestChargedKvPlacementStrategy>(
              static_cast<int>(params.kv_cpu_threshold_tokens),
              static_cast<int>(params.kv_decode_headroom_tokens));
    }
    // Explicit primary KV construction is deferred with its retained plan,
    // so recurrent history and other fixed service owners precede the pool.
    // The common service sizes its default KV pool after protecting movement
    // and attention backing, using its complete context and request limits.
  };
#endif

#ifdef VULFORMER_ENABLE_VULKAN
  const auto uses_local_vulkan_backend_group = [&](std::size_t selected_index) {
    if (automatic_gpu_placement)
      return true;
    for (const auto &rule : model.rules) {
      if (rule.kind == VULFORMER_PLACEMENT_ALL)
        break;
      const auto rule_gpu =
          vulkan_device_index(model.devices.at(rule.device_index).id);
      if (rule_gpu && *rule_gpu != selected_index)
        return true;
    }
    return false;
  };
  const auto make_local_vulkan_backends =
      [&](std::shared_ptr<const vulformer::TransformerVulkanExecutionProfile>
              profile,
          const auto &planned, const auto &selected,
          const vulformer::PagedTransformerMultiRequestLimits &service_limits,
          std::size_t placement_prefill_rows, std::size_t startup_prefill_rows,
          bool allow_cpu_suffix) {
        const bool solve_placement = automatic_gpu_placement || allow_cpu_suffix;
        startup_qwen4_mtp.reset();
        const auto startup_batch_rows = startup_prefill_rows
            ? startup_prefill_rows : planned.maximum_batch_rows;
        const auto startup_request_rows = std::min(planned.maximum_rows, startup_batch_rows);
        if ((params.kv_placement != VULFORMER_KV_PLACEMENT_CPU &&
             params.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY &&
             !weight_aligned_kv &&
             params.kv_placement != VULFORMER_KV_PLACEMENT_ADAPTIVE) ||
            (params.experimental_features &
             ~(VULFORMER_EXPERIMENTAL_GPU_FLOAT32_PROJECTIONS |
               VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS |
               VULFORMER_EXPERIMENTAL_GPIP_LAYER_COMPOSITION |
               VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP |
               VULFORMER_EXPERIMENTAL_KV_DEMOTION_SINGLE_BUFFER |
               VULFORMER_EXPERIMENTAL_PREFILL_EXTRA_COHORT_BUDGET |
               VULFORMER_EXPERIMENTAL_DISABLE_WAVEFRONT_AHEAD_INPUT |
               VULFORMER_EXPERIMENTAL_DYNAMIC_EXECUTION_SLOTS |
               VULFORMER_EXPERIMENTAL_VULKAN_KV_PREFIX_COPY |
               VULFORMER_EXPERIMENTAL_SERIAL_PREFILL_INPUT_CONVERSION |
               VULFORMER_EXPERIMENTAL_SERIAL_TILED_PREFILL_INPUT_CONVERSION |
               VULFORMER_EXPERIMENTAL_DISABLE_ANV_KV_COPY_WORKAROUND |
               VULFORMER_EXPERIMENTAL_KV_REPAIR_FULL_DRAIN |
               VULFORMER_EXPERIMENTAL_DISABLE_KV_RELOCATION |
               VULFORMER_EXPERIMENTAL_DEFER_NEW_STARTS_WITH_CPU_KV |
               VULFORMER_EXPERIMENTAL_WAIT_FOR_GPU_KV_ADMISSION |
               VULFORMER_EXPERIMENTAL_SEPARATE_CPU_KV_COHORTS |
               VULFORMER_EXPERIMENTAL_SPREAD_DECODE_ONLY_COHORTS)) != 0)
          throw SelectedPlacementUnsupported(
              "local multi-GPU execution currently requires CPU, GPU-only, "
              "weight-aligned or adaptive KV and a "
              "supported projection or GPIP experiment policy");
        std::vector<vulformer::LocalFixedWeightRule> local_rules;
        local_rules.reserve(model.rules.size());
        bool pins_remaining_layers = false;
        for (const auto &rule : model.rules) {
          if (rule.kind == VULFORMER_PLACEMENT_ALL) {
            pins_remaining_layers = true;
            break;
          }
          vulformer::FixedWeightRule selector;
          switch (rule.kind) {
          case VULFORMER_PLACEMENT_LAYER_RANGE:
            selector.kind = vulformer::FixedWeightRuleKind::LayerRange;
            break;
          case VULFORMER_PLACEMENT_TENSOR_PREFIX:
            selector.kind = vulformer::FixedWeightRuleKind::TensorPrefix;
            break;
          case VULFORMER_PLACEMENT_EXPERT_RANGE:
            selector.kind = vulformer::FixedWeightRuleKind::ExpertRange;
            break;
          default:
            throw std::invalid_argument("unknown native local weight rule");
          }
          selector.layer_begin = size_parameter(rule.layer_begin);
          selector.layer_end = size_parameter(rule.layer_end);
          selector.tensor_prefix = rule.prefix;
          selector.expert_begin = size_parameter(rule.expert_begin);
          selector.expert_end = size_parameter(rule.expert_end);
          local_rules.push_back({std::move(selector),
                                 model.devices.at(rule.device_index).handle});
        }
        auto execution_geometry = planned;
        if (weight_offloading && (!local_rules.empty() || pins_remaining_layers)) {
          const auto &manifest = *planned.fixed_weight_sources;
          const auto units = manifest.units();
          std::vector<bool> pinned(profile->config().layer_count, pins_remaining_layers);
          std::vector<bool> pinned_sources(units.size());
          for (std::size_t source = 0; source < units.size(); ++source) {
            pinned_sources[source] = std::ranges::any_of(local_rules, [&](const auto &rule) {
              return vulformer::fixed_weight_rule_matches(rule.selector, units[source]);
            });
            if (pinned_sources[source] && units[source].layer)
              pinned.at(*units[source].layer) = true;
          }
          for (const auto &link : manifest.links())
            if (const auto layer = manifest.roles()[link.resident_index].layer;
                layer && pinned_sources[link.source_unit_index])
              pinned.at(*layer) = true;
          execution_geometry.weight_offload_pinned_layers =
              std::make_shared<const std::vector<bool>>(std::move(pinned));
        }
        std::vector<std::size_t> expert_counts(profile->config().layer_count,
                                               0);
        for (std::size_t layer = 0; layer < expert_counts.size(); ++layer)
          if (profile->config().has_routed_experts(layer))
            expert_counts[layer] = profile->config().expert_count;
        std::vector<vulformer::LocalSharedExpertGroup> shared_groups;
        if (model.kind == vulformer::ProductionEngineModelKind::Gemma4Moe) {
          const auto units = planned.fixed_weight_sources->units();
          for (std::size_t layer = 0; layer < expert_counts.size(); ++layer) {
            if (!profile->config().combines_dense_and_routed_experts(layer))
              continue;
            vulformer::LocalSharedExpertGroup group;
            group.layer = layer;
            const auto &parameters = profile->layer(layer);
            const std::array<std::string_view, 5> sources{
                parameters.gate_weight.source_name(),
                parameters.up_weight.source_name(),
                parameters.down_weight.source_name(),
                parameters.pre_feedforward_norm_weight.source_name(),
                parameters.post_feedforward_norm_weight.source_name()};
            for (const auto source : sources) {
              if (source.empty())
                throw SelectedPlacementUnsupported(
                    "Gemma 4 shared FFN source group is incomplete");
              bool found = false;
              for (std::size_t index = 0; index < units.size(); ++index)
                if (units[index].tensor_name == source) {
                  if (std::find(group.source_unit_indices.begin(),
                                group.source_unit_indices.end(),
                                index) == group.source_unit_indices.end())
                    group.source_unit_indices.push_back(index);
                  found = true;
                }
              if (!found)
                throw SelectedPlacementUnsupported(
                    "Gemma 4 shared FFN source group is incomplete");
            }
            shared_groups.push_back(std::move(group));
          }
        }
        const auto inventory = discovered_device_authorities().inventory;
        const auto cpu_suffix_owner = allow_cpu_suffix
            ? std::optional(inventory->select("cpu")) : std::nullopt;
        std::vector<std::pair<vulformer::LocalDeviceHandle, std::size_t>>
            projected_gpu_kv_pages;
        std::vector<std::pair<vulformer::LocalDeviceHandle,
                              std::optional<std::size_t>>> forecast_gpu_kv_pages;
        // Only one candidate per physical device is retained. The final full
        // assessment replaces these entries before executable construction.
        std::map<std::size_t, std::shared_ptr<const ServiceAllocation>> selected_service_plans;
        struct SettledHeapBudget {
          std::shared_ptr<vulformer::VulkanRuntime> runtime;
          std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> available;
          std::uint64_t added_execution_bytes;
        };
        std::map<std::size_t, std::uint64_t> construction_budgets;
        std::map<std::size_t, SettledHeapBudget> settled_budgets;
        const auto placement_request_forecast = has_dynamic_execution_slots(params)
            ? std::max(planned.request_slots,
                       size_parameter(params.gpu_placement_forecast_requests))
            : planned.request_slots;
        const auto additional_placement_slots =
            placement_request_forecast - planned.request_slots;
        const auto qwen4_draft =
            solve_placement && profile->qwen4_source() &&
                    (service_limits.mtp_draft_tokens || service_limits.qwen4_mtp_auto)
                ? vulformer::prepare_qwen4_mtp_execution_model(
                      *common_execution_model(model.package))
                : nullptr;
        std::map<std::size_t, std::unique_ptr<vulformer::Qwen4MtpVulkanPlanner>>
            qwen4_predictors;
        std::map<std::size_t, std::uint64_t> qwen4_predictor_growth;
        const auto mtp_shared_layers =
            startup_mtp_device && service_limits.mtp_assistant &&
                    selected_kv_mode != ServiceAllocation::KvMode::Cpu &&
                    !weight_offloading
                ? std::optional(service_limits.mtp_assistant->shared_target_layers(
                      profile->config()))
                : std::nullopt;
        const auto owns_mtp_shared_kv = [&](const ServiceAllocation &service) {
          return mtp_shared_layers && service.owns_gpu_kv() &&
              service.selection.geometry.residency_for_layer(
                  static_cast<int>(mtp_shared_layers->sliding)) ==
                  vulformer::KvPageResidencyTier::Gpu &&
              service.selection.geometry.residency_for_layer(
                  static_cast<int>(mtp_shared_layers->full)) ==
                  vulformer::KvPageResidencyTier::Gpu;
        };
        const auto gemma4_mtp_growth_bytes =
            startup_mtp.executor && additional_placement_slots
                ? vulformer::gemma4_mtp_projection_workspace_requirement(
                      *startup_mtp.executor, placement_request_forecast).bytes
                : 0;
        // Both evaluations use the same ordered interval solver. The second
        // pass prices a replacement only after its predecessor would retire.
        const auto assign = [&](const vulformer::LocalFixedWeightAssignment *incumbent) {
          try {
            if (solve_placement) {
              std::vector<vulformer::LocalGpuAutoBudget> gpu_budgets;
              std::vector<vulformer::LocalVulkanWeightDevice> auto_devices;
              for (const auto &device : model.devices) {
                const auto index = vulkan_device_index(device.id);
                if (!index)
                  continue;
                const auto settled = settled_budgets.find(device.handle.index);
                auto runtime = settled != settled_budgets.end()
                    ? settled->second.runtime
                    : service_runtime(*index);
                if (!runtime)
                  runtime = std::make_shared<vulformer::VulkanRuntime>(*index);
                const auto heap = runtime->selected_device_local_heap_index();
                const auto available = settled != settled_budgets.end()
                    ? settled->second.available
                    : runtime->available_device_heap_bytes();
                auto limit =
                    std::min(available.at(heap), target_model_budget(device));
                if (const auto placement =
                        vulformer::ScopedLocalGpuPlacementBudgets::for_device(*index))
                  limit = std::min(limit, *placement -
                      std::min(*placement, mtp_charge(device.handle)));
                gpu_budgets.push_back({device.handle, limit});
                if (!incumbent)
                  construction_budgets.emplace(device.handle.index, limit);
                auto_devices.push_back({device.handle, std::move(runtime),
                                        size_parameter(device.memory_limit), {},
                                        size_parameter(mtp_charge(device.handle))});
              }
              const auto candidate = [&](auto budgets) {
                return vulformer::auto_balance_local_gpu_assignment(
                    inventory, planned.fixed_weight_sources, local_rules,
                    budgets, profile->config().layer_kv_storage,
                    profile->config().layer_count, expert_counts,
                    shared_groups);
              };
              std::string capacity_failure;
              struct DeviceCapacityProjection {
                vulformer::LocalGpuAssignmentCapacity bootstrap;
                std::optional<std::size_t> forecast_pages;
                std::size_t startup_required_bytes = 0;
                bool mtp_shared_kv_colocated = false;
                std::shared_ptr<const vulformer::Qwen4MtpVulkanPlan> qwen4_mtp;
              };
              const auto assess_device_capacity = [&](const auto &estimate,
                  const auto &selection, std::span<const vulformer::LocalVulkanWeightDevice> used) {
                DeviceCapacityProjection projection;
                auto &result = projection.bootstrap;
                const auto handle = estimate.handle;
                const auto budget =
                    std::find_if(gpu_budgets.begin(), gpu_budgets.end(),
                                 [&](const auto &item) {
                                   return item.place == handle;
                                 });
                const auto runtime =
                    std::find_if(auto_devices.begin(), auto_devices.end(),
                                 [&](const auto &item) {
                                   return item.handle == handle;
                                 })
                        ->runtime;
                const auto heap = runtime->selected_device_local_heap_index();
                auto service = std::make_shared<const ServiceAllocation>(
                    ServiceAllocation::resolve(select_local_service(
                        *profile, runtime, selection, handle),
                        profile->config(), service_limits,
                        std::min(prefill_tokens, startup_request_rows),
                        profile->qwen4_source().get()));
                selected_service_plans[handle.index] = service;
                projection.mtp_shared_kv_colocated =
                    startup_mtp_device == handle && owns_mtp_shared_kv(*service);
                const auto &geometry = service->selection.geometry;
                const bool owns_kv = service->owns_gpu_kv();
                const auto entry = startup_prefill_rows && !owns_kv
                    ? vulformer::LocalPreparedVulkanWeightGroup::assess_device(
                          *profile, selection, used, planned, handle, additional_placement_slots)
                    : estimate;
                const auto workspace_roots = service->selection.exact_kv_pages
                    ? 0 : entry.shared_kv_workspace_roots;
                const auto kv_pages_for_budget = [&](const auto &available) {
                  return startup_kv_pages(runtime, geometry, available, workspace_roots);
                };
                auto fixed_charge = service->fixed_charge_by_heap();
                const auto service_bytes = fixed_charge[heap];
                const auto settled = settled_budgets.find(entry.handle.index);
                const auto execution_bytes = vulformer::checked_add(
                    static_cast<std::uint64_t>(entry.execution_peak_bytes),
                    settled != settled_budgets.end()
                        ? settled->second.added_execution_bytes : 0);
                // Construction and execution are distinct peaks. KV is
                // allocated after uploads, from the execution remainder.
                const vulformer::VulkanModelCapacity target_capacity(
                    {entry.construction_peak_bytes, execution_bytes},
                    service_bytes, budget->available_bytes);
                auto available = settled != settled_budgets.end()
                    ? settled->second.available
                    : runtime->available_device_heap_bytes();
                const bool owns_qwen4_mtp = qwen4_draft &&
                    selection.gpu_for_unit_or_preceding(
                        profile->config().layer_count + 1) == entry.handle;
                if (owns_qwen4_mtp && target_capacity.fits()) {
                  // Balance using the configured placement width, but fund
                  // the predictor beside the target's actual startup backing.
                  auto startup_execution = execution_bytes;
                  if ((!startup_prefill_rows || owns_kv) &&
                      placement_prefill_rows != startup_batch_rows) {
                    const auto startup = vulformer::LocalPreparedVulkanWeightGroup::assess_device(
                        *profile, selection, used, planned, entry.handle, 0, startup_prefill_rows);
                    startup_execution = vulformer::checked_add(
                        static_cast<std::uint64_t>(startup.execution_peak_bytes),
                        settled != settled_budgets.end()
                            ? settled->second.added_execution_bytes : 0);
                  }
                  const vulformer::VulkanModelCapacity startup_capacity(
                      {entry.construction_peak_bytes, startup_execution},
                      service_bytes, budget->available_bytes);
                  if (!startup_capacity.fits()) {
                    result.excess_bytes = startup_capacity.deficit_bytes();
                    capacity_failure = inventory->device(entry.handle).id +
                        " " + startup_capacity.diagnostic();
                    return projection;
                  }
                  auto &planner = qwen4_predictors[entry.handle.index];
                  if (!planner)
                    planner = std::make_unique<vulformer::Qwen4MtpVulkanPlanner>(
                        qwen4_draft, *service, service_limits,
                        startup_request_rows,
                        static_cast<int>(tokens_per_page));
                  auto predictor_budget = available;
                  for (std::size_t i = 0; i < predictor_budget.size(); ++i)
                    predictor_budget[i] -= std::min(predictor_budget[i], fixed_charge[i]);
                  auto &device_budget = predictor_budget[heap];
                  device_budget -= std::min(device_budget, startup_execution);
                  device_budget -=
                      runtime->additional_selected_heap_submission_headroom_bytes(device_budget);
                  device_budget = std::min(device_budget, startup_capacity.remaining_bytes());
                  projection.qwen4_mtp = planner->select(
                      service->selection.kv_mode, predictor_budget);
                  if (!projection.qwen4_mtp) {
                    result.excess_bytes = 1;
                    capacity_failure = inventory->device(entry.handle).id +
                        " cannot fit the Qwen 4 predictor with the target service";
                    return projection;
                  }
                  for (std::size_t i = 0; i < fixed_charge.size(); ++i)
                    fixed_charge[i] = vulformer::checked_add(
                        fixed_charge[i], projection.qwen4_mtp->charge_by_heap[i]);
                }
                const vulformer::VulkanModelCapacity capacity(
                    {entry.construction_peak_bytes, execution_bytes},
                    fixed_charge[heap], budget->available_bytes);
                const auto required = capacity.required_bytes();
                projection.startup_required_bytes = size_parameter(required);
                std::size_t pages = 0;
                std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> kv_available{};
                if (required <= budget->available_bytes && owns_kv) {
                  if (settled != settled_budgets.end() || projection.qwen4_mtp) {
                    // A model ceiling and the runtime's submission reserve
                    // constrain distinct budgets. Price the reserve using
                    // physical headroom after the projected execution charge.
                    const vulformer::VulkanModelCapacity physical(
                        {entry.construction_peak_bytes, execution_bytes},
                        fixed_charge[heap], available[heap]);
                    const auto unclaimed = physical.remaining_bytes();
                    available[heap] = unclaimed -
                        runtime->additional_selected_heap_submission_headroom_bytes(unclaimed);
                  }
                  if (projection.qwen4_mtp) {
                    for (std::size_t i = 0; i < available.size(); ++i)
                      if (i != heap)
                        available[i] -= std::min(available[i], fixed_charge[i]);
                  }
                  available[heap] = std::min<std::uint64_t>(
                      available[heap],
                      capacity.remaining_bytes());
                  kv_available = available;
                  pages = kv_pages_for_budget(available);
                }
                const auto startup = construction_budgets.at(entry.handle.index);
                const auto construction_deficit =
                    entry.construction_peak_bytes > startup
                    ? entry.construction_peak_bytes - startup : 0;
                const auto excess = std::max(construction_deficit,
                    !capacity.fits() ? capacity.deficit_bytes()
                                     : std::uint64_t(owns_kv && !pages));
                result.excess_bytes = excess;
                if (excess)
                  capacity_failure =
                      inventory->device(entry.handle).id +
                      " " + capacity.diagnostic() +
                      " weights=" + std::to_string(entry.weight_bytes) +
                      " owned_gpu_kv_layers=" + std::to_string(std::count(
                          geometry.physical_layer_residency.begin(),
                          geometry.physical_layer_residency.end(), vulformer::KvPageResidencyTier::Gpu)) +
                      " kv_capacity_pages=" + std::to_string(pages) +
                      (capacity.fits() && owns_kv && !pages ? " reason=no_physical_or_descriptor_KV_capacity" : "");
                if (owns_kv) {
                  result.minimum_kv_pages = pages;
                  result.maximum_kv_pages = pages;
                }
                if (!excess) {
                  projection.forecast_pages = owns_kv
                      ? pages : std::numeric_limits<std::size_t>::max();
                  if (additional_placement_slots) {
                    projection.forecast_pages.reset();
                    if (entry.added_slot_device_heap_bytes) {
                      try {
                        const auto service_growth =
                            service->forecast_added_slot_charge(additional_placement_slots);
                        auto growth_bytes = service_growth[heap];
                        if (projection.qwen4_mtp) {
                          auto estimate = qwen4_predictor_growth.find(entry.handle.index);
                          if (estimate == qwen4_predictor_growth.end())
                            estimate = qwen4_predictor_growth.emplace(entry.handle.index,
                                projection.qwen4_mtp->additional_history_bytes(
                                    additional_placement_slots, heap)).first;
                          growth_bytes = vulformer::checked_add(growth_bytes, estimate->second);
                        }
                        if (startup_mtp_device == entry.handle && owns_kv)
                          growth_bytes = vulformer::checked_add(growth_bytes,
                              static_cast<std::uint64_t>(gemma4_mtp_growth_bytes));
                        const vulformer::VulkanModelCapacity growth(
                            {0, *entry.added_slot_device_heap_bytes},
                            growth_bytes,
                            owns_kv ? kv_available[heap]
                                    : capacity.remaining_bytes());
                        if (growth.fits()) {
                          if (owns_kv) {
                            kv_available[heap] = growth.remaining_bytes();
                            const auto forecast = kv_pages_for_budget(kv_available);
                            if (forecast)
                              projection.forecast_pages = forecast;
                          } else {
                            projection.forecast_pages = std::numeric_limits<std::size_t>::max();
                          }
                        }
                      } catch (const std::length_error &) {
                        // Only the optional future inventory is unfunded.
                        // The bootstrap assessment above remains unchanged.
                      } catch (const std::overflow_error &) {
                      }
                    }
                  }
                }
                return projection;
              };
              const auto assess_capacity = [&](const auto &selection) {
                projected_gpu_kv_pages.clear();
                forecast_gpu_kv_pages.clear();
                std::vector<vulformer::LocalVulkanWeightDevice> used;
                for (const auto handle : selection.gpu_handles()) {
                  const auto found =
                      std::find_if(auto_devices.begin(), auto_devices.end(),
                                   [&](const auto &device) {
                                     return device.handle == handle;
                                   });
                  if (found == auto_devices.end())
                    throw std::logic_error("automatic GPU has no runtime");
                  used.push_back(*found);
                }
                const auto assessment =
                    vulformer::LocalPreparedVulkanWeightGroup::assess(
                        *profile, selection, used, planned, additional_placement_slots,
                        placement_prefill_rows);
                DeviceCapacityProjection projected;
                auto &result = projected.bootstrap;
                projected.forecast_pages = std::numeric_limits<std::size_t>::max();
                bool has_kv = false;
                for (const auto &entry : assessment) {
                  const auto device_projection = assess_device_capacity(entry, selection, used);
                  if (device_projection.qwen4_mtp)
                    projected.qwen4_mtp = device_projection.qwen4_mtp;
                  projected.mtp_shared_kv_colocated |=
                      device_projection.mtp_shared_kv_colocated;
                  if (allow_cpu_suffix && assessment.size() == 1 &&
                      planned_vulkan_device_requirement_bytes)
                    *planned_vulkan_device_requirement_bytes =
                        device_projection.startup_required_bytes;
                  const auto &device_capacity = device_projection.bootstrap;
                  if (!device_projection.forecast_pages)
                    projected.forecast_pages.reset();
                  else if (projected.forecast_pages)
                    projected.forecast_pages = std::min(
                        *projected.forecast_pages, *device_projection.forecast_pages);
                  const bool owns_kv =
                      selected_service_plans.at(entry.handle.index)->owns_gpu_kv();
                  result.excess_bytes = vulformer::checked_add(
                      result.excess_bytes, device_capacity.excess_bytes);
                  if (owns_kv) {
                    const auto pages = device_capacity.minimum_kv_pages;
                    projected_gpu_kv_pages.emplace_back(entry.handle, pages);
                    forecast_gpu_kv_pages.emplace_back(
                        entry.handle, device_projection.forecast_pages);
                    result.minimum_kv_pages = has_kv
                        ? std::min(result.minimum_kv_pages, pages) : pages;
                    result.maximum_kv_pages =
                        std::max(result.maximum_kv_pages, pages);
                    has_kv = true;
                  }
                }
                if (!has_kv)
                  projected.forecast_pages = 0;
                return projected;
              };
              const auto groups = vulformer::local_gpu_layer_group_boundaries(
                  *planned.fixed_weight_sources,
                  profile->config().layer_kv_storage);
              const auto gpu_count = std::min(gpu_budgets.size(), groups.size() - 1);
              if (!incumbent && vulformer::execution_diagnostic_kv_trace_enabled())
                vulformer::emit_diagnostic_printf(
                    "GPU_PLACEMENT_PLAN layers=%zu groups=%zu devices=%zu "
                    "context_tokens=%zu requests=%zu placement_forecast_requests=%zu request_rows=%zu batch_rows=%zu placement_prefill_rows=%zu "
                    "finalization_lanes=%zu preparation_lanes=%zu\n",
                    profile->config().layer_count, groups.size() - 1, gpu_count,
                    profile->config().maximum_sequence_length, active,
                    placement_request_forecast,
                    planned.maximum_rows, planned.maximum_batch_rows, placement_prefill_rows,
                    planned.finalization_lanes, planned.preparation_lanes);
              const auto evaluate_interval =
                  [&](std::size_t gpu, std::size_t begin, std::size_t end,
                      bool colocate_mtp)
                      -> vulformer::LocalGpuIntervalHorizons {
                    const bool last_gpu = gpu + 1 == gpu_count;
                    if (last_gpu && end + 1 != groups.size() &&
                        !cpu_suffix_owner)
                      return {};
                    const auto handle = gpu_budgets[gpu].place;
                    const bool needs_shared_kv =
                        colocate_mtp && startup_mtp_device == handle;
                    if (needs_shared_kv &&
                        (groups[begin] > std::min(mtp_shared_layers->sliding,
                                                  mtp_shared_layers->full) ||
                         groups[end] <= std::max(mtp_shared_layers->sliding,
                                                 mtp_shared_layers->full)))
                      return {};
                    // Only this interval's device is priced. The remaining
                    // boundaries supply a valid complete source assignment;
                    // their capacities do not affect this DP cell.
                    std::vector<std::size_t> boundaries(gpu_count + 1);
                    for (std::size_t index = 0; index < gpu; ++index)
                      boundaries[index] = groups[index];
                    boundaries[gpu] = groups[begin];
                    for (std::size_t index = gpu + 1; index < gpu_count; ++index)
                      boundaries[index] = groups[end + index - gpu - 1];
                    boundaries.back() = last_gpu ? groups[end] : groups.back();
                    std::optional<vulformer::LocalFixedWeightAssignment> proposal;
                    try {
                      proposal.emplace(vulformer::resolve_local_gpu_intervals(
                          inventory, planned.fixed_weight_sources, local_rules,
                          std::span(gpu_budgets).first(gpu_count), boundaries,
                          profile->config().layer_kv_storage, expert_counts,
                          shared_groups, cpu_suffix_owner));
                    } catch (const std::invalid_argument &) {
                      return {}; // Explicit rules can exclude a boundary.
                    }
                    std::vector<vulformer::LocalVulkanWeightDevice> used;
                    for (const auto selected_handle : proposal->gpu_handles()) {
                      const auto found = std::find_if(auto_devices.begin(), auto_devices.end(),
                          [&](const auto &item) { return item.handle == selected_handle; });
                      if (found == auto_devices.end())
                        throw std::logic_error("automatic interval GPU has no runtime");
                      used.push_back(*found);
                    }
                    if (std::find(proposal->gpu_handles().begin(),
                                  proposal->gpu_handles().end(), handle) ==
                        proposal->gpu_handles().end())
                      return needs_shared_kv
                          ? vulformer::LocalGpuIntervalHorizons{}
                          : vulformer::LocalGpuIntervalHorizons{
                                std::numeric_limits<std::size_t>::max(),
                                std::numeric_limits<std::size_t>::max()};
                    const auto entry = vulformer::LocalPreparedVulkanWeightGroup::assess_device(
                        *profile, *proposal, used, planned, handle, additional_placement_slots,
                        placement_prefill_rows);
                    const auto projected = assess_device_capacity(entry, *proposal, used);
                    if (needs_shared_kv && !projected.mtp_shared_kv_colocated)
                      return {};
                    const auto &capacity = projected.bootstrap;
                    const bool owns_kv =
                        selected_service_plans.at(handle.index)->owns_gpu_kv();
                    if (!incumbent && vulformer::execution_diagnostic_kv_trace_enabled()) {
                      const auto &service = selected_service_plans.at(handle.index);
                      const vulformer::VulkanModelCapacity interval_capacity(
                        {entry.construction_peak_bytes, entry.execution_peak_bytes},
                        service->fixed_charge_by_heap()[
                            service->selection.runtime->selected_device_local_heap_index()],
                        gpu_budgets[gpu].available_bytes);
                      vulformer::emit_diagnostic_printf(
                          "GPU_PLACEMENT_INTERVAL device=%s layers=[%zu,%zu) "
                          "weights=%zu required_peak=%zu execution_peak=%zu "
                          "available=%llu excess=%llu projected_kv_tokens=%zu "
                          "forecast_device_heap_bytes=%s "
                          "forecast_kv_tokens=%s\n",
                          inventory->device(handle).id.c_str(), groups[begin],
                          groups[end], entry.weight_bytes,
                          static_cast<std::size_t>(
                              interval_capacity.required_bytes()),
                          entry.execution_peak_bytes,
                          static_cast<unsigned long long>(
                              gpu_budgets[gpu].available_bytes),
                          static_cast<unsigned long long>(
                              capacity.excess_bytes),
                          vulformer::checked_mul(capacity.minimum_kv_pages,
                                                 tokens_per_page),
                          (entry.added_slot_device_heap_bytes
                               ? std::to_string(
                                     *entry.added_slot_device_heap_bytes)
                               : "unavailable")
                              .c_str(),
                          projected.forecast_pages && owns_kv
                              ? std::to_string(vulformer::checked_mul(
                                                   *projected.forecast_pages,
                                                   tokens_per_page))
                                    .c_str()
                              : "unavailable");
                    }
                    if (capacity.excess_bytes)
                      return {};
                    return {owns_kv ? capacity.minimum_kv_pages
                                   : std::numeric_limits<std::size_t>::max(),
                            projected.forecast_pages};
                  };
              const auto solve_intervals = [&](bool colocate_mtp) {
                return vulformer::plan_local_gpu_intervals_with_forecast(
                    gpu_count, groups.size() - 1, additional_placement_slots != 0,
                    [&](std::size_t gpu, std::size_t begin, std::size_t end) {
                      return evaluate_interval(gpu, begin, end, colocate_mtp);
                    }, allow_cpu_suffix && !colocate_mtp);
              };
              std::optional<vulformer::LocalGpuIntervalSelection> intervals;
              if (mtp_shared_layers) {
                const auto original_order = gpu_budgets;
                const auto mtp = std::ranges::find(
                    gpu_budgets, *startup_mtp_device, &vulformer::LocalGpuAutoBudget::place);
                if (mtp == gpu_budgets.end())
                  vulformer::process_fatal_invariant("MTP GPU is absent from target placement");
                const auto last = gpu_budgets.begin() + gpu_count - 1;
                // The last interval can cover both attention types. Preserve
                // the relative order of the other GPUs and the public IDs.
                if (mtp <= last)
                  std::rotate(mtp, mtp + 1, last + 1);
                else
                  std::rotate(last, mtp, mtp + 1);
                intervals = solve_intervals(true);
                if (!intervals)
                  gpu_budgets = original_order;
              }
              const bool colocated_intervals = intervals.has_value();
              if (!intervals)
                intervals = solve_intervals(false);
              const bool forecast_selected = intervals && intervals->uses_forecast;
              auto selection = [&] {
                // A single offload owner has no second GPU for the automatic
                // multi-device fallback. Preserve the capacity diagnosis.
                if (!intervals && !incumbent && allow_cpu_suffix && gpu_budgets.size() == 1)
                  throw vulformer::ServiceCapacityRejection(
                      vulformer::ServiceCapacityCause::Permanent,
                      "automatic placement cannot fit a GPU interval on the selected device" +
                      (capacity_failure.empty() ? std::string{} : ": " + capacity_failure));
                if (!intervals)
                  return incumbent ? *incumbent : candidate(gpu_budgets);
                std::vector<std::size_t> boundaries;
                for (const auto boundary : intervals->boundaries)
                  boundaries.push_back(groups[boundary]);
                return vulformer::resolve_local_gpu_intervals(
                    inventory, planned.fixed_weight_sources, local_rules,
                    std::span(gpu_budgets).first(gpu_count), boundaries,
                    profile->config().layer_kv_storage, expert_counts,
                    shared_groups, cpu_suffix_owner);
              }();
              capacity_failure.clear();
              const auto current = incumbent ? assess_capacity(*incumbent)
                                             : DeviceCapacityProjection{};
              const auto current_failure = std::exchange(capacity_failure, {});
              const auto score = assess_capacity(selection);
              if (colocated_intervals && !score.mtp_shared_kv_colocated)
                vulformer::process_fatal_invariant("MTP startup interval lost a shared KV owner");
              if (incumbent) {
                const auto objective = [&](const DeviceCapacityProjection &value) {
                  return forecast_selected ? value.forecast_pages.value_or(0)
                                           : value.bootstrap.minimum_kv_pages;
                };
                const auto cpu_layers = [&](const auto &assignment) {
                  const auto places = assignment.dense_layer_places();
                  return std::count_if(places.begin(), places.end(),
                      [&](const auto place) {
                        return inventory->device(place).kind ==
                               vulformer::LocalDeviceKind::Cpu;
                      });
                };
                const auto old_cpu_count = allow_cpu_suffix ? cpu_layers(*incumbent) : 0;
                const auto new_cpu_count = allow_cpu_suffix ? cpu_layers(selection) : 0;
                // A settled physical charge can invalidate the first plan.
                // The fitting replacement wins even if it moves more
                // layers to the CPU than that now-unfunded assignment.
                const bool current_unfunded = (allow_cpu_suffix || qwen4_draft) &&
                    current.bootstrap.excess_bytes != 0;
                const bool improved_capacity =
                    current_unfunded || new_cpu_count < old_cpu_count ||
                    (new_cpu_count == old_cpu_count &&
                     objective(score) > objective(current));
                const bool improved = !score.bootstrap.excess_bytes &&
                    (current_unfunded || new_cpu_count != old_cpu_count ||
                     score.mtp_shared_kv_colocated == current.mtp_shared_kv_colocated
                         ? improved_capacity : score.mtp_shared_kv_colocated);
                if (vulformer::execution_diagnostic_kv_trace_enabled())
                  vulformer::emit_diagnostic_printf(
                      "LOCAL_KV_PLACEMENT_REASSESS previous_min_kv_tokens=%zu "
                      "candidate_min_kv_tokens=%zu placement_forecast_requests=%zu "
                      "forecast_objective=%d changed=%d\n",
                      vulformer::checked_mul(objective(current), tokens_per_page),
                      vulformer::checked_mul(objective(score), tokens_per_page),
                      placement_request_forecast, forecast_selected,
                      improved);
                if (improved) {
                  startup_qwen4_mtp = score.qwen4_mtp;
                  return selection;
                }
                if (current_unfunded)
                  throw std::length_error(
                      "the target and its service cannot fit the selected devices after "
                      "measuring initialized workspace: " + current_failure);
                assess_capacity(*incumbent);
                startup_qwen4_mtp = current.qwen4_mtp;
                return *incumbent;
              }
              if (score.bootstrap.excess_bytes == 0) {
                startup_qwen4_mtp = score.qwen4_mtp;
                return selection;
              }
              throw vulformer::ServiceCapacityRejection(
                  vulformer::ServiceCapacityCause::Permanent,
                  "automatic GPU placement cannot fit weights, workspaces "
                  "and initialized KV service on the selected devices: " +
                  capacity_failure);
            }
            return vulformer::resolve_local_fixed_weight_assignment(
                inventory, planned.fixed_weight_sources, local_rules,
                selected.handle, profile->config().layer_count, expert_counts,
                shared_groups);
          } catch (const std::invalid_argument &error) {
            if (model.kind == vulformer::ProductionEngineModelKind::Gemma4Moe &&
                std::string_view(error.what()) ==
                    "local source group spans devices")
              throw SelectedPlacementUnsupported(error.what());
            throw;
          }
        };
        const auto prepare_assignment = [&](const auto &assignment) {
          for (const auto &group : shared_groups)
            for (const auto place : assignment.shared_expert_places(group.layer))
              if (place != assignment.dense_layer_places()[group.layer] &&
                  inventory->device(place).kind !=
                      vulformer::LocalDeviceKind::Vulkan)
                throw SelectedPlacementUnsupported(
                    "Gemma 4 shared FFN requires a GPU source group");
          for (std::size_t layer = 0; layer < expert_counts.size(); ++layer)
            for (const auto expert_place : assignment.expert_places(layer))
              if (expert_place != assignment.dense_layer_places()[layer] &&
                  inventory->device(expert_place).kind ==
                      vulformer::LocalDeviceKind::Vulkan &&
                  !profile->packed_expert_authority())
                throw SelectedPlacementUnsupported(
                    "remote local GPU expert requires a complete packed "
                    "provider");
          std::vector<vulformer::LocalVulkanWeightDevice> local_devices;
          local_devices.reserve(assignment.gpu_handles().size());
          for (const auto handle : assignment.gpu_handles()) {
            const auto found =
                std::find_if(model.devices.begin(), model.devices.end(),
                             [&](const auto &candidate) {
                               return candidate.handle == handle;
                             });
            if (found == model.devices.end())
              throw std::invalid_argument(
                  "local GPU assignment is absent from model selection");
            const auto index = vulkan_device_index(found->id);
            if (!index)
              throw std::invalid_argument("local GPU assignment is not Vulkan");
            const auto selected_plan = selected_service_plans.find(handle.index);
            auto runtime = selected_plan != selected_service_plans.end()
                ? selected_plan->second->selection.runtime
                : service_runtime(*index);
            if (!runtime)
              runtime = std::make_shared<vulformer::VulkanRuntime>(*index);
            const auto selection = select_local_service(*profile, runtime, assignment, handle);
            auto &service = selected_service_plans[handle.index];
            if (!service) {
              service = std::make_shared<const ServiceAllocation>(ServiceAllocation::resolve(
                  selection, profile->config(), service_limits,
                  std::min(prefill_tokens, startup_request_rows),
                  profile->qwen4_source().get()));
            } else if (service->selection != selection) {
              throw std::logic_error("selected local service allocation differs from placement");
            }
            local_devices.push_back({handle, std::move(runtime),
                                     size_parameter(found->memory_limit), service,
                                     size_parameter(mtp_charge(handle))});
          }
          try {
            return vulformer::LocalExecutableVulkanBackendGroup::prepare(
                profile, assignment, local_devices, execution_geometry,
                config.computation_mode,
                (params.experimental_features &
                 VULFORMER_EXPERIMENTAL_GPU_FLOAT32_PROJECTIONS) != 0
                    ? vulformer::QuantizedVulkanConvertedInputPolicy::FloatingOnly
                    : vulformer::QuantizedVulkanConvertedInputPolicy::
                          QualityQualifiedInt16,
                startup_prefill_rows, gemm_tuning);
          } catch (const vulformer::LocalVulkanModelCapacityExceeded &error) {
            throw vulformer::ServiceCapacityRejection(
                vulformer::ServiceCapacityCause::Permanent, error.what());
          }
        };
        const auto initial = assign(nullptr);
        std::optional prepared(prepare_assignment(initial));
        // Observe fixed backings after the first preparation, before any KV
        // registry or request exists. Exclude exactly those backings when
        // estimating the replacement budget. Peer live/reserved bytes stay.
        // With no explicit placement rules, the same interval assignment
        // moves each routed layer together with its expert weights.
        if (solve_placement && prepared->entries().size() > 1 &&
            local_rules.empty() && !params.kv_gpu_pool_tokens &&
            !projected_gpu_kv_pages.empty()) {
          for (const auto &entry : prepared->entries()) {
            const auto &baseline = entry.backend->request_heap_capacity_baseline();
            const auto observed = entry.runtime->heap_budget_snapshot();
            const auto selected_heap = entry.runtime->selected_device_local_heap_index();
            const auto live = baseline.live_device_local_bytes();
            const auto actual = live[selected_heap];
            const auto planned_bytes = entry.requirement.execution_peak_bytes;
            SettledHeapBudget budget{entry.runtime, {},
                actual > planned_bytes ? actual - planned_bytes : 0};
            for (std::size_t heap = 0; heap < budget.available.size(); ++heap) {
              const auto own = live[heap];
              if (own > observed.first_party_live[heap])
                throw std::logic_error("prepared backend exceeds its live heap ledger");
              const auto peer = observed.first_party_live[heap] - own;
              const auto capacity = observed.effective_capacity[heap];
              const auto reserved = observed.first_party_reserved[heap];
              if (peer < capacity && reserved < capacity - peer)
                budget.available[heap] = capacity - peer - reserved;
            }
            settled_budgets.emplace(entry.handle.index, std::move(budget));
          }
          auto revised = assign(&initial);
          if (!std::ranges::equal(initial.source_places(), revised.source_places())) {
            // No live service can observe the first group. Retire its owners
            // before uploading revised weights so both sets never coexist.
            prepared.reset();
            prepared.emplace(prepare_assignment(revised));
          }
        }
        if (vulformer::execution_diagnostic_kv_trace_enabled()) {
          try {
            const auto &resolved = prepared->assignment();
            const auto place_name =
                [&](vulformer::LocalDeviceHandle handle) -> std::string {
              const auto found = std::find_if(
                  model.devices.begin(), model.devices.end(),
                  [&](const auto &device) { return device.handle == handle; });
              if (found != model.devices.end())
                return found->id;
              if (inventory->device(handle).kind ==
                  vulformer::LocalDeviceKind::Cpu)
                return "cpu";
              throw std::logic_error(
                  "resolved local GPU has no selected device");
            };
            nlohmann::json record;
            record["dense_ranges"] = nlohmann::json::array();
            const auto dense = resolved.dense_layer_places();
            for (std::size_t begin = 0; begin < dense.size();) {
              std::size_t end = begin + 1;
              while (end < dense.size() && dense[end] == dense[begin])
                ++end;
              record["dense_ranges"].push_back(
                  {{"begin", begin},
                   {"end", end},
                   {"device", place_name(dense[begin])}});
              begin = end;
            }
            std::map<std::string, std::size_t> expert_counts_by_device;
            for (std::size_t layer = 0; layer < dense.size(); ++layer)
              for (const auto place : resolved.expert_places(layer))
                ++expert_counts_by_device[place_name(place)];
            record["expert_counts_by_device"] = expert_counts_by_device;
            record["projected_gpu_kv_token_capacity"] =
                nlohmann::json::object();
            for (const auto &[handle, pages] : projected_gpu_kv_pages)
              record["projected_gpu_kv_token_capacity"][place_name(handle)] =
                  vulformer::checked_mul(pages, tokens_per_page);
            record["initialized_request_slots"] = planned.request_slots;
            record["placement_forecast_requests"] = placement_request_forecast;
            record["placement_prefill_rows"] = placement_prefill_rows;
            const auto narrowest = std::ranges::min_element(prepared->entries(), {},
                [](const auto &entry) { return entry.backend->limits().maximum_batch_rows; });
            record["startup_prefill_rows"] = narrowest->backend->limits().maximum_batch_rows;
            record["mtp_device_bytes"] = nlohmann::json::object();
            record["layer_placement_vram_bytes"] = nlohmann::json::object();
            for (const auto handle : resolved.gpu_handles()) {
              const auto device_id = place_name(handle);
              if (const auto index = vulkan_device_index(device_id))
                if (const auto budget = vulformer::ScopedLocalGpuPlacementBudgets::for_device(*index))
                  record["layer_placement_vram_bytes"][device_id] = *budget;
              auto bytes = mtp_charge(handle);
              if (startup_qwen4_mtp && resolved.gpu_for_unit_or_preceding(
                      profile->config().layer_count + 1) == handle) {
                const auto &runtime = startup_qwen4_mtp->allocation->selection.runtime;
                bytes = startup_qwen4_mtp->charge_by_heap[
                    runtime->selected_device_local_heap_index()];
              }
              if (bytes)
                record["mtp_device_bytes"][device_id] = bytes;
            }
            record["forecast_gpu_kv_token_capacity"] = nlohmann::json::object();
            for (const auto &[handle, pages] : forecast_gpu_kv_pages)
              record["forecast_gpu_kv_token_capacity"][place_name(handle)] = pages
                  ? nlohmann::json(vulformer::checked_mul(*pages, tokens_per_page))
                  : nlohmann::json(nullptr);
            const auto encoded = record.dump();
            vulformer::emit_diagnostic_record("LOCAL_PLACEMENT " + encoded + "\n");
            if (const auto sink = vulformer::diagnostic_system_sink.load(std::memory_order_acquire))
              sink("local_placement", encoded);
          } catch (...) {
            vulformer::emit_diagnostic_record("LOCAL_PLACEMENT diagnostic unavailable\n");
          }
        }
        return std::make_shared<
            const vulformer::LocalExecutableVulkanBackendGroup>(
            std::move(*prepared));
      };
  const auto configure_local_vulkan_kv = [&](auto &backend) {
    const auto &primary = backend.local_backends->entries().front().backend;
    backend.limits.weight_offloading = uses_live_weight_offload(primary->profile()->config());
    if (uses_primary_weight_offload(primary->profile()->config())) {
      // Bootstrap uses the interval solver to fit whole CPU layers. A lone
      // execution owner can then use the same primary plan at runtime.
      backend.vulkan_backend = primary;
      backend.local_backends.reset();
      backend.page_manager.reset();
      backend.gpu_kv_runtime = backend.vulkan_backend->selected_runtime();
      backend.gpu_kv_tokens_per_page = static_cast<int>(tokens_per_page);
      backend.kv_decode_headroom_tokens = size_parameter(params.kv_decode_headroom_tokens);
      return;
    }
    // Recurrent-only schedules have no KV owner on any selected device.
    if (!primary->profile()->config().paged_attention_layer_count())
      return;
    if (params.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY &&
        !weight_aligned_kv &&
        params.kv_placement != VULFORMER_KV_PLACEMENT_ADAPTIVE)
      return;
    if (params.kv_gpu_pool_tokens)
      backend.local_gpu_kv_pool_pages =
          vulformer::checked_cached_token_page_count(
              size_parameter(params.kv_gpu_pool_tokens), tokens_per_page);
    const auto &assignment = backend.local_backends->assignment();
    if (weight_aligned_kv && !uses_cold_weight_home(primary->profile()->config())) {
      std::vector<vulformer::FixedWeightPlace> dense_places;
      dense_places.reserve(assignment.dense_layer_places().size());
      for (const auto handle : assignment.dense_layer_places())
        dense_places.push_back(assignment.inventory().device(handle).kind ==
                                       vulformer::LocalDeviceKind::Cpu
                                   ? vulformer::FixedWeightPlace::Cpu
                                   : vulformer::FixedWeightPlace::Gpu);
      if (!weight_offloading ||
          std::find(dense_places.begin(), dense_places.end(),
                    vulformer::FixedWeightPlace::Cpu) != dense_places.end()) {
        const auto geometry = vulformer::plan_dense_transformer_paged_kv_geometry(
            backend.local_backends->entries()
                .front()
                .backend->profile()
                ->config());
        const auto kv_plan =
            vulformer::plan_fixed_weight_aligned_kv(geometry, dense_places);
        if (!kv_plan.cpu_storage_layers.empty())
          backend.page_manager =
              make_cpu_page_manager(kv_plan.cpu_storage_layers);
      }
    } else if (params.kv_placement == VULFORMER_KV_PLACEMENT_ADAPTIVE) {
      backend.kv_placement_strategy =
          std::make_shared<vulformer::SmallestChargedKvPlacementStrategy>(
              static_cast<int>(params.kv_cpu_threshold_tokens),
              static_cast<int>(params.kv_decode_headroom_tokens));
    }
    backend.local_gpu_kv = true;
    backend.gpu_kv_tokens_per_page = static_cast<int>(tokens_per_page);
    backend.kv_decode_headroom_tokens =
        size_parameter(params.kv_decode_headroom_tokens);
  };

  const auto configure_common_vulkan = [&](auto &backend, const auto &profile,
                                            const OwnedDevice &selected,
                                            std::size_t device_index,
                                            bool local) {
    if (local && params.kv_placement == VULFORMER_KV_PLACEMENT_GPU_ONLY &&
        (params.experimental_features & VULFORMER_EXPERIMENTAL_VULKAN_KV_PREFIX_COPY))
      throw SelectedPlacementUnsupported(
          "fixed GPU KV prefix copy requires a single GPU execution owner");
    backend.limits.host_arena_bytes = size_parameter(params.vulkan_host_arena_bytes);
    backend.limits.relocation_plan = params.relocation_plan;
    backend.limits.relocation_amplification = params.relocation_amplification
        ? params.relocation_amplification : 2000;
    backend.limits.kv_defrag_scratch_bytes = size_parameter(
        std::max(params.vulkan_kv_defrag_scratch_bytes,
                 vulformer::kDefaultKvDefragScratchBytes));
    auto limits = common_service_limits(backend.limits);
    // Placement and live construction use the same slot-growth policy when
    // pricing the initial recurrent backing.
    limits.dynamic_execution_slots = config.dynamic_execution_slots;
    if (backend.limits.mtp_assistant &&
        config.computation_mode == vulformer::ComputationMode::Performance) {
      struct Candidate {
        const OwnedDevice *selection;
        std::shared_ptr<vulformer::VulkanRuntime> runtime;
        std::uint64_t available;
      };
      std::vector<Candidate> candidates;
      for (const auto &device : model.devices) {
        const auto index = vulkan_device_index(device.id);
        if (!index || (!model.mtp_device_id.empty() && device.id != model.mtp_device_id))
          continue;
        vulformer::execution_startup_diagnostic("mtp", "candidate-runtime", "begin",
                                               static_cast<int>(*index));
        auto runtime = service_runtime(*index);
        if (!runtime)
          runtime = std::make_shared<vulformer::VulkanRuntime>(*index);
        vulformer::execution_startup_diagnostic("mtp", "candidate-runtime", "end",
            static_cast<int>(*index), runtime->runtime_identity());
        const auto available = std::min(device.memory_limit,
            runtime->available_device_heap_bytes()[runtime->selected_device_local_heap_index()]);
        candidates.push_back({&device, std::move(runtime), available});
      }
      std::stable_sort(candidates.begin(), candidates.end(),
          [](const auto &a, const auto &b) { return a.available > b.available; });
      for (auto &candidate : candidates) {
        vulformer::execution_startup_diagnostic("mtp", "projection-allocation", "begin",
            candidate.runtime->place().device_id, candidate.runtime->runtime_identity(),
            candidate.available);
        auto allocation = vulformer::prepare_gemma4_mtp_vulkan_projections(
            *backend.limits.mtp_assistant, candidate.runtime, candidate.available, 1, {},
            std::min({model.mtp_draft_tokens ? model.mtp_draft_tokens
                                           : vulformer::kGemma4MtpVerificationRows - 1,
                      batch_tokens, profile->config().maximum_sequence_length}),
            selected_kv_format == vulformer::KvBlockFormat::Q10_32_F32);
        vulformer::execution_startup_diagnostic("mtp", "projection-allocation",
            allocation.executor ? "end" : "declined",
            candidate.runtime->place().device_id, candidate.runtime->runtime_identity(),
            allocation.device_bytes);
        if (!allocation.executor)
          continue;
        startup_mtp = std::move(allocation);
        startup_mtp_runtime = std::move(candidate.runtime);
        startup_mtp_device = candidate.selection->handle;
        backend.limits.mtp_projections = startup_mtp.executor;
        mtp_configuration->vulkan_projections = true;
        mtp_configuration->device_name = startup_mtp_runtime->physical_device_name();
        mtp_configuration->device_id = candidate.selection->id;
        vulformer::emit_diagnostic_printf(
            "MTP_PLACEMENT provider=vulkan phase=before_target device=%s runtime=%llu "
            "device_bytes=%llu available_bytes=%llu selection=%s\n",
            candidate.selection->id.c_str(),
            static_cast<unsigned long long>(startup_mtp_runtime->runtime_identity()),
            static_cast<unsigned long long>(startup_mtp.device_bytes),
            static_cast<unsigned long long>(candidate.available),
            model.mtp_device_id.empty() ? "most_free" : "explicit");
        break;
      }
      if (!startup_mtp.executor && !model.mtp_device_id.empty())
        throw vulformer::ServiceCapacityRejection(
            vulformer::ServiceCapacityCause::Permanent,
            "MTP projection weights and workspace do not fit the selected GPU");
    }
    const auto normal_shape = PrefillWorkspaceShape::configured(
        backend.prefill_chunk_tokens, batch_tokens, batch_members,
        serial_prefill_conversion, serial_tiled_conversion);
    const auto maximum_prefill_rows = std::min(prefill_maximum_rows, normal_shape.batch_rows);
    const auto minimum_prefill_rows = std::clamp(
        size_parameter(params.physical_prefill_minimum_rows),
        PrefillWorkspaceShape::minimum_row_limit, maximum_prefill_rows);
    const bool plan_live_modes =
        has_dynamic_execution_slots(params) &&
        !params.kv_gpu_pool_tokens &&
        selected_kv_mode != ServiceAllocation::KvMode::Cpu &&
        normal_shape.batch_rows > PrefillWorkspaceShape::minimum_row_limit;
    const bool mtp_on_automatic_multi_gpu =
        local && automatic_gpu_placement && selected_gpu_count > 1 &&
        (startup_mtp.executor || (profile->qwen4_source() &&
          (limits.mtp_draft_tokens || limits.qwen4_mtp_auto)));
    const bool start_at_prefill_floor = plan_live_modes && mtp_on_automatic_multi_gpu &&
        minimum_prefill_rows < normal_shape.batch_rows;
    const auto prepare = [&](PrefillWorkspaceShape shape, std::size_t startup_rows = 0) {
      auto planned = plan_common_vulkan_backend(
          *profile, shape, plan_live_modes ? normal_shape.batch_rows : 0);
      planned.register_switchable_workspace = plan_live_modes;
      const auto rows = std::pair{planned.maximum_rows, planned.maximum_batch_rows};
      // Exhaust GPU-only workspace reductions before considering CPU weights.
      // The suffix is fixed at startup. KV residency remains adaptive.
      const bool allow_cpu_suffix = weight_offloading ||
          (adaptive_cpu_placement &&
           (startup_rows ? startup_rows : shape.batch_rows) <= minimum_prefill_rows &&
           (has_dynamic_execution_slots(params) || (shape.serial_native && shape.serial_tiled)));
      if (!local) {
        try {
          backend.vulkan_backend = make_common_vulkan_backend(
              profile, allow_cpu_suffix ? planned : std::move(planned), selected,
              device_index, limits);
          return rows;
        } catch (const vulformer::ServiceCapacityRejection &error) {
          if (!allow_cpu_suffix || error.cause() != vulformer::ServiceCapacityCause::Permanent)
            throw;
          local = true;
        }
      }
      backend.local_backends = make_local_vulkan_backends(
          profile, planned, selected, limits,
          plan_live_modes ? minimum_prefill_rows : planned.maximum_rows,
          startup_rows, allow_cpu_suffix);
      return rows;
    };

    const auto prepare_reduced = [&](PrefillWorkspaceShape shape,
                                     const char *mode, const char *reason) {
      const auto [request_rows, physical_rows] = prepare(shape);
      backend.prefill_chunk_tokens = request_rows;
      config.physical_execution_rows = physical_rows;
      vulformer::emit_diagnostic_printf(
          "PREFILL_MODE phase=startup mode=%s requested_rows=%zu "
          "effective_rows=%zu conversion=%s severity=warning reason=%s\n",
          mode, batch_tokens, physical_rows,
          shape.serial_native && shape.serial_tiled ? "serial" : "auto", reason);
    };
    try {
      if (start_at_prefill_floor) {
        (void)prepare(normal_shape, minimum_prefill_rows);
        config.physical_execution_rows = minimum_prefill_rows;
      } else {
        (void)prepare(normal_shape);
      }
    } catch (const vulformer::ServiceCapacityRejection &error) {
      // Both selected-device planners report a permanent capacity miss before
      // they upload weights. Driver failures and invalid placements still
      // follow the ordinary error path.
      // Dynamic slots already price serial conversion as mandatory storage
      // and borrow the optional parallel backing only during execution.
      const bool may_reduce_conversion_backing =
          !has_dynamic_execution_slots(params) &&
          !(normal_shape.serial_native && normal_shape.serial_tiled);
      if (start_at_prefill_floor ||
          error.cause() != vulformer::ServiceCapacityCause::Permanent)
        throw;
      if (plan_live_modes) {
        std::string reason = error.what();
        auto candidate = normal_shape.next_smaller(minimum_prefill_rows, maximum_prefill_rows);
        if (!candidate || candidate->batch_rows < minimum_prefill_rows)
          throw;
        for (; candidate; candidate = candidate->next_smaller(
                 minimum_prefill_rows, maximum_prefill_rows)) {
          const auto minimum =
              candidate->batch_rows == minimum_prefill_rows;
          try {
            prepare_reduced(*candidate, minimum ? "minimum" : "pressure",
                            reason.c_str());
            break;
          } catch (const vulformer::ServiceCapacityRejection &compact_error) {
            if (minimum || compact_error.cause() !=
                               vulformer::ServiceCapacityCause::Permanent)
              throw;
            reason = compact_error.what();
          }
        }
      } else {
        const auto pressure = normal_shape.pressure(minimum_prefill_rows);
        const bool can_reduce = pressure.batch_rows < normal_shape.batch_rows ||
                                may_reduce_conversion_backing;
        if (adaptive_cpu_placement && pressure.batch_rows > minimum_prefill_rows) {
          // Fixed workspaces have no live width ladder. Preserve the usual
          // pressure shape if it fits before pricing the smallest legal shape.
          const auto floor = PrefillWorkspaceShape{
              std::min(pressure.request_rows, minimum_prefill_rows),
              minimum_prefill_rows, true, true};
          if (can_reduce) {
            try {
              prepare_reduced(pressure, "pressure", error.what());
            } catch (const vulformer::ServiceCapacityRejection &reduced) {
              if (reduced.cause() != vulformer::ServiceCapacityCause::Permanent)
                throw;
              prepare_reduced(floor, "minimum", reduced.what());
            }
          } else {
            prepare_reduced(floor, "minimum", error.what());
          }
        } else {
          if (!can_reduce)
            throw;
          prepare_reduced(pressure, "pressure", error.what());
        }
      }
    }

    backend.limits.qwen4_mtp_plan = startup_qwen4_mtp;
    if (plan_live_modes) {
      if (local)
        for (const auto &entry : backend.local_backends->entries())
          entry.backend->prepare_prefill_workspace_modes(
              minimum_prefill_rows, maximum_prefill_rows,
              start_at_prefill_floor ? std::optional(normal_shape) : std::nullopt);
      else
        backend.vulkan_backend->prepare_prefill_workspace_modes(
            minimum_prefill_rows, maximum_prefill_rows);
    }
    if (backend.limits.mtp_projections) {
      const auto embedding = local ? backend.local_backends->backend_for_unit(0)
                                   : backend.vulkan_backend;
      // A selected assistant GPU need not own a target tensor. Charge its
      // coexistence to a matching target backend when present; otherwise its
      // startup allocation has already been checked against that GPU's own
      // model/heap limit and there is no target KV pool to price on it.
      const auto publish = [&](const auto &device_backend) {
        if (device_backend->selected_runtime() == startup_mtp_runtime)
          device_backend->set_startup_auxiliary_device_bytes(startup_mtp.device_bytes);
      };
      if (local)
        for (const auto &entry : backend.local_backends->entries())
          publish(entry.backend);
      else
        publish(backend.vulkan_backend);
      if (embedding && embedding->selected_runtime() == startup_mtp_runtime)
        vulformer::bind_gemma4_mtp_projection_embedding(
            *backend.limits.mtp_projections, embedding);
    } else if (backend.limits.mtp_assistant) {
      const char *reason = config.computation_mode == vulformer::ComputationMode::Performance
          ? "no selected GPU can reserve the assistant allocation"
          : "Correctness mode uses CPU assistant projections";
      mtp_configuration->cpu_reason = reason;
      if (config.computation_mode == vulformer::ComputationMode::Performance ||
          !model.mtp_device_id.empty()) {
        const auto primary = local ? backend.local_backends->entries().front().backend
                                   : backend.vulkan_backend;
        primary->selected_runtime()->report_feature_fallback(
            "Gemma 4 MTP GPU projections", reason, "host assistant projections");
      }
      vulformer::emit_diagnostic_printf("MTP_PLACEMENT provider=cpu reason=%s\n", reason);
    }
    if (local)
      configure_local_vulkan_kv(backend);
    else
      configure_vulkan_kv(backend);
  };
#endif

  // Project the caller's validated budgets once for every common package.
  // Family identity stays above this mechanism; no adapter may invent a second
  // set of default limits or preallocate a different execution inventory.
  const auto configure_common = [&]<typename Backend>(Backend backend) {
    backend.page_manager = page_manager;
    backend.prefill_chunk_tokens = std::min(
        prefill_tokens, backend.model->config().maximum_sequence_length);
#ifdef VULFORMER_ENABLE_VULKAN
    const auto &selected = model.devices.at(model.selected_device_index);
    const auto device_index = vulkan_device_index(selected.id);
    std::shared_ptr<const vulformer::TransformerVulkanExecutionProfile> profile;
    if (device_index) {
      vulformer::execution_startup_diagnostic("native", "vulkan-profile", "begin",
                                             static_cast<int>(*device_index));
      profile = [&]() -> std::shared_ptr<
                          const vulformer::TransformerVulkanExecutionProfile> {
        if constexpr (std::is_same_v<
                          Backend,
                          vulformer::ProductionEngineSmolLM3BackendConfig>)
          return vulformer::adapt_smollm3_for_common_vulkan(backend.model);
        else if constexpr (
            std::is_same_v<Backend,
                           vulformer::ProductionEngineRoutedGgufBackendConfig>)
          return vulformer::adapt_routed_gguf_for_common_vulkan(backend.model);
        else if constexpr (std::is_same_v<
                               Backend,
                               vulformer::ProductionEngineGemma4BackendConfig>)
          return vulformer::adapt_gemma4_dense_for_common_vulkan(backend.model);
        else if constexpr (
            std::is_same_v<Backend,
                           vulformer::ProductionEngineQwenHybridBackendConfig>)
          return vulformer::adapt_qwen_hybrid_for_common_vulkan(backend.model);
        else if constexpr (std::is_same_v<
                               Backend, vulformer::ProductionEngineQwen4MoeBackendConfig>)
          return vulformer::adapt_dense_transformer_execution_for_common_vulkan(
              backend.model, backend.model, vulformer::TransformerVulkanEvaluationComposition::PerLayer);
        else
          return vulformer::adapt_llama_dense_for_common_vulkan(backend.model);
      }();
      vulformer::execution_startup_diagnostic("native", "vulkan-profile", "end",
                                             static_cast<int>(*device_index));
      // Packed Vulkan GEMMs now decompose into compiled row tiles, so the
      // scheduler's logical prefill chunk is not narrowed to one kernel M.
    }
#endif
    backend.limits.max_active_requests = active;
    backend.limits.max_pending_submissions = pending;
    backend.limits.max_ready_work = ready;
    backend.limits.max_batch_members = batch_members;
    backend.limits.max_packed_rows = batch_tokens;
    backend.limits.max_provisional_float_elements = provisional_floats;
    backend.limits.max_gemm_roots = gemm_roots;
    if constexpr (std::is_same_v<
                      Backend,
                      vulformer::ProductionEngineQwenHybridBackendConfig> ||
                  std::is_same_v<Backend, vulformer::ProductionEngineQwen4MoeBackendConfig>) {
      const auto &execution = [&]() -> const vulformer::DenseTransformerExecutionModel & {
        if constexpr (std::is_same_v<Backend, vulformer::ProductionEngineQwenHybridBackendConfig>)
          return *backend.model->execution;
        else
          return *backend.model;
      }();
      auto geometry = vulformer::plan_dense_transformer_paged_kv_geometry(
          backend.model->config());
      geometry.tokens_per_page = static_cast<int>(tokens_per_page);
      const bool gpu_attention = params.kv_placement != VULFORMER_KV_PLACEMENT_CPU;
      if (gpu_attention) {
        geometry.residency = vulformer::KvPageResidencyTier::Gpu;
        geometry.backing = vulformer::KvPageBackingKind::GpuMemory;
      }
      backend.limits.max_attention_roots =
          vulformer::plan_dense_transformer_service_request(
              execution, geometry.layer_count ? &geometry : nullptr, prompt, completion,
              backend.prefill_chunk_tokens, gemm_roots,
              forward_only
                  ? vulformer::DenseTransformerOutputDemand::
                        NormalizedHiddenStates
                  : vulformer::DenseTransformerOutputDemand::FullLogits,
              may_execute_cpu_weights(model, params),
              params.kv_placement == VULFORMER_KV_PLACEMENT_ADAPTIVE)
              .maximum_attention_roots;
      // Persistent recurrence is charged as fixed request storage, not scratch.
      backend.limits.max_provisional_float_elements =
          floats(capacity_plan.provisional_workspace_bytes);
    } else {
      backend.limits.max_attention_roots = maximum_full_attention_roots(
          backend.model->config(), prompt, completion, maximum_request_tokens,
          backend.prefill_chunk_tokens);
    }
    backend.limits.max_physical_workspace_float_elements =
        physical_workspace_floats;
    backend.limits.max_completed_results = retained;
    backend.limits.max_prompt_tokens = prompt;
    backend.limits.max_generation_tokens = completion;
    set_forward_head(backend.limits, forward_only);
    configure_service_history(backend.limits);
    backend.limits.worker_count = workers;
    backend.limits.max_m17_internal_ready = std::max(
        backend.limits.max_gemm_roots, backend.limits.max_attention_roots);
    backend.limits.max_m17_completions = active;
    backend.limits.max_m17_admitted_groups = active;
    backend.limits.max_m17_producers = continuation_producers;
#ifdef VULFORMER_ENABLE_VULKAN
    if (device_index) {
      bool use_local_backend_group = false;
      if constexpr (
          std::is_same_v<Backend,
                         vulformer::ProductionEngineLlamaDenseBackendConfig> ||
          std::is_same_v<Backend,
                         vulformer::ProductionEngineGemma4BackendConfig> ||
          std::is_same_v<Backend,
                         vulformer::ProductionEngineSmolLM3BackendConfig> ||
          std::is_same_v<Backend,
                         vulformer::ProductionEngineRoutedGgufBackendConfig> ||
          std::is_same_v<Backend,
                         vulformer::ProductionEngineQwenHybridBackendConfig> ||
          std::is_same_v<Backend, vulformer::ProductionEngineQwen4MoeBackendConfig>)
        use_local_backend_group = uses_local_vulkan_backend_group(*device_index);
      configure_common_vulkan(backend, profile, selected, *device_index,
                              use_local_backend_group);
    }
#endif
    config.backend = std::move(backend);
  };

  switch (model.kind) {
  case vulformer::ProductionEngineModelKind::DiffusionGemma:
    throw std::logic_error("DiffusionGemma requires its canvas service");
  case vulformer::ProductionEngineModelKind::Qwen3Next:
  case vulformer::ProductionEngineModelKind::Qwen35Dense: {
    vulformer::ProductionEngineQwenHybridBackendConfig backend;
    backend.model =
        std::get<std::shared_ptr<const vulformer::QwenHybridModelPackage>>(
            model.package);
    configure_common(std::move(backend));
    break;
  }
  case vulformer::ProductionEngineModelKind::Qwen4Moe: {
    vulformer::ProductionEngineQwen4MoeBackendConfig backend;
    if (!forward_only) {
      backend.limits.mtp_draft_tokens = model.mtp_draft_tokens;
      backend.limits.qwen4_mtp_auto = model.qwen4_mtp_auto;
    }
    backend.model = std::get<
        std::shared_ptr<const vulformer::DenseTransformerExecutionModel>>(model.package);
    configure_common(std::move(backend));
    if (!forward_only && (model.mtp_draft_tokens || model.qwen4_mtp_auto)) {
      auto &mtp = mtp_configuration.emplace();
      mtp.draft_tokens = model.mtp_draft_tokens;
#ifdef VULFORMER_ENABLE_VULKAN
      const auto &configured =
          std::get<vulformer::ProductionEngineQwen4MoeBackendConfig>(config.backend);
      const auto finalization = configured.local_backends
          ? configured.local_backends->backend_for_unit(configured.model->config().layer_count + 1)
          : configured.vulkan_backend;
      if (finalization) {
        const auto runtime = finalization->selected_runtime();
        mtp.vulkan_projections = true;
        mtp.device_name = runtime->physical_device_name();
        mtp.device_id = "vulkan:" + std::to_string(runtime->place().device_id);
      }
#endif
      if (!mtp.vulkan_projections)
        mtp.cpu_reason = "the target executes on CPU";
    }
    break;
  }
  case vulformer::ProductionEngineModelKind::DenseGemma4: {
    vulformer::ProductionEngineGemma4BackendConfig backend;
    if (!forward_only) {
      backend.limits.mtp_assistant = model.mtp_assistant;
      backend.limits.mtp_draft_tokens = model.mtp_draft_tokens;
      backend.limits.mtp_attention_rows = size_parameter(params.mtp_attention_rows);
    }
    backend.model =
        std::get<std::shared_ptr<const vulformer::Gemma4DenseModelPackage>>(
            model.package);
    configure_common(std::move(backend));
    break;
  }
  case vulformer::ProductionEngineModelKind::DenseLlama:
  case vulformer::ProductionEngineModelKind::SmolLM3:
  case vulformer::ProductionEngineModelKind::Qwen2Moe: {

    if (model.kind == vulformer::ProductionEngineModelKind::Qwen2Moe) {
      vulformer::ProductionEngineRoutedGgufBackendConfig backend;
      backend.model =
          std::get<std::shared_ptr<const vulformer::RoutedGgufModelPackage>>(
              model.package);
      configure_common(std::move(backend));
    } else if (model.kind == vulformer::ProductionEngineModelKind::SmolLM3) {
      vulformer::ProductionEngineSmolLM3BackendConfig backend;
      backend.model =
          std::get<std::shared_ptr<const vulformer::SmolLM3ModelPackage>>(
              model.package);
      configure_common(std::move(backend));
    } else {
      vulformer::ProductionEngineLlamaDenseBackendConfig backend;
      backend.model =
          std::get<std::shared_ptr<const vulformer::LlamaDenseModelPackage>>(
              model.package);
      configure_common(std::move(backend));
    }
    break;
  }
  case vulformer::ProductionEngineModelKind::DenseQwen2:
  case vulformer::ProductionEngineModelKind::DenseQwen3: {
    vulformer::ProductionEngineQwen3DenseBackendConfig backend;
    backend.model =
        std::get<std::shared_ptr<const vulformer::Qwen3DenseModelPackage>>(
            model.package);
    backend.page_manager = page_manager;
    backend.prefill_chunk_tokens = prefill_tokens;
    backend.limits.max_active_requests = active;
    backend.limits.max_pending_submissions = pending;
    backend.limits.max_ready_work = ready;
    backend.limits.max_batch_members = batch_members;
    backend.limits.max_packed_rows = batch_tokens;
    backend.limits.max_provisional_float_elements = provisional_floats;
    backend.limits.max_gemm_roots = gemm_roots;
    backend.limits.max_attention_roots = maximum_full_attention_roots(
        backend.model->config(), prompt, completion, maximum_request_tokens,
        backend.prefill_chunk_tokens);
    backend.limits.max_physical_workspace_float_elements =
        physical_workspace_floats;
    backend.limits.max_completed_results = retained;
    backend.limits.max_prompt_tokens = prompt;
    backend.limits.max_generation_tokens = completion;
    set_forward_head(backend.limits, forward_only);
    configure_service_history(backend.limits);
    backend.limits.worker_count = workers;
    backend.limits.max_m17_internal_ready = std::max(
        backend.limits.max_gemm_roots, backend.limits.max_attention_roots);
    backend.limits.max_m17_completions = active;
    backend.limits.max_m17_admitted_groups = active;
    backend.limits.max_m17_producers = continuation_producers;
#ifdef VULFORMER_ENABLE_VULKAN
    const auto &selected = model.devices.at(model.selected_device_index);
    if (const auto device_index = vulkan_device_index(selected.id)) {
      backend.limits.max_m17_admitted_groups = active;
      backend.limits.max_m17_completions = active;
      backend.limits.max_m17_producers = continuation_producers;
      auto common =
          vulformer::adapt_qwen3_dense_for_common_vulkan(backend.model);
      configure_common_vulkan(backend, common, selected, *device_index,
                              uses_local_vulkan_backend_group(*device_index));
    }
#endif
    config.backend = std::move(backend);
    break;
  }
  case vulformer::ProductionEngineModelKind::DenseGemma2:
  case vulformer::ProductionEngineModelKind::DenseGemma3: {
    vulformer::ProductionEngineGemma3DenseBackendConfig backend;
    backend.model =
        std::get<std::shared_ptr<const vulformer::Gemma3DenseModelPackage>>(
            model.package);
    backend.page_manager = page_manager;
    backend.prefill_chunk_tokens = prefill_tokens;
    backend.limits.max_active_requests = active;
    backend.limits.max_pending_submissions = pending;
    backend.limits.max_ready_work = ready;
    backend.limits.max_batch_members = batch_members;
    backend.limits.max_packed_rows = batch_tokens;
    backend.limits.max_provisional_float_elements = provisional_floats;
    backend.limits.max_gemm_roots = gemm_roots;
    backend.limits.max_attention_roots = maximum_full_attention_roots(
        backend.model->config(), prompt, completion, maximum_request_tokens,
        backend.prefill_chunk_tokens);
    backend.limits.max_physical_workspace_float_elements =
        physical_workspace_floats;
    backend.limits.max_completed_results = retained;
    backend.limits.max_prompt_tokens = prompt;
    backend.limits.max_generation_tokens = completion;
    set_forward_head(backend.limits, forward_only);
    configure_service_history(backend.limits);
    backend.limits.worker_count = workers;
    backend.limits.max_m17_internal_ready = std::max(
        backend.limits.max_gemm_roots, backend.limits.max_attention_roots);
    backend.limits.max_m17_completions = active;
    backend.limits.max_m17_admitted_groups = active;
    backend.limits.max_m17_producers = continuation_producers;
#ifdef VULFORMER_ENABLE_VULKAN
    const auto &selected = model.devices.at(model.selected_device_index);
    if (const auto device_index = vulkan_device_index(selected.id)) {
      backend.limits.max_m17_admitted_groups = active;
      backend.limits.max_m17_completions = active;
      backend.limits.max_m17_producers = continuation_producers;
      auto common =
          vulformer::adapt_gemma3_dense_for_common_vulkan(backend.model);
      configure_common_vulkan(backend, common, selected, *device_index,
                              uses_local_vulkan_backend_group(*device_index));
    }
#endif
    config.backend = std::move(backend);
    break;
  }
  case vulformer::ProductionEngineModelKind::Mixtral: {
    if (const auto *package = std::get_if<
            std::shared_ptr<const vulformer::RoutedGgufModelPackage>>(
            &model.package)) {
      vulformer::ProductionEngineRoutedGgufBackendConfig backend;
      backend.model = *package;
      configure_common(std::move(backend));
      break;
    }
    vulformer::ProductionEngineMixtralBackendConfig backend;
    backend.model =
        std::get<std::shared_ptr<const vulformer::MixtralModelPackage>>(
            model.package);
    backend.page_manager = page_manager;
    backend.prefill_chunk_tokens = prefill_tokens;
    backend.limits.max_active_requests = active;
    backend.limits.max_pending_submissions = pending;
    backend.limits.max_ready_work = ready;
    backend.limits.max_batch_members = batch_members;
    backend.limits.max_packed_rows = batch_tokens;
    backend.limits.max_routed_rows =
        common_routed_cpu
            ? size_parameter(capacity_plan.request_routed_row_capacity)
            : size_parameter(capacity_plan.routed_row_capacity);
    backend.limits.max_provisional_float_elements =
        common_routed_cpu ? cpu_routed_provisional_floats : provisional_floats;
    backend.limits.max_gemm_roots = gemm_roots;
    backend.limits.max_attention_roots = maximum_full_attention_roots(
        backend.model->config(), prompt, completion, maximum_request_tokens,
        backend.prefill_chunk_tokens);
    backend.limits.max_physical_workspace_float_elements =
        physical_workspace_floats;
    backend.limits.max_completed_results = retained;
    backend.limits.max_prompt_tokens = prompt;
    backend.limits.max_generation_tokens = completion;
    set_forward_head(backend.limits, forward_only);
    configure_service_history(backend.limits);
    backend.limits.worker_count = workers;
    backend.limits.max_expert_workspace_float_elements =
        common_routed_cpu ? cpu_routed_arena_floats : expert_workspace_floats;
    backend.limits.max_m17_internal_ready = std::max(
        backend.limits.max_gemm_roots, backend.limits.max_attention_roots);
    backend.limits.max_m17_completions = active;
    backend.limits.max_m17_admitted_groups = active;
    backend.limits.max_m17_producers = continuation_producers;
#ifdef VULFORMER_ENABLE_VULKAN
    const auto &selected = model.devices.at(model.selected_device_index);
    if (const auto device_index = vulkan_device_index(selected.id)) {
      backend.limits.max_m17_admitted_groups = active;
      backend.limits.max_m17_completions = active;
      backend.limits.max_m17_producers = continuation_producers;
      auto common = vulformer::adapt_mixtral_for_common_vulkan(backend.model);
      configure_common_vulkan(backend, common, selected, *device_index,
                              uses_local_vulkan_backend_group(*device_index));
    }
#endif
    config.backend = std::move(backend);
    break;
  }
  case vulformer::ProductionEngineModelKind::Gemma4Moe: {
    vulformer::ProductionEngineGemma4MoeBackendConfig backend;
    if (!forward_only) {
      backend.limits.mtp_assistant = model.mtp_assistant;
      backend.limits.mtp_draft_tokens = model.mtp_draft_tokens;
      backend.limits.mtp_attention_rows = size_parameter(params.mtp_attention_rows);
    }
    backend.model =
        std::get<std::shared_ptr<const vulformer::Gemma4MoeModelPackage>>(
            model.package);
    backend.page_manager = page_manager;
    backend.prefill_chunk_tokens = prefill_tokens;
    backend.limits.max_active_requests = active;
    backend.limits.max_pending_submissions = pending;
    backend.limits.max_ready_work = ready;
    backend.limits.max_batch_members = batch_members;
    backend.limits.max_packed_rows = batch_tokens;
    backend.limits.max_routed_rows =
        common_routed_cpu
            ? size_parameter(capacity_plan.request_routed_row_capacity)
            : size_parameter(capacity_plan.routed_row_capacity);
    backend.limits.max_provisional_float_elements =
        common_routed_cpu ? cpu_routed_provisional_floats : provisional_floats;
    backend.limits.max_gemm_roots = gemm_roots;
    backend.limits.max_attention_roots = maximum_full_attention_roots(
        backend.model->config(), prompt, completion, maximum_request_tokens,
        backend.prefill_chunk_tokens);
    backend.limits.max_physical_workspace_float_elements =
        physical_workspace_floats;
    backend.limits.max_completed_results = retained;
    backend.limits.max_prompt_tokens = prompt;
    backend.limits.max_generation_tokens = completion;
    set_forward_head(backend.limits, forward_only);
    configure_service_history(backend.limits);
    backend.limits.worker_count = workers;
    backend.limits.max_expert_workspace_float_elements =
        common_routed_cpu ? cpu_routed_arena_floats : expert_workspace_floats;
    backend.limits.max_m17_internal_ready = std::max(
        backend.limits.max_gemm_roots, backend.limits.max_attention_roots);
    backend.limits.max_m17_completions = active;
    backend.limits.max_m17_admitted_groups = active;
    backend.limits.max_m17_producers = continuation_producers;
#ifdef VULFORMER_ENABLE_VULKAN
    const auto &selected = model.devices.at(model.selected_device_index);
    if (const auto device_index = vulkan_device_index(selected.id)) {
      backend.limits.max_m17_admitted_groups = active;
      backend.limits.max_m17_completions = active;
      backend.limits.max_m17_producers = continuation_producers;
      auto common =
          vulformer::adapt_gemma4_moe_for_common_vulkan(backend.model);
      configure_common_vulkan(backend, common, selected, *device_index,
                              uses_local_vulkan_backend_group(*device_index));
    }
#endif
    config.backend = std::move(backend);
    break;
  }
  case vulformer::ProductionEngineModelKind::Qwen3Moe: {
    if (const auto *package = std::get_if<
            std::shared_ptr<const vulformer::RoutedGgufModelPackage>>(
            &model.package)) {
      vulformer::ProductionEngineRoutedGgufBackendConfig backend;
      backend.model = *package;
      configure_common(std::move(backend));
      break;
    }
    vulformer::ProductionEngineQwen3MoeBackendConfig backend;
    backend.model =
        std::get<std::shared_ptr<const vulformer::Qwen3MoeModelPackage>>(
            model.package);
    backend.page_manager = page_manager;
    backend.prefill_chunk_tokens = prefill_tokens;
    backend.limits.max_active_requests = active;
    backend.limits.max_pending_submissions = pending;
    backend.limits.max_ready_work = ready;
    backend.limits.max_batch_members = batch_members;
    backend.limits.max_packed_rows = batch_tokens;
    backend.limits.max_routed_rows =
        common_routed_cpu
            ? size_parameter(capacity_plan.request_routed_row_capacity)
            : size_parameter(capacity_plan.routed_row_capacity);
    backend.limits.max_provisional_float_elements =
        common_routed_cpu ? cpu_routed_provisional_floats : provisional_floats;
    backend.limits.max_gemm_roots = gemm_roots;
    backend.limits.max_attention_roots = maximum_full_attention_roots(
        backend.model->config(), prompt, completion, maximum_request_tokens,
        backend.prefill_chunk_tokens);
    backend.limits.max_physical_workspace_float_elements =
        physical_workspace_floats;
    backend.limits.max_completed_results = retained;
    backend.limits.max_prompt_tokens = prompt;
    backend.limits.max_generation_tokens = completion;
    set_forward_head(backend.limits, forward_only);
    configure_service_history(backend.limits);
    backend.limits.worker_count = workers;
    backend.limits.max_expert_workspace_float_elements =
        common_routed_cpu ? cpu_routed_arena_floats : expert_workspace_floats;
    backend.limits.max_m17_internal_ready = std::max(
        backend.limits.max_gemm_roots, backend.limits.max_attention_roots);
    backend.limits.max_m17_completions = active;
    backend.limits.max_m17_admitted_groups = active;
    backend.limits.max_m17_producers = continuation_producers;
#ifdef VULFORMER_ENABLE_VULKAN
    const auto &selected = model.devices.at(model.selected_device_index);
    if (const auto device_index = vulkan_device_index(selected.id)) {
      backend.limits.max_m17_admitted_groups = active;
      backend.limits.max_m17_completions = active;
      backend.limits.max_m17_producers = continuation_producers;
      auto common = vulformer::adapt_qwen3_moe_for_common_vulkan(backend.model);
      configure_common_vulkan(backend, common, selected, *device_index,
                              uses_local_vulkan_backend_group(*device_index));
    }
#endif
    config.backend = std::move(backend);
    break;
  }
  case vulformer::ProductionEngineModelKind::GptOss: {
    vulformer::ProductionEngineGptOssBackendConfig backend;
    backend.model =
        std::get<std::shared_ptr<const vulformer::GptOssModelPackage>>(
            model.package);
    backend.page_manager = page_manager;
    backend.prefill_chunk_tokens = prefill_tokens;
    backend.limits.max_active_requests = active;
    backend.limits.max_pending_submissions = pending;
    backend.limits.max_ready_work = ready;
    backend.limits.max_batch_members = batch_members;
    backend.limits.max_packed_rows = batch_tokens;
    backend.limits.max_routed_rows =
        common_routed_cpu
            ? size_parameter(capacity_plan.request_routed_row_capacity)
            : std::max(size_parameter(capacity_plan.routed_row_capacity),
                       batch_tokens);
    backend.limits.max_provisional_float_elements =
        common_routed_cpu ? cpu_routed_provisional_floats : provisional_floats;
    backend.limits.max_expert_workspace_float_elements =
        common_routed_cpu ? cpu_routed_arena_floats : expert_workspace_floats;
    backend.limits.max_gemm_roots = gemm_roots;
    backend.limits.max_attention_roots = maximum_full_attention_roots(
        backend.model->config(), prompt, completion, maximum_request_tokens,
        backend.prefill_chunk_tokens);
    backend.limits.max_physical_workspace_float_elements =
        physical_workspace_floats;
    backend.limits.max_completed_results = retained;
    backend.limits.max_prompt_tokens = prompt;
    backend.limits.max_generation_tokens = completion;
    set_forward_head(backend.limits, forward_only);
    configure_service_history(backend.limits);
    backend.limits.worker_count = workers;
    backend.limits.max_m17_internal_ready = std::max(
        backend.limits.max_gemm_roots, backend.limits.max_attention_roots);
    backend.limits.max_m17_completions = active;
    backend.limits.max_m17_admitted_groups = active;
    backend.limits.max_m17_producers = continuation_producers;
#ifdef VULFORMER_ENABLE_VULKAN
    const auto &selected = model.devices.at(model.selected_device_index);
    if (const auto device_index = vulkan_device_index(selected.id)) {
      backend.limits.max_m17_admitted_groups = active;
      backend.limits.max_m17_completions = active;
      backend.limits.max_m17_producers = continuation_producers;
      auto common = vulformer::adapt_gpt_oss_for_common_vulkan(backend.model);
      configure_common_vulkan(backend, common, selected, *device_index,
                              uses_local_vulkan_backend_group(*device_index));
    }
#endif
    config.backend = std::move(backend);
    break;
  }
  case vulformer::ProductionEngineModelKind::DeepSeekV2: {
    vulformer::ProductionEngineDeepSeekV2BackendConfig backend;
    backend.model =
        std::get<std::shared_ptr<const vulformer::DeepSeekV2ModelPackage>>(
            model.package);
    backend.prefill_chunk_tokens = prefill_tokens;
    backend.page_manager = page_manager;
    const auto common_config =
        vulformer::common_deepseek_v2_execution_config(*backend.model);
    backend.limits.max_active_requests = active;
    backend.limits.max_pending_submissions = pending;
    backend.limits.max_ready_work = ready;
    backend.limits.max_batch_members = batch_members;
    backend.limits.max_packed_rows = batch_tokens;
    backend.limits.max_completed_results = retained;
    backend.limits.max_prompt_tokens = prompt;
    backend.limits.max_generation_tokens = completion;
    set_forward_head(backend.limits, forward_only);
    configure_service_history(backend.limits);
    backend.limits.max_provisional_float_elements = provisional_floats;
    backend.limits.max_physical_workspace_float_elements =
        physical_workspace_floats;
    backend.limits.max_gemm_roots = gemm_roots;
    backend.limits.max_attention_roots = maximum_full_attention_roots(
        common_config, prompt, completion, maximum_request_tokens,
        backend.prefill_chunk_tokens);
    backend.limits.max_m17_internal_ready = std::max(
        backend.limits.max_gemm_roots, backend.limits.max_attention_roots);
    backend.limits.max_m17_completions = active;
    backend.limits.max_m17_admitted_groups = active;
    backend.limits.max_m17_producers = continuation_producers;
    backend.limits.worker_count = workers;
#ifdef VULFORMER_ENABLE_VULKAN
    const auto &selected = model.devices.at(model.selected_device_index);
    if (const auto device_index = vulkan_device_index(selected.id)) {
      auto common =
          vulformer::adapt_deepseek_v2_for_common_vulkan(backend.model);
      configure_common_vulkan(backend, common, selected, *device_index,
                              uses_local_vulkan_backend_group(*device_index));
    }
#endif
    config.backend = std::move(backend);
    break;
  }
  case vulformer::ProductionEngineModelKind::DeepSeekV3: {
    vulformer::ProductionEngineDeepSeekV3BackendConfig backend;
    backend.model =
        std::get<std::shared_ptr<const vulformer::DeepSeekV3ModelPackage>>(
            model.package);
    backend.prefill_chunk_tokens = prefill_tokens;
    const auto &deepseek = backend.model->config();
    backend.limits.compact_latent_format = selected_kv_format;
    const auto state_per_request =
        vulformer::plan_deepseek_mla_state_storage(
            {deepseek.layer_count, deepseek.maximum_sequence_length,
             deepseek.kv_low_rank_width, deepseek.query_key_rotary_width,
             selected_kv_format})
            .charged_float_units();
    // Retained token capacity explicitly budgets additional compact arrays.
    // The same geometry owner computes active and idle physical requirements.
    const auto per_token =
        vulformer::plan_deepseek_mla_state_storage(
            {deepseek.layer_count, 1, deepseek.kv_low_rank_width,
             deepseek.query_key_rotary_width, selected_kv_format})
            .charged_float_units();
    const auto compact_state_capacity = vulformer::checked_add(
        vulformer::checked_mul(active, state_per_request),
        vulformer::checked_mul(
            size_parameter(params.retained_history_token_capacity), per_token));
    backend.limits.max_active_requests = active;
    backend.limits.max_pending_submissions = pending;
    backend.limits.max_ready_work = ready;
    backend.limits.max_batch_members = batch_members;
    backend.limits.max_packed_rows = batch_tokens;
    backend.limits.max_routed_rows =
        vulformer::checked_mul(batch_tokens, deepseek.selected_expert_count);
    backend.limits.max_completed_results = retained;
    backend.limits.max_prompt_tokens = prompt;
    backend.limits.max_generation_tokens = completion;
    set_forward_head(backend.limits, forward_only);
    configure_service_history(backend.limits);
    backend.limits.max_compact_state_float_elements = compact_state_capacity;
    const auto request_requirements = maximum_deepseek_v3_request_requirements(
        *backend.model, batch_tokens, maximum_request_tokens);
    backend.limits.max_tensor_arena_float_elements =
        request_requirements.tensor_arena_float_capacity;
    backend.limits.max_workspace_float_elements =
        std::max(physical_workspace_floats,
                 request_requirements.workspace_float_capacity);
    backend.limits.max_expert_selection_elements =
        request_requirements.expert_selection_capacity;
    backend.limits.max_logit_float_elements =
        request_requirements.logit_float_capacity;
    backend.limits.max_m17_internal_ready = ready;
    backend.limits.max_m17_completions = active;
    backend.limits.max_m17_admitted_groups = active;
    backend.limits.max_m17_producers = continuation_producers;
    backend.limits.worker_count = workers;
    config.backend = std::move(backend);
    break;
  }
  }
  // Every paged Transformer backend receives the same resolved storage mode.
  // Keeping this at the common composition boundary prevents a GPU-only
  // service (which has no CPU manager to infer the mode from) from silently
  // reverting to F32 while its fixed pool was built for encoded pages.
  std::visit(
      [&](auto &backend) {
        if (has_dynamic_execution_slots(params)) {
          // CPU attention may publish one continuation per selected member.
          // These are host callback records; request backing grows separately.
          backend.limits.max_m17_admitted_groups =
              std::max(backend.limits.max_m17_admitted_groups, batch_members);
          backend.limits.max_m17_completions =
              std::max(backend.limits.max_m17_completions, batch_members);
          backend.limits.max_m17_producers =
              std::max(backend.limits.max_m17_producers, batch_members);
        }
        if constexpr (requires { backend.limits.max_prefill_requests; }) {
          backend.limits.max_prefill_requests = params.maximum_prefill_requests;
          backend.limits.dynamic_execution_slots = has_dynamic_execution_slots(params);
        }
        if constexpr (requires { backend.limits.max_prefill_rows; })
          backend.limits.max_prefill_rows = prefill_maximum_rows;
        if constexpr (requires { backend.kv_block_format; })
          backend.kv_block_format = selected_kv_format;
#ifdef VULFORMER_ENABLE_VULKAN
        if constexpr (requires { backend.limits.anv_copy_workaround; })
          backend.limits.anv_copy_workaround =
              !(params.experimental_features &
                VULFORMER_EXPERIMENTAL_DISABLE_ANV_KV_COPY_WORKAROUND);
        if constexpr (requires { backend.limits.full_drain_repair; }) {
          backend.limits.full_drain_repair =
              params.experimental_features & VULFORMER_EXPERIMENTAL_KV_REPAIR_FULL_DRAIN;
          backend.limits.disable_kv_relocation =
              params.experimental_features & VULFORMER_EXPERIMENTAL_DISABLE_KV_RELOCATION;
        }
        if constexpr (requires { backend.limits.wavefront_ahead_inputs; })
          backend.limits.wavefront_ahead_inputs =
              (params.experimental_features &
               VULFORMER_EXPERIMENTAL_DISABLE_WAVEFRONT_AHEAD_INPUT) == 0;
        if constexpr (requires { backend.limits.separate_cpu_kv_cohorts; })
          backend.limits.separate_cpu_kv_cohorts =
              (params.experimental_features &
               VULFORMER_EXPERIMENTAL_SEPARATE_CPU_KV_COHORTS) != 0;
        if constexpr (requires { backend.limits.spread_decode_only_cohorts; })
          backend.limits.spread_decode_only_cohorts =
              (params.experimental_features &
               VULFORMER_EXPERIMENTAL_SPREAD_DECODE_ONLY_COHORTS) != 0;
        if constexpr (requires { backend.limits.defer_new_starts_with_cpu_kv; })
          backend.limits.defer_new_starts_with_cpu_kv =
              params.kv_placement == VULFORMER_KV_PLACEMENT_ADAPTIVE &&
              (params.experimental_features &
               VULFORMER_EXPERIMENTAL_DEFER_NEW_STARTS_WITH_CPU_KV) != 0;
        if constexpr (requires { backend.limits.gpu_admission_extra_tokens; })
          if (params.gpu_admission_extra_tokens != UINT64_MAX)
            backend.limits.gpu_admission_extra_tokens = size_parameter(params.gpu_admission_extra_tokens);
        if constexpr (requires { backend.limits.wait_for_gpu_kv_admission; })
          backend.limits.wait_for_gpu_kv_admission =
              config.wait_for_occupied_execution_slots;
        if constexpr (requires { backend.limits.extra_prefill_cohort_budget; })
          backend.limits.extra_prefill_cohort_budget =
              (params.experimental_features &
               VULFORMER_EXPERIMENTAL_PREFILL_EXTRA_COHORT_BUDGET) != 0;
        if constexpr (requires {
                        backend.limits.ahead_prefill_input_preparation;
                      })
          backend.limits.ahead_prefill_input_preparation =
              (params.experimental_features &
               VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS) != 0;
        if constexpr (requires {
                        backend.limits.local_prefill_wavefront;
                        backend.local_backends;
                      }) {
          if (backend.local_backends)
            // A singleton can hold one producer per GPU at a layer handoff.
            backend.limits.max_m17_producers =
                std::max(backend.limits.max_m17_producers,
                         backend.local_backends->entries().size());
          bool local_wavefront = false;
          if (backend.local_backends &&
              (params.experimental_features &
               VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP) != 0) {
            const auto first = backend.local_backends->backend_for_unit(1);
            // The two chunks share one physical request slot on each GPU.
            // B's embedding may run while A is downstream only when it uses
            // A's first-layer GPU and the layer spans never return to it.
            if (first && backend.local_backends->backend_for_unit(0) == first) {
              bool left_first = false;
              bool first_revisited = false;
              // Nonfinal prefill omits the vocabulary epilogue, so its nominal
              // output placement does not constrain these layer spans. The
              // coordinator separately protects a head that actually needs
              // logits on the first GPU before starting its successor.
              for (std::size_t unit = 2;
                   unit <= backend.model->config().layer_count; ++unit) {
                const auto effective_owner =
                    backend.local_backends->backend_for_unit_or_preceding_gpu(
                        unit);
                if (effective_owner != first) {
                  local_wavefront = true;
                  left_first = true;
                } else if (left_first) {
                  first_revisited = true;
                }
              }
              local_wavefront &= !first_revisited;
            }
          }
          backend.limits.local_prefill_wavefront = local_wavefront;
          if (local_wavefront) {
            // A deeper wavefront needs a forward-only sequence of paged-KV
            // GPU stages. The existing two-chunk route also supports placements
            // with recurrent or CPU stages.
            const bool recurrent = [&] {
              if constexpr (requires { backend.model->config().gated_delta; })
                return bool(backend.model->config().gated_delta);
              return false;
            }();
            if (!recurrent) {
              std::vector<const vulformer::TransformerVulkanBackend *> stages;
              for (std::size_t unit = 1; unit <= backend.model->config().layer_count; ++unit) {
                const auto *stage = backend.local_backends->backend_for_unit(unit).get();
                if (!stage || (!stages.empty() && stages.back() != stage &&
                               std::ranges::find(stages, stage) != stages.end())) {
                  stages.clear();
                  break;
                }
                if (stages.empty() || stages.back() != stage)
                  stages.push_back(stage);
              }
              backend.limits.prefill_wavefront_depth = std::max(std::size_t{2}, stages.size());
            }
            const auto live_chunks =
                vulformer::checked_mul(active, backend.limits.prefill_wavefront_depth);
            backend.limits.max_m17_admitted_groups =
                std::max(backend.limits.max_m17_admitted_groups, live_chunks);
            backend.limits.max_m17_completions =
                std::max(backend.limits.max_m17_completions, live_chunks);
            backend.limits.max_m17_producers =
                std::max(backend.limits.max_m17_producers, live_chunks);
          }
        }
        if constexpr (requires { backend.limits.split_parameters; }) {
          backend.limits.kv_command_capacity_granularity_pages =
              params.kv_command_capacity_granularity_pages;
          backend.limits.kv_fixed_cpu_layer_begin =
              params.kv_fixed_cpu_layer_begin;
          backend.limits.kv_fixed_cpu_layer_end =
              params.kv_fixed_cpu_layer_end
                  ? params.kv_fixed_cpu_layer_end
                  : params.kv_fixed_cpu_layer_prefix;
          auto &target = backend.limits.split_parameters;
          const auto &source = params.split_kv_experiment;
          target.forced_partitions = source.selection == 0 ? -1
                                     : source.selection == 1
                                         ? 0
                                         : static_cast<int>(source.selection);
          if (source.minimum_visible_tokens)
            target.minimum_visible_tokens = source.minimum_visible_tokens;
          if (source.tokens_per_partition)
            target.tokens_per_partition = source.tokens_per_partition;
          if (source.maximum_partitions)
            target.maximum_partitions = source.maximum_partitions;
          if (source.maximum_base_workgroups)
            target.maximum_base_workgroups = source.maximum_base_workgroups;
        }
        if constexpr (requires { backend.vulkan_backend; backend.local_backends; }) {
          // Every device backend in the group has completed its weight upload.
          // Retain the immutable source for CPU weights and later reloads.
          const auto *gpu = backend.vulkan_backend.get();
          if (backend.local_backends && !backend.local_backends->entries().empty())
            gpu = backend.local_backends->entries().front().backend.get();
          if (gpu && model.format == "gguf") {
            auto source = model.dense_gemma4_gguf;
            if (!source)
              source = gpu->profile()->packed_source();
            if (!source) {
              if constexpr (requires { backend.model->packed_source(); }) {
                source = backend.model->packed_source();
              } else if constexpr (std::is_same_v<
                                       std::decay_t<decltype(backend)>,
                                       vulformer::ProductionEngineGptOssBackendConfig>) {
                if (const auto *authority = backend.model->packed_cpu_authority())
                  source = authority->gguf_source();
              }
            }
            if (source)
              source->discard_source_resident_pages();
          }
        }
#endif
      },
      config.backend);
  return config;
}

vulformer_status_t map_load_exception() noexcept {
  try {
    throw;
  } catch (const LoadFailure &error) {
    return status(error.code(), error.what());
  } catch (const vulformer::ModelInstanceAuthorityExhausted &error) {
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED, error.what());
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "model loading ran out of memory");
  } catch (const std::ios_base::failure &error) {
    return status(VULFORMER_STATUS_IO_ERROR, error.what());
  } catch (const std::filesystem::filesystem_error &error) {
    return status(VULFORMER_STATUS_IO_ERROR, error.what());
  } catch (const std::domain_error &error) {
    return status(VULFORMER_STATUS_ARCHITECTURE_UNSUPPORTED, error.what());
  } catch (const std::invalid_argument &error) {
    return status(VULFORMER_STATUS_MODEL_INVALID, error.what());
  } catch (const std::exception &error) {
    return status(VULFORMER_STATUS_MODEL_INVALID, error.what());
  } catch (...) {
    return status(VULFORMER_STATUS_INTERNAL_ERROR,
                  "unexpected model loading failure");
  }
}

// Copy one registry selection for either mandatory service policy or a request.
// Provider-specific construction remains in the native request root, after
// model/decoder/request geometry exists; this performs only bounded data
// checks.
vulformer_status_t prepare_constraint_selection(
    const std::shared_ptr<vulformer::constraints::Registry> &registry,
    const vulformer_service_params &params,
    const vulformer_output_constraint_selection &selection_value,
    std::optional<vulformer::constraints::PreparedSelection> &prepared) {
  const auto *selection = &selection_value;
  if (!valid_versioned_input(selection, sizeof(*selection)) ||
      !selection->name.data ||
      (selection->parameters_json.size && !selection->parameters_json.data))
    return invalid("output constraint selector is malformed");
  if (!registry)
    return status(VULFORMER_STATUS_NOT_FOUND,
                  "service has no output constraint registry");
  try {
    const auto bytes = vulformer::checked::try_narrow<std::size_t>(
        params.maximum_output_constraint_parameter_bytes);
    const auto nesting = vulformer::checked::try_narrow<std::size_t>(
        params.maximum_output_constraint_parameter_nesting);
    const auto members = vulformer::checked::try_narrow<std::size_t>(
        params.maximum_output_constraint_parameter_members);
    if (!bytes || !nesting || !members)
      return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                    "output constraint parameter limits are not representable");
    const auto parameters =
        selection->parameters_json.size
            ? std::string_view(reinterpret_cast<const char *>(
                                   selection->parameters_json.data),
                               selection->parameters_json.size)
            : std::string_view{};
    prepared.emplace(registry->prepare_selection(
        std::string_view(selection->name.data, selection->name.size),
        parameters,
        vulformer::json::ReadLimits(bytes.value(), nesting.value(),
                                    members.value())));
  } catch (const vulformer::json::ReadError &error) {
    const auto code =
        error.failure() == vulformer::json::ReadFailure::NestingLimit ||
                error.failure() == vulformer::json::ReadFailure::EntryLimit ||
                error.failure() == vulformer::json::ReadFailure::ByteLimit
            ? VULFORMER_STATUS_CAPACITY_EXCEEDED
            : VULFORMER_STATUS_INVALID_ARGUMENT;
    return status(code, error.what());
  } catch (const std::out_of_range &error) {
    return status(VULFORMER_STATUS_NOT_FOUND, error.what());
  } catch (const std::length_error &error) {
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED, error.what());
  } catch (const std::invalid_argument &error) {
    return invalid(error.what());
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "output constraint selection allocation failed");
  }
  return status(VULFORMER_STATUS_OK);
}

// One bounded native CHAT copy mechanism serves service declarations and
// request history. Each caller supplies its own byte-budget policy; strict
// syntax, duplicate-key handling, UTF-8 and depth checking stay shared.
class ChatInputCopy final {
public:
  ChatInputCopy(std::size_t maximum_bytes, std::size_t maximum_nesting,
                const char *limit_name)
      : maximum_bytes_(maximum_bytes), maximum_nesting_(maximum_nesting),
        limit_name_(limit_name) {}
  std::size_t remaining_bytes() const noexcept {
    return maximum_bytes_ - copied_bytes_;
  }
  std::string text(vulformer_string_view view) {
    charge(view.size);
    auto copied = copy_view(view);
    if (!copied)
      throw Error(Failure::InvalidRequest,
                  "CHAT text must be valid UTF-8 without NUL");
    return std::move(*copied);
  }
  nlohmann::ordered_json json(vulformer_bytes_view view) {
    charge(view.size);
    if (!view.data || !view.size)
      throw Error(Failure::InvalidRequest,
                  "CHAT structured JSON is empty or has no data");
    try {
      return vulformer::json::read_ordered(
          {reinterpret_cast<const char *>(view.data), view.size}, true,
          vulformer::json::ReadLimits(maximum_bytes_, maximum_nesting_));
    } catch (const vulformer::json::ReadError &error) {
      const auto resource =
          error.failure() == vulformer::json::ReadFailure::NestingLimit ||
          error.failure() == vulformer::json::ReadFailure::ByteLimit ||
          error.failure() == vulformer::json::ReadFailure::EntryLimit;
      throw Error(resource ? Failure::ResourceLimit : Failure::InvalidRequest,
                  std::string("CHAT structured JSON: ") + error.what());
    }
  }
private:
  using Failure = vulformer::TemplarityChatFailure;
  using Error = vulformer::TemplarityChatError;
  const std::size_t maximum_bytes_, maximum_nesting_;
  const char *const limit_name_;
  std::size_t copied_bytes_ = 0;
  void charge(std::size_t bytes) {
    const auto total = vulformer::checked::try_add(copied_bytes_, bytes);
    if (!total || total.value() > maximum_bytes_)
      throw Error(Failure::ResourceLimit,
                  std::string("CHAT source bytes exceed ") + limit_name_);
    copied_bytes_ = total.value();
  }
};

// The native catalog is copied once before readiness and engine construction.
// Templates own declaration formatting; the output-language owner separately
// binds its supported schema assertions before constrained tool generation.
std::vector<vulformer::TemplarityChatTool>
prepare_chat_tools(const vulformer_service_params &params) {
  using Failure = vulformer::TemplarityChatFailure;
  using Error = vulformer::TemplarityChatError;
  if ((params.chat_tools == nullptr) != (params.chat_tool_count == 0))
    throw Error(Failure::InvalidRequest,
                "CHAT tool catalog pointer and count disagree");
  if (params.chat_tool_count && !params.maximum_message_count)
    throw Error(Failure::InvalidRequest,
                "chat_tools requires nonzero maximum_message_count");
  ChatInputCopy copied(static_cast<std::size_t>(params.maximum_chat_tool_bytes),
                       static_cast<std::size_t>(params.maximum_chat_json_nesting),
                       "maximum_chat_tool_bytes");
  if (!vulformer::checked::try_multiply(params.chat_tool_count,
                                       sizeof(vulformer_service_tool_definition)) ||
      params.chat_tool_count > copied.remaining_bytes() / 3)
    throw Error(Failure::ResourceLimit,
                "CHAT tool catalog cannot fit maximum_chat_tool_bytes");
  std::vector<vulformer::TemplarityChatTool> tools;
  tools.reserve(params.chat_tool_count);
  for (std::size_t index = 0; index < params.chat_tool_count; ++index) {
    const auto &tool = params.chat_tools[index];
    if (!valid_versioned_input(&tool, sizeof(tool)))
      throw Error(Failure::InvalidRequest,
                  "CHAT tool definition has an invalid size or version");
    auto name = copied.text(tool.name);
    auto description = copied.text(tool.description);
    auto parameters = copied.json(tool.parameters_json);
    tools.emplace_back(std::move(name), std::move(description),
                        std::move(parameters));
  }
  return tools;
}

// Copy request output choices against the immutable service catalog. This
// bridge owns C layout/byte policy; catalog and language semantics stay shared.
vulformer::ChatToolOutputPolicy prepare_tool_output_policy(
    const vulformer_tool_output_options &input, const vulformer_service_params &params,
    bool reasoning) {
  if (!valid_versioned_input(&input, sizeof(input)))
    throw std::invalid_argument("tool_output has an invalid structure size or version");
  if (input.choice < VULFORMER_TOOL_CHOICE_NONE || input.choice > VULFORMER_TOOL_CHOICE_NAMED ||
      input.has_enabled_tools > 1 ||
      (!input.has_enabled_tools && (input.enabled_tools || input.enabled_tool_count)) ||
      ((input.enabled_tools == nullptr) != (input.enabled_tool_count == 0)))
    throw std::invalid_argument("tool_output choice or enabled-name subset is malformed");
  ChatInputCopy budget(params.maximum_output_constraint_parameter_bytes,
      params.maximum_chat_json_nesting, "maximum_output_constraint_parameter_bytes");
  auto named = budget.text(input.named_tool);
  std::optional<std::vector<std::string>> enabled;
  if (input.has_enabled_tools) {
    // Every supplied name costs at least one byte, bounded before traversal.
    if (input.enabled_tool_count > params.maximum_output_constraint_parameter_bytes)
      throw vulformer::TemplarityChatError(vulformer::TemplarityChatFailure::ResourceLimit,
                                           "tool_output enabled-name count exceeds its byte budget");
    enabled.emplace();
    enabled->reserve(input.enabled_tool_count);
    for (std::size_t i = 0; i < input.enabled_tool_count; ++i) {
      auto name = budget.text(input.enabled_tools[i]);
      if (name.empty()) throw std::invalid_argument("enabled tool name is empty");
      enabled->push_back(std::move(name));
    }
  }
  if (!input.maximum_calls || input.maximum_calls > 65535)
    throw std::invalid_argument("tool_output maximum_calls must be between 1 and 65535");
  return {static_cast<vulformer::ChatToolChoice>(input.choice), std::move(named),
           std::move(enabled), input.maximum_calls, reasoning};
}

// Copy public CHAT data before rendering/admission. Metadata and JSON syntax
// share one input budget; the renderer owner correlates IDs, while this bridge
// checks C shape/role policy and delegates JSON/UTF8 mechanics.
std::vector<vulformer::TemplarityChatMessage> prepare_chat_messages(
    const vulformer_service_params &params,
    const vulformer_generation_request &input,
    const vulformer_service_chat_message_details *details,
    std::size_t detail_count, std::span<const vulformer_chat_image> images = {},
    std::size_t image_payload_bytes = 0) {
  using Failure = vulformer::TemplarityChatFailure;
  using Error = vulformer::TemplarityChatError;
  using Message = vulformer::TemplarityChatMessage;
  if (input.message_count > params.maximum_message_count)
    throw Error(Failure::ResourceLimit,
                "CHAT message count exceeds the service limit");
  if ((details == nullptr) != (detail_count == 0) ||
      (details && detail_count != input.message_count))
    throw Error(Failure::InvalidRequest,
                "CHAT message details must match the message array");
  ChatInputCopy copied(
      static_cast<std::size_t>(params.maximum_input_bytes) - image_payload_bytes,
      static_cast<std::size_t>(params.maximum_chat_json_nesting),
      "maximum_input_bytes");
  std::vector<Message> messages;
  messages.reserve(input.message_count);
  auto next_image = images.begin();
  for (std::size_t index = 0; index < input.message_count; ++index) {
    const auto &message = input.messages[index];
    if (!valid_versioned_input(&message, kChatMessagePrefix))
      throw Error(Failure::InvalidRequest,
                  "CHAT message has an invalid structure size or version");
    auto role = copied.text(message.role);
    auto content = copied.text(message.content);
    if (!images.empty() && content.find(kGemma4ImagePlaceholder) != std::string::npos)
      throw Error(Failure::InvalidRequest,
                  "CHAT text contains a reserved image placeholder");
    if (role.empty())
      throw Error(Failure::InvalidRequest, "CHAT message role is empty");
    if (!Message::supports_role(role))
      throw Error(Failure::Unsupported,
                  "CHAT message role is unsupported");
    const auto *extra = details ? &details[index] : nullptr;
    if (extra && !valid_versioned_input(extra, sizeof(*extra)))
      throw Error(Failure::InvalidRequest,
                  "CHAT message details have an invalid size or version");
    const bool reasoning = extra && (extra->reasoning_content.data ||
                                     extra->reasoning_content.size);
    const bool calls = extra && (extra->tool_calls || extra->tool_call_count);
    const bool result_id = extra && (extra->tool_call_id.data ||
                                     extra->tool_call_id.size);
    const bool response = extra && (extra->response_json.data ||
                                    extra->response_json.size);
    if ((role != "assistant" && (reasoning || calls)) ||
        (role != "tool" && (result_id || response)))
      throw Error(Failure::InvalidRequest,
                  "CHAT tool/reasoning fields do not match the message role");
    if (role == "tool") {
      if (!result_id || (response && !content.empty()))
        throw Error(Failure::InvalidRequest,
                    "CHAT tool result needs a call ID and one response value");
      auto id = copied.text(extra->tool_call_id);
      auto value = response ? copied.json(extra->response_json)
                            : nlohmann::ordered_json(std::move(content));
      messages.push_back(Message::tool_result(std::move(id), std::move(value)));
      continue;
    }
    if (!reasoning && !calls) {
      if (next_image != images.end() && next_image->message_index == index) {
        if (role != "user")
          throw Error(Failure::InvalidRequest,
                      "CHAT images must belong to user messages");
        std::vector<std::size_t> offsets;
        do {
          offsets.push_back(next_image++->text_byte_offset);
        } while (next_image != images.end() &&
                 next_image->message_index == index);
        messages.push_back(Message::user_with_images(
            std::move(content), std::move(offsets)));
      } else {
        messages.emplace_back(std::move(role), std::move(content));
      }
      continue;
    }
    std::optional<std::string> reasoning_content;
    if (reasoning)
      reasoning_content = copied.text(extra->reasoning_content);
    if ((extra->tool_calls == nullptr) != (extra->tool_call_count == 0))
      throw Error(Failure::InvalidRequest,
                  "CHAT tool call pointer and count disagree");
    // Each valid call needs at least one ID and name byte. This preflight
    // bounds metadata allocation before reading or reserving a hostile count.
    if (!vulformer::checked::try_multiply(
            extra->tool_call_count, sizeof(vulformer_service_tool_call)) ||
        extra->tool_call_count > copied.remaining_bytes() / 2)
      throw Error(Failure::ResourceLimit,
                  "CHAT tool call count cannot fit the input byte limit");
    std::vector<vulformer::TemplarityToolCall> copied_calls;
    copied_calls.reserve(extra->tool_call_count);
    for (std::size_t call_index = 0; call_index < extra->tool_call_count;
         ++call_index) {
      const auto &call = extra->tool_calls[call_index];
      if (!valid_versioned_input(&call, sizeof(call)))
        throw Error(Failure::InvalidRequest,
                    "CHAT tool call has an invalid size or version");
      auto id = copied.text(call.id);
      auto name = copied.text(call.name);
      auto arguments = copied.json(call.arguments_json);
      copied_calls.emplace_back(std::move(id), std::move(name),
                                std::move(arguments));
    }
    messages.push_back(Message::assistant(std::move(content),
                                         std::move(copied_calls),
                                         std::move(reasoning_content)));
  }
  if (next_image != images.end())
    throw Error(Failure::InvalidRequest,
                "CHAT images must belong to existing user messages");
  return messages;
}

void prepare_gemma4_chat_image_prompt(
    const ServiceState &service, std::span<const int> encoded,
    std::span<const vulformer_chat_image> images,
    std::vector<std::int64_t> &prompt,
    std::vector<vulformer::DenseTransformerImageEmbedding> &embeddings) {
  const auto &model = *service.model->chat_image_model;
  if (static_cast<std::size_t>(std::count(encoded.begin(), encoded.end(),
                                         model.placeholder)) != images.size())
    throw std::invalid_argument(
        "CHAT template must emit one image placeholder per supplied image");
  const auto image_rows = std::min<std::uint64_t>(
      {service.params.physical_batch_token_limit,
       service.params.maximum_prompt_tokens,
       model.embedded_soft_tokens
           ? model.embedded_soft_tokens
           : static_cast<std::size_t>(
                 vulformer::kGemma4UnifiedDefaultImageTokens)});
  if (!image_rows)
    throw std::invalid_argument("CHAT image prefill has no physical rows");
  const auto maximum = service.params.maximum_prompt_tokens;
  if (encoded.size() > maximum || images.size() > (maximum - encoded.size()) / 2)
    throw std::invalid_argument("CHAT image delimiters exceed the prompt limit");

  embeddings.reserve(images.size());
  auto next_image = images.begin();
  std::size_t remaining_image_rows =
      static_cast<std::size_t>(maximum - encoded.size() - 2 * images.size());
  for (const int token : encoded) {
    if (token != model.placeholder) {
      prompt.push_back(token);
      continue;
    }
    const auto &image = *next_image++;
    std::size_t rows = 0;
    vulformer::TensorHandle projected;
    const auto image_bytes = std::span(image.rgb.data, image.rgb.size);
    if (service.embedded_vision) {
      const auto &projector = *service.embedded_vision;
      const auto prepared = vulformer::prepare_gemma4_vision_rgb(
          projector.geometry, image_bytes, image.height, image.width,
          image_rows);
      const auto pool = projector.geometry.pool_edge;
      rows = vulformer::checked_mul(prepared.grid_height / pool,
                                    prepared.grid_width / pool);
      if (rows - 1 > remaining_image_rows)
        throw std::invalid_argument("CHAT image rows exceed the prompt limit");
      projected = vulformer::project_gemma4_vision_patches_cpu(
          projector, prepared.patches, prepared.grid_height,
          prepared.grid_width);
    } else {
      const auto pixels = vulformer::prepare_gemma4_unified_rgb(
          model.projector->geometry, image_bytes, image.height, image.width,
          static_cast<std::int64_t>(image_rows));
      rows = static_cast<std::size_t>(
          model.projector->geometry.validate_pixels(pixels));
      if (rows - 1 > remaining_image_rows)
        throw std::invalid_argument("CHAT image rows exceed the prompt limit");
      projected =
          vulformer::project_gemma4_unified_image_cpu(*model.projector, pixels);
    }
    remaining_image_rows -= rows - 1;
    prompt.push_back(model.begin);
    embeddings.push_back({prompt.size(), std::move(projected)});
    prompt.insert(prompt.end(), rows, model.placeholder);
    prompt.push_back(model.end);
  }
}


// Prepared registry metadata has no public lifetime until the canonical
// backend accepts the whole submission. Single generation uses one stack cell;
// explicit task batches use a bounded vector of these same publication cells.
struct PreparedNativeRequest {
  std::shared_ptr<RequestState> state;
  std::vector<std::int64_t> prompt;
  vulformer_request *handle = nullptr;
  std::map<std::uint64_t, std::shared_ptr<RequestState>>::node_type
      service_node;
  RequestRegistry::node_type public_node;

  vulformer::ProductionEngineProgressObserver observer() const noexcept {
    return {
        state.get(), native_bind_identity,
        (state->streaming || state->exact_decoder || state->output_constraint())
            ? native_publish_token
            : nullptr,
        native_publish_terminal, true};
  }
};

vulformer_status_t prepare_native_publication(PreparedNativeRequest &prepared) {
  const auto &state = prepared.state;
  prepared.handle =
      acquire_opaque_handle<vulformer_request>(next_request_handle);
  const auto request_handle = prepared.handle;
  state->result_handle =
      acquire_opaque_handle<vulformer_result>(next_result_handle);
  if (!request_handle || !state->result_handle)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "opaque request/result handle identity is exhausted");
  std::map<std::uint64_t, std::shared_ptr<RequestState>>
      prepared_service_entry;
  prepared_service_entry.emplace(0, state);
  prepared.service_node = prepared_service_entry.extract(0);
  RequestRegistry prepared_public_entry;
  prepared_public_entry.emplace(request_handle, state);
  prepared.public_node = prepared_public_entry.extract(request_handle);
  ResultRegistry prepared_result_entry;
  prepared_result_entry.emplace(state->result_handle, state->prepared_result);
  state->prepared_result_node =
      prepared_result_entry.extract(state->result_handle);

  return status(VULFORMER_STATUS_OK);
}

// O(log R) metadata publication, plus explicitly enabled prefill trace I/O.
// All node/text storage was prepared before admission; no GPU or callback wait.
void publish_native_request(
    PreparedNativeRequest &prepared,
    vulformer::ProductionEngineRequestHandle handle) noexcept {
  const auto &state = prepared.state;
  const auto &owner = state->service;
  state->engine_handle = std::move(handle);
  {
    std::lock_guard state_lock(state->mutex);
    if (state->identity != state->engine_handle.request_identity())
      vulformer::process_fatal_invariant("native model service");
  }
  std::array<char, kNativeRequestIdentityDigits> identity_bytes{};
  const auto [identity_end, identity_error] = std::to_chars(
      identity_bytes.data(), identity_bytes.data() + identity_bytes.size(),
      state->identity);
  if (identity_error != std::errc())
    vulformer::process_fatal_invariant("native model service");
  state->request_id.assign(identity_bytes.data(), identity_end);
  if (state->prefill_trace) {
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
    vulformer::emit_diagnostic_printf(
        "PREF stage=admission steady_ns=%lld client=%s native=%llu "
                 "full_prompt_tokens=%zu\n",
                 static_cast<long long>(now), state->client_request_id.c_str(),
                 static_cast<unsigned long long>(state->identity),
                 prepared.prompt.size());
  }
  state->prepared_result->request_id.assign(identity_bytes.data(),
                                            identity_end);
  state->prompt_tokens = std::move(prepared.prompt);
  prepared.service_node.key() = state->identity;
  if (!owner->requests.insert(std::move(prepared.service_node)).inserted)
    vulformer::process_fatal_invariant("native model service");
  {
    std::lock_guard handles_lock(handle_mutex);
    if (!requests.insert(std::move(prepared.public_node)).inserted)
      vulformer::process_fatal_invariant("native model service");
  }
}

// One admission/Close claim covers this operation. Registry publication uses
// O(C log R) metadata work; engine admission and observers run outside this
// service mutex, and every allocation precedes accepted backend publication.
template <class Submit>
vulformer_status_t
admit_native_requests(std::span<PreparedNativeRequest> prepared,
                      vulformer_request **out_requests, Submit &&submit) {
  if (prepared.empty())
    vulformer::process_fatal_invariant("empty native publication batch");
  const auto &owner = prepared.front().state->service;
  for (auto &request : prepared) {
    if (request.state->service != owner)
      vulformer::process_fatal_invariant("native batch service identity");
    if (auto ready = prepare_native_publication(request); ready.code)
      return ready;
  }
  std::optional<ServiceAdmissionClaim> admission_claim;
  std::unique_lock service_lock(owner->mutex);
  if (owner->admission_closed || owner->closed)
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "service admission is closed");
  admission_claim.emplace(owner);
  service_lock.unlock();
  auto submission = submit(prepared);
  service_lock.lock();
  if (submission.status == vulformer::ProductionEngineSubmitStatus::ExecutionSlotsExhausted)
    return status(VULFORMER_STATUS_EXECUTION_SLOTS_EXHAUSTED, submission.diagnostic);
  if (submission.status == vulformer::ProductionEngineSubmitStatus::WouldBlock)
    return status(VULFORMER_STATUS_WOULD_BLOCK,
                  submission.diagnostic.empty()
                      ? "service admission capacity is temporarily exhausted"
                      : submission.diagnostic);
  if (submission.status ==
      vulformer::ProductionEngineSubmitStatus::CapacityExceeded)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  submission.diagnostic.empty()
                      ? "request exceeds fixed production runtime capacity"
                      : submission.diagnostic);
  if (submission.status == vulformer::ProductionEngineSubmitStatus::Closing)
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "service admission is closed");
  if (submission.status != vulformer::ProductionEngineSubmitStatus::Accepted)
    return invalid(submission.diagnostic.empty() ? "request is invalid"
                                                 : submission.diagnostic);

  const auto handle_count = [&] {
    if constexpr (requires { submission.handles; })
      return submission.handles.size();
    else
      return std::size_t{1};
  }();
  if (handle_count != prepared.size())
    vulformer::process_fatal_invariant("native batch handle count");
  for (std::size_t index = 0; index < prepared.size(); ++index) {
    auto handle = [&] {
      if constexpr (requires { submission.handles; })
        return std::move(submission.handles[index]);
      else
        return std::move(submission.handle);
    }();
    publish_native_request(prepared[index], std::move(handle));
    out_requests[index] = prepared[index].handle;
  }
  return status(VULFORMER_STATUS_OK);
}

template <class Submit>
vulformer_status_t
admit_native_request(const std::shared_ptr<RequestState> &state,
                     std::vector<std::int64_t> prompt,
                     vulformer_request **out_request, Submit &&submit) {
  PreparedNativeRequest prepared{state, std::move(prompt)};
  return admit_native_requests(std::span(&prepared, 1), out_request,
                               [&](std::span<PreparedNativeRequest> requests) {
                                 return submit(requests.front().prompt,
                                               requests.front().observer());
                               });
}

vulformer_status_t
prepare_embedding_input(const std::shared_ptr<ServiceState> &owner,
                        const vulformer_embedding_request *input,
                        PreparedNativeRequest &prepared) {
  if (!valid_versioned_input(input, sizeof(vulformer_embedding_request)))
    return invalid(
        "embedding request has an invalid structure size or version");
  if (input->normalize > 1)
    return invalid("embedding normalize must be 0 or 1");
  const bool text = input->input_kind == VULFORMER_TASK_INPUT_TEXT;
  if ((!text && input->input_kind != VULFORMER_TASK_INPUT_TOKENS) ||
      (text ? (!input->prompt.data || !input->prompt.size || input->tokens ||
               input->token_count)
            : (input->prompt.data || input->prompt.size || !input->tokens ||
               !input->token_count)))
    return invalid(
        "embedding requires exactly one nonempty text or token input");
  if (input->client_request_id.size >
      owner->params.maximum_client_request_id_bytes)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "embedding client request ID exceeds the service limit");
  const auto client_id = copy_view(input->client_request_id);
  if (!client_id)
    return invalid(
        "embedding client request ID must be valid UTF-8 without NUL");
  const auto width = std::visit(
      [](const auto &package) { return package->config().hidden_width; },
      owner->model->package);
  const auto dimensions = input->dimensions ? input->dimensions : width;
  if (!dimensions || dimensions > width)
    return invalid("embedding dimensions must be between 1 and the model "
                   "hidden width, or 0 for full width");
  std::vector<std::int64_t> prompt;
  if (text) {
    if (input->prompt.size > owner->params.maximum_input_bytes)
      return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                    "embedding text exceeds the service input limit");
    const auto copied = copy_view(input->prompt);
    if (!copied)
      return invalid("embedding prompt must be valid UTF-8 without NUL");
    std::vector<int> encoded;
    {
      // O(input bytes) tokenizer work; this lock protects the loaded tokenizer.
      std::lock_guard lock(owner->tokenizer_mutex);
      encoded = owner->model->tokenizer->encode(*copied, true, true);
    }
    prompt.assign(encoded.begin(), encoded.end());
  } else {
    if (input->token_count > owner->params.maximum_prompt_tokens)
      return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                    "embedding token input exceeds the service limit");
    prompt.assign(input->tokens, input->tokens + input->token_count);
  }
  if (prompt.empty())
    return invalid("embedding canonical prompt is empty");
  if (prompt.size() > owner->params.maximum_prompt_tokens ||
      prompt.size() > owner->model->context_limit)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "embedding input exceeds the service or model context");
  if (std::any_of(prompt.begin(), prompt.end(), [&](std::int64_t token) {
        return token < 0 ||
               static_cast<std::uint64_t>(token) >=
                   owner->model->tokenizer_vocabulary_size ||
               (owner->model->exact_tokenizer &&
                !owner->model->tokenizer->contains_exact_token(
                    static_cast<int>(token)));
      }))
    return invalid("embedding token is outside the validated vocabulary");
  auto state = std::make_shared<RequestState>();
  state->service = owner;
  state->task_kind = VULFORMER_TASK_EMBEDDING;
  state->client_request_id = *client_id;
  state->model_id = owner->model->model_id;
  state->request_id.reserve(kNativeRequestIdentityDigits);
  state->normalize_embedding = input->normalize != 0;
  state->prepared_result = std::make_shared<ResultState>();
  state->prepared_result->task_kind = VULFORMER_TASK_EMBEDDING;
  state->prepared_result->model_id = state->model_id;
  state->prepared_result->service = owner;
  state->prepared_result->request_id.reserve(kNativeRequestIdentityDigits);
  state->prepared_result->embedding.resize(
      static_cast<std::size_t>(dimensions));
  prepared.state = std::move(state);
  prepared.prompt = std::move(prompt);
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t
prepare_reranking_input(const std::shared_ptr<ServiceState> &owner,
                        const vulformer_reranking_request *input,
                        PreparedNativeRequest &prepared) {
  if (!valid_versioned_input(input, sizeof(*input)))
    return invalid(
        "reranking request has an invalid structure size or version");
  if (input->truncation != VULFORMER_RERANKING_REJECT &&
      input->truncation != VULFORMER_RERANKING_TRUNCATE_TAIL)
    return invalid("reranking truncation must be reject or tail");
  auto bytes =
      vulformer::checked::try_add(input->query.size, input->document.size);
  if (bytes)
    bytes = vulformer::checked::try_add(bytes.value(), input->instruction.size);
  if (!bytes || bytes.value() > owner->params.maximum_input_bytes ||
      input->client_request_id.size >
          owner->params.maximum_client_request_id_bytes)
    return status(
        VULFORMER_STATUS_CAPACITY_EXCEEDED,
        "reranking text or client ID exceeds the service input limit");
  const auto query = copy_view(input->query),
             document = copy_view(input->document),
             instruction = copy_view(input->instruction),
             client_id = copy_view(input->client_request_id);
  if (!query || !document || !instruction || !client_id)
    return invalid(
        "reranking requires valid UTF-8 query, document, instruction "
        "and client ID without NUL");
  vulformer::Qwen3RelevanceProfile::Input encoded;
  {
    // O(input bytes) tokenization; no execution/admission lock is held.
    std::lock_guard lock(owner->tokenizer_mutex);
    encoded = owner->model->relevance_profile->prepare_input(
        *owner->model->tokenizer, *instruction, *query, *document,
        static_cast<std::size_t>(std::min(owner->params.maximum_prompt_tokens,
                                          owner->model->context_limit)),
        input->truncation == VULFORMER_RERANKING_TRUNCATE_TAIL);
  }
  auto state = std::make_shared<RequestState>();
  state->service = owner;
  state->task_kind = VULFORMER_TASK_RERANKING;
  state->client_request_id = *client_id;
  state->model_id = owner->model->model_id;
  state->request_id.reserve(kNativeRequestIdentityDigits);
  state->relevance_hidden.resize(
      owner->model->relevance_profile->hidden_width());
  state->prepared_result = std::make_shared<ResultState>();
  auto &result = *state->prepared_result;
  result.task_kind = VULFORMER_TASK_RERANKING;
  result.model_id = state->model_id;
  result.service = owner;
  result.request_id.reserve(kNativeRequestIdentityDigits);
  result.reranking.struct_size = sizeof(result.reranking);
  result.reranking.api_version = VULFORMER_API_VERSION;
  result.reranking.document_index = input->document_index;
  result.reranking.truncated_tokens = encoded.truncated_tokens;
  prepared.state = std::move(state);
  prepared.prompt = std::move(encoded.tokens);
  return status(VULFORMER_STATUS_OK);
}

// Typed numerical tasks share transactional list admission and publication.
// All parsing, result/scratch storage and observer vectors precede acceptance;
// every accepted item remains an independent ordinary native request.
template <class Input, class Prepare>
vulformer_status_t
submit_numerical_batch(vulformer_service *service, vulformer_task_kind kind,
                       const Input *inputs, std::size_t count,
                       vulformer_request **out_requests, Prepare prepare) {
  if (!inputs || !out_requests || !count)
    return invalid(
        "numerical task batch requires nonempty input and output arrays");
  const auto owner = find_service(service);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "service handle is invalid");
  if (owner->task_kind != kind)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "service uses a different native task profile");
  if (count > owner->params.active_request_capacity)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "numerical task batch exceeds active request capacity");
  std::fill_n(out_requests, count, nullptr);
  try {
    std::vector<PreparedNativeRequest> prepared(count);
    for (std::size_t index = 0; index < count; ++index)
      if (auto ready = prepare(owner, &inputs[index], prepared[index]);
          ready.code)
        return ready;
    return admit_native_requests(
        prepared, out_requests, [&](std::span<PreparedNativeRequest> requests) {
          std::vector<vulformer::ProductionEngineForwardInput> batch;
          batch.reserve(requests.size());
          for (const auto &request : requests)
            batch.push_back({request.prompt, request.observer()});
          return owner->engine->submit_and_start_forward_batch(
              std::move(batch));
        });
  } catch (const std::length_error &error) {
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED, error.what());
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "numerical task preparation ran out of memory");
  } catch (const std::invalid_argument &error) {
    return invalid(error.what());
  } catch (...) {
    vulformer::process_fatal_invariant(
        "native numerical task batch submission");
  }
}

} // namespace

namespace vulformer {

std::uint64_t native_model_probe(const std::filesystem::path &path,
                                 const gguf::Document *header) {
  try {
    return detect_model(path, header).layer_count;
  } catch (const LoadFailure &failure) {
    // Give the catalog the native support decision without requiring it
    // to parse diagnostics or maintain its own architecture allowlist.
    switch (failure.code()) {
    case VULFORMER_STATUS_ARCHITECTURE_UNSUPPORTED:
    case VULFORMER_STATUS_FORMAT_VERSION_UNSUPPORTED:
    case VULFORMER_STATUS_FORMAT_UNRECOGNIZED:
    case VULFORMER_STATUS_TOKENIZER_UNSUPPORTED:
    case VULFORMER_STATUS_WEIGHT_TYPE_UNSUPPORTED:
    case VULFORMER_STATUS_UNSUPPORTED:
      throw UnsupportedModelSource(failure.what());
    default:
      throw;
    }
  }
}

std::set<std::filesystem::path>
native_model_index_shards(const std::filesystem::path &directory) {
  return indexed_weight_shards(directory);
}

// Bind the effective renderer contract to the complete verified artifacts.
// In particular an embedded GGUF tokenizer may have no standalone identity.
// Its live CHAT key then contains the instance nonce, invalid across reloads.
std::string native_model_conversation_semantics(
    const ::vulformer_model *model, std::string_view package_identity) {
  const auto owner = find_model(model);
  if (!owner || package_identity.empty())
    throw std::invalid_argument("invalid conversation identity inputs");
  if (!owner->chat_facts)
    return {};
  auto facts = *owner->chat_facts;
  facts.tokenizer_identity = "urn:templarity:tokenizer:sha256:" +
                             std::string(package_identity);
  return templarity_chat_semantic_identity(facts);
}

ServiceCapacityPlan
native_model_service_plan_capacity(const ::vulformer_model *model,
                                   std::uint64_t requested_physical_rows,
                                   std::uint64_t maximum_prompt_tokens,
                                   std::uint64_t concurrent_request_capacity) {
  auto owner = find_model(model);
  if (!owner)
    throw std::invalid_argument("model capacity planning handle is invalid");
  return plan_service_capacity(
      service_capacity_structure(
          *owner, static_cast<std::size_t>(maximum_prompt_tokens),
          static_cast<std::size_t>(requested_physical_rows)),
      requested_physical_rows, maximum_prompt_tokens,
      concurrent_request_capacity);
}

NativeGptOssPackedModelSnapshot
native_model_service_test_gpt_oss_packed_model(const ::vulformer_model *model) {
  auto owner = find_model(model);
  if (!owner || owner->kind != ProductionEngineModelKind::GptOss)
    throw std::invalid_argument("GPT-OSS model test handle is invalid");
  const auto package =
      std::get<std::shared_ptr<const GptOssModelPackage>>(owner->package);
  const auto *authority = package->packed_cpu_authority();
  if (!authority)
    return {};
  const auto &config = package->config();
  auto pages = std::make_shared<CpuLayeredKvPageManager>(
      static_cast<int>(config.layer_count), 2, 7,
      static_cast<int>(config.kv_head_count * config.head_dimension));
  auto paged = std::make_shared<RequestPagedKvState>(
      pages, RequestPagedKvConfig{{88001},
                                  static_cast<int>(config.layer_count),
                                  7,
                                  static_cast<int>(config.kv_head_count),
                                  static_cast<int>(config.head_dimension),
                                  static_cast<int>(config.head_dimension),
                                  KvPageResidencyTier::Cpu,
                                  KvPageBackingKind::CpuRam,
                                  {}});
  auto tensors = make_gpt_oss_complete_request_tensors(config, 1, 0);
  const auto requirements =
      plan_gpt_oss_m17_complete_model(config, *paged, tensors, 1);
  const auto &first = authority->layer(0);
  const auto &last = authority->layer(config.layer_count - 1);
  return {authority->official_authority(),
          config.layer_count,
          config.expert_count,
          authority->derived_placements().size(),
          authority->package()->expert_weights().size(),
          authority->derived_bytes(),
          requirements.scheduler_unit_capacity,
          requirements.routed_selection_capacity,
          requirements.physical_packed_row_capacity,
          requirements.terminal_logit_float_capacity,
          first.mlp1.front().is_valid() && first.mlp2.back().is_valid() &&
              last.mlp1.front().is_valid() && last.mlp2.back().is_valid()};
}

void native_model_service_test_begin_trace() {
  std::lock_guard lock(test_trace_mutex);
  test_trace.reset();
  test_trace_enabled = true;
}

std::optional<NativeModelServiceTestTrace>
native_model_service_test_take_trace() {
  std::lock_guard lock(test_trace_mutex);
  test_trace_enabled = false;
  return std::exchange(test_trace, std::nullopt);
}

ProductionEngineSnapshot
native_model_service_test_snapshot(const ::vulformer_service *service) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  return owner->engine->snapshot();
}

ProductionEngineAppliedLimits
native_model_service_test_effective_limits(const ::vulformer_service *service) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  return owner->engine->snapshot().applied_limits;
}

vulformer_activation_storage
native_model_service_test_effective_activation_storage(
    const ::vulformer_service *service) {
  const auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("service handle is invalid");
  return std::visit(
      [](const auto &package) {
        using Package = std::remove_cv_t<
            typename std::decay_t<decltype(package)>::element_type>;
        const auto mode = [&] {
          if constexpr (std::is_same_v<Package, LlamaDenseModelPackage> ||
                        std::is_same_v<Package, SmolLM3ModelPackage>)
            return package->execution_model()->activation_storage();
          else
            return package->activation_storage();
        }();
        switch (mode) {
        case ActivationStorageMode::Float32:
          return VULFORMER_ACTIVATION_STORAGE_FLOAT32;
        case ActivationStorageMode::Float16:
          return VULFORMER_ACTIVATION_STORAGE_FLOAT16;
        case ActivationStorageMode::BFloat16:
          return VULFORMER_ACTIVATION_STORAGE_BFLOAT16;
        }
        vulformer::process_fatal_invariant("native model service");
      },
      owner->model->package);
}

std::size_t native_model_service_test_planned_vulkan_device_requirement_bytes(
    const ::vulformer_service *service) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  if (owner->planned_vulkan_device_requirement_bytes)
    return owner->planned_vulkan_device_requirement_bytes;
#ifdef VULFORMER_ENABLE_VULKAN
  const auto &model = *owner->model;
  const auto device_index =
      vulkan_device_index(model.devices.at(model.selected_device_index).id);
  if (!device_index)
    return 0;
  std::shared_ptr<const TransformerVulkanExecutionProfile> profile;
  if (const auto *package =
          std::get_if<std::shared_ptr<const RoutedGgufModelPackage>>(
              &model.package)) {
    profile = adapt_routed_gguf_for_common_vulkan(*package);
  } else if (model.kind == ProductionEngineModelKind::DenseLlama ||
             model.kind == ProductionEngineModelKind::SmolLM3) {
    if (model.kind == ProductionEngineModelKind::SmolLM3)
      profile = adapt_smollm3_for_common_vulkan(
          std::get<std::shared_ptr<const SmolLM3ModelPackage>>(model.package));
    else
      profile = adapt_llama_dense_for_common_vulkan(
          std::get<std::shared_ptr<const LlamaDenseModelPackage>>(
              model.package));
  } else if (model.kind == ProductionEngineModelKind::GptOss) {
    profile = adapt_gpt_oss_for_common_vulkan(
        std::get<std::shared_ptr<const GptOssModelPackage>>(model.package));
  } else {
    return 0;
  }
  const auto prompt = static_cast<std::size_t>(std::min<std::uint64_t>(
      owner->params.maximum_prompt_tokens, model.context_limit));
  const auto batch_tokens =
      static_cast<std::size_t>(owner->params.physical_batch_token_limit);
  const auto batch_members =
      static_cast<std::size_t>(owner->params.physical_batch_member_limit);
  const auto active =
      static_cast<std::size_t>(owner->params.active_request_capacity);
  const auto prefill = std::min(
      {prompt, batch_tokens,
       profile->has_packed_weights() && !profile->packed_expert_authority()
           ? std::size_t{32}
           : batch_tokens});
  const auto member_row_capacity =
      checked::try_multiply(batch_members, prefill);
  if (!member_row_capacity)
    throw std::overflow_error("Vulkan physical batch row capacity overflows");
  const auto planned = plan_transformer_vulkan_backend(
      *profile, active, prefill, batch_members,
      std::min(batch_tokens, member_row_capacity.value()), 1, 1, 0, false,
      nullptr, nullptr, 16, 1, false, true, UINT32_MAX,
      128ULL * 1024ULL * 1024ULL,
      owner->params.kv_command_capacity_granularity_pages);
  const auto runtime = transformer_service_vulkan_runtime(*device_index);
  return (runtime
              ? transformer_vulkan_device_memory_requirement(planned, *runtime)
              : transformer_vulkan_device_memory_requirement(planned))
      .required_bytes;
#else
  static_cast<void>(owner);
  return 0;
#endif
}

NativeSelectedServiceDeviceSnapshot
native_model_service_test_selected_device(const ::vulformer_service *service) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  const auto &selected =
      owner->model->devices.at(owner->model->selected_device_index);
  const auto &inventory = *discovered_device_authorities().inventory;
  inventory.require(owner->selected_device_handle, selected.id);
  NativeSelectedServiceDeviceSnapshot result;
  result.id = selected.id;
  result.inventory_generation = owner->selected_device_handle.generation;
  result.inventory_index = owner->selected_device_handle.index;
  return result;
}

#ifdef VULFORMER_ENABLE_VULKAN
void native_model_service_test_set_physical_after_import_hook(
    const ::vulformer_service *service, void *context,
    void (*hook)(void *, const TransformerVulkanBackend *, std::size_t,
                 int) noexcept) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  owner->engine->test_only_set_physical_after_import_hook(context, hook);
}

NativeSelectedCpuDenseAttentionTransferSnapshot
native_model_service_test_selected_cpu_dense_attention_transfers(
    const ::vulformer_service *service) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  std::shared_ptr<TransformerVulkanBackend> backend;
  {
    std::lock_guard lock(owner->mutex);
    backend = owner->selected_weight_backend.lock();
  }
  if (!backend)
    throw std::invalid_argument("selected Vulkan backend is absent");
  const auto snapshot = backend->snapshot();
  return {snapshot.selected_cpu_dense_attention_h2d_operations,
          snapshot.selected_cpu_dense_attention_h2d_bytes,
          snapshot.selected_cpu_dense_attention_d2h_operations,
          snapshot.selected_cpu_dense_attention_d2h_bytes};
}
#endif

void native_model_service_test_hold_next_admitted_work(
    const ::vulformer_service *service, bool hold) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  owner->engine->test_only_hold_next_admitted_work(hold);
}

void native_model_service_test_hold_planning_claims(
    const ::vulformer_service *service, bool hold) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  owner->engine->test_only_hold_planning_claims(hold);
}

void native_model_service_test_hold_new_physical_claims(
    const ::vulformer_service *service, bool hold) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  owner->engine->test_only_hold_new_physical_claims(hold);
}

bool native_model_service_test_wait_inside_admitted_work(
    const ::vulformer_service *service) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  return owner->engine->test_only_wait_inside_admitted_work();
}

void native_model_service_test_set_coordinator_event_hook(
    const ::vulformer_service *service, void *context,
    void (*hook)(void *, PagedTransformerCoordinatorTestObservation) noexcept) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  owner->engine->test_only_set_coordinator_event_hook(context, hook);
}

std::pair<std::uint64_t, std::uint64_t>
native_model_service_test_kv_compactions(const ::vulformer_service *service) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  const auto snapshot = owner->engine->snapshot().service;
  return {snapshot.kv_compactions, snapshot.kv_compaction_copied_bytes};
}

void native_model_service_test_hold_vulkan_expert_dispatch(
    const ::vulformer_service *service, bool hold) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  owner->engine->test_only_hold_vulkan_expert_dispatch(hold);
}

void native_model_service_test_wait_vulkan_expert_members(
    const ::vulformer_service *service, std::size_t count) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  owner->engine->test_only_wait_vulkan_expert_members(count);
}

void native_model_service_test_wait_for_progress_before_submit_return(
    const ::vulformer_service *service, bool wait) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  owner->engine->test_only_wait_for_progress_before_submit_return(wait);
}

void native_model_service_test_fail_next_start_preparation(
    const ::vulformer_service *service) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  owner->engine->test_only_fail_next_start_preparation();
}

std::pair<std::size_t, std::size_t>
native_model_service_test_live_generation_handles() {
  std::lock_guard lock(handle_mutex);
  return {requests.size(), results.size()};
}

std::pair<std::size_t, std::size_t>
native_model_service_test_live_model_service_handles() {
  std::lock_guard lock(handle_mutex);
  return {models.size(), services.size()};
}

void native_model_service_test_exhaust_model_handle_identity() {
  exhaust_opaque_handle_identity(next_model_handle);
}

void native_model_service_test_exhaust_service_handle_identity() {
  exhaust_opaque_handle_identity(next_service_handle);
}

std::size_t native_model_service_test_live_event_handles() {
  std::lock_guard lock(handle_mutex);
  return events.size();
}

// Linearize graceful withdrawal against ServiceAdmissionClaim. This lock
// changes one flag, without waiting for outstanding claims or engine work.
// find_service releases the handle lock before we take the service claim
// lock. Its O(1) flag update orders later submissions without waiting for
// already accepted inference to finish.
void native_model_service_close_admission(::vulformer_service *service) noexcept {
  const auto owner = find_service(service);
  if (!owner)
    process_fatal_invariant("withdrawal without a live native service");
  std::lock_guard lock(owner->mutex);
  owner->admission_closed = true;
}

void native_model_service_set_admission_capacity_callback(
    const ::vulformer_service *service, std::function<void()> callback) {
  if (const auto owner = find_service(service))
    owner->engine->set_admission_capacity_callback(std::move(callback));
}

NativeServiceObservation
native_model_service_request_observation(const ::vulformer_service *service,
                                         bool include_kv_slots) {
  std::shared_ptr<ServiceState> owner;
  {
    // Expected O(1) lookup, worst case O(live services). Drop the handle
    // lock before asking a provider for its latest detached publication.
    std::unique_lock lock(handle_mutex, std::try_to_lock);
    if (!lock.owns_lock())
      return {};
    const auto found = services.find(service);
    if (found == services.end())
      return {{ServiceObservationAvailability::NotApplicable, {}}, std::nullopt};
    owner = found->second;
  }
  return {owner->engine->request_observation(include_kv_slots),
          owner->try_observe_constraints(), try_observe_service_admission(*owner),
          !include_kv_slots && owner->chat_host ? owner->chat_host->try_observe() : std::nullopt};
}

std::optional<NativeMtpConfiguration>
native_model_service_mtp_configuration(const ::vulformer_service *service) {
  const auto owner = find_service(service);
  return owner ? owner->mtp_configuration : std::nullopt;
}

std::optional<ServiceTokenThroughput::History>
native_model_service_token_throughput(const ::vulformer_service *service) {
  // The canonical handle lookup retains lifetime and drops its short table
  // lock before copying the independent bounded engine-window history.
  const auto owner = find_service(service);
  return owner ? owner->engine->token_throughput() : std::nullopt;
}

std::optional<NativePrefillProgress>
native_model_service_request_prefill_progress(const ::vulformer_request *request) noexcept try {
  const auto owner = find_request(request);
  if (!owner)
    return std::nullopt;
  const auto observation = owner->service->try_observe_prefill();
  if (!observation)
    return std::nullopt;
  // The facade passes its monotonically assigned identity through to the
  // service. Within this service an identity is never reused.
  const auto entry = std::ranges::find_if(observation->requests, [&](const auto &row) {
    return row.handle.request_id.raw_id() == owner->identity;
  });
  if (entry == observation->requests.end())
    return std::nullopt;
  const bool prefilling =
      entry->phase == PagedTransformerMultiRequestPhase::Prefill ||
      (entry->phase == PagedTransformerMultiRequestPhase::Executing &&
       entry->prefilled_tokens < entry->prompt_tokens &&
       std::ranges::any_of(entry->chunks, [](const auto &chunk) {
         return chunk && chunk->role == ServingJobKind::PrefillChunk;
       }));
  return NativePrefillProgress{prefilling, entry->prefilled_tokens};
} catch (...) {
  return std::nullopt;
}

std::string
native_model_service_request_diagnostics(const ::vulformer_request *request) {
  auto owner = find_request(request);
  if (!owner)
    throw std::invalid_argument("model service request handle is invalid");
  std::optional<vulformer::constraints::RequestConstraint::Statistics>
      constraint;
  {
    // O(1), terminal-only read: active provider state stays sampling-owned.
    std::lock_guard lock(owner->mutex);
    if (request_is_terminal(*owner) && owner->output_constraint())
      constraint.emplace(owner->output_constraint()->statistics());
  }
  auto result = owner->service->engine->request_diagnostics(
      owner->engine_handle);
  if (constraint)
    result +=
        " constraint_queries=" + std::to_string(constraint->queries) +
        " constraint_inspected=" +
        std::to_string(constraint->inspected_tokens) +
        " constraint_mask=" + std::to_string(constraint->representation) +
        " constraint_callback_ns=" +
        std::to_string(constraint->callback_nanoseconds) +
        " constraint_state_bytes=" + std::to_string(constraint->state_bytes) +
        " constraint_clone_state_bytes=" + std::to_string(constraint->clone_state_bytes) +
        " constraint_scratch_bytes=" + std::to_string(constraint->callback_scratch_bytes) +
        " constraint_definition_bytes=" + std::to_string(constraint->definition_bytes);
  return result;
}

std::string
native_model_service_test_request_diagnostics(const ::vulformer_request *request) {
  return native_model_service_request_diagnostics(request);
}

std::vector<std::int64_t>
native_model_service_test_prompt_tokens(const ::vulformer_request *request) {
  const auto owner = find_request(request);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  // Immutable after admission; the retained request owner covers this copy.
  // No provider, renderer or execution callback runs under a metadata lock.
  return owner->prompt_tokens;
}

NativeRequestRetainedAuthoritySnapshot
native_model_service_test_request_retained_authority(
    const ::vulformer_request *request) {
  auto owner = find_request(request);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  std::lock_guard lock(owner->mutex);
  return {static_cast<bool>(owner->prepared_result),
          static_cast<bool>(owner->terminal),
          static_cast<bool>(owner->exact_decoder),
          owner->result_handle != nullptr};
}

void native_model_service_test_hold_progress_resume(
    const ::vulformer_service *service, bool hold) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  std::lock_guard lock(owner->mutex);
  owner->test_hold_progress_resume = hold;
}

bool native_model_service_test_wait_progress_blocked(
    const ::vulformer_request *request) {
  auto owner = find_request(request);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  std::unique_lock lock(owner->mutex);
  owner->changed.wait(lock, [&] {
    return owner->blocked_event.has_value() || request_is_terminal(*owner);
  });
  return owner->blocked_event.has_value() && !request_is_terminal(*owner);
}

bool native_model_service_test_wait_event_consumer_active(
    const ::vulformer_request *request) {
  auto owner = find_request(request);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  std::unique_lock lock(owner->mutex);
  owner->changed.wait(lock, [&] {
    return owner->event_consumer_active || request_is_terminal(*owner) ||
           owner->public_released;
  });
  return owner->event_consumer_active;
}

void native_model_service_test_release_progress(
    const ::vulformer_request *request) {
  auto owner = find_request(request);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  {
    std::lock_guard service_lock(owner->service->mutex);
    owner->service->test_hold_progress_resume = false;
  }
  owner->service->engine->resume_progress(owner->engine_handle);
}

void native_model_service_test_override_decoding(::vulformer_model *model,
                                                 std::string_view piece) {
  auto owner = find_model(model);
  if (!owner || piece.empty())
    throw std::invalid_argument("invalid native decoding test override");
  owner->exact_tokenizer = false;
  owner->decoded_token_bytes.assign(
      static_cast<std::size_t>(owner->tokenizer_vocabulary_size),
      std::string(piece));
  owner->maximum_decoded_token_bytes = piece.size();
  const auto maximum_text_bytes =
      vulformer::checked::try_multiply(piece.size(), std::size_t{3});
  if (!maximum_text_bytes)
    throw std::overflow_error("native decoding test override overflows");
  owner->maximum_utf8_text_bytes_per_token = maximum_text_bytes.value();
  owner->eos_token_ids.clear();
}

std::string native_model_service_test_normalize_utf8(
    const std::vector<std::string_view> &pieces) {
  std::size_t input_bytes = 0;
  for (const auto piece : pieces) {
    const auto expanded =
        vulformer::checked::try_add(input_bytes, piece.size());
    if (!expanded)
      throw std::overflow_error("UTF-8 test input size overflows");
    input_bytes = expanded.value();
  }
  const auto output_bytes =
      vulformer::checked::try_multiply(input_bytes, std::size_t{3});
  if (!output_bytes)
    throw std::overflow_error("UTF-8 test output size overflows");
  std::string output;
  output.reserve(output_bytes.value());
  vulformer::text::utf8::IncrementalDecoder decoder;
  for (const auto piece : pieces)
    decoder.append(piece, &output, append_native_utf8_emission);
  decoder.finish(&output, append_native_utf8_emission);
  return output;
}

void native_model_service_test_after_next_source_load(
    std::function<void()> hook) {
  std::lock_guard lock(source_load_test_hook_mutex);
  if (source_load_test_hook)
    throw std::logic_error("model source load test hook is already set");
  source_load_test_hook = std::move(hook);
}

void native_model_service_test_after_next_chat_readiness(
    std::function<void()> hook) {
  std::lock_guard lock(chat_readiness_test_hook_mutex);
  if (chat_readiness_test_hook)
    throw std::logic_error("CHAT readiness test hook is already set");
  chat_readiness_test_hook = std::move(hook);
}

void native_model_service_test_hold_service_close(
    const ::vulformer_service *service, bool hold) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  std::lock_guard lock(owner->mutex);
  owner->test_hold_close = hold;
  owner->lifecycle_changed.notify_all();
}

void native_model_service_test_wait_inside_service_close(
    const ::vulformer_service *service, std::size_t waiter_count) {
  auto owner = find_service(service);
  if (!owner)
    throw std::invalid_argument("model service test handle is invalid");
  std::unique_lock lock(owner->mutex);
  owner->lifecycle_changed.wait(lock, [&] {
    return owner->test_close_entered &&
           owner->test_close_waiters >= waiter_count;
  });
}

void native_model_service_test_force_vulkan_discovery_unavailable() {
  force_vulkan_discovery_unavailable_for_test.store(true,
                                                    std::memory_order_relaxed);
}

} // namespace vulformer

extern "C" {

uint32_t VULFORMER_CALL vulformer_api_version(void) {
  return VULFORMER_API_VERSION;
}

const char *VULFORMER_CALL vulformer_version_string(void) { return "0.2.0"; }
const char *VULFORMER_CALL vulformer_build_info_string(void) {
#ifdef VULFORMER_ENABLE_VULKAN
  return "Vulformer CPU Float32; Vulkan build enabled";
#else
  return "Vulformer CPU Float32";
#endif
}
const char *VULFORMER_CALL vulformer_llama_compat_profile(void) {
  return "llama.cpp-b10079";
}
const char *VULFORMER_CALL vulformer_llama_compat_revision(void) {
  return "b10079";
}

uint32_t VULFORMER_CALL vulformer_has_capability(vulformer_capability_t value) {
  std::uint64_t capabilities =
      VULFORMER_CAPABILITY_CPU | VULFORMER_CAPABILITY_GGUF |
      VULFORMER_CAPABILITY_HF_DIRECTORY | VULFORMER_CAPABILITY_TOKENIZATION |
      VULFORMER_CAPABILITY_TEXT_GENERATION |
      VULFORMER_CAPABILITY_CHAT_TEMPLATE | VULFORMER_CAPABILITY_STREAMING |
      VULFORMER_CAPABILITY_CANCELLATION |
      VULFORMER_CAPABILITY_SERVICE_SNAPSHOT | VULFORMER_CAPABILITY_LOGITS
#ifdef VULFORMER_ENABLE_VULKAN
      | VULFORMER_CAPABILITY_VULKAN
#endif
      ;
  return value > 0 && (capabilities & static_cast<std::uint64_t>(value)) ==
                          static_cast<std::uint64_t>(value);
}

vulformer_status_t VULFORMER_CALL vulformer_device_count(size_t *out_count) {
  if (!out_count)
    return invalid("device count output is null");
  *out_count = 0;
  try {
    *out_count = discovered_device_authorities().inventory->devices().size();
    return status(VULFORMER_STATUS_OK);
  } catch (const std::exception &error) {
    return status(VULFORMER_STATUS_BACKEND_UNAVAILABLE, error.what());
  }
}

vulformer_status_t VULFORMER_CALL
vulformer_device_get_info(size_t index, vulformer_device_info *out) {
  constexpr std::size_t prefix =
      offsetof(vulformer_device_info, capability_bits) +
      sizeof(vulformer_device_info::capability_bits);
  if (!valid_versioned_output(out, prefix))
    return invalid("device info has an invalid structure size or version");
  try {
    const auto devices = discovered_device_authorities().inventory->devices();
    if (index >= devices.size())
      return status(VULFORMER_STATUS_NOT_FOUND, "device index is out of range");
    const auto &authority = devices[index];
    vulformer_device_info value{};
    value.struct_size = out->struct_size;
    value.api_version = VULFORMER_API_VERSION;
    value.device_id = view(authority.id);
    value.name = view(authority.name);
    value.kind = authority.kind == vulformer::LocalDeviceKind::Cpu
                     ? VULFORMER_DEVICE_CPU
                     : VULFORMER_DEVICE_VULKAN;
    value.memory_capacity_bytes = authority.memory_capacity_bytes;
    value.capability_bits = authority.capability_bits;
    std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
    return status(VULFORMER_STATUS_OK);
  } catch (const std::exception &error) {
    return status(VULFORMER_STATUS_BACKEND_UNAVAILABLE, error.what());
  }
}

uint32_t VULFORMER_CALL vulformer_status_is_ok(vulformer_status_t value) {
  return value.code == VULFORMER_STATUS_OK;
}
uint32_t VULFORMER_CALL
vulformer_status_is_retryable(vulformer_status_t value) {
  return value.code == VULFORMER_STATUS_WOULD_BLOCK ||
         value.code == VULFORMER_STATUS_TIMEOUT ||
         value.code == VULFORMER_STATUS_NOT_READY;
}

void VULFORMER_CALL
vulformer_device_selection_init(vulformer_device_selection *selection) {
  if (!selection)
    return;
  const auto declared =
      selection->struct_size == 0 ? sizeof(*selection) : selection->struct_size;
  const auto size = std::min(declared, sizeof(*selection));
  vulformer_device_selection value{};
  value.struct_size = declared;
  value.api_version = VULFORMER_API_VERSION;
  std::memcpy(selection, &value, size);
}

void VULFORMER_CALL
vulformer_tensor_placement_rule_init(vulformer_tensor_placement_rule *rule) {
  if (!rule)
    return;
  const auto declared =
      rule->struct_size == 0 ? sizeof(*rule) : rule->struct_size;
  const auto size = std::min(declared, sizeof(*rule));
  vulformer_tensor_placement_rule value{};
  value.struct_size = declared;
  value.api_version = VULFORMER_API_VERSION;
  value.target_kind = VULFORMER_PLACEMENT_ALL;
  std::memcpy(rule, &value, size);
}

void VULFORMER_CALL
vulformer_model_load_options_init(vulformer_model_load_options *options) {
  if (!options)
    return;
  const auto declared =
      options->struct_size == 0 ? sizeof(*options) : options->struct_size;
  const auto size = std::min(declared, sizeof(*options));
  vulformer_model_load_options value{};
  value.struct_size = declared;
  value.api_version = VULFORMER_API_VERSION;
  value.use_mmap = 1;
  value.verify_tensors = 1;
  std::memcpy(options, &value, size);
}

vulformer_status_t VULFORMER_CALL vulformer_model_load(
    vulformer_string_view path_view,
    const vulformer_model_load_options *options, vulformer_model **out_model) {
  vulformer::ExecutionStartupDiagnosticScope startup_diagnostics;
  if (!out_model)
    return invalid("model output is null");
  *out_model = nullptr;
  try {
    if (!valid_versioned_input(options, kLoadOptionsPrefix))
      return invalid("model options have an invalid structure size or version");
    auto path_string = copy_view(path_view);
    if (!path_string || path_string->empty())
      return invalid("model path is empty or invalid UTF-8");
    auto requested_id = copy_view(options->model_id);
    auto format_hint = copy_view(options->format_hint, false);
    auto vocabulary = copy_view(options->vocabulary_path);
    if (!requested_id)
      return invalid("model ID is invalid UTF-8");
    if (!format_hint)
      return invalid("format hint is invalid");
    if (!ascii(*format_hint))
      return invalid("format hint is not ASCII");
    if (!vocabulary)
      return invalid("vocabulary path is invalid UTF-8");
    if (!vocabulary->empty())
      return invalid(unscheduled_support_rejection(
                         "explicit vocabulary override is not implemented")
                         .c_str());
    if (options->use_mmap > 1 || options->use_mlock > 1 ||
        options->verify_tensors > 1)
      return invalid("model boolean option is not zero or one");
    if (options->use_mlock)
      return status(VULFORMER_STATUS_UNSUPPORTED,
                    unscheduled_support_rejection(
                        "model memory locking is not implemented")
                        .c_str());
    if (!options->verify_tensors)
      return status(VULFORMER_STATUS_UNSUPPORTED,
                    permanent_input_rejection(
                        "structural tensor verification cannot be disabled")
                        .c_str());
    if ((options->device_count == 0) != (options->devices == nullptr))
      return invalid("model device array and count are inconsistent");
    if ((options->placement_rule_count == 0) !=
        (options->placement_rules == nullptr))
      return invalid("placement rule array and count are inconsistent");
    constexpr auto auto_balance_extent =
        offsetof(vulformer_model_load_options, auto_balance_selected_gpus) +
        sizeof(vulformer_model_load_options::auto_balance_selected_gpus);
    const auto auto_balance = options->struct_size >= auto_balance_extent
                                  ? options->auto_balance_selected_gpus
                                  : 0U;
    const auto projector_view = options->struct_size >=
            offsetof(vulformer_model_load_options, image_projector_path) +
                sizeof(options->image_projector_path)
        ? options->image_projector_path : vulformer_string_view{};
    const auto projector_path = copy_view(projector_view);
    if (!projector_path)
      return invalid("image projector path is invalid UTF-8");
    const auto assistant_view = options->struct_size >=
            offsetof(vulformer_model_load_options, mtp_assistant_path) +
                sizeof(options->mtp_assistant_path)
        ? options->mtp_assistant_path : vulformer_string_view{};
    const auto assistant_path = copy_view(assistant_view);
    if (!assistant_path)
      return invalid("MTP assistant path is invalid UTF-8");
    const auto draft_mode = options->struct_size >=
            offsetof(vulformer_model_load_options, mtp_draft_tokens) +
                sizeof(options->mtp_draft_tokens)
        ? options->mtp_draft_tokens : 0;
    const bool auto_draft = draft_mode == VULFORMER_MTP_DRAFT_TOKENS_AUTO;
    const auto draft_tokens = auto_draft ? 0 : draft_mode;
    const auto mtp_device = copy_view(options->struct_size >=
            offsetof(vulformer_model_load_options, mtp_device_id) +
                sizeof(options->mtp_device_id)
        ? options->mtp_device_id : vulformer_string_view{}, false);
    if (!mtp_device || (!mtp_device->empty() && assistant_path->empty()))
      return invalid("MTP device requires a valid selector and an assistant");
    if (draft_tokens >= std::numeric_limits<std::size_t>::max())
      return invalid("MTP draft token count is out of range");
    if (auto_balance > 1)
      return invalid("automatic GPU placement flag is not zero or one");

    std::vector<OwnedDevice> devices;
    devices.reserve(options->device_count);
    for (std::size_t i = 0; i < options->device_count; ++i) {
      const auto &input = options->devices[i];
      constexpr std::size_t prefix =
          offsetof(vulformer_device_selection, required) +
          sizeof(vulformer_device_selection::required);
      if (!valid_versioned_input(&input, prefix))
        return invalid(
            "device selection has an invalid structure size or version");
      auto id = copy_view(input.device_id, false);
      if (!id || id->empty() || input.required > 1)
        return invalid("device selection is invalid");
      const bool vulkan_selector =
          id->starts_with("vulkan:") || id->starts_with("dvulkan:") ||
          id->starts_with("ivulkan:") || id->starts_with("ovulkan:");
      if (vulkan_selector) {
#ifdef VULFORMER_ENABLE_VULKAN
        const auto &discovery = discovered_device_authorities();
        const vulformer::LocalDeviceDescriptor *authority = nullptr;
        std::optional<std::size_t> physical_index;
        if (discovery.vulkan) {
          physical_index = vulformer::resolve_vulkan_device_selector(
              discovery.vulkan->selectable_devices, *id);
          const auto canonical_id =
              physical_index ? "vulkan:" + std::to_string(*physical_index)
                             : std::string{};
          const auto discovered = discovery.inventory->devices();
          const auto found = std::find_if(
              discovered.begin(), discovered.end(),
              [&](const vulformer::LocalDeviceDescriptor &candidate) {
                return candidate.id == canonical_id &&
                       candidate.kind == vulformer::LocalDeviceKind::Vulkan;
              });
          if (physical_index && found != discovered.end())
            authority = &*found;
        }
        if (authority) {
          const auto selected_snapshot = std::find_if(
              discovery.vulkan->selectable_devices.begin(),
              discovery.vulkan->selectable_devices.end(),
              [&](const auto &snapshot) {
                return snapshot.physical_device_index == *physical_index;
              });
          const auto default_limit =
              selected_snapshot == discovery.vulkan->selectable_devices.end()
                  ? authority->memory_capacity_bytes
                  : selected_snapshot->default_model_memory_limit_bytes(
                        authority->memory_capacity_bytes);
          const auto limit = input.memory_limit_bytes == 0
                                 ? default_limit
                                 : input.memory_limit_bytes;
          if (limit > authority->memory_capacity_bytes)
            return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                          "Vulkan model memory limit exceeds discovered "
                          "device capacity");
          if (vulformer::execution_diagnostic_kv_trace_enabled()) {
            const bool dedicated_default =
                selected_snapshot !=
                    discovery.vulkan->selectable_devices.end() &&
                selected_snapshot->device_class ==
                    vulformer::VulkanPhysicalDeviceClass::Integrated &&
                selected_snapshot->dedicated_memory_bytes.has_value();
            vulformer::emit_diagnostic_printf(
                "VULKAN_MODEL_BUDGET device=%s source=%s heap_bytes=%llu "
                "dedicated_bytes=%llu selected_bytes=%llu\n",
                authority->id.c_str(),
                input.memory_limit_bytes ? "explicit"
                : dedicated_default      ? "integrated_dedicated"
                                         : "vulkan_heap",
                static_cast<unsigned long long>(
                    authority->memory_capacity_bytes),
                static_cast<unsigned long long>(
                    dedicated_default
                        ? *selected_snapshot->dedicated_memory_bytes
                        : 0),
                static_cast<unsigned long long>(limit));
          }
          devices.push_back(
              selected_owned_device(authority->id, limit, input.required));
        } else {
          if (input.required)
            return status(
                VULFORMER_STATUS_BACKEND_UNAVAILABLE,
                discovery.vulkan_unavailable_reason.empty()
                    ? "requested Vulkan device selector is unavailable"
                    : discovery.vulkan_unavailable_reason.c_str());
          const auto &cpu = cpu_device_authority();
          devices.push_back(
              selected_owned_device(cpu.id, cpu.memory_capacity_bytes, 0));
        }
        continue;
#else
        if (input.required)
          return status(VULFORMER_STATUS_BACKEND_UNAVAILABLE,
                        "implementation available but unavailable in this "
                        "build: rebuild with VULFORMER_ENABLE_VULKAN=ON");
        const auto &cpu = cpu_device_authority();
        devices.push_back(
            selected_owned_device(cpu.id, cpu.memory_capacity_bytes, 0));
        continue;
#endif
      }
      if (*id != "cpu") {
        if (input.required)
          return status(VULFORMER_STATUS_BACKEND_UNAVAILABLE,
                        unscheduled_support_rejection(
                            "requested device is not implemented")
                            .c_str());
        const auto &cpu = cpu_device_authority();
        devices.push_back(
            selected_owned_device(cpu.id, cpu.memory_capacity_bytes, 0));
        continue;
      }
      const auto &cpu = cpu_device_authority();
      const auto limit = input.memory_limit_bytes == 0
                             ? cpu.memory_capacity_bytes
                             : input.memory_limit_bytes;
      if (limit > cpu.memory_capacity_bytes)
        return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                      "CPU model memory limit exceeds discovered device "
                      "capacity");
      if (limit != cpu.memory_capacity_bytes)
        return status(
            VULFORMER_STATUS_UNSUPPORTED,
            unscheduled_support_rejection(
                "finite CPU model memory limits require a budgeted allocator")
                .c_str());
      devices.push_back(selected_owned_device(cpu.id, limit, input.required));
    }
    std::string canonical_mtp_device;
    if (!mtp_device->empty()) {
#ifdef VULFORMER_ENABLE_VULKAN
      const auto &discovery = discovered_device_authorities();
      const auto index = discovery.vulkan
          ? vulformer::resolve_vulkan_device_selector(
                discovery.vulkan->selectable_devices, *mtp_device)
          : std::nullopt;
      if (!index)
        return invalid("MTP device is not an available Vulkan GPU selector");
      canonical_mtp_device = "vulkan:" + std::to_string(*index);
      if (std::ranges::none_of(devices, [&](const auto &device) {
            return device.id == canonical_mtp_device;
          }))
        return invalid("MTP device must be included in the selected model devices");
#else
      return status(VULFORMER_STATUS_BACKEND_UNAVAILABLE,
                    "MTP GPU selection requires VULFORMER_ENABLE_VULKAN=ON");
#endif
    }
    std::vector<OwnedRule> rules;
    rules.reserve(options->placement_rule_count);
    for (std::size_t i = 0; i < options->placement_rule_count; ++i) {
      const auto &input = options->placement_rules[i];
      constexpr std::size_t prefix =
          offsetof(vulformer_tensor_placement_rule, device_selection_index) +
          sizeof(vulformer_tensor_placement_rule::device_selection_index);
      if (!valid_versioned_input(&input, prefix))
        return invalid(
            "placement rule has an invalid structure size or version");
      if (input.device_selection_index >= devices.size())
        return invalid("placement rule device index is out of range");
      auto prefix_value = copy_view(input.tensor_name_prefix, false);
      if (!prefix_value)
        return invalid("placement tensor prefix is invalid");
      if (input.target_kind == VULFORMER_PLACEMENT_LAYER_RANGE) {
        if (input.layer_begin >= input.layer_end)
          return invalid("placement layer range is empty or reversed");
      } else if (input.target_kind == VULFORMER_PLACEMENT_EXPERT_RANGE) {
        constexpr auto expert_prefix =
            offsetof(vulformer_tensor_placement_rule, expert_end) +
            sizeof(vulformer_tensor_placement_rule::expert_end);
        if (!valid_versioned_input(&input, expert_prefix))
          return invalid("placement expert range fields are unavailable");
        if (input.layer_begin >= input.layer_end ||
            input.expert_begin >= input.expert_end)
          return invalid("placement expert range is empty or reversed");
      } else if (input.target_kind == VULFORMER_PLACEMENT_TENSOR_PREFIX) {
        if (prefix_value->empty())
          return invalid("placement tensor prefix is empty");
      } else if (input.target_kind != VULFORMER_PLACEMENT_ALL) {
        return invalid("placement target kind is unsupported");
      }
      rules.push_back({input.target_kind, input.layer_begin, input.layer_end,
                       std::move(*prefix_value), input.device_selection_index,
                       input.target_kind == VULFORMER_PLACEMENT_EXPERT_RANGE
                           ? input.expert_begin
                           : 0,
                       input.target_kind == VULFORMER_PLACEMENT_EXPERT_RANGE
                           ? input.expert_end
                           : 0});
    }
    if (auto_balance &&
        std::any_of(rules.begin(), rules.end(), [&](const OwnedRule &rule) {
          return rule.kind != VULFORMER_PLACEMENT_EXPERT_RANGE &&
                 !(rule.kind == VULFORMER_PLACEMENT_LAYER_RANGE &&
                   !vulkan_device_index(devices.at(rule.device_index).id));
        }))
      return invalid(
          "automatic GPU placement accepts only CPU layer ranges and "
          "explicit expert overrides");

    const std::filesystem::path path(*path_string);
    const auto detected = detect_model(path);
    if (!format_hint->empty() && *format_hint != detected.format &&
        !(*format_hint == "hf" && detected.format == "hf-directory"))
      return invalid("format hint does not match detected model content");
    for (const auto &rule : rules)
      if ((rule.kind == VULFORMER_PLACEMENT_LAYER_RANGE ||
           rule.kind == VULFORMER_PLACEMENT_EXPERT_RANGE) &&
          rule.layer_end > detected.layer_count)
        return invalid("placement layer range exceeds the model");
    vulformer::execution_startup_diagnostic("native", "model-package", "begin");
    auto model = load_production_model_with_outlook(path, detected);
    vulformer::execution_startup_diagnostic("native", "model-package", "end");
    // Service preparation may happen after the caller changes directory.
    model->source_path = std::filesystem::absolute(path);
    if (!assistant_path->empty()) {
      if (model->kind == vulformer::ProductionEngineModelKind::Qwen4Moe &&
          common_execution_model(model->package)->qwen4()->mtp)
        return status(VULFORMER_STATUS_UNSUPPORTED,
                      "This Qwen 4 model has a built-in MTP predictor. "
                      "Omit --mtp-assistant to use the embedded predictor.");
      if (model->kind != vulformer::ProductionEngineModelKind::DenseGemma4 &&
          model->kind != vulformer::ProductionEngineModelKind::Gemma4Moe)
        return status(VULFORMER_STATUS_UNSUPPORTED,
                      "MTP assistant requires a Gemma 4 generation model");
      const auto absolute = std::filesystem::absolute(*assistant_path);
      vulformer::execution_startup_diagnostic("mtp", "assistant-package", "begin");
      auto assistant = std::make_shared<vulformer::Gemma4MtpAssistant>(
          vulformer::Gemma4MtpAssistant::load(absolute));
      vulformer::execution_startup_diagnostic("mtp", "assistant-package", "end");
      assistant->validate_target_vocabulary(*model->tokenizer);
      (void)assistant->shared_target_layers(
          common_execution_model(model->package)->config());
      model->mtp_assistant_path = absolute.string();
      model->mtp_device_id = std::move(canonical_mtp_device);
      model->mtp_assistant = std::move(assistant);
      model->mtp_draft_tokens = static_cast<std::size_t>(draft_tokens);
    } else if (draft_tokens || auto_draft) {
      const bool embedded = model->kind == vulformer::ProductionEngineModelKind::Qwen4Moe &&
          common_execution_model(model->package)->qwen4()->mtp.has_value();
      if (!embedded && draft_tokens)
        return invalid(
            "MTP draft token count requires an embedded Qwen 4 predictor or a Gemma 4 assistant");
      model->mtp_draft_tokens = static_cast<std::size_t>(draft_tokens);
      model->qwen4_mtp_auto = embedded && auto_draft;
    }
    if (model->kind == vulformer::ProductionEngineModelKind::DiffusionGemma &&
        projector_path->empty())
      model->chat_image_model = diffusion_gemma_image_model(*model);
    if (!projector_path->empty()) {
      const auto *text = std::get_if<
          std::shared_ptr<const vulformer::Gemma4DenseModelPackage>>(
              &model->package);
      if (!text || !*text || model->format != "gguf" ||
          (*text)->config().ple_width || !model->has_chat_template)
        return status(VULFORMER_STATUS_UNSUPPORTED,
                      "the image projector requires a dense Unified Gemma 4 CHAT GGUF");
      const auto control_token = [&](const std::string &spelling) {
        const auto tokens = model->tokenizer->encode_chat_template(spelling, false);
        if (tokens.size() != 1 || !model->tokenizer->token_is_special(tokens.front()))
          throw std::invalid_argument(
              "Gemma 4 tokenizer is missing image control token " + spelling);
        return tokens.front();
      };
      const auto absolute = std::filesystem::absolute(*projector_path);
      model->chat_image_model.emplace(Gemma4ChatImageModel{
          absolute.string(), vulformer::load_gemma4_unified_vision_package(
              absolute, static_cast<std::int64_t>((*text)->config().hidden_width)),
          control_token(std::string(kGemma4ImagePlaceholder)),
          control_token("<|image>"), control_token("<image|>")});
    }
    if (devices.empty()) {
      const auto &cpu = cpu_device_authority();
      devices.push_back(
          selected_owned_device(cpu.id, cpu.memory_capacity_bytes, 0));
    }

    std::vector<std::size_t> partial_rule_devices;
    std::size_t selected_device_index = 0;
    for (const auto &rule : rules) {
      if (rule.kind == VULFORMER_PLACEMENT_ALL) {
        selected_device_index = rule.device_index;
        break;
      }
      partial_rule_devices.push_back(rule.device_index);
    }
    if (auto_balance) {
      std::vector<vulformer::LocalDeviceHandle> selected_gpus;
      for (std::size_t index = 0; index < devices.size(); ++index)
        if (vulkan_device_index(devices[index].id)) {
          if (std::find(selected_gpus.begin(), selected_gpus.end(),
                        devices[index].handle) != selected_gpus.end())
            return invalid("automatic GPU placement selects a GPU twice");
          selected_gpus.push_back(devices[index].handle);
          if (index)
            partial_rule_devices.push_back(index);
        }
      if (selected_gpus.size() < 2 || !vulkan_device_index(devices.front().id))
        return invalid(
            "automatic GPU placement requires at least two distinct GPUs");
    }
    auto &selected = devices[selected_device_index];
    if (vulkan_device_index(selected.id)) {
      const bool llama_dense_backend_family =
          model->kind == vulformer::ProductionEngineModelKind::DenseLlama ||
          model->kind == vulformer::ProductionEngineModelKind::SmolLM3 ||
          model->kind == vulformer::ProductionEngineModelKind::Qwen2Moe ||
          model->kind == vulformer::ProductionEngineModelKind::DenseQwen2 ||
          model->kind == vulformer::ProductionEngineModelKind::DenseQwen3 ||
          model->kind == vulformer::ProductionEngineModelKind::DenseGemma2 ||
          model->kind == vulformer::ProductionEngineModelKind::DenseGemma3 ||
          model->kind == vulformer::ProductionEngineModelKind::DenseGemma4 ||
          model->kind == vulformer::ProductionEngineModelKind::Mixtral ||
          model->kind == vulformer::ProductionEngineModelKind::Qwen3Moe ||
          model->kind == vulformer::ProductionEngineModelKind::Qwen4Moe ||
          (model->kind == vulformer::ProductionEngineModelKind::Qwen3Next || model->kind == vulformer::ProductionEngineModelKind::Qwen35Dense) ||
          model->kind == vulformer::ProductionEngineModelKind::Gemma4Moe ||
          model->kind == vulformer::ProductionEngineModelKind::GptOss ||
          model->kind == vulformer::ProductionEngineModelKind::DeepSeekV2;
      if (!llama_dense_backend_family) {
        if (!selected.required) {
          const auto &cpu = cpu_device_authority();
          selected =
              selected_owned_device(cpu.id, cpu.memory_capacity_bytes, 0);
        } else {
          if (model->kind ==
              vulformer::ProductionEngineModelKind::DiffusionGemma)
            return status(VULFORMER_STATUS_UNSUPPORTED,
                          "DiffusionGemma native generation currently requires "
                          "CPU execution");
          if (model->kind == vulformer::ProductionEngineModelKind::DeepSeekV3)
            return status(VULFORMER_STATUS_UNSUPPORTED,
                          "DeepSeek V3 supports CPU execution only");
          return status(
              VULFORMER_STATUS_UNSUPPORTED,
              planned_support_rejection(
                  "API4.1",
                  "Vulkan whole-model execution for this architecture")
                  .c_str());
        }
      }
      if (vulkan_device_index(selected.id)) {
        std::shared_ptr<const vulformer::TransformerVulkanExecutionProfile>
            adapted;
        if (const auto *package = std::get_if<
                std::shared_ptr<const vulformer::RoutedGgufModelPackage>>(
                &model->package))
          adapted = vulformer::adapt_routed_gguf_for_common_vulkan(*package);
        else if (model->kind ==
                     vulformer::ProductionEngineModelKind::DenseQwen2 ||
                 model->kind ==
                     vulformer::ProductionEngineModelKind::DenseQwen3)
          adapted = vulformer::adapt_qwen3_dense_for_common_vulkan(
              std::get<
                  std::shared_ptr<const vulformer::Qwen3DenseModelPackage>>(
                  model->package));
        else if (model->kind ==
                     vulformer::ProductionEngineModelKind::DenseGemma2 ||
                 model->kind ==
                     vulformer::ProductionEngineModelKind::DenseGemma3)
          adapted = vulformer::adapt_gemma3_dense_for_common_vulkan(
              std::get<
                  std::shared_ptr<const vulformer::Gemma3DenseModelPackage>>(
                  model->package));
        else if (model->kind ==
                 vulformer::ProductionEngineModelKind::DenseGemma4)
          adapted = vulformer::adapt_gemma4_dense_for_common_vulkan(
              std::get<
                  std::shared_ptr<const vulformer::Gemma4DenseModelPackage>>(
                  model->package));
        else if (model->kind == vulformer::ProductionEngineModelKind::Mixtral)
          adapted = vulformer::adapt_mixtral_for_common_vulkan(
              std::get<std::shared_ptr<const vulformer::MixtralModelPackage>>(
                  model->package));
        else if ((model->kind == vulformer::ProductionEngineModelKind::Qwen3Next || model->kind == vulformer::ProductionEngineModelKind::Qwen35Dense))
          adapted = vulformer::adapt_qwen_hybrid_for_common_vulkan(
              std::get<std::shared_ptr<const vulformer::QwenHybridModelPackage>>(
                  model->package));
        else if (model->kind == vulformer::ProductionEngineModelKind::Qwen4Moe) {
          const auto &source = std::get<
              std::shared_ptr<const vulformer::DenseTransformerExecutionModel>>(model->package);
          adapted = vulformer::adapt_dense_transformer_execution_for_common_vulkan(
              source, source, vulformer::TransformerVulkanEvaluationComposition::PerLayer);
        } else if (model->kind == vulformer::ProductionEngineModelKind::Qwen3Moe)
          adapted = vulformer::adapt_qwen3_moe_for_common_vulkan(
              std::get<std::shared_ptr<const vulformer::Qwen3MoeModelPackage>>(
                  model->package));
        else if (model->kind == vulformer::ProductionEngineModelKind::Gemma4Moe)
          adapted = vulformer::adapt_gemma4_moe_for_common_vulkan(
              std::get<std::shared_ptr<const vulformer::Gemma4MoeModelPackage>>(
                  model->package));
        else if (model->kind == vulformer::ProductionEngineModelKind::GptOss) {
          const auto &gpt =
              std::get<std::shared_ptr<const vulformer::GptOssModelPackage>>(
                  model->package);
          adapted = vulformer::adapt_gpt_oss_for_common_vulkan(gpt);
        } else if (model->kind ==
                   vulformer::ProductionEngineModelKind::DeepSeekV2) {
          // DeepSeek V2 uses the common Vulkan execution authorities directly
          // over its compact MLA state rather than a paged-GQA adaptation.
        } else {
          if (model->kind == vulformer::ProductionEngineModelKind::SmolLM3)
            adapted = vulformer::adapt_smollm3_for_common_vulkan(
                std::get<std::shared_ptr<const vulformer::SmolLM3ModelPackage>>(
                    model->package));
          else
            adapted = vulformer::adapt_llama_dense_for_common_vulkan(
                std::get<
                    std::shared_ptr<const vulformer::LlamaDenseModelPackage>>(
                    model->package));
        }
        if (adapted) {
          const auto &profile = *adapted;
          const bool float32 =
              !profile.has_packed_weights() && !profile.has_bf16_weights();
          const bool bf16 =
              profile.has_bf16_weights() && !profile.has_packed_weights();
          const bool packed =
              profile.has_packed_weights() &&
              vulformer::transformer_vulkan_packed_weights_supported(profile);
          if (!float32 && !bf16 && !packed) {
            if (selected.required)
              return status(VULFORMER_STATUS_UNSUPPORTED,
                            vulkan_packed_provider_rejection(profile).c_str());
            const auto &cpu = cpu_device_authority();
            selected =
                selected_owned_device(cpu.id, cpu.memory_capacity_bytes, 0);
          }
        }
      }
    }
    const auto selected_gpu = vulkan_device_index(selected.id);
    const auto *deepseek_v2_package =
        std::get_if<std::shared_ptr<const vulformer::DeepSeekV2ModelPackage>>(
            &model->package);
    const bool local_multi_gpu_supported =
        (model->kind == vulformer::ProductionEngineModelKind::Qwen3Next || model->kind == vulformer::ProductionEngineModelKind::Qwen35Dense) ||
        model->kind == vulformer::ProductionEngineModelKind::DenseLlama ||
        model->kind == vulformer::ProductionEngineModelKind::DenseQwen2 ||
        model->kind == vulformer::ProductionEngineModelKind::DenseQwen3 ||
        model->kind == vulformer::ProductionEngineModelKind::DenseGemma2 ||
        model->kind == vulformer::ProductionEngineModelKind::DenseGemma3 ||
        model->kind == vulformer::ProductionEngineModelKind::SmolLM3 ||
        model->kind == vulformer::ProductionEngineModelKind::Qwen2Moe ||
        model->kind == vulformer::ProductionEngineModelKind::DenseGemma4 ||
        model->kind == vulformer::ProductionEngineModelKind::GptOss ||
        model->kind == vulformer::ProductionEngineModelKind::Mixtral ||
        model->kind == vulformer::ProductionEngineModelKind::Qwen3Moe ||
        model->kind == vulformer::ProductionEngineModelKind::Qwen4Moe ||
        model->kind == vulformer::ProductionEngineModelKind::Gemma4Moe ||
        (model->kind == vulformer::ProductionEngineModelKind::DeepSeekV2 &&
         deepseek_v2_package && *deepseek_v2_package &&
         (*deepseek_v2_package)->packed_source());
    const auto &inventory = *discovered_device_authorities().inventory;
    for (const auto &device : devices)
      inventory.require(device.handle, device.id);
    for (const auto index : partial_rule_devices) {
      const auto partial_gpu = vulkan_device_index(devices[index].id);
      if (partial_gpu && (!selected_gpu || (*partial_gpu != *selected_gpu &&
                                            !local_multi_gpu_supported)))
        return status(
            VULFORMER_STATUS_UNSUPPORTED,
            "local multi-GPU placement is unsupported for this model kind");
    }
    const auto mixed =
        std::any_of(partial_rule_devices.begin(), partial_rule_devices.end(),
                    [&](std::size_t index) {
                      return devices[index].handle != selected.handle;
                    });
    const bool qwen_moe_gpu_peers =
        (model->kind == vulformer::ProductionEngineModelKind::Qwen2Moe ||
         model->kind == vulformer::ProductionEngineModelKind::Qwen4Moe) &&
        selected_gpu &&
        std::all_of(partial_rule_devices.begin(), partial_rule_devices.end(),
                    [&](std::size_t index) {
                      return vulkan_device_index(devices[index].id).has_value();
                    });
    if (mixed && !supports_selected_dense_weight_execution(model->kind) &&
        !qwen_moe_gpu_peers)
      return status(
          VULFORMER_STATUS_UNSUPPORTED,
          planned_support_rejection("Q4.5", "mixed local weight placement")
              .c_str());
    model->model_id = requested_id->empty() ? final_component(path)
                                            : std::move(*requested_id);
    if (model->model_id.empty() || !valid_utf8(model->model_id))
      return invalid("effective model ID is invalid");
    model->display_name = model->model_id;
    model->use_mmap = 0;
    model->devices = std::move(devices);
    model->rules = std::move(rules);
    model->selected_device_index = selected_device_index;
    model->auto_balance_selected_gpus = auto_balance != 0;
    rebuild_option_views(*model);
    auto *handle = acquire_opaque_handle<vulformer_model>(next_model_handle);
    if (!handle)
      return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                    "opaque model handle identity is exhausted");
    {
      std::lock_guard lock(handle_mutex);
      if (!models.emplace(handle, std::move(model)).second)
        vulformer::process_fatal_invariant("native model service");
    }
    *out_model = handle;
    return status(VULFORMER_STATUS_OK);
  } catch (...) {
    return map_load_exception();
  }
}

vulformer_status_t VULFORMER_CALL vulformer_model_get_effective_load_options(
    const vulformer_model *model, vulformer_model_load_options *out) {
  auto owner = find_model(model);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "model handle is invalid");
  if (!valid_versioned_output(out, kLoadOptionsPrefix))
    return invalid(
        "model options output has an invalid structure size or version");
  vulformer_model_load_options value{};
  value.struct_size = out->struct_size;
  value.api_version = VULFORMER_API_VERSION;
  value.model_id = view(owner->model_id);
  value.format_hint = view(owner->format);
  value.use_mmap = owner->use_mmap;
  value.use_mlock = owner->use_mlock;
  value.verify_tensors = owner->verify_tensors;
  value.devices =
      owner->device_views.empty() ? nullptr : owner->device_views.data();
  value.device_count = owner->device_views.size();
  value.placement_rules =
      owner->rule_views.empty() ? nullptr : owner->rule_views.data();
  value.placement_rule_count = owner->rule_views.size();
  value.auto_balance_selected_gpus = owner->auto_balance_selected_gpus;
  if (owner->chat_image_model)
    value.image_projector_path = view(owner->chat_image_model->projector_path);
  if (owner->mtp_assistant)
    value.mtp_assistant_path = view(owner->mtp_assistant_path);
  value.mtp_draft_tokens = owner->qwen4_mtp_auto ? VULFORMER_MTP_DRAFT_TOKENS_AUTO
                                               : owner->mtp_draft_tokens;
  value.mtp_device_id = view(owner->mtp_device_id);
  std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
  return status(VULFORMER_STATUS_OK);
}

void VULFORMER_CALL vulformer_model_free(vulformer_model *model) {
  if (!model)
    return;
  std::shared_ptr<ModelState> owner;
  {
    std::lock_guard lock(handle_mutex);
    const auto found = models.find(model);
    if (found == models.end())
      return;
    owner = std::move(found->second);
    models.erase(found);
  }
}

void VULFORMER_CALL vulformer_output_constraint_definition_options_init(
    vulformer_output_constraint_definition_options *out) {
  initialize_versioned_value(out);
}
void VULFORMER_CALL vulformer_output_constraint_callbacks_v1_init(
    vulformer_output_constraint_callbacks_v1 *out) {
  initialize_versioned_value(out);
}
void VULFORMER_CALL vulformer_output_constraint_factory_callbacks_v1_init(
    vulformer_output_constraint_factory_callbacks_v1 *out) {
  initialize_versioned_value(out);
}
void VULFORMER_CALL vulformer_output_constraint_selection_init(
    vulformer_output_constraint_selection *out) {
  initialize_versioned_value(out);
}

vulformer_status_t VULFORMER_CALL vulformer_output_constraint_create_callback(
    const vulformer_output_constraint_callbacks_v1 *callbacks,
    const vulformer_output_constraint_definition_options *options, void *data,
    vulformer_output_constraint_definition **out) {
  if (!out)
    return invalid("output constraint definition output is null");
  *out = nullptr;
  if (!valid_versioned_input(callbacks, sizeof(*callbacks)) ||
      !valid_versioned_input(options, sizeof(*options)))
    return invalid(
        "output constraint callback/options size or version is invalid");
  constexpr auto supported =
      VULFORMER_OUTPUT_CONSTRAINT_CLONEABLE_STATE |
      VULFORMER_OUTPUT_CONSTRAINT_EXPLICIT_SPECIAL_TOKENS |
      VULFORMER_OUTPUT_CONSTRAINT_PREFER_CANDIDATE_INDEX |
      VULFORMER_OUTPUT_CONSTRAINT_CANDIDATE_LOCAL_QUERY;
  const bool cloneable =
      options->capability_flags & VULFORMER_OUTPUT_CONSTRAINT_CLONEABLE_STATE;
  if ((options->capability_flags & ~supported) || !callbacks->create_state ||
      !callbacks->allowed_tokens || !callbacks->commit || !callbacks->can_end ||
      !callbacks->destroy_state || !callbacks->destroy_definition ||
      (cloneable &&
       (!callbacks->clone_state || !options->maximum_clone_state_bytes)) ||
      (!cloneable &&
       (callbacks->clone_state || options->maximum_clone_state_bytes)))
    return invalid("output constraint callback/capability contract is invalid");
  try {
    const auto handle =
        acquire_opaque_handle<vulformer_output_constraint_definition>(
            next_constraint_definition_handle);
    if (!handle)
      return status(
          VULFORMER_STATUS_CAPACITY_EXCEEDED,
          "opaque output constraint definition identity is exhausted");
    // O(1) average handle insertion plus fixed-table/control-block allocation;
    // no user callback. Allocate the handle entry before the noexcept provider
    // owner constructor, so failed construction leaves data with the caller.
    std::lock_guard lock(handle_mutex);
    auto [entry, inserted] = constraint_definitions.try_emplace(handle);
    if (!inserted)
      vulformer::process_fatal_invariant(
          "constraint definition handle identity");
    try {
      entry->second = std::make_shared<vulformer::constraints::Definition>(
          *callbacks, *options, data);
    } catch (...) {
      constraint_definitions.erase(entry);
      throw;
    }
    *out = handle;
    return status(VULFORMER_STATUS_OK);
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "output constraint definition allocation failed");
  } catch (...) {
    vulformer::process_fatal_current_exception(
        "native constraint definition creation", {});
  }
}

void VULFORMER_CALL vulformer_output_constraint_definition_free(
    vulformer_output_constraint_definition *handle) {
  decltype(constraint_definitions)::node_type retired;
  {
    // O(1) average handle removal; provider destruction follows unlocked.
    std::lock_guard lock(handle_mutex);
    retired = constraint_definitions.extract(handle);
  }
}

vulformer_status_t VULFORMER_CALL vulformer_output_constraint_registry_create(
    vulformer_output_constraint_registry **out) {
  if (!out)
    return invalid("output constraint registry output is null");
  *out = nullptr;
  try {
    auto owner = std::make_shared<vulformer::constraints::Registry>();
    const auto handle =
        acquire_opaque_handle<vulformer_output_constraint_registry>(
            next_constraint_registry_handle);
    if (!handle)
      return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                    "opaque output constraint registry identity is exhausted");
    // O(1) average handle publication and node allocation; no user data yet.
    std::lock_guard lock(handle_mutex);
    if (!constraint_registries.emplace(handle, std::move(owner)).second)
      vulformer::process_fatal_invariant("constraint registry handle identity");
    *out = handle;
    return status(VULFORMER_STATUS_OK);
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "output constraint registry allocation failed");
  } catch (...) {
    vulformer::process_fatal_current_exception(
        "native constraint registry creation", {});
  }
}

vulformer_status_t VULFORMER_CALL vulformer_output_constraint_registry_register(
    vulformer_output_constraint_registry *handle, vulformer_string_view name,
    const vulformer_output_constraint_factory_callbacks_v1 *callbacks,
    void *data) {
  if (!valid_versioned_input(callbacks, sizeof(*callbacks)) ||
      !callbacks->create_definition || !callbacks->destroy_factory)
    return invalid("output constraint factory callback table is invalid");
  if (!name.data || !vulformer::constraints::Registry::valid_name(
                        std::string_view(name.data, name.size)))
    return invalid("output constraint registered name is invalid");
  std::shared_ptr<vulformer::constraints::Registry> owner;
  {
    // O(1) average reference lookup only; registration owns its separate lock.
    std::lock_guard lock(handle_mutex);
    const auto found = constraint_registries.find(handle);
    if (found != constraint_registries.end())
      owner = found->second;
  }
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE,
                  "output constraint registry handle is invalid");
  try {
    owner->register_factory(std::string(name.data, name.size), *callbacks,
                            data);
    return status(VULFORMER_STATUS_OK);
  } catch (const std::invalid_argument &error) {
    return invalid(error.what());
  } catch (const std::logic_error &error) {
    return status(VULFORMER_STATUS_INVALID_STATE, error.what());
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "output constraint registration allocation failed");
  } catch (...) {
    vulformer::process_fatal_current_exception("native constraint registration",
                                               {});
  }
}

void VULFORMER_CALL vulformer_output_constraint_registry_free(
    vulformer_output_constraint_registry *handle) {
  decltype(constraint_registries)::node_type retired;
  {
    // O(1) average handle removal; all provider destruction follows unlocked.
    std::lock_guard lock(handle_mutex);
    retired = constraint_registries.extract(handle);
  }
}

void VULFORMER_CALL
vulformer_sampling_params_init(vulformer_sampling_params *params) {
  if (!params)
    return;
  const auto declared =
      params->struct_size == 0 ? sizeof(*params) : params->struct_size;
  vulformer_sampling_params value{};
  value.struct_size = declared;
  value.api_version = VULFORMER_API_VERSION;
  value.max_new_tokens = 256;
  value.temperature = 0.0f;
  value.top_p = 1.0f;
  value.top_k = 0;
  std::memcpy(params, &value, std::min(declared, sizeof(value)));
}

void VULFORMER_CALL
vulformer_generation_request_init(vulformer_generation_request *request) {
  if (!request)
    return;
  const auto declared =
      request->struct_size == 0 ? sizeof(*request) : request->struct_size;
  vulformer_generation_request value{};
  value.struct_size = declared;
  value.api_version = VULFORMER_API_VERSION;
  value.input_kind = VULFORMER_GENERATION_INPUT_TEXT;
  value.output_mode = VULFORMER_GENERATION_RESULT_ONLY;
  value.sampling.struct_size = sizeof(value.sampling);
  vulformer_sampling_params_init(&value.sampling);
  std::memcpy(request, &value, std::min(declared, sizeof(value)));
}

void VULFORMER_CALL
vulformer_tool_output_options_init(vulformer_tool_output_options *params) {
  if (!params) return;
  const auto size = params->struct_size ? params->struct_size : sizeof(*params);
  vulformer_tool_output_options value{};
  value.struct_size = size;
  value.api_version = VULFORMER_API_VERSION;
  value.choice = VULFORMER_TOOL_CHOICE_AUTO;
  value.maximum_calls = 1;
  std::memcpy(params, &value, std::min(size, sizeof(value)));
}

void VULFORMER_CALL
vulformer_service_params_init(vulformer_service_params *params) {
  if (!params)
    return;
  const auto declared =
      params->struct_size == 0 ? sizeof(*params) : params->struct_size;
  const auto size = std::min(declared, sizeof(*params));
  vulformer_service_params value{};
  value.struct_size = declared;
  value.api_version = VULFORMER_API_VERSION;
  value.worker_count = 1;
  value.active_request_capacity = 8;
  value.pending_admission_capacity = 8;
  value.ready_work_capacity = 8;
  value.physical_batch_member_limit = 8;
  value.physical_batch_token_limit = 2048;
  value.retained_result_capacity = 8;
  value.stream_event_capacity_per_request = 64;
  value.failure_diagnostic_capacity = 0;
  value.workspace_limit_bytes = 0;
  value.maximum_message_count = 0;
  value.tool_profile = VULFORMER_TOOL_PROFILE_AUTO;
  value.maximum_input_bytes = 1048576;
  value.maximum_chat_json_nesting = 64;
  value.maximum_chat_tool_bytes = 1048576;
  value.maximum_output_constraint_registrations = 256;
  value.maximum_output_constraint_parameter_bytes = 1048576;
  value.maximum_output_constraint_parameter_nesting = 64;
  value.maximum_output_constraint_parameter_members = 16384;
  value.maximum_output_constraint_state_bytes = 16 * 1024 * 1024;
  value.maximum_output_constraint_callback_scratch_bytes = 16 * 1024 * 1024;
  value.maximum_output_constraint_definition_bytes = 64 * 1024 * 1024;
  value.maximum_client_request_id_bytes = 256;
  value.maximum_model_id_bytes = 256;
  value.maximum_stop_string_bytes = 4096;
  value.maximum_stop_string_count = 16;
  value.maximum_prompt_tokens = 131072;
  value.maximum_completion_tokens = 4096;
  value.maximum_retained_text_bytes = 0;
  value.batch_wait_timeout_ms = 3000;
  value.vulkan_layer_preparation_lane_count = 0;
  value.vulkan_finalization_lane_count = 0;
  value.vulkan_gemm_tuning_budget_ms = 0;
  value.vulkan_gemm_tuning_verbose = 0;
  value.vulkan_gemm_tuning_save_path = nullptr;
  value.vulkan_gemm_tuning_load_path = nullptr;
  value.vulkan_startup_cache_directory = nullptr;
  value.gpu_admission_extra_tokens = UINT64_MAX;
  value.relocation_plan = VULFORMER_DEFAULT_KV_RELOCATION_PLAN;
  value.activation_storage = VULFORMER_ACTIVATION_STORAGE_DEFAULT;
  value.computation_mode = VULFORMER_COMPUTATION_MODE_PERFORMANCE;
  value.cpu_gemm_input = VULFORMER_CPU_GEMM_INPUT_AUTO;
  value.kv_storage_mode = VULFORMER_KV_STORAGE_AUTO;
  value.kv_placement = VULFORMER_KV_PLACEMENT_CPU;
  value.experimental_features = VULFORMER_EXPERIMENTAL_SEPARATE_CPU_KV_COHORTS;
  value.kv_decode_headroom_tokens = vulformer::kDefaultKvDecodeHeadroomTokens;
  value.mtp_attention_rows = 4;
  value.execution_slot_idle_seconds =
      vulformer::ExecutionSlotIdlePeriod::default_interval.count();
  value.gpu_placement_forecast_requests =
      VULFORMER_DEFAULT_GPU_PLACEMENT_FORECAST_REQUESTS;
  value.sampling_defaults.struct_size = sizeof(value.sampling_defaults);
  vulformer_sampling_params_init(&value.sampling_defaults);
  std::memcpy(params, &value, size);
}

static vulformer_status_t create_task_service(
    vulformer_model *model, vulformer_task_kind task_kind,
    const vulformer_service_params *params, vulformer_service **out_service) {
  vulformer::ExecutionStartupDiagnosticScope startup_diagnostics;
  if (!out_service)
    return invalid("service output is null");
  *out_service = nullptr;
  auto model_owner = find_model(model);
  if (!model_owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "model handle is invalid");
  if (!valid_versioned_input(params, kServiceParamsPrefix))
    return invalid(
        "service parameters have an invalid structure size or version");
  if (const auto supported = check_model_task(*model_owner, task_kind); supported.code)
    return supported;
  const bool forward_only = task_kind == VULFORMER_TASK_EMBEDDING ||
                            task_kind == VULFORMER_TASK_RERANKING;
  auto normalized = normalized_service_params(*params);
  if ((normalized.relocation_plan != VULFORMER_KV_RELOCATION_LEGACY &&
       normalized.relocation_plan != VULFORMER_KV_RELOCATION_COMPRESSED) ||
      (normalized.relocation_amplification && normalized.relocation_amplification < 1000))
    return invalid("invalid relocation plan or amplification bound");
  // GPU services have one execution owner. Preserve old numeric experiment
  // records as compatibility aliases, without keeping their old executors.
  if (normalized.prefill_experiment.selection <= 3 &&
      vulkan_device_index(model_owner->devices.at(
          model_owner->selected_device_index).id))
    normalized.prefill_experiment.selection = 3;
  if (normalized.kv_storage_mode == VULFORMER_KV_STORAGE_AUTO)
    normalized.kv_storage_mode =
        (normalized.computation_mode ==
             VULFORMER_COMPUTATION_MODE_CORRECTNESS ||
         model_owner->kind ==
             vulformer::ProductionEngineModelKind::DiffusionGemma)
            ? VULFORMER_KV_STORAGE_F32
            : VULFORMER_KV_STORAGE_Q10_32_F32;
  if (const auto rejected = validate_service_params(normalized, forward_only))
    return *rejected;
  if (model_owner->kind == vulformer::ProductionEngineModelKind::DeepSeekV3) {
    if (normalized.maximum_prefill_requests)
      return status(VULFORMER_STATUS_UNSUPPORTED,
                    "pref.max-concurrency requires the common paged Transformer "
                    "service; DeepSeek V3 uses an independent scheduler");
  } else if (!has_dynamic_execution_slots(normalized)) {
    normalized.maximum_prefill_requests =
        vulformer::PagedTransformerMultiRequestLimits::resolve_prefill_limit(
            normalized.active_request_capacity, normalized.maximum_prefill_requests);
  }
  if (normalized.kv_storage_mode != VULFORMER_KV_STORAGE_F32) {
    if (normalized.kv_placement != VULFORMER_KV_PLACEMENT_CPU &&
        normalized.kv_placement != VULFORMER_KV_PLACEMENT_GPU_ONLY &&
        normalized.kv_placement != VULFORMER_KV_PLACEMENT_ADAPTIVE &&
        normalized.kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED &&
        normalized.kv_placement != VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD)
      return status(VULFORMER_STATUS_UNSUPPORTED,
                    "encoded KV placement is unsupported");
    if (normalized.kv_placement != VULFORMER_KV_PLACEMENT_CPU &&
        normalized.activation_storage != VULFORMER_ACTIVATION_STORAGE_FLOAT32 &&
        normalized.activation_storage != VULFORMER_ACTIVATION_STORAGE_DEFAULT)
      return status(
          VULFORMER_STATUS_UNSUPPORTED,
          "encoded GPU KV requires Float32 candidate activation storage");
  }
  try {
    if (normalized.sampling_defaults.has_seed > 1)
      return invalid("service sampling seed presence is invalid");
    (void)vulformer::resolve_basic_sampling(
        {}, sampling_overrides_from_c(normalized.sampling_defaults), {});
  } catch (const std::invalid_argument &error) {
    return invalid(error.what());
  }
  if (model_owner->kind ==
          vulformer::ProductionEngineModelKind::DiffusionGemma &&
      (forward_only || normalized.output_constraint_policy ||
       normalized.chat_tool_count ||
       normalized.kv_storage_mode != VULFORMER_KV_STORAGE_F32 ||
       normalized.kv_placement != VULFORMER_KV_PLACEMENT_CPU))
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "DiffusionGemma currently supports unconstrained text "
                  "generation with Float32 CPU KV");
  if (normalized.idle_gpu_kv_eviction &&
      (normalized.kv_placement == VULFORMER_KV_PLACEMENT_CPU ||
       model_owner->kind == vulformer::ProductionEngineModelKind::DeepSeekV3))
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "idle GPU KV eviction requires a GPU-capable KV service");
  if (normalized.kv_placement != VULFORMER_KV_PLACEMENT_CPU) {
    if ((normalized.kv_placement == VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED ||
         normalized.kv_placement == VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD) &&
        !vulkan_device_index(
            model_owner->devices.at(model_owner->selected_device_index).id))
      return status(VULFORMER_STATUS_UNSUPPORTED,
                    "weight-aligned KV requires selected Vulkan execution");
    if (model_owner->kind == vulformer::ProductionEngineModelKind::DeepSeekV3)
      return status(VULFORMER_STATUS_UNSUPPORTED,
                    "DeepSeek V3 supports CPU execution only");
    const auto supported_resident =
        model_owner->kind == vulformer::ProductionEngineModelKind::DenseLlama ||
        model_owner->kind ==
            vulformer::ProductionEngineModelKind::DenseGemma4 ||
        model_owner->kind == vulformer::ProductionEngineModelKind::SmolLM3 ||
        model_owner->kind == vulformer::ProductionEngineModelKind::Qwen2Moe ||
        model_owner->kind == vulformer::ProductionEngineModelKind::DenseQwen2 ||
        model_owner->kind == vulformer::ProductionEngineModelKind::DenseQwen3 ||
        model_owner->kind ==
            vulformer::ProductionEngineModelKind::DenseGemma2 ||
        model_owner->kind ==
            vulformer::ProductionEngineModelKind::DenseGemma3 ||
        model_owner->kind == vulformer::ProductionEngineModelKind::Mixtral ||
        model_owner->kind == vulformer::ProductionEngineModelKind::Gemma4Moe ||
        model_owner->kind == vulformer::ProductionEngineModelKind::Qwen3Moe ||
        model_owner->kind == vulformer::ProductionEngineModelKind::Qwen4Moe ||
        (model_owner->kind == vulformer::ProductionEngineModelKind::Qwen3Next || model_owner->kind == vulformer::ProductionEngineModelKind::Qwen35Dense) ||
        model_owner->kind == vulformer::ProductionEngineModelKind::GptOss ||
        model_owner->kind == vulformer::ProductionEngineModelKind::DeepSeekV2;
    if (!supported_resident)
      return status(VULFORMER_STATUS_UNSUPPORTED,
                    "GPU-only KV integration for this architecture is planned "
                    "but not yet implemented");
    if ((normalized.experimental_features &
         VULFORMER_EXPERIMENTAL_GPU_FUSED_ATTENTION) != 0 &&
        model_owner->kind == vulformer::ProductionEngineModelKind::DeepSeekV3)
      return status(VULFORMER_STATUS_UNSUPPORTED,
                    "gpu-fused-attention has no DeepSeek V3 GPU provider");
    if (!vulkan_device_index(
            model_owner->devices.at(model_owner->selected_device_index).id))
      return status(VULFORMER_STATUS_UNSUPPORTED,
                    "GPU/adaptive KV requires a selected Vulkan device");
#ifndef VULFORMER_ENABLE_VULKAN
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "GPU/adaptive KV requires a Vulkan-enabled build");
#endif
  }
  if ((normalized.experimental_features &
       VULFORMER_EXPERIMENTAL_GPU_FLOAT32_PROJECTIONS) != 0 &&
      !vulkan_device_index(
          model_owner->devices.at(model_owner->selected_device_index).id))
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "gpu-float32-projections requires a selected Vulkan "
                  "device");
  if ((normalized.experimental_features &
       VULFORMER_EXPERIMENTAL_GPU_FLOAT32_PROJECTIONS) != 0 &&
      model_owner->kind == vulformer::ProductionEngineModelKind::DeepSeekV3)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "gpu-float32-projections requires the common Transformer "
                  "Vulkan backend");
  if ((normalized.experimental_features &
       (VULFORMER_EXPERIMENTAL_GPU_INT8_PROJECTIONS |
        VULFORMER_EXPERIMENTAL_GPU_FLOAT16_PROJECTIONS)) != 0 &&
      !vulkan_device_index(
          model_owner->devices.at(model_owner->selected_device_index).id))
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "GPU projection experiments require a selected Vulkan "
                  "device");
  if ((normalized.experimental_features &
       (VULFORMER_EXPERIMENTAL_GPU_INT8_PROJECTIONS |
        VULFORMER_EXPERIMENTAL_GPU_FLOAT16_PROJECTIONS)) != 0 &&
      (model_owner->kind == vulformer::ProductionEngineModelKind::DeepSeekV2 ||
       model_owner->kind == vulformer::ProductionEngineModelKind::DeepSeekV3))
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "GPU projection experiments support the common Transformer "
                  "Vulkan backend, not compact MLA");
  if ((normalized.experimental_features &
       VULFORMER_EXPERIMENTAL_PREFILL_EXTRA_COHORT_BUDGET) != 0 &&
      (!vulkan_device_index(
           model_owner->devices.at(model_owner->selected_device_index).id) ||
       model_owner->kind == vulformer::ProductionEngineModelKind::DeepSeekV3))
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "pref.cohort-floor requires the common Transformer Vulkan service");
  if (model_owner->model_id.size() > normalized.maximum_model_id_bytes)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "model ID exceeds the service limit");
  std::optional<vulformer::constraints::Registry::ServiceBinding> constraint_binding;
  std::shared_ptr<ServiceState> state;
  try {
    if (normalized.output_constraint_registry) {
      std::shared_ptr<vulformer::constraints::Registry> registry;
      {
        // O(1) average handle lookup only. Never hold the handle lock during
        // registry preparation, model construction or a provider callback.
        std::lock_guard lock(handle_mutex);
        const auto found = constraint_registries.find(normalized.output_constraint_registry);
        if (found != constraint_registries.end()) registry = found->second;
      }
      if (!registry)
        return status(VULFORMER_STATUS_INVALID_HANDLE, "output constraint registry handle is invalid");
      const auto maximum = vulformer::checked::try_narrow<std::size_t>(
          normalized.maximum_output_constraint_registrations);
      if (!maximum)
        return status(VULFORMER_STATUS_CAPACITY_EXCEEDED, "output constraint registration limit is not representable");
      constraint_binding.emplace(std::move(registry), maximum.value());
    }
    state = std::make_shared<ServiceState>();
    state->task_kind = task_kind;
    if (constraint_binding)
      state->retain_output_constraint_registry(constraint_binding->registry());
    state->model = std::make_shared<ModelState>(*model_owner);
    (void)checked_selected_device(*state->model);
    state->selected_device_handle =
        state->model->devices.at(state->model->selected_device_index).handle;
    rebuild_option_views(*state->model);
    state->params = normalized;
    if (normalized.output_constraint_policy) {
      std::optional<vulformer::constraints::PreparedSelection> policy;
      const auto prepared = prepare_constraint_selection(
          state->output_constraint_registry(), normalized,
          *normalized.output_constraint_policy, policy);
      if (prepared.code) return finalize_service_creation_failure(state, prepared);
      state->retain_output_constraint_policy(std::move(*policy));
    }
    state->params.output_constraint_policy = nullptr;
    state->retain_chat_tools(prepare_chat_tools(normalized));
    state->params.chat_tools = nullptr;
    state->params.chat_tool_count = 0;
    if (normalized.vulkan_gemm_tuning_save_path) {
      state->vulkan_gemm_tuning_save_path =
          normalized.vulkan_gemm_tuning_save_path;
      state->params.vulkan_gemm_tuning_save_path =
          state->vulkan_gemm_tuning_save_path.c_str();
    }
    if (normalized.vulkan_startup_cache_directory) {
      state->vulkan_startup_cache_directory = normalized.vulkan_startup_cache_directory;
      state->params.vulkan_startup_cache_directory =
          state->vulkan_startup_cache_directory.c_str();
    }
    if (normalized.vulkan_gemm_tuning_load_path) {
      state->vulkan_gemm_tuning_load_path =
          normalized.vulkan_gemm_tuning_load_path;
      state->params.vulkan_gemm_tuning_load_path =
          state->vulkan_gemm_tuning_load_path.c_str();
    }
    resolve_service_numeric_params(*state->model, state->params);
    if (state->model->chat_image_model && !supports_chat_images(*state->model))
      throw SelectedPlacementUnsupported(
          "Gemma 4 image chat requires CPU execution or all weights on a single Vulkan device");
    state->model->package = bind_activation_storage(
        state->model->package,
        activation_storage_mode(state->params.activation_storage));
    const auto capacity_plan =
        resolve_service_capacity_params(*state->model, state->params, forward_only);
    if (state->params.maximum_message_count != 0) {
      if (!state->model->chat_facts)
        throw vulformer::TemplarityChatError(
            vulformer::TemplarityChatFailure::InvalidModel,
            state->model->has_chat_template
                ? "the model chat template has no exact admitted tokenizer"
                : "the served model has no chat template");
      const auto &facts = *state->model->chat_facts;
      for (const auto &token : facts.special_tokens) {
        const auto encoded =
            state->model->tokenizer->encode_chat_template(token.value, false);
        if (encoded.size() != 1)
          throw vulformer::TemplarityChatError(
              vulformer::TemplarityChatFailure::InvalidModel,
              "the model chat template declares a non-atomic " + token.name);
      }
      std::shared_ptr<const vulformer::ChatToolModelBinding> binding;
      vulformer::execution_startup_diagnostic("native", "chat-template", "begin");
      state->chat_host = vulformer::ChatToolModelBinding::prepare(
          state->params.tool_profile, *state->model->tokenizer, facts,
          static_cast<std::size_t>(state->params.maximum_message_count),
          state->chat_tools(), binding);
      state->params.tool_profile = binding->kind();
      state->retain_tool_binding(std::move(binding));
      std::vector<int> readiness_tokens;
      {
        std::lock_guard tokenizer_lock(state->tokenizer_mutex);
        readiness_tokens = state->model->tokenizer->encode_chat_template(
            state->chat_host->readiness_render().utf8, false);
      }
      if (readiness_tokens.empty() ||
          readiness_tokens.size() > state->params.maximum_prompt_tokens ||
          readiness_tokens.size() >= state->model->context_limit)
        throw vulformer::TemplarityChatError(
            vulformer::TemplarityChatFailure::ResourceLimit,
            "Templarity readiness render exceeds CHAT token capacity");
      if (std::any_of(
              readiness_tokens.begin(), readiness_tokens.end(), [&](int token) {
                return token < 0 ||
                       static_cast<std::uint64_t>(token) >=
                           state->model->tokenizer_vocabulary_size ||
                       !state->model->tokenizer->contains_exact_token(token);
              }))
        throw vulformer::TemplarityChatError(
            vulformer::TemplarityChatFailure::InvalidModel,
            "Templarity readiness render has invalid token IDs");
      vulformer::execution_startup_diagnostic("native", "chat-template", "end");
      run_chat_readiness_test_hook();
      if (state->model->chat_image_model &&
          state->model->chat_image_model->embedded_soft_tokens)
        state->embedded_vision = vulformer::load_gemma4_vision_transformer(
            state->model->source_path, "model.encoder.vision_tower.",
            "model.encoder.embed_vision.embedding_projection.weight",
            std::get<std::shared_ptr<
                const vulformer::diffusion_gemma::ModelPackage>>(
                state->model->package)
                ->config()
                .hidden_width);
    } else
      state->params.tool_profile = VULFORMER_TOOL_PROFILE_NONE;
    vulformer::execution_startup_diagnostic("native", "service-engine", "begin");
    if (state->model->kind ==
        vulformer::ProductionEngineModelKind::DiffusionGemma)
      state->engine = std::make_unique<vulformer::ProductionEngineFacade>(
          make_diffusion_gemma_engine(*state->model, state->params,
                                      capacity_plan));
    else
      state->engine = std::make_unique<vulformer::ProductionEngineFacade>(
          make_engine_config(*state->model, state->params, forward_only,
                             capacity_plan,
                             &state->preallocation_failure_diagnostic,
                             &state->planned_vulkan_device_requirement_bytes,
                             state->mtp_configuration
#ifdef VULFORMER_ENABLE_VULKAN
                             ,
                             &state->selected_weight_backend
#endif
                             ));
    vulformer::execution_startup_diagnostic("native", "service-engine", "end");
    auto *handle =
        acquire_opaque_handle<vulformer_service>(next_service_handle);
    if (!handle)
      return finalize_service_creation_failure(
          state, status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                        "opaque service handle identity is exhausted"));
    {
      std::lock_guard lock(handle_mutex);
      if (!services.emplace(handle, state).second)
        vulformer::process_fatal_invariant("native model service");
      // After map allocation succeeds, publish the permanent freeze before
      // returning the handle. Constant nested registry metadata work; no user
      // callbacks or model/worker operations occur under either mutex.
      if (constraint_binding) constraint_binding->commit();
    }
    state.reset();
    *out_service = handle;
    return status(VULFORMER_STATUS_OK);
  } catch (const std::bad_alloc &) {
    const auto diagnostic =
        state && !state->preallocation_failure_diagnostic.empty()
            ? std::string_view(state->preallocation_failure_diagnostic)
            : std::string_view("service creation ran out of memory");
    return finalize_service_creation_failure(
        state, status(VULFORMER_STATUS_OUT_OF_MEMORY, diagnostic));
  } catch (const vulformer::TemplarityChatError &error) {
    return finalize_service_creation_failure(state, templarity_status(error));
  } catch (const SelectedPlacementUnsupported &error) {
    return finalize_service_creation_failure(
        state, status(VULFORMER_STATUS_UNSUPPORTED, error.what()));
#ifdef VULFORMER_ENABLE_VULKAN
  } catch (const vulformer::QuantizedVulkanTuningProfileError &error) {
    return finalize_service_creation_failure(
        state, status(VULFORMER_STATUS_INVALID_ARGUMENT, error.what()));
#endif
  } catch (const std::invalid_argument &error) {
    return finalize_service_creation_failure(
        state, status(VULFORMER_STATUS_CAPACITY_EXCEEDED, error.what()));
  } catch (const std::overflow_error &error) {
    return finalize_service_creation_failure(
        state, status(VULFORMER_STATUS_CAPACITY_EXCEEDED, error.what()));
  } catch (const std::length_error &error) {
    return finalize_service_creation_failure(
        state, status(VULFORMER_STATUS_CAPACITY_EXCEEDED, error.what()));
  } catch (const vulformer::ServiceCapacityRejection &error) {
    return finalize_service_creation_failure(
        state,
        status(error.cause() == vulformer::ServiceCapacityCause::Permanent
                   ? VULFORMER_STATUS_CAPACITY_EXCEEDED
                   : VULFORMER_STATUS_WOULD_BLOCK,
               error.what()));
  } catch (const std::exception &error) {
    return finalize_service_creation_failure(
        state, status(VULFORMER_STATUS_BACKEND_ERROR, error.what()));
  } catch (...) {
    return finalize_service_creation_failure(
        state, status(VULFORMER_STATUS_INTERNAL_ERROR,
                      "unexpected service creation failure"));
  }
}

vulformer_status_t VULFORMER_CALL vulformer_service_get_effective_params(
    const vulformer_service *service, vulformer_service_params *out) {
  auto owner = find_service(service);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "service handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(
          owner.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  if (!valid_versioned_output(out, kServiceParamsPrefix))
    return invalid(
        "service parameters output has an invalid structure size or version");
  auto value = owner->params;
  // The caller may already have freed its construction-only registry handle.
  // Retained registrations are private service ownership, not a copied handle.
  value.output_constraint_registry = nullptr;
  value.output_constraint_policy = nullptr;
  value.struct_size = out->struct_size;
  std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t VULFORMER_CALL vulformer_model_get_info(
    const vulformer_model *model, vulformer_model_info *out) {
  auto owner = find_model(model);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "model handle is invalid");
  return fill_model_info(*owner, true, out);
}

vulformer_status_t VULFORMER_CALL vulformer_model_check_task(
    const vulformer_model *model, vulformer_task_kind task) {
  auto owner = find_model(model);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "model handle is invalid");
  return check_model_task(*owner, task);
}

vulformer_status_t VULFORMER_CALL vulformer_service_model_count(
    const vulformer_service *service, size_t *out_count) {
  auto owner = find_service(service);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "service handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(
          owner.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  if (!out_count)
    return invalid("model count output is null");
  *out_count = 1;
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t VULFORMER_CALL vulformer_service_model_info(
    const vulformer_service *service, size_t index, vulformer_model_info *out) {
  auto owner = find_service(service);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "service handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(
          owner.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  if (index != 0)
    return status(VULFORMER_STATUS_NOT_FOUND, "model index is out of range");
  std::lock_guard lock(owner->mutex);
  const auto filled = fill_model_info(*owner->model,
                         !owner->admission_closed && !owner->closed, out);
  if (!filled.code && out->struct_size >= offsetof(vulformer_model_info, task_capability_bits) + sizeof(out->task_capability_bits))
    out->task_capability_bits &=
        owner->task_kind == VULFORMER_TASK_EMBEDDING
            ? VULFORMER_TASK_CAPABILITY_EMBEDDING
        : owner->task_kind == VULFORMER_TASK_RERANKING
            ? VULFORMER_TASK_CAPABILITY_RERANKING
            : (VULFORMER_TASK_CAPABILITY_TEXT_GENERATION |
               VULFORMER_TASK_CAPABILITY_CHAT_GENERATION);
  return filled;
}

vulformer_status_t VULFORMER_CALL vulformer_service_create(
    vulformer_model *model, const vulformer_service_params *params,
    vulformer_service **out_service) {
  return create_task_service(model, VULFORMER_TASK_TEXT_GENERATION, params, out_service);
}

vulformer_status_t VULFORMER_CALL vulformer_service_create_for_task(
    vulformer_model *model, vulformer_task_kind task_kind,
    const vulformer_service_params *params, vulformer_service **out_service) {
  return create_task_service(model, task_kind, params, out_service);
}

void VULFORMER_CALL
vulformer_embedding_request_init(vulformer_embedding_request *request) {
  vulformer_embedding_request value{};
  value.input_kind = VULFORMER_TASK_INPUT_TEXT;
  value.normalize = 1;
  initialize_versioned_value(request, value);
}

vulformer_status_t VULFORMER_CALL vulformer_service_submit_embedding(
    vulformer_service *service, const vulformer_embedding_request *input,
    vulformer_request **out_request) {
  if (!out_request) return invalid("embedding request output is null");
  *out_request = nullptr;
  const auto owner = find_service(service);
  if (!owner) return status(VULFORMER_STATUS_INVALID_HANDLE, "service handle is invalid");
  if (owner->task_kind != VULFORMER_TASK_EMBEDDING)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "service is not configured for embeddings");
  try {
    PreparedNativeRequest prepared;
    if (auto ready = prepare_embedding_input(owner, input, prepared);
        ready.code)
      return ready;
    return admit_native_requests(
        std::span(&prepared, 1), out_request,
        [&](std::span<PreparedNativeRequest> requests) {
          return owner->engine->submit_and_start_forward_tokens(
              requests.front().prompt, requests.front().observer());
        });
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY, "embedding preparation ran out of memory");
  } catch (const std::invalid_argument &error) {
    return invalid(error.what());
  } catch (...) {
    vulformer::process_fatal_invariant("native embedding submission");
  }
}

vulformer_status_t VULFORMER_CALL vulformer_service_submit_embeddings(
    vulformer_service *service, const vulformer_embedding_request *inputs,
    std::size_t count, vulformer_request **out_requests) {
  return submit_numerical_batch(service, VULFORMER_TASK_EMBEDDING, inputs,
                                count, out_requests, prepare_embedding_input);
}

void VULFORMER_CALL
vulformer_reranking_request_init(vulformer_reranking_request *request) {
  initialize_versioned_value(request);
}

vulformer_status_t VULFORMER_CALL vulformer_service_submit_reranking(
    vulformer_service *service, const vulformer_reranking_request *input,
    vulformer_request **out_request) {
  if (!out_request)
    return invalid("reranking request output is null");
  *out_request = nullptr;
  return submit_numerical_batch(service, VULFORMER_TASK_RERANKING, input, 1,
                                out_request, prepare_reranking_input);
}

vulformer_status_t VULFORMER_CALL vulformer_service_submit_rerankings(
    vulformer_service *service, const vulformer_reranking_request *inputs,
    std::size_t count, vulformer_request **out_requests) {
  return submit_numerical_batch(service, VULFORMER_TASK_RERANKING, inputs,
                                count, out_requests, prepare_reranking_input);
}

vulformer_status_t VULFORMER_CALL vulformer_result_get_reranking(
    const vulformer_result *result, vulformer_reranking_result *out) {
  const auto owner = find_result(result);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "result handle is invalid");
  if (!valid_versioned_output(out, sizeof(*out)))
    return invalid(
        "reranking result view has an invalid structure size or version");
  if (owner->task_kind != VULFORMER_TASK_RERANKING)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "result does not contain a reranking score");
  if (owner->terminal_status.code)
    return owner->terminal_status;
  auto value = owner->reranking;
  value.struct_size = out->struct_size;
  std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t VULFORMER_CALL
vulformer_reranking_sort(const vulformer_result *const *results,
                         std::size_t count, std::size_t *indices) {
  if (!results || !count || !indices)
    return invalid("reranking sort requires nonempty result and index arrays");
  try {
    std::vector<double> scores;
    std::vector<std::size_t> order;
    scores.reserve(count);
    order.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      vulformer_reranking_result value{};
      value.struct_size = sizeof(value);
      value.api_version = VULFORMER_API_VERSION;
      if (const auto ready = vulformer_result_get_reranking(results[i], &value);
          ready.code)
        return ready;
      scores.push_back(value.score);
      order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](auto left, auto right) {
      return scores[left] == scores[right] ? left < right
                                           : scores[left] > scores[right];
    });
    std::copy(order.begin(), order.end(), indices);
    return status(VULFORMER_STATUS_OK);
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "reranking ordering ran out of memory");
  } catch (const std::length_error &) {
    return invalid("reranking result count is not representable");
  } catch (...) {
    vulformer::process_fatal_invariant("native reranking ordering");
  }
}

vulformer_status_t VULFORMER_CALL vulformer_result_get_embedding(
    const vulformer_result *result, vulformer_embedding_result *out) {
  const auto owner = find_result(result);
  if (!owner) return status(VULFORMER_STATUS_INVALID_HANDLE, "result handle is invalid");
  if (!valid_versioned_output(out, sizeof(vulformer_embedding_result)))
    return invalid("embedding result view has an invalid structure size or version");
  if (owner->task_kind != VULFORMER_TASK_EMBEDDING)
    return status(VULFORMER_STATUS_UNSUPPORTED, "result does not contain an embedding");
  if (owner->terminal_status.code) return owner->terminal_status;
  vulformer_embedding_result value{};
  value.struct_size = out->struct_size;
  value.api_version = VULFORMER_API_VERSION;
  value.values = owner->embedding.data();
  value.dimensions = owner->embedding.size();
  std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
  return status(VULFORMER_STATUS_OK);
}

static vulformer_status_t submit_generation(
    vulformer_service *service, const vulformer_generation_request *input,
    vulformer_request **out_request, bool observe_chat_reasoning,
    std::uint64_t *measured_prompt_tokens = nullptr,
    bool capture_top_logits = false) {
  if (!out_request)
    return invalid("request output is null");
  *out_request = nullptr;
  auto owner = find_service(service);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "service handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(
          owner.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  if (!valid_versioned_input(input, kGenerationRequestPrefix) ||
      !valid_versioned_input(&input->sampling, kSamplingPrefix))
    return invalid(
        "generation request has an invalid structure size or version");
  if (owner->task_kind != VULFORMER_TASK_TEXT_GENERATION &&
      owner->task_kind != VULFORMER_TASK_CHAT_GENERATION)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "numerical task service does not generate tokens");
  const auto task_kind = input->input_kind == VULFORMER_GENERATION_INPUT_CHAT
                             ? VULFORMER_TASK_CHAT_GENERATION
                             : VULFORMER_TASK_TEXT_GENERATION;
  std::vector<vulformer::constraints::PreparedSelection> prepared_constraints;
  const auto *selection =
      input->struct_size >=
              offsetof(vulformer_generation_request, output_constraint) +
                  sizeof(input->output_constraint)
          ? input->output_constraint
          : nullptr;
  if (selection || owner->output_constraint_policy()) {
    if (input->sampling.stop_string_count)
      return invalid("output constraints cannot be combined with stop strings");
    try {
      prepared_constraints.reserve(2);
      if (owner->output_constraint_policy())
        prepared_constraints.push_back(*owner->output_constraint_policy());
      if (selection) {
        std::optional<vulformer::constraints::PreparedSelection> prepared;
        const auto selected =
            prepare_constraint_selection(owner->output_constraint_registry(),
                                         owner->params, *selection, prepared);
        if (selected.code)
          return selected;
        prepared_constraints.push_back(std::move(*prepared));
      }
    } catch (const std::bad_alloc &) {
      return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                    "output constraint selection allocation failed");
    }
  }
  const bool has_continuation =
      input->struct_size >=
      offsetof(vulformer_generation_request, parent_continuation) +
          sizeof(input->parent_continuation);
  const auto retain_history = has_continuation ? input->retain_history : 0U;
  const auto parent_handle =
      has_continuation ? input->parent_continuation : nullptr;
  if (retain_history > 1 || (parent_handle && !retain_history))
    return invalid("continuation requires a boolean retention option");
  if (retain_history && !owner->params.retained_continuation_capacity)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "history retention is disabled");
  vulformer::RetainedContinuationStore::Handle parent_reference;
  if (parent_handle) {
    std::lock_guard handles_lock(handle_mutex);
    const auto found = continuations.find(parent_handle);
    if (found == continuations.end() || found->second.service.lock() != owner)
      return status(VULFORMER_STATUS_INVALID_HANDLE,
                    "continuation is missing or foreign");
    parent_reference = found->second.reference;
  }
  const bool streaming =
      input->output_mode == VULFORMER_GENERATION_STREAM_AND_RESULT;
  if (!streaming && input->output_mode != VULFORMER_GENERATION_RESULT_ONLY)
    return invalid("generation output mode is invalid");
  const auto logits_flag =
      input->struct_size >=
              offsetof(vulformer_generation_request, output_logits) +
                  sizeof(input->output_logits)
          ? input->output_logits
          : 0U;
  const auto prefill_logits_flag =
      input->struct_size >=
              offsetof(vulformer_generation_request, output_prefill_logits) +
                  sizeof(input->output_prefill_logits)
          ? input->output_prefill_logits
          : 0U;
  const bool capture_full_rows = logits_flag || prefill_logits_flag;
  const bool has_teacher_fields =
      input->struct_size >=
      offsetof(vulformer_generation_request, teacher_token_count) +
          sizeof(input->teacher_token_count);
  const auto *teacher_tokens =
      has_teacher_fields ? input->teacher_tokens : nullptr;
  const auto teacher_token_count =
      has_teacher_fields ? input->teacher_token_count : 0;
  if (logits_flag > 1 || prefill_logits_flag > 1 || (capture_full_rows && !streaming))
    return invalid("logit output requires streaming and a boolean option");
  if (capture_top_logits && (!streaming || capture_full_rows))
    return invalid("compact logit capture requires its own streaming mode");
  if ((teacher_token_count && !teacher_tokens) ||
      (!teacher_token_count && teacher_tokens))
    return invalid("teacher token pointer and count differ");
  if (teacher_token_count && !logits_flag)
    return invalid("teacher forcing requires logit output");
  if (teacher_token_count && !prepared_constraints.empty())
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "output constraints cannot be combined with evaluation "
                  "teacher forcing");
  const bool chat_input = input->input_kind == VULFORMER_GENERATION_INPUT_CHAT;
  const bool token_input =
      input->input_kind == VULFORMER_GENERATION_INPUT_TOKENS;
  if (input->input_kind != VULFORMER_GENERATION_INPUT_TEXT && !chat_input &&
      !token_input)
    return invalid("generation input kind is invalid");
  if (teacher_token_count && !token_input)
    return invalid("teacher forcing requires token input");
  const bool image_fields = input->struct_size >=
      offsetof(vulformer_generation_request, image_count) + sizeof(input->image_count);
  const auto *image_data = image_fields ? input->images : nullptr;
  const auto image_count = image_fields ? input->image_count : 0;
  if (measured_prompt_tokens && (!chat_input || image_count))
    return invalid("prompt measurement requires text-only CHAT input");
  if ((image_data == nullptr) != (image_count == 0))
    return invalid("CHAT image pointer and count differ");
  if (image_count && !chat_input)
    return invalid("images require CHAT input");
  if (image_count && !owner->model->chat_image_model)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "CHAT images require a Gemma 4 image projector");
  if (image_count && retain_history)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "CHAT images cannot use token-only retained history");
  if (image_count > owner->params.maximum_input_bytes / sizeof(vulformer_chat_image))
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "CHAT image metadata exceeds the service limit");
  const std::span<const vulformer_chat_image> images(image_data, image_count);
  auto remaining_image_bytes = owner->params.maximum_input_bytes;
  const vulformer_chat_image *previous_image = nullptr;
  for (const auto &image : images) {
    if (!valid_versioned_input(&image, sizeof(image)) ||
        image.message_index >= input->message_count || !image.width ||
        !image.height || !image.rgb.data ||
        (previous_image &&
         std::tie(image.message_index, image.text_byte_offset) <
             std::tie(previous_image->message_index, previous_image->text_byte_offset)))
      return invalid("CHAT image layout is invalid");
    const auto pixels = vulformer::checked::try_multiply(
        static_cast<std::uint64_t>(image.width),
        static_cast<std::uint64_t>(image.height));
    const auto bytes = pixels ? vulformer::checked::try_multiply(
                                    pixels.value(), std::uint64_t{3})
                              : pixels;
    if (!bytes || bytes.value() != image.rgb.size)
      return invalid("CHAT image bytes do not match its RGB8 dimensions");
    if (bytes.value() > remaining_image_bytes)
      return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                    "CHAT image bytes exceed the service limit");
    remaining_image_bytes -= bytes.value();
    previous_image = &image;
  }
  const auto thinking_mode =
      input->struct_size >=
              offsetof(vulformer_generation_request, chat_thinking_mode) +
                  sizeof(input->chat_thinking_mode)
          ? input->chat_thinking_mode
          : VULFORMER_CHAT_THINKING_ENABLED;
  if (thinking_mode != VULFORMER_CHAT_THINKING_ENABLED &&
      thinking_mode != VULFORMER_CHAT_THINKING_DISABLED)
    return invalid("CHAT thinking mode is invalid");
  if (!chat_input && thinking_mode != VULFORMER_CHAT_THINKING_ENABLED)
    return invalid("CHAT thinking mode requires CHAT input");
  if (chat_input && owner->params.maximum_message_count == 0)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "CHAT is disabled for this service");
  if (chat_input && !owner->chat_host)
    return status(VULFORMER_STATUS_NOT_READY,
                  "the service has no ready Templarity CHAT renderer");
  if (const auto supported = check_model_task(*owner->model, task_kind);
      supported.code != VULFORMER_STATUS_OK)
    return supported;
  const auto *tool_options = input->struct_size >=
      offsetof(vulformer_generation_request, tool_output) + sizeof(input->tool_output)
      ? input->tool_output : nullptr;
  const auto *request_catalog =
      input->struct_size >=
              offsetof(vulformer_generation_request, chat_tool_catalog) +
                  sizeof(input->chat_tool_catalog)
          ? input->chat_tool_catalog
          : nullptr;
  if (request_catalog && !chat_input)
    return invalid("chat_tool_catalog requires CHAT input");
  if (tool_options && !chat_input)
    return invalid("tool_output requires CHAT input");
  if (tool_options && (!owner->tool_binding() || !owner->tool_binding()->wire()))
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "tool_output requires a verified service tool profile");
  const auto *chat_wire = owner->tool_binding()
      ? owner->tool_binding()->output_wire(tool_options != nullptr) : nullptr;
  const bool separate_chat_reasoning =
      observe_chat_reasoning ||
      owner->model->kind ==
          vulformer::ProductionEngineModelKind::DiffusionGemma;
  const bool project_reasoning_only =
      separate_chat_reasoning && chat_input && !tool_options &&
      owner->model->exact_tokenizer && chat_wire &&
      !chat_wire->reasoning_open.empty();
  const bool project_chat_output = tool_options || project_reasoning_only;

  if (input->model_id.size > owner->params.maximum_model_id_bytes ||
      input->client_request_id.size >
          owner->params.maximum_client_request_id_bytes)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "generation identifier exceeds the service limit");
  const auto model_id = copy_view(input->model_id);
  const auto client_id = copy_view(input->client_request_id);
  if (!model_id || !client_id)
    return invalid("generation identifiers must be valid UTF-8 without NUL");
  const auto prefill_trace_mode =
      input->struct_size >=
              offsetof(vulformer_generation_request, prefill_trace) +
                  sizeof(input->prefill_trace)
          ? input->prefill_trace
          : 0U;
  const bool prefill_trace = prefill_trace_mode != 0;
  const auto prefill_trace_received_ns =
      input->struct_size >= offsetof(vulformer_generation_request,
                                     prefill_trace_received_ns) +
                                sizeof(input->prefill_trace_received_ns)
          ? input->prefill_trace_received_ns
          : 0;
  if (prefill_trace_mode > 2)
    return invalid("prefill trace flag is invalid");
  const auto pref_event = [&](const char *stage,
                              std::size_t tokens = 0) noexcept {
    if (!prefill_trace)
      return;
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
    vulformer::emit_diagnostic_printf(
        "PREF stage=%s steady_ns=%lld client=%s tokens=%zu\n",
                 stage, static_cast<long long>(now), client_id->c_str(),
                 tokens);
  };
  pref_event("native_submit_begin");
  if (!model_id->empty() && *model_id != owner->model->model_id)
    return status(VULFORMER_STATUS_NOT_FOUND,
                  "requested model ID is not served");

  vulformer_sampling_params sampling{};
  sampling.struct_size = sizeof(sampling);
  vulformer_sampling_params_init(&sampling);
  std::memcpy(&sampling, &input->sampling,
              std::min(input->sampling.struct_size, sizeof(sampling)));
  if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
      sampling.temperature < 0.0f || sampling.top_p <= 0.0f ||
      sampling.top_p > 1.0f || sampling.top_k < 0 || sampling.has_seed > 1 ||
      (sampling.stop_string_count && !sampling.stop_strings))
    return invalid("sampling parameters are malformed");
  if (sampling.stop_string_count > owner->params.maximum_stop_string_count)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "stop string count exceeds the service limit");
  for (std::size_t i = 0; i < sampling.stop_string_count; ++i) {
    if (sampling.stop_strings[i].size > owner->params.maximum_stop_string_bytes)
      return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                    "stop string exceeds the service limit");
    const auto stop = copy_view(sampling.stop_strings[i]);
    if (!stop)
      return invalid("stop string is invalid");
  }
  if ((sampling.max_new_tokens == 0) == (sampling.max_total_tokens == 0))
    return invalid(
        "exactly one of maximum new tokens and maximum total tokens must be "
        "nonzero");
  if (sampling.max_new_tokens > owner->params.maximum_completion_tokens)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "completion exceeds the service limit");
  if (sampling.max_total_tokens > owner->model->context_limit)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "total token budget exceeds the model context");
  if (sampling.stop_string_count != 0)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "stop strings are not implemented");
  vulformer::BasicSamplingPolicy effective_sampling;
  try {
    effective_sampling = vulformer::resolve_basic_sampling(
        sampling_overrides_from_c(sampling),
        sampling_overrides_from_c(owner->params.sampling_defaults),
        owner->model->sampling_defaults);
  } catch (const std::invalid_argument &error) {
    return invalid(error.what());
  }
  const bool has_message_details =
      input->struct_size >=
      offsetof(vulformer_generation_request, message_detail_count) +
          sizeof(input->message_detail_count);
  const auto *message_details =
      has_message_details ? input->message_details : nullptr;
  const auto message_detail_count =
      has_message_details ? input->message_detail_count : 0;
  if (!chat_input && (message_details || message_detail_count))
    return invalid("CHAT message details require CHAT input");

  const bool text_input = input->input_kind == VULFORMER_GENERATION_INPUT_TEXT;
  if ((text_input &&
       (input->prompt.size == 0 || input->message_count || input->messages ||
        input->token_count || input->tokens)) ||
      (chat_input &&
       (input->prompt.size || input->prompt.data || input->message_count == 0 ||
        !input->messages || input->token_count || input->tokens)) ||
      (!text_input && !chat_input &&
       (input->prompt.size || input->prompt.data || input->message_count ||
        input->messages || input->token_count == 0 || !input->tokens)))
    return invalid("generation input fields are not exclusive");

  std::vector<std::int64_t> prompt;
  std::vector<vulformer::DenseTransformerImageEmbedding> image_embeddings;
  std::optional<vulformer::ChatToolOutputPolicy> tool_policy;
  std::optional<std::set<int64_t>> tool_eos;
  bool initial_tool_reasoning = false;
  std::string tool_call_namespace;
  std::optional<std::vector<vulformer::TemplarityChatTool>> copied_catalog;
  try {
    if (request_catalog) {
      if (!valid_versioned_input(request_catalog, sizeof(*request_catalog)))
        return invalid(
            "CHAT request tool catalog has an invalid size or version");
      auto catalog_params = owner->params;
      catalog_params.chat_tools = request_catalog->tools;
      catalog_params.chat_tool_count = request_catalog->tool_count;
      copied_catalog.emplace(prepare_chat_tools(catalog_params));
    }
    const auto &catalog =
        copied_catalog ? *copied_catalog : owner->chat_tools();
    if (tool_options) {
      tool_policy.emplace(prepare_tool_output_policy(*tool_options, owner->params,
          thinking_mode == VULFORMER_CHAT_THINKING_ENABLED));
      tool_eos.emplace(owner->model->eos_token_ids);
      if (const auto token = owner->tool_binding()->tool_end()) tool_eos->insert(*token);
    }
    if (text_input) {
      if (input->prompt.size > owner->params.maximum_input_bytes)
        return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                      "text prompt exceeds the service limit");
      const auto text = copy_view(input->prompt);
      if (!text)
        return invalid("text prompt must be valid UTF-8 without NUL");
      std::vector<int> encoded;
      {
        pref_event("tokenize_begin");
        std::lock_guard tokenizer_lock(owner->tokenizer_mutex);
        encoded = owner->model->tokenizer->encode(*text, true, false);
        pref_event("tokenize_end", encoded.size());
      }
      prompt.assign(encoded.begin(), encoded.end());
    } else if (chat_input) {
      const auto messages = prepare_chat_messages(
          owner->params, *input, message_details, message_detail_count, images,
          owner->params.maximum_input_bytes - remaining_image_bytes);
      if (tool_policy) tool_call_namespace = vulformer::unused_chat_tool_call_namespace(messages);
      const auto selected_tools =
          tool_policy ? vulformer::select_chat_tools(catalog, *tool_policy)
                      : std::vector<vulformer::TemplarityChatTool>{};
      pref_event("template_begin", messages.size());
      const auto rendered = owner->chat_host->render(
          messages, thinking_mode == VULFORMER_CHAT_THINKING_ENABLED,
          tool_policy ? selected_tools : catalog);
      if (project_chat_output)
        initial_tool_reasoning = chat_wire->prompt_opens_reasoning(rendered.utf8);
      pref_event("template_end", rendered.utf8.size());
      std::vector<int> encoded;
      {
        pref_event("tokenize_begin");
        std::lock_guard tokenizer_lock(owner->tokenizer_mutex);
        encoded =
            owner->model->tokenizer->encode_chat_template(rendered.utf8, false);
        pref_event("tokenize_end", encoded.size());
      }
      if (images.empty())
        prompt.assign(encoded.begin(), encoded.end());
      else
        prepare_gemma4_chat_image_prompt(*owner, encoded, images, prompt,
                                         image_embeddings);
    } else {
      if (!vulformer::checked::try_multiply(input->token_count,
                                            sizeof(std::int64_t)) ||
          input->token_count > owner->params.maximum_prompt_tokens)
        return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                      "token input exceeds the service limit");
      prompt.assign(input->tokens, input->tokens + input->token_count);
    }
    if (prompt.empty())
      return invalid("generation prompt is empty");
    if (prompt.size() > owner->params.maximum_prompt_tokens)
      return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                    "prompt exceeds the service limit");
    if (sampling.max_total_tokens) {
      if (sampling.max_total_tokens <= prompt.size())
        return status(
            VULFORMER_STATUS_CAPACITY_EXCEEDED,
            "total token budget does not leave room for a completion token");
      sampling.max_new_tokens =
          sampling.max_total_tokens - static_cast<std::uint64_t>(prompt.size());
      if (sampling.max_new_tokens > owner->params.maximum_completion_tokens)
        return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                      "completion exceeds the service limit");
    }
    if (teacher_token_count != 0 &&
        teacher_token_count != sampling.max_new_tokens)
      return invalid("teacher token count must equal maximum new tokens");
    if (std::any_of(prompt.begin(), prompt.end(), [&](std::int64_t token) {
          return token < 0 ||
                 static_cast<std::uint64_t>(token) >=
                     owner->model->tokenizer_vocabulary_size ||
                 (owner->model->exact_tokenizer &&
                  !owner->model->tokenizer->contains_exact_token(
                      static_cast<int>(token)));
        }))
      return invalid("generation token is outside the validated vocabulary");
    std::vector<std::int64_t> prescribed_tokens;
    if (teacher_token_count) {
      prescribed_tokens.assign(teacher_tokens,
                               teacher_tokens + teacher_token_count);
      if (std::any_of(prescribed_tokens.begin(), prescribed_tokens.end(),
                      [&](std::int64_t token) {
                        return token < 0 ||
                               static_cast<std::uint64_t>(token) >=
                                   owner->model->tokenizer_vocabulary_size ||
                               (owner->model->exact_tokenizer &&
                                !owner->model->tokenizer->contains_exact_token(
                                    static_cast<int>(token)));
                      }))
        return invalid("teacher token is outside the validated vocabulary");
    }
    constexpr std::size_t tokens_per_page = 16;
    std::size_t cached_token_count = 0;
    try {
      cached_token_count =
          vulformer::cached_token_capacity_requirement(
              prompt.size(), static_cast<std::size_t>(sampling.max_new_tokens),
              tokens_per_page)
              .tokens;
    } catch (const std::overflow_error &) {
      return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                    "generation exceeds the model context");
    }
    if (cached_token_count > owner->model->context_limit)
      return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                    "generation exceeds the model context");
    const auto completion_tokens =
        vulformer::checked::try_narrow<std::size_t>(sampling.max_new_tokens);
    const auto retained_text =
        completion_tokens ? vulformer::checked::try_multiply(
                                owner->model->maximum_utf8_text_bytes_per_token,
                                completion_tokens.value())
                          : vulformer::checked::Result<std::size_t>::failure();
    if (!retained_text ||
        retained_text.value() > owner->params.maximum_retained_text_bytes)
      return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                    "decoded result exceeds retained text capacity");
    if (measured_prompt_tokens) {
      *measured_prompt_tokens = prompt.size();
      return status(VULFORMER_STATUS_OK);
    }
    const auto retained_text_capacity = retained_text.value();

    try {
      effective_sampling.seed =
          vulformer::RequestSamplerState(effective_sampling).effective_seed();
    } catch (const std::bad_alloc &) {
      return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                    "sampling seed preparation ran out of memory");
    } catch (const std::exception &) {
      return status(VULFORMER_STATUS_INTERNAL_ERROR,
                    "sampling seed entropy is unavailable");
    }

    auto state = std::make_shared<RequestState>();
    state->service = owner;
    state->task_kind = task_kind;
    state->request_id.reserve(kNativeRequestIdentityDigits);
    state->client_request_id = *client_id;
    state->prefill_trace = prefill_trace;
    state->model_id = owner->model->model_id;
    state->sampling = sampling;
    state->sampling.struct_size = sizeof(state->sampling);
    state->sampling.api_version = VULFORMER_API_VERSION;
    state->sampling.temperature = effective_sampling.temperature;
    state->sampling.top_p = effective_sampling.top_p;
    state->sampling.top_k = effective_sampling.top_k;
    state->sampling.has_seed = effective_sampling.seed.has_value() ? 1u : 0u;
    state->sampling.seed = effective_sampling.seed.value_or(0);
    state->sampling.explicit_fields = kBasicSamplingPresenceMask;
    state->sampling.stop_strings = nullptr;
    state->sampling.stop_string_count = 0;
    state->prompt_tokens = prompt;
    state->streaming = streaming;
    state->retain_request_chat_tools(std::move(copied_catalog));
    if (project_chat_output)
      state->prepare_tool_output(owner->tool_binding(),
          tool_policy ? tool_policy->maximum_calls : 0,
          initial_tool_reasoning, std::move(tool_call_namespace));
    if (tool_policy) {
      const vulformer::ChatToolOutputPolicy effective_policy{
          tool_policy->choice, tool_policy->named_tool, tool_policy->enabled_tools,
          tool_policy->maximum_calls, tool_policy->reasoning, initial_tool_reasoning};
      std::vector<vulformer::constraints::PreparedSelection> components;
      components.reserve(prepared_constraints.size() + 1);
      components.push_back(vulformer::prepare_chat_tool_constraint(
          *owner->tool_binding(), state->chat_tools(), effective_policy,
          *tool_eos, retained_text_capacity));
      for (const auto &component : prepared_constraints) components.push_back(component);
      prepared_constraints.swap(components);
    }
    state->prepared_result = std::make_shared<ResultState>();
    state->prepared_result->task_kind = task_kind;
    state->prepared_result->request_id.reserve(kNativeRequestIdentityDigits);
    state->prepared_result->model_id = owner->model->model_id;
    state->prepared_result->service = owner;
    if (owner->model->exact_tokenizer) {
      state->prepared_result->hf_text =
          std::make_shared<std::vector<char>>(retained_text_capacity);
    } else {
      state->prepared_result->text.reserve(retained_text_capacity);
    }
    state->prepared_result->generated_tokens.reserve(completion_tokens.value());
    if (owner->model->exact_tokenizer) {
      state->pending_text_delta.reserve(retained_text_capacity);
      if (project_chat_output) {
        const auto visible_controls = owner->tool_binding()->visible_controls(tool_options != nullptr);
        state->exact_decoder = owner->model->tokenizer->make_chat_decode_state(
            completion_tokens.value(), retained_text_capacity, visible_controls);
      } else {
        state->exact_decoder = owner->model->tokenizer->make_exact_decode_state(
            completion_tokens.value(), retained_text_capacity);
      }
    }
    if (!prepared_constraints.empty()) {
      const auto component_count = prepared_constraints.size();
      state->prepare_constraint_decoder(retained_text_capacity);
      auto tokenizer_key = owner->model->tokenizer->loaded_semantic_identity();
      if (tokenizer_key.empty())
        tokenizer_key = owner->model->model_key;
      auto constraint =
          std::make_unique<vulformer::constraints::RequestConstraint>(
              std::move(prepared_constraints),
              *owner->model->tokenizer,
              static_cast<std::size_t>(owner->model->vocabulary_size),
              completion_tokens.value(), owner->model->model_key,
              std::move(tokenizer_key), tool_eos ? *tool_eos : owner->model->eos_token_ids,
              owner->model->suppressed_token_ids, owner.get(),
              vulformer::constraints::DecoderBinding{
                  state.get(),
                  [](void *data, int token) {
                    return static_cast<RequestState *>(data)
                        ->preview_constraint_token(token);
                  },
                  [](void *data, int token) {
                    static_cast<RequestState *>(data)->commit_constraint_token(
                        token);
                  },
                  [](void *data) noexcept {
                    return static_cast<RequestState *>(data)
                        ->constraint_decoder_can_end();
                  },
                  [](void *data) noexcept {
                    return static_cast<RequestState *>(data)
                        ->constraint_decoder_generation();
                  },
                  [](void *data) {
                    return static_cast<RequestState *>(data)->prepare_constraint_candidates();
                  },
                  [](void *data, const vulformer::CanonicalCandidateVisitor &visitor) {
                    return static_cast<RequestState *>(data)->visit_constraint_candidates(visitor);
                  }});
      for (std::size_t i = 0; i < component_count; ++i) {
        vulformer_output_constraint_definition *created_definition = nullptr;
        const auto created =
            constraint->create_definition(i, &created_definition);
        if (created.code != VULFORMER_STATUS_OK)
          return constraint_status(*constraint);
        std::shared_ptr<const vulformer::constraints::Definition>
            definition_owner;
        {
          // O(1) average ownership transfer only. Provider state construction
          // and all user callbacks execute after this native handle lock is
          // released.
          std::lock_guard lock(handle_mutex);
          auto node = constraint_definitions.extract(created_definition);
          if (!node.empty())
            definition_owner = std::move(node.mapped());
        }
        if (!definition_owner)
          return invalid("output constraint factory returned an invalid owned "
                         "definition handle");
        constraint->retain_definition(std::move(definition_owner));
      }
      const auto initialized = constraint->initialize(
          owner->params.maximum_output_constraint_state_bytes,
          owner->params.maximum_output_constraint_callback_scratch_bytes,
          owner->params.maximum_output_constraint_definition_bytes);
      if (initialized.code != VULFORMER_STATUS_OK)
        return constraint_status(*constraint);
      state->retain_output_constraint(std::move(constraint));
      state->pending_text_delta.reserve(retained_text_capacity);
    }
    state->output_logits = capture_full_rows;
    state->output_top_logits = capture_top_logits;
    const auto captured_rows = logits_flag ? completion_tokens.value()
        : prefill_logits_flag ? std::size_t{1} : 0;
    if (captured_rows) {
      const auto vocabulary = vulformer::checked::try_narrow<std::size_t>(
          owner->model->vocabulary_size);
      if (!vocabulary)
        return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                      "logit vocabulary is not representable");
      const auto row_bytes =
          vulformer::checked::try_multiply(vocabulary.value(), sizeof(float));
      if (!row_bytes || !vulformer::checked::try_multiply(captured_rows, row_bytes.value()))
        return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                      "logit event storage overflows");
    }
    if (streaming) {
      if (!owner->params.stream_event_capacity_per_request)
        return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                      "stream event capacity is zero");
      const auto event_count = vulformer::checked::try_add(
          completion_tokens.value(), std::size_t{2});
      if (!event_count)
        return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                      "stream event capacity overflows");
      if (project_chat_output) {
        const auto prepared = state->prepare_tool_stream(retained_text_capacity, event_count.value());
        if (prepared.code) return prepared;
      }
      // One text event per generated token, one possible terminal UTF-8
      // replacement event, and one terminal event are prepared before
      // admission. A completed prefix is published immediately even when its
      // token leaves an incomplete suffix in the incremental decoder.
      state->prepared_events.reserve(event_count.value());
      state->prepared_event_nodes.reserve(event_count.value());
      state->event_ring.resize(static_cast<std::size_t>(
          owner->params.stream_event_capacity_per_request));
      state->pending_tokens.reserve(completion_tokens.value());
      const auto expanded_event_text_capacity = vulformer::checked::try_add(
          owner->model->maximum_utf8_text_bytes_per_token, std::size_t{3});
      if (!expanded_event_text_capacity)
        return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                      "stream event capacity overflows");
      const auto event_text_capacity = std::min(
          retained_text_capacity, expanded_event_text_capacity.value());
      state->pending_text_delta.reserve(owner->model->exact_tokenizer
                                            ? retained_text_capacity
                                            : event_text_capacity);
      for (std::size_t i = 0; i < event_count.value(); ++i) {
        auto event = std::make_shared<EventState>();
        if (i < captured_rows)
          event->logits.resize(owner->model->vocabulary_size);
        else if (state->output_top_logits && i < completion_tokens.value())
          event->top_logits = std::make_unique<vulformer::ChatTokenLogits>();
        if (!owner->model->exact_tokenizer)
          event->text_delta.reserve(event_text_capacity);
        event->handle =
            acquire_opaque_handle<vulformer_event>(next_event_handle);
        if (!event->handle)
          return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                        "opaque event handle identity is exhausted");
        EventRegistry prepared_event_entry;
        prepared_event_entry.emplace(event->handle, event);
        state->prepared_event_nodes.push_back(
            prepared_event_entry.extract(event->handle));
        state->prepared_events.push_back(std::move(event));
      }
    }
    return admit_native_request(state, std::move(prompt), out_request,
        [&](const std::vector<std::int64_t> &tokens,
            vulformer::ProductionEngineProgressObserver observer) {
      return owner->engine->submit_and_start_tokens(
        tokens,
        {static_cast<std::size_t>(sampling.max_new_tokens),
         tool_eos ? *tool_eos : owner->model->eos_token_ids, owner->model->suppressed_token_ids,
         (state->output_logits || state->output_top_logits)
             ? vulformer::GenerationLogitObserver{state.get(),
                                                  native_capture_logits,
                                                  !logits_flag && prefill_logits_flag}
             : vulformer::GenerationLogitObserver{},
         vulformer::GenerationTeacherForcing{std::move(prescribed_tokens)},
         retain_history != 0, parent_reference,
         "native:" + std::to_string(input->input_kind) + ":" +
             std::to_string(chat_input ? thinking_mode : 0),
         effective_sampling, prefill_trace_mode, prefill_trace_received_ns,
         state->output_constraint(), std::move(image_embeddings)},
        observer);
        });
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "generation request preparation ran out of memory");
  } catch (const vulformer::output_constraint_error &error) {
    return error.status();
  } catch (const std::invalid_argument &error) {
    return invalid(error.what());
  } catch (const vulformer::TemplarityChatError &error) {
    return templarity_status(error);
  } catch (...) {
    vulformer::process_fatal_invariant("native model service");
  }
}

vulformer_status_t VULFORMER_CALL vulformer_service_submit(
    vulformer_service *service, const vulformer_generation_request *input,
    vulformer_request **out_request) {
  return submit_generation(service, input, out_request, false);
}

vulformer_status_t VULFORMER_CALL
vulformer_request_cancel(vulformer_request *request) {
  auto owner = find_request(request);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "request handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(
          owner->service.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  {
    std::lock_guard lock(owner->mutex);
    if (request_is_terminal(*owner))
      return status(VULFORMER_STATUS_OK);
  }
  const auto cancelled = owner->service->engine->cancel(owner->engine_handle);
  if (cancelled == vulformer::ProductionEngineCancelStatus::InvalidHandle)
    return status(VULFORMER_STATUS_INVALID_HANDLE,
                  "request execution handle is invalid");
  if (cancelled == vulformer::ProductionEngineCancelStatus::AlreadyTerminal)
    return status(VULFORMER_STATUS_OK);
  {
    std::lock_guard lock(owner->mutex);
    if (!request_is_terminal(*owner))
      owner->cancelling = true;
    owner->changed.notify_all();
  }
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t VULFORMER_CALL
vulformer_request_wait(vulformer_request *request, std::uint64_t timeout_ms) {
  auto owner = find_request(request);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "request handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(
          owner->service.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  {
    std::lock_guard lock(owner->mutex);
    if (request_is_terminal(*owner))
      return status(VULFORMER_STATUS_OK);
    ++owner->active_waiters;
  }
  vulformer::ProductionEngineTimedWaitResult waited;
  if (timeout_ms == std::numeric_limits<std::uint64_t>::max()) {
    const auto value = owner->service->engine->wait(owner->engine_handle);
    waited.status =
        value.status == vulformer::ProductionEngineWaitStatus::Ready
            ? vulformer::ProductionEngineTimedWaitStatus::Ready
            : vulformer::ProductionEngineTimedWaitStatus::InvalidHandle;
    waited.result = value.result;
  } else {
    const auto maximum =
        static_cast<std::uint64_t>(std::chrono::milliseconds::max().count());
    waited = owner->service->engine->wait_for(
        owner->engine_handle,
        std::chrono::milliseconds(static_cast<std::chrono::milliseconds::rep>(
            std::min(timeout_ms, maximum))));
  }
  {
    std::lock_guard lock(owner->mutex);
    if (waited.status == vulformer::ProductionEngineTimedWaitStatus::Ready) {
      if (!waited.result || !request_is_terminal(*owner) || !owner->terminal ||
          owner->terminal != waited.result)
        vulformer::process_fatal_invariant("native model service");
    }
    --owner->active_waiters;
    owner->changed.notify_all();
  }
  switch (waited.status) {
  case vulformer::ProductionEngineTimedWaitStatus::Ready:
    return status(VULFORMER_STATUS_OK);
  case vulformer::ProductionEngineTimedWaitStatus::WouldBlock:
    return status(VULFORMER_STATUS_WOULD_BLOCK, "request is not terminal");
  case vulformer::ProductionEngineTimedWaitStatus::Timeout:
    return status(VULFORMER_STATUS_TIMEOUT, "request wait timed out");
  case vulformer::ProductionEngineTimedWaitStatus::InvalidHandle:
    return status(VULFORMER_STATUS_INVALID_HANDLE,
                  "request execution handle is invalid");
  }
  vulformer::process_fatal_invariant("native model service");
}

vulformer_status_t VULFORMER_CALL vulformer_request_get_info(
    const vulformer_request *request, vulformer_request_info *out) {
  auto owner = find_request(request);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "request handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(
          owner->service.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  if (!valid_versioned_output(out, kRequestInfoPrefix))
    return invalid("request info has an invalid structure size or version");
  (void)vulformer_request_wait(const_cast<vulformer_request *>(request), 0);
  std::lock_guard lock(owner->mutex);
  vulformer_request_info value{};
  value.struct_size = out->struct_size;
  value.api_version = VULFORMER_API_VERSION;
  value.task_kind = owner->task_kind;
  value.request_id = view(owner->request_id);
  value.client_request_id = view(owner->client_request_id);
  value.model_id = view(owner->model_id);
  if (owner->terminal && !request_is_terminal(*owner))
    vulformer::process_fatal_invariant("native model service");
  if (owner->result_taken && owner->terminal)
    vulformer::process_fatal_invariant("native model service");
  if (owner->terminal_observation) {
    value.state = owner->terminal_observation->state;
    value.finish_reason = owner->terminal_observation->finish_reason;
    value.terminal_status = owner->terminal_observation->status;
    value.generated_tokens = owner->terminal_observation->generated_tokens;
  } else {
    if (!owner->prepared_result)
      vulformer::process_fatal_invariant("native model service");
    value.state = VULFORMER_REQUEST_RUNNING;
    value.finish_reason = VULFORMER_FINISH_NONE;
    value.terminal_status = status(VULFORMER_STATUS_OK);
    value.generated_tokens = owner->prepared_result->generated_tokens.size();
  }
  value.cancelling = owner->cancelling ? 1u : 0u;
  std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t VULFORMER_CALL vulformer_request_get_effective_sampling(
    const vulformer_request *request, vulformer_sampling_params *out) {
  auto owner = find_request(request);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "request handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(
          owner->service.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  if (!valid_versioned_output(out, kSamplingPrefix))
    return invalid("sampling output has an invalid structure size or version");
  if (owner->task_kind == VULFORMER_TASK_EMBEDDING ||
      owner->task_kind == VULFORMER_TASK_RERANKING)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "numerical task requests do not sample tokens");
  std::lock_guard lock(owner->mutex);
  auto value = owner->sampling;
  value.struct_size = out->struct_size;
  std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t VULFORMER_CALL vulformer_request_take_result(
    vulformer_request *request, vulformer_result **out_result) {
  if (!out_result)
    return invalid("result output is null");
  *out_result = nullptr;
  auto owner = find_request(request);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "request handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(
          owner->service.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  std::unique_lock service_lock(owner->service->mutex);
  std::unique_lock lock(owner->mutex);
  if (owner->result_taken)
    return status(VULFORMER_STATUS_NOT_FOUND,
                  "request result was already transferred");
  if (!request_is_terminal(*owner)) {
    lock.unlock();
    const auto wait_status = vulformer_request_wait(request, 0);
    if (wait_status.code != VULFORMER_STATUS_OK)
      return wait_status;
    lock.lock();
  }
  owner->changed.wait(lock, [&] { return owner->active_waiters == 0; });
  auto result = owner->prepared_result;
  if (!result || !owner->prepared_result_node || !owner->result_handle)
    vulformer::process_fatal_invariant("native model service");
  const std::string_view result_text =
      result->hf_text
          ? std::string_view(result->hf_text->data(), result->hf_text_size)
          : std::string_view(result->text);
  if (!valid_utf8(result_text) ||
      result_text.size() > owner->service->params.maximum_retained_text_bytes) {
    const std::array facts{
        vulformer::ProcessFatalContextValue{"request", owner->identity},
        vulformer::ProcessFatalContextValue{"utf8", vulformer::text::utf8::validate(result_text)},
        vulformer::ProcessFatalContextValue{"embedded_nul", result_text.find('\0') != std::string_view::npos},
        vulformer::ProcessFatalContextValue{"text_bytes", result_text.size()},
        vulformer::ProcessFatalContextValue{"limit", owner->service->params.maximum_retained_text_bytes}};
    vulformer::process_fatal_invariant_with_context("native result text", facts);
  }
  const auto expected_terminal = owner->terminal;
  auto *result_handle = owner->result_handle;

  lock.unlock();
  const auto synchronized = owner->service->engine->wait(owner->engine_handle);
  if (synchronized.status != vulformer::ProductionEngineWaitStatus::Ready ||
      !synchronized.result || synchronized.result != expected_terminal)
    vulformer::process_fatal_invariant("native model service");
  const auto taken =
      owner->service->engine->take_result(std::move(owner->engine_handle));
  if (taken.status != vulformer::ProductionEngineTakeStatus::Taken ||
      !taken.result || taken.result != expected_terminal)
    vulformer::process_fatal_invariant("native model service");
  lock.lock();
  if (owner->result_taken || owner->prepared_result != result ||
      owner->terminal != synchronized.result)
    vulformer::process_fatal_invariant("native model service");
  {
    std::lock_guard handles_lock(handle_mutex);
    if (!results.insert(std::move(owner->prepared_result_node)).inserted)
      vulformer::process_fatal_invariant("native model service");
  }
  owner->prepared_result.reset();
  owner->terminal.reset();
  owner->exact_decoder.reset();
  owner->result_handle = nullptr;
  owner->result_taken = true;
  if (!owner->streaming || owner->terminal_event_consumed)
    owner->service->requests.erase(owner->identity);
  *out_result = result_handle;
  return status(VULFORMER_STATUS_OK);
}

void VULFORMER_CALL vulformer_request_free(vulformer_request *request) {
  if (!request)
    return;
  std::shared_ptr<RequestState> owner;
  {
    std::lock_guard lock(handle_mutex);
    const auto found = requests.find(request);
    if (found == requests.end())
      return;
    owner = found->second;
    if (vulformer::constraints::RequestConstraint::callback_active_for(
            owner->service.get()))
      vulformer::process_fatal_invariant(
          "constraint callback freed its request");
    requests.erase(found);
  }
  bool releasable = false;
  bool resume = false;
  {
    std::lock_guard lock(owner->mutex);
    owner->public_released = true;
    if (owner->streaming && !owner->terminal_event_consumed) {
      owner->stream_discarded = true;
      resume = owner->blocked_event.has_value() && !request_is_terminal(*owner);
      if (owner->blocked_event) {
        commit_pending_text_locked(
            *owner, *owner->prepared_events[*owner->blocked_event]);
      } else if (!owner->pending_tokens.empty()) {
        auto &result = *owner->prepared_result;
        if (owner->pending_tokens.size() >
            result.generated_tokens.capacity() - result.generated_tokens.size())
          vulformer::process_fatal_invariant("native model service");
        result.generated_tokens.insert(result.generated_tokens.end(),
                                       owner->pending_tokens.begin(),
                                       owner->pending_tokens.end());
      }
      owner->event_count = 0;
      owner->event_head = 0;
      owner->blocked_event.reset();
      owner->pending_terminal_event.reset();
      owner->pending_tokens.clear();
      owner->pending_text_delta.clear();
      for (auto &event : owner->prepared_events)
        event.reset();
      for (auto &node : owner->prepared_event_nodes)
        node = {};
    }
    releasable = owner->result_taken;
    owner->changed.notify_all();
  }
  if (resume)
    owner->service->engine->resume_progress(owner->engine_handle);
  if (releasable) {
    std::lock_guard service_lock(owner->service->mutex);
    owner->service->requests.erase(owner->identity);
  }
}

vulformer_status_t VULFORMER_CALL vulformer_request_next_event(
    vulformer_request *request, std::uint64_t timeout_ms,
    vulformer_event **out_event) {
  if (!out_event)
    return invalid("event output is null");
  *out_event = nullptr;
  auto owner = find_request(request);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "request handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(
          owner->service.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  bool resume = false;
  // Ring transfer is O(1); retiring a blocked event also performs O(B*K + D)
  // prepared typed projection (new bytes/name candidates/derived bytes).
  // Insertion briefly nests handle_mutex for O(log E) over live event handles.
  // Consumer notification waits release this mutex; engine resume is outside it.
  std::unique_lock lock(owner->mutex);
  if (!owner->streaming)
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "request has no event stream");
  if (owner->event_consumer_active)
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "request already has an active event consumer");
  owner->event_consumer_active = true;
  const auto release_consumer = [&] {
    owner->event_consumer_active = false;
    owner->changed.notify_all();
  };
  const auto ready = [&] {
    return owner->event_count != 0 || owner->terminal_event_consumed ||
           owner->stream_discarded;
  };
  if (!ready()) {
    if (timeout_ms == 0) {
      release_consumer();
      return status(VULFORMER_STATUS_WOULD_BLOCK, "request event is not ready");
    }
    // Publish entry into the existing wait before releasing the mutex, so
    // lifecycle tests can order cancellation/release after an active consumer.
    owner->changed.notify_all();
    if (timeout_ms == std::numeric_limits<std::uint64_t>::max()) {
      owner->changed.wait(lock, ready);
    } else {
      const auto maximum =
          static_cast<std::uint64_t>(std::chrono::milliseconds::max().count());
      const auto timeout =
          std::chrono::milliseconds(static_cast<std::chrono::milliseconds::rep>(
              std::min(timeout_ms, maximum)));
      if (!owner->changed.wait_for(lock, timeout, ready)) {
        release_consumer();
        return status(VULFORMER_STATUS_TIMEOUT, "request event wait timed out");
      }
    }
  }
  if (owner->event_count == 0) {
    release_consumer();
    return status(VULFORMER_STATUS_END_OF_STREAM, "request event stream ended");
  }
  const auto index = owner->event_ring[owner->event_head];
  owner->event_head = (owner->event_head + 1) % owner->event_ring.size();
  --owner->event_count;
  auto event = owner->prepared_events[index];
  if (!event || !owner->prepared_event_nodes[index])
    vulformer::process_fatal_invariant("native model service");
  {
    std::lock_guard handles_lock(handle_mutex);
    if (!events.insert(std::move(owner->prepared_event_nodes[index])).inserted)
      vulformer::process_fatal_invariant("native model service");
  }
  owner->prepared_events[index].reset();
  if (event->kind == VULFORMER_EVENT_TERMINAL)
    owner->terminal_event_consumed = true;

  if (owner->blocked_event) {
    const auto blocked = *owner->blocked_event;
    if (!request_is_terminal(*owner))
      commit_pending_text_locked(*owner, *owner->prepared_events[blocked]);
    enqueue_event_locked(*owner, blocked);
    owner->blocked_event.reset();
    resume = !request_is_terminal(*owner);
  } else if (owner->pending_terminal_event) {
    enqueue_event_locked(*owner, *owner->pending_terminal_event);
    owner->pending_terminal_event.reset();
  }
  *out_event = event->handle;
  release_consumer();
  lock.unlock();
  if (resume) {
    bool held = false;
    {
      std::lock_guard service_lock(owner->service->mutex);
      held = owner->service->test_hold_progress_resume;
    }
    if (!held)
      owner->service->engine->resume_progress(owner->engine_handle);
  }
  if (event->kind == VULFORMER_EVENT_TERMINAL) {
    bool releasable = false;
    {
      std::lock_guard owner_lock(owner->mutex);
      releasable = owner->result_taken;
    }
    if (releasable) {
      std::lock_guard service_lock(owner->service->mutex);
      owner->service->requests.erase(owner->identity);
    }
  }
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t VULFORMER_CALL vulformer_event_get_info(
    const vulformer_event *event, vulformer_event_info *out) {
  auto owner = find_event(event);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "event handle is invalid");
  if (!valid_versioned_output(out, kEventInfoPrefix))
    return invalid("event info has an invalid structure size or version");
  vulformer_event_info value{};
  value.struct_size = out->struct_size;
  value.api_version = VULFORMER_API_VERSION;
  value.kind = owner->kind;
  value.sequence_number = owner->sequence_number;
  value.text_delta = owner->hf_text
                         ? vulformer_string_view{owner->hf_text->data() +
                                                     owner->hf_text_offset,
                                                 owner->hf_text_size}
                         : view(owner->text_delta);
  value.completion_token_delta = owner->completion_token_delta;
  value.terminal_state = owner->terminal_state;
  value.finish_reason = owner->finish_reason;
  value.usage = owner->usage;
  value.terminal_status = owner->terminal_status;
  if (owner->kind == VULFORMER_EVENT_LOGITS) {
    value.logits = owner->logits.data();
    value.logit_count = owner->logits.size();
    value.generation_step = owner->generation_step;
    value.logit_position = owner->logit_position;
    value.selected_token = owner->selected_token;
  }
  if (const auto *projection = owner->tool_result()) projection->describe(value);
  owner->describe_tool_fragments(value);
  std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
  return status(VULFORMER_STATUS_OK);
}

void VULFORMER_CALL vulformer_event_free(vulformer_event *event) {
  if (!event)
    return;
  // O(log E) registry removal. Last-owner retirement can also deallocate raw,
  // final JSON and derived fragment backing here; allocator cost is unmeasured.
  // Fragment retirement calls no service/decoder/worker or user callbacks.
  std::lock_guard lock(handle_mutex);
  const auto found = events.find(event);
  if (found != events.end())
    events.erase(found);
}

vulformer_status_t VULFORMER_CALL vulformer_result_get_info(
    const vulformer_result *result, vulformer_result_info *out) {
  auto owner = find_result(result);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "result handle is invalid");
  if (!valid_versioned_output(out, kResultInfoPrefix))
    return invalid("result info has an invalid structure size or version");
  vulformer_result_info value{};
  value.struct_size = out->struct_size;
  value.api_version = VULFORMER_API_VERSION;
  value.task_kind = owner->task_kind;
  value.request_id = view(owner->request_id);
  value.model_id = view(owner->model_id);
  value.terminal_state = owner->terminal_state;
  value.finish_reason = owner->finish_reason;
  value.text = owner->hf_text ? vulformer_string_view{owner->hf_text->data(),
                                                      owner->hf_text_size}
                              : view(owner->text);
  value.generated_tokens = owner->generated_tokens.data();
  value.generated_token_count = owner->generated_tokens.size();
  value.reused_prompt_tokens = owner->reused_prompt_tokens;
  value.usage = owner->usage;
  value.terminal_status = owner->terminal_status;
  if (const auto *projection = owner->tool_result()) projection->describe(value);
  std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
  return status(VULFORMER_STATUS_OK);
}

// Result consumption and continuation lifetime are independent. The service
// lock serializes publication with Close, and the handle monitor guards
// aliases.
vulformer_status_t VULFORMER_CALL vulformer_result_get_continuation(
    const vulformer_result *result, vulformer_continuation **out) {
  if (!out)
    return invalid("continuation output is null");
  *out = nullptr;
  try {
    auto value = find_result(result);
    if (!value)
      return status(VULFORMER_STATUS_INVALID_HANDLE,
                    "result handle is invalid");
    auto service = value->service.lock();
    if (!service || !value->continuation)
      return status(VULFORMER_STATUS_INVALID_STATE,
                    "result has no retained continuation");
    std::lock_guard service_lock(service->mutex);
    // Withdrawal only stops new submissions. An admitted result still
    // owes its continuation to the original reader during drain. Native
    // Close withdraws all references, including across a blocked retry.
    // These phases change together under the same service lock.
    if (service->close_in_progress || service->cleanup_blocked || service->closed)
      return status(VULFORMER_STATUS_INVALID_STATE,
                    "service admission is closed");
    std::lock_guard handles_lock(handle_mutex);
    if (!results.contains(result))
      return status(VULFORMER_STATUS_INVALID_HANDLE, "result was released");
    if (value->public_continuation) {
      if (!continuations.contains(value->public_continuation))
        return status(VULFORMER_STATUS_INVALID_HANDLE,
                      "continuation was released");
    } else {
      auto handle = acquire_opaque_handle<vulformer_continuation>(
          next_continuation_handle);
      if (!handle)
        return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                      "continuation identity exhausted");
      continuations.emplace(handle,
                            ContinuationState{service, value->continuation});
      value->public_continuation = handle;
    }
    *out = value->public_continuation;
    return status(VULFORMER_STATUS_OK);
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "continuation handle allocation failed");
  }
}

// Withdraw first, then release physical ownership outside the handle monitor.
void VULFORMER_CALL
vulformer_continuation_free(vulformer_continuation *handle) {
  ContinuationState reference;
  {
    std::lock_guard lock(handle_mutex);
    const auto found = continuations.find(handle);
    if (found == continuations.end())
      return;
    reference = std::move(found->second);
    continuations.erase(found);
  }
  if (auto service = reference.service.lock())
    service->engine->release_continuation(reference.reference);
}

void VULFORMER_CALL vulformer_result_free(vulformer_result *result) {
  if (!result)
    return;
  ResultRegistry::node_type retired;
  {
    std::lock_guard lock(handle_mutex);
    retired = results.extract(result);
  }
  // Until export, this result is the sole public owner of its retained KV.
  // Drive coordinator cleanup only after dropping the handle-registry lock.
  if (retired && retired.mapped()->continuation &&
      !retired.mapped()->public_continuation) {
    if (auto service = retired.mapped()->service.lock())
      service->engine->release_continuation(retired.mapped()->continuation);
  }
}

vulformer_status_t VULFORMER_CALL vulformer_service_get_admission_info(
    const vulformer_service *service, vulformer_service_admission_info *out) {
  auto owner = find_service(service);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "service handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(owner.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  if (!valid_versioned_output(out, sizeof(*out)))
    return invalid("admission info has an invalid size or version");
  if (owner->task_kind != VULFORMER_TASK_TEXT_GENERATION)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "admission settings require a generation service");
  const auto admission = try_observe_service_admission(*owner);
  if (!admission)
    return status(VULFORMER_STATUS_WOULD_BLOCK,
                  "generation admission metadata is busy");
  const vulformer_service_admission_info value{
      out->struct_size, VULFORMER_API_VERSION, admission->target,
      admission->effective_limit, admission->allocated_capacity,
      admission->in_use};
  std::memcpy(out, &value, sizeof(value));
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t VULFORMER_CALL vulformer_service_set_admission_limit(
    vulformer_service *service, std::uint64_t limit) {
  auto owner = find_service(service);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "service handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(owner.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  if (owner->task_kind != VULFORMER_TASK_TEXT_GENERATION)
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "admission settings require a generation service");
  const bool automatic = has_dynamic_execution_slots(owner->params);
  if (!automatic && !limit)
    return invalid("admission limit must be positive");
  const auto represented = vulformer::checked::try_narrow<std::size_t>(automatic ? 0 : limit);
  if (!represented || (!automatic && limit > owner->params.active_request_capacity))
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "admission limit exceeds allocated request capacity");
  const auto changed = owner->engine->set_admission_limit(represented.value());
  if (changed == vulformer::ProductionEngineSubmitStatus::Closing)
    return status(VULFORMER_STATUS_INVALID_STATE, "service admission is closed");
  if (changed == vulformer::ProductionEngineSubmitStatus::WouldBlock)
    return status(VULFORMER_STATUS_WOULD_BLOCK, "execution slot retirement is in progress");
  if (changed == vulformer::ProductionEngineSubmitStatus::CapacityExceeded)
    return status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                  "admission limit exceeds allocated request capacity");
  if (changed == vulformer::ProductionEngineSubmitStatus::InvalidInput)
    return invalid("admission limit is below the configured diagnostic cohort size");
  return status(VULFORMER_STATUS_OK);
}

vulformer_status_t VULFORMER_CALL vulformer_service_get_info(
    const vulformer_service *service, vulformer_service_info *out) {
  constexpr std::size_t prefix =
      offsetof(vulformer_service_info, retained_results) +
      sizeof(vulformer_service_info::retained_results);
  try {
    auto owner = find_service(service);
    if (!owner)
      return status(VULFORMER_STATUS_INVALID_HANDLE,
                    "service handle is invalid");
    if (vulformer::constraints::RequestConstraint::callback_active_for(
            owner.get()))
      return status(VULFORMER_STATUS_INVALID_STATE,
                    "output constraint callback cannot reenter its service");
    if (!valid_versioned_output(out, prefix))
      return invalid("service info has an invalid structure size or version");
    std::lock_guard lock(owner->mutex);
    vulformer_service_info value{};
    value.struct_size = out->struct_size;
    value.api_version = VULFORMER_API_VERSION;
    value.lifecycle =
        owner->closed ? VULFORMER_SERVICE_CLOSED
                      : (owner->admission_closed ? VULFORMER_SERVICE_CLOSING
                                                 : VULFORMER_SERVICE_RUNNING);
    value.admission_enabled =
        owner->admission_closed || owner->closed ? 0u : 1u;
    value.ready = owner->admission_closed || owner->closed ? 0u : 1u;
    value.cleanup_blocked = owner->cleanup_blocked ? 1u : 0u;
    value.model_count = 1;
    if (owner->engine) {
      const auto snapshot = owner->engine->snapshot();
      value.active_requests = snapshot.submitted + snapshot.executing;
      value.admitted_requests = snapshot.service.admitted_requests;
      value.prefill_tokens = snapshot.service.prefill_tokens;
      value.generated_tokens = snapshot.service.generated_tokens;
      value.retained_results = snapshot.retained_results;
      const auto &memory = snapshot.memory;
      value.memory_snapshot_available = memory.host_kv_available ||
                                                memory.device_available ||
                                                memory.weight_source_available
                                            ? 1u
                                            : 0u;
      value.weight_source_available = memory.weight_source_available ? 1u : 0u;
      value.host_kv_memory_available = memory.host_kv_available ? 1u : 0u;
      value.device_memory_available = memory.device_available ? 1u : 0u;
      value.device_weight_breakdown_available =
          memory.device_weight_breakdown_available ? 1u : 0u;
      value.device_workspace_available =
          memory.device_workspace_available ? 1u : 0u;
      value.staging_capacity_available =
          memory.staging_capacity_available ? 1u : 0u;
      value.device_peak_available = memory.device_peak_available ? 1u : 0u;
      value.kv_residency_available = memory.kv_residency_available ? 1u : 0u;
      value.device_live_allocation_bytes = memory.device_live_allocation_bytes;
      value.device_peak_allocation_bytes = memory.device_peak_allocation_bytes;
      value.fixed_pool_allocation_bytes = memory.fixed_pool_allocation_bytes;
      value.fixed_pool_free_pages = memory.fixed_pool_free_pages;
      value.fixed_pool_reserved_pages = memory.fixed_pool_reserved_pages;
      value.fixed_pool_occupied_pages = memory.fixed_pool_occupied_pages;
      value.fixed_pool_retiring_pages = memory.fixed_pool_retiring_pages;
      value.gpu_only_default_total_tokens =
          memory.gpu_only_default_total_tokens;
      value.resident_gpu_kv_pages = memory.resident_gpu_kv_pages;
      value.resident_cpu_kv_pages = memory.resident_cpu_kv_pages;
      value.resident_gpu_kv_layers = memory.resident_gpu_kv_layers;
      value.resident_cpu_kv_layers = memory.resident_cpu_kv_layers;
      value.resident_cpu_kv_model_layers =
          memory.resident_cpu_kv_model_layers;
      value.active_cpu_kv_model_layers =
          memory.active_cpu_kv_model_layers;
      value.kv_demotion_bytes = memory.kv_demotion_bytes;
      value.kv_promotion_bytes = memory.kv_promotion_bytes;
      value.kv_evacuation_bytes = memory.kv_evacuation_bytes;
      value.weight_reload_bytes = memory.weight_reload_bytes;
      value.weight_to_kv_transitions = memory.weight_to_kv_transitions;
      value.weight_source_bytes = memory.weight_source_bytes;
      value.host_kv_allocated_bytes = memory.host_kv_allocated_bytes;
      value.resident_cpu_kv_bytes = memory.host_kv_allocated_bytes +
                                   snapshot.service.resident_adaptive_cpu_kv_bytes;
      value.host_kv_capacity_bytes = memory.host_kv_capacity_bytes;
      value.device_model_bytes = memory.device_model_bytes;
      value.device_weight_bytes = memory.device_weight_bytes;
      value.device_immutable_auxiliary_bytes =
          memory.device_immutable_auxiliary_bytes;
      value.device_shared_workspace_bytes =
          memory.device_shared_workspace_bytes;
      value.device_request_workspace_bytes =
          memory.device_request_workspace_bytes;
      value.device_peak_request_workspace_bytes =
          memory.device_peak_request_workspace_bytes;
      value.device_maximum_request_workspace_bytes =
          memory.device_maximum_request_workspace_bytes;
      value.device_transient_capacity_bytes =
          memory.device_transient_capacity_bytes;
      value.device_staging_capacity_bytes =
          memory.device_staging_capacity_bytes;
      value.host_staging_capacity_bytes = memory.host_staging_capacity_bytes;
      value.device_construction_peak_bytes =
          memory.device_construction_peak_bytes;
      value.device_execution_peak_bytes = memory.device_execution_peak_bytes;
      value.selected_activation_transfer_available =
          memory.selected_activation_transfer_available ? 1u : 0u;
      value.selected_activation_d2h_operations =
          memory.selected_activation_d2h_operations;
      value.selected_activation_d2h_bytes =
          memory.selected_activation_d2h_bytes;
      value.selected_activation_h2d_operations =
          memory.selected_activation_h2d_operations;
      value.selected_activation_h2d_bytes =
          memory.selected_activation_h2d_bytes;
      value.expert_selected_d2h_operations =
          memory.expert_selected_d2h_operations;
      value.expert_selected_d2h_bytes = memory.expert_selected_d2h_bytes;
      value.expert_selected_h2d_operations =
          memory.expert_selected_h2d_operations;
      value.expert_selected_h2d_bytes = memory.expert_selected_h2d_bytes;
      value.expert_contribution_d2h_operations =
          memory.expert_contribution_d2h_operations;
      value.expert_contribution_d2h_bytes =
          memory.expert_contribution_d2h_bytes;
      value.expert_merged_h2d_operations = memory.expert_merged_h2d_operations;
      value.expert_merged_h2d_bytes = memory.expert_merged_h2d_bytes;
      const auto &fast = snapshot.service.fast_execution;
      value.fast_execution_available =
          snapshot.service.fast_execution_available ? 1u : 0u;
      value.fast_whole_token_rounds = fast.whole_token_rounds;
      value.fast_whole_token_member_steps = fast.whole_token_member_steps;
      value.fast_segment_cpu_visits = fast.segment_cpu_visits;
      value.fast_segment_gpu_visits = fast.segment_gpu_visits;
      value.fast_segment_phase_reuses = fast.segment_phase_reuses;
      value.fast_ordinary_gpu_decode_layer_visits =
          fast.ordinary_gpu_decode_layer_visits;
      value.fast_direct_program_builds = fast.direct_program_builds;
      value.fast_direct_program_hits = fast.direct_program_hits;
      value.fast_direct_program_invalidations =
          fast.direct_program_invalidations;
      value.fast_segment_phase_invalidations = fast.segment_phase_invalidations;
      value.request_owned_prefill_layer_rows =
          snapshot.service.request_owned_prefill_layer_rows;
      value.compiled_prefill_layer_rows =
          snapshot.service.compiled_prefill_layer_rows;
    }
    std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
    return status(VULFORMER_STATUS_OK);
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "service information ran out of memory");
  } catch (...) {
    vulformer::process_fatal_invariant("native model service");
  }
}

vulformer_status_t VULFORMER_CALL vulformer_service_get_gpu_command_cache_info(
    const vulformer_service *service, std::size_t gpu_owner_index,
    vulformer_gpu_command_cache_info *out) {
  constexpr auto prefix = offsetof(vulformer_gpu_command_cache_info, hits) +
                          sizeof(vulformer_gpu_command_cache_info::hits);
  try {
    auto owner = find_service(service);
    if (!owner)
      return status(VULFORMER_STATUS_INVALID_HANDLE, "service handle is invalid");
    if (!valid_versioned_output(out, prefix))
      return invalid("GPU command cache output has invalid size or version");
    if (vulformer::constraints::RequestConstraint::callback_active_for(owner.get()))
      return status(VULFORMER_STATUS_INVALID_STATE,
                    "output constraint callback cannot reenter its service");
    std::lock_guard lock(owner->mutex);
    const auto pools = owner->engine
        ? owner->engine->snapshot().service.device_fixed_pools
        : std::vector<vulformer::ProductionServiceSnapshot::DeviceFixedPool>{};
    if (gpu_owner_index >= pools.size())
      return invalid("GPU command cache owner index is out of range");
    const auto &pool = pools[gpu_owner_index];
    vulformer_gpu_command_cache_info value{};
    value.struct_size = out->struct_size;
    value.api_version = VULFORMER_API_VERSION;
    value.available = pool.command_cache_available;
    value.lookups = pool.command_cache_lookups;
    value.hits = pool.command_cache_hits;
    value.misses = pool.command_cache_misses;
    value.insertions = pool.command_cache_insertions;
    value.evictions = pool.command_cache_evictions;
    std::memcpy(out, &value, std::min(out->struct_size, sizeof(value)));
    return status(VULFORMER_STATUS_OK);
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "GPU command cache information ran out of memory");
  } catch (...) {
    vulformer::process_fatal_invariant("native GPU command cache information");
  }
}

void VULFORMER_CALL
vulformer_gpu_kv_pool_info_init(vulformer_gpu_kv_pool_info *entry) {
  if (!entry)
    return;
  const auto declared =
      entry->struct_size == 0 ? sizeof(*entry) : entry->struct_size;
  vulformer_gpu_kv_pool_info value{};
  value.struct_size = declared;
  value.api_version = VULFORMER_API_VERSION;
  std::memcpy(entry, &value, std::min(declared, sizeof(value)));
}

// Validate every output before the periodic reporter advances workspace peaks.
// Ordinary observers share the same copy path without consuming the interval.
static vulformer_status_t gpu_kv_pool_report(
    const vulformer_service *service, vulformer_gpu_kv_pool_info *entries,
    std::size_t entry_capacity, std::size_t *required_count, bool consume) {
  constexpr std::size_t prefix =
      offsetof(vulformer_gpu_kv_pool_info, retiring_pages) +
      sizeof(vulformer_gpu_kv_pool_info::retiring_pages);
  try {
    auto owner = find_service(service);
    if (!owner)
      return status(VULFORMER_STATUS_INVALID_HANDLE,
                    "service handle is invalid");
    if (vulformer::constraints::RequestConstraint::callback_active_for(
            owner.get()))
      return status(VULFORMER_STATUS_INVALID_STATE,
                    "output constraint callback cannot reenter its service");
    if (!required_count || (!entries && entry_capacity))
      return invalid("GPU KV pool output is invalid");
    std::lock_guard lock(owner->mutex);
    const auto pools =
        owner->engine
            ? owner->engine->snapshot().service.device_fixed_pools
            : std::vector<
                  vulformer::ProductionServiceSnapshot::DeviceFixedPool>{};
    *required_count = pools.size();
    if (!entries)
      return status(VULFORMER_STATUS_OK);
    if (entry_capacity < pools.size())
      return status(VULFORMER_STATUS_BUFFER_TOO_SMALL,
                    "GPU KV pool entry capacity is too small");
    for (std::size_t index = 0; index < pools.size(); ++index)
      if (!valid_versioned_output(&entries[index], prefix))
        return invalid("GPU KV pool entry has invalid version");
    const auto usage = owner->engine
        ? owner->engine->attention_workspace_usage(consume)
        : std::vector<vulformer::AttentionWorkspaceUsage>{};
    if (!usage.empty() && usage.size() != pools.size())
      vulformer::process_fatal_invariant("GPU workspace owner order differs from pool inventory");
    for (std::size_t index = 0; index < pools.size(); ++index) {
      vulformer_gpu_kv_pool_info value{};
      value.struct_size = entries[index].struct_size;
      value.api_version = VULFORMER_API_VERSION;
      value.owner_index = index;
      const auto &pool = pools[index];
      const auto name_bytes =
          std::min(pool.device_name.size(), sizeof(value.device_name) - 1);
      std::memcpy(value.device_name, pool.device_name.data(), name_bytes);
      value.physical_bytes = pool.pool.physical_bytes;
      value.free_pages = pool.pool.free_pages;
      value.reserved_pages = pool.pool.reserved_pages;
      value.occupied_pages = pool.pool.occupied_pages;
      value.retiring_pages = pool.pool.retiring_pages;
      value.capacity_bytes = pool.pool.usage.capacity_bytes - pool.pool.usage.unavailable_bytes;
      value.free_bytes = pool.pool.usage.free_bytes;
      value.reserved_bytes = pool.pool.usage.reserved_bytes;
      value.occupied_bytes = pool.pool.usage.occupied_bytes;
      value.retiring_bytes = pool.pool.usage.retirement_pending_bytes;
      value.execution_workspace_bytes = pool.pool.usage.execution_workspace_bytes;
      // Current byte states share the pool ledger capture. The separate
      // interval read consumes only the peak, after any intervening retirement.
      value.attention_workspace_bytes = pool.pool.usage.attention_workspace_bytes;
      value.attention_workspace_peak_bytes = value.attention_workspace_bytes;
      value.largest_free_range_bytes = pool.pool.usage.largest_free_range_bytes;
      if (!usage.empty()) {
        value.attention_workspace_pages = usage[index].legacy_current_reference_slots;
        value.attention_workspace_peak_pages = usage[index].legacy_peak_reference_slots;
        value.attention_workspace_peak_bytes = std::max<std::uint64_t>(
            value.attention_workspace_bytes, usage[index].peak_bytes);
      }
      std::memcpy(&entries[index], &value,
                  std::min(entries[index].struct_size, sizeof(value)));
    }
    return status(VULFORMER_STATUS_OK);
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "GPU KV pool information ran out of memory");
  } catch (...) {
    vulformer::process_fatal_invariant("native model service");
  }
}

vulformer_status_t VULFORMER_CALL vulformer_service_get_gpu_kv_pools(
    const vulformer_service *service, vulformer_gpu_kv_pool_info *entries,
    std::size_t entry_capacity, std::size_t *required_count) {
  return gpu_kv_pool_report(service, entries, entry_capacity, required_count, false);
}

vulformer_status_t VULFORMER_CALL vulformer_service_take_gpu_kv_pool_report(
    const vulformer_service *service, vulformer_gpu_kv_pool_info *entries,
    std::size_t entry_capacity, std::size_t *required_count) {
  return gpu_kv_pool_report(service, entries, entry_capacity, required_count, true);
}

void VULFORMER_CALL
vulformer_weight_placement_entry_init(vulformer_weight_placement_entry *entry) {
  if (!entry)
    return;
  const auto declared =
      entry->struct_size == 0 ? sizeof(*entry) : entry->struct_size;
  vulformer_weight_placement_entry value{};
  value.struct_size = declared;
  value.api_version = VULFORMER_API_VERSION;
  std::memcpy(entry, &value, std::min(declared, sizeof(value)));
}

vulformer_status_t VULFORMER_CALL vulformer_service_get_fixed_weight_placements(
    const vulformer_service *service, vulformer_weight_placement_entry *entries,
    std::size_t entry_capacity, std::size_t *required_count) {
#ifdef VULFORMER_ENABLE_VULKAN
  constexpr std::size_t prefix =
      offsetof(vulformer_weight_placement_entry, place) +
      sizeof(vulformer_weight_placement_entry::place);
#endif
  try {
    auto owner = find_service(service);
    if (!owner)
      return status(VULFORMER_STATUS_INVALID_HANDLE,
                    "service handle is invalid");
    if (vulformer::constraints::RequestConstraint::callback_active_for(
            owner.get()))
      return status(VULFORMER_STATUS_INVALID_STATE,
                    "output constraint callback cannot reenter its service");
    if (!required_count || (!entries && entry_capacity))
      return invalid("fixed weight placement output is invalid");
#ifndef VULFORMER_ENABLE_VULKAN
    return status(VULFORMER_STATUS_UNSUPPORTED,
                  "service has no selected fixed weight placement");
#else
    std::shared_ptr<vulformer::TransformerVulkanBackend> backend;
    {
      std::lock_guard lock(owner->mutex);
      backend = owner->selected_weight_backend.lock();
    }
    if (!backend)
      return status(VULFORMER_STATUS_UNSUPPORTED,
                    "service has no selected fixed weight placement");
    const auto &selected =
        owner->model->devices.at(owner->model->selected_device_index);
    discovered_device_authorities().inventory->require(
        owner->selected_device_handle, selected.id);
    const auto selected_gpu = vulkan_device_index(selected.id);
    if (!selected_gpu ||
        backend->selected_runtime()->place() !=
            vulformer::Place::local_gpu(static_cast<int>(*selected_gpu)))
      return status(
          VULFORMER_STATUS_BACKEND_ERROR,
          "selected fixed weight backend differs from service device");
    const auto dense = backend->selected_dense_layer_places();
    std::size_t count = dense.size();
    for (std::size_t layer = 0; layer < dense.size(); ++layer)
      count = vulformer::checked_add(
          count, backend->selected_expert_places(layer).size());
    *required_count = count;
    if (!entries && !entry_capacity)
      return status(VULFORMER_STATUS_OK);
    if (entry_capacity < count)
      return status(VULFORMER_STATUS_BUFFER_TOO_SMALL,
                    "fixed weight placement entry capacity is too small");
    for (std::size_t index = 0; index < count; ++index)
      if (!valid_versioned_output(&entries[index], prefix))
        return invalid("fixed weight placement entry has invalid version");
    const auto publish = [&](std::size_t index,
                             vulformer_weight_placement_kind kind,
                             std::size_t layer, std::size_t expert,
                             vulformer::FixedWeightPlace place) {
      vulformer_weight_placement_entry value{};
      value.struct_size = entries[index].struct_size;
      value.api_version = VULFORMER_API_VERSION;
      value.kind = kind;
      value.layer = layer;
      value.expert = expert;
      value.place = place == vulformer::FixedWeightPlace::Cpu
                        ? VULFORMER_WEIGHT_PLACE_CPU
                        : VULFORMER_WEIGHT_PLACE_GPU;
      std::memcpy(&entries[index], &value,
                  std::min(entries[index].struct_size, sizeof(value)));
    };
    std::size_t index = 0;
    for (std::size_t layer = 0; layer < dense.size(); ++layer) {
      publish(index++, VULFORMER_WEIGHT_PLACEMENT_LAYER, layer, 0,
              dense[layer]);
      const auto experts = backend->selected_expert_places(layer);
      for (std::size_t expert = 0; expert < experts.size(); ++expert)
        publish(index++, VULFORMER_WEIGHT_PLACEMENT_EXPERT, layer, expert,
                experts[expert]);
    }
    return status(VULFORMER_STATUS_OK);
#endif
  } catch (const std::bad_alloc &) {
    return status(VULFORMER_STATUS_OUT_OF_MEMORY,
                  "fixed weight placement query ran out of memory");
  } catch (...) {
    return status(VULFORMER_STATUS_INTERNAL_ERROR,
                  "fixed weight placement query failed");
  }
}

vulformer_status_t VULFORMER_CALL
vulformer_service_close(vulformer_service *service) {
  try {
    auto owner = find_service(service);
    if (!owner)
      return status(VULFORMER_STATUS_INVALID_HANDLE,
                    "service handle is invalid");
    if (vulformer::constraints::RequestConstraint::callback_active_for(
            owner.get()))
      return status(VULFORMER_STATUS_INVALID_STATE,
                    "output constraint callback cannot reenter its service");
    std::unique_lock lock(owner->mutex);
    if (owner->closed)
      return terminal_service_close_status(*owner);
    if (owner->close_in_progress) {
      ++owner->test_close_waiters;
      owner->lifecycle_changed.notify_all();
      owner->lifecycle_changed.wait(lock,
                                    [&] { return !owner->close_in_progress; });
      --owner->test_close_waiters;
      return owner->closed ? terminal_service_close_status(*owner)
                           : status(VULFORMER_STATUS_INVALID_STATE,
                                    "service has retained results");
    }
    owner->close_in_progress = true;
    owner->admission_closed = true;
    owner->test_close_entered = true;
    owner->lifecycle_changed.notify_all();
    owner->lifecycle_changed.wait(lock,
                                  [&] { return !owner->test_hold_close; });
    owner->test_close_entered = false;
    owner->lifecycle_changed.wait(
        lock, [&] { return owner->active_admissions == 0; });
    const bool close_chat = !owner->chat_cleanup_attempted;
    lock.unlock();
    const bool chat_close_succeeded =
        !close_chat || !owner->chat_host || owner->chat_host->close();
    auto result = owner->engine->close();
    {
      std::lock_guard handles_lock(handle_mutex);
      std::erase_if(continuations, [&](const auto &entry) {
        return entry.second.service.expired() ||
               entry.second.service.lock() == owner;
      });
    }
    lock.lock();
    if (close_chat) {
      owner->chat_cleanup_attempted = true;
      owner->chat_cleanup_succeeded = chat_close_succeeded;
    }
    if (result == vulformer::ProductionEngineCloseStatus::ResultsRetained) {
      for (auto it = owner->requests.begin(); it != owner->requests.end();) {
        auto request_owner = it->second;
        std::unique_lock request_lock(request_owner->mutex);
        if (!request_owner->public_released || request_owner->result_taken) {
          ++it;
          continue;
        }
        request_owner->changed.wait(
            request_lock, [&] { return request_owner->active_waiters == 0; });
        if (!request_owner->terminal) {
          request_lock.unlock();
          const auto waited = owner->engine->wait(request_owner->engine_handle);
          request_lock.lock();
          if (waited.status != vulformer::ProductionEngineWaitStatus::Ready ||
              !waited.result)
            vulformer::process_fatal_invariant("native model service");
          request_owner->terminal = waited.result;
        }
        const auto expected_terminal = request_owner->terminal;
        request_lock.unlock();
        const auto discarded =
            owner->engine->take_result(std::move(request_owner->engine_handle));
        if (discarded.status != vulformer::ProductionEngineTakeStatus::Taken ||
            discarded.result != expected_terminal)
          vulformer::process_fatal_invariant("native model service");
        request_lock.lock();
        if (request_owner->terminal != expected_terminal ||
            request_owner->result_taken)
          vulformer::process_fatal_invariant("native model service");
        request_owner->prepared_result.reset();
        request_owner->prepared_result_node = {};
        request_owner->terminal.reset();
        request_owner->exact_decoder.reset();
        request_owner->result_handle = nullptr;
        request_owner->result_taken = true;
        it = owner->requests.erase(it);
      }
      result = owner->engine->close();
    }
    owner->close_in_progress = false;
    if (result == vulformer::ProductionEngineCloseStatus::Complete) {
      const bool retained_stream =
          std::any_of(owner->requests.begin(), owner->requests.end(),
                      [](const auto &entry) {
                        auto &request = *entry.second;
                        std::lock_guard request_lock(request.mutex);
                        return request.streaming && !request.public_released &&
                               !request.terminal_event_consumed;
                      });
      if (retained_stream) {
        owner->cleanup_blocked = true;
        owner->lifecycle_changed.notify_all();
        return status(VULFORMER_STATUS_INVALID_STATE,
                      "service has retained stream events");
      }
    }
    if (result != vulformer::ProductionEngineCloseStatus::Complete) {
      owner->cleanup_blocked = true;
      owner->lifecycle_changed.notify_all();
      return status(VULFORMER_STATUS_INVALID_STATE,
                    "service has retained results");
    }
    owner->closed = true;
    owner->cleanup_blocked = false;
    owner->lifecycle_changed.notify_all();
    return terminal_service_close_status(*owner);
  } catch (...) {
    vulformer::process_fatal_invariant("native model service");
  }
}

vulformer_status_t VULFORMER_CALL
vulformer_service_free(vulformer_service *service) {
  auto owner = find_service(service);
  if (!owner)
    return status(VULFORMER_STATUS_INVALID_HANDLE, "service handle is invalid");
  if (vulformer::constraints::RequestConstraint::callback_active_for(
          owner.get()))
    return status(VULFORMER_STATUS_INVALID_STATE,
                  "output constraint callback cannot reenter its service");
  decltype(owner->requests) retired_requests;
  {
    // O(1) ownership transfer; provider destructors run after this lock.
    std::lock_guard lock(owner->mutex);
    if (!owner->closed)
      return status(VULFORMER_STATUS_INVALID_STATE,
                    "service must be closed before it is freed");
    retired_requests.swap(owner->requests);
  }
  {
    std::lock_guard trace_lock(test_trace_mutex);
    if (test_trace_enabled) {
      try {
        vulformer::NativeModelServiceTestTrace value;
        value.model_id = owner->model->model_id;
        value.final_snapshot = owner->engine->snapshot();
        value.applied_limits = value.final_snapshot.applied_limits;
        test_trace = std::move(value);
      } catch (...) {
        vulformer::process_fatal_invariant("native model service");
      }
    }
  }
  {
    std::lock_guard lock(handle_mutex);
    const auto found = services.find(service);
    if (found == services.end() || found->second != owner)
      return status(VULFORMER_STATUS_INVALID_HANDLE,
                    "service handle is invalid");
    services.erase(found);
  }
  return status(VULFORMER_STATUS_OK);
}

} // extern "C"

namespace vulformer {

vulformer_status_t submit_chat_with_presentation(
    vulformer_service *service, const vulformer_generation_request *input,
    vulformer_request **out_request, bool observe_reasoning,
    bool capture_top_logits) {
  return submit_generation(service, input, out_request, observe_reasoning,
                           nullptr, capture_top_logits);
}

std::optional<ChatTokenLogits> chat_token_logits(const vulformer_event *event) {
  const auto owner = find_event(event);
  if (owner && owner->top_logits &&
      (owner->top_logits->count || owner->top_logits->nonfinite_count))
    return *owner->top_logits;
  return std::nullopt;
}

vulformer_status_t measure_chat_prompt(
    vulformer_service *service, const vulformer_generation_request *input,
    std::uint64_t &prompt_tokens) {
  prompt_tokens = 0;
  vulformer_request *unused = nullptr;
  return submit_generation(service, input, &unused, false, &prompt_tokens);
}

} // namespace vulformer
