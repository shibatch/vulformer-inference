#pragma once

#include <vulformer/vulformer_service.h>

#include "execution/facade/production_engine_facade.hpp"

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct vulformer_service;
struct vulformer_model;
struct vulformer_request;

namespace vulformer {

struct NativeGptOssPackedModelSnapshot {
  bool official_authority = false;
  std::size_t layer_count = 0;
  std::size_t expert_count = 0;
  std::size_t bf16_placement_count = 0;
  std::size_t mxfp4_pair_count = 0;
  std::size_t derived_bytes = 0;
  std::size_t scheduler_unit_capacity = 0;
  std::size_t routed_selection_capacity = 0;
  std::size_t physical_packed_row_capacity = 0;
  std::size_t terminal_logit_float_capacity = 0;
  bool boundary_bindings_valid = false;
};

NativeGptOssPackedModelSnapshot native_model_service_test_gpt_oss_packed_model(
    const ::vulformer_model *model);

// Observe the existing immutable facade snapshot without closing the service.
ProductionEngineSnapshot
native_model_service_test_snapshot(const ::vulformer_service *service);
std::string
native_model_service_test_request_diagnostics(const ::vulformer_request *request);
// Copy the already prepared canonical prompt for native template/subset tests.
// Call after successful submit and before request release; input is immutable.
std::vector<std::int64_t>
native_model_service_test_prompt_tokens(const ::vulformer_request *request);

ProductionEngineAppliedLimits
native_model_service_test_effective_limits(const ::vulformer_service *service);
vulformer_activation_storage
native_model_service_test_effective_activation_storage(
    const ::vulformer_service *service);
std::size_t native_model_service_test_planned_vulkan_device_requirement_bytes(
    const ::vulformer_service *service);
struct NativeSelectedServiceDeviceSnapshot {
  std::string id;
  std::uint64_t inventory_generation = 0;
  std::size_t inventory_index = 0;
};
NativeSelectedServiceDeviceSnapshot
native_model_service_test_selected_device(const ::vulformer_service *service);
std::pair<std::uint64_t, std::uint64_t>
native_model_service_test_kv_compactions(const ::vulformer_service *service);
#ifdef VULFORMER_ENABLE_VULKAN
class TransformerVulkanBackend;
void native_model_service_test_set_physical_after_import_hook(
    const ::vulformer_service *service, void *context,
    void (*hook)(void *, const TransformerVulkanBackend *, std::size_t,
                 int) noexcept);
struct NativeSelectedCpuDenseAttentionTransferSnapshot {
  std::uint64_t h2d_operations = 0;
  std::uint64_t h2d_bytes = 0;
  std::uint64_t d2h_operations = 0;
  std::uint64_t d2h_bytes = 0;
};
NativeSelectedCpuDenseAttentionTransferSnapshot
native_model_service_test_selected_cpu_dense_attention_transfers(
    const ::vulformer_service *service);
#endif
void native_model_service_test_hold_next_admitted_work(
    const ::vulformer_service *service, bool hold);
// Benchmark-only gate: publish all requests before allowing prefill planning.
void native_model_service_test_hold_planning_claims(
    const ::vulformer_service *service, bool hold);
// Integration tests may arrange a fully prepared frontier before selecting
// physical members; this does not change production readiness or admission.
void native_model_service_test_hold_new_physical_claims(
    const ::vulformer_service *service, bool hold);
bool native_model_service_test_wait_inside_admitted_work(
    const ::vulformer_service *service);
void native_model_service_test_set_coordinator_event_hook(
    const ::vulformer_service *service, void *context,
    void (*hook)(void *, PagedTransformerCoordinatorTestObservation) noexcept);
void native_model_service_test_hold_vulkan_expert_dispatch(
    const ::vulformer_service *service, bool hold);
void native_model_service_test_wait_vulkan_expert_members(
    const ::vulformer_service *service, std::size_t count);
void native_model_service_test_wait_for_progress_before_submit_return(
    const ::vulformer_service *service, bool wait);
void native_model_service_test_fail_next_start_preparation(
    const ::vulformer_service *service);
std::pair<std::size_t, std::size_t>
native_model_service_test_live_generation_handles();
std::pair<std::size_t, std::size_t>
native_model_service_test_live_model_service_handles();
void native_model_service_test_exhaust_model_handle_identity();
void native_model_service_test_exhaust_service_handle_identity();
std::size_t native_model_service_test_live_event_handles();

struct NativeRequestRetainedAuthoritySnapshot {
  bool prepared_result = false;
  bool engine_result = false;
  bool exact_decoder = false;
  bool result_handle = false;
};

NativeRequestRetainedAuthoritySnapshot
native_model_service_test_request_retained_authority(
    const ::vulformer_request *request);
void native_model_service_test_hold_progress_resume(
    const ::vulformer_service *service, bool hold);
// Waits on the request's existing notification until backpressure or terminal;
// false reports terminal completion before the intended blocked state.
bool native_model_service_test_wait_progress_blocked(
    const ::vulformer_request *request);
// Waits until an event consumer blocks, or the request terminates/is released.
bool native_model_service_test_wait_event_consumer_active(
    const ::vulformer_request *request);
void native_model_service_test_release_progress(
    const ::vulformer_request *request);
void native_model_service_test_override_decoding(::vulformer_model *model,
                                                 std::string_view piece);
std::string native_model_service_test_normalize_utf8(
    const std::vector<std::string_view> &pieces);
void native_model_service_test_after_next_source_load(
    std::function<void()> hook);
void native_model_service_test_after_next_chat_readiness(
    std::function<void()> hook);
void native_model_service_test_hold_service_close(
    const ::vulformer_service *service, bool hold);
void native_model_service_test_wait_inside_service_close(
    const ::vulformer_service *service, std::size_t waiter_count);
void native_model_service_test_force_vulkan_discovery_unavailable();

struct NativeModelServiceTestTrace {
  std::string model_id;
  ProductionEngineSnapshot final_snapshot;
  ProductionEngineAppliedLimits applied_limits;
};

void native_model_service_test_begin_trace();
std::optional<NativeModelServiceTestTrace>
native_model_service_test_take_trace();

} // namespace vulformer
