#pragma once

#include "execution/observability/service_observation_read.hpp"
#include "execution/observability/service_token_throughput.hpp"
#include "execution/service_runtime/service_capacity_planner.hpp"

#include "templarity_chat_observation.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <filesystem>
#include <set>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

struct vulformer_model;
struct vulformer_request;
struct vulformer_service;

namespace vulformer {

namespace gguf {
class Document;
}

// The inventory and native loader use the same supported-family check and
// weight index interpretation. Neither operation initializes an engine.
class UnsupportedModelSource final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
// The optional header is the primary shard already parsed and locked by
// the package inspector. Do not parse large tokenizer tables twice.
std::uint64_t native_model_probe(const std::filesystem::path &path,
                                 const gguf::Document *header = nullptr);
std::set<std::filesystem::path>
native_model_index_shards(const std::filesystem::path &directory);

// Persistent CHAT semantics for a catalog whose package identity covers the
// complete tokenizer and template. Never use the live admission key here.
std::string native_model_conversation_semantics(
    const ::vulformer_model *model, std::string_view package_identity);

// Permanently stop new native claims. Admitted requests can deliver their
// results and retained continuations until native Close begins.
// The owner must retain the service until subsequent Close and free.
void native_model_service_close_admission(::vulformer_service *) noexcept;

// Called by the service after an idle KV eviction returns GPU capacity. The
// callback can run on the maintenance worker and may outlive the host that
// registered it. It must not call back into the service.
void native_model_service_set_admission_capacity_callback(
    const ::vulformer_service *, std::function<void()>);

// Failure-only observation shared by internal hosts and test diagnostics.
// The coordinator serializes mutable request/chunk/grant ownership; backend
// holder probes report busy metadata locks instead of waiting for them.
std::string native_model_service_request_diagnostics(const ::vulformer_request *);

// Optional phase hints for streaming hosts, based on detached observations.
inline constexpr auto native_prefill_observation_period = std::chrono::milliseconds(250);
struct NativePrefillProgress {
  bool prefilling;
  std::size_t prefilled_tokens;
};
std::optional<NativePrefillProgress>
native_model_service_request_prefill_progress(const ::vulformer_request *) noexcept;

// Final sampling-owner totals from completed native constrained requests.
// Zero requests is a supported empty observation, not an active-state read.
struct NativeConstraintObservation {
  std::chrono::steady_clock::time_point captured_at;
  std::uint64_t requests = 0;
  std::uint64_t queries = 0;
  std::uint64_t inspected_tokens = 0;
  std::uint64_t callback_nanoseconds = 0;
  // Order matches vulformer_allowed_token_representation, including zero
  // for a request that had not published a mask when it settled.
  std::array<std::uint64_t, 4> terminal_mask_representations{};
};
// Detached admission metadata sampled from the same retained service owner;
// acquiring a Status view must not re-enter the blocking public handle lookup.
struct NativeAdmissionObservation {
  std::uint64_t target = 0, effective_limit = 0, allocated_capacity = 0, in_use = 0;
};
struct NativeServiceObservation {
  ServiceObservationRead service;
  std::optional<NativeConstraintObservation> constraints;
  std::optional<NativeAdmissionObservation> admission;
  std::optional<TemplarityChatObservation> chat_template;
};
NativeServiceObservation
native_model_service_request_observation(const ::vulformer_service *,
                                         bool include_kv_slots = false);
// Immutable for the lifetime of the service. CPU KV residency is independent
// of the selected assistant projection provider.
struct NativeMtpConfiguration {
  std::uint64_t draft_tokens = 0; // Zero selects the automatic draft policy.
  bool vulkan_projections = false;
  std::string device_name;
  std::string device_id;
  std::string_view cpu_reason;
};
std::optional<NativeMtpConfiguration>
native_model_service_mtp_configuration(const ::vulformer_service *);
// Fixed-window counters only: no scheduling, memory map or backend sampling.
std::optional<ServiceTokenThroughput::History>
native_model_service_token_throughput(const ::vulformer_service *);

// Resolves a loaded package's immutable execution-workspace structure forward
// from the caller-owned physical row count. This is an internal adapter
// facility; the public service field remains the sole row authority.
ServiceCapacityPlan native_model_service_plan_capacity(
    const ::vulformer_model *model, std::uint64_t requested_physical_rows,
    std::uint64_t maximum_prompt_tokens,
    std::uint64_t concurrent_request_capacity);

} // namespace vulformer
