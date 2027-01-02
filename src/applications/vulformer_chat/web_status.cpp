#include "../ram_admission.hpp"
#include "web_status.hpp"
#include "diagnostic_log.hpp"

#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/observability/paged_transformer_observation.hpp"
#include "native_model_service_internal.hpp"
#include "core/checked/checked.hpp"
#include "core/diagnostic_record.hpp"
#include "io/file/file_io.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <vulformer/vulformer_service.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <string_view>
#include <thread>
#include <tuple>

namespace vulformer::web_chat {
namespace {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace std::chrono;
constexpr auto status_route = "/vulformer/v1/status";
constexpr auto throughput_route = "/vulformer/v1/throughput";
constexpr auto runtime_log_route = "/vulformer/v1/runtime-log";
constexpr auto map_route = "/vulformer/v1/kv-map";
constexpr auto sample_age_header = "X-Vulformer-Sample-Age-Ms";
constexpr std::size_t maximum_scheduling_rows = 256;

constexpr auto range_route =
    R"(/vulformer/v1/kv-map/range/([0-9]{1,20})/([0-9]{1,20})/([0-9]{1,20})/([0-9]{1,20})/([0-9]{1,20})/([0-9]{1,20}))";
enum class StatusProjection {
  Status, StatusStages, StatusDevices, StatusWithoutTiming, Throughput, KvMap
};

const char *availability(ServiceObservationAvailability value) {
  switch (value) {
  case ServiceObservationAvailability::Available: return "available";
  case ServiceObservationAvailability::TemporarilyUnavailable: return "temporarily_unavailable";
  case ServiceObservationAvailability::NotSupported: return "not_supported";
  case ServiceObservationAvailability::NotApplicable: return "not_applicable";
  }
  return "not_supported";
}

Json unavailable(ServiceObservationAvailability reason) {
  return {{"availability", availability(reason)}};
}

template<class Value, class Project>
Json sampled(const std::optional<Value> &value, const Project &project,
             ServiceObservationAvailability missing =
                 ServiceObservationAvailability::TemporarilyUnavailable) {
  if (!value)
    return unavailable(missing);
  return {{"availability", "available"}, {"value", project(*value)}};
}

std::int64_t unix_ms(system_clock::time_point time) {
  return duration_cast<milliseconds>(time.time_since_epoch()).count();
}

auto sample_age_ms(const PagedTransformerSchedulingObservation &sample) {
  return duration_cast<milliseconds>(Clock::now() - sample.captured_at).count();
}

const char *lifecycle_name(PagedTransformerMultiRequestLifecycle lifecycle) {
  switch (lifecycle) {
  case PagedTransformerMultiRequestLifecycle::Created: return "created";
  case PagedTransformerMultiRequestLifecycle::Running: return "running";
  case PagedTransformerMultiRequestLifecycle::Stopping: return "stopping";
  case PagedTransformerMultiRequestLifecycle::Stopped: return "stopped";
  }
  return "unknown";
}

const char *phase_name(PagedTransformerMultiRequestPhase phase) {
  switch (phase) {
  case PagedTransformerMultiRequestPhase::Pending: return "pending";
  case PagedTransformerMultiRequestPhase::Prefill: return "prefill";
  case PagedTransformerMultiRequestPhase::Decode: return "decode";
  case PagedTransformerMultiRequestPhase::Executing: return "executing";
  case PagedTransformerMultiRequestPhase::ResultWaiting: return "result_waiting";
  case PagedTransformerMultiRequestPhase::Cancelled: return "cancelled";
  }
  return "unknown";
}

const char *block_format_name(std::optional<KvBlockFormat> format) {
  if (!format)
    return "f32";
  switch (*format) {
  case KvBlockFormat::Q8_32_F32: return "q8";
  case KvBlockFormat::Q10_32_F32: return "q10";
  case KvBlockFormat::Q4_16_F16: return "q4";
  }
  return "unknown";
}

Json request_key(PagedTransformerMultiRequestHandle handle) {
  return {{"request", std::to_string(handle.request_id.raw_id())},
          {"epoch", std::to_string(handle.request_epoch)}};
}

Json observation_identity(const PagedTransformerSchedulingObservation &value) {
  return {{"epoch", std::to_string(value.epoch)},
          {"sequence", std::to_string(value.sequence)},
          {"captured_unix_ms", unix_ms(value.captured_wall_time)},
          {"captured_monotonic_ms", duration_cast<milliseconds>(value.captured_at.time_since_epoch()).count()},
          {"age_ms", sample_age_ms(value)}};
}

// Project an engine-completed window without deriving rates from HTTP timing.
Json project_throughput_sample(const ServiceTokenThroughput::Sample &value,
                              const std::string &epoch) {
  const auto duration_ms = duration_cast<milliseconds>(ServiceTokenThroughput::interval).count();
  const auto seconds = duration<double>(ServiceTokenThroughput::interval).count();
  const auto prefill = value.prefill_tokens / seconds;
  const auto decode = value.decode_tokens / seconds;
  return {{"source", {{"epoch", epoch}, {"sequence", std::to_string(value.sequence)},
                      {"captured_monotonic_ms", duration_cast<milliseconds>(value.ended_at.time_since_epoch()).count()}}},
          {"window", {{"duration_ms", duration_ms},
                      {"prefill_tokens", value.prefill_tokens},
                      {"generated_tokens", value.decode_tokens}}},
          {"rates", {{"decode", decode}, {"prefill", prefill},
                     {"total", decode + prefill}}}};
}

// Retain the latest-window fields for v2 clients; samples adds the oldest-to-
// newest engine history. Serialization happens after the counter read lock.
Json project_throughput(const std::optional<ServiceTokenThroughput::History> &history,
                        const std::string &epoch) {
  if (!history || !history->size)
    return unavailable(ServiceObservationAvailability::TemporarilyUnavailable);
  Json samples = Json::array();
  // Keep the v2 snapshot bounded to its original ten windows.
  for (const auto &sample : history->samples().last(std::min<std::size_t>(10, history->size)))
    samples.push_back(project_throughput_sample(sample, epoch));
  Json result = samples.back();
  result["availability"] = "available";
  result["samples"] = std::move(samples);
  return result;
}

Json cohort_rows(const PagedTransformerSchedulingObservation &value,
                 std::size_t request_rows) {
  Json groups = Json::array();
  if (value.traversals.empty() && value.physical_claims.empty())
    return groups;

  using Chunk = PagedTransformerSchedulingObservation::Chunk;
  using JobKey = std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>;
  const auto job_key = [](const auto &handle, std::uint64_t job) {
    return JobKey{handle.request_id.raw_id(), handle.request_epoch, job};
  };
  std::map<JobKey, const Chunk *> chunks;
  for (std::size_t index = 0; index < std::min(value.requests.size(), request_rows); ++index) {
    const auto &request = value.requests[index];
    for (const auto &entry : request.chunks)
      if (entry)
        chunks.emplace(job_key(request.handle, entry->job), &*entry);
  }
  const auto find_chunk = [&](const auto &request, std::uint64_t job) -> const Chunk * {
    const auto chunk = chunks.find(job_key(request, job));
    return chunk == chunks.end() ? nullptr : chunk->second;
  };
  const auto member_rows = [](Json rows, std::optional<ServingJobKind> role) {
    return Json{{"rows", std::move(rows)}, {"kind", role
        ? Json(*role == ServingJobKind::PrefillChunk ? "prefill" : "decode") : Json(nullptr)}};
  };
  for (std::size_t index = 0; index < std::min(value.traversals.size(), maximum_scheduling_rows); ++index) {
    const auto &traversal = value.traversals[index];
    if (traversal.members.empty())
      continue;
    Json members = Json::array();
    for (const auto &member : traversal.members) {
      const auto *chunk = find_chunk(member.request, member.job);
      members.push_back(member_rows(chunk ? Json(chunk->token_rows) : Json(nullptr),
                                   chunk ? std::optional(chunk->role) : std::nullopt));
    }
    groups.push_back(std::move(members));
  }
  const bool has_traversals = !groups.empty();
  for (std::size_t index = 0; index < std::min(value.physical_claims.size(), maximum_scheduling_rows); ++index) {
    const auto &claim = value.physical_claims[index];
    if (claim.members.empty() || (has_traversals && !claim.whole_decode))
      continue;
    auto ordered = claim.members;
    using Member = PagedTransformerSchedulingObservation::PhysicalClaim::Member;
    std::ranges::stable_sort(ordered, {}, &Member::packed_row_begin);
    Json members = Json::array();
    for (const auto &member : ordered) {
      std::optional<ServingJobKind> role;
      if (claim.whole_decode)
        role = ServingJobKind::DecodeStep;
      else if (const auto *chunk = member.job ? find_chunk(member.request, *member.job) : nullptr)
        role = chunk->role;
      members.push_back(member_rows(member.packed_row_count, role));
    }
    groups.push_back(std::move(members));
  }
  return groups;
}

Json cohort_composition(const auto &source_groups) {
  Json groups = Json::array();
  for (const auto &group : source_groups) {
    Json members = Json::array();
    const auto &entries = [&]() -> const auto & {
      if constexpr (requires { group.members; })
        return group.members;
      else
        return group;
    }();
    for (const auto &member : entries)
      members.push_back({{"rows", member.rows}, {"kind",
          member.kind == ServingJobKind::PrefillChunk ? "prefill" : "decode"}});
    groups.push_back(std::move(members));
  }
  return groups;
}

Json submitted_maintenance_drains(const PagedTransformerSchedulingObservation &value) {
  Json flags = Json::array();
  for (const auto &group : value.submitted_cohorts)
    flags.push_back(group.maintenance_drain);
  return flags;
}

Json cohort_plan(const ServingGpuCohortPlan &plan, std::string_view source) {
  if (!plan.generation)
    return nullptr;
  return {{"generation", std::to_string(plan.generation)}, {"source", source},
          {"groups", cohort_composition(plan.groups)}};
}

Json scheduling(const PagedTransformerSchedulingObservation &value,
                std::size_t concurrency) {
  const auto request_rows = std::max(maximum_scheduling_rows, concurrency);
  Json requests = Json::array(), traversals = Json::array(), claims = Json::array();
  for (std::size_t i = 0; i < std::min(value.requests.size(), request_rows); ++i) {
    const auto &request = value.requests[i];
    Json chunks = Json::array();
    for (const auto &entry : request.chunks) {
      if (!entry)
        continue;
      chunks.push_back({
          {"job", std::to_string(entry->job)},
          {"kind", entry->role == ServingJobKind::PrefillChunk ? "prefill" : "decode"},
          {"token_begin", entry->token_begin}, {"rows", entry->token_rows},
          {"unit", entry->unit ? Json(std::to_string(*entry->unit)) : Json(nullptr)},
          {"planning", entry->planning}, {"ready", entry->ready},
          {"running", entry->running}, {"waiting_for_placement", entry->waiting_for_placement},
          {"waiting_for_attention", entry->waiting_for_attention},
          {"completion_wait", entry->completion_wait},
          {"attention_return_ready", entry->attention_return_ready}});
    }
    requests.push_back({
        {"identity", request_key(request.handle)}, {"phase", phase_name(request.phase)},
        {"prompt_tokens", request.prompt_tokens}, {"prefilled_tokens", request.prefilled_tokens},
        {"generated_tokens", request.generated_tokens},
        {"physical_claims", request.physical_claims},
        {"cancel_requested", request.cancellation_requested},
        {"waiting_for_kv_capacity", request.waiting_for_kv_capacity},
        {"waiting_for_active_gpu_kv", request.waiting_for_active_gpu_kv},
        {"progress_blocked", request.progress_blocked}, {"chunks", std::move(chunks)}});
  }
  for (std::size_t i = 0; i < std::min(value.traversals.size(), maximum_scheduling_rows); ++i) {
    const auto &traversal = value.traversals[i];
    Json members = Json::array();
    for (const auto &member : traversal.members)
      members.push_back({{"identity", request_key(member.request)},
                         {"job", std::to_string(member.job)}});
    traversals.push_back({{"id", std::to_string(traversal.id)}, {"members", std::move(members)}});
  }
  for (std::size_t i = 0; i < std::min(value.physical_claims.size(), maximum_scheduling_rows); ++i) {
    const auto &claim = value.physical_claims[i];
    Json members = Json::array();
    for (const auto &member : claim.members)
      members.push_back({
          {"identity", request_key(member.request)},
          {"job", member.job ? Json(std::to_string(*member.job)) : Json(nullptr)},
          {"unit", std::to_string(member.unit)}, {"token_begin", member.token_begin},
          {"packed_row_begin", member.packed_row_begin}, {"rows", member.packed_row_count}});
    claims.push_back({
        {"slot", claim.slot}, {"whole_decode", claim.whole_decode},
        {"rows", claim.rows}, {"members", std::move(members)}});
  }
  const auto &outcomes = value.outcomes;
  return {
      {"lifecycle", lifecycle_name(value.lifecycle)},
      {"physical_rows", value.physical_rows ? Json(value.physical_rows) : Json(nullptr)},
      {"backing_rows", value.backing_rows ? Json(value.backing_rows) : Json(nullptr)},
      {"mtp_attention_rows", value.mtp_attention_rows ? Json(value.mtp_attention_rows) : Json(nullptr)},
      {"width_change_count", value.width_change_count},
      {"stop_the_world_count", value.stop_the_world_count},
      {"pending", value.pending}, {"executing", value.executing},
      {"unit_starts_ready", value.unit_starts_ready}, {"operations_ready", value.operations_ready},
      {"outcomes", {{"submission_attempts", outcomes.submission_attempts},
                    {"admitted", outcomes.admitted}, {"capacity_rejections", outcomes.capacity_rejections},
                    {"completed", outcomes.completed}, {"cancelled", outcomes.cancelled},
                    {"prefill_tokens", outcomes.prefill_tokens}, {"generated_tokens", outcomes.generated_tokens},
                    {"decode_steps", outcomes.decode_steps},
                    {"maximum_physical_members", outcomes.maximum_physical_members}}},
      {"requests", std::move(requests)}, {"request_records", value.requests.size()},
      {"traversals", std::move(traversals)}, {"traversal_records", value.traversals.size()},
      {"cohort_rows", cohort_rows(value, request_rows)},
      {"submitted_cohorts", cohort_composition(value.submitted_cohorts)},
      {"submitted_cohort_maintenance_drains", submitted_maintenance_drains(value)},
      {"cohort_plan", cohort_plan(value.cohort_plan, value.cohort_plan_source)},
      {"cpu_attention_reserved_rows", value.cpu_attention_reserved_rows},
      {"physical_claims", std::move(claims)}, {"physical_claim_records", value.physical_claims.size()}};
}

Json cpu_executor(const CpuAsyncExecutionRuntimeSnapshot &cpu) {
  return {{"runtime", std::to_string(cpu.runtime_identity)},
          {"configured_workers", cpu.worker_count}, {"live_workers", cpu.live_workers},
          {"active_workers", cpu.active_workers}, {"active_workers_peak", cpu.active_workers_high_water},
          {"executor_threads", cpu.executor_threads},
          {"runnable_sources", cpu.runnable_sources}, {"running_runnables", cpu.running_runnables},
          {"admitted_groups", cpu.admitted_groups}, {"group_capacity", cpu.max_admitted_groups},
          {"blocked_producers", cpu.blocked_producers}};
}

Json cpu_kv_pool(const PagedTransformerSchedulingObservation::CpuKvPool &cpu) {
  return {{"layers", cpu.layers}, {"key_format", block_format_name(cpu.key_format)},
          {"value_format", block_format_name(cpu.value_format)},
          {"storage", sampled(cpu.storage, [](const auto &storage) -> Json {
             return {{"reservation_pages", storage.reservation_pages},
                     {"allocated_reservation_pages", storage.allocated_reservation_pages},
                     {"storage_slots", storage.storage_slots},
                     {"allocated_storage_slots", storage.allocated_storage_slots},
                     {"tokens_per_page", storage.tokens_per_page},
                     {"allocated_bytes", storage.allocated_bytes},
                     {"active_allocated_bytes", storage.active_allocated_bytes},
                     {"bytes_per_slot", storage.bytes_per_slot}};
           })}};
}

#ifdef VULFORMER_ENABLE_VULKAN
Json gpu_resource(const PagedTransformerSchedulingObservation::GpuResource &gpu) {
  return {
      {"runtime", std::to_string(gpu.runtime_id)}, {"device", gpu.device}, {"name", gpu.name},
      {"dense_layers_assigned", gpu.dense_layers_assigned},
      {"configured_model_limit_bytes", gpu.configured_model_limit_bytes},
      {"request_slot_capacity", gpu.request_slot_capacity},
      {"request_workspace_limit_bytes", gpu.request_workspace_capacity_bytes},
      {"transfer_staging_limit_bytes", gpu.transfer_staging_capacity_bytes},
      {"device_local_peak_bytes", gpu.device_local_peak_bytes},
      {"backend", sampled(gpu.backend, [](const auto &backend) -> Json {
         return {{"resident_bytes", backend.resident_bytes}, {"weight_bytes", backend.weight_bytes},
                 {"request_slots_in_use", backend.request_slots_in_use},
                 {"request_workspace_bytes", backend.request_workspace_bytes},
                 {"request_workspace_peak_bytes", backend.request_workspace_peak_bytes},
                 {"activation_d2h_bytes", backend.activation_d2h_bytes},
                 {"activation_h2d_bytes", backend.activation_h2d_bytes}};
       })},
      {"selected_heap", sampled(gpu.heap_budget, [&](const auto &heap) -> Json {
         const auto i = gpu.selected_heap;
         return {{"capacity_bytes", heap.effective_capacity.at(i)},
                 {"first_party_live_bytes", heap.first_party_live.at(i)},
                 {"first_party_reserved_bytes", heap.first_party_reserved.at(i)},
                 {"driver_budget_bytes", heap.driver_budget_available ? Json(heap.driver_budget.at(i)) : Json(nullptr)},
                 {"driver_usage_bytes", heap.driver_budget_available ? Json(heap.driver_usage.at(i)) : Json(nullptr)}};
       })},
      {"recorded_command_cache", sampled(gpu.command_cache, [](const auto &cache) -> Json {
         return {{"lookups", cache.lookups}, {"hits", cache.hits}, {"misses", cache.misses},
                 {"insertions", cache.insertions}, {"evictions", cache.evictions}};
       })}};
}

constexpr std::array slot_states{
    "unavailable", "free", "reserved", "occupied", "workspace",
    "retirement_pending", "slot_workspace"};
using SlotCounts = std::array<std::size_t, slot_states.size()>;
constexpr auto free_index = static_cast<std::size_t>(VulkanKvRegisteredPageState::Free);

SlotCounts counts(const VulkanKvFixedBufferSnapshot &buffer) {
  const auto &bytes = buffer.usage;
  return {bytes.unavailable_bytes, bytes.free_bytes, bytes.reserved_bytes,
          bytes.occupied_bytes, bytes.attention_workspace_bytes,
          bytes.retirement_pending_bytes, bytes.execution_workspace_bytes};
}

Json slot_counts(const SlotCounts &totals) {
  Json result = Json::object();
  for (std::size_t i = 0; i < totals.size(); ++i)
    result[slot_states[i]] = totals[i];
  return result;
}

Json buffer_cells(const VulkanKvRegistryLayoutSnapshot &layout,
                  const VulkanKvRegistryLayoutSnapshot::Buffer &buffer) {
  Json cells = Json::array();
  auto remainder = counts(buffer.summary);
  std::size_t captured_end = 0;
  for (std::size_t index = 0; index < buffer.retained_count; ++index) {
    const auto &range = layout.retained_ranges[buffer.retained_begin + index];
    SlotCounts cell{};
    const auto state = static_cast<std::size_t>(range.state.state());
    cell[state] = range.bytes;
    remainder[state] -= range.bytes;
    cells.push_back({{"byte_offset", range.byte_offset}, {"bytes", range.bytes},
                     {"states", slot_counts(cell)}, {"exact_available", true},
                     {"record_index", index}});
    captured_end = range.byte_offset + range.bytes;
  }
  if (captured_end < buffer.capacity_bytes)
    cells.push_back({{"byte_offset", captured_end}, {"bytes", buffer.capacity_bytes - captured_end},
                     {"states", slot_counts(remainder)}, {"exact_available", false}});
  return cells;
}

Json gpu_kv_pool(const PagedTransformerSchedulingObservation::GpuKvPool &pool,
                 bool detailed) {
  return {
      {"runtime", std::to_string(pool.runtime_id)}, {"tokens_per_page", pool.tokens_per_page},
      {"defragmentations", pool.defragmentations},
      {"key_format", block_format_name(pool.key_format)}, {"value_format", block_format_name(pool.value_format)},
      {"layout", sampled(pool.layout, [&](const auto &layout) -> Json {
         Json buffers = Json::array();
         SlotCounts total{};
         std::uint64_t kv_capacity_bytes = 0;
         std::uint64_t kv_used_bytes = 0, kv_cache_bytes = 0;
         std::uint64_t attention_workspace_bytes = 0, slot_workspace_bytes = 0;
         std::uint64_t largest_free_range_bytes = 0;
         for (std::size_t i = 0; i < layout.buffers.size(); ++i) {
           const auto &buffer = layout.buffers[i];
           const auto states = counts(buffer.summary);
           for (std::size_t state = 0; state < total.size(); ++state)
             total[state] += states[state];
           if (buffer.summary.role == VulkanKvRegisteredBufferRole::Kv) {
             const auto &usage = buffer.summary.usage;
             const auto usable_bytes = usage.capacity_bytes - usage.unavailable_bytes;
             kv_capacity_bytes += usable_bytes;
             kv_used_bytes += usable_bytes - usage.free_bytes;
             kv_cache_bytes += usage.occupied_bytes + usage.reserved_bytes + usage.retirement_pending_bytes;
             attention_workspace_bytes += usage.attention_workspace_bytes;
             slot_workspace_bytes += usage.execution_workspace_bytes;
             largest_free_range_bytes = std::max<std::uint64_t>(largest_free_range_bytes, usage.largest_free_range_bytes);
           }
           if (!detailed)
             continue;
           buffers.push_back({
               {"id", i}, {"capacity_bytes", buffer.capacity_bytes},
               {"allocation_bytes", buffer.spec.size_bytes},
               {"page_area_bytes", buffer.spec.page_area_bytes},
               {"stride_bytes", buffer.spec.page_stride_bytes},
               {"payload_bytes", buffer.spec.page_payload_bytes},
               {"role", buffer.summary.role == VulkanKvRegisteredBufferRole::Kv ? "kv" : "weight"},
               {"draining", buffer.summary.draining},
               {"role_generation", std::to_string(buffer.summary.role_generation)},
               {"slot_generation_epoch", std::to_string(buffer.generation_epoch)},
               {"states", slot_counts(states)}, {"retained_range_records", buffer.retained_count},
               {"cells", buffer_cells(layout, buffer)}});
         }
         Json ranges = Json::array();
         for (const auto &workspace : layout.slot_workspace_ranges)
           ranges.push_back({{"buffer", workspace.first.buffer_id},
                             {"byte_offset", workspace.first.byte_offset},
                             {"bytes", workspace.bytes}});
         return {{"id", std::to_string(layout.identity)}, {"states", slot_counts(total)},
                 {"kv_capacity_bytes", kv_capacity_bytes}, {"kv_used_bytes", kv_used_bytes},
                 {"kv_cache_bytes", kv_cache_bytes},
                 {"attention_workspace_bytes", attention_workspace_bytes},
                 {"largest_free_range_bytes", largest_free_range_bytes},
                 {"slot_workspace_bytes", slot_workspace_bytes},
                 {"prefill_width_workspace_bytes", std::min<std::uint64_t>(
                      pool.prefill_width_workspace_bytes, slot_workspace_bytes)},
                 {"slot_workspace_pending_bytes", layout.slot_workspace_pending_bytes},
                 {"slot_workspace_ranges", std::move(ranges)},
                 {"sample_age_ms", duration_cast<milliseconds>(Clock::now() - layout.captured_at).count()},
                 {"buffers", std::move(buffers)}};
       })},
      {"maintenance", sampled(pool.maintenance, [](const auto &state) -> Json {
         return {{"attempts", state.attempts}, {"compactions", state.compactions},
                 {"copied_bytes", state.copied_bytes}, {"elapsed_us", state.elapsed_microseconds},
                 {"move_publication_us", state.move_publication_microseconds},
                 {"demoted_layers", state.demoted_layers}, {"promoted_layers", state.promoted_layers},
                 {"maintenance_requested", state.maintenance_requested},
                 {"worker_active", state.worker_active}, {"cpu_pages", state.cpu_pages},
                 {"cpu_storage_bytes", state.cpu_storage_bytes},
                 {"active_cpu_storage_bytes", state.active_cpu_storage_bytes},
                 {"active_gpu_storage_bytes", state.active_gpu_storage_bytes},
                 {"gpu_pages", state.gpu_pages},
                 {"gpu_kv_token_layer_entries", state.gpu_kv_token_layer_entries},
                 {"cpu_layer_placements", state.cpu_layer_placements},
                 {"gpu_layer_placements", state.gpu_layer_placements},
                 {"active_cpu_model_layers", state.active_cpu_model_layers},
                 {"active_gpu_model_layers", state.active_gpu_model_layers}};
       }, pool.maintenance_supported ? ServiceObservationAvailability::TemporarilyUnavailable
                                     : ServiceObservationAvailability::NotSupported)}};
}
#endif

Json project_service(const ServiceObservationRead &read, bool detailed,
                     std::size_t concurrency) {
  if (!read.value) {
    auto result = unavailable(read.availability);
    if (!detailed && read.kv_maintenance_paused)
      result["kv_maintenance_paused"] = true;
    return result;
  }
  const auto &value = *read.value;
  Json result = {{"availability", "available"},
                 {"source", observation_identity(value)},
                 {"model_instance", model_instance_opaque_key(value.model_instance)}};
  if (!detailed) {
    result["kv_maintenance_paused"] = read.kv_maintenance_paused;
    result["scheduling"] = scheduling(value, concurrency);
    result["cpu_executor"] = sampled(value.cpu_executor, cpu_executor);
    result["cpu_dense_layers_assigned"] = value.cpu_dense_layers_assigned;
    result["gpu_resources"] = Json::array();
#ifdef VULFORMER_ENABLE_VULKAN
    for (const auto &device : value.gpu_resources)
      result["gpu_resources"].push_back(gpu_resource(device));
#endif
  }
  result["cpu_kv_token_layer_entries"] = value.cpu_kv_token_layer_entries
      ? Json(*value.cpu_kv_token_layer_entries) : Json(nullptr);
  result["cpu_kv_pool"] = sampled(value.cpu_kv_pool, cpu_kv_pool,
                                   ServiceObservationAvailability::NotApplicable);
  result["gpu_kv_pools"] = Json::array();
#ifdef VULFORMER_ENABLE_VULKAN
  for (const auto &pool : value.gpu_kv_pools)
    result["gpu_kv_pools"].push_back(gpu_kv_pool(pool, detailed));
#endif
  return result;
}

Json log_json(const RuntimeDiagnosticLog::Snapshot &log) {
  Json records = Json::array();
  for (const auto &record : log.records)
    records.push_back({{"sequence", std::to_string(record->sequence)},
                       {"unix_ms", unix_ms(record->timestamp)},
                       {"truncated", record->truncated}, {"text", record->text}});
  return {{"records", std::move(records)}, {"overwritten", log.overwritten}, {"dropped", log.dropped}};
}

Json constraint_json(const NativeConstraintObservation &constraint) {
  return {{"settled_requests", constraint.requests}, {"queries", constraint.queries},
          {"inspected_tokens", constraint.inspected_tokens}, {"callback_ns", constraint.callback_nanoseconds},
          {"terminal_mask_counts", constraint.terminal_mask_representations}};
}

const char *device_operation_name(VulkanDeviceOperationKind kind) {
  switch (kind) {
  case VulkanDeviceOperationKind::ComputeDispatch: return "compute_dispatch";
  case VulkanDeviceOperationKind::HostToDeviceCopy: return "host_to_device_copy";
  case VulkanDeviceOperationKind::DeviceToHostCopy: return "device_to_host_copy";
  case VulkanDeviceOperationKind::DeviceToDeviceCopy: return "device_to_device_copy";
  }
  return "unknown";
}

Json timing_json(const ExecutionStatusTimingSample &timing,
                 bool include_stages, bool include_devices) {
  Json stages = Json::array(), devices = Json::array(), transfers = Json::array();
  Json batches = Json::array(), waits = Json::array();
  if (include_stages) for (const auto &stage : timing.stages) {
    if (!stage.count)
      continue;
    stages.push_back({{"name", execution_diagnostic_stage_name(stage.stage)},
                      {"clock", execution_diagnostic_clock_name(stage.clock)},
                      {"count", stage.count}, {"total_ns", stage.total_nanoseconds},
                      {"max_ns", stage.maximum_nanoseconds},
                      {"thread_cpu_samples", stage.thread_cpu_samples},
                      {"thread_cpu_ns", stage.thread_cpu_nanoseconds}});
  }
  if (include_devices) for (const auto &row : timing.devices)
    devices.push_back({{"runtime", std::to_string(row.runtime_identity)},
                       {"operation", device_operation_name(row.operation.kind)},
                       {"operation_id", row.operation.stable_id},
                       {"operation_revision", row.operation.revision},
                       {"submitted", row.submitted_operations}, {"timed", row.timed_operations},
                       {"total_device_ns", row.total_device_nanoseconds}});
  if (include_devices) for (const auto &row : timing.transfers)
    transfers.push_back({{"direction", execution_diagnostic_transfer_direction_name(row.direction)},
                         {"bridge_kind", row.bridge_kind}, {"count", row.count}, {"bytes", row.bytes},
                         {"staged_count", row.staged_count},
                         {"committed_kv_page_bytes", row.committed_kv_page_bytes},
                         {"direct_write_ns", row.direct_write_nanoseconds}});
  if (include_devices) for (const auto &row : timing.batches)
    batches.push_back({{"kind", static_cast<unsigned>(row.kind)},
                       {"member_capacity", row.member_capacity}, {"row_capacity", row.row_capacity},
                       {"groups", row.groups}, {"members", row.members}, {"packed_rows", row.packed_rows},
                       {"member_count_histogram", row.member_count_histogram}});
  if (include_devices) for (const auto &row : timing.fence_waits)
    waits.push_back({{"runtime", std::to_string(row.runtime_identity)},
                     {"role", execution_diagnostic_fence_role_name(row.role)},
                     {"waits", row.waits}, {"blocking_waits", row.blocking_waits},
                     {"blocking_ns", row.blocking_nanoseconds},
                     {"max_blocking_ns", row.maximum_blocking_nanoseconds}});
  return {
      {"epoch", std::to_string(timing.epoch)}, {"stages", std::move(stages)},
      {"device_operations", std::move(devices)}, {"transfers", std::move(transfers)},
      {"batches", std::move(batches)}, {"fence_waits", std::move(waits)},
      {"dropped_device_keys", timing.dropped_device_keys},
      {"dropped_transfer_keys", timing.dropped_transfer_keys},
      {"dropped_batch_keys", timing.dropped_batch_keys},
      {"dropped_batch_histogram_groups", timing.dropped_batch_histogram_groups},
      {"dropped_fence_wait_keys", timing.dropped_fence_wait_keys}};
}

struct QueueTimingReport {
  Clock::time_point captured_at;
  std::vector<ExecutionDiagnosticDeviceTimelineSnapshot> queues;
  std::uint64_t dropped_intervals = 0, dropped_submissions = 0;
};

Json queue_timing_json(const QueueTimingReport &report) {
  Json devices = Json::array();
  for (const auto &row : report.queues) {
    devices.push_back({
        {"runtime", std::to_string(row.runtime_identity)},
        {"submissions", row.queue_submissions},
        {"timed_operations", row.timed_operations},
        {"queue_timestamp_pairs", row.queue_timestamp_pairs},
        {"device_busy_ns", row.busy_nanoseconds}, {"device_idle_ns", row.idle_nanoseconds},
        {"device_queue_empty_ns", row.queue_empty_device_nanoseconds},
        {"host_confirmed_empty_ns", row.definitely_empty_queue_nanoseconds},
        {"host_empty_upper_bound_ns", row.empty_queue_upper_bound_nanoseconds}});
  }
  return {{"sample_age_ms", duration_cast<milliseconds>(Clock::now() - report.captured_at).count()},
          {"devices", std::move(devices)}, {"dropped_intervals", report.dropped_intervals},
          {"dropped_submissions", report.dropped_submissions}};
}

void problem(httplib::Response &response, int status, const char *code,
             const char *message) {
  response.status = status;
  response.set_header("Cache-Control", "no-store");
  response.set_content(Json{{"error", {{"code", code}, {"message", message}}}}.dump(),
                       "application/json; charset=utf-8");
}

bool validator_matches(std::string_view validators, std::string_view etag) {
  while (!validators.empty()) {
    const auto separator = validators.find(',');
    auto token = validators.substr(0, separator);
    const auto first = token.find_first_not_of(" \t");
    if (first != std::string_view::npos) {
      token = token.substr(first, token.find_last_not_of(" \t") - first + 1);
      if (token.starts_with("W/"))
        token.remove_prefix(2);
      if (token == "*" || token == etag)
        return true;
    }
    if (separator == std::string_view::npos)
      return false;
    validators.remove_prefix(separator + 1);
  }
  return false;
}

struct PublicationKey {
  ServiceObservationAvailability availability =
      ServiceObservationAvailability::TemporarilyUnavailable;
  std::uint64_t source_epoch = 0, source_sequence = 0;
  std::uint64_t constraint_requests = 0;
  std::uint64_t last_log_sequence = 0, dropped_log_records = 0;
  bool kv_maintenance_paused = false;
  std::optional<std::array<std::uint64_t, 4>> admission;
  std::optional<TemplarityChatObservation> chat_template;
  std::optional<DiagnosticLog::StorageSnapshot> diagnostic_storage;

  bool operator==(const PublicationKey &) const = default;
};

struct Publication {
  PublicationKey key;
  std::uint64_t sequence = 0;
  std::string etag;
  std::string body;
  std::shared_ptr<const PagedTransformerSchedulingObservation> source;
};

struct Stream {
  explicit Stream(milliseconds cadence) : period(cadence) {}
  const milliseconds period;
  std::mutex mutex;
  Clock::time_point next_refresh{};
  bool refreshing = false;
  std::uint64_t capture_requests = 0;
  std::shared_ptr<const Publication> cached;
};

} // namespace

class WebStatus::Impl {
public:
  Impl(const vulformer_service *service, std::string display_name,
       std::string cpu_model_name, std::size_t concurrency,
       milliseconds status_period,
       milliseconds map_period, const ExecutionDiagnosticTimingSession *timing,
       const RuntimeDiagnosticLog &log, const DiagnosticLog *diagnostic_log,
       unsigned log_level)
      : service_(service), display_name_(std::move(display_name)),
        cpu_model_name_(std::move(cpu_model_name)), concurrency_(concurrency),
        timing_(timing),
        log_(log), diagnostic_log_(diagnostic_log), log_level_(log_level),
        mtp_configuration_(native_model_service_mtp_configuration(service)),
        status_(status_period), status_stages_(status_period),
        status_devices_(status_period), status_without_timing_(status_period),
        throughput_(seconds(1)), map_(map_period) {
    std::random_device random;
    epoch_ = std::to_string((std::uint64_t{random()} << 32) | random());
  }

  static void mount(httplib::Server &server, const Resolver &resolve) {
    server.Get(status_route, [resolve](const auto &request, auto &response) {
      const auto view = resolve();
      auto &status = *view->impl_;
      // Select only the requested optional timing data; omitted input retains
      // the original full API response. Each view keeps its own validator and
      // shared refresh election, without a per-client publication owner.
      response.set_header("Connection", "close");
      if (!request.params.empty() &&
          (request.params.size() != 1 || request.params.count("timing") != 1)) {
        problem(response, 400, "INVALID_STATUS_TIMING",
                "Status accepts one optional timing query parameter");
        return;
      }
      const auto timing = request.has_param("timing")
          ? request.get_param_value("timing") : "all";
      if (timing == "all")
        status.serve(status.status_, StatusProjection::Status, request, response);
      else if (timing == "stages")
        status.serve(status.status_stages_, StatusProjection::StatusStages, request, response);
      else if (timing == "devices")
        status.serve(status.status_devices_, StatusProjection::StatusDevices, request, response);
      else if (timing == "none")
        status.serve(status.status_without_timing_, StatusProjection::StatusWithoutTiming, request, response);
      else
        problem(response, 400, "INVALID_STATUS_TIMING",
                "timing must be all, stages, devices or none");
    });
    server.Get(throughput_route, [resolve](const auto &request, auto &response) {
      const auto view = resolve();
      auto &status = *view->impl_;
      status.serve(status.throughput_, StatusProjection::Throughput, request, response);
    });
    server.Get("/vulformer/v1/throughput/stream", [resolve, &server](const auto &, auto &response) {
      response.set_header("Cache-Control", "private, no-store");
      response.set_header("X-Accel-Buffering", "no");
      response.set_chunked_content_provider("text/event-stream; charset=utf-8",
          [resolve, &server, epoch = std::string{}, last = std::uint64_t{}, next = Clock::time_point{}]
          (std::size_t, httplib::DataSink &sink) mutable {
            // Only the HTTP worker waits. No engine lock spans the wait or write.
            std::this_thread::sleep_until(next);
            if (!server.is_running() || !sink.is_writable()) return false;
            const auto history = [&] {
              const auto view = resolve();
              if (epoch != view->impl_->epoch_) {
                epoch = view->impl_->epoch_;
                last = 0;
              }
              return native_model_service_token_throughput(view->impl_->service_);
            }();
            next = Clock::now() + ServiceTokenThroughput::interval;
            Json samples = Json::array();
            if (history) {
              for (const auto &sample : history->samples()) {
                if (sample.sequence <= last) continue;
                samples.push_back(project_throughput_sample(sample, epoch));
                last = sample.sequence;
                next = sample.ended_at + ServiceTokenThroughput::interval;
              }
            }
            const std::string frame = samples.empty() ? ": waiting\n\n"
                : "data: " + samples.dump() + "\n\n";
            return sink.write(frame.data(), frame.size());
          });
    });
    server.Get(runtime_log_route, [resolve](const auto &request, auto &response) {
      const auto view = resolve();
      auto &status = *view->impl_;
      status.serve_log(request, response);
    });
    server.Get(map_route, [resolve](const auto &request, auto &response) {
      const auto view = resolve();
      auto &status = *view->impl_;
      status.serve(status.map_, StatusProjection::KvMap, request, response);
    });
    server.Get(range_route, [resolve](const auto &request, auto &response) {
      const auto view = resolve();
      auto &status = *view->impl_;
      status.serve_range(request, response);
    });
  }

  void note_queue_timing(const ExecutionDiagnosticObservationSnapshot &source) noexcept {
    try {
      auto next = std::make_shared<QueueTimingReport>();
      next->captured_at = Clock::now();
      next->dropped_intervals = source.dropped_device_intervals;
      next->dropped_submissions = source.dropped_queue_submission_events;
      for (const auto &row : source.device_timelines)
        if (row.occupied)
          next->queues.push_back(row);
      std::shared_ptr<const QueueTimingReport> detached = std::move(next);
      {
        // O(1) swap. The monitor has already released its timing owner.
        std::lock_guard lock(queue_timing_mutex_);
        queue_timing_.swap(detached);
      }
    } catch (...) {
      // Keep the preceding report on allocation failure.
    }
  }

  void log_cohort_rows() noexcept {
    if (!service_)
      return;
    try {
      const auto observed = native_model_service_request_observation(service_, false);
      const auto &snapshot = observed.service.value;
      if (!snapshot)
        return;
      const auto identity = std::pair{snapshot->epoch, snapshot->sequence};
      if (identity == logged_cohort_observation_)
        return;
      logged_cohort_observation_ = identity;
      if (!snapshot->executing && snapshot->traversals.empty() &&
          snapshot->physical_claims.empty())
        return;
      const auto slots = observed.admission
          ? static_cast<std::size_t>(observed.admission->allocated_capacity) : concurrency_;
      const auto groups = cohort_rows(*snapshot, std::max(maximum_scheduling_rows, slots));
      const auto composition = [](const Json &groups) {
        std::string rows, roles;
        for (const auto &group : groups) {
          if (!rows.empty()) {
            rows += '|';
            roles += '|';
          }
          bool first = true;
          for (const auto &member : group) {
            if (!first) {
              rows += ':';
              roles += ':';
            }
            first = false;
            rows += member["rows"].is_null() ? "?" : member["rows"].dump();
            roles += member["kind"].is_null() ? "?" : member["kind"].get<std::string>();
          }
        }
        return std::pair{std::move(rows), std::move(roles)};
      };
      auto [rows, roles] = composition(groups);
      const auto plan = cohort_plan(snapshot->cohort_plan, snapshot->cohort_plan_source);
      auto [plan_rows, plan_roles] = plan.is_null()
          ? std::pair<std::string, std::string>{} : composition(plan["groups"]);
      auto [submitted_rows, submitted_roles] =
          composition(cohort_composition(snapshot->submitted_cohorts));
      emit_diagnostic_record("COHORT_ROWS " + Json{
          {"source", observation_identity(*snapshot)},
          {"executing", snapshot->executing},
          {"physical_rows", snapshot->physical_rows},
          {"backing_rows", snapshot->backing_rows},
          {"mtp_attention_rows", snapshot->mtp_attention_rows},
          {"cpu_attention_reserved_rows", snapshot->cpu_attention_reserved_rows},
          {"traversals", snapshot->traversals.size()},
          {"physical_claims", snapshot->physical_claims.size()},
          {"plan_generation", snapshot->cohort_plan.generation
               ? Json(std::to_string(snapshot->cohort_plan.generation)) : Json(nullptr)},
          {"plan_source", snapshot->cohort_plan_source},
          {"plan_rows", plan_rows.empty() ? "—" : plan_rows}, {"plan_roles", plan_roles},
          {"submitted_rows", submitted_rows.empty() ? "—" : submitted_rows},
          {"submitted_maintenance_drains", submitted_maintenance_drains(*snapshot)},
          {"submitted_roles", submitted_roles},
          {"rows", rows.empty() ? "—" : rows}, {"roles", roles},
      }.dump() + "\n");
    } catch (...) {
      // Optional diagnostics cannot interrupt the monitor or request progress.
    }
  }

private:
  std::shared_ptr<const QueueTimingReport> queue_timing() {
    // O(1) copy. Do not wait for the old report to be retired.
    std::unique_lock lock(queue_timing_mutex_, std::try_to_lock);
    return lock.owns_lock() ? queue_timing_ : nullptr;
  }

  std::shared_ptr<const Publication> refresh(Stream &stream,
                                             StatusProjection projection) {
    std::shared_ptr<const Publication> previous;
    std::uint64_t capture_requests = 0;
    {
      // O(1) election. While one observer samples and serializes, everyone
      // else can return the previous publication without waiting on it.
      std::lock_guard lock(stream.mutex);
      previous = stream.cached;
      if (stream.refreshing ||
          (projection != StatusProjection::Throughput && Clock::now() < stream.next_refresh))
        return previous;
      stream.refreshing = true;
      capture_requests = ++stream.capture_requests;
    }
    std::shared_ptr<const Publication> published;
    try {
      published = capture(stream.period, projection, previous, capture_requests);
    } catch (...) {
      // A failed optional projection leaves the preceding validator and
      // capture date intact. Inference and other routes are unaffected.
    }
    {
      // O(1) publication, with old value destruction outside this lock.
      std::lock_guard lock(stream.mutex);
      if (published)
        stream.cached = published;
      stream.next_refresh = Clock::now() + stream.period;
      stream.refreshing = false;
    }
    return published ? published : previous;
  }

  std::shared_ptr<const Publication>
  capture(milliseconds period, StatusProjection projection,
          const std::shared_ptr<const Publication> &previous,
          std::uint64_t capture_requests) {
    const bool detailed = projection == StatusProjection::KvMap;
    const bool status = projection != StatusProjection::KvMap &&
                        projection != StatusProjection::Throughput;
    const bool stage_timing = projection == StatusProjection::Status ||
                              projection == StatusProjection::StatusStages;
    const bool device_timing = projection == StatusProjection::Status ||
                               projection == StatusProjection::StatusDevices;
    // Throughput has its own fixed-window engine counter. It must not ask the
    // coordinator for a full scheduling/resource observation just to draw a rate.
    const auto throughput = projection == StatusProjection::Throughput
        ? native_model_service_token_throughput(service_) : std::nullopt;
    const auto latest_throughput = throughput ? throughput->latest() : std::nullopt;
    auto observed = projection == StatusProjection::Throughput
        ? NativeServiceObservation{}
        : native_model_service_request_observation(service_, detailed);
    const auto &read = observed.service;
    // A busy facade is not a newer state. Keep any cached observation until
    // another sample is ready, retaining its original source timestamp.
    if (projection != StatusProjection::Throughput && !read.value && previous && previous->source &&
        read.availability == ServiceObservationAvailability::TemporarilyUnavailable)
      return {};
    const auto diagnostics = status ? log_.try_snapshot() : std::nullopt;
    PublicationKey key;
    key.availability = read.availability;
    if (projection == StatusProjection::Throughput) {
      key.availability = latest_throughput ? ServiceObservationAvailability::Available
                                   : ServiceObservationAvailability::TemporarilyUnavailable;
      key.source_sequence = latest_throughput ? latest_throughput->sequence : 0;
    }
    key.kv_maintenance_paused = status && read.kv_maintenance_paused;
    if (status) {
      if (diagnostic_log_) {
        key.diagnostic_storage = diagnostic_log_->try_storage_snapshot();
        if (!key.diagnostic_storage && previous)
          key.diagnostic_storage = previous->key.diagnostic_storage;
      }
      key.chat_template = std::move(observed.chat_template);
      if (!key.chat_template && previous) key.chat_template = previous->key.chat_template;
      if (const auto &admission = observed.admission)
        key.admission = std::array{admission->target, admission->effective_limit,
                                   admission->allocated_capacity, admission->in_use};
      else if (previous)
        key.admission = previous->key.admission;
    }
    if (read.value) {
      key.source_epoch = read.value->epoch;
      key.source_sequence = read.value->sequence;
    }
    if (status && observed.constraints)
      key.constraint_requests = observed.constraints->requests;
    if (diagnostics) {
      key.dropped_log_records = diagnostics->dropped;
      if (!diagnostics->records.empty())
        key.last_log_sequence = diagnostics->records.back()->sequence;
    }
    if (previous && previous->key == key)
      return {};

    auto next = std::make_shared<Publication>();
    next->key = key;
    next->source = read.value;
    next->sequence = previous ? previous->sequence + 1 : 1;
    const auto stream = status ? "status" : detailed ? "kv-map" : "throughput";
    const auto validator_stream = projection == StatusProjection::StatusStages
        ? "status-stages" : projection == StatusProjection::StatusDevices
        ? "status-devices" : projection == StatusProjection::StatusWithoutTiming
        ? "status-without-timing" : stream;
    const std::string schema_version = "v2";
    next->etag = "\"vulformer-" + std::string(validator_stream) + "-" + schema_version + "-" + epoch_ + "-" +
                 std::to_string(next->sequence) + "\"";
    // An explicit live admission limit may be lower than the number already
    // executing. Keep a row for every allocated slot, including those peers.
    const auto request_slots = key.admission
        ? static_cast<std::size_t>((*key.admission)[2]) : concurrency_;
    Json payload = {
        {"schema", "vulformer." + std::string(stream) + "." + schema_version},
        {"publication", {{"epoch", epoch_}, {"sequence", std::to_string(next->sequence)},
                         {"interval_ms", period.count()}, {"capture_requests", capture_requests},
                         {"serializations", next->sequence},
                         {"unix_ms", unix_ms(system_clock::now())}}},
        {"service", status || detailed ? project_service(read, detailed, request_slots)
                                         : project_throughput(throughput, epoch_)}};
    if (status || detailed)
      payload["model_display_name"] = display_name_;
    if (status) {
      if (!cpu_model_name_.empty()) payload["cpu_model_name"] = cpu_model_name_;
      if (const auto &chat = key.chat_template) {
        using Python = TemplarityChatObservation::Python;
        const char *support = "unknown";
        switch (chat->python) {
        case Python::Unknown: break;
        case Python::Installed: support = "installed"; break;
        case Python::Available: support = "available"; break;
        case Python::Disabled: support = "disabled"; break;
        case Python::Unavailable: support = "unavailable"; break;
        }
        payload["chat_template"] = {
            {"engine", "Templarity"},
            {"last_renderer", chat->last_renderer == TemplarityChatBackend::Native ? "native" : "python"},
            {"native_renders", chat->native_renders}, {"python_renders", chat->python_renders},
            {"python_support", support}, {"reason", chat->reason}};
      }
      Json mtp{{"enabled", mtp_configuration_.has_value()}};
      if (const auto &configuration = mtp_configuration_) {
        mtp["projection_provider"] = configuration->vulkan_projections ? "vulkan" : "cpu";
        if (!configuration->device_name.empty())
          mtp["device_name"] = configuration->device_name;
        if (!configuration->cpu_reason.empty())
          mtp["cpu_reason"] = configuration->cpu_reason;
        mtp["configured_draft_tokens"] = configuration->draft_tokens
            ? Json(configuration->draft_tokens) : Json(nullptr);
        const auto range = read.value ? read.value->mtp_draft_token_range : std::nullopt;
        mtp["active_draft_tokens"] = range
            ? Json{{"min", range->first}, {"max", range->second}} : Json(nullptr);
        if (!configuration->draft_tokens && configuration->vulkan_projections) {
          auto &active = mtp["auto_requests"] = Json::array();
          if (read.value)
            for (const auto &request : read.value->requests) {
              if (!request.mtp_auto_draft)
                continue;
              const auto &draft = *request.mtp_auto_draft;
              active.push_back({
                  {"identity", request_key(request.handle)},
                  {"target_tokens", draft.target_tokens},
                  {"previous_target_tokens", draft.previous_target_tokens
                      ? Json(*draft.previous_target_tokens) : Json(nullptr)},
                  {"mean_accepted_tokens", draft.mean_accepted_tokens
                      ? Json(*draft.mean_accepted_tokens) : Json(nullptr)}});
            }
        }
        if (read.value) {
          mtp["verification_rounds"] = read.value->mtp_verification_rounds;
          mtp["accepted_draft_tokens"] = read.value->mtp_accepted_draft_tokens;
        }
      }
      payload["mtp"] = std::move(mtp);
      const auto memory = host_memory_usage();
      payload["host_memory_available_bytes"] = memory.available
          ? Json(*memory.available) : Json(nullptr);
      payload["host_memory_total_bytes"] = memory.total
          ? Json(*memory.total) : Json(nullptr);
      payload["process_resident_memory_bytes"] = memory.process_resident
          ? Json(*memory.process_resident) : Json(nullptr);
      payload["settings"] = {{"concurrency", request_slots}};
      Json logging{{"enabled", diagnostic_log_ != nullptr}, {"log_level", log_level_}};
      if (const auto &storage = key.diagnostic_storage) {
        logging["writable"] = storage->writable;
        logging["used_bytes"] = storage->used_bytes;
        logging["budget_bytes"] = storage->budget_bytes;
        logging["previous_crash_bytes"] = storage->previous_crash_bytes;
        logging["has_previous_crash"] = storage->has_previous_crash;
      }
      payload["diagnostic_logging"] = std::move(logging);
      if (key.admission) {
        const auto &[target, effective, allocated, in_use] = *key.admission;
        payload["settings"]["admission"] = {{"target", target},
            {"effective_limit", effective}, {"allocated_capacity", allocated},
            {"in_use", in_use}};
      }
      payload["constraints"] = sampled(observed.constraints, constraint_json);
      payload["diagnostics"] = sampled(diagnostics, log_json,
          ServiceObservationAvailability::TemporarilyUnavailable);
      if (stage_timing || device_timing)
        payload["timing"] = sampled(timing_ ? timing_->try_status_sample() : std::nullopt,
            [&](const auto &value) { return timing_json(value, stage_timing, device_timing); },
            timing_ ? ServiceObservationAvailability::TemporarilyUnavailable
                    : ServiceObservationAvailability::NotApplicable);
      if (device_timing) {
        const auto queue = timing_ ? queue_timing() : nullptr;
        payload["queue_timing"] = queue
            ? Json{{"availability", "available"}, {"value", queue_timing_json(*queue)}}
            : unavailable(timing_ ? ServiceObservationAvailability::TemporarilyUnavailable
                                  : ServiceObservationAvailability::NotApplicable);
      }
    }
    // An existing log producer can emit truncated UTF-8; preserve the valid
    // portion without failing publication of unrelated resource data.
    next->body = payload.dump(-1, ' ', false, Json::error_handler_t::replace);
    return next;
  }

  void serve(Stream &stream, StatusProjection projection, const httplib::Request &request,
             httplib::Response &response) {
    // HTTP workers own connections, including idle keep-alive time. Status
    // polls release their connection so the next inference request can enter.
    response.set_header("Connection", "close");
    const auto started = Clock::now();
    auto published = refresh(stream, projection);
    response.set_header("Server-Timing", "status;dur=" + std::to_string(
        duration<double, std::milli>(Clock::now() - started).count()));
    if (!published) {
      problem(response, 503, "STATUS_UNAVAILABLE", "Status has no publication yet");
      return;
    }
    response.set_header("Cache-Control", "private, no-cache");
    response.set_header("ETag", published->etag);
    if (published->source)
      response.set_header(sample_age_header,
                          std::to_string(sample_age_ms(*published->source)));
    if (validator_matches(request.get_header_value("If-None-Match"), published->etag)) {
      response.status = 304;
      return;
    }
    response.status = 200;
    const auto size = published->body.size();
    response.set_content_provider(size, "application/json; charset=utf-8",
        [published = std::move(published)](std::size_t offset, std::size_t length,
                                           httplib::DataSink &sink) {
          return sink.write(published->body.data() + offset, length);
        });
  }

  void serve_log(const httplib::Request &request, httplib::Response &response) {
    response.set_header("Connection", "close");
    const auto log = log_.try_snapshot();
    if (!log) {
      problem(response, 503, "RUNTIME_LOG_UNAVAILABLE", "Runtime log is temporarily unavailable");
      return;
    }
    const auto last_sequence = log->records.empty() ? 0 : log->records.back()->sequence;
    const auto etag = "\"vulformer-runtime-log-v1-" + epoch_ + "-" +
                      std::to_string(last_sequence) + "-" + std::to_string(log->dropped) + "\"";
    response.set_header("Cache-Control", "private, no-cache");
    response.set_header("ETag", etag);
    if (validator_matches(request.get_header_value("If-None-Match"), etag)) {
      response.status = 304;
      return;
    }
    const Json payload = {
        {"schema", "vulformer.runtime-log.v1"},
        {"publication", {{"epoch", epoch_}, {"interval_ms", status_.period.count()}}},
        {"diagnostics", {{"availability", "available"}, {"value", log_json(*log)}}}};
    response.set_content(payload.dump(-1, ' ', false, Json::error_handler_t::replace),
                         "application/json; charset=utf-8");
  }

  void serve_range(const httplib::Request &request, httplib::Response &response) {
    response.set_header("Connection", "close");
#ifdef VULFORMER_ENABLE_VULKAN
    std::array<std::uint64_t, 6> coordinates{};
    for (std::size_t i = 0; i < coordinates.size(); ++i) {
      const auto text = request.matches[i + 1].str();
      const auto end = text.data() + text.size();
      const auto parsed = std::from_chars(text.data(), end, coordinates[i]);
      if (parsed.ec != std::errc{} || parsed.ptr != end) {
        problem(response, 400, "INVALID_KV_RANGE", "KV map coordinates must fit in uint64");
        return;
      }
    }
    const auto [epoch, sequence, pool_id, buffer_id, first, length] = coordinates;
    if (!length || length > maximum_kv_observation_range_records ||
        buffer_id > std::numeric_limits<std::size_t>::max() ||
        first > std::numeric_limits<std::size_t>::max()) {
      problem(response, 400, "INVALID_KV_RANGE", "KV map range exceeds the coordinate or length limit");
      return;
    }
    std::shared_ptr<const Publication> map;
    {
      // O(1) cache lookup, independent of the capture cadence.
      std::lock_guard lock(map_.mutex);
      map = map_.cached;
    }
    if (!map || !map->source || map->source->epoch != epoch ||
        map->source->sequence != sequence) {
      problem(response, 409, "KV_MAP_EXPIRED", "Fetch the current KV map before requesting an exact range");
      return;
    }
    for (const auto &pool : map->source->gpu_kv_pools) {
      if (!pool.layout || pool.layout->identity != pool_id)
        continue;
      const auto entries = observed_kv_range_records(*pool.layout, buffer_id, first, length);
      if (!entries)
        break;
      const auto &buffer = pool.layout->buffers[buffer_id];
      Json slots = Json::array();
      for (const auto &range : *entries)
        slots.push_back({{"record", first + slots.size()}, {"byte_offset", range.byte_offset},
                         {"bytes", range.bytes}, {"generation", range.state.generation()},
                         {"state", slot_states[static_cast<std::size_t>(range.state.state())]}});
      const Json payload = {
          {"schema", "vulformer.kv-range.v2"},
          {"source", observation_identity(*map->source)},
          {"pool", std::to_string(pool_id)}, {"buffer", buffer_id}, {"first_record", first},
          {"role_generation", std::to_string(buffer.summary.role_generation)},
          {"slot_generation_epoch", std::to_string(buffer.generation_epoch)},
          {"ranges", std::move(slots)}};
      response.status = 200;
      response.set_header("Cache-Control", "private, no-store");
      response.set_content(payload.dump(), "application/json; charset=utf-8");
      return;
    }
#else
    (void)request;
#endif
    problem(response, 404, "KV_RANGE_UNAVAILABLE", "This snapshot has no exact records for that range");
  }

  const vulformer_service *service_;
  const std::string display_name_;
  const std::string cpu_model_name_;
  const std::size_t concurrency_;
  const ExecutionDiagnosticTimingSession *const timing_;
  const RuntimeDiagnosticLog &log_;
  const DiagnosticLog *diagnostic_log_;
  unsigned log_level_;
  const std::optional<NativeMtpConfiguration> mtp_configuration_;
  std::string epoch_;
  Stream status_, status_stages_, status_devices_, status_without_timing_,
      throughput_, map_;
  std::mutex queue_timing_mutex_;
  std::shared_ptr<const QueueTimingReport> queue_timing_;
  std::pair<std::uint64_t, std::uint64_t> logged_cohort_observation_{};

};

WebStatus::WebStatus(const vulformer_service *service, std::string display_name,
                     std::string cpu_model_name, std::size_t concurrency,
                     std::chrono::milliseconds status_period,
                     std::chrono::milliseconds map_period,
                     const ExecutionDiagnosticTimingSession *timing,
                     const RuntimeDiagnosticLog &log,
                     const DiagnosticLog *diagnostic_log, unsigned log_level)
    : impl_(std::make_unique<Impl>(service, std::move(display_name),
                                   std::move(cpu_model_name), concurrency,
                                   status_period, map_period, timing, log,
                                   diagnostic_log, log_level)) {}

WebStatus::~WebStatus() = default;

void WebStatus::mount(httplib::Server &server, Resolver resolve) {
  Impl::mount(server, resolve);
}

void WebStatus::log_cohort_rows() noexcept { impl_->log_cohort_rows(); }

void WebStatus::note_queue_timing(const ExecutionDiagnosticObservationSnapshot &report) noexcept {
  impl_->note_queue_timing(report);
}

} // namespace vulformer::web_chat
