#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/local_prepared_vulkan_weight_group.hpp"
#include "execution/vulkan_provider/vulkan_kv_page_storage.hpp"
#endif
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_execution_adapter.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"
#include "core/checked/checked.hpp"
#include "execution/architectures/common/typed_multi_request_service.hpp"
#include "execution/architectures/composition/production_service_admission.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/facade/production_engine_backend_config.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"
#include "execution/facade/production_engine_construction.hpp"
#include "execution/facade/production_engine_facade.hpp"

#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace vulformer {
namespace {

// Converts allocator/backend-owned byte counts into the facade's common
// diagnostic view without re-planning any capacity.
template <typename Backend>
std::function<ProductionMemorySnapshot()>
make_memory_snapshot_provider(const Backend &backend) {
  std::shared_ptr<CpuLayeredKvPageManager> page_manager;
  if constexpr (requires { backend.page_manager; })
    page_manager = backend.page_manager;
#ifdef VULFORMER_ENABLE_VULKAN
  const auto vulkan_backend = [&] {
    if constexpr (requires { backend.vulkan_backend; })
      return backend.vulkan_backend;
    else
      return nullptr;
  }();
  const auto fixed_pool =
      [&]() -> std::shared_ptr<VulkanKvFixedBufferRegistry> {
    if constexpr (requires { backend.gpu_kv_fixed_buffers; })
      return backend.gpu_kv_fixed_buffers;
    else
      return {};
      }();
  const auto local_backends = [&]()
      -> std::shared_ptr<const LocalExecutableVulkanBackendGroup> {
    if constexpr (requires { backend.local_backends; })
      return backend.local_backends;
    else
      return {};
  }();
  const bool local_gpu_kv = [&] {
    if constexpr (requires { backend.local_gpu_kv; })
      return backend.local_gpu_kv;
    else
      return false;
  }();
#endif
  return [page_manager
#ifdef VULFORMER_ENABLE_VULKAN
          ,
          vulkan_backend, fixed_pool, local_backends, local_gpu_kv
#endif
  ] {
    ProductionMemorySnapshot result;
#ifdef VULFORMER_ENABLE_VULKAN
    const auto add_bytes = [](std::size_t left, std::size_t right) {
      const auto value = checked::try_add(left, right);
      if (!value)
        throw std::overflow_error("production memory snapshot overflows");
      return value.value();
    };
#endif
    if (page_manager) {
      const auto bytes_per_slot = page_manager->allocation_bytes_per_slot();
      const auto capacity = checked::try_multiply(
          static_cast<std::size_t>(page_manager->total_slots()),
          bytes_per_slot);
      if (!capacity)
        throw std::overflow_error("CPU KV memory snapshot overflows");
      result.host_kv_available = true;
      result.host_kv_allocated_bytes = page_manager->underlying_manager()->allocated_bytes();
      result.host_kv_capacity_bytes = capacity.value();
    }
#ifdef VULFORMER_ENABLE_VULKAN
    if (local_backends && local_gpu_kv) {
      result.kv_residency_available = true;
      std::set<const VulkanRuntime *> sampled;
      for (const auto &entry : local_backends->entries()) {
        if (!sampled.insert(entry.runtime.get()).second)
          continue;
        const auto &metrics = entry.runtime->instrumentation();
        result.kv_demotion_bytes = add_bytes(
            result.kv_demotion_bytes,
            metrics.kv_demotion_bytes.load(std::memory_order_relaxed));
        result.kv_promotion_bytes = add_bytes(
            result.kv_promotion_bytes,
            metrics.kv_promotion_bytes.load(std::memory_order_relaxed));
        result.kv_evacuation_bytes = add_bytes(
            result.kv_evacuation_bytes,
            metrics.kv_evacuation_bytes.load(std::memory_order_relaxed));
      }
    }
    if constexpr (requires { vulkan_backend->snapshot(); }) {
      if (vulkan_backend) {
        const auto snapshot = [&] {
          if constexpr (std::is_same_v<
                            typename std::remove_cv_t<
                                decltype(vulkan_backend)>::element_type,
                            TransformerVulkanBackend>)
            return vulkan_backend->snapshot(false);
          else
            return vulkan_backend->snapshot();
        }();
        const auto &limits = vulkan_backend->limits();
        result.device_available = true;
        result.device_model_bytes = snapshot.resident_bytes;
        if constexpr (std::is_same_v<
                          typename std::remove_cv_t<
                              decltype(vulkan_backend)>::element_type,
                          TransformerVulkanBackend>) {
          result.device_weight_breakdown_available = true;
          result.device_workspace_available = true;
          result.staging_capacity_available = true;
          result.device_peak_available = true;
          result.kv_residency_available = true;
          const auto runtime = vulkan_backend->selected_runtime();
          result.device_live_allocation_bytes =
              runtime->device_local_live_buffer_allocation_bytes();
          result.device_peak_allocation_bytes =
              runtime->device_local_peak_buffer_allocation_bytes();
          const auto &metrics = runtime->instrumentation();
          if (!local_gpu_kv) {
            result.kv_demotion_bytes =
                metrics.kv_demotion_bytes.load(std::memory_order_relaxed);
            result.kv_promotion_bytes =
                metrics.kv_promotion_bytes.load(std::memory_order_relaxed);
            result.kv_evacuation_bytes =
                metrics.kv_evacuation_bytes.load(std::memory_order_relaxed);
          }
          result.weight_to_kv_transitions =
              metrics.weight_to_kv_transitions.load(std::memory_order_relaxed);
          result.weight_reload_bytes = snapshot.weight_reload_bytes;
          result.selected_activation_transfer_available = true;
          result.selected_activation_d2h_operations =
              snapshot.selected_activation_d2h_operations;
          result.selected_activation_d2h_bytes =
              snapshot.selected_activation_d2h_bytes;
          result.selected_activation_h2d_operations =
              snapshot.selected_activation_h2d_operations;
          result.selected_activation_h2d_bytes =
              snapshot.selected_activation_h2d_bytes;
          result.expert_selected_d2h_operations =
              snapshot.expert_selected_d2h_operations;
          result.expert_selected_d2h_bytes = snapshot.expert_selected_d2h_bytes;
          result.expert_selected_h2d_operations =
              snapshot.expert_selected_h2d_operations;
          result.expert_selected_h2d_bytes = snapshot.expert_selected_h2d_bytes;
          result.expert_contribution_d2h_operations =
              snapshot.expert_contribution_d2h_operations;
          result.expert_contribution_d2h_bytes =
              snapshot.expert_contribution_d2h_bytes;
          result.expert_merged_h2d_operations =
              snapshot.expert_merged_h2d_operations;
          result.expert_merged_h2d_bytes = snapshot.expert_merged_h2d_bytes;
          // The configured KV owner may be independent of model residency.
          // Observe that pool too; imported weights are only one composition.
          auto pool = fixed_pool;
          // The provider closure precedes service construction. Native explicit
          // pools are now retained by the backend only after that construction.
          if constexpr (requires { vulkan_backend->fixed_weight_registry(); })
            if (!pool)
              pool = vulkan_backend->fixed_weight_registry();
          if (pool) {
            for (const auto bytes : pool->charge_by_heap())
              result.fixed_pool_allocation_bytes =
                  add_bytes(result.fixed_pool_allocation_bytes, bytes);
            for (std::uint32_t id = 0; id < pool->buffer_count(); ++id) {
              const auto pages = pool->snapshot(id);
              result.fixed_pool_free_pages =
                  add_bytes(result.fixed_pool_free_pages, pages.free_pages);
              result.fixed_pool_reserved_pages = add_bytes(
                  result.fixed_pool_reserved_pages, pages.reserved_pages);
              result.fixed_pool_occupied_pages = add_bytes(
                  result.fixed_pool_occupied_pages, pages.occupied_pages);
              result.fixed_pool_retiring_pages =
                  add_bytes(result.fixed_pool_retiring_pages,
                            pages.retirement_pending_pages);
            }
          }
          result.weight_source_available = true;
          result.weight_source_bytes = snapshot.weight_source_bytes;
          result.device_weight_bytes = snapshot.weight_resident_device_bytes;
          result.device_immutable_auxiliary_bytes =
              snapshot.resident_bytes - snapshot.weight_resident_device_bytes;
          result.device_shared_workspace_bytes =
              add_bytes(limits.request_workspace_bytes,
                        limits.attention_bridge.device_bytes);
          result.device_request_workspace_bytes =
              snapshot.request_workspace_bytes;
          result.device_peak_request_workspace_bytes =
              snapshot.peak_request_workspace_bytes;
          result.device_maximum_request_workspace_bytes =
              limits.maximum_request_workspace_bytes;
          result.device_transient_capacity_bytes =
              limits.packed_gemm.transient_device_bytes;
          result.device_staging_capacity_bytes = add_bytes(
              add_bytes(limits.expert_batch_transfer_staging_bytes,
                        limits.packed_cache.preparing_device_staging_bytes),
              add_bytes(limits.attention_bridge.staging_bytes,
                        add_bytes(limits.maximum_request_transfer_staging_bytes,
                                  snapshot.decode_mapped_staging_bytes)));
          result.host_staging_capacity_bytes =
              add_bytes(limits.expert_batch_host_staging_bytes,
                        limits.packed_cache.preparing_host_upload_bytes);
          const auto requirement =
              vulkan_backend->selected_device_memory_requirement();
          result.device_construction_peak_bytes =
              requirement.model_construction_peak_bytes;
          result.device_execution_peak_bytes = requirement.execution_peak_bytes;
        } else {
          result.staging_capacity_available = true;
          result.device_staging_capacity_bytes =
              add_bytes(limits.expert_device_staging_bytes,
                        limits.request_transfer_staging_bytes);
          result.host_staging_capacity_bytes = limits.expert_host_staging_bytes;
        }
      }
    }
#endif
    return result;
  };
}

template <typename Model>
ProductionServiceMetadata metadata_for(
    const Model &model, ProductionEngineModelKind kind,
    std::size_t maximum_sequence_length, std::size_t vocabulary_size,
    std::size_t max_pending_submissions, std::size_t max_completed_results,
    bool owns_cpu_runtime, bool paged_kv,
    ProductionServiceMetadata::TokenizerVocabularyBinding tokenizer_binding) {
  ProductionServiceMetadata result;
  result.model_kind = kind;
  if constexpr (requires { model.identity().model_instance; })
    result.model_instance = model.identity().model_instance;
  else
    result.model_instance = model.model_instance();
  if constexpr (requires { model.identity().model_id; })
    result.model_id = model.identity().model_id;
  else if constexpr (std::is_same_v<Model, DenseTransformerExecutionModel>)
    result.model_id = model.qwen4()->model_id;
  else
    result.model_id = model.model_id();
  if constexpr (requires { model.identity().revision; })
    result.model_revision = model.identity().revision;
  else if constexpr (requires { model.revision(); })
    result.model_revision = model.revision();
  result.maximum_sequence_length = maximum_sequence_length;
  result.vocabulary_size = vocabulary_size;
  result.max_pending_submissions = max_pending_submissions;
  result.max_completed_results = max_completed_results;
  result.owns_cpu_runtime = owns_cpu_runtime;
  result.paged_kv = paged_kv;
  result.tokenizer_vocabulary = tokenizer_binding;
  return result;
}

template <typename TypedHandle>
TypedHandle typed_handle(ProductionServiceHandle handle) noexcept {
  return {handle.request_id, handle.request_epoch};
}

template <typename TypedHandle>
ProductionServiceHandle common_handle(TypedHandle handle) noexcept {
  return {handle.request_id, handle.request_epoch};
}

template <typename TypedResult>
ProductionServiceResult common_result(TypedResult result) {
  ProductionServiceResult translated{common_handle(result.handle),
                                     result.prompt_token_count,
                                     std::move(result.generated_token_ids),
                                     result.stop_reason, result.cancelled};
  if constexpr (requires {
                  result.continuation;
                  result.reused_prompt_tokens;
                }) {
    translated.continuation = result.continuation;
    translated.reused_prompt_tokens = result.reused_prompt_tokens;
  }
  if constexpr (requires { result.normalized_hidden_states; })
    translated.normalized_hidden_states = std::move(result.normalized_hidden_states);
  return translated;
}

template <typename Service, typename Submission, typename Handle,
          typename Result, typename Snapshot, typename ServiceOwner>
class TypedProductionServiceBackend final : public ProductionServiceBackend {
public:
  static_assert(std::is_base_of_v<
                TypedMultiRequestService<Submission, Handle, Result, Snapshot>,
                Service>);

  using SubmissionFactory =
      std::function<Submission(ProductionServiceSubmission)>;

  TypedProductionServiceBackend(ProductionServiceMetadata metadata,
                                ServiceOwner service_owner,
                                SubmissionFactory make_submission)
      : metadata_(std::move(metadata)),
        service_owner_(std::move(service_owner)),
        make_submission_(std::move(make_submission)) {
    if constexpr (std::is_same_v<ServiceOwner, std::unique_ptr<Service>>) {
      if (!service_owner_)
        throw std::invalid_argument("invalid production service adapter");
    }
    if (!make_submission_)
      throw std::invalid_argument("invalid production service adapter");
  }

  const ProductionServiceMetadata &metadata() const noexcept override {
    return metadata_;
  }

  // Prepare real common-service GPU grants outside facade publication. The
  // sole source-specific alternative is the explicitly CPU-only V3 service;
  // its existing native host admission stays at the same commit boundary.
  std::unique_ptr<ProductionServicePreparedBatch>
  prepare_batch(std::vector<ProductionServiceSubmission> submissions,
                std::stop_token cancelled) override {
    return prepare_translated_service_batch<Submission>(
        std::move(submissions), make_submission_,
        [this, cancelled](auto inputs) {
          if constexpr (std::is_same_v<Service, PagedTransformerMultiRequestService>)
            return service().prepare_submission_batch(std::move(inputs), cancelled);
          else {
            static_assert(std::is_same_v<Service, DeepSeekV3MultiRequestService>);
            return inputs;
          }
        },
        [this](auto &&prepared) {
          if constexpr (std::is_same_v<Service, PagedTransformerMultiRequestService>)
            return service().commit_prepared_submission(std::move(prepared));
          else {
            static_assert(std::is_same_v<Service, DeepSeekV3MultiRequestService>);
            return service().submit_batch(std::move(prepared));
          }
        });
  }

  ExecutionSlotCapacity reserve_execution_slots(std::size_t capacity) override {
    return service().reserve_execution_slots(capacity);
  }

  ExecutionSlotRetirement reclaim_idle_execution_slots(std::size_t current,
                                                        std::size_t minimum) override {
    if constexpr (requires { service().reclaim_idle_execution_slots(current, minimum); })
      return service().reclaim_idle_execution_slots(current, minimum);
    return ExecutionSlotRetirement::Unavailable;
  }

  std::shared_ptr<const ServiceExecutionActivity>
  execution_activity() const noexcept override {
    return service().execution_activity();
  }

  void start() override { service().start(); }

  bool cancel(ProductionServiceHandle handle) override {
    return service().cancel(typed_handle<Handle>(handle));
  }

  void resume_progress(ProductionServiceHandle handle) noexcept override {
    service().resume_progress(typed_handle<Handle>(handle));
  }

  std::optional<ProductionServiceResult>
  wait_result(ProductionServiceHandle handle) override {
    auto result = service().wait_result(typed_handle<Handle>(handle));
    if (!result)
      return std::nullopt;
    return common_result(std::move(*result));
  }

  void set_completion_callback(CompletionCallback callback) override {
    service().set_completion_callback(std::move(callback));
  }

  void set_progress_callback(ProgressCallback callback) override {
    service().set_progress_callback(std::move(callback));
  }

  void set_admission_capacity_callback(std::function<void()> callback) override {
    if constexpr (requires { service().set_admission_capacity_callback(std::move(callback)); })
      service().set_admission_capacity_callback(std::move(callback));
  }

  std::string
  request_diagnostics(ProductionServiceHandle handle) override {
    if constexpr (requires(Service &owner, Handle typed) {
                    owner.request_diagnostics(typed);
                  })
      return service().request_diagnostics(typed_handle<Handle>(handle));
    return ProductionServiceBackend::request_diagnostics(handle);
  }

  std::vector<AttentionWorkspaceUsage> attention_workspace_usage(bool consume) const override {
    if constexpr (requires { service().attention_workspace_usage(consume); })
      return service().attention_workspace_usage(consume);
    return {};
  }

  ServiceObservationRead request_observation(bool include_kv_slots) const override {
    if constexpr (requires { service().request_scheduling_observation(include_kv_slots); }) {
      auto value = service().request_scheduling_observation(include_kv_slots);
      return {value ? ServiceObservationAvailability::Available
                    : ServiceObservationAvailability::TemporarilyUnavailable,
              std::move(value), service().kv_maintenance_paused()};
    }
    return ProductionServiceBackend::request_observation(include_kv_slots);
  }
  std::shared_ptr<const ServiceTokenThroughput> token_throughput() const override {
    if constexpr (requires { service().token_throughput(); })
      return service().token_throughput();
    return {};
  }

  ProductionServiceSnapshot snapshot() const override {
    auto typed = service().snapshot();
    ProductionServiceSnapshot result;
    result.admitted_requests = typed.counters.admissions;
    result.prefill_tokens = typed.counters.prefill_tokens;
    result.generated_tokens = typed.counters.generated_tokens;
    if constexpr (requires { typed.counters.mtp_verification_rounds; }) {
      result.mtp_verification_rounds = typed.counters.mtp_verification_rounds;
      result.mtp_candidate_tokens = typed.counters.mtp_candidate_tokens;
      result.mtp_accepted_candidate_tokens = typed.counters.mtp_accepted_candidate_tokens;
    }
    result.pending = typed.pending;
    result.executing = service().execution_activity()->active();
    result.retained_results = typed.retained_results;
    result.runtime_workers = typed.m17_runtime.worker_count;
    result.runtime_live_workers = typed.m17_runtime.live_workers;
    if constexpr (requires {
                    typed.counters.unified_retained_decode_rounds;
                  }) {
      result.fast_execution_available = true;
      const auto &counters = typed.counters;
      result.request_owned_prefill_layer_rows =
          counters.request_owned_prefill_layer_rows;
      result.compiled_prefill_layer_rows = counters.compiled_prefill_layer_rows;
      auto &fast = result.fast_execution;
      fast.whole_token_rounds = counters.unified_retained_decode_rounds;
      fast.whole_token_member_steps = counters.unified_retained_decode_steps;
      // Retired service-route counters remain zero in the public ABI.
      // Backend phase reuse below still describes live shared mechanisms.
      fast.segment_phase_reuses = counters.cyclic_float32_phase_reuses +
                                  counters.cyclic_packed_phase_reuses;
      // Unified physical cold/rebuild work is not a selection of the removed
      // ordinary service. Its semantic work remains in the typed snapshot.

      fast.direct_program_builds = counters.dense_decode_program_builds;
      fast.direct_program_hits = counters.dense_decode_program_hits;
      fast.direct_program_invalidations =
          counters.dense_decode_program_invalidations;
      fast.segment_phase_invalidations = counters.cyclic_phase_invalidations;
    }
    if constexpr (requires { typed.resident_gpu_kv_pages; }) {
      result.resident_gpu_kv_pages = typed.resident_gpu_kv_pages;
      result.resident_cpu_kv_pages = typed.resident_cpu_kv_pages;
      result.resident_gpu_kv_layers = typed.resident_gpu_kv_layers;
      result.resident_cpu_kv_layers = typed.resident_cpu_kv_layers;
      result.resident_cpu_kv_model_layers = typed.resident_cpu_kv_model_layers;
      result.active_cpu_kv_model_layers = typed.active_cpu_kv_model_layers;
      if constexpr (requires { typed.kv_compactions; }) {
        result.resident_adaptive_cpu_kv_bytes = typed.resident_adaptive_cpu_kv_bytes;
        result.kv_compactions = typed.kv_compactions;
        result.kv_compaction_copied_bytes = typed.kv_compaction_copied_bytes;
      }
    }
    if constexpr (requires { typed.gpu_fixed_pool_available; }) {
      result.gpu_only_default_total_tokens =
          typed.gpu_only_default_total_tokens;
      if (typed.gpu_fixed_pool_available)
        result.fixed_pool = ProductionServiceSnapshot::FixedPool{
            typed.gpu_fixed_pool_physical_bytes,
            typed.gpu_fixed_pool_free_pages,
            typed.gpu_fixed_pool_reserved_pages,
            typed.gpu_fixed_pool_occupied_pages,
            typed.gpu_fixed_pool_retiring_pages, typed.gpu_fixed_pool_usage};
      for (const auto &pool : typed.gpu_fixed_pools)
        result.device_fixed_pools.push_back(
            {pool.device_name,
             {pool.physical_bytes, pool.free_pages, pool.reserved_pages,
              pool.occupied_pages, pool.retiring_pages, pool.usage},
             pool.command_cache_available, pool.command_cache_lookups,
             pool.command_cache_hits, pool.command_cache_misses,
             pool.command_cache_insertions, pool.command_cache_evictions});
    }
    result.evidence =
        std::make_shared<ProductionTypedServiceSnapshotEvidence<Snapshot>>(
            std::move(typed));
    return result;
  }

  void shutdown() override { service().shutdown(); }
  bool release_continuation(RetainedContinuationStore::Handle handle) override {
    if constexpr (requires { service().release_continuation(handle); })
      return service().release_continuation(handle);
    return false;
  }

  void test_only_hold_before_admission(bool hold) override {
    if constexpr (requires(Service &service) {
                    service.test_only_hold_next_before_admission(hold);
                  }) {
      service().test_only_hold_next_before_admission(hold);
    } else {
      ProductionServiceBackend::test_only_hold_before_admission(hold);
    }
  }

  bool test_only_wait_before_admission() override {
    if constexpr (requires(Service &service) {
                    service.test_only_wait_before_admission();
                  }) {
      return service().test_only_wait_before_admission();
    } else {
      return ProductionServiceBackend::test_only_wait_before_admission();
    }
  }

  void test_only_hold_admitted_work(bool hold) override {
    if constexpr (requires(Service &service) {
                    service.test_only_hold_next_admitted_work(hold);
                  }) {
      service().test_only_hold_next_admitted_work(hold);
    } else {
      ProductionServiceBackend::test_only_hold_admitted_work(hold);
    }
  }

  void test_only_hold_planning_claims(bool hold) override {
    if constexpr (requires(Service &service) {
                    service.test_only_hold_planning_claims(hold);
                  }) {
      service().test_only_hold_planning_claims(hold);
    } else {
      ProductionServiceBackend::test_only_hold_planning_claims(hold);
    }
  }

  void test_only_hold_new_physical_claims(bool hold) override {
    if constexpr (requires(Service &service) {
                    service.test_only_hold_new_physical_claims(hold);
                  }) {
      service().test_only_hold_new_physical_claims(hold);
    } else {
      ProductionServiceBackend::test_only_hold_new_physical_claims(hold);
    }
  }

  bool test_only_wait_inside_admitted_work() override {
    if constexpr (requires(Service &service) {
                    service.test_only_wait_inside_admitted_work();
                  }) {
      return service().test_only_wait_inside_admitted_work();
    } else {
      return ProductionServiceBackend::test_only_wait_inside_admitted_work();
    }
  }

  void test_only_set_coordinator_event_hook(
      void *context,
      void (*hook)(void *, PagedTransformerCoordinatorTestObservation)
          noexcept) override {
    if constexpr (requires(Service &service) {
                    service.test_only_set_coordinator_event_hook(context,
                                                                  hook);
                  }) {
      service().test_only_set_coordinator_event_hook(context, hook);
    } else {
      ProductionServiceBackend::test_only_set_coordinator_event_hook(context,
                                                                      hook);
    }
  }

#ifdef VULFORMER_ENABLE_VULKAN
  void test_only_set_physical_after_import_hook(
      void *context,
      void (*hook)(void *, const TransformerVulkanBackend *, std::size_t,
                   int) noexcept) override {
    if constexpr (requires(Service &service) {
                    service.test_only_set_physical_after_import_hook(context,
                                                                      hook);
                  }) {
      service().test_only_set_physical_after_import_hook(context, hook);
    } else {
      ProductionServiceBackend::test_only_set_physical_after_import_hook(
          context, hook);
    }
  }
#endif

  void test_only_hold_vulkan_expert_dispatch(bool hold) override {
#ifdef VULFORMER_ENABLE_VULKAN
    if constexpr (requires(Service &service) {
                    service.test_only_hold_vulkan_expert_ready_dispatch(hold);
                  }) {
      service().test_only_hold_vulkan_expert_ready_dispatch(hold);
      return;
    } else if constexpr (requires(Service &service) {
                           service.test_only_hold_vulkan_ready_dispatch(hold);
                         }) {
      service().test_only_hold_vulkan_ready_dispatch(hold);
      return;
    }
#endif
    ProductionServiceBackend::test_only_hold_vulkan_expert_dispatch(hold);
  }

  void test_only_wait_vulkan_expert_members(std::size_t count) override {
#ifdef VULFORMER_ENABLE_VULKAN
    if constexpr (requires(Service &service) {
                    service.test_only_wait_vulkan_expert_ready_members(count);
                  }) {
      service().test_only_wait_vulkan_expert_ready_members(count);
      return;
    } else if constexpr (requires(Service &service) {
                           service.test_only_wait_vulkan_ready_members(count);
                         }) {
      service().test_only_wait_vulkan_ready_members(count);
      return;
    }
#endif
    ProductionServiceBackend::test_only_wait_vulkan_expert_members(count);
  }

private:
  Service &service() noexcept {
    if constexpr (std::is_same_v<ServiceOwner, std::unique_ptr<Service>>)
      return *service_owner_;
    else
      return service_owner_.service();
  }

  const Service &service() const noexcept {
    if constexpr (std::is_same_v<ServiceOwner, std::unique_ptr<Service>>)
      return *service_owner_;
    else
      return service_owner_.service();
  }

  ProductionServiceMetadata metadata_;
  ServiceOwner service_owner_;
  SubmissionFactory make_submission_;
};

template <typename Service, typename Submission, typename Handle,
          typename Result, typename Snapshot, typename ServiceOwner,
          typename Factory>
std::unique_ptr<ProductionServiceBackend>
make_adapter(ProductionServiceMetadata metadata, ServiceOwner service_owner,
             Factory factory) {
  return std::make_unique<TypedProductionServiceBackend<
      Service, Submission, Handle, Result, Snapshot,
      std::remove_cvref_t<ServiceOwner>>>(
      std::move(metadata), std::move(service_owner), std::move(factory));
}

// All common-service bindings translate the facade submission once; model
// identity and tokenizer policy stay with their native package metadata.
PagedTransformerMultiRequestSubmission
make_dense_transformer_submission(ProductionServiceSubmission submission) {
  return {submission.request_id,
          std::move(submission.prompt),
          {submission.generation.max_new_tokens,
           std::move(submission.generation.eos_token_ids),
           submission.generation.logit_observer,
           std::move(submission.generation.teacher_forcing),
           std::move(submission.generation.suppressed_token_ids),
           submission.generation.basic_sampling,
           submission.generation.output_constraint,
           submission.generation.bounded_token_publication},
          std::move(submission.retention_identity),
          submission.generation.parent_continuation,
          submission.generation.prefill_trace,
          submission.generation.prefill_trace_received_ns,
          std::move(submission.generation.image_embeddings)};
}

// Bind the actual CPU source model or selected Vulkan profile to one service
// and KV owner. Each retains its package; no family service lifecycle remains
// at this composition boundary.
// CPU paged attention uses the same service settlement; resident GPU KV also
// permits completed replay. Original metadata and immutable source lifetime
// remain family-owned, without a second request/cancellation/Close lifecycle.
template <typename Config>
std::unique_ptr<ProductionServiceBackend> make_common_paged_backend(
    Config config, CpuTransformerGemmPolicy cpu_gemm_policy,
    PagedTransformerMultiRequestLimits limits,
    std::shared_ptr<const DenseTransformerExecutionModel> model,
    std::size_t prefill_chunk_tokens, bool hold_before_admission,
    ProductionEngineModelKind kind,
    ProductionServiceMetadata::TokenizerVocabularyBinding tokenizer_binding
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    std::shared_ptr<TransformerVulkanBackend> selected_backend = {}
#endif
    ,
    std::size_t decodable_vocabulary_size = 0) {
  if (!config.model)
    throw std::invalid_argument("common paged service model is absent");
  auto metadata = metadata_for(
      *config.model, kind, config.model->config().maximum_sequence_length,
      config.model->config().vocabulary_size, limits.max_pending_submissions,
      limits.max_completed_results, !config.shared_cpu_runtime,
      model ? model->config().paged_attention_layer_count() != 0 : true,
      tokenizer_binding);
  metadata.normalized_hidden_output =
      limits.output_demand == DenseTransformerOutputDemand::NormalizedHiddenStates;
  std::shared_ptr<CpuLayeredKvPageManager> page_manager;
  if constexpr (requires { config.page_manager; })
    page_manager = std::move(config.page_manager);
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<const LocalExecutableVulkanBackendGroup> local_backends;
  if constexpr (requires { config.local_backends; })
    local_backends = std::move(config.local_backends);
  bool local_gpu_kv = false;
  if constexpr (requires { config.local_gpu_kv; })
    local_gpu_kv = config.local_gpu_kv;
  std::size_t local_gpu_kv_pool_pages = 0;
  if constexpr (requires { config.local_gpu_kv_pool_pages; })
    local_gpu_kv_pool_pages = config.local_gpu_kv_pool_pages;
  if (selected_backend) {
    const auto &profile = selected_backend->profile();
    if (!config.model || profile->model_instance() != metadata.model_instance ||
        profile->lifetime_owner().get() != config.model.get())
      throw std::invalid_argument(
          "completed Transformer service model authority mismatch");
    model = bind_transformer_execution_profile(profile);
  }
#endif
  // The service owns uniform/mixed provider validation, including CPU-only
  // rejection. Composition only retains the actual semantic model here.
  if (!model)
    throw std::invalid_argument("common paged service model is absent");
  const bool same_source = [&] {
    if constexpr (std::is_same_v<Config, ProductionEngineQwen4MoeBackendConfig>)
      return model->qwen4() && model->qwen4() == config.model->qwen4();
#ifdef VULFORMER_ENABLE_VULKAN
    else if (selected_backend)
      return true;
#endif
    else
      return model->semantic_owner().get() == config.model.get();
  }();
  if (model->model_instance() != metadata.model_instance || !same_source)
    throw std::invalid_argument(
        "completed Transformer service model authority mismatch");
  auto service = std::make_unique<PagedTransformerMultiRequestService>(
      std::move(model), std::move(page_manager), limits, prefill_chunk_tokens,
      std::move(config.shared_cpu_runtime)
#ifdef VULFORMER_ENABLE_VULKAN
          ,
      std::move(selected_backend), std::move(config.gpu_kv_runtime),
      config.gpu_kv_tokens_per_page
#endif
      ,
      decodable_vocabulary_size, cpu_gemm_policy,
      std::move(config.fixed_physical_layer_residency),
      std::move(config.kv_placement_strategy),
      std::move(config.gpu_kv_fixed_buffers), config.kv_decode_headroom_tokens
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::move(local_backends), local_gpu_kv, local_gpu_kv_pool_pages
#endif
      ,
      config.kv_block_format
  );
  if (hold_before_admission)
    service->test_only_hold_next_before_admission(true);
  return make_adapter<PagedTransformerMultiRequestService,
                      PagedTransformerMultiRequestSubmission,
                      PagedTransformerMultiRequestHandle,
                      PagedTransformerMultiRequestResult,
                      PagedTransformerMultiRequestSnapshot>(
      std::move(metadata), std::move(service),
      make_dense_transformer_submission);
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineGemma4BackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  if (!config.model || config.model->config().has_moe)
    throw std::invalid_argument(
        "production engine requires the supported dense Gemma 4 plan");
  bool cpu_math = true;
#ifdef VULFORMER_ENABLE_VULKAN
  cpu_math = !config.vulkan_backend;
  auto selected = std::move(config.vulkan_backend);
#endif
  const auto limits = config.limits;
  const auto chunk = config.prefill_chunk_tokens;
  auto model = cpu_math
                   ? adapt_gemma4_dense_for_common_execution(config.model)
                   : nullptr;
  return make_common_paged_backend(
      std::move(config), cpu_gemm_policy, limits, std::move(model), chunk,
      hold_before_admission, ProductionEngineModelKind::DenseGemma4,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Exact
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::move(selected)
#endif
  );
}

template <typename FamilyBinding, typename Config>
std::unique_ptr<ProductionServiceBackend> make_dense_transformer_family_backend(
    Config config, CpuTransformerGemmPolicy cpu_gemm_policy,
    bool hold_before_admission, ProductionEngineModelKind kind,
    ProductionServiceMetadata::TokenizerVocabularyBinding tokenizer_binding,
    const char *error_message) {
  if (!config.model || (!config.page_manager
#ifdef VULFORMER_ENABLE_VULKAN
                        && !config.gpu_kv_runtime && !config.local_gpu_kv
#endif
                        ))
    throw std::invalid_argument(error_message);
  const bool owns_runtime = !config.shared_cpu_runtime;
  auto metadata = metadata_for(*config.model, kind,
                               config.model->config().maximum_sequence_length,
                               config.model->config().vocabulary_size,
                               config.limits.max_pending_submissions,
                               config.limits.max_completed_results,
                               owns_runtime, true, tokenizer_binding);
  metadata.normalized_hidden_output = config.limits.output_demand ==
      DenseTransformerOutputDemand::NormalizedHiddenStates;
  FamilyBinding binding(
      std::move(config.model), std::move(config.page_manager), config.limits,
      config.prefill_chunk_tokens, std::move(config.shared_cpu_runtime)
#ifdef VULFORMER_ENABLE_VULKAN
                                       ,
      std::move(config.vulkan_backend), std::move(config.gpu_kv_runtime),
      config.gpu_kv_tokens_per_page
#endif
      ,
      std::move(config.fixed_physical_layer_residency),
      std::move(config.kv_placement_strategy),
      std::move(config.gpu_kv_fixed_buffers), config.kv_decode_headroom_tokens
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::move(config.local_backends), config.local_gpu_kv,
      config.local_gpu_kv_pool_pages
#endif
      ,
      cpu_gemm_policy, config.kv_block_format);
  if (hold_before_admission)
    binding.service().test_only_hold_next_before_admission(true);
  return make_adapter<PagedTransformerMultiRequestService,
                      PagedTransformerMultiRequestSubmission,
                      PagedTransformerMultiRequestHandle,
                      PagedTransformerMultiRequestResult,
                      PagedTransformerMultiRequestSnapshot>(
      std::move(metadata), std::move(binding),
      make_dense_transformer_submission);
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineLlamaDenseBackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  return make_dense_transformer_family_backend<LlamaDenseServiceBinding>(
      std::move(config), cpu_gemm_policy, hold_before_admission,
      ProductionEngineModelKind::DenseLlama,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Exact,
      "production engine requires the supported dense Llama plan");
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineSmolLM3BackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  return make_dense_transformer_family_backend<SmolLM3ServiceBinding>(
      std::move(config), cpu_gemm_policy, hold_before_admission,
      ProductionEngineModelKind::SmolLM3,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix,
      "production engine requires the supported SmolLM3 plan");
}

// The immutable constructor has validated the source schema; only this upper
// composition maps that schema back to the public family kind. All families
// reuse the same service progression, tokenizer checks and caller budgets.
std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineRoutedGgufBackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  if (!config.model)
    throw std::invalid_argument(
        "production engine requires a routed GGUF model");
  const auto &architecture =
      config.model->packed_source()->model_config().architecture;
  const auto kind = architecture == "llama" ? ProductionEngineModelKind::Mixtral
                    : architecture == "qwen3moe"
                        ? ProductionEngineModelKind::Qwen3Moe
                        : ProductionEngineModelKind::Qwen2Moe;
  return make_dense_transformer_family_backend<
      PagedTransformerMultiRequestBinding<RoutedGgufModelPackage>>(
      std::move(config), cpu_gemm_policy, hold_before_admission, kind,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Exact,
      "production engine requires the supported routed GGUF plan");
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineQwen3DenseBackendConfig config,
             const std::shared_ptr<Tokenizer> &tokenizer,
             bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  if (!config.model)
    throw std::invalid_argument(
        "production engine requires a supported dense Qwen plan");
  const auto kind =
      config.model->config().architecture == DenseQwenArchitecture::Qwen2
          ? ProductionEngineModelKind::DenseQwen2
          : ProductionEngineModelKind::DenseQwen3;
  config.limits.validate();
  // Select the resource owner's CPU row policy. The selected Vulkan provider
  // keeps the raw caller row ceiling; no geometry is recomputed here.
  bool cpu_math = true;
#ifdef VULFORMER_ENABLE_VULKAN
  cpu_math = !config.vulkan_backend;
  auto selected = std::move(config.vulkan_backend);
#endif
  auto limits = config.limits;
  limits.cpu_physical_rows_policy = CpuPhysicalRowsPolicy::FitProvisionalOutput;
  const auto prefill_chunk_tokens = config.prefill_chunk_tokens;
  auto source_model =
      cpu_math ? adapt_qwen3_dense_for_common_execution(config.model) : nullptr;
  return make_common_paged_backend(
      std::move(config), cpu_gemm_policy, limits, std::move(source_model),
      prefill_chunk_tokens, hold_before_admission, kind,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::move(selected)
#endif
          ,
      tokenizer ? static_cast<std::size_t>(tokenizer->get_vocab_size()) : 0);
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineGemma3DenseBackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  if (!config.model)
    throw std::invalid_argument(
        "production engine requires the supported dense Gemma 3 plan");
  const auto kind =
      config.model->config().architecture == GemmaDenseArchitecture::Gemma2
          ? ProductionEngineModelKind::DenseGemma2
          : ProductionEngineModelKind::DenseGemma3;
  config.limits.validate();
  bool cpu_math = true;
#ifdef VULFORMER_ENABLE_VULKAN
  cpu_math = !config.vulkan_backend;
  auto selected = std::move(config.vulkan_backend);
#endif
  auto limits = config.limits;
  limits.cpu_physical_rows_policy = CpuPhysicalRowsPolicy::FitProvisionalOutput;
  const auto prefill_chunk_tokens = config.prefill_chunk_tokens;
  auto source_model =
      cpu_math ? adapt_gemma3_dense_for_common_execution(config.model) : nullptr;
  return make_common_paged_backend(
      std::move(config), cpu_gemm_policy, limits, std::move(source_model),
      prefill_chunk_tokens, hold_before_admission, kind,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::move(selected)
#endif
          ,
      0);
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineMixtralBackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  bool cpu_math = true;
  bool needs_cpu_source_model = true;
#ifdef VULFORMER_ENABLE_VULKAN
  cpu_math = !config.vulkan_backend;
  needs_cpu_source_model = cpu_math;
  if (config.local_backends)
    cpu_math = config.local_backends->assignment().has_cpu_layer_or_expert();
  auto selected = std::move(config.vulkan_backend);
#endif
  if (cpu_math)
    config.limits.validate();
  const auto limits = config.limits.for_common_service();
  const auto prefill_chunk_tokens = config.prefill_chunk_tokens;
  auto source_model = needs_cpu_source_model
                          ? adapt_mixtral_for_common_execution(config.model)
                          : nullptr;
  return make_common_paged_backend(
      std::move(config), cpu_gemm_policy, limits, std::move(source_model),
      prefill_chunk_tokens, hold_before_admission,
      ProductionEngineModelKind::Mixtral,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::move(selected)
#endif
  );
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineGemma4MoeBackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  bool cpu_math = true;
  bool needs_cpu_source_model = true;
#ifdef VULFORMER_ENABLE_VULKAN
  cpu_math = !config.vulkan_backend;
  needs_cpu_source_model = cpu_math;
  if (config.local_backends)
    cpu_math = config.local_backends->assignment().has_cpu_layer_or_expert();
  auto selected = std::move(config.vulkan_backend);
#endif
  config.limits.validate(cpu_math);
  const auto limits = config.limits.for_common_service();
  const auto prefill_chunk_tokens = config.prefill_chunk_tokens;
  auto source_model = needs_cpu_source_model
                          ? adapt_gemma4_moe_for_common_execution(config.model)
                          : nullptr;
  return make_common_paged_backend(
      std::move(config), cpu_gemm_policy, limits, std::move(source_model),
      prefill_chunk_tokens, hold_before_admission,
      ProductionEngineModelKind::Gemma4Moe,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::move(selected)
#endif
  );
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineQwen3MoeBackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  bool cpu_math = true;
  bool needs_cpu_source_model = true;
#ifdef VULFORMER_ENABLE_VULKAN
  cpu_math = !config.vulkan_backend;
  needs_cpu_source_model = cpu_math;
  if (config.local_backends)
    cpu_math = config.local_backends->assignment().has_cpu_layer_or_expert();
  auto selected = std::move(config.vulkan_backend);
#endif
  if (cpu_math)
    config.limits.validate();
  const auto limits = config.limits.for_common_service();
  const auto prefill_chunk_tokens = config.prefill_chunk_tokens;
  auto source_model = needs_cpu_source_model
                          ? adapt_qwen3_moe_for_common_execution(config.model)
                          : nullptr;
  return make_common_paged_backend(
      std::move(config), cpu_gemm_policy, limits, std::move(source_model),
      prefill_chunk_tokens, hold_before_admission,
      ProductionEngineModelKind::Qwen3Moe,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::move(selected)
#endif
  );
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineQwenHybridBackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  const auto kind = config.model && config.model->family == QwenHybridFamily::Qwen35Dense
      ? ProductionEngineModelKind::Qwen35Dense : ProductionEngineModelKind::Qwen3Next;
  auto model = adapt_qwen_hybrid_for_common_execution(config.model);
  if (model->activation_storage() != ActivationStorageMode::Float32)
    throw std::invalid_argument(
        "Qwen hybrid recurrence requires Float32 activation storage");
#ifdef VULFORMER_ENABLE_VULKAN
  auto selected = std::move(config.vulkan_backend);
#endif
  const auto limits = config.limits;
  const auto chunk = config.prefill_chunk_tokens;
  return make_common_paged_backend(
      std::move(config), cpu_gemm_policy, limits, std::move(model), chunk,
      hold_before_admission, kind,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix
#ifdef VULFORMER_ENABLE_VULKAN
      , std::move(selected)
#endif
  );
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineQwen4MoeBackendConfig config,
             const std::shared_ptr<Tokenizer> &tokenizer, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  const auto limits = config.limits;
  const auto chunk = config.prefill_chunk_tokens;
  auto model = config.model;
  if (!model || !model->qwen4())
    throw std::invalid_argument("Qwen 4 serving requires its source execution model");
#ifdef VULFORMER_ENABLE_VULKAN
  auto selected = std::move(config.vulkan_backend);
#endif
  return make_common_paged_backend(
      std::move(config), cpu_gemm_policy, limits, std::move(model), chunk,
      hold_before_admission, ProductionEngineModelKind::Qwen4Moe,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix
#ifdef VULFORMER_ENABLE_VULKAN
      , std::move(selected)
#endif
      , tokenizer ? static_cast<std::size_t>(tokenizer->get_vocab_size()) : 0
  );
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineGptOssBackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  bool cpu_math = true;
  bool needs_cpu_source_model = true;
#ifdef VULFORMER_ENABLE_VULKAN
  cpu_math = !config.vulkan_backend;
  needs_cpu_source_model = cpu_math;
  if (config.local_backends)
    cpu_math = config.local_backends->assignment().has_cpu_layer_or_expert();
  auto selected = std::move(config.vulkan_backend);
#endif
  config.limits.validate(cpu_math);
  const auto limits = config.limits.for_common_service();
  const auto prefill_chunk_tokens = config.prefill_chunk_tokens;
  auto source_model = needs_cpu_source_model
                          ? adapt_gpt_oss_for_common_execution(config.model)
                          : nullptr;
  return make_common_paged_backend(
      std::move(config), cpu_gemm_policy, limits, std::move(source_model),
      prefill_chunk_tokens, hold_before_admission,
      ProductionEngineModelKind::GptOss,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::move(selected)
#endif
  );
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineDeepSeekV2BackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy cpu_gemm_policy) {
  bool cpu_math = true;
  bool needs_cpu_source_model = true;
#ifdef VULFORMER_ENABLE_VULKAN
  cpu_math = !config.vulkan_backend;
  needs_cpu_source_model = cpu_math;
  if (config.local_backends)
    cpu_math = config.local_backends->assignment().has_cpu_layer_or_expert();
  auto selected = std::move(config.vulkan_backend);
#endif
  const auto limits = config.limits;
  const auto chunk = config.prefill_chunk_tokens;
  auto source_model = needs_cpu_source_model
                          ? adapt_deepseek_v2_for_common_execution(config.model)
                          : nullptr;
  return make_common_paged_backend(
      std::move(config), cpu_gemm_policy, limits, std::move(source_model),
      chunk, hold_before_admission, ProductionEngineModelKind::DeepSeekV2,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::move(selected)
#endif
  );
}

std::unique_ptr<ProductionServiceBackend>
make_backend(ProductionEngineDeepSeekV3BackendConfig config,
             const std::shared_ptr<Tokenizer> &, bool hold_before_admission,
             CpuTransformerGemmPolicy) {
  // V3 is intentionally CPU-only. V2 uses the common service above; retain
  // only V3's live source-specific service rather than a dormant GPU factory.
  if (!config.model)
    throw std::invalid_argument(
        "production engine requires the supported DeepSeek V3 plan");
  const bool owns_runtime = !config.shared_cpu_runtime;
  auto metadata = metadata_for(
      *config.model, ProductionEngineModelKind::DeepSeekV3,
      config.model->config().maximum_sequence_length,
      config.model->config().vocabulary_size,
      config.limits.max_pending_submissions,
      config.limits.max_completed_results, owns_runtime, false,
      ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix);
  auto service = std::make_unique<DeepSeekV3MultiRequestService>(
      config.model, config.limits, config.prefill_chunk_tokens,
      std::move(config.shared_cpu_runtime));
  if (hold_before_admission)
    service->test_only_hold_next_before_admission(true);
  return make_adapter<
      DeepSeekV3MultiRequestService, DeepSeekV3MultiRequestSubmission,
      DeepSeekV3MultiRequestHandle, DeepSeekV3MultiRequestResult,
      DeepSeekV3MultiRequestSnapshot>(
      std::move(metadata), std::move(service),
      [](ProductionServiceSubmission submission) {
        return DeepSeekV3MultiRequestSubmission{
            submission.request_id,
            std::move(submission.prompt),
            {submission.generation.max_new_tokens,
             std::move(submission.generation.eos_token_ids),
             submission.generation.logit_observer,
             std::move(submission.generation.teacher_forcing),
             submission.generation.basic_sampling,
           submission.generation.output_constraint},
            std::move(submission.retention_identity),
            submission.generation.parent_continuation};
      });
}

} // namespace

ProductionEngineConstruction
make_production_engine_construction(ProductionEngineConfig config) {
  if (!valid_activation_storage_mode(config.activation_storage))
    throw std::invalid_argument("production activation storage is invalid");
  if (!valid_computation_mode(config.computation_mode))
    throw std::invalid_argument("production computation mode is invalid");
  const bool storage_matches_package = std::visit(
      [&](const auto &backend) {
        using Backend = std::decay_t<decltype(backend)>;
        if (!backend.model)
          return true;
        if constexpr (std::is_same_v<Backend,
                                     ProductionEngineLlamaDenseBackendConfig> ||
                      std::is_same_v<Backend,
                                     ProductionEngineSmolLM3BackendConfig>)
          return backend.model->execution_model()->activation_storage() ==
                 config.activation_storage;
        else
          return backend.model->activation_storage() ==
                 config.activation_storage;
      },
      config.backend);
  if (!storage_matches_package)
    throw std::invalid_argument(
        "production activation storage does not match the model package");
  ProductionEngineConstruction result;
  result.applied_limits = std::visit(
      [&](const auto &backend) {
        return ProductionEngineAppliedLimits{
            backend.limits.max_ready_work, backend.limits.max_batch_members,
            config.physical_execution_rows, config.execution_workspace_bytes};
      },
      config.backend);
  result.tokenizer = std::move(config.tokenizer);
  result.batch_wait_timeout = config.batch_wait_timeout;
  result.immediate_prefill_start = config.immediate_prefill_start;
  result.host_result_retention = config.host_result_retention;
  result.dynamic_execution_slots = config.dynamic_execution_slots;
  result.wait_for_occupied_execution_slots = config.wait_for_occupied_execution_slots;
  result.execution_slot_idle_interval = config.execution_slot_idle_interval;
  result.initial_execution_slots = std::visit(
      [](const auto &backend) { return backend.limits.max_active_requests; }, config.backend);
  result.activation_storage = config.activation_storage;
  result.computation_mode = config.computation_mode;
  result.request_preparation_failures =
      config.test_only.request_preparation_failures;
  result.memory_snapshot = std::visit(
      [](const auto &backend) {
        return make_memory_snapshot_provider(backend);
      },
      config.backend);
  const bool hold_before_admission =
      config.test_only.hold_next_before_admission;
  auto cpu_gemm_policy =
      ordinary_cpu_transformer_gemm_policy(config.computation_mode);
  cpu_gemm_policy.input = config.cpu_gemm_input;
  result.backend = std::visit(
      [&](auto &backend) {
        return make_backend(std::move(backend), result.tokenizer,
                            hold_before_admission, cpu_gemm_policy);
      },
      config.backend);
  return result;
}

ProductionEngineFacade::ProductionEngineFacade(ProductionEngineConfig config)
    : ProductionEngineFacade(
          make_production_engine_construction(std::move(config))) {}

} // namespace vulformer
