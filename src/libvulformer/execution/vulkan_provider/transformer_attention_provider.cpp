#include "core/diagnostic_record.hpp"
#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/transformer_attention_provider.hpp"

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/cpu_provider/cpu_paged_cached_attention_runnables.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"
#include "execution/vulkan_provider/vulkan_kv_candidate_write.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "tensor_slice_lowering.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace vulformer {

std::shared_ptr<VulkanKvRequestReservation>
GpuResidentTransformerAttentionPlan::vulkan_reservation() const {
  auto physical =
      std::dynamic_pointer_cast<VulkanKvRequestReservation>(reservation);
  if (!physical)
    throw std::invalid_argument(
        "GPU attention physical owner is not a Vulkan KV reservation");
  return physical;
}

namespace {

[[noreturn]] void attention_provider_invariant_fault(
    const vulformer::SourceLocation location =
        vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("Transformer attention provider", location);
}

// Preserves the exact impossible CPU-admission outcome in process-fatal output.
[[noreturn]] void cpu_attention_admission_invariant_fault(
    CpuAdmissionStatus status, const vulformer::SourceLocation location =
                                   vulformer::SourceLocation::current()) noexcept {
  switch (status) {
  case CpuAdmissionStatus::Backpressured:
    process_fatal_invariant("Transformer attention CPU admission remained "
                            "backpressured after blocking admission",
                            location);
  case CpuAdmissionStatus::CapacityExceeded:
    process_fatal_invariant(
        "Transformer attention CPU admission exceeded capacity", location);
  case CpuAdmissionStatus::DuplicateIdentity:
    process_fatal_invariant(
        "Transformer attention CPU admission duplicated an identity", location);
  case CpuAdmissionStatus::Stopped:
    process_fatal_invariant("Transformer attention CPU admission stopped",
                            location);
  case CpuAdmissionStatus::InvalidGroup:
    process_fatal_invariant(
        "Transformer attention CPU admission received an invalid group",
        location);
  case CpuAdmissionStatus::Admitted:
    break;
  }
  process_fatal_invariant("Transformer attention CPU admission status",
                          location);
}

std::size_t checked_add(std::size_t left, std::size_t right) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error("attention provider byte count overflows");
  return result.value();
}

std::size_t checked_multiply(std::size_t left, std::size_t right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error("attention provider byte count overflows");
  return result.value();
}

} // namespace

void validate_transformer_attention_provider_for_production(
    const TransformerAttentionProviderObservation &observation) {
  observation.execution_domain.validate();
  const bool cpu =
      observation.kind == TransformerAttentionProviderKind::CpuResidentM9M17;
  const bool gpu =
      observation.kind == TransformerAttentionProviderKind::GpuResidentPaged;
  const bool cpu_completion = observation.runnable_groups == 1 &&
                              observation.runnables != 0 &&
                              observation.completion_records == 1;
  const bool covering_completion =
      gpu && observation.covering_completion_only &&
      observation.runnable_groups == 0 && observation.runnables == 0 &&
      observation.completion_records == 0;
  if ((!cpu && !gpu) || !observation.production_eligible ||
      observation.candidate_publication_after_output_bridge != cpu ||
      observation.execution_domain.kind !=
          (cpu ? PagedAttentionExecutionDomainKind::CpuNuma
               : PagedAttentionExecutionDomainKind::Gpu) ||
      observation.group_identity.value == 0 ||
      observation.residency !=
          (cpu ? KvPageResidencyTier::Cpu : KvPageResidencyTier::Gpu) ||
      observation.backing !=
          (cpu ? KvPageBackingKind::CpuRam : KvPageBackingKind::GpuMemory) ||
      observation.request.value == 0 || observation.transaction == 0 ||
      observation.request_epoch == 0 || observation.layer < 0 ||
      observation.candidate_begin < 0 ||
      observation.candidate_end <= observation.candidate_begin ||
      observation.query_rows <= 0 || observation.query_heads <= 0 ||
      observation.kv_heads <= 0 || observation.key_head_dimension <= 0 ||
      observation.value_head_dimension <= 0 ||
      observation.summary_algebra_identity == 0 ||
      observation.summary_algebra_revision == 0 ||
      observation.output_storage_identity == 0 ||
      observation.output_size_bytes == 0 ||
      observation.query_storage_identity == 0 ||
      observation.query_size_bytes == 0 ||
      observation.candidate_key_storage_identity == 0 ||
      observation.candidate_key_size_bytes == 0 ||
      observation.candidate_value_storage_identity == 0 ||
      observation.candidate_value_size_bytes == 0 ||
      (cpu && observation.covering_completion_only) ||
      (!cpu_completion && !covering_completion) ||
      observation.committed_page_h2d_transfers != 0 ||
      observation.committed_page_h2d_bytes != 0)
    throw std::invalid_argument(
        "attention provider is not production eligible");
}

class PreparedTransformerAttentionProvider::Impl {
public:
  enum class Phase { Prepared, Submitted, Settled, Finished };

  TransformerAttentionProviderObservation observation;
  Phase phase = Phase::Prepared;

  std::shared_ptr<CpuAsyncExecutionRuntime> cpu_runtime;
  CpuExecutionProducer owned_cpu_producer;
  CpuExecutionProducer *cpu_producer = nullptr;
  std::optional<CpuPagedCachedAttentionRunnableSubmission> cpu_submission;
  CpuPagedCachedAttentionPublication cpu_publication;
  std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> transferred_selection;
  CpuCompletionRecord cpu_completion;
  std::shared_ptr<CpuPagedAttentionTrace> cpu_trace;
  std::uint64_t cpu_submitted_ns = 0;

  void trace_cpu_completion() const noexcept {
    if (!cpu_trace)
      return;
    const auto &a = observation;
    emit_diagnostic_printf(
        "PREF cpu_kv_attention request=%llu epoch=%llu layer=%d token_begin=%d "
        "rows=%d group=%llu cpu_submitted_ns=%llu cpu_started_ns=%llu "
        "cpu_reduced_ns=%llu completion_observed_ns=%llu\n",
        static_cast<unsigned long long>(a.request.value),
        static_cast<unsigned long long>(a.request_epoch),
        a.layer, a.candidate_begin, a.query_rows,
        static_cast<unsigned long long>(a.group_identity.value),
        static_cast<unsigned long long>(cpu_submitted_ns),
        static_cast<unsigned long long>(cpu_trace->started_ns.load(
            std::memory_order_acquire)),
        static_cast<unsigned long long>(cpu_trace->reduced_ns.load(
            std::memory_order_acquire)),
        static_cast<unsigned long long>(execution_diagnostic_now_nanoseconds()));
  }
  bool settled_from_covering_completion = false;
  bool covering_completion_only = false;
  // Both policies have distinct parameterized attention modules. Performance
  // uses fixed-lane parallel QK; Correctness preserves ascending scalar QK and
  // token order while sharing only lifecycle and descriptor ownership.
  bool compiled_decode_cohort_eligible = false;
  std::optional<CpuProviderSingleRunnableSubmission> gpu_submission;
  struct GpuWork;
  std::shared_ptr<GpuWork> gpu_work;
  bool transformer_composition_replayed = false;
};

// Receives only the exact resident operation's final fence completion. M17's
// one-Runnable group remains the scheduler-visible completion publication.
class ResidentAttentionCompletionRoute final
    : public SingleGpuPagedAttentionCompletionRoute {
public:
  explicit ResidentAttentionCompletionRoute(
      SingleGpuPagedAttentionCompletion expected) noexcept
      : expected_(expected) {}
  void deliver(
      const SingleGpuPagedAttentionCompletion &completion) noexcept override {
    if (completion.request != expected_.request ||
        completion.request_epoch != expected_.request_epoch ||
        completion.transaction != expected_.transaction ||
        completion.layer != expected_.layer ||
        completion.operation != expected_.operation ||
        delivered_.exchange(true, std::memory_order_acq_rel))
      attention_provider_invariant_fault();
  }
  bool delivered() const noexcept {
    return delivered_.load(std::memory_order_acquire);
  }

private:
  SingleGpuPagedAttentionCompletion expected_;
  std::atomic<bool> delivered_{false};
};

// The worker alone mutates candidate-copy and attention authorities after
// submission; cancellation only sets intent until that worker drains them.
struct PreparedTransformerAttentionProvider::Impl::GpuWork {
  PreparedVulkanKvCandidateWrite candidate;
  SingleGpuPagedAttentionAuthority attention;
  std::shared_ptr<ResidentAttentionCompletionRoute> route;
  // Cancellation borrows the lifetime of this already shared work object.
  // Keeping the flag inline avoids a request-by-layer allocation while an
  // aliasing shared pointer still lets the unit signal a temporarily moved
  // provider safely from another thread.
  std::atomic<bool> cancel_requested{false};
  bool compose_candidate_attention = false;
  bool transformer_composition_prepared = false;
  bool transformer_composition_submitted = false;
  VulkanQueueCompletionAuthority transformer_completion;

  ~GpuWork() {
    if (attention.snapshot().prepared)
      attention.cancel_before_submission();
    if (candidate)
      candidate.discard();
  }

  void run() noexcept {
    // A queued group can be cancelled before its worker starts. In that case
    // neither the copy nor the reader is submitted, and the prepared grants
    // are discarded by this work owner.
    if (cancel_requested.load(std::memory_order_acquire) &&
        !transformer_composition_submitted) {
      attention.cancel_before_submission();
      if (candidate)
        candidate.discard();
      return;
    }
    if (!candidate) {
      if (!transformer_composition_submitted)
        attention.submit();
      CpuAsyncExecutionRuntime::blocking_wait_current(
          [] { return false; },
          [&] { transformer_completion = attention.wait_for_completion(); });
      attention.complete_after_wait();
      if (!route->delivered())
        attention_provider_invariant_fault();
      return;
    }
    // Shared aliases have no copy, but page-native composition still submits
    // their reader under the covering fence. Do not submit its candidate twice.
    const bool queued_attention = transformer_composition_submitted ||
                                  candidate.copy_count() != 0 ||
                                  candidate.uses_compiled_attention_write();
    if (queued_attention) {
      if (transformer_composition_submitted) {
        CpuAsyncExecutionRuntime::blocking_wait_current(
            [] { return false; },
            [&] { transformer_completion = attention.wait_for_completion(); });
      } else if (compose_candidate_attention) {
        attention.submit_with_candidate(candidate);
      } else {
        candidate.submit();
        attention.submit_after(candidate.queue_predecessor());
      }
      if (!transformer_composition_submitted)
        CpuAsyncExecutionRuntime::blocking_wait_current(
            [] { return false; },
            [&] { transformer_completion = attention.wait_for_completion(); });
      candidate.complete_copy_covered(transformer_completion);
    } else {
      candidate.submit();
      CpuAsyncExecutionRuntime::blocking_wait_current(
          [] { return false; }, [&] { candidate.complete_copy(); });
    }
    // The acquire after the fence is the cancellation/publication decision;
    // a later cancellation is handled as a published-but-uncommitted step.
    if (cancel_requested.load(std::memory_order_acquire))
      candidate.discard_completed();
    else
      candidate.publish_completed();
    if (!queued_attention &&
        (cancel_requested.load(std::memory_order_acquire) || !route)) {
      attention.cancel_before_submission();
      return;
    }
    if (!queued_attention) {
      attention.submit();
      CpuAsyncExecutionRuntime::blocking_wait_current(
          [] { return false; }, [&] { attention.complete(); });
    } else {
      attention.complete_after_wait();
    }
    if (!route->delivered())
      attention_provider_invariant_fault();
  }

  // The first evaluation member has already waited the final shared fence.
  // Consume that proof through the same candidate and attention owners while
  // retaining this layer's publication, cancellation, and route boundaries.
  void complete_covered(
      const VulkanQueueCompletionAuthority &covering_completion) noexcept {
    if (!transformer_composition_submitted || transformer_completion ||
        !covering_completion)
      attention_provider_invariant_fault();
    transformer_completion = covering_completion;
    if (candidate) {
      candidate.complete_copy_covered(transformer_completion);
      if (cancel_requested.load(std::memory_order_acquire))
        candidate.discard_completed();
      else
        candidate.publish_completed();
    }
    attention.complete_covered(transformer_completion);
    if (!route->delivered())
      attention_provider_invariant_fault();
  }
};

PreparedTransformerAttentionProvider::
    PreparedTransformerAttentionProvider() noexcept = default;
PreparedTransformerAttentionProvider::PreparedTransformerAttentionProvider(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
PreparedTransformerAttentionProvider::PreparedTransformerAttentionProvider(
    PreparedTransformerAttentionProvider &&) noexcept = default;
PreparedTransformerAttentionProvider &
PreparedTransformerAttentionProvider::operator=(
    PreparedTransformerAttentionProvider &&other) noexcept {
  if (impl_)
    attention_provider_invariant_fault();
  impl_ = std::move(other.impl_);
  return *this;
}
PreparedTransformerAttentionProvider::~PreparedTransformerAttentionProvider() {
  // Only an unsubmitted provider can be abandoned by partial preparation.
  // Submitted work must settle through its explicit completion authority.
  if (impl_) {
    if (impl_->phase != Impl::Phase::Prepared)
      attention_provider_invariant_fault();
    cancel();
  }
}
PreparedTransformerAttentionProvider::operator bool() const noexcept {
  return impl_ != nullptr;
}

const TransformerAttentionProviderObservation &
PreparedTransformerAttentionProvider::observation() const noexcept {
  if (!impl_)
    attention_provider_invariant_fault();
  return impl_->observation;
}

void PreparedTransformerAttentionProvider::submit() noexcept {
  if (!impl_ || impl_->phase != Impl::Phase::Prepared)
    attention_provider_invariant_fault();
  if (!impl_->cpu_producer)
    attention_provider_invariant_fault();
  CpuExecutionGroup *group = nullptr;
  if (impl_->observation.kind ==
      TransformerAttentionProviderKind::CpuResidentM9M17) {
    if (!impl_->cpu_submission)
      attention_provider_invariant_fault();
    if (impl_->transferred_selection)
      impl_->transferred_selection->verify_transferred_selection();
    group = &impl_->cpu_submission->group();
  } else if (impl_->observation.kind ==
             TransformerAttentionProviderKind::GpuResidentPaged) {
    if (!impl_->gpu_work || !impl_->gpu_submission ||
        impl_->gpu_work->transformer_composition_prepared)
      attention_provider_invariant_fault();
    group = &impl_->gpu_submission->group();
  } else {
    attention_provider_invariant_fault();
  }
  if (impl_->cpu_trace)
    impl_->cpu_submitted_ns = execution_diagnostic_now_nanoseconds();
  const auto admission = admit_cpu_provider(*impl_->cpu_producer, *group);
  if (admission != CpuAdmissionStatus::Admitted)
    cpu_attention_admission_invariant_fault(admission);
  impl_->phase = Impl::Phase::Submitted;
}

void PreparedTransformerAttentionProvider::execute_cpu_cohort(
    std::span<PreparedTransformerAttentionProvider> members) noexcept {
  if (members.empty() || !members.front().impl_ ||
      !members.front().impl_->cpu_producer)
    attention_provider_invariant_fault();
  auto &producer = *members.front().impl_->cpu_producer;
  for (const auto &member : members)
    if (!member.impl_ || member.impl_->phase != Impl::Phase::Prepared ||
        member.impl_->observation.kind !=
            TransformerAttentionProviderKind::CpuResidentM9M17 ||
        member.impl_->cpu_producer != &producer)
      attention_provider_invariant_fault();
  for (auto &member : members)
    member.submit();
  for (std::size_t settled = 0; settled < members.size(); ++settled) {
    CpuCompletionRecord completion;
    require_paged_attention_completion(
        wait_take_cpu_provider_completion(producer, completion));
    const auto member = std::find_if(
        members.begin(), members.end(), [&](const auto &candidate) {
          return candidate.impl_->phase == Impl::Phase::Submitted &&
                 candidate.impl_->observation.group_identity ==
                     completion.group_identity();
        });
    if (member == members.end())
      attention_provider_invariant_fault();
    member->settle(completion);
  }
}

bool PreparedTransformerAttentionProvider::compiled_decode_cohort_eligible()
    const noexcept {
  return impl_ && impl_->compiled_decode_cohort_eligible;
}

bool PreparedTransformerAttentionProvider::
    ready_for_gpu_transformer_composition(
        const std::shared_ptr<VulkanRuntime> &runtime,
        std::size_t available_command_slots) const noexcept {
  if (!impl_ || impl_->phase != Impl::Phase::Prepared || !runtime ||
      impl_->observation.kind !=
          TransformerAttentionProviderKind::GpuResidentPaged ||
      !impl_->gpu_work ||
      (!impl_->gpu_submission && !impl_->covering_completion_only))
    return false;
  const auto &work = *impl_->gpu_work;
  const auto candidate_ready =
      !work.candidate || work.candidate.uses_compiled_attention_write() ||
      work.candidate.ready_for_attention_composition(runtime);
  return work.compose_candidate_attention &&
         !work.transformer_composition_prepared &&
         !work.transformer_composition_submitted &&
         (!work.candidate || work.candidate.uses_compiled_attention_write() ||
          impl_->observation.candidate_is_page_resident ||
          work.candidate.copy_count() != 0) &&
         candidate_ready &&
         work.attention.ready_for_transformer_composition(runtime) &&
         available_command_slots >=
             work.candidate.composition_command_count() + 1;
}

bool PreparedTransformerAttentionProvider::prepare_gpu_transformer_composition(
    const std::shared_ptr<VulkanRuntime> &runtime,
    std::vector<vk::CommandBuffer> &commands) noexcept {
  const auto available = commands.capacity() - commands.size();
  if (!ready_for_gpu_transformer_composition(runtime, available))
    return false;
  auto &work = *impl_->gpu_work;
  if (work.candidate) {
    work.candidate.append_attention_composition_commands(commands);
    work.candidate.mark_attention_composition_pending();
  }
  commands.push_back(work.attention.prepare_command_for_transformer_composition());
  work.attention.mark_transformer_composition_pending();
  work.transformer_composition_prepared = true;
  return true;
}

std::size_t PreparedTransformerAttentionProvider::
    gpu_transformer_composition_command_count() const noexcept {
  return impl_ && impl_->gpu_work
             ? impl_->gpu_work->candidate.composition_command_count() + 1
             : 0;
}

std::size_t PreparedTransformerAttentionProvider::prepare_retained_gpu_compute(
    std::vector<VulkanRetainedComputeCommand> &commands,
    const std::shared_ptr<SingleGpuCompiledDecodeAttention::Cache> &cache,
    SingleGpuRetainedCommandCache *conversion_cache, std::size_t operation_offset) {
  if (!impl_ || !impl_->gpu_work)
    throw std::logic_error("retained GPU candidate requires resident work");
  auto &candidate = impl_->gpu_work->candidate;
  const auto consumed = candidate ? candidate.prepare_retained_compute(
      commands, conversion_cache, operation_offset) : 0;
  impl_->gpu_work->attention.prepare_retained_compute(commands, cache);
  return consumed;
}

bool PreparedTransformerAttentionProvider::replay_gpu_transformer_composition(
    const std::shared_ptr<VulkanRuntime> &runtime,
    vk::CommandBuffer command) noexcept {
  if (!command ||
      !ready_for_gpu_transformer_composition(
          runtime,
          impl_ && impl_->gpu_work
              ? impl_->gpu_work->candidate.composition_command_count() + 1
              : 0))
    return false;
  auto &work = *impl_->gpu_work;
  if (work.candidate)
    work.candidate.replay_into_attention_composition(command);
  work.attention.replay_into_transformer_composition(command);
  work.attention.mark_transformer_composition_pending();
  work.transformer_composition_prepared = true;
  impl_->transformer_composition_replayed = true;
  return true;
}

bool PreparedTransformerAttentionProvider::try_form_gpu_decode_cohort(
    std::span<PreparedTransformerAttentionProvider *> members,
    SingleGpuCompiledDecodeAttention *compiled, const TensorHandle *parameters,
    bool *compiled_built, bool *compiled_reused, bool *compiled_candidate_write,
    std::size_t parameter_row,
    const VulkanBufferSlice *fallback_arguments,
    const VulkanBufferSlice *parameter_root) noexcept {
  if (members.empty() || members.size() > 32)
    return false;
  std::vector<SingleGpuPagedAttentionAuthority *> attentions;
  std::vector<PreparedVulkanKvCandidateWrite *> candidates;
  attentions.reserve(members.size());
  candidates.reserve(members.size());
  for (std::size_t index = 0; index < members.size(); ++index) {
    auto *member = members[index];
    if (!member ||
        std::find(members.begin(), members.begin() + index, member) !=
            members.begin() + index ||
        !member->impl_ || member->impl_->phase != Impl::Phase::Prepared ||
        member->impl_->observation.kind !=
            TransformerAttentionProviderKind::GpuResidentPaged ||
        !member->impl_->gpu_work ||
        (!member->impl_->gpu_submission &&
         !member->impl_->covering_completion_only)) {
      static std::atomic_flag reported = ATOMIC_FLAG_INIT;
      if (!reported.test_and_set(std::memory_order_relaxed))
        std::fprintf(
            stderr, "compiled GPU decode unavailable: provider member state\n");
      return false;
    }
    if (!member->impl_->compiled_decode_cohort_eligible) {
      static std::atomic_flag reported = ATOMIC_FLAG_INIT;
      if (!reported.test_and_set(std::memory_order_relaxed))
        std::fprintf(stderr, "compiled GPU decode unavailable: provider member "
                             "is not eligible\n");
      return false;
    }
    auto &work = *member->impl_->gpu_work;
    if (!work.compose_candidate_attention ||
        work.transformer_composition_prepared ||
        work.transformer_composition_submitted) {
      static std::atomic_flag reported = ATOMIC_FLAG_INIT;
      if (!reported.test_and_set(std::memory_order_relaxed))
        std::fprintf(stderr,
                     "compiled GPU decode unavailable: provider composition "
                     "state=%d/%d/%d\n",
                     work.compose_candidate_attention,
                     work.transformer_composition_prepared,
                     work.transformer_composition_submitted);
      return false;
    }
    attentions.push_back(&work.attention);
    candidates.push_back(&work.candidate);
  }
  const auto formed = SingleGpuPagedAttentionAuthority::try_form_decode_cohort(
      attentions, candidates, compiled, parameters, compiled_built,
      compiled_reused, compiled_candidate_write, parameter_row,
      fallback_arguments, parameter_root);
  if (!formed && compiled) {
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set(std::memory_order_relaxed))
      std::fprintf(stderr, "compiled GPU decode unavailable: provider cohort "
                           "formation failed\n");
  }
  return formed;
}

bool PreparedTransformerAttentionProvider::replay_gpu_decode_cohort_composition(
    std::span<PreparedTransformerAttentionProvider *> members,
    const std::shared_ptr<VulkanRuntime> &runtime,
    vk::CommandBuffer command,
    std::optional<SingleGpuCompiledDecodeAttention::DiagnosticQueries>
        phase_queries) noexcept {
  if (!command || members.empty() || members.size() > 32)
    return false;
  std::vector<SingleGpuPagedAttentionAuthority *> attentions;
  attentions.reserve(members.size());
  bool compiled_candidate_write = true;
  for (auto *member : members) {
    if (!member ||
        !member->ready_for_gpu_transformer_composition(
            runtime,
            member->impl_ && member->impl_->gpu_work
                ? member->impl_->gpu_work->candidate.composition_command_count() +
                      1
                : 0)) {
      if (member && member->impl_ && member->impl_->gpu_work) {
        const auto &work = *member->impl_->gpu_work;
        std::fprintf(stderr,
                     "cyclic GPU attention replay unavailable: phase=%d "
                     "candidate=%d attention=%d compose=%d prepared=%d "
                     "submitted=%d compiled_write=%d copy_count=%zu "
                     "commands=%zu\n",
                     static_cast<int>(member->impl_->phase),
                     work.candidate.ready_for_attention_composition(runtime),
                     work.attention.ready_for_transformer_composition(runtime),
                     work.compose_candidate_attention,
                     work.transformer_composition_prepared,
                     work.transformer_composition_submitted,
                     work.candidate.uses_compiled_attention_write(),
                     work.candidate.copy_count(),
                     work.candidate.composition_command_count());
      }
      return false;
    }
    auto &work = *member->impl_->gpu_work;
    if (!work.candidate)
      return false;
    compiled_candidate_write = compiled_candidate_write &&
                               work.candidate.uses_compiled_attention_write();
    attentions.push_back(&work.attention);
  }
  if (!compiled_candidate_write)
    for (auto *member : members)
      member->impl_->gpu_work->candidate.replay_into_attention_composition(
          command);
  SingleGpuPagedAttentionAuthority::replay_decode_cohort(attentions, command,
                                                        phase_queries);
  for (auto *member : members) {
    auto &work = *member->impl_->gpu_work;
    work.attention.mark_transformer_composition_pending();
    work.transformer_composition_prepared = true;
    member->impl_->transformer_composition_replayed = true;
  }
  return true;
}

bool PreparedTransformerAttentionProvider::compiled_gpu_decode_cohort_matches(
    std::span<PreparedTransformerAttentionProvider *> members,
    const SingleGpuCompiledDecodeAttention &compiled) noexcept {
  if (members.empty() || members.size() > 32)
    return false;
  std::vector<SingleGpuPagedAttentionAuthority *> attentions;
  attentions.reserve(members.size());
  for (std::size_t index = 0; index < members.size(); ++index) {
    auto *member = members[index];
    if (!member ||
        std::find(members.begin(), members.begin() + index, member) !=
            members.begin() + index ||
        !member->impl_ || member->impl_->phase != Impl::Phase::Prepared ||
        !member->impl_->gpu_work)
      return false;
    auto &work = *member->impl_->gpu_work;
    if (!work.candidate.uses_compiled_attention_write() ||
        work.transformer_composition_prepared ||
        work.transformer_composition_submitted)
      return false;
    attentions.push_back(&work.attention);
  }
  return SingleGpuPagedAttentionAuthority::compiled_decode_cohort_matches(
      attentions, compiled);
}

void PreparedTransformerAttentionProvider::
    adopt_retained_gpu_decode_cohort_composition(
        std::span<PreparedTransformerAttentionProvider *> members) noexcept {
  std::vector<SingleGpuPagedAttentionAuthority *> attentions;
  attentions.reserve(members.size());
  for (auto *member : members) {
    if (!member || !member->impl_ || !member->impl_->gpu_work)
      attention_provider_invariant_fault();
    auto &work = *member->impl_->gpu_work;
    if (!work.candidate.uses_compiled_attention_write() ||
        work.transformer_composition_prepared ||
        work.transformer_composition_submitted)
      attention_provider_invariant_fault();
    attentions.push_back(&work.attention);
  }
  SingleGpuPagedAttentionAuthority::adopt_retained_decode_cohort(attentions);
  for (auto *member : members) {
    auto &work = *member->impl_->gpu_work;
    work.candidate.mark_attention_composition_pending();
    work.attention.mark_transformer_composition_pending();
    work.transformer_composition_prepared = true;
    member->impl_->transformer_composition_replayed = true;
  }
}

bool PreparedTransformerAttentionProvider::
    prepare_gpu_decode_cohort_composition(
        std::span<PreparedTransformerAttentionProvider *> members,
        const std::shared_ptr<VulkanRuntime> &runtime,
        std::vector<vk::CommandBuffer> &commands) noexcept {
  if (members.empty() ||
      commands.capacity() - commands.size() < members.size() + 1)
    return false;
  std::vector<SingleGpuPagedAttentionAuthority *> attentions;
  attentions.reserve(members.size());
  for (auto *member : members) {
    if (!member || !member->ready_for_gpu_transformer_composition(runtime, 2))
      return false;
    auto &work = *member->impl_->gpu_work;
    if (!work.candidate)
      return false;
    work.candidate.append_attention_composition_commands(commands);
    work.candidate.mark_attention_composition_pending();
    attentions.push_back(&work.attention);
  }
  commands.push_back(
      SingleGpuPagedAttentionAuthority::prepare_decode_cohort_command(
          attentions));
  for (auto *member : members) {
    auto &work = *member->impl_->gpu_work;
    work.attention.mark_transformer_composition_pending();
    work.transformer_composition_prepared = true;
  }
  return true;
}

void PreparedTransformerAttentionProvider::submit_gpu_transformer_composition(
    const VulkanQueueSubmissionIdentity &submission,
    bool admit_completion) noexcept {
  // A covering-only layer must remain unadmitted. Established evaluation
  // paths may still retain a prepared fallback group for an unadmitted layer.
  const bool valid =
      impl_ && impl_->phase == Impl::Phase::Prepared && submission &&
      (impl_->covering_completion_only ||
       (impl_->cpu_producer && impl_->gpu_submission)) &&
      (!impl_->covering_completion_only || !admit_completion) &&
      impl_->gpu_work && impl_->gpu_work->transformer_composition_prepared &&
      !impl_->gpu_work->transformer_composition_submitted;
  if (!valid) {
    const std::array context{
        ProcessFatalContextValue{"impl", static_cast<bool>(impl_)},
        ProcessFatalContextValue{
            "phase", impl_ ? static_cast<std::uint64_t>(impl_->phase) : 0},
        ProcessFatalContextValue{"submission", static_cast<bool>(submission)},
        ProcessFatalContextValue{"covering_only",
                                 impl_ && impl_->covering_completion_only},
        ProcessFatalContextValue{"admit_completion", admit_completion},
        ProcessFatalContextValue{"cpu_producer",
                                 impl_ && impl_->cpu_producer != nullptr},
        ProcessFatalContextValue{"cpu_submission",
                                 impl_ && impl_->gpu_submission.has_value()},
        ProcessFatalContextValue{"gpu_work",
                                 impl_ && static_cast<bool>(impl_->gpu_work)},
        ProcessFatalContextValue{
            "composition_prepared",
            impl_ && impl_->gpu_work &&
                impl_->gpu_work->transformer_composition_prepared},
        ProcessFatalContextValue{
            "composition_submitted",
            impl_ && impl_->gpu_work &&
                impl_->gpu_work->transformer_composition_submitted}};
    process_fatal_invariant_with_context("Transformer attention provider",
                                         context);
  }
  auto &work = *impl_->gpu_work;
  if (work.candidate) {
    if (impl_->transformer_composition_replayed)
      work.candidate.mark_replayed_attention_composition_submitted(submission);
    else
      work.candidate.mark_attention_composition_submitted(submission);
  }
  work.attention.mark_transformer_composition_submitted(submission);
  work.transformer_composition_submitted = true;
  if (!admit_completion)
    return;
  admit_submitted_gpu_transformer_composition();
}

void PreparedTransformerAttentionProvider::
    admit_submitted_gpu_transformer_composition() noexcept {
  if (!impl_ || impl_->phase != Impl::Phase::Prepared || !impl_->cpu_producer ||
      impl_->covering_completion_only || !impl_->gpu_submission ||
      !impl_->gpu_work || !impl_->gpu_work->transformer_composition_submitted)
    attention_provider_invariant_fault();
  const auto admission =
      admit_cpu_provider(*impl_->cpu_producer, impl_->gpu_submission->group());
  if (admission != CpuAdmissionStatus::Admitted)
    cpu_attention_admission_invariant_fault(admission);
  impl_->phase = Impl::Phase::Submitted;
}

void PreparedTransformerAttentionProvider::settle() noexcept {
  if (!impl_ || impl_->phase != Impl::Phase::Submitted)
    attention_provider_invariant_fault();
  if (impl_->observation.kind !=
          TransformerAttentionProviderKind::CpuResidentM9M17 &&
      impl_->observation.kind !=
          TransformerAttentionProviderKind::GpuResidentPaged)
    attention_provider_invariant_fault();
  if (!impl_->cpu_producer)
    attention_provider_invariant_fault();
  require_paged_attention_completion(wait_take_cpu_provider_completion(
      *impl_->cpu_producer, impl_->cpu_completion));
  impl_->phase = Impl::Phase::Settled;
  impl_->trace_cpu_completion();
}

void PreparedTransformerAttentionProvider::settle(
    CpuCompletionRecord completion) noexcept {
  if (!impl_ || impl_->phase != Impl::Phase::Submitted ||
      !impl_->cpu_producer ||
      completion.group_identity() != impl_->observation.group_identity)
    attention_provider_invariant_fault();
  impl_->cpu_completion = completion;
  impl_->phase = Impl::Phase::Settled;
  impl_->trace_cpu_completion();
}

void PreparedTransformerAttentionProvider::
    settle_gpu_transformer_composition_covered(
        const VulkanQueueCompletionAuthority &covering_completion) noexcept {
  if (!impl_ || impl_->phase != Impl::Phase::Prepared ||
      impl_->observation.kind !=
          TransformerAttentionProviderKind::GpuResidentPaged ||
      !impl_->gpu_work ||
      (!impl_->covering_completion_only && !impl_->gpu_submission) ||
      !impl_->gpu_work->transformer_composition_submitted ||
      !covering_completion)
    attention_provider_invariant_fault();
  impl_->gpu_work->complete_covered(covering_completion);
  impl_->settled_from_covering_completion = true;
  impl_->phase = Impl::Phase::Settled;
}

void PreparedTransformerAttentionProvider::
    settle_gpu_transformer_composition_direct() noexcept {
  if (!impl_ || impl_->phase != Impl::Phase::Prepared ||
      impl_->observation.kind !=
          TransformerAttentionProviderKind::GpuResidentPaged ||
      !impl_->gpu_work || !impl_->covering_completion_only ||
      !impl_->gpu_work->transformer_composition_submitted)
    attention_provider_invariant_fault();
  impl_->gpu_work->run();
  impl_->phase = Impl::Phase::Settled;
}

const VulkanQueueCompletionAuthority &
PreparedTransformerAttentionProvider::gpu_transformer_composition_completion()
    const noexcept {
  if (!impl_ || impl_->phase != Impl::Phase::Settled || !impl_->gpu_work ||
      !impl_->gpu_work->transformer_composition_submitted ||
      !impl_->gpu_work->transformer_completion)
    attention_provider_invariant_fault();
  return impl_->gpu_work->transformer_completion;
}

std::shared_ptr<TensorStorage>
PreparedTransformerAttentionProvider::gpu_transformer_composition_workspace()
    const noexcept {
  if (!impl_ || impl_->phase != Impl::Phase::Prepared || !impl_->gpu_work)
    return {};
  return impl_->gpu_work->attention.shared_resident_workspace_for_composition();
}

void PreparedTransformerAttentionProvider::publish_and_acknowledge() noexcept {
  if (!impl_ || impl_->phase != Impl::Phase::Settled)
    attention_provider_invariant_fault();
  if (!impl_->cpu_producer && !impl_->covering_completion_only)
    attention_provider_invariant_fault();
  if (impl_->observation.kind ==
      TransformerAttentionProviderKind::CpuResidentM9M17) {
    impl_->cpu_publication.publish_and_acknowledge(*impl_->cpu_producer,
                                                   impl_->cpu_completion);
  } else if (impl_->observation.kind ==
             TransformerAttentionProviderKind::GpuResidentPaged) {
    if (!impl_->gpu_work || !impl_->gpu_work->route->delivered() ||
        (!impl_->covering_completion_only && !impl_->gpu_submission))
      attention_provider_invariant_fault();
    if (!impl_->covering_completion_only &&
        !impl_->settled_from_covering_completion)
      CpuProviderSettlement::claim(*impl_->cpu_producer, impl_->cpu_completion,
                                   impl_->gpu_submission->group_instance())
          .acknowledge();
  } else {
    attention_provider_invariant_fault();
  }
  if (impl_->owned_cpu_producer)
    release_cpu_provider(impl_->owned_cpu_producer);
  impl_->phase = Impl::Phase::Finished;
  impl_.reset();
}

void PreparedTransformerAttentionProvider::request_cancel() noexcept {
  if (!impl_ || impl_->phase == Impl::Phase::Finished)
    attention_provider_invariant_fault();
  if (impl_->gpu_work)
    impl_->gpu_work->cancel_requested.store(true, std::memory_order_release);
}

std::shared_ptr<std::atomic<bool>>
PreparedTransformerAttentionProvider::gpu_cancel_intent() const noexcept {
  if (!impl_ || !impl_->gpu_work)
    return {};
  return {impl_->gpu_work, &impl_->gpu_work->cancel_requested};
}

void PreparedTransformerAttentionProvider::cancel() noexcept {
  if (!impl_ || impl_->phase == Impl::Phase::Finished)
    attention_provider_invariant_fault();
  request_cancel();
  if (impl_->phase == Impl::Phase::Submitted)
    settle();
  if (impl_->phase == Impl::Phase::Settled) {
    if (impl_->observation.kind ==
        TransformerAttentionProviderKind::CpuResidentM9M17)
      impl_->cpu_publication.acknowledge_without_publication(
          *impl_->cpu_producer, impl_->cpu_completion);
    else if (impl_->observation.kind ==
             TransformerAttentionProviderKind::GpuResidentPaged) {
      if (!impl_->covering_completion_only &&
          !impl_->settled_from_covering_completion)
        CpuProviderSettlement::claim(*impl_->cpu_producer,
                                     impl_->cpu_completion,
                                     impl_->gpu_submission->group_instance())
            .acknowledge();
    } else
      attention_provider_invariant_fault();
  }
  if (impl_->owned_cpu_producer)
    release_cpu_provider(impl_->owned_cpu_producer);
  impl_->phase = Impl::Phase::Finished;
  impl_.reset();
}

std::unique_ptr<PreparedTransformerAttentionProvider::Impl>
prepare_cpu_resident_attention_provider_impl(
    std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> attention,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    CpuExecutionProducer &producer, CpuExecutionGroupIdentity group_identity,
    PagedAttentionExecutionDomain execution_domain,
    std::uint64_t request_epoch) {
  if (!attention || !runtime || !producer || request_epoch == 0)
    throw std::invalid_argument("CPU attention provider authority is absent");
  execution_domain.validate();
  if (execution_domain.kind != PagedAttentionExecutionDomainKind::CpuNuma)
    throw std::invalid_argument(
        "CPU attention provider domain is not CPU NUMA");
  const auto view = PagedCachedAttentionAuthorityAccess::view(*attention);
  if (view.residency != KvPageResidencyTier::Cpu ||
      view.backing != KvPageBackingKind::CpuRam)
    throw std::invalid_argument("CPU attention provider residency mismatch");

  auto trace = execution_diagnostic_chunk_trace_enabled()
      ? std::make_shared<CpuPagedAttentionTrace>() : nullptr;
  auto submission = CpuPagedCachedAttentionRunnableSubmission::prepare(
      group_identity, attention, trace);
  auto publication = submission.take_publication();
  const auto &output = view.output->tensor();
  const auto &queries = view.queries->tensor();
  const auto &new_keys = view.new_keys->tensor();
  const auto &new_values = view.new_values->tensor();
  const auto config = *view.config;
  std::size_t retained_bytes = 0;
  for (const auto &page : view.host_ranges) {
    const auto elements = checked_multiply(
        static_cast<std::size_t>(page.token_count),
        checked_add(
            checked_multiply(static_cast<std::size_t>(config.kv_head_count),
                             static_cast<std::size_t>(config.key_head_dim)),
            checked_multiply(static_cast<std::size_t>(config.kv_head_count),
                             static_cast<std::size_t>(
                                 config.stored_value_head_dimension()))));
    retained_bytes =
        checked_add(retained_bytes, checked_multiply(elements, sizeof(float)));
  }
  const auto reductions =
      checked_multiply(static_cast<std::size_t>(config.query_rows),
                       static_cast<std::size_t>(config.query_head_count));
  std::size_t workspace_bytes =
      view.workspace->weighted_values.tensor().desc().byte_size;
  workspace_bytes = checked_add(
      workspace_bytes, view.workspace->maxima.tensor().desc().byte_size);
  workspace_bytes = checked_add(
      workspace_bytes, view.workspace->denominators.tensor().desc().byte_size);
  if (view.workspace->reduced_maxima)
    workspace_bytes =
        checked_add(workspace_bytes,
                    view.workspace->reduced_maxima->tensor().desc().byte_size);
  if (view.workspace->reduced_denominators)
    workspace_bytes = checked_add(
        workspace_bytes,
        view.workspace->reduced_denominators->tensor().desc().byte_size);

  auto impl = std::make_unique<PreparedTransformerAttentionProvider::Impl>();
  auto &observation = impl->observation;
  observation.kind = TransformerAttentionProviderKind::CpuResidentM9M17;
  observation.production_eligible = true;
  observation.candidate_publication_after_output_bridge = true;
  observation.request = view.execution_request;
  observation.transaction = view.transaction;
  observation.request_epoch = request_epoch;
  observation.layer = view.layer;
  observation.candidate_begin = view.candidate_begin;
  observation.candidate_end = view.candidate_end;
  observation.candidate_is_page_resident = view.candidate_is_page_resident;
  observation.query_rows = config.query_rows;
  observation.query_heads = config.query_head_count;
  observation.kv_heads = config.kv_head_count;
  observation.key_head_dimension = config.key_head_dim;
  observation.value_head_dimension = config.value_head_dim;
  observation.latent_rotary_dimension =
      config.compact_rotary_head_dim.value_or(0);
  observation.execution_domain = execution_domain;
  observation.group_identity = group_identity;
  observation.residency = view.residency;
  observation.backing = view.backing;
  observation.summary_algebra_identity = kPagedKvStableSummaryAlgebraIdentity;
  observation.summary_algebra_revision = kPagedKvStableSummaryAlgebraRevision;
  observation.output_storage_identity = output.storage()->storage_identity();
  observation.output_offset_bytes = output.offset_bytes();
  observation.output_size_bytes = output.desc().byte_size;
  observation.query_storage_identity = queries.storage()->storage_identity();
  observation.query_offset_bytes = queries.offset_bytes();
  observation.query_size_bytes = queries.desc().byte_size;
  observation.candidate_key_storage_identity =
      new_keys.storage()->storage_identity();
  observation.candidate_key_offset_bytes = new_keys.offset_bytes();
  observation.candidate_key_size_bytes = new_keys.desc().byte_size;
  observation.candidate_value_storage_identity =
      new_values.storage()->storage_identity();
  observation.candidate_value_offset_bytes = new_values.offset_bytes();
  observation.candidate_value_size_bytes = new_values.desc().byte_size;
  observation.visible_pages = view.host_ranges.size();
  observation.tiles = view.tasks.size();
  observation.summaries = view.tasks.size();
  observation.reductions = reductions;
  observation.runnable_groups = 1;
  observation.runnables = submission.root_count() + 1;
  observation.completion_records = 1;
  observation.retained_committed_page_bytes = retained_bytes;
  observation.summary_workspace_bytes = workspace_bytes;
  impl->cpu_runtime = std::move(runtime);
  impl->cpu_producer = &producer;
  impl->cpu_trace = std::move(trace);
  if (attention->transferred_selection())
    impl->transferred_selection = std::move(attention);
  impl->cpu_submission.emplace(std::move(submission));
  impl->cpu_publication = std::move(publication);
  validate_transformer_attention_provider_for_production(impl->observation);
  return impl;
}

PreparedTransformerAttentionProvider prepare_cpu_resident_attention_provider(
    std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> attention,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    CpuExecutionGroupIdentity group_identity,
    PagedAttentionExecutionDomain execution_domain,
    std::uint64_t request_epoch) {
  if (!runtime)
    throw std::invalid_argument("CPU attention provider authority is absent");
  auto producer = runtime->create_producer();
  auto impl = prepare_cpu_resident_attention_provider_impl(
      std::move(attention), std::move(runtime), producer, group_identity,
      execution_domain, request_epoch);
  impl->owned_cpu_producer = std::move(producer);
  impl->cpu_producer = &impl->owned_cpu_producer;
  return PreparedTransformerAttentionProvider(std::move(impl));
}

PreparedTransformerAttentionProvider prepare_cpu_resident_attention_provider(
    std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> attention,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    CpuExecutionProducer &producer, CpuExecutionGroupIdentity group_identity,
    PagedAttentionExecutionDomain execution_domain,
    std::uint64_t request_epoch) {
  return PreparedTransformerAttentionProvider(
      prepare_cpu_resident_attention_provider_impl(
          std::move(attention), std::move(runtime), producer, group_identity,
          execution_domain, request_epoch));
}

// Couples a fully prepared reader with its exact resource envelope until the
// common provider transfers both into one M17-owned completion.
struct PreparedResidentReader {
  PreparedSingleGpuPagedAttention attention;
  SingleGpuPagedAttentionLimits limits;
};

// Ordinary shared-KV consumers may publish an alias after the physical owner;
// compact MLA has no such semantic alias and must copy its distinct rows.
bool permits_shared_candidate_alias(
    const GpuResidentTransformerAttentionPreparation &) noexcept {
  return true;
}
bool permits_shared_candidate_alias(
    const GpuResidentCompactMlaAttentionPreparation &) noexcept {
  return false;
}

// Prepares ordinary page-native arithmetic without taking over candidate or
// M17 settlement ownership from the common provider progression.
PreparedResidentReader prepare_resident_reader(
    GpuResidentTransformerAttentionPreparation &preparation,
    RequestPagedKvLayerAuthorization reader_grant,
    const std::shared_ptr<ResidentAttentionCompletionRoute> &route,
    std::uint64_t transaction) {
  SingleGpuResidentPagedAttentionSpec spec{
      std::move(reader_grant),
      preparation.reservation,
      preparation.config,
      preparation.positions,
      preparation.queries,
      preparation.output,
      preparation.attention_sinks,
      preparation.shared_summary_storage,
      preparation.computation_mode,
      preparation.evaluation_owned_fence,
      preparation.defer_decode_cohort_dispatch,
      preparation.latent_layout};
  if (spec.config.bidirectional_canvas) {
    spec.canvas_keys = preparation.keys;
    spec.canvas_values = preparation.values;
  } else {
    spec.batch_prefill_rows = preparation.batch_prefill_rows;
    spec.invocation_arguments = preparation.invocation_arguments;
    spec.invocation_root = preparation.invocation_root;
  }
  spec.task_plan = std::move(preparation.task_plan);
  if (preparation.image_block_ends)
    spec.image_block_ends = *preparation.image_block_ends;
  const auto page_tokens = spec.reservation->config().tokens_per_page;
  if (preparation.selected_attention) {
    const auto rows = static_cast<std::size_t>(spec.config.query_rows);
    const auto heads = static_cast<std::size_t>(spec.config.query_head_count);
    SingleGpuPagedAttentionLimits limits;
    limits.in_flight_operations = 1;
    limits.query_rows = rows;
    limits.query_heads = heads;
    limits.kv_heads = static_cast<std::size_t>(spec.config.kv_head_count);
    limits.visible_pages = static_cast<std::size_t>(
        1 + (spec.authorization.candidate_end() - 1) / page_tokens);
    limits.reductions = checked_multiply(rows, heads);
    limits.workspace_bytes = preparation.selected_attention->workspace_bytes;
    spec.selected_attention = std::move(preparation.selected_attention);
    return {prepare_gpu_resident_paged_attention(
                std::move(spec), preparation.runtime, limits,
                {preparation.operation, preparation.request_epoch, transaction}, route), limits};
  }
  if (spec.task_plan && spec.task_plan->matches(
          spec.config, spec.cache_positions, page_tokens,
          spec.defer_decode_cohort_dispatch, spec.image_block_ends)) {
    record_execution_diagnostic_timing(
        ExecutionDiagnosticStage::VulkanAheadAttentionTaskPlanReuse, 0);
  } else {
    spec.task_plan.reset();
    // Ordinary fixed prefill plans its workspace from the visible interval.
    // It constructs explicit tasks locally only when the storage needs them.
    if (!spec.reservation->uses_fixed_buffers() || spec.config.bidirectional_canvas ||
        !spec.image_block_ends.empty() || spec.defer_decode_cohort_dispatch)
      spec.task_plan = std::make_shared<const ResidentPagedAttentionTaskPlan>(
          spec.config, spec.cache_positions, page_tokens,
          spec.defer_decode_cohort_dispatch, spec.image_block_ends);
  }
  auto limits =
      plan_gpu_resident_paged_attention_limits(spec, preparation.runtime);
  auto attention = prepare_gpu_resident_paged_attention(
      std::move(spec), preparation.runtime, limits,
      {preparation.operation, preparation.request_epoch, transaction}, route);
  return {std::move(attention), limits};
}

// Prepares compressed MLA arithmetic over the same retained request pages;
// KV-B and rotary queries remain distinct from the candidate latent/rotary
// tensors that the common writer publishes.
PreparedResidentReader prepare_resident_reader(
    GpuResidentCompactMlaAttentionPreparation &preparation,
    RequestPagedKvLayerAuthorization reader_grant,
    const std::shared_ptr<ResidentAttentionCompletionRoute> &route,
    std::uint64_t transaction) {
  SingleGpuResidentCompactMlaAttentionSpec spec{
      std::move(reader_grant),  preparation.reservation,
      preparation.config,       preparation.nonrotary_query_width,
      preparation.rotary_width, preparation.positions,
      preparation.queries,      preparation.rotary_queries,
      preparation.kv_b_weight,  preparation.output};
  auto limits =
      plan_gpu_resident_compact_mla_attention_limits(spec, preparation.runtime);
  auto attention = prepare_gpu_resident_compact_mla_attention(
      std::move(spec), preparation.runtime, limits,
      {preparation.operation, preparation.request_epoch, transaction}, route);
  return {std::move(attention), limits};
}

// Binds either semantic representation's two one-shot grants to one M17
// completion. Copy publication precedes the page-native GPU read; the service
// retains final KV commit, and this common owner retains cancellation/wait.
template <class Preparation>
PreparedTransformerAttentionProvider
prepare_gpu_resident_attention_provider_impl(
    Preparation preparation, std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    CpuExecutionProducer &producer, CpuExecutionGroupIdentity group_identity) {
  if (!preparation.grants || !preparation.reservation || !preparation.runtime ||
      !runtime || !producer || !group_identity.value ||
      !preparation.request_epoch || !preparation.operation)
    throw std::invalid_argument("GPU attention provider authority is absent");
  const bool covering_completion_only = [&] {
    if constexpr (std::is_same_v<Preparation,
                                 GpuResidentTransformerAttentionPreparation>)
      return preparation.covering_completion_only;
    return false;
  }();
  if constexpr (std::is_same_v<Preparation,
                               GpuResidentTransformerAttentionPreparation>) {
    // A rejected compiled prefix must keep the ordinary page reader viable.
    // Decide that physical condition before consuming either one-shot grant.
    preparation.defer_decode_cohort_dispatch =
        preparation.defer_decode_cohort_dispatch &&
        !preparation.selected_attention && !preparation.image_block_ends &&
        !preparation.config.bidirectional_canvas &&
        preparation.reservation->has_contiguous_token_prefix(
            preparation.grants->layer(), preparation.grants->candidate_end());
  }
  auto [candidate_grant, reader_grant] = preparation.grants->take("provider");
  const auto request = candidate_grant.request();
  const auto execution_request = candidate_grant.execution_request();
  const auto transaction = candidate_grant.transaction();
  const auto layer = candidate_grant.layer();
  const auto candidate_begin = candidate_grant.candidate_begin();
  const auto candidate_end = candidate_grant.candidate_end();
  const auto shared_alias = candidate_grant.candidate_is_page_resident();
  const auto canvas = candidate_grant.reads_prefix_only();
  if (canvas != preparation.config.bidirectional_canvas ||
      (canvas && shared_alias))
    throw std::invalid_argument("GPU attention canvas grants are inconsistent");
  if (shared_alias && !permits_shared_candidate_alias(preparation))
    throw std::invalid_argument(
        "compact MLA candidate cannot alias a physical KV owner");
  auto work =
      std::make_shared<PreparedTransformerAttentionProvider::Impl::GpuWork>();
  if constexpr (std::is_same_v<Preparation,
                               GpuResidentTransformerAttentionPreparation>)
    // Both numerical policies use the same evaluation-owned composition
    // lifecycle. Each selects its own retained attention arithmetic:
    // Performance uses the head-parallel reduction, while Correctness keeps
    // scalar ascending-K and ascending-token order in its dedicated kernel.
    work->compose_candidate_attention = true;
  const bool compiler_owned_dispatch = [&] {
    if constexpr (std::is_same_v<Preparation,
                                 GpuResidentTransformerAttentionPreparation>)
      return preparation.defer_decode_cohort_dispatch;
    return false;
  }();
  std::optional<VulkanBufferSlice> candidate_arguments;
  std::optional<VulkanBufferSlice> candidate_root;
  if constexpr (std::is_same_v<Preparation,
                               GpuResidentTransformerAttentionPreparation>) {
    candidate_arguments = preparation.candidate_invocation_arguments;
    candidate_root = preparation.invocation_root;
  }
  if (!canvas)
    work->candidate =
      shared_alias
          ? PreparedVulkanKvCandidateWrite::prepare_shared_alias(
                std::move(candidate_grant), preparation.reservation)
          : PreparedVulkanKvCandidateWrite::prepare(
                std::move(candidate_grant), preparation.reservation,
                preparation.keys, preparation.values,
                preparation.evaluation_owned_fence, compiler_owned_dispatch,
                candidate_arguments,
                candidate_root);
  const SingleGpuPagedAttentionCompletion expected{
      request, preparation.request_epoch, transaction, layer,
      preparation.operation};
  work->route = std::make_shared<ResidentAttentionCompletionRoute>(expected);
  auto reader = prepare_resident_reader(preparation, std::move(reader_grant),
                                        work->route, transaction);
  std::optional<CpuProviderSingleRunnableSubmission> submission;
  if (!covering_completion_only)
    submission.emplace(CpuProviderSingleRunnableSubmission::prepare(
        group_identity, [work] { work->run(); }));

  const auto device_identity = [](const TensorHandle &handle) {
    if (!handle.is_valid() || !handle.storage()->is_vulkan_storage())
      throw std::invalid_argument("GPU attention tensor is not device-backed");
    return handle.storage()->vulkan_buffer().storage_identity();
  };
  auto impl = std::make_unique<PreparedTransformerAttentionProvider::Impl>();
  if constexpr (std::is_same_v<Preparation,
                               GpuResidentTransformerAttentionPreparation>)
    // Eligibility follows the lower owner's explicit deferred-dispatch
    // preparation. Dynamic Correctness attention must remain composable
    // without being mistaken for a compiled-cohort member.
    impl->compiled_decode_cohort_eligible =
        preparation.defer_decode_cohort_dispatch;
  auto &observation = impl->observation;
  observation.kind = TransformerAttentionProviderKind::GpuResidentPaged;
  observation.production_eligible = true;
  observation.candidate_publication_after_output_bridge = false;
  // Provider routing follows the current generation; physical completion
  // above still validates the persistent reservation and transaction.
  observation.request = execution_request;
  observation.transaction = transaction;
  observation.request_epoch = preparation.request_epoch;
  observation.layer = layer;
  observation.candidate_begin = candidate_begin;
  observation.candidate_end = candidate_end;
  observation.candidate_is_page_resident = shared_alias;
  observation.query_rows = preparation.config.query_rows;
  observation.query_heads = preparation.config.query_head_count;
  observation.kv_heads = preparation.config.kv_head_count;
  observation.key_head_dimension = preparation.config.key_head_dim;
  observation.value_head_dimension = preparation.config.value_head_dim;
  if constexpr (std::is_same_v<Preparation,
                               GpuResidentTransformerAttentionPreparation>)
    if (preparation.latent_layout)
      observation.latent_rotary_dimension =
          preparation.latent_layout->rotary_width;
  observation.execution_domain = {PagedAttentionExecutionDomainKind::Gpu, 0};
  observation.group_identity = group_identity;
  observation.residency = KvPageResidencyTier::Gpu;
  observation.backing = KvPageBackingKind::GpuMemory;
  observation.summary_algebra_identity = kPagedKvStableSummaryAlgebraIdentity;
  observation.summary_algebra_revision = kPagedKvStableSummaryAlgebraRevision;
  observation.output_storage_identity = device_identity(preparation.output);
  observation.output_offset_bytes =
      tensor_handle_to_vulkan_buffer_range(preparation.output).offset_bytes;
  observation.output_size_bytes = preparation.output.desc().byte_size;
  observation.query_storage_identity = device_identity(preparation.queries);
  observation.query_offset_bytes =
      tensor_handle_to_vulkan_buffer_range(preparation.queries).offset_bytes;
  observation.query_size_bytes = preparation.queries.desc().byte_size;
  observation.candidate_key_storage_identity =
      device_identity(preparation.keys);
  observation.candidate_key_offset_bytes =
      tensor_handle_to_vulkan_buffer_range(preparation.keys).offset_bytes;
  observation.candidate_key_size_bytes = preparation.keys.desc().byte_size;
  observation.candidate_value_storage_identity =
      device_identity(preparation.values);
  observation.candidate_value_offset_bytes =
      tensor_handle_to_vulkan_buffer_range(preparation.values).offset_bytes;
  observation.candidate_value_size_bytes = preparation.values.desc().byte_size;
  observation.visible_pages = reader.limits.visible_pages;
  observation.tiles = reader.limits.tiles;
  observation.summaries = reader.limits.summaries;
  observation.reductions = reader.limits.reductions;
  observation.covering_completion_only = covering_completion_only;
  observation.runnable_groups = covering_completion_only ? 0 : 1;
  observation.runnables = covering_completion_only ? 0 : 1;
  observation.completion_records = covering_completion_only ? 0 : 1;
  observation.summary_workspace_bytes = reader.limits.workspace_bytes;
  validate_transformer_attention_provider_for_production(observation);
  impl->covering_completion_only = covering_completion_only;
  if (!covering_completion_only) {
    impl->cpu_runtime = std::move(runtime);
    impl->cpu_producer = &producer;
    impl->gpu_submission.emplace(std::move(*submission));
  }
  impl->gpu_work = work;
  // No operation has been admitted or submitted. This is the final no-throw
  // ownership transition, after every fallible validation above succeeded.
  work->attention.prepare(std::move(reader.attention));
  return PreparedTransformerAttentionProvider(std::move(impl));
}

PreparedTransformerAttentionProvider prepare_gpu_resident_attention_provider(
    GpuResidentTransformerAttentionPreparation preparation,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    CpuExecutionProducer &producer, CpuExecutionGroupIdentity group_identity) {
  return prepare_gpu_resident_attention_provider_impl(
      std::move(preparation), std::move(runtime), producer, group_identity);
}

PreparedTransformerAttentionProvider
prepare_gpu_resident_compact_mla_attention_provider(
    GpuResidentCompactMlaAttentionPreparation preparation,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    CpuExecutionProducer &producer, CpuExecutionGroupIdentity group_identity) {
  return prepare_gpu_resident_attention_provider_impl(
      std::move(preparation), std::move(runtime), producer, group_identity);
}

} // namespace vulformer

#endif
