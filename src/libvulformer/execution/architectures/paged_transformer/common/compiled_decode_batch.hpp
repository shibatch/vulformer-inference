#pragma once

#include "core/process_fatal.hpp"
#include "execution/architectures/common/generation_status.hpp"
#include "execution/architectures/paged_transformer/common/compiled_decode_cohort_selection.hpp"
#include "execution/architectures/paged_transformer/common/compiled_decode_program_provider.hpp"
#include "kv/request_paged_kv_state.hpp"
#include "scheduler/serving_scheduler_core.hpp"

namespace vulformer {

// Own the request-scale resources of one admitted retained-program execution.
// Capacity comes from the service's batch budget. Publications keep stable
// addresses until every transaction has committed or been abandoned; clearing
// the batch retires transactions before their publication storage is reused.
struct CompiledDecodeBatch {
  std::vector<CompiledDecodeMember> members;
  std::vector<RequestPagedKvCompiledStepPublication> publications;
  std::vector<RequestPagedKvStepTransaction> transactions;

  void reserve(std::size_t capacity) {
    members.reserve(capacity);
    transactions.reserve(capacity);
    publications.reserve(capacity);
  }

  void clear() noexcept {
    transactions.clear();
    publications.clear();
    members.clear();
  }

  // Only exact, already-admitted immutable program membership enters here.
  // The device owner settles publication; the service commits each request
  // after checking cancellation through its existing coordinator authority.
  // A singleton uses the same retained program and transaction lifecycle.
  // The caller retains the returned physical pending owner through complete;
  // this batch retains request/KV resources until coordinator settlement.
  std::unique_ptr<CompiledDecodePendingInvocation>
  begin(CompiledDecodeProgramProvider &backend) {
    if (members.empty() || !transactions.empty() || !publications.empty() ||
        members.size() > transactions.capacity() ||
        members.size() > publications.capacity())
      throw std::logic_error("invalid compiled decode batch");
    for (std::size_t index = 0; index < members.size(); ++index) {
      if (!members[index].paged)
        throw std::logic_error("compiled decode member has no KV state");
      auto [transaction, publication] =
          backend.begin_compiled_decode_kv_step(members[index]);
      transactions.push_back(std::move(transaction));
      publications.push_back(std::move(publication));
      members[index].publication = &publications.back();
      members[index].transaction = &transactions.back();
    }
    auto pending = backend.try_begin_direct_compiled_decode_cohort(members);
    if (!pending)
      throw std::runtime_error("warmed decode program changed after admission");
    return pending;
  }

  // Both synchronous callers and the service's completion worker consume the
  // exact admitted invocation here; validation is independent of scheduling.
  CompiledDecodeResult complete(
      std::unique_ptr<CompiledDecodePendingInvocation> pending) {
    if (!pending)
      process_fatal_invariant("compiled decode pending invocation is absent");
    const auto submission = pending->submission_identity();
    if (!submission.is_valid())
      process_fatal_invariant("compiled decode pending submission identity");
    auto selected = pending->complete();
    if (selected.submission != submission ||
        !selected.completion.settles(submission))
      throw std::runtime_error(
          "warmed decode program completion differs from submission");
    if (selected.tokens.size() != members.size())
      throw std::runtime_error(
          "warmed decode program returned wrong token count");
    return selected;
  }

  CompiledDecodeResult execute(CompiledDecodeProgramProvider &backend) {
    return complete(begin(backend));
  }
};

// Bind a ready scheduler frontier to immutable device-program membership.
// The request protocol is shared by paged services; callers supply registry,
// cancellation observation and phase accounting under their coordinator lock.
// A cancellation published after selection is handled at settlement, never
// treated as a changed-admission invariant or allowed to release live GPU KV.
template <class Reservations, class Lookup, class GetExecution, class GetHandle,
          class GetGeneration, class GetPaged, class ObserveCancellation,
          class AllowMember, class BeginExecution, class OnMiss>
CompiledDecodeCohortSelection claim_compiled_decode_batch(
    CompiledDecodeProgramProvider &backend, ServingSchedulerCore &scheduler,
    std::vector<ServingUnitStart> &staged, CompiledDecodeBatch &batch,
    Reservations &reservations, Lookup &&lookup, GetExecution &&get_execution,
    GetHandle &&get_handle, GetGeneration &&get_generation,
    GetPaged &&get_paged, ObserveCancellation &&observe_cancellation,
    AllowMember &&allow_member, BeginExecution &&begin_execution,
    OnMiss &&on_miss, bool allow_host_sampling = false,
    std::size_t ready_member_budget = 0,
    const ServingDeviceRoundLimits *ready_limits = nullptr,
    bool regroup_with_prepared_work = false) {
  const auto result_present = [](const auto &request) {
    if constexpr (requires { request.result(); })
      return bool(request.result());
    else
      return bool(request.result);
  };
  const auto external_stage_of = [](const auto &request) {
    if constexpr (requires { request.external_stage(); })
      return request.external_stage();
    else
      return request.external_stage;
  };
  if (ready_limits) {
    scheduler.poll_next_unit_starts_into(*ready_limits, staged);
  } else {
    while (staged.size() < staged.capacity()) {
      const auto polled = scheduler.poll_next_unit_start();
      if (polled.status != ServingSchedulerPollStatus::UnitStartReady)
        break;
      staged.push_back(*polled.unit_start);
    }
  }
  const auto make_member = [&](const ServingUnitStart &unit, bool require_ready)
      -> CompiledDecodeMemberProbe {
    auto *request = lookup(unit.request.value);
    if (!request)
      throw std::logic_error("compiled decode scheduler request is absent");
    auto &execution = get_execution(*request);
    using ExternalStage = decltype(external_stage_of(*request));
    const auto reject = [](CompiledDecodeProbeMissReason reason) {
      return CompiledDecodeMemberProbe{std::nullopt, reason};
    };
    if (unit.job_kind != ServingJobKind::DecodeStep)
      return reject(CompiledDecodeProbeMissReason::NotDecode);
    if (!request->decode_token)
      return reject(CompiledDecodeProbeMissReason::MissingToken);
    if (!get_paged(*request))
      return reject(CompiledDecodeProbeMissReason::MissingPagedState);
    if (result_present(*request))
      return reject(CompiledDecodeProbeMissReason::ResultPresent);
    if (!allow_host_sampling &&
        generation_needs_full_logits(get_generation(*request), request->generated.size()))
      return reject(CompiledDecodeProbeMissReason::HostSampling);
    if (observe_cancellation(*request))
      return reject(CompiledDecodeProbeMissReason::Cancelled);
    // The owning service applies its own physical-placement policy. A shared
    // request selector cannot infer the backend's KV provider from this
    // common paged-state representation.
    if (!allow_member(*request, unit))
      return reject(CompiledDecodeProbeMissReason::PlacementDisallowed);
    const bool planning_in_flight = [&] {
      if constexpr (requires { execution.planning_in_flight(); })
        return execution.planning_in_flight();
      else
        return execution.planning_in_flight;
    }();
    const bool execution_busy = [&] {
      if constexpr (requires { execution.unit(); })
        return bool(execution.operation()) || bool(execution.unit()) ||
               bool(execution.plan()) || bool(execution.runtime()) ||
               bool(execution.scheduler_plan());
      else
        return bool(execution.operation) || bool(execution.unit) ||
               bool(execution.plan) || bool(execution.runtime) ||
               bool(execution.scheduler_plan);
    }();
    if (require_ready &&
        (planning_in_flight || request->compiled_decode_in_flight ||
         execution_busy ||
         external_stage_of(*request) != ExternalStage::None))
      return reject(CompiledDecodeProbeMissReason::RequestBusy);
    // A compiled program captures the current physical KV bindings. The
    // ordinary planning path must grow a bounded GPU horizon at a page
    // boundary before another compiled program can be selected.
    if (unit.required_kv_tokens >
        get_paged(*request)->reserved_token_capacity())
      return reject(CompiledDecodeProbeMissReason::GpuKvHorizonGrowth);
    return {CompiledDecodeMember{compiled_decode_step(unit),
                                 *request->decode_token, get_paged(*request),
                                 nullptr, nullptr,
                                 generation_needs_full_logits(
                                     get_generation(*request), request->generated.size())},
            CompiledDecodeProbeMissReason::None};
  };
  const auto can_await_peer =
      [&](const CompiledDecodeCohortMembership::Request &identity) {
        auto *request = lookup(identity.id.raw_id());
        if (!request || get_handle(*request).request_epoch != identity.epoch ||
            result_present(*request) || request->progress_blocked ||
            observe_cancellation(*request))
          return false;
        using ExternalStage = decltype(external_stage_of(*request));
        switch (external_stage_of(*request)) {
        case ExternalStage::SamplingReady:
        case ExternalStage::SamplingInFlight:
        case ExternalStage::ObservationReady:
        case ExternalStage::ObservationInFlight:
          return true;
        case ExternalStage::ProgressReady:
        case ExternalStage::ProgressInFlight:
          return !request->sampled_terminal;
        default:
          return false;
        }
      };
  // Published token work at this model entrance can share decode rows after
  // canonical preparation. A retained singleton must not bypass an already
  // prepared decode any more than a prefill. Preserve exact starts and use the
  // existing regroup reason, without waiting for an unpublished peer.
  if (regroup_with_prepared_work) {
    for (const auto &unit : staged)
      if (make_member(unit, true).member)
        on_miss(unit, CompiledDecodeProbeMissReason::ReadyRegrouping, 0, 0);
    return CompiledDecodeCohortSelection::Ordinary;
  }
  const auto selected = select_compiled_decode_cohort(
      backend, staged, batch.members, make_member, can_await_peer,
      [&](const ServingUnitStart &unit) {
        auto *request = lookup(unit.request.value);
        if (!request)
          throw std::logic_error("compiled decode scheduler claim changed");
        auto &execution = get_execution(*request);
        const bool has_unit = [&] {
          if constexpr (requires { execution.unit(); })
            return bool(execution.unit());
          else
            return bool(execution.unit);
        }();
        if (has_unit)
          throw std::logic_error("compiled decode scheduler claim changed");
        if constexpr (requires { execution.select_unit(unit); })
          execution.select_unit(unit);
        else
          execution.unit = unit;
      },
      on_miss, ready_member_budget);
  if (selected != CompiledDecodeCohortSelection::Ready)
    return selected;
  for (const auto &member : batch.members) {
    auto *request = lookup(member.unit.request.value);
    if (!request || !request->settlement_reservation)
      throw std::logic_error("compiled decode claim has no settlement owner");
    begin_execution(*request);
    request->compiled_decode_in_flight = true;
    if constexpr (!requires { get_execution(*request).plan_prefill(); })
      get_execution(*request).plan_prefill = false;
    reservations.push_back(&*request->settlement_reservation);
  }
  return selected;
}

} // namespace vulformer
