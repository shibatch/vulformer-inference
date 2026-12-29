#pragma once

#include "execution/architectures/paged_transformer/common/compiled_decode_program_provider.hpp"
#include "scheduler/serving_scheduler_core.hpp"

namespace vulformer {

// Selection never blocks or creates request authority. Wait means that exact
// retained peers have pending notifications; the existing coordinator retries.
enum class CompiledDecodeCohortSelection { Ordinary, Wait, Ready };

// These describe the decision actually made by the common selector. The
// service may attach a miss to a later ordinary GPU decode visit; a failed
// speculative probe alone is not evidence that ordinary work ran.
enum class CompiledDecodeProbeMissReason {
  None,
  MissingRequest,
  NotDecode,
  NotFirstLayer,
  MissingToken,
  MissingPagedState,
  ResultPresent,
  HostSampling,
  LogitObserver,
  TeacherForcing,
  Cancelled,
  PlacementDisallowed,
  RequestBusy,
  GpuKvHorizonGrowth,
  OrdinaryPlanningBeforeProbe,
  NoCompiledProgram,
  ProgramMembershipMismatch,
  ReadyRegrouping,
  PeerPending,
  PeerUnavailable,
  PendingEmbedding,
  ProgramPreparationRejected,
};

inline const char *compiled_decode_probe_miss_name(
    CompiledDecodeProbeMissReason reason) noexcept {
  switch (reason) {
  case CompiledDecodeProbeMissReason::None:
    return "none";
  case CompiledDecodeProbeMissReason::MissingRequest:
    return "scheduler request is absent";
  case CompiledDecodeProbeMissReason::NotDecode:
    return "scheduler unit is not decode";
  case CompiledDecodeProbeMissReason::NotFirstLayer:
    return "scheduler unit is not at layer zero";
  case CompiledDecodeProbeMissReason::MissingToken:
    return "decode token is not ready";
  case CompiledDecodeProbeMissReason::MissingPagedState:
    return "paged KV state is absent";
  case CompiledDecodeProbeMissReason::ResultPresent:
    return "request already has a result";
  case CompiledDecodeProbeMissReason::HostSampling:
    return "generation needs host sampling";
  case CompiledDecodeProbeMissReason::LogitObserver:
    return "full-logit observer requires ordinary execution";
  case CompiledDecodeProbeMissReason::TeacherForcing:
    return "teacher forcing requires ordinary execution";
  case CompiledDecodeProbeMissReason::Cancelled:
    return "request is cancelled";
  case CompiledDecodeProbeMissReason::PlacementDisallowed:
    return "GPU KV placement policy disallows this token";
  case CompiledDecodeProbeMissReason::RequestBusy:
    return "request has unfinished planning or execution";
  case CompiledDecodeProbeMissReason::GpuKvHorizonGrowth:
    return "GPU KV horizon requires growth";
  case CompiledDecodeProbeMissReason::OrdinaryPlanningBeforeProbe:
    return "ordinary planning claimed the scheduler start before direct probe";
  case CompiledDecodeProbeMissReason::NoCompiledProgram:
    return "no compiled whole-token program exists";
  case CompiledDecodeProbeMissReason::ProgramMembershipMismatch:
    return "compiled program has no matching request membership";
  case CompiledDecodeProbeMissReason::ReadyRegrouping:
    return "ready decode set requires a different physical cohort";
  case CompiledDecodeProbeMissReason::PeerPending:
    return "compiled cohort peer is still producing its next start";
  case CompiledDecodeProbeMissReason::PeerUnavailable:
    return "compiled cohort peer cannot supply its next start";
  case CompiledDecodeProbeMissReason::PendingEmbedding:
    return "another embedding still owns the GPU predecessor";
  case CompiledDecodeProbeMissReason::ProgramPreparationRejected:
    return "matching program rejected final preparation";
  }
  return "unknown compiled decode miss";
}

struct CompiledDecodeMemberProbe {
  std::optional<CompiledDecodeMember> member;
  CompiledDecodeProbeMissReason reason = CompiledDecodeProbeMissReason::None;
};

// Validate the actual scheduler claim before extracting its request-scale
// input. The full claim remains request-owned for scheduler completion.
inline CompiledDecodeStep
compiled_decode_step(const ServingUnitStart &unit) {
  if (unit.job_kind != ServingJobKind::DecodeStep || unit.token_count != 1 ||
      unit.logical_token_begin < 0 || unit.logical_token_begin == INT_MAX ||
      unit.required_kv_tokens != unit.logical_token_begin + 1 ||
      unit.unit_identity.request_id.raw_id() != unit.request.value ||
      unit.unit_identity.unit_index != 0)
    throw std::logic_error("invalid compiled decode scheduler step");
  return {unit.unit_identity.request_id, unit.request_epoch,
          unit.logical_token_begin};
}

// Keep immutable program membership independent of callback completion order.
// Caller policy supplies current request eligibility and whether a missing
// peer's external phase can publish its next start. Neither a paused/terminal
// peer nor unrelated work is a reason to hold scheduler starts indefinitely.
// Storage is caller-owned and preallocated; unsuccessful probes leave the
// staged frontier unchanged, including its order.
template <class Frontier, class MakeMember, class CanAwaitPeer, class Claim,
          class OnMiss>
CompiledDecodeCohortSelection select_compiled_decode_cohort(
    CompiledDecodeProgramProvider &backend, std::vector<Frontier> &staged,
    std::vector<CompiledDecodeMember> &members, MakeMember &&make_member,
    CanAwaitPeer &&can_await_peer, Claim &&claim, OnMiss &&on_miss,
    std::size_t ready_member_budget = 0) {
  members.clear();
  // A positive budget selects ready-only regrouping. Inspect only starts
  // whose caller-owned dependencies have actually settled. Cache membership
  // cannot reserve absent peers or suppress a larger ready physical cohort.
  std::size_t ready_target = 0;
  if (ready_member_budget)
    for (const auto &unit : staged) {
      if (ready_target == ready_member_budget)
        break;
      if (make_member(unit, true).member)
        ++ready_target;
    }
  bool waiting = false;
  bool ordinary = false;
  for (const auto &seed : staged) {
    auto candidate = make_member(seed, false);
    if (!candidate.member) {
      on_miss(seed, candidate.reason, 0, 0);
      ordinary = true;
      continue;
    }
    const auto program = backend.direct_compiled_decode_cohort_membership(
        std::span(&*candidate.member, 1));
    if (!program) {
      on_miss(seed, backend.has_compiled_decode_program()
                        ? CompiledDecodeProbeMissReason::ProgramMembershipMismatch
                        : CompiledDecodeProbeMissReason::NoCompiledProgram,
              0, 0);
      ordinary = true;
      continue;
    }
    if (ready_target > program->size ||
        (ready_member_budget && program->size > ready_member_budget)) {
      on_miss(seed, CompiledDecodeProbeMissReason::ReadyRegrouping,
              program->size, ready_target);
      ordinary = true;
      continue;
    }
    std::array<std::size_t, 32> selected{};
    std::array<bool, 32> ready{};
    std::size_t count = 0;
    // Match by request generation, not by callback order. Final backend
    // preparation validates reservations and canonicalizes physical row order.
    for (std::size_t index = 0; index < staged.size(); ++index) {
      const auto &unit = staged[index];
      auto current = make_member(unit, true);
      if (!current.member)
        continue;
      for (std::size_t peer = 0; peer < program->size; ++peer) {
        const auto &identity = program->requests[peer];
        if (current.member->unit.request.value != identity.id.raw_id() ||
            current.member->unit.request_epoch != identity.epoch || ready[peer])
          continue;
        members.push_back(std::move(*current.member));
        selected[count++] = index;
        ready[peer] = true;
        break;
      }
    }
    if (count != program->size) {
      bool pending = !ready_member_budget;
      if (pending)
        for (std::size_t peer = 0; peer < program->size; ++peer)
          if (!ready[peer] && !can_await_peer(program->requests[peer]))
            pending = false;
      waiting = waiting || pending;
      ordinary = ordinary || !pending;
      on_miss(seed,
              ready_member_budget
                  ? CompiledDecodeProbeMissReason::ReadyRegrouping
              : pending ? CompiledDecodeProbeMissReason::PeerPending
                        : CompiledDecodeProbeMissReason::PeerUnavailable,
              program->size, count);
      members.clear();
      // A ready independent program must not queue behind this callback.
      continue;
    }
    bool pending_embedding = false;
    if (!backend.prepare_direct_compiled_decode_cohort(members,
                                                       &pending_embedding)) {
      on_miss(seed,
              pending_embedding
                  ? CompiledDecodeProbeMissReason::PendingEmbedding
                  : CompiledDecodeProbeMissReason::ProgramPreparationRejected,
              program->size, count);
      waiting = waiting || pending_embedding;
      ordinary = ordinary || !pending_embedding;
      members.clear();
      continue;
    }
    // Only the service can consume its frontier authority. The callback runs
    // after complete admission, before selected starts leave this frontier.
    for (std::size_t index = 0; index < count; ++index)
      claim(staged[selected[index]]);
    // Erase only after exact admission, in reverse frontier order; unrelated
    // starts retain their original order for the next program or ordinary work.
    for (std::size_t index = count; index != 0; --index)
      staged.erase(staged.begin() + selected[index - 1]);
    return CompiledDecodeCohortSelection::Ready;
  }
  // Preserve ordinary peer progress when a mixed frontier also needs semantic
  // planning. A wait is justified only when every staged start can advance
  // through already outstanding external work; it never supplies that work.
  return waiting && !ordinary ? CompiledDecodeCohortSelection::Wait
                              : CompiledDecodeCohortSelection::Ordinary;
}

} // namespace vulformer
