#include "core/source_location.hpp"
#include "execution/vulkan_provider/single_gpu_gemm_selector.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace vulformer {
namespace {

[[noreturn]] void selector_invariant_fault(
    const vulformer::SourceLocation location =
        vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("single-GPU GEMM selector", location);
}

// Accepts every activation representation implemented by the common Vulkan
// graph while leaving packed weights and Float32 bias under their own keys.
bool is_activation_dtype(PhysicalGemmDType dtype) noexcept {
  return dtype == PhysicalGemmDType::Float32 ||
         dtype == PhysicalGemmDType::Float16 ||
         dtype == PhysicalGemmDType::BFloat16;
}

bool is_eligible_vulkan_gemm(const PhysicalGemmReadyCandidate &candidate) {
  const auto &key = candidate.compatibility();
  const bool float32 =
      key.kernel_family == PhysicalGemmKernelFamily::VulkanFloat32 &&
      key.weight_dtype == PhysicalGemmDType::Float32 &&
      key.weight_format == PhysicalGemmWeightFormat::Float32;
  const bool bf16 =
      key.kernel_family == PhysicalGemmKernelFamily::VulkanBf16 &&
      key.weight_dtype == PhysicalGemmDType::PackedBytes &&
      key.weight_format == PhysicalGemmWeightFormat::RetainedBf16;
  if (candidate.useful_members() == 0 || candidate.useful_packed_rows() == 0 ||
      key.domain != ServingExecutionDomain::Device || !key.place.is_gpu() ||
      !key.place.is_local_only() || key.backend != GemmBackendKind::Vulkan ||
      (!float32 && !bf16) || key.kernel_revision != 1 ||
      !is_activation_dtype(key.input_dtype) ||
      !is_activation_dtype(key.output_dtype) ||
      !key.vulkan_capability || !key.vulkan_resources)
    return false;
  try {
    validate_vulkan_operation_resources(*key.vulkan_capability,
                                        *key.vulkan_resources);
  } catch (const std::invalid_argument &) {
    return false;
  }
  return true;
}

bool is_eligible_vulkan_gemm(const PhysicalGemmCompatibilityKey &key,
                             const Place &exact_device) {
  const bool float32 =
      key.kernel_family == PhysicalGemmKernelFamily::VulkanFloat32 &&
      key.weight_dtype == PhysicalGemmDType::Float32 &&
      key.weight_format == PhysicalGemmWeightFormat::Float32;
  const bool bf16 =
      key.kernel_family == PhysicalGemmKernelFamily::VulkanBf16 &&
      key.weight_dtype == PhysicalGemmDType::PackedBytes &&
      key.weight_format == PhysicalGemmWeightFormat::RetainedBf16;
  if (key.domain != ServingExecutionDomain::Device ||
      key.place != exact_device || !key.place.is_gpu() ||
      !key.place.is_local_only() || key.backend != GemmBackendKind::Vulkan ||
      (!float32 && !bf16) || key.kernel_revision != 1 ||
      !is_activation_dtype(key.input_dtype) ||
      !is_activation_dtype(key.output_dtype) ||
      !key.vulkan_capability || !key.vulkan_resources)
    return false;
  try {
    validate_vulkan_operation_resources(*key.vulkan_capability,
                                        *key.vulkan_resources);
  } catch (const std::invalid_argument &) {
    return false;
  }
  return true;
}

bool normal_precedes(const PhysicalGemmReadyCandidate &left,
                     const PhysicalGemmReadyCandidate &right) {
  if (left.useful_packed_rows() != right.useful_packed_rows())
    return left.useful_packed_rows() > right.useful_packed_rows();
  if (left.useful_members() != right.useful_members())
    return left.useful_members() > right.useful_members();
  if (left.oldest_ready_sequence() != right.oldest_ready_sequence())
    return left.oldest_ready_sequence() < right.oldest_ready_sequence();
  return left.compatibility() < right.compatibility();
}

} // namespace

SingleGpuGemmSelector::SingleGpuGemmSelector(PhysicalGemmReadyBuckets &buckets,
                                             SingleGpuGemmSelectorConfig config)
    : buckets_(buckets), config_(std::move(config)),
      waits_(config_.maximum_tracked_buckets),
      in_flight_(config_.maximum_in_flight_rounds) {
  config_.exact_device.validate();
  if (!config_.exact_device.is_gpu() || !config_.exact_device.is_local_only() ||
      config_.limits.max_members == 0 || config_.limits.max_packed_rows == 0 ||
      config_.maximum_tracked_buckets == 0 || config_.maximum_bypasses == 0 ||
      config_.maximum_in_flight_rounds == 0 ||
      (config_.published_request_slots && !config_.rounds_per_request_slot))
    throw std::invalid_argument("invalid single-GPU GEMM selector config");
}

std::size_t
SingleGpuGemmSelector::wait_slot(const PhysicalGemmCompatibilityKey &key) {
  for (std::size_t i = 0; i < waits_.size(); ++i)
    if (waits_[i].key && *waits_[i].key == key)
      return i;
  for (std::size_t i = 0; i < waits_.size(); ++i)
    if (!waits_[i].key) {
      waits_[i].key = key;
      return i;
    }
  throw std::length_error(
      "single-GPU selector tracked-bucket capacity exceeded");
}

std::size_t SingleGpuGemmSelector::bypass_count(
    const PhysicalGemmCompatibilityKey &key) const {
  for (const auto &wait : waits_)
    if (wait.key && *wait.key == key)
      return wait.bypasses;
  return 0;
}

void SingleGpuGemmSelector::remember_selection(
    const std::vector<PhysicalGemmReadyCandidate> &candidates,
    std::size_t selected, std::size_t members, std::size_t packed_rows) {
  if (selected >= candidates.size() || members == 0 || packed_rows == 0 ||
      in_flight_rounds_ >= config_.maximum_in_flight_rounds)
    throw std::logic_error("invalid single-GPU GEMM selection state");
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const auto &key = candidates[i].compatibility();
    if (i == selected) {
      auto &wait = waits_[wait_slot(key)];
      wait.bypasses = 0;
      const auto free =
          std::find_if(in_flight_.begin(), in_flight_.end(),
                       [](const auto &round) { return round.sequence == 0; });
      if (free == in_flight_.end())
        throw std::logic_error("single-GPU GEMM in-flight capacity exceeded");
      free->wait_slot = wait_slot(key);
      free->sequence = next_in_flight_sequence_++;
      if (free->sequence == 0 || next_in_flight_sequence_ == 0)
        selector_invariant_fault();
      free->in_flight_members = members;
      free->in_flight_packed_rows = packed_rows;
    } else {
      auto &wait = waits_[wait_slot(key)];
      if (wait.bypasses == std::numeric_limits<std::size_t>::max())
        selector_invariant_fault();
      ++wait.bypasses;
    }
  }
  ++in_flight_rounds_;
  snapshot_.round_in_flight = true;
  snapshot_.in_flight_rounds = in_flight_rounds_;
  snapshot_.maximum_in_flight_rounds =
      std::max(snapshot_.maximum_in_flight_rounds, in_flight_rounds_);
}

void SingleGpuGemmSelector::reserve_published_round_capacity() {
  // Claim and completion retain the selector's existing serial owner.
  // Only the backend's slot count crosses from the coordinator. Grow the
  // host inventory here so no coordinator mutates live selector records.
  if (!config_.published_request_slots)
    return;
  const auto requested = checked::try_multiply(
      config_.published_request_slots->load(std::memory_order_acquire),
      config_.rounds_per_request_slot);
  if (!requested)
    throw std::overflow_error("single-GPU selector round capacity overflows");
  if (requested.value() <= config_.maximum_in_flight_rounds)
    return;
  in_flight_.resize(requested.value());
  config_.maximum_in_flight_rounds = requested.value();
}

std::optional<PhysicalGemmClaim> SingleGpuGemmSelector::claim_next() {
  reserve_published_round_capacity();
  if (in_flight_rounds_ >= config_.maximum_in_flight_rounds)
    throw std::logic_error("single-GPU GEMM round is already in flight");
  for (;;) {
    const auto next_attempt =
        checked::try_add(snapshot_.snapshot_attempts, std::uint64_t{1});
    if (!next_attempt)
      selector_invariant_fault();
    snapshot_.snapshot_attempts = next_attempt.value();
    auto candidates =
        buckets_.device_candidates(config_.exact_device, config_.limits);
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                    [](const auto &candidate) {
                                      return !is_eligible_vulkan_gemm(
                                          candidate);
                                    }),
                     candidates.end());
    if (candidates.empty())
      return std::nullopt;
    if (candidates.size() > config_.maximum_tracked_buckets)
      throw std::length_error("single-GPU selector snapshot capacity exceeded");

    // Establish every bounded starvation record before taking authority from
    // a ready bucket.  No capacity failure may occur after claim_exact().
    for (const auto &candidate : candidates)
      (void)wait_slot(candidate.compatibility());
    std::size_t selected = 0;
    bool selected_starved =
        bypass_count(candidates[0].compatibility()) >= config_.maximum_bypasses;
    for (std::size_t i = 1; i < candidates.size(); ++i) {
      const bool starved = bypass_count(candidates[i].compatibility()) >=
                           config_.maximum_bypasses;
      if ((starved && !selected_starved) ||
          (starved == selected_starved &&
           ((starved && candidates[i].oldest_ready_sequence() <
                            candidates[selected].oldest_ready_sequence()) ||
            (!starved &&
             normal_precedes(candidates[i], candidates[selected]))))) {
        selected = i;
        selected_starved = starved;
      }
    }
    auto claim = buckets_.claim_exact(candidates[selected]);
    if (!claim) {
      if (snapshot_.revision_races == std::numeric_limits<std::uint64_t>::max())
        selector_invariant_fault();
      ++snapshot_.revision_races;
      continue;
    }
    remember_selection(candidates, selected, claim->members().size(),
                       claim->total_packed_rows());
    return claim;
  }
}

PhysicalGemmClaim
SingleGpuGemmSelector::accept_prepared(PhysicalGemmClaim claim) {
  reserve_published_round_capacity();
  if (in_flight_rounds_ >= config_.maximum_in_flight_rounds || !claim ||
      !is_eligible_vulkan_gemm(claim.compatibility(), config_.exact_device) ||
      claim.members().empty() ||
      claim.members().size() > config_.limits.max_members ||
      claim.total_packed_rows() > config_.limits.max_packed_rows)
    throw std::invalid_argument("invalid prepared single-GPU GEMM selection");
  auto &wait = waits_[wait_slot(claim.compatibility())];
  wait.bypasses = 0;
  const auto free =
      std::find_if(in_flight_.begin(), in_flight_.end(),
                   [](const auto &round) { return round.sequence == 0; });
  if (free == in_flight_.end())
    throw std::invalid_argument("single-GPU GEMM in-flight capacity exceeded");
  free->wait_slot = wait_slot(claim.compatibility());
  free->sequence = next_in_flight_sequence_++;
  if (free->sequence == 0 || next_in_flight_sequence_ == 0)
    selector_invariant_fault();
  free->in_flight_members = claim.members().size();
  free->in_flight_packed_rows = claim.total_packed_rows();
  ++in_flight_rounds_;
  snapshot_.round_in_flight = true;
  snapshot_.in_flight_rounds = in_flight_rounds_;
  snapshot_.maximum_in_flight_rounds =
      std::max(snapshot_.maximum_in_flight_rounds, in_flight_rounds_);
  return claim;
}

void SingleGpuGemmSelector::accept_completion() noexcept {
  InFlightRound *completed = nullptr;
  for (auto &round : in_flight_)
    if (round.sequence != 0 &&
        (!completed || round.sequence < completed->sequence))
      completed = &round;
  if (!completed || completed->wait_slot >= waits_.size() ||
      !waits_[completed->wait_slot].key || in_flight_rounds_ == 0 ||
      completed->in_flight_members == 0 ||
      completed->in_flight_packed_rows == 0)
    selector_invariant_fault();
  record_execution_diagnostic_batch(
      {ExecutionDiagnosticBatchKind::SingleGpuGemm,
       waits_[completed->wait_slot].key->prepared_semantic_identity,
       completed->in_flight_members, completed->in_flight_packed_rows,
       config_.limits.max_members, config_.limits.max_packed_rows});
  completed->sequence = 0;
  completed->in_flight_members = 0;
  completed->in_flight_packed_rows = 0;
  --in_flight_rounds_;
  snapshot_.round_in_flight = in_flight_rounds_ != 0;
  snapshot_.in_flight_rounds = in_flight_rounds_;
  if (snapshot_.completed_rounds == std::numeric_limits<std::uint64_t>::max())
    selector_invariant_fault();
  ++snapshot_.completed_rounds;
}

void SingleGpuGemmSelector::discard_for_shutdown() noexcept {
  for (auto &round : in_flight_) {
    round.sequence = 0;
    round.in_flight_members = 0;
    round.in_flight_packed_rows = 0;
  }
  in_flight_rounds_ = 0;
  snapshot_.round_in_flight = false;
  snapshot_.in_flight_rounds = 0;
}

SingleGpuGemmSelectorSnapshot SingleGpuGemmSelector::snapshot() const noexcept {
  return snapshot_;
}

} // namespace vulformer
