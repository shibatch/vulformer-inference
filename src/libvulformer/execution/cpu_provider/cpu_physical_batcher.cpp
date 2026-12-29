#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_block32_int16.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"

#include <array>
#include <atomic>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace vulformer {
namespace {
std::size_t checked_mul(std::size_t left, std::size_t right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error("CPU physical batcher workspace overflow");
  return result.value();
}

std::shared_ptr<float> allocate_floats(std::size_t count) {
  auto array = std::shared_ptr<float[]>(new float[count]);
  return {array, array.get()};
}

void record_n_partition(CpuPhysicalBatcherSnapshot &snapshot, std::size_t n,
                        std::span<const CpuGemmNJob> jobs) noexcept {
  snapshot.last_n = n;
  snapshot.last_n_job_count = jobs.size();
  snapshot.last_n_first_begin = jobs.empty() ? 0 : jobs.front().n_begin;
  snapshot.last_n_last_end = jobs.empty() ? 0 : jobs.back().n_end;
  snapshot.last_n_total_width = 0;
  std::size_t expected = 0;
  bool contiguous = !jobs.empty();
  for (const auto &job : jobs) {
    if (job.n_begin != expected || job.n_begin >= job.n_end || job.n_end > n ||
        job.n_end - job.n_begin > n - snapshot.last_n_total_width) {
      contiguous = false;
      break;
    }
    snapshot.last_n_total_width += job.n_end - job.n_begin;
    expected = job.n_end;
  }
  snapshot.last_n_ranges_contiguous_and_nonoverlapping =
      contiguous && expected == n && snapshot.last_n_total_width == n;
}

// Retains one Float32 staging range and its typed destination until commit.
struct ActivationScatterCopy {
  std::span<const float> source;
  std::byte *destination = nullptr;
  std::size_t elements = 0;
  PhysicalGemmDType dtype = PhysicalGemmDType::Float32;
  float scale = 1.0f;
};

// Expands one physical activation element for Float32 batch arithmetic.
float load_physical_activation(const std::byte *source,
                               PhysicalGemmDType dtype,
                               std::size_t index) noexcept {
  switch (dtype) {
  case PhysicalGemmDType::Float32:
    return reinterpret_cast<const float *>(source)[index];
  case PhysicalGemmDType::Float16:
    return cpu_float16_to_float32(
        reinterpret_cast<const std::uint16_t *>(source)[index]);
  case PhysicalGemmDType::BFloat16:
    return cpu_bfloat16_to_float32(
        reinterpret_cast<const std::uint16_t *>(source)[index]);
  case PhysicalGemmDType::PackedBytes:
    break;
  }
  ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
}

// Narrows one Float32 batch result into its physical activation destination.
void store_physical_activation(std::byte *destination,
                               PhysicalGemmDType dtype, std::size_t index,
                               float value) noexcept {
  switch (dtype) {
  case PhysicalGemmDType::Float32:
    reinterpret_cast<float *>(destination)[index] = value;
    return;
  case PhysicalGemmDType::Float16:
    reinterpret_cast<std::uint16_t *>(destination)[index] =
        cpu_float32_to_float16_saturated_rne(value);
    return;
  case PhysicalGemmDType::BFloat16:
    reinterpret_cast<std::uint16_t *>(destination)[index] =
        cpu_float32_to_bfloat16_rne(value);
    return;
  case PhysicalGemmDType::PackedBytes:
    break;
  }
  ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
}

// Expands one complete physical input range into bounded Float32 staging.
void gather_physical_activation(const PhysicalStorageRange &source,
                                PhysicalGemmDType dtype,
                                std::span<float> destination) noexcept {
  if (dtype == PhysicalGemmDType::Float32) {
    std::memcpy(destination.data(), source.host_data, destination.size_bytes());
    return;
  }
  for (std::size_t index = 0; index < destination.size(); ++index)
    destination[index] = load_physical_activation(source.host_data, dtype,
                                                  index);
}

class ScatterCommit final : public CpuPreparedGemmCommitAction {
public:
  explicit ScatterCommit(
      const std::vector<ActivationScatterCopy> &copies)
      : copies_(copies) {}
  void commit() noexcept override {
    for (const auto &copy : copies_) {
      if (copy.dtype == PhysicalGemmDType::Float32 && copy.scale == 1.0f) {
        std::memcpy(copy.destination, copy.source.data(),
                    copy.source.size_bytes());
        continue;
      }
      for (std::size_t index = 0; index < copy.elements; ++index)
        store_physical_activation(copy.destination, copy.dtype, index,
                                  copy.source[index] * copy.scale);
    }
  }

private:
  const std::vector<ActivationScatterCopy> &copies_;
};
} // namespace

std::size_t CpuPhysicalBatcherConfig::retained_input_elements() const {
  return checked_mul(max_packed_rows, max_k);
}

std::size_t CpuPhysicalBatcherConfig::retained_output_elements() const {
  return checked_mul(max_packed_rows, max_n);
}

std::size_t CpuPhysicalBatcherConfig::converted_input_bytes() const {
  return block32_int16_input
             ? CpuBlock32Int16Plan(max_packed_rows, max_k).bytes()
             : 0;
}

std::size_t CpuPhysicalBatcherConfig::workspace_float_elements() const {
  const auto total =
      checked::try_add(retained_input_elements(), retained_output_elements());
  if (!total)
    throw std::overflow_error("CPU physical batcher workspace overflow");
  const auto with_converted =
      checked::try_add(total.value(), converted_input_bytes() / sizeof(float));
  if (!with_converted)
    throw std::overflow_error(
        "CPU physical batcher converted workspace overflow");
  return with_converted.value();
}

void CpuPhysicalBatcherSnapshotAccumulator::update(
    const CpuPhysicalBatcherSnapshot &snapshot) noexcept {
  const auto accumulate = [](std::uint64_t current, std::uint64_t previous,
                             std::uint64_t total) noexcept {
    return current < previous ? total + current : total + (current - previous);
  };
  accumulated_.logical_gemms_prepared = accumulate(
      snapshot.logical_gemms_prepared, previous_.logical_gemms_prepared,
      accumulated_.logical_gemms_prepared);
  accumulated_.admitted_groups =
      accumulate(snapshot.admitted_groups, previous_.admitted_groups,
                 accumulated_.admitted_groups);
  accumulated_.successful_rounds =
      accumulate(snapshot.successful_rounds, previous_.successful_rounds,
                 accumulated_.successful_rounds);
  accumulated_.has_prepared_round = snapshot.has_prepared_round;
  accumulated_.has_admitted_round = snapshot.has_admitted_round;
  accumulated_.retained_input_elements = snapshot.retained_input_elements;
  accumulated_.retained_output_elements = snapshot.retained_output_elements;
  accumulated_.retained_converted_input_bytes =
      snapshot.retained_converted_input_bytes;
  accumulated_.last_n = snapshot.last_n;
  accumulated_.last_n_job_count = snapshot.last_n_job_count;
  accumulated_.last_n_first_begin = snapshot.last_n_first_begin;
  accumulated_.last_n_last_end = snapshot.last_n_last_end;
  accumulated_.last_n_total_width = snapshot.last_n_total_width;
  accumulated_.last_n_ranges_contiguous_and_nonoverlapping =
      snapshot.last_n_ranges_contiguous_and_nonoverlapping;
  previous_ = snapshot;
}

struct CpuPhysicalBatcher::Pending {
  PhysicalGemmClaim claim;
  std::vector<ActivationScatterCopy> scatter;
  CpuPreparedGemmRunnableSubmission submission;
  CpuPreparedGemmPublication publication;
  bool admitted = false;

  Pending(PhysicalGemmClaim claim,
          std::vector<ActivationScatterCopy> scatter,
          CpuPreparedGemmRunnableSubmission submission,
          CpuPreparedGemmPublication publication)
      : claim(std::move(claim)), scatter(std::move(scatter)),
        submission(std::move(submission)), publication(std::move(publication)) {
  }
};

class CpuPhysicalBatcherRoundPreparation::Impl {
public:
  PhysicalGemmCompatibilityKey compatibility;
  std::size_t maximum_rows = 0;
  std::unique_ptr<CpuPhysicalBatcher::Pending> pending;
};

CpuPhysicalBatcherRoundPreparation::CpuPhysicalBatcherRoundPreparation() =
    default;
CpuPhysicalBatcherRoundPreparation::CpuPhysicalBatcherRoundPreparation(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
CpuPhysicalBatcherRoundPreparation::CpuPhysicalBatcherRoundPreparation(
    CpuPhysicalBatcherRoundPreparation &&) noexcept = default;
CpuPhysicalBatcherRoundPreparation &
CpuPhysicalBatcherRoundPreparation::operator=(
    CpuPhysicalBatcherRoundPreparation &&) noexcept = default;
CpuPhysicalBatcherRoundPreparation::~CpuPhysicalBatcherRoundPreparation() =
    default;
CpuPhysicalBatcherRoundPreparation::operator bool() const noexcept {
  return impl_ && impl_->pending && impl_->maximum_rows != 0;
}

CpuPhysicalBatcher::CpuPhysicalBatcher(CpuPhysicalBatcherConfig config)
    : config_(config) {
  initialize();
}

CpuPhysicalBatcher::CpuPhysicalBatcher(
    CpuPhysicalBatcherConfig config, CpuExecutionProducer producer,
    CpuPhysicalBatcherSnapshotObserver observer)
    : config_(config), owned_producer_(std::move(producer)),
      producer_(&owned_producer_), observer_(observer) {
  initialize();
}

CpuPhysicalBatcher::CpuPhysicalBatcher(
    CpuPhysicalBatcherConfig config, CpuExecutionProducer &producer,
    BorrowCpuPhysicalBatcherProducer,
    CpuPhysicalBatcherSnapshotObserver observer)
    : config_(config), producer_(&producer), observer_(observer) {
  initialize();
}

void CpuPhysicalBatcher::initialize() {
  if ((producer_ && !*producer_) || config_.max_members == 0 ||
      config_.max_packed_rows == 0 || config_.max_k == 0 ||
      config_.max_n == 0 || config_.max_n_jobs == 0)
    throw std::invalid_argument("invalid CPU physical batcher configuration");
  snapshot_.retained_input_elements = config_.retained_input_elements();
  snapshot_.retained_output_elements = config_.retained_output_elements();
  packed_input_owner_ = allocate_floats(snapshot_.retained_input_elements);
  packed_output_owner_ = allocate_floats(snapshot_.retained_output_elements);
  if (config_.block32_int16_input) {
    converted_input_workspace_ = std::make_shared<CpuBlock32Int16Workspace>(
        CpuBlock32Int16Plan(config_.max_packed_rows, config_.max_k));
    snapshot_.retained_converted_input_bytes =
        converted_input_workspace_->plan().bytes();
  }
  publish_snapshot(snapshot_);
}

void CpuPhysicalBatcher::publish_snapshot(
    CpuPhysicalBatcherSnapshot snapshot) const noexcept {
  if (observer_)
    observer_.publish(observer_.context, snapshot);
}

CpuPhysicalBatcher::~CpuPhysicalBatcher() {
  if (pending_)
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  pending_.reset();
  release_cpu_provider(owned_producer_);
}

void CpuPhysicalBatcher::bind_borrowed_producer(
    CpuExecutionProducer &producer) noexcept {
  if (producer_ || !producer || pending_)
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  producer_ = &producer;
}

CpuExecutionProducer *CpuPhysicalBatcher::execution_producer() noexcept {
  return producer_;
}

CpuPhysicalBatcherRoundPreparation CpuPhysicalBatcher::prepare_round(
    const PhysicalGemmCompatibilityKey &compatibility,
    const std::shared_ptr<const PhysicalGemmBackendBinding> &backend_binding) {
  compatibility.validate();
  if (!producer_ || !*producer_)
    throw std::runtime_error("CPU physical batcher has no producer");
  if (compatibility.domain != ServingExecutionDomain::Cpu ||
      compatibility.backend != GemmBackendKind::Cpu ||
      !compatibility.place.is_cpu() ||
      compatibility.weight.kind != PhysicalStorageKind::Host ||
      (compatibility.auxiliary_weight &&
       compatibility.auxiliary_weight->kind != PhysicalStorageKind::Host) ||
      (compatibility.bias &&
       compatibility.bias->kind != PhysicalStorageKind::Host))
    throw std::invalid_argument(
        "CPU physical batcher preparation requires CPU host storage");
  auto cpu_binding =
      std::dynamic_pointer_cast<const CpuPhysicalGemmBinding>(backend_binding);
  if (!cpu_binding ||
      backend_binding->semantic_identity() !=
          compatibility.prepared_semantic_identity ||
      compatibility.k > config_.max_k || compatibility.n > config_.max_n ||
      compatibility.max_n_jobs > config_.max_n_jobs ||
      cpu_binding->prepared_gemm().uses_cpu_block32_int16_input() !=
          compatibility.cpu_block32_int16_input)
    throw std::invalid_argument(
        "invalid CPU physical batcher round preparation");
  const auto input_elements =
      checked_mul(config_.max_packed_rows, compatibility.k);
  const auto output_elements =
      checked_mul(config_.max_packed_rows, compatibility.n);
  const std::array constraint{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel,
                              compatibility.n_split_alignment}};
  CpuPreparedGemmRunnableSpec spec;
  static std::atomic_uint64_t next_group{1};
  spec.identity = {next_group.fetch_add(1)};
  spec.prepared_gemm = cpu_binding->prepared_gemm();
  if (spec.prepared_gemm.uses_cpu_block32_int16_input() &&
      !converted_input_workspace_)
    throw std::invalid_argument(
        "CPU physical batcher lacks selected converted input");
  spec.converted_input_workspace = converted_input_workspace_;
  spec.input = packed_input_owner_.get();
  spec.input_elements = input_elements;
  spec.output = packed_output_owner_.get();
  spec.output_elements = output_elements;
  spec.row_count = config_.max_packed_rows;
  spec.target_job_width = compatibility.target_n_job_width;
  spec.max_job_count = compatibility.max_n_jobs;
  spec.constraints = constraint;
  spec.input_lifetime = packed_input_owner_;
  spec.output_lifetime = packed_output_owner_;
  spec.weight_lifetime = std::shared_ptr<const float>(
      compatibility.weight.owner,
      reinterpret_cast<const float *>(compatibility.weight.host_data));
  if (compatibility.bias)
    spec.bias_lifetime = std::shared_ptr<const float>(
        compatibility.bias->owner,
        reinterpret_cast<const float *>(compatibility.bias->host_data));
  auto jobs = CpuPreparedGemmRunnableSubmission::plan_jobs(spec);
  {
    std::lock_guard snapshot_lock(snapshot_mutex_);
    record_n_partition(snapshot_, compatibility.n, jobs);
  }
  const auto runtime = producer_->snapshot();
  if (jobs.size() > runtime.external_capacity ||
      runtime.max_admitted_groups == 0 || runtime.completion_capacity == 0)
    throw std::runtime_error(
        "CPU physical batcher round exceeds runtime capacity");
  auto submission = CpuPreparedGemmRunnableSubmission::prepare_planned(
      spec, std::move(jobs), true);
  auto publication = submission.take_publication();
  std::vector<ActivationScatterCopy> scatter;
  scatter.reserve(config_.max_members);
  auto impl = std::make_unique<CpuPhysicalBatcherRoundPreparation::Impl>();
  impl->compatibility = compatibility;
  impl->maximum_rows = config_.max_packed_rows;
  impl->pending =
      std::make_unique<Pending>(PhysicalGemmClaim{}, std::move(scatter),
                                std::move(submission), std::move(publication));
  return CpuPhysicalBatcherRoundPreparation(std::move(impl));
}

void CpuPhysicalBatcher::prepare(PhysicalGemmClaim claim) noexcept {
  if (pending_)
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  if (!claim)
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  if (claim.members().size() > config_.max_members ||
      claim.total_packed_rows() > config_.max_packed_rows ||
      claim.compatibility().k > config_.max_k ||
      claim.compatibility().n > config_.max_n ||
      claim.compatibility().max_n_jobs > config_.max_n_jobs)
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  {
    if (claim.compatibility().domain != ServingExecutionDomain::Cpu ||
        claim.compatibility().backend != GemmBackendKind::Cpu ||
        !claim.compatibility().place.is_cpu() ||
        claim.compatibility().weight.kind != PhysicalStorageKind::Host ||
        (claim.compatibility().auxiliary_weight &&
         claim.compatibility().auxiliary_weight->kind !=
             PhysicalStorageKind::Host) ||
        (claim.compatibility().bias &&
         claim.compatibility().bias->kind != PhysicalStorageKind::Host))
      ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
    const auto input_elements =
        checked_mul(claim.total_packed_rows(), claim.compatibility().k);
    const auto output_elements =
        checked_mul(claim.total_packed_rows(), claim.compatibility().n);
    std::vector<ActivationScatterCopy> scatter;
    scatter.reserve(claim.members().size());
    std::size_t expected_begin = 0;
    std::shared_ptr<const CpuPhysicalGemmBinding> cpu_binding;
    for (const auto &member : claim.members()) {
      member.operation.validate();
      if (member.operation.compatibility != claim.compatibility() ||
          member.operation.input.kind != PhysicalStorageKind::Host ||
          member.operation.output.kind != PhysicalStorageKind::Host ||
          member.packed_row_begin != expected_begin ||
          member.packed_row_end - member.packed_row_begin !=
              member.operation.rows)
        ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
      auto member_binding =
          std::dynamic_pointer_cast<const CpuPhysicalGemmBinding>(
              member.operation.backend_binding);
      if (!member_binding)
        ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
      cpu_binding = std::move(member_binding);
      const auto &prepared = cpu_binding->prepared_gemm();
      if (prepared.uses_cpu_block32_int16_input() !=
              claim.compatibility().cpu_block32_int16_input ||
          prepared.input_dim() <= 0 || prepared.output_dim() <= 0 ||
          static_cast<std::size_t>(prepared.input_dim()) !=
              claim.compatibility().k ||
          static_cast<std::size_t>(prepared.output_dim()) !=
              claim.compatibility().n ||
          prepared.borrowed_weight_data() !=
              reinterpret_cast<const float *>(
                  claim.compatibility().weight.host_data) ||
          prepared.borrowed_bias_data() !=
              (claim.compatibility().bias
                   ? reinterpret_cast<const float *>(
                         claim.compatibility().bias->host_data)
                   : nullptr))
        ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
      for (const auto &peer : claim.members()) {
        if (&peer == &member)
          continue;
        if (physical_storage_ranges_overlap(member.operation.output,
                                            peer.operation.output) ||
            physical_storage_ranges_overlap(member.operation.output,
                                            peer.operation.input))
          ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
      }
      if (physical_storage_ranges_overlap(member.operation.output,
                                          member.operation.input) ||
          physical_storage_ranges_overlap(member.operation.output,
                                          claim.compatibility().weight) ||
          (claim.compatibility().auxiliary_weight &&
           physical_storage_ranges_overlap(
               member.operation.output,
               *claim.compatibility().auxiliary_weight)) ||
          (claim.compatibility().bias &&
           physical_storage_ranges_overlap(member.operation.output,
                                           *claim.compatibility().bias)))
        ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
      const auto output_count =
          checked_mul(member.operation.rows, claim.compatibility().n);
      scatter.push_back(
          {{packed_output_owner_.get() +
                member.packed_row_begin * claim.compatibility().n,
            output_count},
           member.operation.output.host_data, output_count,
           claim.compatibility().output_dtype,
           claim.compatibility().output_scale});
      expected_begin = member.packed_row_end;
    }
    if (expected_begin != claim.total_packed_rows())
      ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
    const std::array constraint{
        CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel,
                                claim.compatibility().n_split_alignment}};
    CpuPreparedGemmRunnableSpec spec;
    spec.identity = {1};
    spec.prepared_gemm = cpu_binding->prepared_gemm();
    if (spec.prepared_gemm.uses_cpu_block32_int16_input() &&
        !converted_input_workspace_)
      ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
    spec.converted_input_workspace = converted_input_workspace_;
    spec.input = packed_input_owner_.get();
    spec.input_elements = input_elements;
    spec.output = packed_output_owner_.get();
    spec.output_elements = output_elements;
    spec.row_count = claim.total_packed_rows();
    spec.target_job_width = claim.compatibility().target_n_job_width;
    spec.max_job_count = claim.compatibility().max_n_jobs;
    spec.constraints = constraint;
    spec.input_lifetime = packed_input_owner_;
    spec.output_lifetime = packed_output_owner_;
    spec.weight_lifetime = std::shared_ptr<const float>(
        claim.compatibility().weight.owner,
        reinterpret_cast<const float *>(
            claim.compatibility().weight.host_data));
    if (claim.compatibility().bias)
      spec.bias_lifetime = std::shared_ptr<const float>(
          claim.compatibility().bias->owner,
          reinterpret_cast<const float *>(
              claim.compatibility().bias->host_data));
    auto jobs = CpuPreparedGemmRunnableSubmission::plan_jobs(spec);
    {
      std::lock_guard snapshot_lock(snapshot_mutex_);
      record_n_partition(snapshot_, claim.compatibility().n, jobs);
    }
    const auto runtime = producer_->snapshot();
    if (jobs.size() > runtime.external_capacity ||
        runtime.max_admitted_groups == 0 || runtime.completion_capacity == 0)
      ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
    for (const auto &member : claim.members()) {
      const auto input_count =
          checked_mul(member.operation.rows, claim.compatibility().k);
      gather_physical_activation(
          member.operation.input, claim.compatibility().input_dtype,
          {packed_input_owner_.get() +
               member.packed_row_begin * claim.compatibility().k,
           input_count});
    }
    static std::atomic_uint64_t next_group{1};
    spec.identity = {next_group.fetch_add(1)};
    auto submission = CpuPreparedGemmRunnableSubmission::prepare_planned(
        spec, std::move(jobs));
    auto publication = submission.take_publication();
    pending_ = std::make_unique<Pending>(std::move(claim), std::move(scatter),
                                         std::move(submission),
                                         std::move(publication));
    CpuPhysicalBatcherSnapshot snapshot;
    {
      std::lock_guard snapshot_lock(snapshot_mutex_);
      snapshot_.has_prepared_round = true;
      ++snapshot_.logical_gemms_prepared;
      snapshot = snapshot_;
    }
    publish_snapshot(snapshot);
  }
}

void CpuPhysicalBatcher::prepare_prepared(
    PhysicalGemmClaim claim,
    CpuPhysicalBatcherRoundPreparation preparation) noexcept {
  if (pending_ || !claim || !preparation ||
      claim.compatibility() != preparation.impl_->compatibility ||
      claim.members().size() > config_.max_members ||
      claim.total_packed_rows() > config_.max_packed_rows ||
      claim.total_packed_rows() > preparation.impl_->maximum_rows ||
      claim.compatibility().k > config_.max_k ||
      claim.compatibility().n > config_.max_n ||
      claim.compatibility().max_n_jobs > config_.max_n_jobs)
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  auto &prepared_pending = *preparation.impl_->pending;
  if (prepared_pending.claim || !prepared_pending.scatter.empty() ||
      prepared_pending.admitted)
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  std::size_t expected_begin = 0;
  for (const auto &member : claim.members()) {
    member.operation.validate();
    if (member.operation.compatibility != claim.compatibility() ||
        member.operation.input.kind != PhysicalStorageKind::Host ||
        member.operation.output.kind != PhysicalStorageKind::Host ||
        member.packed_row_begin != expected_begin ||
        member.packed_row_end - member.packed_row_begin !=
            member.operation.rows)
      ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
    auto member_binding =
        std::dynamic_pointer_cast<const CpuPhysicalGemmBinding>(
            member.operation.backend_binding);
    if (!member_binding)
      ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
    const auto &prepared = member_binding->prepared_gemm();
    if (prepared.uses_cpu_block32_int16_input() !=
            claim.compatibility().cpu_block32_int16_input ||
        prepared.input_dim() <= 0 || prepared.output_dim() <= 0 ||
        static_cast<std::size_t>(prepared.input_dim()) !=
            claim.compatibility().k ||
        static_cast<std::size_t>(prepared.output_dim()) !=
            claim.compatibility().n ||
        prepared.borrowed_weight_data() !=
            reinterpret_cast<const float *>(
                claim.compatibility().weight.host_data) ||
        prepared.borrowed_bias_data() !=
            (claim.compatibility().bias
                 ? reinterpret_cast<const float *>(
                       claim.compatibility().bias->host_data)
                 : nullptr))
      ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
    for (const auto &peer : claim.members()) {
      if (&peer == &member)
        continue;
      if (physical_storage_ranges_overlap(member.operation.output,
                                          peer.operation.output) ||
          physical_storage_ranges_overlap(member.operation.output,
                                          peer.operation.input))
        ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
    }
    if (physical_storage_ranges_overlap(member.operation.output,
                                        member.operation.input) ||
        physical_storage_ranges_overlap(member.operation.output,
                                        claim.compatibility().weight) ||
        (claim.compatibility().auxiliary_weight &&
         physical_storage_ranges_overlap(
             member.operation.output,
             *claim.compatibility().auxiliary_weight)) ||
        (claim.compatibility().bias &&
         physical_storage_ranges_overlap(member.operation.output,
                                         *claim.compatibility().bias)))
      ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
    const auto output_count =
        checked_mul(member.operation.rows, claim.compatibility().n);
    prepared_pending.scatter.push_back(
        {{packed_output_owner_.get() +
              member.packed_row_begin * claim.compatibility().n,
          output_count},
         member.operation.output.host_data, output_count,
         claim.compatibility().output_dtype,
         claim.compatibility().output_scale});
    const auto input_count =
        checked_mul(member.operation.rows, claim.compatibility().k);
    gather_physical_activation(
        member.operation.input, claim.compatibility().input_dtype,
        {packed_input_owner_.get() +
             member.packed_row_begin * claim.compatibility().k,
         input_count});
    expected_begin = member.packed_row_end;
  }
  if (expected_begin != claim.total_packed_rows())
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  prepared_pending.submission.bind_prepared_storage(
      claim.total_packed_rows(), packed_input_owner_, packed_output_owner_,
      converted_input_workspace_);
  prepared_pending.claim = std::move(claim);
  pending_ = std::move(preparation.impl_->pending);
  CpuPhysicalBatcherSnapshot snapshot;
  {
    std::lock_guard snapshot_lock(snapshot_mutex_);
    snapshot_.has_prepared_round = true;
    ++snapshot_.logical_gemms_prepared;
    snapshot = snapshot_;
  }
  publish_snapshot(snapshot);
}

CpuPhysicalBatcherAdmissionStatus CpuPhysicalBatcher::try_admit() noexcept {
  if (!pending_)
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  if (pending_->admitted)
    return CpuPhysicalBatcherAdmissionStatus::Admitted;
  return resolve_admission(producer_->try_admit(pending_->submission.group()));
}

CpuPhysicalBatcherAdmissionStatus CpuPhysicalBatcher::wait_admit() noexcept {
  if (!pending_)
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  if (pending_->admitted)
    return CpuPhysicalBatcherAdmissionStatus::Admitted;
  return resolve_admission(producer_->admit(pending_->submission.group()));
}

CpuPhysicalBatcherAdmissionStatus
CpuPhysicalBatcher::resolve_admission(CpuAdmissionStatus status) noexcept {
  switch (status) {
  case CpuAdmissionStatus::Admitted:
    pending_->admitted = true;
    {
      CpuPhysicalBatcherSnapshot snapshot;
      {
        std::lock_guard snapshot_lock(snapshot_mutex_);
        snapshot_.has_admitted_round = true;
        ++snapshot_.admitted_groups;
        snapshot = snapshot_;
      }
      publish_snapshot(snapshot);
    }
    return CpuPhysicalBatcherAdmissionStatus::Admitted;
  case CpuAdmissionStatus::Backpressured:
    return CpuPhysicalBatcherAdmissionStatus::Backpressured;
  case CpuAdmissionStatus::CapacityExceeded:
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  case CpuAdmissionStatus::Stopped:
    pending_->claim.discard_for_shutdown();
    pending_.reset();
    {
      CpuPhysicalBatcherSnapshot snapshot;
      {
        std::lock_guard snapshot_lock(snapshot_mutex_);
        snapshot_.has_prepared_round = false;
        snapshot = snapshot_;
      }
      publish_snapshot(snapshot);
    }
    return CpuPhysicalBatcherAdmissionStatus::Stopped;
  case CpuAdmissionStatus::DuplicateIdentity:
  case CpuAdmissionStatus::InvalidGroup:
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  }
  ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
}

void CpuPhysicalBatcher::wait_settle() noexcept {
  if (!pending_ || !pending_->admitted)
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  CpuCompletionRecord completion;
  const auto take = wait_take_cpu_provider_completion(*producer_, completion);
  if (take != CpuCompletionTakeStatus::Taken)
    ::vulformer::process_fatal_invariant("cpu physical batcher invariant");
  ScatterCommit scatter(pending_->scatter);
  pending_->publication.publish_scatter_acknowledge_and_complete(
      *producer_, completion, scatter, pending_->claim);
  pending_.reset();
  CpuPhysicalBatcherSnapshot snapshot;
  {
    std::lock_guard snapshot_lock(snapshot_mutex_);
    snapshot_.has_prepared_round = false;
    snapshot_.has_admitted_round = false;
    ++snapshot_.successful_rounds;
    snapshot = snapshot_;
  }
  publish_snapshot(snapshot);
}

CpuPhysicalBatcherSnapshot CpuPhysicalBatcher::snapshot() const noexcept {
  std::lock_guard snapshot_lock(snapshot_mutex_);
  return snapshot_;
}
void CpuPhysicalBatcher::release_producer() noexcept {
  release_cpu_provider(owned_producer_);
}

} // namespace vulformer
