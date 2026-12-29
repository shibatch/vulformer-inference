#include "execution/cpu_provider/cpu_prepared_gemm_runnables.hpp"
#include "core/process_fatal.hpp"
#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_block32_int16.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace vulformer {
namespace {

std::size_t checked_multiply(std::size_t a, std::size_t b) {
  const auto result = checked::try_multiply(a, b);
  if (!result)
    throw std::overflow_error("prepared GEMM size overflows");
  return result.value();
}

bool overlaps(const void *a, std::size_t a_bytes, const void *b,
              std::size_t b_bytes) {
  const auto a_range = bytes::try_address_range(a, a_bytes);
  const auto b_range = bytes::try_address_range(b, b_bytes);
  if (!a_range || !b_range)
    throw std::overflow_error("prepared GEMM address range overflows");
  return bytes::ranges_overlap(a_range.value(), b_range.value());
}

} // namespace

namespace detail {

class PreparedCpuGemmNExecution {
public:
  PreparedGemm gemm;
  const float *input = nullptr;
  float *output = nullptr;
  std::size_t rows = 0;
  std::size_t columns = 0;
  std::vector<CpuGemmNJob> jobs;
  std::shared_ptr<const float> input_lifetime;
  std::shared_ptr<float> output_lifetime;
  std::shared_ptr<const float> weight_lifetime;
  std::shared_ptr<const float> bias_lifetime;

  std::shared_ptr<CpuBlock32Int16Workspace> converted_workspace;
  std::span<const CpuBlock32Int16> converted_input;

  void convert_input() {
    if (!converted_workspace)
      return;
    const auto k = static_cast<std::size_t>(gemm.input_dim());
    converted_input = converted_workspace->convert(
        {input, checked_multiply(rows, k)}, rows, k, k);
  }

  void execute(std::size_t index) const {
    const auto &job = jobs.at(index);
    gemm.execute_n_range({output, input, rows, columns, job.n_begin, job.n_end,
                          converted_input});
  }
};

} // namespace detail

CpuPreparedGemmPublication::CpuPreparedGemmPublication(
    CpuExecutionGroupInstance instance,
    std::shared_ptr<const detail::PreparedCpuGemmNExecution> execution) noexcept
    : group_instance_(std::move(instance)), execution_(std::move(execution)) {}

void CpuPreparedGemmPublication::publish_and_acknowledge(
    CpuAsyncExecutionRuntime &runtime,
    const CpuCompletionRecord &completion) noexcept {
  if (consumed_)
    ::vulformer::process_fatal_invariant("cpu prepared gemm runnables invariant");
  if (!execution_)
    ::vulformer::process_fatal_invariant("cpu prepared gemm runnables invariant");
  CpuProviderSettlement::claim(runtime, completion, group_instance_)
      .acknowledge();
  consumed_ = true;
  execution_.reset();
  group_instance_ = {};
}

void CpuPreparedGemmPublication::publish_and_acknowledge(
    CpuExecutionProducer &producer,
    const CpuCompletionRecord &completion) noexcept {
  class Noop final : public CpuPreparedGemmCommitAction {
  public:
    void commit() noexcept override {}
  } noop;
  publish_scatter_and_acknowledge(producer, completion, noop);
}

void CpuPreparedGemmPublication::publish_scatter_and_acknowledge(
    CpuExecutionProducer &producer, const CpuCompletionRecord &completion,
    CpuPreparedGemmCommitAction &action) noexcept {
  if (consumed_)
    ::vulformer::process_fatal_invariant("cpu prepared gemm runnables invariant");
  if (!execution_)
    ::vulformer::process_fatal_invariant("cpu prepared gemm runnables invariant");
  CpuProviderSettlement::claim(producer, completion, group_instance_)
      .publish_and_acknowledge([&] { action.commit(); });
  consumed_ = true;
  execution_.reset();
  group_instance_ = {};
}

void CpuPreparedGemmPublication::publish_scatter_acknowledge_and_complete(
    CpuExecutionProducer &producer, const CpuCompletionRecord &completion,
    CpuPreparedGemmCommitAction &action,
    PhysicalGemmClaim &physical_claim) noexcept {
  if (consumed_ || !execution_)
    ::vulformer::process_fatal_invariant("cpu prepared gemm runnables invariant");
  CpuProviderSettlement::claim(producer, completion, group_instance_)
      .publish_acknowledge_and_retire([&] { action.commit(); },
                                      [&] { physical_claim.complete(); });
  consumed_ = true;
  execution_.reset();
  group_instance_ = {};
}

CpuPreparedGemmRunnableSubmission CpuPreparedGemmRunnableSubmission::prepare(
    const CpuPreparedGemmRunnableSpec &spec) {
  return prepare_planned(spec, plan_jobs(spec));
}

std::vector<CpuGemmNJob> CpuPreparedGemmRunnableSubmission::plan_jobs(
    const CpuPreparedGemmRunnableSpec &spec) {
  if (spec.identity.value == 0 || !spec.prepared_gemm)
    throw std::invalid_argument("prepared GEMM identity/backend is invalid");
  if (spec.prepared_gemm.backend_kind() != GemmBackendKind::Cpu ||
      !spec.prepared_gemm.place().is_cpu() ||
      !spec.prepared_gemm.place().is_local_only())
    throw std::invalid_argument(
        "M17 GEMM supports only local CPU prepared backends");
  if (!spec.input || !spec.output || spec.row_count == 0 ||
      spec.target_job_width == 0 || spec.max_job_count == 0)
    throw std::invalid_argument(
        "prepared GEMM bindings and bounds must be positive");
  if (spec.input_lifetime.get() != spec.input ||
      spec.output_lifetime.get() != spec.output)
    throw std::invalid_argument(
        "prepared GEMM storage lacks exact lifetime ownership");
  if (spec.prepared_gemm.input_dim() <= 0 ||
      spec.prepared_gemm.output_dim() <= 0)
    throw std::invalid_argument("prepared GEMM dimensions must be positive");
  const auto k = static_cast<std::size_t>(spec.prepared_gemm.input_dim());
  const auto n = static_cast<std::size_t>(spec.prepared_gemm.output_dim());
  const auto input_elements = checked_multiply(spec.row_count, k);
  const auto output_elements = checked_multiply(spec.row_count, n);
  if (spec.input_elements != input_elements ||
      spec.output_elements != output_elements)
    throw std::invalid_argument("prepared GEMM storage capacity is not exact");
  const auto input_bytes = checked_multiply(input_elements, sizeof(float));
  const auto output_bytes = checked_multiply(output_elements, sizeof(float));
  auto weight_bytes = spec.prepared_gemm.borrowed_weight_size_bytes();
  if (spec.prepared_gemm.borrowed_weight_data() && weight_bytes == 0)
    weight_bytes = checked_multiply(checked_multiply(k, n), sizeof(float));
  const auto bias_bytes = checked_multiply(n, sizeof(float));
  if (reinterpret_cast<std::uintptr_t>(spec.input) % alignof(float) != 0 ||
      reinterpret_cast<std::uintptr_t>(spec.output) % alignof(float) != 0)
    throw std::invalid_argument("prepared GEMM bindings are misaligned");
  if (overlaps(spec.input, input_bytes, spec.output, output_bytes))
    throw std::invalid_argument("prepared GEMM bindings overlap");
  const auto *weight = spec.prepared_gemm.borrowed_weight_data();
  const auto *bias = spec.prepared_gemm.borrowed_bias_data();
  if (weight && (!weight_bytes || spec.weight_lifetime.get() != weight))
    throw std::invalid_argument(
        "prepared GEMM weight lacks exact lifetime ownership");
  if (bias && spec.bias_lifetime.get() != bias)
    throw std::invalid_argument(
        "prepared GEMM bias lacks exact lifetime ownership");
  if ((weight && overlaps(weight, weight_bytes, spec.output, output_bytes)) ||
      (bias && overlaps(bias, bias_bytes, spec.output, output_bytes)))
    throw std::invalid_argument(
        "prepared GEMM output aliases borrowed parameters");

  std::size_t alignment = 1;
  for (const auto &constraint : spec.constraints) {
    if (constraint.alignment == 0)
      throw std::invalid_argument("prepared GEMM split alignment is zero");
    const auto divisor = std::gcd(alignment, constraint.alignment);
    const auto factor = constraint.alignment / divisor;
    alignment = checked_multiply(alignment, factor);
  }
  std::size_t width = std::min(spec.target_job_width, n);
  if (width < n) {
    width -= width % alignment;
    if (width == 0)
      throw std::invalid_argument("prepared GEMM split policy is impossible");
  }

  const auto job_count = std::size_t{1} + (n - 1) / width;
  if (job_count == 0 || job_count > spec.max_job_count)
    throw std::invalid_argument("prepared GEMM job count exceeds its bound");
  std::vector<CpuGemmNJob> jobs;
  jobs.reserve(job_count);
  for (std::size_t begin = 0; begin < n; begin += width) {
    const auto end = std::min(n, begin + width);
    jobs.push_back({jobs.size(), begin, end, spec.row_count, k, n});
  }
  return jobs;
}

CpuPreparedGemmRunnableSubmission
CpuPreparedGemmRunnableSubmission::prepare_planned(
    const CpuPreparedGemmRunnableSpec &spec, std::vector<CpuGemmNJob> jobs,
    bool retain_execution_for_row_binding) {
  auto execution = std::make_shared<detail::PreparedCpuGemmNExecution>();
  execution->gemm = spec.prepared_gemm;
  execution->input = spec.input;
  execution->output = spec.output;
  execution->rows = spec.row_count;
  execution->columns =
      static_cast<std::size_t>(spec.prepared_gemm.output_dim());
  execution->jobs = std::move(jobs);
  execution->input_lifetime = spec.input_lifetime;
  execution->output_lifetime = spec.output_lifetime;
  execution->weight_lifetime = spec.weight_lifetime;
  execution->bias_lifetime = spec.bias_lifetime;
  if (spec.prepared_gemm.uses_cpu_block32_int16_input()) {
    const auto k = static_cast<std::size_t>(spec.prepared_gemm.input_dim());
    execution->converted_workspace = spec.converted_input_workspace;
    if (!execution->converted_workspace)
      execution->converted_workspace =
          std::make_shared<CpuBlock32Int16Workspace>(
              CpuBlock32Int16Plan(spec.row_count, k));
    const auto &plan = execution->converted_workspace->plan();
    if (plan.rows() < spec.row_count || plan.columns() < k)
      throw std::invalid_argument(
          "prepared GEMM converted workspace is too small");
    if (!retain_execution_for_row_binding)
      execution->convert_input();
  }
  CpuExecutionGroupPreparation preparation;
  preparation.identity = spec.identity;
  preparation.ready_capacity = execution->jobs.size();
  preparation.joins = {{execution->jobs.size(), std::nullopt}};
  preparation.runnables.reserve(execution->jobs.size());
  for (std::size_t index = 0; index < execution->jobs.size(); ++index) {
    preparation.runnables.push_back({0, index, true, [execution, index] {
                                       execution->execute(index);
                                       return;
                                     }});
  }
  auto group = CpuExecutionGroup::prepare(std::move(preparation));
  auto publication = CpuPreparedGemmPublication(group.instance(), execution);
  auto retained_execution =
      retain_execution_for_row_binding ? execution : nullptr;
  return {std::move(group), std::move(publication), execution->jobs,
          std::move(retained_execution)};
}

CpuPreparedGemmRunnableSubmission::CpuPreparedGemmRunnableSubmission(
    CpuExecutionGroup group, CpuPreparedGemmPublication publication,
    std::vector<CpuGemmNJob> jobs,
    std::shared_ptr<detail::PreparedCpuGemmNExecution> execution) noexcept
    : group_(std::move(group)), publication_(std::move(publication)),
      jobs_(std::move(jobs)), execution_(std::move(execution)) {}

CpuExecutionGroup &CpuPreparedGemmRunnableSubmission::group() noexcept {
  return group_;
}

CpuPreparedGemmPublication
CpuPreparedGemmRunnableSubmission::take_publication() noexcept {
  return std::move(publication_);
}

std::span<const CpuGemmNJob>
CpuPreparedGemmRunnableSubmission::jobs() const noexcept {
  return jobs_;
}

void CpuPreparedGemmRunnableSubmission::bind_prepared_storage(
    std::size_t rows, std::shared_ptr<float> input,
    std::shared_ptr<float> output,
    std::shared_ptr<CpuBlock32Int16Workspace> converted) noexcept {
  if (!execution_ || rows == 0 || rows > execution_->rows || !input || !output)
    ::vulformer::process_fatal_invariant("cpu prepared gemm runnables invariant");
  execution_->input = input.get();
  execution_->output = output.get();
  execution_->input_lifetime = std::move(input);
  execution_->output_lifetime = std::move(output);
  execution_->rows = rows;
  if (execution_->gemm.uses_cpu_block32_int16_input()) {
    if (!converted)
      ::vulformer::process_fatal_invariant("cpu prepared gemm runnables invariant");
    execution_->converted_workspace = std::move(converted);
  }
  execution_->convert_input();
  for (auto &job : execution_->jobs)
    job.row_count = rows;
  for (auto &job : jobs_)
    job.row_count = rows;
  execution_.reset();
}

} // namespace vulformer
