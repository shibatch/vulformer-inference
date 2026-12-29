#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_physical_execution.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_paged_attention.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_packed_physical_gemm.hpp"
#include "execution/cpu_provider/cpu_paged_cached_attention_runnables.hpp"
#include "execution/cpu_provider/cpu_prepared_gemm_runnables.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <utility>

namespace vulformer {

void Gemma4DensePhysicalObservation::bind(
    Gemma4DensePhysicalObservationAssociation association) noexcept {
  if (association_ != Gemma4DensePhysicalObservationAssociation{} ||
      association == Gemma4DensePhysicalObservationAssociation{})
    ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
  association_ = association;
  bound_scalars_ = *this;
}

bool Gemma4DensePhysicalObservation::validates(
    Gemma4DensePhysicalObservationAssociation association) const noexcept {
  return association != Gemma4DensePhysicalObservationAssociation{} &&
         association_ == association &&
         bound_scalars_ ==
             static_cast<const Gemma4DensePhysicalObservationScalars &>(*this);
}

class Gemma4PhysicalIdentityRegistry {
public:
  std::uint64_t storage(const std::shared_ptr<TensorStorage> &storage) {
    const auto [entry, inserted] =
        storage_identities_.try_emplace(storage, next_identity_);
    if (inserted)
      ++next_identity_;
    return entry->second;
  }

  std::uint64_t
  prepared(std::uint64_t execution_unit, PhysicalGemmSemantic semantic,
           ServingJobKind job_kind, const ModelExecutionTensorBinding &weight,
           const std::optional<ModelExecutionTensorBinding> &bias,
           std::size_t k, std::size_t n, std::size_t split_alignment,
           std::size_t target_n_job_width, std::size_t max_n_jobs) {
    const auto weight_storage = storage(weight.tensor().storage());
    const auto bias_storage =
        bias ? storage(bias->tensor().storage()) : std::uint64_t{0};
    const auto key =
        std::tuple{execution_unit,
                   semantic,
                   job_kind,
                   weight_storage,
                   weight.tensor().offset_bytes(),
                   weight.tensor().desc().byte_size,
                   bias_storage,
                   bias ? bias->tensor().offset_bytes() : std::size_t{0},
                   bias ? bias->tensor().desc().byte_size : std::size_t{0},
                   k,
                   n,
                   split_alignment,
                   target_n_job_width,
                   max_n_jobs};
    const auto [entry, inserted] =
        prepared_identities_.try_emplace(key, next_identity_);
    if (inserted)
      ++next_identity_;
    return entry->second;
  }

  std::uint64_t prepared(std::uint64_t execution_unit,
                         PhysicalGemmSemantic semantic, ServingJobKind job_kind,
                         const TransformerWeightParameter &weight,
                         const std::optional<ModelExecutionTensorBinding> &bias,
                         std::size_t split_alignment,
                         std::size_t target_n_job_width,
                         std::size_t max_n_jobs) {
    if (const auto *binding = weight.float32_binding_if())
      return prepared(execution_unit, semantic, job_kind, *binding, bias,
                      weight.logical_k(), weight.logical_n(), split_alignment,
                      target_n_job_width, max_n_jobs);
    if (weight.is_bf16()) {
      const auto &bf16 = weight.bf16_binding();
      const auto weight_storage = static_cast<std::uint64_t>(
          reinterpret_cast<std::uintptr_t>(bf16.owner().get()));
      const auto bias_storage =
          bias ? storage(bias->tensor().storage()) : std::uint64_t{0};
      const auto key =
          std::tuple{execution_unit,
                     semantic,
                     job_kind,
                     weight_storage,
                     std::size_t{0},
                     bf16.payload_bytes(),
                     bias_storage,
                     bias ? bias->tensor().offset_bytes() : std::size_t{0},
                     bias ? bias->tensor().desc().byte_size : std::size_t{0},
                     weight.logical_k(),
                     weight.logical_n(),
                     split_alignment,
                     target_n_job_width,
                     max_n_jobs};
      const auto [entry, inserted] =
          prepared_identities_.try_emplace(key, next_identity_);
      if (inserted)
        ++next_identity_;
      return entry->second;
    }
    const auto &packed = weight.packed_binding();
    const auto weight_storage = static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(packed.storage_identity()));
    const auto bias_storage =
        bias ? storage(bias->tensor().storage()) : std::uint64_t{0};
    const auto key =
        std::tuple{execution_unit,
                   semantic,
                   job_kind,
                   weight_storage,
                   packed.storage_offset(),
                   packed.payload_bytes(),
                   bias_storage,
                   bias ? bias->tensor().offset_bytes() : std::size_t{0},
                   bias ? bias->tensor().desc().byte_size : std::size_t{0},
                   weight.logical_k(),
                   weight.logical_n(),
                   split_alignment,
                   target_n_job_width,
                   max_n_jobs};
    const auto [entry, inserted] =
        prepared_identities_.try_emplace(key, next_identity_);
    if (inserted)
      ++next_identity_;
    return entry->second;
  }

private:
  using PreparedKey =
      std::tuple<std::uint64_t, PhysicalGemmSemantic, ServingJobKind,
                 std::uint64_t, std::size_t, std::size_t, std::uint64_t,
                 std::size_t, std::size_t, std::size_t, std::size_t,
                 std::size_t, std::size_t, std::size_t>;
  std::map<std::shared_ptr<TensorStorage>, std::uint64_t,
           std::owner_less<std::shared_ptr<TensorStorage>>>
      storage_identities_;
  std::map<PreparedKey, std::uint64_t> prepared_identities_;
  std::uint64_t next_identity_ = 1;
};

std::size_t gemma4_m17_gemm_target_width(std::size_t output_width,
                                         std::size_t ready_capacity,
                                         std::size_t split_alignment) {
  if (!output_width || !ready_capacity || !split_alignment)
    throw std::invalid_argument("invalid M17 Gemma 4 GEMM capacity plan");
  const auto capacity_numerator =
      checked::try_add(output_width, ready_capacity - 1);
  if (!capacity_numerator)
    throw std::runtime_error("M17 Gemma 4 GEMM capacity width overflow");
  const auto capacity_width = capacity_numerator.value() / ready_capacity;
  const auto minimum_width = std::max<std::size_t>(64, capacity_width);
  const auto aligned_numerator =
      checked::try_add(minimum_width, split_alignment - 1);
  if (!aligned_numerator)
    throw std::runtime_error("M17 Gemma 4 GEMM target width overflow");
  const auto result = checked::try_multiply(
      aligned_numerator.value() / split_alignment, split_alignment);
  if (!result)
    throw std::runtime_error("M17 Gemma 4 GEMM target width overflow");
  return result.value();
}

namespace {
struct M17GemmTestHook {
  std::mutex *mutex;
  std::condition_variable *condition;
  bool *hold;
  bool *waiting;
};
thread_local M17GemmTestHook *m17_gemm_test_hook = nullptr;

class M17GemmTestHookScope {
public:
  explicit M17GemmTestHookScope(M17GemmTestHook &hook) noexcept
      : previous_(m17_gemm_test_hook) {
    m17_gemm_test_hook = &hook;
  }
  ~M17GemmTestHookScope() { m17_gemm_test_hook = previous_; }

private:
  M17GemmTestHook *previous_;
};

const float *tensor_read(const ModelExecutionTensorBinding &binding) noexcept {
  const auto &storage = std::as_const(*binding.tensor().storage());
  return reinterpret_cast<const float *>(storage.host_ptr() +
                                         binding.tensor().offset_bytes());
}

// Returns writable Float32 storage for an already validated Float32 binding.
float *tensor_write(const ModelExecutionTensorBinding &binding) noexcept {
  return reinterpret_cast<float *>(binding.tensor().storage()->host_ptr() +
                                   binding.tensor().offset_bytes());
}

using M17BindingSet = std::vector<const ModelExecutionTensorBinding *>;

void validate_m17_packed_storage(const std::vector<M17BindingSet> &writable,
                                 const std::vector<M17BindingSet> &read_only,
                                 const std::vector<M17BindingSet> &immutable) {
  if (writable.size() < 2 || writable.size() != read_only.size() ||
      writable.size() != immutable.size())
    throw std::invalid_argument("invalid M17 packed storage preflight");
  std::vector<ModelExecutionTensorAuthoritySet> members;
  members.reserve(writable.size());
  for (std::size_t index = 0; index < writable.size(); ++index)
    members.push_back({writable[index], read_only[index], immutable[index]});
  validate_cross_member_tensor_authority(members);
}

void append_optional(M17BindingSet &bindings,
                     const std::optional<ModelExecutionTensorBinding> &value) {
  if (value)
    bindings.push_back(&*value);
}

void append_float_weight(M17BindingSet &bindings,
                         const TransformerWeightParameter &weight) {
  if (const auto *binding = weight.float32_binding_if())
    bindings.push_back(binding);
}

void validate_m17_packed_storage(std::span<const DenseFfnRequest> requests) {
  std::vector<M17BindingSet> writable, read_only, immutable;
  for (const auto &request : requests) {
    if (!request.prepared)
      throw std::runtime_error("null packed FFN state");
    const auto &p = *request.prepared;
    const auto &w = p.workspace();
    writable.push_back({&w.pre_norm, &w.gate, &w.up, &w.activated_gate,
                        &w.gated_product, &w.down, &w.post_norm, &p.output()});
    read_only.push_back({&p.input()});
    const auto &v = p.parameters();
    immutable.push_back({&v.pre_norm_weight, &v.post_norm_weight});
    append_float_weight(immutable.back(), v.gate_weight);
    append_float_weight(immutable.back(), v.up_weight);
    append_float_weight(immutable.back(), v.down_weight);
    append_optional(immutable.back(), v.gate_bias);
    append_optional(immutable.back(), v.up_bias);
    append_optional(immutable.back(), v.down_bias);
  }
  validate_m17_packed_storage(writable, read_only, immutable);
}

void validate_m17_packed_storage(std::span<const Gemma4PleRequest> requests) {
  std::vector<M17BindingSet> writable, read_only, immutable;
  for (const auto &request : requests) {
    if (!request.prepared)
      throw std::runtime_error("null packed PLE state");
    const auto &p = *request.prepared;
    const auto &w = p.workspace();
    writable.push_back({&w.gate, &w.activated_gate, &w.gated_input,
                        &w.projected, &w.post_norm, &w.residual_sum,
                        &p.output()});
    read_only.push_back({&p.hidden_input(), &p.ple_input()});
    const auto &v = p.parameters();
    immutable.push_back({&v.gate_weight, &v.projection_weight,
                         &v.post_norm_weight, &v.layer_scalar});
  }
  validate_m17_packed_storage(writable, read_only, immutable);
}

void validate_m17_packed_storage(
    std::span<const Gemma4PleConditioningRequest> requests) {
  std::vector<M17BindingSet> writable, read_only, immutable;
  for (const auto &request : requests) {
    if (!request.prepared)
      throw std::runtime_error("null packed PLE conditioning state");
    const auto &p = *request.prepared;
    const auto &w = p.workspace();
    writable.push_back({&w.token_identity_scaled, &w.context_projection_raw,
                        &w.context_projection_scaled,
                        &w.context_projection_normalized, &p.output()});
    read_only.push_back({&p.scaled_model_input()});
    immutable.push_back({&p.model_projection(), &p.projection_norm()});
    if (const auto *binding = p.token_embedding().float32_binding_if())
      immutable.back().push_back(binding);
  }
  validate_m17_packed_storage(writable, read_only, immutable);
}

void validate_m17_packed_storage(
    std::span<const Gemma4FinalizationRequest> requests) {
  std::vector<M17BindingSet> writable, read_only, immutable;
  for (const auto &request : requests) {
    if (!request.prepared)
      throw std::runtime_error("null packed finalization state");
    const auto &p = *request.prepared;
    writable.push_back({&p.final_norm_scratch(), &p.output()});
    read_only.push_back({&p.input()});
    immutable.push_back({&p.final_norm_weight()});
    append_float_weight(immutable.back(), p.tied_lm_head());
  }
  validate_m17_packed_storage(writable, read_only, immutable);
}

void validate_m17_packed_storage(
    std::span<const Gemma4PagedAttentionEnvelopeRequest> requests) {
  std::vector<M17BindingSet> writable, read_only, immutable;
  for (const auto &request : requests) {
    if (!request.prepared)
      throw std::runtime_error("null packed attention state");
    const auto &p = *request.prepared;
    const auto &w = p.workspace();
    writable.push_back(
        {&w.attention_pre_norm, &w.query_projected, &w.key_projected,
         &w.value_projected, &w.query_post_norm, &w.key_post_norm,
         &w.value_post_norm, &w.query_post_rope, &w.key_post_rope,
         &w.paged.weighted_values, &w.paged.maxima, &w.paged.denominators,
         &w.paged_context, &w.merged, &w.attention_projection,
         &w.attention_post_norm, &p.output()});
    read_only.push_back({&p.input()});
    if (w.paged.reduced_maxima)
      writable.back().push_back(&*w.paged.reduced_maxima);
    if (w.paged.reduced_denominators)
      writable.back().push_back(&*w.paged.reduced_denominators);
    const auto &v = p.parameters();
    immutable.push_back({&v.input_norm_weight, &v.attention.query_norm_weight,
                         &v.post_attention_norm_weight});
    append_float_weight(immutable.back(), v.attention.query_weight);
    if (!p.uses_resident_kv()) {
      immutable.back().push_back(&v.attention.key_norm_weight);
      append_float_weight(immutable.back(), v.attention.key_weight);
      append_float_weight(immutable.back(), v.attention.value_weight);
    }
    append_float_weight(immutable.back(), v.attention.output_weight);
    append_optional(immutable.back(), v.attention.query_bias);
    append_optional(immutable.back(), v.attention.key_bias);
    append_optional(immutable.back(), v.attention.value_bias);
    append_optional(immutable.back(), v.attention.output_bias);
  }
  validate_m17_packed_storage(writable, read_only, immutable);
}

void run_m17_stage(CpuExecutionProducer &runtime, std::uint64_t &next_identity,
                   std::function<void()> body) {
  auto submission = CpuProviderSingleRunnableSubmission::prepare(
      {next_identity++}, std::move(body));
  const auto result = execute_cpu_provider_stage(runtime, submission);
  if (cpu_planned_admission_failed(result.admission))
    throw std::runtime_error("M17 Gemma 4 stage admission failed");
  if (result.completion != CpuCompletionTakeStatus::Taken)
    ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
}

struct Gemma4PhysicalExecutionContext {
  PhysicalGemmReadyBuckets *ready = nullptr;
  CpuPhysicalBatcher *batcher = nullptr;
  Gemma4PhysicalIdentityRegistry *identities = nullptr;
  std::uint64_t model_package_identity = 0;
  PhysicalGemmSemantic semantic = PhysicalGemmSemantic::FfnProjection;
  std::span<const ServingDeviceRoundMember> members;
  std::size_t max_members = 0;
  std::size_t max_packed_rows = 0;
  std::size_t max_n_jobs = 0;
  struct Metrics {
    std::uint64_t publications = 0;
    std::uint64_t claims = 0;
    std::uint64_t multi_member_claims = 0;
    std::uint64_t deliveries = 0;
    std::uint64_t backpressure_retries = 0;
  } *metrics = nullptr;
  std::mutex *test_mutex = nullptr;
  std::condition_variable *test_condition = nullptr;
  bool *hold_before_admission = nullptr;
  bool *admission_waiting = nullptr;
  std::atomic<std::uint64_t> *test_backpressure_count = nullptr;
};

thread_local Gemma4PhysicalExecutionContext *gemma4_physical_context = nullptr;

class Gemma4PhysicalContextScope {
public:
  explicit Gemma4PhysicalContextScope(
      Gemma4PhysicalExecutionContext &context) noexcept
      : previous_(gemma4_physical_context) {
    gemma4_physical_context = &context;
  }
  ~Gemma4PhysicalContextScope() { gemma4_physical_context = previous_; }

private:
  Gemma4PhysicalExecutionContext *previous_;
};

// Binds an immutable host tensor range without requiring mutable mapped bytes.
PhysicalStorageRange
physical_read_range(const ModelExecutionTensorBinding &binding,
                    std::uint64_t identity) {
  auto storage = binding.tensor().storage();
  const auto *base = std::as_const(*storage).host_ptr();
  std::shared_ptr<void> owner(storage, const_cast<std::byte *>(base));
  return {std::move(owner),
          base ? const_cast<std::byte *>(base) + binding.tensor().offset_bytes()
               : nullptr,
          binding.tensor().offset_bytes(),
          binding.tensor().desc().byte_size,
          identity,
          PhysicalStorageKind::Host};
}

// Binds a writable host tensor range and rejects read-only storage eagerly.
PhysicalStorageRange
physical_write_range(const ModelExecutionTensorBinding &binding,
                     std::uint64_t identity) {
  auto storage = binding.tensor().storage();
  auto *base = storage->host_ptr();
  std::shared_ptr<void> owner(storage, base);
  return {std::move(owner),
          base ? base + binding.tensor().offset_bytes() : nullptr,
          binding.tensor().offset_bytes(),
          binding.tensor().desc().byte_size,
          identity,
          PhysicalStorageKind::Host};
}

std::size_t
run_shared_physical_gemm(std::span<const ModelExecutionTensorBinding> inputs,
                         const TransformerWeightParameter &weight,
                         const std::optional<ModelExecutionTensorBinding> &bias,
                         std::span<const ModelExecutionTensorBinding> outputs,
                         std::span<const CpuGemmNSplitConstraint> constraints,
                         float output_scale) {
  if (!gemma4_physical_context || !gemma4_physical_context->ready ||
      !gemma4_physical_context->batcher ||
      !gemma4_physical_context->identities ||
      !gemma4_physical_context->metrics ||
      !gemma4_physical_context->test_mutex ||
      !gemma4_physical_context->test_condition ||
      !gemma4_physical_context->test_backpressure_count || inputs.empty() ||
      inputs.size() != outputs.size() ||
      inputs.size() != gemma4_physical_context->members.size())
    throw std::invalid_argument("invalid Gemma 4 physical GEMM context");
  auto &context = *gemma4_physical_context;
  const auto k = weight.logical_k();
  const auto n = weight.logical_n();
  const auto ready_capacity = context.batcher->snapshot().has_prepared_round
                                  ? 0
                                  : context.members.size();
  if (!ready_capacity)
    throw std::runtime_error("Gemma 4 physical batcher is busy");
  std::size_t split_alignment = 1;
  for (const auto &constraint : constraints) {
    const auto divisor = std::gcd(split_alignment, constraint.alignment);
    const auto next_alignment =
        constraint.alignment
            ? checked::try_multiply(split_alignment,
                                    constraint.alignment / divisor)
            : checked::Result<std::size_t>::failure();
    if (!next_alignment)
      throw std::runtime_error("M17 Gemma 4 GEMM split alignment overflow");
    split_alignment = next_alignment.value();
  }
  const auto target_width =
      gemma4_m17_gemm_target_width(n, context.max_n_jobs, split_alignment);
  auto gemm = prepare_transformer_cpu_gemm(weight, bias);
  const auto bias_identity =
      bias ? context.identities->storage(bias->tensor().storage())
           : std::uint64_t{0};
  const auto semantic_identity = context.identities->prepared(
      context.members.front().operation.unit_identity.unit_index,
      context.semantic, context.members.front().operation.job_kind, weight,
      bias, split_alignment, target_width, context.max_n_jobs);
  PhysicalGemmCompatibilityKey key;
  key.model_package_identity = context.model_package_identity;
  key.execution_unit =
      context.members.front().operation.unit_identity.unit_index;
  key.semantic = context.semantic;
  key.k = k;
  key.n = n;
  key.input_dtype =
      physical_gemm_activation_dtype(inputs.front().tensor().desc().dtype);
  key.output_dtype =
      physical_gemm_activation_dtype(outputs.front().tensor().desc().dtype);
  if (weight.is_packed() || weight.is_bf16()) {
    bind_cpu_physical_gemm_weight(weight, key);
  } else {
    key.weight =
        physical_read_range(weight.float32_binding(),
                            context.identities->storage(
                                weight.float32_binding().tensor().storage()));
  }
  if (bias)
    key.bias = physical_read_range(*bias, bias_identity);
  key.n_split_alignment = split_alignment;
  key.target_n_job_width = target_width;
  key.max_n_jobs = context.max_n_jobs;
  key.output_scale = output_scale;
  key.prepared_semantic_identity = semantic_identity;
  std::vector<PhysicalGemmOperation> operations;
  operations.reserve(inputs.size());
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    const auto &identity = context.members[index].operation;
    const auto input_rows = inputs[index].tensor().desc().element_count / k;
    const auto output_rows = outputs[index].tensor().desc().element_count / n;
    if (!input_rows || input_rows != output_rows ||
        inputs[index].tensor().desc().element_count != input_rows * k ||
        outputs[index].tensor().desc().element_count != output_rows * n ||
        physical_gemm_activation_dtype(inputs[index].tensor().desc().dtype) !=
            key.input_dtype ||
        physical_gemm_activation_dtype(outputs[index].tensor().desc().dtype) !=
            key.output_dtype ||
        identity.unit_identity.unit_index != key.execution_unit)
      throw std::invalid_argument("incompatible Gemma 4 physical GEMM member");
    auto route = std::make_shared<ExactPhysicalGemmCompletionRoute>(identity);
    operations.push_back(PhysicalGemmOperation{
        identity.request,
        identity.job,
        identity.unit_identity,
        identity.operation,
        identity.request_epoch,
        key,
        input_rows,
        physical_read_range(
            inputs[index],
            context.identities->storage(inputs[index].tensor().storage())),
        physical_write_range(
            outputs[index],
            context.identities->storage(outputs[index].tensor().storage())),
        std::make_shared<CpuPhysicalGemmBinding>(gemm, semantic_identity),
        route,
        {},
        {}});
  }
  auto claim = context.ready->publish_batch_and_claim(
      std::move(operations), {context.max_members, context.max_packed_rows});
  context.metrics->publications += inputs.size();
  ++context.metrics->claims;
  if (claim.members().size() > 1)
    ++context.metrics->multi_member_claims;
  if (claim.members().size() != inputs.size())
    throw std::runtime_error("Gemma 4 physical GEMM exact claim failed");
  context.batcher->prepare(std::move(claim));
  {
    std::unique_lock test_lock(*context.test_mutex);
    *context.admission_waiting = true;
    context.test_condition->notify_all();
    context.test_condition->wait(
        test_lock, [&] { return !*context.hold_before_admission; });
    *context.admission_waiting = false;
    context.test_condition->notify_all();
  }
  auto admission = context.batcher->try_admit();
  if (admission == CpuPhysicalBatcherAdmissionStatus::Backpressured) {
    ++context.metrics->backpressure_retries;
    {
      std::lock_guard test_lock(*context.test_mutex);
      context.test_backpressure_count->fetch_add(1, std::memory_order_release);
      context.test_condition->notify_all();
    }
    admission = context.batcher->wait_admit();
  }
  if (admission != CpuPhysicalBatcherAdmissionStatus::Admitted)
    throw std::runtime_error("Gemma 4 physical GEMM admission stopped");
  if (m17_gemm_test_hook) {
    std::unique_lock hook_lock(*m17_gemm_test_hook->mutex);
    *m17_gemm_test_hook->waiting = true;
    m17_gemm_test_hook->condition->notify_all();
    m17_gemm_test_hook->condition->wait(
        hook_lock, [&] { return !*m17_gemm_test_hook->hold; });
    *m17_gemm_test_hook->waiting = false;
  }
  context.batcher->wait_settle();
  context.metrics->deliveries += inputs.size();
  return (n + target_width - 1) / target_width;
}

std::size_t execute_shared_gemm_member(
    CpuExecutionProducer &, std::uint64_t &,
    const ModelExecutionTensorBinding &input,
    const TransformerWeightParameter &weight,
    const std::optional<ModelExecutionTensorBinding> &bias,
    const ModelExecutionTensorBinding &authoritative,
    std::span<const CpuGemmNSplitConstraint> constraints,
    float output_scale = 1.0f) {
  const std::array inputs{input};
  const std::array outputs{authoritative};
  return run_shared_physical_gemm(inputs, weight, bias, outputs, constraints,
                                  output_scale);
}

std::size_t execute_shared_gemm_round(
    CpuExecutionProducer &, std::uint64_t &,
    std::span<const ModelExecutionTensorBinding> inputs,
    const TransformerWeightParameter &weight,
    const std::optional<ModelExecutionTensorBinding> &bias,
    std::span<const ModelExecutionTensorBinding> outputs,
    std::span<const CpuGemmNSplitConstraint> constraints,
    float output_scale = 1.0f) {
  return run_shared_physical_gemm(inputs, weight, bias, outputs, constraints,
                                  output_scale);
}

ModelOperationResultPayload execute_m17_ffn(CpuExecutionProducer &runtime,
                                            std::uint64_t &next_identity,
                                            const DenseFfnRequest &request,
                                            std::uint64_t &gemm_jobs) {
  if (!request.prepared)
    throw std::runtime_error("null M17 Gemma 4 FFN state");
  const auto prepared = request.prepared;
  const auto &config = prepared->config();
  const auto &parameters = prepared->parameters();
  const auto &workspace = prepared->workspace();
  auto pre_norm = std::make_shared<PreparedCpuFloat32RmsNorm>(
      prepared->input(), parameters.pre_norm_weight, workspace.pre_norm,
      config.epsilon(), RmsNormWeightKind::Direct);
  run_m17_stage(runtime, next_identity, [pre_norm] {
    CpuFloat32DensePrimitiveExecutor{}.execute(*pre_norm);
  });
  const std::array projection_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::HiddenChannel, 1},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::GateUpPair, 1}};
  gemm_jobs += execute_shared_gemm_member(
      runtime, next_identity, workspace.pre_norm, parameters.gate_weight,
      parameters.gate_bias, workspace.gate, projection_constraints);
  gemm_jobs += execute_shared_gemm_member(
      runtime, next_identity, workspace.pre_norm, parameters.up_weight,
      parameters.up_bias, workspace.up, projection_constraints);
  run_m17_stage(runtime, next_identity, [prepared] {
    const auto &c = prepared->config();
    const auto &w = prepared->workspace();
    const auto count = c.packed_rows() * c.intermediate_width();
    for (std::size_t index = 0; index < count; ++index) {
      const float x = load_cpu_activation(w.gate, index);
      const float activated =
          0.5f * x *
          (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
      store_cpu_activation(w.activated_gate, index, activated);
      store_cpu_activation(w.gated_product, index,
                           activated * load_cpu_activation(w.up, index));
    }
  });
  const std::array down_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::HiddenChannel, 1}};
  gemm_jobs += execute_shared_gemm_member(
      runtime, next_identity, workspace.gated_product, parameters.down_weight,
      parameters.down_bias, workspace.down, down_constraints);
  auto post_norm = std::make_shared<PreparedCpuFloat32RmsNorm>(
      ModelExecutionTensorBinding::input(workspace.down.tensor()),
      parameters.post_norm_weight, workspace.post_norm, config.epsilon(),
      RmsNormWeightKind::Direct);
  auto residual = std::make_shared<PreparedCpuFloat32ResidualAdd>(
      prepared->input(),
      ModelExecutionTensorBinding::input(workspace.post_norm.tensor()),
      prepared->output());
  run_m17_stage(runtime, next_identity, [prepared, post_norm, residual] {
    CpuFloat32DensePrimitiveExecutor executor;
    executor.execute(*post_norm);
    if (prepared->parameters().output_scalar) {
      const auto scalar = tensor_read(*prepared->parameters().output_scalar)[0];
      const auto count =
          prepared->config().packed_rows() * prepared->config().hidden_width();
      for (std::size_t index = 0; index < count; ++index)
        store_cpu_activation_scaled_sum(
            prepared->output(), index, prepared->input(), index,
            prepared->workspace().post_norm, index, scalar);
    } else
      executor.execute(*residual);
  });
  return DenseFfnResult{prepared->output().tensor()};
}

std::vector<ModelOperationResultPayload> execute_m17_ffn_batch(
    CpuExecutionProducer &runtime, std::uint64_t &next_identity,
    std::span<const DenseFfnRequest> requests, std::uint64_t &gemm_jobs) {
  std::vector<std::shared_ptr<const PreparedCpuFloat32DenseFfn>> prepared;
  std::vector<ModelExecutionTensorBinding> inputs, gate_outputs, up_outputs,
      down_inputs, down_outputs;
  prepared.reserve(requests.size());
  for (const auto &request : requests) {
    if (!request.prepared)
      throw std::runtime_error("null packed M17 Gemma 4 FFN state");
    prepared.push_back(request.prepared);
  }
  run_m17_stage(runtime, next_identity, [prepared] {
    CpuFloat32DensePrimitiveExecutor executor;
    for (const auto &item : prepared) {
      const auto &p = item->parameters();
      const auto &w = item->workspace();
      executor.execute(PreparedCpuFloat32RmsNorm(
          item->input(), p.pre_norm_weight, w.pre_norm,
          item->config().epsilon(), RmsNormWeightKind::Direct));
    }
  });
  for (const auto &item : prepared) {
    inputs.push_back(item->workspace().pre_norm);
    gate_outputs.push_back(item->workspace().gate);
    up_outputs.push_back(item->workspace().up);
  }
  const auto &first = *prepared.front();
  const std::array projection_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::HiddenChannel, 1},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::GateUpPair, 1}};
  gemm_jobs += execute_shared_gemm_round(
      runtime, next_identity, inputs, first.parameters().gate_weight,
      first.parameters().gate_bias, gate_outputs, projection_constraints);
  gemm_jobs += execute_shared_gemm_round(
      runtime, next_identity, inputs, first.parameters().up_weight,
      first.parameters().up_bias, up_outputs, projection_constraints);
  run_m17_stage(runtime, next_identity, [prepared] {
    for (const auto &item : prepared) {
      const auto count =
          item->config().packed_rows() * item->config().intermediate_width();
      for (std::size_t i = 0; i < count; ++i) {
        const float x = load_cpu_activation(item->workspace().gate, i);
        const float activated = 0.5f * x *
                                (1.0f + std::tanh(0.7978845608028654f *
                                                  (x + 0.044715f * x * x * x)));
        store_cpu_activation(item->workspace().activated_gate, i, activated);
        store_cpu_activation(item->workspace().gated_product, i,
                             activated *
                                 load_cpu_activation(item->workspace().up, i));
      }
    }
  });
  for (const auto &item : prepared) {
    down_inputs.push_back(item->workspace().gated_product);
    down_outputs.push_back(item->workspace().down);
  }
  const std::array down_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::HiddenChannel, 1}};
  gemm_jobs += execute_shared_gemm_round(
      runtime, next_identity, down_inputs, first.parameters().down_weight,
      first.parameters().down_bias, down_outputs, down_constraints);
  run_m17_stage(runtime, next_identity, [prepared] {
    CpuFloat32DensePrimitiveExecutor executor;
    for (const auto &item : prepared) {
      const auto &p = item->parameters();
      const auto &w = item->workspace();
      executor.execute(PreparedCpuFloat32RmsNorm(
          ModelExecutionTensorBinding::input(w.down.tensor()),
          p.post_norm_weight, w.post_norm, item->config().epsilon(),
          RmsNormWeightKind::Direct));
      if (p.output_scalar) {
        const auto scalar = tensor_read(*p.output_scalar)[0];
        const auto count =
            item->config().packed_rows() * item->config().hidden_width();
        for (std::size_t index = 0; index < count; ++index)
          store_cpu_activation_scaled_sum(item->output(), index, item->input(),
                                          index, w.post_norm, index, scalar);
      } else
        executor.execute(PreparedCpuFloat32ResidualAdd(
            item->input(),
            ModelExecutionTensorBinding::input(w.post_norm.tensor()),
            item->output()));
    }
  });
  std::vector<ModelOperationResultPayload> results;
  for (const auto &item : prepared)
    results.emplace_back(DenseFfnResult{item->output().tensor()});
  return results;
}

ModelOperationResultPayload
execute_m17_attention(CpuExecutionProducer &runtime,
                      std::uint64_t &next_identity,
                      const Gemma4PagedAttentionEnvelopeRequest &request,
                      std::uint64_t &tile_count, std::uint64_t &reduction_count,
                      std::uint64_t &gemm_jobs) {
  if (!request.prepared)
    throw std::runtime_error("null M17 Gemma 4 paged attention state");
  const auto prepared = request.prepared;
  const auto &config = prepared->config();
  const auto &parameters = prepared->parameters();
  const auto &workspace = prepared->workspace();
  auto input_norm = std::make_shared<PreparedCpuFloat32RmsNorm>(
      prepared->input(), parameters.input_norm_weight,
      workspace.attention_pre_norm, config.rms_norm_epsilon(),
      RmsNormWeightKind::Direct);
  run_m17_stage(runtime, next_identity, [input_norm] {
    CpuFloat32DensePrimitiveExecutor{}.execute(*input_norm);
  });
  const std::array head_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::AttentionHead,
                              config.head_dimension()},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  gemm_jobs += execute_shared_gemm_member(
      runtime, next_identity, workspace.attention_pre_norm,
      parameters.attention.query_weight, parameters.attention.query_bias,
      workspace.query_projected, head_constraints);
  if (!prepared->uses_resident_kv()) {
    gemm_jobs += execute_shared_gemm_member(
        runtime, next_identity, workspace.attention_pre_norm,
        parameters.attention.key_weight, parameters.attention.key_bias,
        workspace.key_projected, head_constraints);
    if (parameters.value_from_key_projection) {
      run_m17_stage(runtime, next_identity, [prepared] {
        const auto &c = prepared->config();
        const auto count =
            c.sequence_length() * c.kv_head_count() * c.head_dimension();
        for (std::size_t index = 0; index < count; ++index)
          store_cpu_activation(
              prepared->workspace().value_projected, index,
              load_cpu_activation(prepared->workspace().key_projected, index));
      });
    } else {
      gemm_jobs += execute_shared_gemm_member(
          runtime, next_identity, workspace.attention_pre_norm,
          parameters.attention.value_weight, parameters.attention.value_bias,
          workspace.value_projected, head_constraints);
    }
  }
  run_m17_stage(runtime, next_identity, [prepared] {
    CpuFloat32Gemma4PagedAttentionEnvelopeExecutor{}.execute_qkv_norm_and_rope(
        *prepared);
  });
  auto submission = CpuPagedCachedAttentionRunnableSubmission::prepare(
      {next_identity++}, prepared->paged_attention());
  const auto tiles = submission.tile_count();
  auto publication = submission.take_publication();
  const auto completion =
      admit_and_wait_cpu_provider(runtime, submission.group());
  if (cpu_planned_admission_failed(completion.admission))
    throw std::runtime_error("M17 Gemma 4 attention admission failed");
  require_paged_attention_completion(completion.completion);
  publication.publish_and_acknowledge(runtime, completion.record);
  tile_count += tiles;
  ++reduction_count;
  run_m17_stage(runtime, next_identity, [prepared] {
    const auto &c = prepared->config();
    const auto &w = prepared->workspace();
    const auto count =
        c.sequence_length() * c.query_head_count() * c.head_dimension();
    store_cpu_activation_range(w.merged, 0,
                               {tensor_read(w.paged_context), count});
  });
  const std::array output_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::HiddenChannel, 1},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  gemm_jobs += execute_shared_gemm_member(
      runtime, next_identity, workspace.merged,
      parameters.attention.output_weight, parameters.attention.output_bias,
      workspace.attention_projection, output_constraints);
  auto post_norm = std::make_shared<PreparedCpuFloat32RmsNorm>(
      ModelExecutionTensorBinding::input(
          workspace.attention_projection.tensor()),
      parameters.post_attention_norm_weight, workspace.attention_post_norm,
      config.rms_norm_epsilon(), RmsNormWeightKind::Direct);
  auto residual = std::make_shared<PreparedCpuFloat32ResidualAdd>(
      prepared->input(),
      ModelExecutionTensorBinding::input(
          workspace.attention_post_norm.tensor()),
      prepared->output());
  run_m17_stage(runtime, next_identity, [post_norm, residual] {
    CpuFloat32DensePrimitiveExecutor executor;
    executor.execute(*post_norm);
    executor.execute(*residual);
  });
  return Gemma4PagedAttentionEnvelopeResult{prepared->output().tensor()};
}

std::vector<ModelOperationResultPayload> execute_m17_attention_batch(
    CpuExecutionProducer &runtime, std::uint64_t &next_identity,
    std::span<const Gemma4PagedAttentionEnvelopeRequest> requests,
    std::uint64_t &tiles, std::uint64_t &reductions, std::uint64_t &gemm_jobs) {
  std::vector<
      std::shared_ptr<const PreparedCpuFloat32Gemma4PagedAttentionEnvelope>>
      p;
  std::vector<ModelExecutionTensorBinding> inputs, q, k, v, merged, projected;
  for (const auto &request : requests) {
    if (!request.prepared)
      throw std::runtime_error("null packed M17 attention state");
    p.push_back(request.prepared);
  }
  run_m17_stage(runtime, next_identity, [p] {
    CpuFloat32DensePrimitiveExecutor executor;
    for (const auto &item : p)
      executor.execute(PreparedCpuFloat32RmsNorm(
          item->input(), item->parameters().input_norm_weight,
          item->workspace().attention_pre_norm,
          item->config().rms_norm_epsilon(), RmsNormWeightKind::Direct));
  });
  for (std::size_t index = 0; index < p.size(); ++index) {
    const auto &item = p[index];
    inputs.push_back(item->workspace().attention_pre_norm);
    q.push_back(item->workspace().query_projected);
    k.push_back(item->workspace().key_projected);
    v.push_back(item->workspace().value_projected);
  }
  const auto &first = *p.front();
  const bool resident_kv = first.uses_resident_kv();
  if (std::any_of(p.begin(), p.end(), [&](const auto &item) {
        return item->uses_resident_kv() != resident_kv;
      }))
    throw std::runtime_error("mixed Gemma 4 KV ownership in one batch");
  const std::array head_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::AttentionHead,
                              first.config().head_dimension()},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  gemm_jobs += execute_shared_gemm_round(
      runtime, next_identity, inputs, first.parameters().attention.query_weight,
      first.parameters().attention.query_bias, q, head_constraints);
  if (!resident_kv) {
    gemm_jobs += execute_shared_gemm_round(
        runtime, next_identity, inputs, first.parameters().attention.key_weight,
        first.parameters().attention.key_bias, k, head_constraints);
    if (first.parameters().value_from_key_projection) {
      run_m17_stage(runtime, next_identity, [p] {
        for (const auto &item : p) {
          const auto &c = item->config();
          const auto count =
              c.sequence_length() * c.kv_head_count() * c.head_dimension();
          for (std::size_t index = 0; index < count; ++index)
            store_cpu_activation(
                item->workspace().value_projected, index,
                load_cpu_activation(item->workspace().key_projected, index));
        }
      });
    } else {
      gemm_jobs += execute_shared_gemm_round(
          runtime, next_identity, inputs,
          first.parameters().attention.value_weight,
          first.parameters().attention.value_bias, v, head_constraints);
    }
  }
  run_m17_stage(runtime, next_identity, [p] {
    for (const auto &item : p)
      CpuFloat32Gemma4PagedAttentionEnvelopeExecutor{}
          .execute_qkv_norm_and_rope(*item);
  });
  for (std::size_t index = 0; index < p.size(); ++index) {
    const auto &item = p[index];
    auto submission = CpuPagedCachedAttentionRunnableSubmission::prepare(
        {next_identity++}, item->paged_attention());
    const auto count = submission.tile_count();
    auto publication = submission.take_publication();
    const auto completion =
        admit_and_wait_cpu_provider(runtime, submission.group());
    if (cpu_planned_admission_failed(completion.admission))
      throw std::runtime_error("packed M17 attention admission failed");
    require_paged_attention_completion(completion.completion);
    publication.publish_and_acknowledge(runtime, completion.record);
    tiles += count;
    ++reductions;
  }
  run_m17_stage(runtime, next_identity, [p] {
    for (const auto &item : p)
      store_cpu_activation_range(item->workspace().merged, 0,
                                 {tensor_read(item->workspace().paged_context),
                                  item->config().sequence_length() *
                                      item->config().query_head_count() *
                                      item->config().head_dimension()});
  });
  for (const auto &item : p) {
    merged.push_back(item->workspace().merged);
    projected.push_back(item->workspace().attention_projection);
  }
  const std::array output_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::HiddenChannel, 1},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  gemm_jobs += execute_shared_gemm_round(
      runtime, next_identity, merged,
      first.parameters().attention.output_weight,
      first.parameters().attention.output_bias, projected, output_constraints);
  run_m17_stage(runtime, next_identity, [p] {
    CpuFloat32DensePrimitiveExecutor executor;
    for (const auto &item : p) {
      executor.execute(PreparedCpuFloat32RmsNorm(
          ModelExecutionTensorBinding::input(
              item->workspace().attention_projection.tensor()),
          item->parameters().post_attention_norm_weight,
          item->workspace().attention_post_norm,
          item->config().rms_norm_epsilon(), RmsNormWeightKind::Direct));
      executor.execute(PreparedCpuFloat32ResidualAdd(
          item->input(),
          ModelExecutionTensorBinding::input(
              item->workspace().attention_post_norm.tensor()),
          item->output()));
    }
  });
  std::vector<ModelOperationResultPayload> results;
  for (const auto &item : p)
    results.emplace_back(
        Gemma4PagedAttentionEnvelopeResult{item->output().tensor()});
  return results;
}

ModelOperationResultPayload execute_m17_finalization(
    CpuExecutionProducer &runtime, std::uint64_t &next_identity,
    const Gemma4FinalizationRequest &request, std::uint64_t &gemm_jobs) {
  if (!request.prepared)
    throw std::runtime_error("null M17 Gemma 4 finalization state");
  const auto prepared = request.prepared;
  auto norm = std::make_shared<PreparedCpuFloat32RmsNorm>(
      prepared->input(), prepared->final_norm_weight(),
      prepared->final_norm_scratch(), prepared->normalization_epsilon(),
      RmsNormWeightKind::Direct);
  run_m17_stage(runtime, next_identity,
                [norm] { CpuFloat32DensePrimitiveExecutor{}.execute(*norm); });
  const std::array constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::Vocabulary, 1},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  gemm_jobs += execute_shared_gemm_member(
      runtime, next_identity, prepared->final_norm_scratch(),
      prepared->tied_lm_head(), std::nullopt, prepared->output(), constraints);
  run_m17_stage(runtime, next_identity,
                [prepared] { prepared->apply_final_logit_softcap(); });
  return Gemma4FinalizationResult{prepared->output().tensor()};
}

std::vector<ModelOperationResultPayload> execute_m17_finalization_batch(
    CpuExecutionProducer &runtime, std::uint64_t &next_identity,
    std::span<const Gemma4FinalizationRequest> requests,
    std::uint64_t &gemm_jobs) {
  std::vector<std::shared_ptr<const PreparedCpuFloat32Gemma4Finalization>> p;
  std::vector<ModelExecutionTensorBinding> inputs, outputs;
  for (const auto &request : requests) {
    if (!request.prepared)
      throw std::runtime_error("null packed M17 finalization state");
    p.push_back(request.prepared);
  }
  run_m17_stage(runtime, next_identity, [p] {
    CpuFloat32DensePrimitiveExecutor executor;
    for (const auto &item : p)
      executor.execute(PreparedCpuFloat32RmsNorm(
          item->input(), item->final_norm_weight(), item->final_norm_scratch(),
          item->normalization_epsilon(), RmsNormWeightKind::Direct));
  });
  for (const auto &item : p) {
    inputs.push_back(item->final_norm_scratch());
    outputs.push_back(item->output());
  }
  const std::array constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::Vocabulary, 1},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  gemm_jobs += execute_shared_gemm_round(runtime, next_identity, inputs,
                                         p.front()->tied_lm_head(),
                                         std::nullopt, outputs, constraints);
  run_m17_stage(runtime, next_identity, [p] {
    for (const auto &item : p)
      item->apply_final_logit_softcap();
  });
  std::vector<ModelOperationResultPayload> results;
  for (const auto &item : p)
    results.emplace_back(Gemma4FinalizationResult{item->output().tensor()});
  return results;
}

ModelOperationResultPayload execute_m17_ple(CpuExecutionProducer &runtime,
                                            std::uint64_t &next_identity,
                                            const Gemma4PleRequest &request,
                                            std::uint64_t &gemm_jobs) {
  if (!request.prepared)
    throw std::runtime_error("null M17 Gemma 4 PLE state");
  const auto prepared = request.prepared;
  const auto &parameters = prepared->parameters();
  const auto &workspace = prepared->workspace();
  const std::array gate_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::PleLayerSlice, 1},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  gemm_jobs += execute_shared_gemm_member(
      runtime, next_identity, prepared->hidden_input(), parameters.gate_weight,
      std::nullopt, workspace.gate, gate_constraints);
  run_m17_stage(runtime, next_identity, [prepared] {
    const auto &workspace = prepared->workspace();
    const auto count = prepared->packed_rows() * prepared->ple_width();
    const auto conditioning_row_elements =
        prepared->ple_layer_count() * prepared->ple_width();
    for (std::size_t row = 0; row < prepared->packed_rows(); ++row) {
      for (std::size_t column = 0; column < prepared->ple_width(); ++column) {
        const auto index = row * prepared->ple_width() + column;
        const float x = load_cpu_activation(workspace.gate, index);
        const float activated = 0.5f * x *
                                (1.0f + std::tanh(0.7978845608028654f *
                                                  (x + 0.044715f * x * x * x)));
        store_cpu_activation(workspace.activated_gate, index, activated);
        store_cpu_activation(
            workspace.gated_input, index,
            activated * load_cpu_activation(prepared->ple_input(),
                                            row * conditioning_row_elements +
                                                prepared->ple_layer_index() *
                                                    prepared->ple_width() +
                                                column));
      }
    }
    (void)count;
  });
  const std::array projection_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::HiddenChannel, 1},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  gemm_jobs +=
      execute_shared_gemm_member(runtime, next_identity, workspace.gated_input,
                                 parameters.projection_weight, std::nullopt,
                                 workspace.projected, projection_constraints);
  auto post_norm = std::make_shared<PreparedCpuFloat32RmsNorm>(
      ModelExecutionTensorBinding::input(workspace.projected.tensor()),
      parameters.post_norm_weight, workspace.post_norm, prepared->epsilon(),
      RmsNormWeightKind::Direct);
  auto residual = std::make_shared<PreparedCpuFloat32ResidualAdd>(
      prepared->hidden_input(),
      ModelExecutionTensorBinding::input(workspace.post_norm.tensor()),
      workspace.residual_sum);
  run_m17_stage(runtime, next_identity, [prepared, post_norm, residual] {
    CpuFloat32DensePrimitiveExecutor executor;
    executor.execute(*post_norm);
    const float scalar = tensor_read(prepared->parameters().layer_scalar)[0];
    const auto count = prepared->packed_rows() * prepared->hidden_width();
    if (prepared->output().tensor().desc().dtype == TensorDType::Float32) {
      executor.execute(*residual);
      const auto *candidate = tensor_read(prepared->workspace().residual_sum);
      auto *output = tensor_write(prepared->output());
      for (std::size_t index = 0; index < count; ++index)
        output[index] = candidate[index] * scalar;
    } else {
      for (std::size_t index = 0; index < count; ++index)
        store_cpu_activation_scaled_sum(
            prepared->output(), index, prepared->hidden_input(), index,
            prepared->workspace().post_norm, index, scalar);
    }
  });
  return Gemma4PleResult{prepared->output().tensor()};
}

std::vector<ModelOperationResultPayload> execute_m17_ple_batch(
    CpuExecutionProducer &runtime, std::uint64_t &next_identity,
    std::span<const Gemma4PleRequest> requests, std::uint64_t &gemm_jobs) {
  std::vector<std::shared_ptr<const PreparedCpuFloat32Gemma4Ple>> p;
  std::vector<ModelExecutionTensorBinding> gate_inputs, gate_outputs,
      projection_inputs, projection_outputs;
  for (const auto &request : requests) {
    if (!request.prepared)
      throw std::runtime_error("null packed M17 Gemma 4 PLE state");
    p.push_back(request.prepared);
  }
  for (const auto &item : p) {
    gate_inputs.push_back(item->hidden_input());
    gate_outputs.push_back(item->workspace().gate);
  }
  const std::array gate_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::PleLayerSlice, 1},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  gemm_jobs += execute_shared_gemm_round(
      runtime, next_identity, gate_inputs, p.front()->parameters().gate_weight,
      std::nullopt, gate_outputs, gate_constraints);
  run_m17_stage(runtime, next_identity, [p] {
    for (const auto &item : p) {
      const auto conditioning_row_elements =
          item->ple_layer_count() * item->ple_width();
      for (std::size_t row = 0; row < item->packed_rows(); ++row) {
        for (std::size_t column = 0; column < item->ple_width(); ++column) {
          const auto i = row * item->ple_width() + column;
          const float x = load_cpu_activation(item->workspace().gate, i);
          const float activated =
              0.5f * x *
              (1.0f +
               std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
          store_cpu_activation(item->workspace().activated_gate, i, activated);
          store_cpu_activation(
              item->workspace().gated_input, i,
              activated * load_cpu_activation(item->ple_input(),
                                              row * conditioning_row_elements +
                                                  item->ple_layer_index() *
                                                      item->ple_width() +
                                                  column));
        }
      }
    }
  });
  for (const auto &item : p) {
    projection_inputs.push_back(item->workspace().gated_input);
    projection_outputs.push_back(item->workspace().projected);
  }
  const std::array projection_constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::HiddenChannel, 1},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  gemm_jobs += execute_shared_gemm_round(
      runtime, next_identity, projection_inputs,
      p.front()->parameters().projection_weight, std::nullopt,
      projection_outputs, projection_constraints);
  run_m17_stage(runtime, next_identity, [p] {
    CpuFloat32DensePrimitiveExecutor executor;
    for (const auto &item : p) {
      executor.execute(PreparedCpuFloat32RmsNorm(
          ModelExecutionTensorBinding::input(
              item->workspace().projected.tensor()),
          item->parameters().post_norm_weight, item->workspace().post_norm,
          item->epsilon(), RmsNormWeightKind::Direct));
      const float scalar = tensor_read(item->parameters().layer_scalar)[0];
      const auto count = item->packed_rows() * item->hidden_width();
      if (item->output().tensor().desc().dtype == TensorDType::Float32) {
        executor.execute(PreparedCpuFloat32ResidualAdd(
            item->hidden_input(),
            ModelExecutionTensorBinding::input(
                item->workspace().post_norm.tensor()),
            item->workspace().residual_sum));
        const auto *candidate = tensor_read(item->workspace().residual_sum);
        auto *output = tensor_write(item->output());
        for (std::size_t index = 0; index < count; ++index)
          output[index] = candidate[index] * scalar;
      } else {
        for (std::size_t index = 0; index < count; ++index)
          store_cpu_activation_scaled_sum(
              item->output(), index, item->hidden_input(), index,
              item->workspace().post_norm, index, scalar);
      }
    }
  });
  std::vector<ModelOperationResultPayload> results;
  for (const auto &item : p)
    results.emplace_back(Gemma4PleResult{item->output().tensor()});
  return results;
}

ModelOperationResultPayload execute_m17_ple_conditioning(
    CpuExecutionProducer &runtime, std::uint64_t &next_identity,
    const Gemma4PleConditioningRequest &request, std::uint64_t &gemm_jobs) {
  if (!request.prepared)
    throw std::runtime_error("null M17 Gemma 4 PLE conditioning state");
  const auto prepared = request.prepared;
  const auto packed_ple = prepared->layer_count() * prepared->ple_width();
  run_m17_stage(runtime, next_identity,
                [prepared] { prepared->materialize_token_embedding(); });
  const std::array constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::PleLayerSlice,
                              prepared->ple_width()},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  const float projection_scale =
      1.0f / std::sqrt(static_cast<float>(prepared->hidden_width()));
  const bool reduced_projection =
      prepared->workspace().context_projection_raw.tensor().desc().dtype !=
      TensorDType::Float32;
  // Float32 preserves the reference checkpoint. Reduced storage instead
  // narrows the scaled Float32 batch result directly into the next tensor.
  const auto &projection_output =
      reduced_projection
          ? prepared->workspace().context_projection_scaled
          : prepared->workspace().context_projection_raw;
  gemm_jobs += execute_shared_gemm_member(
      runtime, next_identity, prepared->scaled_model_input(),
      prepared->model_projection(), std::nullopt,
      projection_output, constraints,
      reduced_projection ? projection_scale : 1.0f);
  run_m17_stage(runtime, next_identity,
                [prepared, packed_ple, projection_scale,
                 reduced_projection] {
    const auto *norm = tensor_read(prepared->projection_norm());
    for (std::size_t row = 0; row < prepared->packed_rows(); ++row) {
      if (!reduced_projection) {
        for (std::size_t column = 0; column < packed_ple; ++column)
          store_cpu_activation(
              prepared->workspace().context_projection_scaled,
              row * packed_ple + column,
              load_cpu_activation(
                  prepared->workspace().context_projection_raw,
                  row * packed_ple + column) *
                  projection_scale);
      }
      for (std::size_t layer = 0; layer < prepared->layer_count(); ++layer) {
        const auto base = row * packed_ple + layer * prepared->ple_width();
        float mean_square = 0.0f;
        for (std::size_t column = 0; column < prepared->ple_width(); ++column) {
          const float value = load_cpu_activation(
              prepared->workspace().context_projection_scaled, base + column);
          mean_square += value * value;
        }
        mean_square /= static_cast<float>(prepared->ple_width());
        const float inverse =
            1.0f / std::sqrt(mean_square + prepared->epsilon());
        for (std::size_t column = 0; column < prepared->ple_width(); ++column)
          store_cpu_activation(
              prepared->workspace().context_projection_normalized,
              base + column,
              load_cpu_activation(
                  prepared->workspace().context_projection_scaled,
                  base + column) *
                  inverse * norm[column]);
      }
    }
    constexpr float combine_scale = 0.7071067811865475244f;
    for (std::size_t index = 0; index < prepared->packed_rows() * packed_ple;
         ++index)
      store_cpu_activation(
          prepared->output(), index,
          (load_cpu_activation(prepared->workspace().token_identity_scaled,
                               index) +
           load_cpu_activation(
               prepared->workspace().context_projection_normalized, index)) *
              combine_scale);
  });
  return Gemma4PleConditioningResult{prepared->output().tensor()};
}

std::vector<ModelOperationResultPayload> execute_m17_ple_conditioning_batch(
    CpuExecutionProducer &runtime, std::uint64_t &next_identity,
    std::span<const Gemma4PleConditioningRequest> requests,
    std::uint64_t &gemm_jobs) {
  std::vector<std::shared_ptr<const PreparedCpuFloat32Gemma4PleConditioning>> p;
  std::vector<ModelExecutionTensorBinding> inputs, outputs;
  for (const auto &request : requests) {
    if (!request.prepared)
      throw std::runtime_error("null packed M17 PLE conditioning state");
    p.push_back(request.prepared);
  }
  run_m17_stage(runtime, next_identity, [p] {
    for (const auto &item : p) {
      item->materialize_token_embedding();
    }
  });
  for (const auto &item : p) {
    inputs.push_back(item->scaled_model_input());
  }
  const float projection_scale =
      1.0f / std::sqrt(static_cast<float>(p.front()->hidden_width()));
  const bool reduced_projection =
      p.front()->workspace().context_projection_raw.tensor().desc().dtype !=
      TensorDType::Float32;
  for (const auto &item : p)
    outputs.push_back(reduced_projection
                          ? item->workspace().context_projection_scaled
                          : item->workspace().context_projection_raw);
  const std::array constraints{
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::PleLayerSlice,
                              p.front()->ple_width()},
      CpuGemmNSplitConstraint{CpuGemmNSplitConstraintKind::BackendPanel, 1}};
  gemm_jobs += execute_shared_gemm_round(runtime, next_identity, inputs,
                                         p.front()->model_projection(),
                                         std::nullopt, outputs, constraints,
                                         reduced_projection ? projection_scale
                                                            : 1.0f);
  run_m17_stage(runtime, next_identity,
                [p, projection_scale, reduced_projection] {
    for (const auto &item : p) {
      const auto packed = item->layer_count() * item->ple_width();
      const auto *norm = tensor_read(item->projection_norm());
      for (std::size_t row = 0; row < item->packed_rows(); ++row) {
        if (!reduced_projection) {
          for (std::size_t column = 0; column < packed; ++column)
            store_cpu_activation(
                item->workspace().context_projection_scaled,
                row * packed + column,
                load_cpu_activation(item->workspace().context_projection_raw,
                                    row * packed + column) *
                    projection_scale);
        }
        for (std::size_t layer = 0; layer < item->layer_count(); ++layer) {
          const auto base = row * packed + layer * item->ple_width();
          float mean_square = 0.0f;
          for (std::size_t column = 0; column < item->ple_width(); ++column) {
            const float value = load_cpu_activation(
                item->workspace().context_projection_scaled, base + column);
            mean_square += value * value;
          }
          const float inverse =
              1.0f /
              std::sqrt(mean_square / static_cast<float>(item->ple_width()) +
                        item->epsilon());
          for (std::size_t column = 0; column < item->ple_width(); ++column)
            store_cpu_activation(
                item->workspace().context_projection_normalized, base + column,
                load_cpu_activation(item->workspace().context_projection_scaled,
                                    base + column) *
                    inverse * norm[column]);
        }
      }
      constexpr float scale = 0.7071067811865475244f;
      for (std::size_t i = 0; i < item->packed_rows() * packed; ++i)
        store_cpu_activation(
            item->output(), i,
            (load_cpu_activation(item->workspace().token_identity_scaled, i) +
             load_cpu_activation(
                 item->workspace().context_projection_normalized, i)) *
                scale);
    }
  });
  std::vector<ModelOperationResultPayload> results;
  for (const auto &item : p)
    results.emplace_back(Gemma4PleConditioningResult{item->output().tensor()});
  return results;
}

} // namespace

Gemma4DenseCpuPhysicalWorkspacePlan plan_gemma4_dense_cpu_physical_workspace(
    const Gemma4DenseResolvedConfig &config) {
  const auto multiply = [](std::size_t left, std::size_t right) {
    const auto result = checked::try_multiply(left, right);
    if (!result)
      throw std::overflow_error("Gemma 4 CPU physical width overflow");
    return result.value();
  };
  const auto add = [](std::size_t left, std::size_t right) {
    const auto result = checked::try_add(left, right);
    if (!result)
      throw std::overflow_error("Gemma 4 CPU physical width overflow");
    return result.value();
  };
  const auto query = config.widest_query_projection();
  const auto kv = config.widest_kv_projection();
  const auto packed_ple = multiply(config.layer_count, config.ple_width);
  const std::array provisional_shapes{
      std::pair{config.hidden_width, query},
      std::pair{config.hidden_width, kv},
      std::pair{query, config.hidden_width},
      std::pair{config.hidden_width, config.intermediate_width},
      std::pair{config.intermediate_width, config.hidden_width},
      std::pair{config.hidden_width, config.ple_width},
      std::pair{config.ple_width, config.hidden_width},
      std::pair{config.hidden_width, packed_ple},
      std::pair{config.hidden_width, config.vocabulary_size},
  };
  std::size_t provisional = 0;
  for (const auto &[input, output] : provisional_shapes)
    provisional = std::max(provisional, add(input, multiply(2, output)));
  const auto maximum_input =
      std::max({config.hidden_width, config.intermediate_width,
                config.ple_width, packed_ple, query, kv});
  const auto maximum_output = std::max({maximum_input, config.vocabulary_size});
  return {provisional, maximum_input, maximum_output};
}

void Gemma4DensePhysicalExecutionLimits::validate(bool cpu_math) const {
  if (!max_batch_members || !max_packed_rows || !max_gemm_roots ||
      (cpu_math && (!max_shared_workspace_bytes || !max_provisional_bytes)) ||
      max_packed_rows >
          static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("invalid dense Gemma 4 physical limits");
}

void Gemma4DensePhysicalRoundResult::clear() noexcept {
  results.clear();
  selected_tokens.clear();
  aggregate_decode_completed.clear();
  embedding.clear();
  observation = {};
  vulkan_attention_deferred = false;
}

#ifdef VULFORMER_ENABLE_VULKAN
void Gemma4DenseDeferredPhysicalResult::clear() noexcept {
  results.clear();
  selected_tokens.clear();
  aggregate_decode_completed.clear();
  cancelled.clear();
  provider_dispositions.clear();
  observation = {};
}
#endif

// One CPU-only physical owner validates and acquires the common batcher with
// its owned producer and GEMM banks plus packed host workspace.
struct Gemma4DenseCpuPhysicalResources {
  Gemma4DenseCpuPhysicalResources(CpuAsyncExecutionRuntime &runtime,
                                  const Gemma4DenseResolvedConfig &config,
                                  Gemma4DensePhysicalExecutionLimits limits,
                                  std::size_t activation_element_bytes) {
    const auto packed_workspace_elements =
        checked::try_multiply(limits.max_packed_rows, config.hidden_width);
    const auto packed_workspace_bytes =
        packed_workspace_elements
            ? checked::try_multiply(packed_workspace_elements.value(),
                                    activation_element_bytes)
            : checked::Result<std::size_t>::failure();
    if (!packed_workspace_bytes ||
        packed_workspace_bytes.value() > limits.max_shared_workspace_bytes)
      throw std::runtime_error("Gemma 4 packed workspace is too small");
    const auto physical_plan = plan_gemma4_dense_cpu_physical_workspace(config);
    if (physical_plan.provisional_float_elements >
        limits.max_provisional_bytes / sizeof(float))
      throw std::runtime_error("Gemma 4 M17 packed workspace is too small");
    const auto maximum_row_bytes = checked::try_multiply(
        physical_plan.provisional_float_elements, sizeof(float));
    if (!maximum_row_bytes || !maximum_row_bytes.value())
      throw std::runtime_error("Gemma 4 physical row width overflow");
    maximum_rows =
        std::min(limits.max_packed_rows,
                 limits.max_provisional_bytes / maximum_row_bytes.value());
    batcher = std::make_unique<CpuPhysicalBatcher>(
        physical_plan.batcher_config(limits.max_batch_members, maximum_rows,
                                     limits.max_gemm_roots),
        runtime.create_producer());
    workspace = TensorStorage::make_host(Place::local_cpu(),
                                         TensorMemoryKind::HostPageable,
                                         limits.max_shared_workspace_bytes);
    packed_tokens.resize(limits.max_packed_rows);
  }

  std::unique_ptr<CpuPhysicalBatcher> batcher;
  std::shared_ptr<TensorStorage> workspace;
  std::vector<std::int64_t> packed_tokens;
  std::size_t maximum_rows = 0;
};

struct Gemma4DensePhysicalExecutor::Impl {
  Impl(std::shared_ptr<const Gemma4DenseModelPackage> retained_model,
       CpuAsyncExecutionRuntime &runtime,
       Gemma4DensePhysicalExecutionLimits retained_limits
#ifdef VULFORMER_ENABLE_VULKAN
       ,
       std::shared_ptr<TransformerVulkanBackend> retained_vulkan_backend
#endif
       )
      : model(std::move(retained_model)), limits(retained_limits)
#ifdef VULFORMER_ENABLE_VULKAN
        ,
        vulkan_backend(std::move(retained_vulkan_backend))
#endif
  {
    bool cpu_math = true;
#ifdef VULFORMER_ENABLE_VULKAN
    cpu_math = !vulkan_backend;
#endif
    limits.validate(cpu_math);
    if (!model)
      throw std::invalid_argument("dense Gemma 4 physical model is absent");
    const auto &config = model->config();
    activation_storage = model->activation_storage();
    activation_element_bytes = activation_storage_size(activation_storage);
    maximum_rows = limits.max_packed_rows;
#ifdef VULFORMER_ENABLE_VULKAN
    if (!vulkan_backend)
#endif
    {
      cpu_resources = std::make_unique<Gemma4DenseCpuPhysicalResources>(
          runtime, config, limits, activation_element_bytes);
      producer = cpu_resources->batcher->execution_producer();
      batcher = cpu_resources->batcher.get();
      workspace = cpu_resources->workspace.get();
      maximum_rows = cpu_resources->maximum_rows;
    }
    test_stages.reserve(limits.max_batch_members);
    static std::atomic_uint64_t next_model_package_identity{1};
    model_package_identity = next_model_package_identity.fetch_add(1);
  }

  // Owns the validated call-scoped round and its pre-reserved result storage.
  struct ValidatedPhysicalRound {
    std::span<const Gemma4DensePhysicalMember> members;
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime;
    Gemma4DensePhysicalObservationAssociation observation_association;
    bool capture_embedding_output = false;
    Gemma4DensePhysicalRoundResult *outcome = nullptr;
  };

  // Resets the shared embedding workspace after every successful or failed use.
  struct WorkspaceUse {
    explicit WorkspaceUse(std::atomic<std::size_t> &retained_current) noexcept
        : current(&retained_current) {}
    WorkspaceUse(const WorkspaceUse &) = delete;
    WorkspaceUse &operator=(const WorkspaceUse &) = delete;
    WorkspaceUse(WorkspaceUse &&other) noexcept
        : current(std::exchange(other.current, nullptr)) {}
    WorkspaceUse &operator=(WorkspaceUse &&) = delete;
    ~WorkspaceUse() {
      if (current)
        current->store(0, std::memory_order_release);
    }

    std::atomic<std::size_t> *current = nullptr;
  };

  // Retains one completely prepared packed embedding and its workspace lease.
  struct PreparedPackedEmbedding {
    ValidatedPhysicalRound round;
    std::size_t hidden_width = 0;
    std::size_t packed_token_count = 0;
    WorkspaceUse workspace_use;
    std::shared_ptr<const PreparedCpuFloat32Gemma4Embedding> prepared;
  };

  // Retains the immutable member projection used by one CPU operation batch.
  struct PreparedCpuOperationBatch {
    ValidatedPhysicalRound round;
    std::vector<ServingDeviceRoundMember> serving;
    Gemma4PhysicalExecutionContext::Metrics provider_metrics;
    PhysicalGemmSemantic semantic = PhysicalGemmSemantic::FfnProjection;
  };

  // Carries one completed CPU batch to ordered observation finalization.
  struct CompletedCpuOperationBatch {
    ValidatedPhysicalRound round;
    Gemma4PhysicalExecutionContext::Metrics provider_metrics;
  };

  // Retains optional packed results and their one-batch physical counters.
  struct PackedCpuOperation {
    std::optional<std::vector<ModelOperationResultPayload>> results;
    std::uint64_t gemm_jobs = 0;
    std::uint64_t attention_tiles = 0;
    std::uint64_t attention_reductions = 0;
  };

  // Returns one completed member result and its physical-work counters.
  struct CpuMemberOperation {
    explicit CpuMemberOperation(OperationKind retained_kind)
        : kind(retained_kind) {}

    ModelOperationResultPayload result;
    OperationKind kind;
    std::size_t gemm_jobs = 0;
    std::size_t attention_tiles = 0;
    std::size_t attention_reductions = 0;
  };

  ValidatedPhysicalRound validate_round(
      std::span<const Gemma4DensePhysicalMember> members,
      std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
      Gemma4DensePhysicalObservationAssociation observation_association,
      Gemma4DensePhysicalRoundResult &outcome, bool capture_embedding_output,
      bool association_matches);
#ifdef VULFORMER_ENABLE_VULKAN
  void execute_vulkan_round(ValidatedPhysicalRound round);
#endif
  PreparedPackedEmbedding
  prepare_cpu_packed_embedding(ValidatedPhysicalRound round);
  void execute_cpu_packed_embedding(PreparedPackedEmbedding prepared);
  PreparedCpuOperationBatch
  prepare_cpu_operation_batch(ValidatedPhysicalRound round);
  PackedCpuOperation execute_packed_cpu_operation(
      std::span<const Gemma4DensePhysicalMember> members);
  CpuMemberOperation execute_cpu_member_operation(
      const PendingModelOperation &pending,
      std::optional<ModelOperationResultPayload> packed_result,
      bool retain_packed_counters, const PackedCpuOperation &packed);
  CompletedCpuOperationBatch
  execute_cpu_operation_batch(PreparedCpuOperationBatch prepared);
  void finalize_cpu_operation_batch(CompletedCpuOperationBatch completed);

  void set_test_members(std::span<const Gemma4DensePhysicalMember> members,
                        Gemma4DensePhysicalTestStage stage) {
    std::lock_guard lock(test_mutex);
    test_stages.clear();
    for (const auto &member : members)
      test_stages.emplace_back(
          ModelExecutionRequestId{member.serving.operation.request.value},
          stage);
    test_condition.notify_all();
  }

  void set_test_stage(ModelExecutionRequestId request,
                      Gemma4DensePhysicalTestStage stage) {
    std::lock_guard lock(test_mutex);
    for (auto &entry : test_stages)
      if (entry.first == request)
        entry.second = stage;
    test_condition.notify_all();
  }

  void wait_while(bool &hold) {
    std::unique_lock lock(test_mutex);
    test_condition.wait(lock, [&] { return !hold; });
  }

  std::shared_ptr<const Gemma4DenseModelPackage> model;
  std::unique_ptr<Gemma4DenseCpuPhysicalResources> cpu_resources;
  CpuExecutionProducer *producer = nullptr;
  Gemma4DensePhysicalExecutionLimits limits;
  PhysicalGemmReadyBuckets ready;
  CpuPhysicalBatcher *batcher = nullptr;
  Gemma4PhysicalIdentityRegistry identities;
  std::uint64_t model_package_identity = 0;
  std::uint64_t next_group_identity = 1;
#ifdef VULFORMER_ENABLE_VULKAN
  // Independent Vulkan descriptors may begin layers concurrently; their CPU
  // attention group identities must remain unique without a service lane.
  std::atomic<std::uint64_t> next_vulkan_group_identity{1};
#endif
  std::atomic<std::uint64_t> next_observation_identity{1};
  TensorStorage *workspace = nullptr;
  std::size_t maximum_rows = 0;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
  std::size_t activation_element_bytes = sizeof(float);
  std::atomic<std::size_t> current_workspace_bytes{0};
  std::atomic<std::size_t> workspace_high_water_bytes{0};
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
#endif
  mutable std::mutex test_mutex;
  std::condition_variable test_condition;
  std::vector<std::pair<ModelExecutionRequestId, Gemma4DensePhysicalTestStage>>
      test_stages;
  bool hold_before_packed_execution = false;
  bool hold_inside_packed_execution = false;
  bool hold_after_packed_execution = false;
  bool hold_between_member_delivery = false;
  bool hold_inside_m17_gemm = false;
  bool m17_gemm_waiting = false;
  bool hold_before_physical_admission = false;
  bool physical_admission_waiting = false;
  std::atomic<std::uint64_t> backpressure_count{0};
};

Gemma4DensePhysicalExecutor::Gemma4DensePhysicalExecutor(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    CpuAsyncExecutionRuntime &runtime, Gemma4DensePhysicalExecutionLimits limits
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    std::shared_ptr<TransformerVulkanBackend> vulkan_backend
#endif
    )
    : impl_(std::make_unique<Impl>(std::move(model), runtime, limits
#ifdef VULFORMER_ENABLE_VULKAN
                                   ,
                                   std::move(vulkan_backend)
#endif
                                       )) {
}

Gemma4DensePhysicalExecutor::~Gemma4DensePhysicalExecutor() = default;

Gemma4DensePhysicalObservationAssociation
Gemma4DensePhysicalExecutor::issue_observation_association() noexcept {
  const auto identity =
      impl_->next_observation_identity.fetch_add(1, std::memory_order_relaxed);
  if (!identity)
    ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
  return {this, identity};
}

bool Gemma4DensePhysicalExecutor::validate_observation(
    Gemma4DensePhysicalObservationAssociation association,
    const Gemma4DensePhysicalObservation &observation) const noexcept {
  return association.executor_ == this && observation.validates(association);
}

namespace {

std::uint64_t projection_count(OperationKind kind,
                               Gemma4DensePhysicalObservation &result) {
  switch (kind) {
  case OperationKind::Gemma4PagedAttentionEnvelope:
    ++result.packed_attention_query;
    ++result.packed_attention_key;
    ++result.packed_attention_value;
    ++result.packed_attention_output;
    return 4;
  case OperationKind::DenseFfn:
    ++result.packed_ffn_gate;
    ++result.packed_ffn_up;
    ++result.packed_ffn_down;
    return 3;
  case OperationKind::Gemma4Ple:
    ++result.packed_ple_gate;
    ++result.packed_ple_projection;
    return 2;
  case OperationKind::Gemma4PleConditioning:
    ++result.packed_conditioning_projection;
    return 1;
  case OperationKind::Gemma4Finalization:
    ++result.packed_lm_head;
    return 1;
  default:
    return 0;
  }
}

void record_operation(OperationKind kind,
                      Gemma4DensePhysicalObservation &observation) {
  ++observation.completions;
  if (kind == OperationKind::Gemma4PagedAttentionEnvelope)
    ++observation.attention_operations;
  else if (kind == OperationKind::DenseFfn)
    ++observation.ffn_operations;
  else if (kind == OperationKind::Gemma4Ple)
    ++observation.ple_operations;
  else if (kind == OperationKind::Gemma4PleConditioning)
    ++observation.ple_conditioning_operations;
  else if (kind == OperationKind::Gemma4Finalization)
    ++observation.finalization_operations;
}

} // namespace

// Validates one complete round and reserves its ordered result authority.
Gemma4DensePhysicalExecutor::Impl::ValidatedPhysicalRound
Gemma4DensePhysicalExecutor::Impl::validate_round(
    std::span<const Gemma4DensePhysicalMember> members,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    Gemma4DensePhysicalObservationAssociation observation_association,
    Gemma4DensePhysicalRoundResult &outcome, bool capture_embedding_output,
    bool association_matches) {
  if (members.empty() || members.size() > limits.max_batch_members ||
      !runtime || !association_matches ||
      outcome.results.capacity() < members.size() ||
      outcome.embedding.capacity() < members.size())
    throw std::invalid_argument("invalid dense Gemma 4 physical round");
  std::size_t embedding_values = 0;
  if (capture_embedding_output)
    for (const auto &member : members) {
      const auto rows =
          checked::try_narrow<std::size_t>(member.serving.packed_row_count);
      const auto values = rows ? checked::try_multiply(
                                     rows.value(), model->config().hidden_width)
                               : checked::Result<std::size_t>::failure();
      const auto total =
          values ? checked::try_add(embedding_values, values.value())
                 : checked::Result<std::size_t>::failure();
      if (!total)
        throw std::invalid_argument(
            "invalid dense Gemma 4 embedding capture geometry");
      embedding_values = total.value();
    }
  if (embedding_values > outcome.embedding_output_rows.size())
    throw std::invalid_argument(
        "dense Gemma 4 embedding capture storage is too small");
  outcome.clear();
  ValidatedPhysicalRound round{members, std::move(runtime),
                               observation_association,
                               capture_embedding_output, &outcome};
  set_test_members(members, Gemma4DensePhysicalTestStage::Prepared);
  return round;
}

#ifdef VULFORMER_ENABLE_VULKAN
// Dispatches one validated round through the existing Vulkan operation owner.
void Gemma4DensePhysicalExecutor::Impl::execute_vulkan_round(
    ValidatedPhysicalRound round) {
  const auto members = round.members;
  const bool layer = members.front().pending.kind ==
                     OperationKind::Gemma4PagedAttentionEnvelope;
  bool evaluation_submitted = false;
  bool compiled_decode_completed = false;
  std::vector<std::optional<std::int64_t>> compiled_decode_tokens;
  std::vector<std::optional<std::int64_t>> finalization_tokens;
  if (layer && !members.front().evaluation_layers.empty()) {
    const bool deferred_conditioning =
        members.front().deferred_ple_conditioning_operation.has_value();
    if (std::any_of(members.begin(), members.end(), [&](const auto &member) {
          return member.deferred_ple_conditioning_operation.has_value() !=
                     deferred_conditioning ||
                 member.deferred_ple_conditioning_token.has_value() !=
                     deferred_conditioning;
        }))
      process_fatal_invariant(
          "dense Gemma 4 deferred PLE conditioning cohort");
    if (deferred_conditioning) {
      std::vector<ServingOperation> conditioning_operations;
      std::vector<std::int64_t> conditioning_tokens;
      conditioning_operations.reserve(members.size());
      conditioning_tokens.reserve(members.size());
      for (const auto &member : members) {
        conditioning_operations.push_back(
            *member.deferred_ple_conditioning_operation);
        conditioning_tokens.push_back(*member.deferred_ple_conditioning_token);
      }
      if (!vulkan_backend->execute_ple_conditioning_batch(
              conditioning_operations, conditioning_tokens))
        for (std::size_t index = 0; index < members.size(); ++index)
          vulkan_backend->execute_ple_conditioning(
              conditioning_operations[index],
              std::span(&conditioning_tokens[index], 1));
    }
    std::vector<TransformerVulkanDecodeCohortMember> decode_members;
    decode_members.reserve(members.size());
    const auto layer_count = members.front().evaluation_layers.size();
    bool rectangular_decode_cohort = layer_count != 0;
    for (const auto &member : members) {
      if (member.pending.unit_identity.unit_index != 1 ||
          member.evaluation_layers.size() != layer_count ||
          member.evaluation_operations.size() != layer_count + 2 ||
          !member.evaluation_final_output ||
          std::any_of(member.evaluation_layers.begin(),
                      member.evaluation_layers.end(), [](const auto &view) {
                        return view.positions.size() != 1;
                      })) {
        rectangular_decode_cohort = false;
        break;
      }
      const auto first_group = next_vulkan_group_identity.fetch_add(
          layer_count, std::memory_order_relaxed);
      if (!first_group ||
          first_group >
              std::numeric_limits<std::uint64_t>::max() - layer_count)
        process_fatal_invariant(
            "dense Gemma 4 decode attention-group identity");
      decode_members.push_back(
          {member.evaluation_layers, member.evaluation_operations,
           member.evaluation_final_output, round.runtime,
           CpuExecutionGroupIdentity{first_group}, member.gpu_greedy_selection});
    }
    if (rectangular_decode_cohort) {
      std::sort(decode_members.begin(), decode_members.end(),
                [](const auto &left, const auto &right) {
                  const auto &left_operation = left.operations.front();
                  const auto &right_operation = right.operations.front();
                  if (left_operation.request != right_operation.request)
                    return left_operation.request < right_operation.request;
                  return left_operation.request_epoch <
                         right_operation.request_epoch;
                });
      const DecodeCohortTicket ticket{
          std::span<const TransformerVulkanDecodeCohortMember>(
              decode_members), std::all_of(members.begin(), members.end(),
                  [](const auto &member) { return member.sampling_row_only; })};
      if (auto tokens =
              vulkan_backend->try_execute_compiled_decode_evaluation(ticket)) {
        if (tokens->size() != members.size())
          process_fatal_invariant(
              "dense Gemma 4 compiled decode selected-token count");
        compiled_decode_tokens.resize(members.size());
        for (std::size_t sorted = 0; sorted < tokens->size(); ++sorted) {
          const auto request = decode_members[sorted]
                                   .operations.front()
                                   .unit_identity.request_id;
          const auto original = std::find_if(
              members.begin(), members.end(), [&](const auto &member) {
                return member.pending.unit_identity.request_id == request;
              });
          if (original == members.end())
            process_fatal_invariant(
                "dense Gemma 4 compiled decode request association");
          compiled_decode_tokens[static_cast<std::size_t>(
              std::distance(members.begin(), original))] = (*tokens)[sorted];
        }
        compiled_decode_completed = true;
      } else {
        evaluation_submitted =
            vulkan_backend->try_begin_decode_cohort_evaluation(ticket)
                .has_value();
      }
    }
  }
  const bool deferred = layer && !compiled_decode_completed;
  const bool batched_layer = deferred && members.size() > 1;
  if (batched_layer && !evaluation_submitted) {
    std::vector<TransformerVulkanLayerBatchMember> layer_members;
    layer_members.reserve(members.size());
    for (const auto &member : members) {
      const auto &request =
          std::get<Gemma4PagedAttentionEnvelopeRequest>(member.pending.payload);
      if (!request.prepared || !member.pending.unit_identity.unit_index)
        ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
      const auto &attention = request.prepared->paged_attention();
      const auto *gpu = request.prepared->gpu_attention();
      if (static_cast<bool>(attention) == static_cast<bool>(gpu))
        process_fatal_invariant("dense Gemma 4 attention provider selection");
      layer_members.push_back(
          {member.serving.operation,
           member.pending.unit_identity.unit_index - 1,
           request.prepared->positions(),
           attention, round.runtime,
           CpuExecutionGroupIdentity{next_vulkan_group_identity.fetch_add(
               1, std::memory_order_relaxed)},
           gpu ? std::optional<GpuResidentTransformerAttentionPlan>(*gpu)
               : std::nullopt});
    }
    // Preserve the physical round as one common pre-attention cohort instead
    // of serializing already compatible dense Gemma members.
    vulkan_backend->begin_retained_layer_batch(layer_members);
  }
  const bool batched_finalization =
      members.front().pending.kind == OperationKind::Gemma4Finalization;
  if (batched_finalization) {
    std::vector<ServingOperation> operations;
    std::vector<ModelExecutionTensorBinding> outputs;
    std::vector<std::uint8_t> device_selection;
    std::vector<std::uint8_t> sampling_rows_only;
    operations.reserve(members.size());
    outputs.reserve(members.size());
    device_selection.reserve(members.size());
    for (const auto &member : members) {
      const auto &request =
          std::get<Gemma4FinalizationRequest>(member.pending.payload);
      if (!request.prepared)
        ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
      operations.push_back(member.serving.operation);
      outputs.push_back(request.prepared->output());
      device_selection.push_back(member.gpu_greedy_selection);
      sampling_rows_only.push_back(member.sampling_row_only);
    }
    finalization_tokens = vulkan_backend->execute_sampling_finalization_batch(
        operations, outputs, device_selection, nullptr, sampling_rows_only);
  }
  bool decode_embedding_batched = false;
  if (members.front().pending.kind == OperationKind::Gemma4Embedding &&
      members.size() > 1 &&
      std::all_of(members.begin(), members.end(), [](const auto &member) {
        const auto &request =
            std::get<Gemma4EmbeddingRequest>(member.pending.payload);
        return request.prepared && request.prepared->token_ids().size() == 1;
      })) {
    std::vector<ServingOperation> operations;
    std::vector<std::int64_t> tokens;
    operations.reserve(members.size());
    tokens.reserve(members.size());
    for (const auto &member : members) {
      const auto &request =
          std::get<Gemma4EmbeddingRequest>(member.pending.payload);
      operations.push_back(member.serving.operation);
      tokens.push_back(request.prepared->token_ids().front());
    }
    decode_embedding_batched =
        vulkan_backend->execute_decode_embedding_batch(operations, tokens);
  }
  bool decode_ple_conditioning_batched = false;
  if (members.front().pending.kind == OperationKind::Gemma4PleConditioning &&
      members.size() > 1 &&
      std::all_of(members.begin(), members.end(), [](const auto &member) {
        const auto &request =
            std::get<Gemma4PleConditioningRequest>(member.pending.payload);
        return request.prepared && request.prepared->token_ids().size() == 1;
      })) {
    std::vector<ServingOperation> operations;
    std::vector<std::int64_t> tokens;
    operations.reserve(members.size());
    tokens.reserve(members.size());
    for (const auto &member : members) {
      const auto &request =
          std::get<Gemma4PleConditioningRequest>(member.pending.payload);
      operations.push_back(member.serving.operation);
      tokens.push_back(request.prepared->token_ids().front());
    }
    decode_ple_conditioning_batched =
        vulkan_backend->execute_ple_conditioning_batch(operations, tokens);
  }
  for (std::size_t member_index = 0; member_index < members.size();
       ++member_index) {
    const auto &member = members[member_index];
    if (member.pending.kind != members.front().pending.kind)
      ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
    const auto &serving = member.serving.operation;
    ModelOperationResultPayload result;
    switch (member.pending.kind) {
    case OperationKind::Gemma4Embedding: {
      const auto &request =
          std::get<Gemma4EmbeddingRequest>(member.pending.payload);
      if (!request.prepared)
        ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
      if (!decode_embedding_batched)
        vulkan_backend->execute_embedding(serving,
                                          request.prepared->token_ids());
      result = Gemma4EmbeddingResult{request.prepared->output().tensor()};
      break;
    }
    case OperationKind::Gemma4PleConditioning: {
      const auto &request =
          std::get<Gemma4PleConditioningRequest>(member.pending.payload);
      if (!request.prepared)
        ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
      if (!member.defer_ple_conditioning &&
          !decode_ple_conditioning_batched)
        vulkan_backend->execute_ple_conditioning(
            serving, request.prepared->token_ids());
      result = Gemma4PleConditioningResult{request.prepared->output().tensor()};
      break;
    }
    case OperationKind::Gemma4PagedAttentionEnvelope: {
      const auto &request =
          std::get<Gemma4PagedAttentionEnvelopeRequest>(member.pending.payload);
      if (compiled_decode_completed) {
        result = Gemma4PagedAttentionEnvelopeResult{
            request.prepared->output().tensor()};
        break;
      }
      if (batched_layer || evaluation_submitted)
        continue;
      if (!request.prepared || !member.pending.unit_identity.unit_index)
        ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
      const auto &attention = request.prepared->paged_attention();
      const auto *gpu = request.prepared->gpu_attention();
      if (static_cast<bool>(attention) == static_cast<bool>(gpu))
        process_fatal_invariant("dense Gemma 4 attention provider selection");
      const TransformerVulkanLayerBatchMember layer_member{
          serving, member.pending.unit_identity.unit_index - 1,
          request.prepared->positions(), attention, round.runtime,
          {next_vulkan_group_identity.fetch_add(1,
                                                std::memory_order_relaxed)},
          gpu ? std::optional<GpuResidentTransformerAttentionPlan>(*gpu)
              : std::nullopt};
      vulkan_backend->begin_retained_layer_batch(std::span(&layer_member, 1));
      continue;
    }
    case OperationKind::DenseFfn: {
      const auto &request = std::get<DenseFfnRequest>(member.pending.payload);
      if (!request.prepared)
        ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
      result = DenseFfnResult{request.prepared->output().tensor()};
      break;
    }
    case OperationKind::Gemma4Ple: {
      const auto &request = std::get<Gemma4PleRequest>(member.pending.payload);
      if (!request.prepared || !member.pending.unit_identity.unit_index)
        ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
      vulkan_backend->execute_ple(serving,
                                  member.pending.unit_identity.unit_index - 1);
      result = Gemma4PleResult{request.prepared->output().tensor()};
      break;
    }
    case OperationKind::Gemma4Finalization: {
      const auto &request =
          std::get<Gemma4FinalizationRequest>(member.pending.payload);
      if (!request.prepared)
        ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
      result = Gemma4FinalizationResult{request.prepared->output().tensor()};
      break;
    }
    default:
      ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
    }
    round.outcome->results.push_back(std::move(result));
    if (compiled_decode_completed) {
      if (compiled_decode_tokens.size() != members.size() ||
          compiled_decode_tokens[member_index].has_value() !=
              member.gpu_greedy_selection)
        process_fatal_invariant(
            "dense Gemma 4 compiled decode result association");
      round.outcome->selected_tokens.push_back(
          compiled_decode_tokens[member_index]);
      round.outcome->aggregate_decode_completed.push_back(1);
    } else {
      round.outcome->selected_tokens.push_back(finalization_tokens.empty()
          ? std::optional<std::int64_t>{} : finalization_tokens[member_index]);
      round.outcome->aggregate_decode_completed.push_back(0);
    }
    ++round.outcome->observation.submissions;
    record_operation(member.pending.kind, round.outcome->observation);
  }
  round.outcome->vulkan_attention_deferred = deferred;
  if (deferred)
    round.outcome->observation.submissions += members.size();
  const auto snapshot = vulkan_backend->snapshot();
  round.outcome->observation.vulkan_selector_rounds = snapshot.selector_rounds;
  round.outcome->observation.vulkan_selector_multi_member_rounds =
      snapshot.selector_multi_member_rounds;
  round.outcome->observation.committed_page_h2d_operations =
      snapshot.committed_page_h2d_operations;
  round.outcome->observation.committed_page_h2d_bytes =
      snapshot.committed_page_h2d_bytes;
  set_test_members(members, Gemma4DensePhysicalTestStage::Delivered);
  round.outcome->observation.bind(round.observation_association);
}
#endif

// Packs one compatible embedding round and acquires its shared workspace.
Gemma4DensePhysicalExecutor::Impl::PreparedPackedEmbedding
Gemma4DensePhysicalExecutor::Impl::prepare_cpu_packed_embedding(
    ValidatedPhysicalRound round) {
  const PreparedCpuFloat32Gemma4Embedding *first = nullptr;
  std::size_t hidden = 0;
  std::size_t packed_token_count = 0;
  for (const auto &member : round.members) {
    if (member.pending.kind != OperationKind::Gemma4Embedding)
      ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
    const auto &request =
        std::get<Gemma4EmbeddingRequest>(member.pending.payload);
    if (!request.prepared)
      throw std::runtime_error("null packed Gemma 4 embedding state");
    const auto &prepared = *request.prepared;
    if (!first) {
      first = &prepared;
      hidden = prepared.hidden_width();
    } else if (prepared.hidden_width() != hidden ||
               !prepared.token_embedding().same_source(
                   first->token_embedding())) {
      throw std::runtime_error("incompatible packed Gemma 4 embedding");
    }
    if (member.serving.packed_row_begin !=
            static_cast<int>(packed_token_count) ||
        member.serving.packed_row_count !=
            static_cast<int>(prepared.packed_rows()) ||
        prepared.token_ids().size() >
            cpu_resources->packed_tokens.size() - packed_token_count)
      throw std::runtime_error("invalid packed Gemma 4 embedding rows");
    std::copy(prepared.token_ids().begin(), prepared.token_ids().end(),
              cpu_resources->packed_tokens.begin() + packed_token_count);
    packed_token_count += prepared.token_ids().size();
  }
  const auto elements = checked::try_multiply(packed_token_count, hidden);
  const auto bytes = elements ? checked::try_multiply(elements.value(),
                                                      activation_element_bytes)
                              : checked::Result<std::size_t>::failure();
  if (!first || !bytes || bytes.value() > limits.max_shared_workspace_bytes)
    throw std::runtime_error("packed Gemma 4 workspace exhausted");
  {
    std::lock_guard lock(test_mutex);
    current_workspace_bytes.store(bytes.value(), std::memory_order_release);
    test_condition.notify_all();
  }
  auto high_water = workspace_high_water_bytes.load(std::memory_order_relaxed);
  while (high_water < bytes.value() &&
         !workspace_high_water_bytes.compare_exchange_weak(
             high_water, bytes.value(), std::memory_order_release,
             std::memory_order_relaxed)) {
  }
  WorkspaceUse workspace_use{current_workspace_bytes};
  TensorHandle packed_output(
      TensorDesc(activation_tensor_dtype(activation_storage),
                 {static_cast<std::int64_t>(packed_token_count),
                  static_cast<std::int64_t>(hidden)}),
      cpu_resources->workspace, 0, bytes.value());
  auto prepared = std::make_shared<PreparedCpuFloat32Gemma4Embedding>(
      PreparedCpuFloat32Gemma4Embedding::BorrowedTokenIds{},
      std::span<const std::int64_t>(cpu_resources->packed_tokens)
          .first(packed_token_count),
      first->token_embedding(),
      ModelExecutionTensorBinding::output(packed_output),
      model->config().vocabulary_size, hidden);
  return {std::move(round), hidden, packed_token_count,
          std::move(workspace_use), std::move(prepared)};
}

// Executes, publishes, and scatters one prepared packed embedding in order.
void Gemma4DensePhysicalExecutor::Impl::execute_cpu_packed_embedding(
    PreparedPackedEmbedding prepared) {
  const auto members = prepared.round.members;
  wait_while(hold_before_packed_execution);
  set_test_members(members, Gemma4DensePhysicalTestStage::Executing);
  wait_while(hold_inside_packed_execution);
  PendingModelOperation packed_operation{
      members.front().pending.sequence, members.front().pending.unit_identity,
      OperationKind::Gemma4Embedding,
      Gemma4EmbeddingRequest{std::move(prepared.prepared)}};
  auto submission = Gemma4M17OperationSubmission::prepare(
      {next_group_identity++}, std::move(packed_operation));
  auto publication = submission.take_publication();
  if (cpu_planned_admission_failed(
          admit_cpu_provider(*producer, submission.group())))
    throw std::runtime_error("packed M17 embedding admission failed");
  ++prepared.round.outcome->observation.submissions;
  CpuCompletionRecord completion;
  if (wait_take_cpu_provider_completion(*producer, completion) !=
      CpuCompletionTakeStatus::Taken)
    ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
  Gemma4M17PublishedOperation published;
  publication.publish_and_acknowledge(*producer, completion, published);
  ++prepared.round.outcome->observation.completions;
  set_test_members(members, Gemma4DensePhysicalTestStage::Executed);
  wait_while(hold_after_packed_execution);
  std::size_t captured_offset = 0;
  for (const auto &member : members) {
    set_test_stage(
        ModelExecutionRequestId{member.serving.operation.request.value},
        Gemma4DensePhysicalTestStage::DeliveryInProgress);
    const auto &request =
        std::get<Gemma4EmbeddingRequest>(member.pending.payload);
    const auto destination = request.prepared->output().tensor();
    const auto offset =
        static_cast<std::size_t>(member.serving.packed_row_begin) *
        prepared.hidden_width * activation_element_bytes;
    const auto member_bytes =
        static_cast<std::size_t>(member.serving.packed_row_count) *
        prepared.hidden_width * activation_element_bytes;
    std::memcpy(destination.storage()->host_ptr() + destination.offset_bytes(),
                workspace->host_ptr() + offset, member_bytes);
    if (prepared.round.capture_embedding_output) {
      const auto member_elements =
          static_cast<std::size_t>(member.serving.packed_row_count) *
          prepared.hidden_width;
      if (captured_offset >
              prepared.round.outcome->embedding_output_rows.size() ||
          member_elements >
              prepared.round.outcome->embedding_output_rows.size() -
                  captured_offset)
        process_fatal_invariant("dense Gemma 4 embedding capture capacity");
      auto rows = std::span(prepared.round.outcome->embedding_output_rows)
                      .subspan(captured_offset, member_elements);
      const auto source = ModelExecutionTensorBinding::input(destination);
      load_cpu_activation_range(source, 0, rows);
      prepared.round.outcome->embedding.push_back({member.serving, rows});
      captured_offset += member_elements;
    }
    prepared.round.outcome->results.emplace_back(
        Gemma4EmbeddingResult{destination});
    set_test_stage(
        ModelExecutionRequestId{member.serving.operation.request.value},
        Gemma4DensePhysicalTestStage::Delivered);
    wait_while(hold_between_member_delivery);
  }
  prepared.round.outcome->observation.packed_embedding_batches = 1;
  prepared.round.outcome->observation.packed_embedding_members = members.size();
  prepared.round.outcome->observation.packed_embedding_rows =
      prepared.packed_token_count;
  prepared.round.outcome->observation.multi_member_batches = members.size() > 1;
  prepared.round.outcome->observation.physical_packed_invocations = 1;
  prepared.round.outcome->observation.bind(
      prepared.round.observation_association);
}

// Projects a validated non-embedding round into one CPU physical context.
Gemma4DensePhysicalExecutor::Impl::PreparedCpuOperationBatch
Gemma4DensePhysicalExecutor::Impl::prepare_cpu_operation_batch(
    ValidatedPhysicalRound round) {
  std::vector<ServingDeviceRoundMember> serving;
  serving.reserve(round.members.size());
  for (const auto &member : round.members)
    serving.push_back(member.serving);
  auto semantic = PhysicalGemmSemantic::FfnProjection;
  if (round.members.front().pending.kind ==
      OperationKind::Gemma4PagedAttentionEnvelope)
    semantic = PhysicalGemmSemantic::AttentionProjection;
  else if (round.members.front().pending.kind ==
           OperationKind::Gemma4Finalization)
    semantic = PhysicalGemmSemantic::FinalProjection;
  return {std::move(round), std::move(serving), {}, semantic};
}

// Executes one compatible multi-member operation through its packed M17 path.
Gemma4DensePhysicalExecutor::Impl::PackedCpuOperation
Gemma4DensePhysicalExecutor::Impl::execute_packed_cpu_operation(
    std::span<const Gemma4DensePhysicalMember> members) {
  PackedCpuOperation packed;
  if (members.size() <= 1)
    return packed;
  switch (members.front().pending.kind) {
  case OperationKind::DenseFfn: {
    std::vector<DenseFfnRequest> requests;
    for (const auto &member : members)
      requests.push_back(std::get<DenseFfnRequest>(member.pending.payload));
    validate_m17_packed_storage(requests);
    packed.results = execute_m17_ffn_batch(*producer, next_group_identity,
                                           requests, packed.gemm_jobs);
    break;
  }
  case OperationKind::Gemma4Finalization: {
    std::vector<Gemma4FinalizationRequest> requests;
    for (const auto &member : members)
      requests.push_back(
          std::get<Gemma4FinalizationRequest>(member.pending.payload));
    validate_m17_packed_storage(requests);
    packed.results = execute_m17_finalization_batch(
        *producer, next_group_identity, requests, packed.gemm_jobs);
    break;
  }
  case OperationKind::Gemma4PleConditioning: {
    std::vector<Gemma4PleConditioningRequest> requests;
    for (const auto &member : members)
      requests.push_back(
          std::get<Gemma4PleConditioningRequest>(member.pending.payload));
    validate_m17_packed_storage(requests);
    packed.results = execute_m17_ple_conditioning_batch(
        *producer, next_group_identity, requests, packed.gemm_jobs);
    break;
  }
  case OperationKind::Gemma4Ple: {
    std::vector<Gemma4PleRequest> requests;
    for (const auto &member : members)
      requests.push_back(std::get<Gemma4PleRequest>(member.pending.payload));
    validate_m17_packed_storage(requests);
    packed.results = execute_m17_ple_batch(*producer, next_group_identity,
                                           requests, packed.gemm_jobs);
    break;
  }
  case OperationKind::Gemma4PagedAttentionEnvelope: {
    std::vector<Gemma4PagedAttentionEnvelopeRequest> requests;
    for (const auto &member : members)
      requests.push_back(std::get<Gemma4PagedAttentionEnvelopeRequest>(
          member.pending.payload));
    validate_m17_packed_storage(requests);
    packed.results = execute_m17_attention_batch(
        *producer, next_group_identity, requests, packed.attention_tiles,
        packed.attention_reductions, packed.gemm_jobs);
    break;
  }
  default:
    break;
  }
  return packed;
}

// Executes one member through the established packed, typed M17, or generic
// route.
Gemma4DensePhysicalExecutor::Impl::CpuMemberOperation
Gemma4DensePhysicalExecutor::Impl::execute_cpu_member_operation(
    const PendingModelOperation &pending,
    std::optional<ModelOperationResultPayload> packed_result,
    bool retain_packed_counters, const PackedCpuOperation &packed) {
  CpuMemberOperation executed{pending.kind};
  if (packed_result) {
    executed.result = std::move(*packed_result);
    if (retain_packed_counters) {
      executed.gemm_jobs = packed.gemm_jobs;
      executed.attention_tiles = packed.attention_tiles;
      executed.attention_reductions = packed.attention_reductions;
    }
  } else if (pending.kind == OperationKind::Gemma4PagedAttentionEnvelope) {
    executed.result = execute_m17_attention(
        *producer, next_group_identity,
        std::get<Gemma4PagedAttentionEnvelopeRequest>(pending.payload),
        executed.attention_tiles, executed.attention_reductions,
        executed.gemm_jobs);
  } else if (pending.kind == OperationKind::DenseFfn) {
    executed.result = execute_m17_ffn(
        *producer, next_group_identity,
        std::get<DenseFfnRequest>(pending.payload), executed.gemm_jobs);
  } else if (pending.kind == OperationKind::Gemma4Finalization) {
    executed.result = execute_m17_finalization(
        *producer, next_group_identity,
        std::get<Gemma4FinalizationRequest>(pending.payload),
        executed.gemm_jobs);
  } else if (pending.kind == OperationKind::Gemma4Ple) {
    executed.result = execute_m17_ple(
        *producer, next_group_identity,
        std::get<Gemma4PleRequest>(pending.payload), executed.gemm_jobs);
  } else if (pending.kind == OperationKind::Gemma4PleConditioning) {
    executed.result = execute_m17_ple_conditioning(
        *producer, next_group_identity,
        std::get<Gemma4PleConditioningRequest>(pending.payload),
        executed.gemm_jobs);
  } else {
    auto submission =
        Gemma4M17OperationSubmission::prepare({next_group_identity++}, pending);
    const auto attribution = submission.attribution();
    auto publication = submission.take_publication();
    if (cpu_planned_admission_failed(
            admit_cpu_provider(*producer, submission.group())))
      throw std::runtime_error("M17 Gemma 4 operation admission failed");
    CpuCompletionRecord completion;
    if (wait_take_cpu_provider_completion(*producer, completion) !=
        CpuCompletionTakeStatus::Taken)
      ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
    Gemma4M17PublishedOperation published;
    publication.publish_and_acknowledge(*producer, completion, published);
    executed.result = std::move(published.result);
    executed.kind = attribution.kind;
  }
  return executed;
}

// Executes every member under one call-scoped physical context in result order.
Gemma4DensePhysicalExecutor::Impl::CompletedCpuOperationBatch
Gemma4DensePhysicalExecutor::Impl::execute_cpu_operation_batch(
    PreparedCpuOperationBatch prepared) {
  const auto members = prepared.round.members;
  M17GemmTestHook gemm_hook{&test_mutex, &test_condition, &hold_inside_m17_gemm,
                            &m17_gemm_waiting};
  M17GemmTestHookScope gemm_scope(gemm_hook);
  Gemma4PhysicalExecutionContext context{&ready,
                                         batcher,
                                         &identities,
                                         model_package_identity,
                                         prepared.semantic,
                                         prepared.serving,
                                         limits.max_batch_members,
                                         maximum_rows,
                                         limits.max_gemm_roots,
                                         &prepared.provider_metrics,
                                         &test_mutex,
                                         &test_condition,
                                         &hold_before_physical_admission,
                                         &physical_admission_waiting,
                                         &backpressure_count};
  Gemma4PhysicalContextScope context_scope(context);
  auto packed = execute_packed_cpu_operation(members);
  if (packed.results) {
    const auto projections = projection_count(
        members.front().pending.kind, prepared.round.outcome->observation);
    prepared.round.outcome->observation.packed_gemm_batches += projections;
    prepared.round.outcome->observation.packed_gemm_members +=
        projections * members.size();
    prepared.round.outcome->observation.packed_gemm_rows +=
        projections * static_cast<std::uint64_t>(std::accumulate(
                          members.begin(), members.end(), std::size_t{0},
                          [](std::size_t rows, const auto &member) {
                            return rows + static_cast<std::size_t>(
                                              member.serving.packed_row_count);
                          }));
  }
  for (std::size_t index = 0; index < members.size(); ++index) {
    context.members =
        std::span<const ServingDeviceRoundMember>(prepared.serving)
            .subspan(index, 1);
    const auto &pending = members[index].pending;
    std::optional<ModelOperationResultPayload> packed_result;
    if (packed.results)
      packed_result.emplace(std::move((*packed.results)[index]));
    auto executed = execute_cpu_member_operation(
        pending, std::move(packed_result), index == 0, packed);
    ++prepared.round.outcome->observation.submissions;
    prepared.round.outcome->observation.gemm_n_jobs += executed.gemm_jobs;
    prepared.round.outcome->observation.attention_tiles +=
        executed.attention_tiles;
    prepared.round.outcome->observation.attention_reductions +=
        executed.attention_reductions;
    record_operation(executed.kind, prepared.round.outcome->observation);
    prepared.round.outcome->results.push_back(std::move(executed.result));
  }
  return {std::move(prepared.round), prepared.provider_metrics};
}

// Finalizes provider counters, delivery stage, and the exact round observation.
void Gemma4DensePhysicalExecutor::Impl::finalize_cpu_operation_batch(
    CompletedCpuOperationBatch completed) {
  auto &observation = completed.round.outcome->observation;
  observation.provider_publications = completed.provider_metrics.publications;
  observation.provider_claims = completed.provider_metrics.claims;
  observation.provider_multi_member_claims =
      completed.provider_metrics.multi_member_claims;
  observation.provider_deliveries = completed.provider_metrics.deliveries;
  observation.provider_backpressure_retries =
      completed.provider_metrics.backpressure_retries;
  set_test_members(completed.round.members,
                   Gemma4DensePhysicalTestStage::Delivered);
  observation.bind(completed.round.observation_association);
}

// Routes one complete physical round without owning service or coroutine
// settlement.
Gemma4DensePhysicalRoundResult Gemma4DensePhysicalExecutor::execute(
    std::span<const Gemma4DensePhysicalMember> members,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    Gemma4DensePhysicalObservationAssociation observation_association,
    bool capture_embedding_output) {
  Gemma4DensePhysicalRoundResult outcome;
  outcome.results.reserve(impl_->limits.max_batch_members);
  outcome.embedding.reserve(impl_->limits.max_batch_members);
  if (capture_embedding_output) {
    const auto elements = checked::try_multiply(
        impl_->limits.max_packed_rows, impl_->model->config().hidden_width);
    if (!elements)
      throw std::runtime_error("dense Gemma 4 embedding capture overflow");
    outcome.embedding_output_rows.resize(elements.value());
  }
  execute_into(members, std::move(runtime), observation_association, outcome,
               capture_embedding_output);
  return outcome;
}

void Gemma4DensePhysicalExecutor::execute_into(
    std::span<const Gemma4DensePhysicalMember> members,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    Gemma4DensePhysicalObservationAssociation observation_association,
    Gemma4DensePhysicalRoundResult &outcome, bool capture_embedding_output) {
  auto round = impl_->validate_round(
      members, std::move(runtime), observation_association, outcome,
      capture_embedding_output, observation_association.executor_ == this);
#ifdef VULFORMER_ENABLE_VULKAN
  if (impl_->vulkan_backend) {
    impl_->execute_vulkan_round(std::move(round));
    return;
  }
#endif
  if (round.members.front().pending.kind == OperationKind::Gemma4Embedding) {
    impl_->execute_cpu_packed_embedding(
        impl_->prepare_cpu_packed_embedding(std::move(round)));
    return;
  }
  impl_->finalize_cpu_operation_batch(impl_->execute_cpu_operation_batch(
      impl_->prepare_cpu_operation_batch(std::move(round))));
}

#ifdef VULFORMER_ENABLE_VULKAN
Gemma4DenseDeferredPhysicalResult Gemma4DensePhysicalExecutor::resume(
    std::span<const Gemma4DensePhysicalMember> members,
    std::span<const ProviderReadyRoute> ready,
    Gemma4DensePhysicalObservationAssociation observation_association) {
  Gemma4DenseDeferredPhysicalResult outcome;
  prepare_deferred_result(outcome);
  resume_into(members, ready, observation_association, outcome);
  return outcome;
}

void Gemma4DensePhysicalExecutor::resume_into(
    std::span<const Gemma4DensePhysicalMember> members,
    std::span<const ProviderReadyRoute> ready,
    Gemma4DensePhysicalObservationAssociation observation_association,
    Gemma4DenseDeferredPhysicalResult &outcome) {
  if (!impl_->vulkan_backend || members.empty() ||
      members.size() != ready.size() ||
      observation_association.executor_ != this ||
      outcome.results.capacity() < members.size() ||
      outcome.cancelled.capacity() < members.size() ||
      outcome.provider_dispositions.capacity() < members.size())
    ::vulformer::process_fatal_invariant("gemma4 dense physical execution invariant");
  outcome.clear();
  outcome.provider_dispositions.resize(members.size());
  // The retained compatible cohort owns one provider resume, so its
  // post-attention GEMMs keep the same physical M as pre-attention.
  impl_->vulkan_backend->resume_layer_batch(ready,
                                             outcome.provider_dispositions);
  for (std::size_t index = 0; index < members.size(); ++index) {
    const bool cancelled =
        outcome.provider_dispositions[index] ==
        TransformerVulkanLayerResume::Cancelled;
    outcome.cancelled.push_back(cancelled);
    if (cancelled) {
      outcome.results.emplace_back();
      continue;
    }
    const auto &request = std::get<Gemma4PagedAttentionEnvelopeRequest>(
        members[index].pending.payload);
    outcome.results.emplace_back(Gemma4PagedAttentionEnvelopeResult{
        request.prepared->output().tensor()});
    ++outcome.observation.completions;
  }
  const auto snapshot = impl_->vulkan_backend->snapshot();
  outcome.observation.vulkan_selector_rounds = snapshot.selector_rounds;
  outcome.observation.vulkan_selector_multi_member_rounds =
      snapshot.selector_multi_member_rounds;
  outcome.observation.committed_page_h2d_operations =
      snapshot.committed_page_h2d_operations;
  outcome.observation.committed_page_h2d_bytes =
      snapshot.committed_page_h2d_bytes;
  outcome.observation.bind(observation_association);
}

void Gemma4DensePhysicalExecutor::resume_evaluation_into(
    std::span<const Gemma4DensePhysicalMember> members,
    std::span<const ProviderReadyRoute> ready,
    std::span<const ProviderSubmissionIdentity> submissions,
    const std::shared_ptr<CpuAsyncExecutionRuntime> &runtime,
    Gemma4DensePhysicalObservationAssociation observation_association,
    Gemma4DenseDeferredPhysicalResult &outcome) {
  resume_into(members, ready, observation_association, outcome);
  const bool aggregate_decode =
      std::all_of(members.begin(), members.end(),
                  [](const auto &member) {
                    return member.gpu_greedy_selection &&
                           !member.evaluation_layers.empty() &&
                           member.evaluation_operations.size() ==
                               member.evaluation_layers.size() + 2 &&
                           member.evaluation_final_output;
                  }) &&
      std::all_of(submissions.begin(), submissions.end(),
                  [&](const auto submission) {
                    return impl_->vulkan_backend->is_decode_cohort_submission(
                        submission);
                  }) &&
      std::all_of(
          outcome.provider_dispositions.begin(),
          outcome.provider_dispositions.end(), [](const auto disposition) {
            return disposition == TransformerVulkanLayerResume::Completed;
          });
  std::vector<std::optional<std::int64_t>> selected_tokens;
  if (aggregate_decode) {
    std::vector<TransformerVulkanDecodeCohortMember> cohort_members;
    cohort_members.reserve(members.size());
    std::uint64_t first_group = 1;
    for (const auto &member : members) {
      cohort_members.push_back({member.evaluation_layers,
                                member.evaluation_operations,
                                member.evaluation_final_output, runtime,
                                CpuExecutionGroupIdentity{first_group}, member.gpu_greedy_selection});
      const auto next_group = checked::try_add(
          first_group,
          static_cast<std::uint64_t>(member.evaluation_layers.size()));
      if (!next_group)
        process_fatal_invariant(
            "dense Gemma 4 aggregate group identity overflows");
      first_group = next_group.value();
    }
    selected_tokens = impl_->vulkan_backend->complete_decode_cohort_evaluation(
        DecodeCohortTicket(std::span<const TransformerVulkanDecodeCohortMember>(
            cohort_members), std::all_of(members.begin(), members.end(),
                [](const auto &member) { return member.sampling_row_only; })));
    if (selected_tokens.size() != members.size())
      process_fatal_invariant("dense Gemma 4 aggregate decode count");
  }
  outcome.selected_tokens.reserve(members.size());
  outcome.aggregate_decode_completed.reserve(members.size());
  for (std::size_t index = 0; index < members.size(); ++index) {
    outcome.selected_tokens.push_back(aggregate_decode
                                          ? selected_tokens[index]
                                          : std::optional<std::int64_t>{});
    outcome.aggregate_decode_completed.push_back(
        static_cast<std::uint8_t>(aggregate_decode));
  }
}

#endif

void Gemma4DensePhysicalExecutor::prepare_round_result(
    Gemma4DensePhysicalRoundResult &outcome) const {
  outcome.results.reserve(impl_->limits.max_batch_members);
  outcome.selected_tokens.reserve(impl_->limits.max_batch_members);
  outcome.aggregate_decode_completed.reserve(impl_->limits.max_batch_members);
  outcome.embedding.reserve(impl_->limits.max_batch_members);
  const auto elements = checked::try_multiply(
      impl_->limits.max_packed_rows, impl_->model->config().hidden_width);
  if (!elements)
    throw std::runtime_error("dense Gemma 4 embedding capture overflow");
  outcome.embedding_output_rows.resize(elements.value());
  outcome.clear();
}

#ifdef VULFORMER_ENABLE_VULKAN
void Gemma4DensePhysicalExecutor::prepare_deferred_result(
    Gemma4DenseDeferredPhysicalResult &outcome) const {
  outcome.results.reserve(impl_->limits.max_batch_members);
  outcome.selected_tokens.reserve(impl_->limits.max_batch_members);
  outcome.aggregate_decode_completed.reserve(
      impl_->limits.max_batch_members);
  outcome.cancelled.reserve(impl_->limits.max_batch_members);
  outcome.provider_dispositions.reserve(impl_->limits.max_batch_members);
  outcome.clear();
}
#endif

CpuPhysicalBatcherSnapshot
Gemma4DensePhysicalExecutor::batcher_snapshot() const noexcept {
  return impl_->batcher ? impl_->batcher->snapshot()
                        : CpuPhysicalBatcherSnapshot{};
}
std::size_t
Gemma4DensePhysicalExecutor::shared_workspace_capacity_bytes() const noexcept {
  return impl_->workspace ? impl_->workspace->capacity_bytes() : 0;
}
std::size_t Gemma4DensePhysicalExecutor::maximum_packed_rows() const noexcept {
  return impl_->maximum_rows;
}
std::size_t
Gemma4DensePhysicalExecutor::current_workspace_bytes() const noexcept {
  return impl_->current_workspace_bytes.load(std::memory_order_acquire);
}
std::size_t
Gemma4DensePhysicalExecutor::workspace_high_water_bytes() const noexcept {
  return impl_->workspace_high_water_bytes.load(std::memory_order_acquire);
}
std::size_t Gemma4DensePhysicalExecutor::ready_count() const noexcept {
  return impl_->ready.ready_count();
}
std::size_t
Gemma4DensePhysicalExecutor::outstanding_claim_count() const noexcept {
  return impl_->ready.outstanding_claims();
}

#define VULFORMER_GEMMA4_PHYSICAL_HOLD(Method, Field)                          \
  void Gemma4DensePhysicalExecutor::Method(bool hold) {                        \
    std::lock_guard lock(impl_->test_mutex);                                   \
    impl_->Field = hold;                                                       \
    impl_->test_condition.notify_all();                                        \
  }
VULFORMER_GEMMA4_PHYSICAL_HOLD(test_hold_before_packed_execution,
                               hold_before_packed_execution)
VULFORMER_GEMMA4_PHYSICAL_HOLD(test_hold_inside_packed_execution,
                               hold_inside_packed_execution)
VULFORMER_GEMMA4_PHYSICAL_HOLD(test_hold_after_packed_execution,
                               hold_after_packed_execution)
VULFORMER_GEMMA4_PHYSICAL_HOLD(test_hold_between_member_delivery,
                               hold_between_member_delivery)
VULFORMER_GEMMA4_PHYSICAL_HOLD(test_hold_inside_m17_gemm, hold_inside_m17_gemm)
VULFORMER_GEMMA4_PHYSICAL_HOLD(test_hold_before_physical_admission,
                               hold_before_physical_admission)
#undef VULFORMER_GEMMA4_PHYSICAL_HOLD

bool Gemma4DensePhysicalExecutor::test_wait_inside_m17_gemm() {
  std::unique_lock lock(impl_->test_mutex);
  return impl_->test_condition.wait_for(
      lock, std::chrono::seconds(10), [&] { return impl_->m17_gemm_waiting; });
}
bool Gemma4DensePhysicalExecutor::test_wait_before_physical_admission() {
  std::unique_lock lock(impl_->test_mutex);
  return impl_->test_condition.wait_for(lock, std::chrono::seconds(10), [&] {
    return impl_->physical_admission_waiting;
  });
}
bool Gemma4DensePhysicalExecutor::test_wait_for_stage(
    ModelExecutionRequestId request, Gemma4DensePhysicalTestStage stage) {
  std::unique_lock lock(impl_->test_mutex);
  return impl_->test_condition.wait_for(lock, std::chrono::seconds(10), [&] {
    return std::any_of(impl_->test_stages.begin(), impl_->test_stages.end(),
                       [&](const auto &entry) {
                         return entry.first == request && entry.second == stage;
                       });
  });
}
// Failure-only O(M) observation of M current test members. Try the metadata
// lock once; never wait behind the very test interlock being diagnosed. Stderr
// formatting is intentionally confined to this failure observation.
void Gemma4DensePhysicalExecutor::test_report_stall() const noexcept {
  std::unique_lock lock(impl_->test_mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    std::fprintf(stderr, "GEMMA4_TEST_STALL physical_metadata=unavailable\n");
    return;
  }
  std::fprintf(stderr,
               "GEMMA4_TEST_STALL physical_workspace_bytes=%zu "
               "hold_before=%d hold_inside=%d hold_after=%d "
               "hold_between_delivery=%d hold_m17=%d m17_waiting=%d "
               "hold_admission=%d admission_waiting=%d\n",
               current_workspace_bytes(), impl_->hold_before_packed_execution,
               impl_->hold_inside_packed_execution,
               impl_->hold_after_packed_execution,
               impl_->hold_between_member_delivery, impl_->hold_inside_m17_gemm,
               impl_->m17_gemm_waiting, impl_->hold_before_physical_admission,
               impl_->physical_admission_waiting);
  for (const auto &[request, stage] : impl_->test_stages)
    std::fprintf(stderr, "GEMMA4_TEST_STALL physical_request=%llu stage=%u\n",
                 static_cast<unsigned long long>(request.raw_id()),
                 static_cast<unsigned>(stage));
}

bool Gemma4DensePhysicalExecutor::test_wait_for_workspace_use() {
  std::unique_lock lock(impl_->test_mutex);
  return impl_->test_condition.wait_for(lock, std::chrono::seconds(10), [&] {
    return impl_->current_workspace_bytes.load(std::memory_order_acquire) != 0;
  });
}
bool Gemma4DensePhysicalExecutor::test_wait_for_backpressure(
    std::uint64_t count) {
  std::unique_lock lock(impl_->test_mutex);
  return impl_->test_condition.wait_for(lock, std::chrono::seconds(10), [&] {
    return impl_->backpressure_count.load(std::memory_order_acquire) >= count;
  });
}
std::optional<Gemma4DensePhysicalTestStage>
Gemma4DensePhysicalExecutor::test_stage(ModelExecutionRequestId request) const {
  std::lock_guard lock(impl_->test_mutex);
  for (const auto &entry : impl_->test_stages)
    if (entry.first == request)
      return entry.second;
  return std::nullopt;
}
std::uint64_t
Gemma4DensePhysicalExecutor::test_backpressure_count() const noexcept {
  return impl_->backpressure_count.load(std::memory_order_acquire);
}

} // namespace vulformer
