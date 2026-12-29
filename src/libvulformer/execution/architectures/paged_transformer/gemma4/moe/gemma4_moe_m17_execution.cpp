#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/paged_transformer/gemma4/moe/gemma4_moe_m17_execution.hpp"
#include "core/checked/checked.hpp"
#include "execution/architectures/paged_transformer/common/prepared_decode_cohort.hpp"

#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_embedding_finalization.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_expert_routes.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_float32_gemma4_ple_conditioning.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#include "execution/cpu_provider/cpu_packed_physical_gemm.hpp"
#include "execution/cpu_provider/cpu_paged_cached_attention_runnables.hpp"
#include "execution/cpu_provider/cpu_prepared_gemm_runnables.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"
#include "execution/cpu_provider/cpu_rotary.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/physical_operation/compiled_program_contract.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "tensor_arena.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <coroutine>
#include <cstring>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <variant>

namespace vulformer {
namespace {

// Access bindings whose weight, merge, or final-logit contract stays Float32.
const float *read_float32(const ModelExecutionTensorBinding &binding) noexcept {
  return reinterpret_cast<const float *>(
      std::as_const(*binding.tensor().storage()).host_ptr() +
      binding.tensor().offset_bytes());
}

float *write_float32(const ModelExecutionTensorBinding &binding) noexcept {
  return reinterpret_cast<float *>(binding.tensor().storage()->host_ptr() +
                                   binding.tensor().offset_bytes());
}

// Materialize a typed activation range as Float32 for bounded observation.
void assign_activation(std::vector<float> &destination,
                       const ModelExecutionTensorBinding &source,
                       std::size_t offset, std::size_t count) {
  destination.resize(count);
  load_cpu_activation_range(source, offset, destination);
}

ModelExecutionTensorBinding
workspace_view(const ModelExecutionTensorBinding &storage,
               std::vector<std::int64_t> shape,
               ModelExecutionTensorBindingRole role) {
  const auto desc = TensorDesc(storage.tensor().desc().dtype, std::move(shape));
  if (desc.byte_size > storage.tensor().desc().byte_size)
    throw std::runtime_error("Gemma4Moe workspace view exceeds preparation");
  TensorHandle tensor(desc, storage.tensor().storage(),
                      storage.tensor().offset_bytes(), desc.byte_size);
  if (role == ModelExecutionTensorBindingRole::Input)
    return ModelExecutionTensorBinding::input(std::move(tensor));
  return ModelExecutionTensorBinding::output(std::move(tensor));
}

std::size_t target_width(std::size_t output_width,
                         std::size_t planned_root_count,
                         std::size_t alignment) {
  if (!output_width || !planned_root_count || !alignment)
    throw std::invalid_argument("invalid Gemma4Moe GEMM split");
  const auto capacity_numerator =
      checked::try_add(output_width, planned_root_count - 1);
  if (!capacity_numerator)
    throw std::runtime_error("Gemma4Moe GEMM split overflows");
  const auto capacity_width = capacity_numerator.value() / planned_root_count;
  const auto minimum = std::max<std::size_t>(64, capacity_width);
  const auto aligned_numerator = checked::try_add(minimum, alignment - 1);
  if (!aligned_numerator)
    throw std::runtime_error("Gemma4Moe GEMM split overflows");
  const auto result =
      checked::try_multiply(aligned_numerator.value() / alignment, alignment);
  if (!result)
    throw std::runtime_error("Gemma4Moe GEMM split overflows");
  return result.value();
}

std::size_t planned_job_count(std::size_t output_width,
                              std::size_t planned_root_count,
                              std::size_t alignment) {
  const auto width = std::min(
      output_width, target_width(output_width, planned_root_count, alignment));
  return (output_width + width - 1) / width;
}

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *what) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error(what);
  return result.value();
}

std::size_t checked_add(std::size_t left, std::size_t right, const char *what) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error(what);
  return result.value();
}

std::size_t
routing_trace_float_requirement(std::size_t rows,
                                const Gemma4MoeResolvedConfig &config) {
  const auto shared = checked_add(
      checked_multiply(config.hidden_width, std::size_t{14},
                       "Gemma4Moe routing trace overflow"),
      checked_add(
          checked_multiply(config.dense_intermediate_width, std::size_t{4},
                           "Gemma4Moe routing trace overflow"),
          checked_add(checked_multiply(config.expert_count, std::size_t{2},
                                       "Gemma4Moe routing trace overflow"),
                      checked_multiply(config.ple_width, std::size_t{2},
                                       "Gemma4Moe routing trace overflow"),
                      "Gemma4Moe routing trace overflow"),
          "Gemma4Moe routing trace overflow"),
      "Gemma4Moe routing trace overflow");
  const auto per_selection = checked_add(
      checked_multiply(config.hidden_width, std::size_t{3},
                       "Gemma4Moe routing trace overflow"),
      checked_multiply(config.moe_intermediate_width, std::size_t{4},
                       "Gemma4Moe routing trace overflow"),
      "Gemma4Moe routing trace overflow");
  const auto floats_per_row_per_layer =
      checked_add(shared,
                  checked_multiply(config.active_expert_count, per_selection,
                                   "Gemma4Moe routing trace overflow"),
                  "Gemma4Moe routing trace overflow");
  return checked_multiply(checked_multiply(rows, config.layer_count,
                                           "Gemma4Moe routing trace overflow"),
                          floats_per_row_per_layer,
                          "Gemma4Moe routing trace overflow");
}

class TestPreparedGemm final : public PreparedGemmImpl {
public:
  TestPreparedGemm(PreparedGemm delegate, Gemma4MoeTestAdmittedWorkGate gate)
      : delegate_(std::move(delegate)), gate_(std::move(gate)) {}
  void execute(const PreparedGemmExecutionRequest &request) const override {
    delegate_.execute(request);
  }
  void execute_n_range(
      const PreparedGemmNRangeExecutionRequest &request) const override {
    if (gate_.entered)
      gate_.entered();
    if (gate_.wait_until_released)
      gate_.wait_until_released();
    delegate_.execute_n_range(request);
  }
  void execute_resident(
      const PreparedGemmResidentExecutionRequest &request) const override {
    delegate_.execute_resident(request);
  }
  int input_dim() const override { return delegate_.input_dim(); }
  int output_dim() const override { return delegate_.output_dim(); }
  GemmBackendKind backend_kind() const override {
    return delegate_.backend_kind();
  }
  const Place &place() const override { return delegate_.place(); }
  const std::string &label() const override { return delegate_.label(); }
  const float *borrowed_weight_data() const noexcept override {
    return delegate_.borrowed_weight_data();
  }
  const float *borrowed_bias_data() const noexcept override {
    return delegate_.borrowed_bias_data();
  }

private:
  PreparedGemm delegate_;
  Gemma4MoeTestAdmittedWorkGate gate_;
};

void rms_norm(const ModelExecutionTensorBinding &input_binding,
              const ModelExecutionTensorBinding &weight,
              const ModelExecutionTensorBinding &result, float epsilon) {
  CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32RmsNorm(
      ModelExecutionTensorBinding::input(input_binding.tensor()), weight,
      result, epsilon, RmsNormWeightKind::Direct));
}

void add(const ModelExecutionTensorBinding &left,
         const ModelExecutionTensorBinding &right,
         const ModelExecutionTensorBinding &result) {
  CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32ResidualAdd(
      ModelExecutionTensorBinding::input(left.tensor()),
      ModelExecutionTensorBinding::input(right.tensor()), result));
}

void direct_rms_norm_last(const ModelExecutionTensorBinding &input,
                          const ModelExecutionTensorBinding &weight,
                          const ModelExecutionTensorBinding &result,
                          float epsilon) {
  const auto heads =
      static_cast<std::size_t>(input.tensor().desc().shape.at(1));
  CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32RmsNorm(
      ModelExecutionTensorBinding::input(input.tensor()), weight, result,
      epsilon, heads));
}

struct LayerWorkspace {
  ModelExecutionTensorBinding input_norm;
  ModelExecutionTensorBinding query;
  ModelExecutionTensorBinding key;
  ModelExecutionTensorBinding value;
  ModelExecutionTensorBinding normalized_query, normalized_key;
  ModelExecutionTensorBinding rotary_query, rotary_key;
  std::optional<CpuFloat32PagedCachedAttentionWorkspace> paged;
  ModelExecutionTensorBinding context;
  ModelExecutionTensorBinding merged;
  ModelExecutionTensorBinding projected, attention_residual;
  ModelExecutionTensorBinding dense_norm;
  ModelExecutionTensorBinding dense_gate, dense_up;
  ModelExecutionTensorBinding dense_activated, dense_product;
  ModelExecutionTensorBinding dense_down, dense_post;
  ModelExecutionTensorBinding router_norm, router_scaled, router_logits;
  ModelExecutionTensorBinding expert_norm;
  ModelExecutionTensorBinding expert_input, expert_gate, expert_up,
      expert_product, expert_down, routed_expert_down;
  ModelExecutionTensorBinding moe_merged, moe_post;
  ModelExecutionTensorBinding hybrid_sum, hybrid_norm, hybrid_residual;
  ModelExecutionTensorBinding ple_gate, ple_activated, ple_product;
  ModelExecutionTensorBinding ple_projected, ple_norm, output;
  std::vector<std::size_t> selected_expert_ids;
  std::vector<float> selected_weights;
  std::vector<float> routing_probabilities;
  std::vector<std::size_t> routing_order;
  std::shared_ptr<Gemma4MoeRoutingLayerTrace> trace;
  std::vector<std::vector<std::size_t>> expert_rows;
};

std::shared_ptr<Gemma4MoeRoutingLayerTrace>
prepared_routing_trace(std::size_t rows,
                       const Gemma4MoeResolvedConfig &config) {
  auto trace = std::make_shared<Gemma4MoeRoutingLayerTrace>();
  trace->hybrid_input.reserve(rows * config.hidden_width);
  trace->attention_result.reserve(rows * config.hidden_width);
  trace->attention_post_norm.reserve(rows * config.hidden_width);
  trace->attention_residual.reserve(rows * config.hidden_width);
  trace->moe_input.reserve(rows * config.hidden_width);
  trace->dense_pre_norm.reserve(rows * config.hidden_width);
  trace->dense_gate.reserve(rows * config.dense_intermediate_width);
  trace->dense_up.reserve(rows * config.dense_intermediate_width);
  trace->dense_activated_gate.reserve(rows * config.dense_intermediate_width);
  trace->dense_product.reserve(rows * config.dense_intermediate_width);
  trace->dense_down.reserve(rows * config.hidden_width);
  trace->dense_post_norm.reserve(rows * config.hidden_width);
  trace->router_input.reserve(rows * config.hidden_width);
  trace->router_norm.reserve(rows * config.hidden_width);
  trace->router_scaled_input.reserve(rows * config.hidden_width);
  trace->router_logits.reserve(rows * config.expert_count);
  trace->routing_probabilities.reserve(rows * config.expert_count);
  trace->selected_expert_ids.reserve(rows * config.active_expert_count);
  trace->selected_weights.reserve(rows * config.active_expert_count);
  trace->per_expert_logical_rows.resize(config.expert_count);
  for (auto &memberships : trace->per_expert_logical_rows)
    memberships.reserve(rows);
  trace->merged_moe_output.reserve(rows * config.hidden_width);
  trace->moe_post_norm.reserve(rows * config.hidden_width);
  trace->hybrid_post_norm.reserve(rows * config.hidden_width);
  trace->ple_gate.reserve(rows * config.ple_width);
  trace->ple_product.reserve(rows * config.ple_width);
  trace->ple_projection.reserve(rows * config.hidden_width);
  trace->ple_post_norm.reserve(rows * config.hidden_width);
  trace->layer_output.reserve(rows * config.hidden_width);
  trace->selections.resize(rows * config.active_expert_count);
  for (auto &selection : trace->selections) {
    selection.expert_input.reserve(config.hidden_width);
    selection.gate_projection.reserve(config.moe_intermediate_width);
    selection.up_projection.reserve(config.moe_intermediate_width);
    selection.activated_gate.reserve(config.moe_intermediate_width);
    selection.gated_product.reserve(config.moe_intermediate_width);
    selection.down_projection.reserve(config.hidden_width);
    selection.weighted_contribution.reserve(config.hidden_width);
  }
  return trace;
}

std::vector<std::vector<std::size_t>>
prepared_expert_rows(std::size_t rows, std::size_t expert_count) {
  std::vector<std::vector<std::size_t>> result(expert_count);
  for (auto &expert : result)
    expert.reserve(rows);
  return result;
}

enum class PreparedGemma4MoeUnitKind { Embedding, Layer, Finalization };

class PreparedGemma4MoeUnitImpl final : public PreparedGemma4MoeUnit {
public:
  PreparedGemma4MoeUnitKind kind = PreparedGemma4MoeUnitKind::Embedding;
  std::size_t index = 0;
  std::size_t rows = 0;
  std::vector<std::int64_t> tokens;
  std::shared_ptr<const Gemma4MoeModelPackage> model;
  std::shared_ptr<const DenseTransformerExecutionModel> cpu_model;
  std::unique_ptr<PreparedCpuFloat32Gemma4Embedding> cpu_embedding;
  std::vector<PreparedGemm> cpu_ple_projections;
  const ModelExecutionTensorBinding *input = nullptr;
  const ModelExecutionTensorBinding *result = nullptr;
  std::shared_ptr<ModelExecutionTensorBinding> owned_result;
  std::shared_ptr<LayerWorkspace> workspace;
  const ModelExecutionTensorBinding *ple_conditioning = nullptr;
  // Retain exactly one provider for the semantic layer until M17 settlement.
  std::variant<std::monostate,
               std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
#ifdef VULFORMER_ENABLE_VULKAN
               ,
               GpuResidentTransformerAttentionPlan
#endif
               >
      attention_plan;
  std::shared_ptr<ModelExecutionTensorBinding> final_norm;
  mutable std::vector<float> embedding_float32;
  mutable std::vector<float> ple_projection_float32;
  std::vector<int> positions;
  ModelExecutionRequestId request_id;
  mutable std::optional<ModelOperationIdentity> bound_operation;

  const ModelExecutionTensorBinding &output() const noexcept override {
    return *result;
  }
  std::size_t unit_index() const noexcept override { return index; }
  std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
  cpu_attention() const {
    const auto *value = std::get_if<
        std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>>(
        &attention_plan);
    if (!value || !*value)
      throw std::logic_error("Gemma 4 MoE layer is not CPU-backed");
    return *value;
  }
#ifdef VULFORMER_ENABLE_VULKAN
  const GpuResidentTransformerAttentionPlan *gpu_attention() const noexcept {
    return std::get_if<GpuResidentTransformerAttentionPlan>(&attention_plan);
  }
#endif
  void bind_operation(ModelOperationIdentity operation) const {
    if (bound_operation && *bound_operation != operation)
      throw std::runtime_error("Gemma 4 MoE operation rebound");
    bound_operation = operation;
  }
  void
  validate_serving_operation(const ServingOperation &operation) const override {
    operation.validate();
    if (!bound_operation || operation.model_operation != *bound_operation ||
        operation.unit_identity.request_id != request_id ||
        operation.unit_identity.unit_index != index)
      throw std::runtime_error("Gemma 4 MoE exact operation mismatch");
  }
  void
  validate_against(const ModelExecutionUnitTensorBindings &bindings) const {
    bindings.validate();
    if (bindings.unit_identity().unit_index != index ||
        !same_model_execution_tensor_view(bindings.output().tensor(),
                                          output().tensor()))
      throw std::runtime_error("Gemma 4 MoE unit binding mismatch");
  }
};

ModelExecutionTask
gemma4_moe_unit_task(std::shared_ptr<const PreparedGemma4MoeUnitImpl> plan) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  const auto result = co_await unit.execute<OperationKind::Gemma4MoeUnit>(
      Gemma4MoeUnitRequest{std::move(plan)});
  co_return unit.finish(result.output);
}

// Family policy supplies projection semantics, splitting and settlement;
// the common CPU weight owner retains the exact source and prepares its GEMM.
std::size_t execute_physical_projection(
    Gemma4MoePhysicalExecutionContext &context,
    std::span<const Gemma4MoePhysicalMember> members,
    std::span<const ModelExecutionTensorBinding> inputs,
    const TransformerWeightParameter &weight,
    const ModelExecutionTensorBinding *bias,
    std::span<const ModelExecutionTensorBinding> outputs,
    PhysicalGemmSemantic semantic, std::size_t alignment,
    Gemma4MoeUnitRoundMetrics &metrics,
    std::optional<std::size_t> expert_id = std::nullopt,
    Gemma4MoeExpertProjection expert_projection =
        Gemma4MoeExpertProjection::Gate) {
  if (members.empty() || members.size() != inputs.size() ||
      members.size() != outputs.size() || !context.batcher)
    throw std::invalid_argument("invalid Gemma 4 MoE physical round");
  const auto k = weight.logical_k();
  const auto n = weight.logical_n();
  const auto width =
      std::min(n, target_width(n, context.max_n_jobs, alignment));
  auto gemm = prepare_transformer_cpu_gemm(weight, bias ? std::optional(*bias)
                                                        : std::nullopt);
  if (context.test_work_gate.entered ||
      context.test_work_gate.wait_until_released) {
    gemm = PreparedGemm(std::make_shared<const TestPreparedGemm>(
        std::move(gemm), context.test_work_gate));
    context.test_work_gate = {};
  }
  PhysicalGemmCompatibilityKey key;
  key.model_package_identity = context.model_package_identity;
  key.execution_unit =
      members.front().serving_operation.unit_identity.unit_index;
  key.semantic = semantic;
  key.k = k;
  key.n = n;
  key.input_dtype =
      physical_gemm_activation_dtype(inputs.front().tensor().desc().dtype);
  key.output_dtype =
      physical_gemm_activation_dtype(outputs.front().tensor().desc().dtype);
  bind_cpu_physical_gemm_weight(weight, key);
  if (bias)
    key.bias = cpu_host_physical_range(*bias);
  key.n_split_alignment = alignment;
  key.target_n_job_width = width;
  key.max_n_jobs = context.max_n_jobs;
  std::uint64_t semantic_identity = 1469598103934665603ULL;
  const auto hash_identity = [&](std::uint64_t value) {
    semantic_identity ^= value;
    semantic_identity *= 1099511628211ULL;
  };
  hash_identity(key.weight.storage_identity);
  hash_identity(key.weight.offset_bytes);
  hash_identity(key.execution_unit);
  hash_identity(static_cast<std::uint64_t>(semantic));
  hash_identity(k);
  hash_identity(n);
  if (bias) {
    hash_identity(key.bias->storage_identity);
    hash_identity(key.bias->offset_bytes);
  }
  key.prepared_semantic_identity = semantic_identity;
  if (!key.prepared_semantic_identity)
    key.prepared_semantic_identity = 1;
  auto backend = std::make_shared<CpuPhysicalGemmBinding>(
      gemm, key.prepared_semantic_identity);
  std::vector<PhysicalGemmOperation> operations;
  operations.reserve(members.size());
  for (std::size_t i = 0; i < members.size(); ++i) {
    const auto &serving = members[i].serving_operation;
    const auto rows = inputs[i].tensor().desc().element_count / k;
    if (!rows || outputs[i].tensor().desc().element_count != rows * n ||
        inputs[i].tensor().desc().dtype !=
            inputs.front().tensor().desc().dtype ||
        outputs[i].tensor().desc().dtype !=
            outputs.front().tensor().desc().dtype ||
        serving.unit_identity.unit_index != key.execution_unit)
      throw std::invalid_argument("incompatible Gemma 4 MoE physical member");
    auto route = std::make_shared<ExactPhysicalGemmCompletionRoute>(serving);
    operations.push_back({serving.request, serving.job, serving.unit_identity,
                          serving.operation, serving.request_epoch, key, rows,
                          cpu_host_physical_range(inputs[i]),
                          cpu_host_physical_range(outputs[i]), backend, route});
  }
  auto claim = context.ready.publish_batch_and_claim(
      std::move(operations), {context.max_members, context.max_packed_rows});
  if (claim.members().size() != members.size())
    throw std::runtime_error("Gemma 4 MoE physical claim member mismatch");
  if (expert_id) {
    const auto claim_members = claim.members();
    bool distinct_requests = claim_members.size() > 1;
    bool different_m = false;
    for (std::size_t i = 0; i < claim_members.size(); ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        if (claim_members[i].operation.request ==
            claim_members[j].operation.request)
          distinct_requests = false;
        if (claim_members[i].operation.rows != claim_members[j].operation.rows)
          different_m = true;
      }
    }
    if (distinct_requests) {
      ++metrics.expert_multi_request_claims;
      if (different_m)
        ++metrics.expert_different_m_claims;
    }
    auto *capture = context.test_expert_claim_capture;
    if (capture && capture->enabled && distinct_requests && different_m &&
        claim_members.size() <= capture->members.size()) {
      capture->expert_id = *expert_id;
      capture->projection = expert_projection;
      capture->semantic = claim.compatibility().semantic;
      capture->captured_members = claim_members.size();
      for (std::size_t i = 0; i < claim_members.size(); ++i) {
        const auto &member = claim_members[i];
        capture->members[i] = {
            ModelExecutionRequestId(member.operation.request.value),
            member.packed_row_begin, member.packed_row_end,
            member.operation.rows};
      }
    }
  }
  context.batcher->prepare(std::move(claim));
  ++metrics.physical_claims;
  metrics.physical_publications += members.size();
  metrics.gemm_n_jobs += (n + width - 1) / width;
  for (const auto &input : inputs)
    metrics.physical_gemm_rows += input.tensor().desc().element_count / k;
  if (members.size() > 1)
    ++metrics.physical_multi_member_claims;
  auto admission = context.batcher->try_admit();
  if (admission == CpuPhysicalBatcherAdmissionStatus::Backpressured)
    admission = context.batcher->wait_admit();
  if (admission != CpuPhysicalBatcherAdmissionStatus::Admitted)
    throw std::runtime_error("Gemma 4 MoE physical execution failed");
  context.batcher->wait_settle();
  ++metrics.admitted_groups;
  ++metrics.completed_groups;
  ++metrics.acknowledged_groups;
  metrics.physical_deliveries += members.size();
  return (n + width - 1) / width;
}

// Owns selected Gemma declarations in allocation order. E04 queries borrow
// this inventory; acquired handles retain storage independently of its
// lifetime. Both concrete banks use the canonical composer and actual
// declaration.
template <class Region>
class Gemma4MoeTensorInventory : public CompiledProgramResourceRequirements {
public:
  static constexpr auto region_count = static_cast<std::size_t>(Region::Count);
  using Bindings =
      std::array<std::optional<ModelExecutionTensorBinding>, region_count>;

  // Retained counts describe activation representation; Float32 scratch is
  // included in total demand without becoming a retained-activation claim.
  void define(Region region, TensorDesc descriptor, bool retained) {
    elements_ = checked_add(elements_, descriptor.element_count,
                            "Gemma4Moe workspace plan overflow");
    if (retained)
      retained_elements_ =
          checked_add(retained_elements_, descriptor.element_count,
                      "Gemma4Moe workspace plan overflow");
    requirements_[static_cast<std::size_t>(region)] =
        CompiledProgramTensorRequirement{std::move(descriptor),
                                         TensorMemoryKind::HostPageable, 0, ""};
    allocation_order_.push_back(region);
  }
  std::size_t tensor_requirement_count() const noexcept override {
    return allocation_order_.size();
  }
  const CompiledProgramTensorRequirement &
  tensor_requirement(std::size_t index) const override {
    return *requirements_.at(
        static_cast<std::size_t>(allocation_order_.at(index)));
  }
  // Compose the frozen host declarations before acquisition or KV mutation.
  std::size_t bytes() const {
    TensorArenaLayout layout;
    append_arena_layout(TensorMemoryKind::HostPageable, layout);
    return layout.bytes();
  }
  std::size_t elements() const noexcept { return elements_; }
  std::size_t retained_elements() const noexcept { return retained_elements_; }
  const TensorDesc &descriptor(Region region) const {
    return requirements_[static_cast<std::size_t>(region)]->allocation;
  }
  // Acquire the selected bank with the same descriptor and physical alignment.
  ModelExecutionTensorBinding acquire(TensorArena &arena, Region region) const {
    const auto &requirement = *requirements_[static_cast<std::size_t>(region)];
    return ModelExecutionTensorBinding::output(
        arena.allocate(requirement.allocation, requirement.alignment_bytes,
                       requirement.label));
  }
  // Omitted regions remain empty; selected regions use their frozen shapes.
  Bindings acquire(TensorArena &arena) const {
    Bindings bindings;
    for (const auto region : allocation_order_)
      bindings[static_cast<std::size_t>(region)].emplace(
          acquire(arena, region));
    return bindings;
  }

private:
  std::array<std::optional<CompiledProgramTensorRequirement>, region_count>
      requirements_;
  // Preserve definition order explicitly; enum ordinals name views and do
  // not independently determine the allocation sequence.
  std::vector<Region> allocation_order_;
  std::size_t elements_ = 0, retained_elements_ = 0;
};

// Convert selected model geometry at the tensor descriptor boundary. Common
// checked narrowing owns representability; this owner supplies its diagnostic.
std::int64_t workspace_dimension(std::size_t value) {
  const auto result = checked::try_narrow<std::int64_t>(value);
  if (!result)
    throw std::overflow_error("Gemma4Moe workspace dimension overflows");
  return result.value();
}

// Owns one layer's selected descriptor inventory. Query and acquisition walk
// the same ordered definitions; alignment belongs exclusively to TensorArena.
// Returned bindings retain their slot storage through every physical consumer.
class Gemma4MoeLayerWorkspaceDefinition {
public:
  enum class Region {
    InputNorm,
    Query,
    Key,
    Value,
    NormalizedQuery,
    NormalizedKey,
    RotaryQuery,
    RotaryKey,
    Partials,
    Maxima,
    Denominators,
    RowMaxima,
    RowDenominators,
    CandidateKeys,
    CandidateValues,
    Context,
    Merged,
    Projected,
    AttentionResidual,
    DenseNorm,
    DenseGate,
    DenseUp,
    DenseActivated,
    DenseProduct,
    DenseDown,
    DensePost,
    RouterNorm,
    RouterScaled,
    RouterLogits,
    ExpertNorm,
    ExpertInput,
    ExpertGate,
    ExpertUp,
    ExpertProduct,
    ExpertDown,
    RoutedDown,
    MoeMerged,
    MoePost,
    HybridSum,
    HybridNorm,
    HybridResidual,
    PleGate,
    PleActivated,
    PleProduct,
    PleProjected,
    PleNorm,
    Output,
    Count
  };

  Gemma4MoeLayerWorkspaceDefinition(const Gemma4MoeResolvedConfig &config,
                                    std::size_t rows, std::size_t tasks,
                                    std::size_t layer,
                                    ActivationStorageMode mode, bool cpu_paged)
      : config_(config), rows_(rows), cpu_paged_(cpu_paged),
        reduced_(mode != ActivationStorageMode::Float32) {
    const auto r = workspace_dimension(rows), t = workspace_dimension(tasks);
    const auto h = workspace_dimension(config.hidden_width);
    const auto qh = workspace_dimension(config.query_heads(layer));
    const auto kh = workspace_dimension(config.kv_heads(layer));
    const auto d = workspace_dimension(config.attention_head_dimension(layer));
    const auto dense = workspace_dimension(config.dense_intermediate_width);
    const auto moe = workspace_dimension(config.moe_intermediate_width);
    const auto experts = workspace_dimension(config.expert_count);
    const auto routed_rows = workspace_dimension(checked_multiply(
        rows, config.active_expert_count, "Gemma4Moe routed rows overflow"));
    const auto activation_dtype = activation_tensor_dtype(mode);
    const auto activation = [&](Region region,
                                std::vector<std::int64_t> shape) {
      inventory_.define(region, TensorDesc(activation_dtype, std::move(shape)),
                        true);
    };
    const auto float32 = [&](Region region, std::vector<std::int64_t> shape) {
      inventory_.define(region, TensorDesc::f32(std::move(shape)), false);
    };
    activation(Region::InputNorm, {r, h});
    activation(Region::Query, {r, qh, d});
    activation(Region::Key, {r, kh, d});
    activation(Region::Value, {r, kh, d});
    activation(Region::NormalizedQuery, {r, qh, d});
    activation(Region::NormalizedKey, {r, kh, d});
    activation(Region::RotaryQuery, {r, qh, d});
    activation(Region::RotaryKey, {r, kh, d});
    // CPU KV still needs these regions with Vulkan projections; GPU KV has
    // no CPU attention consumer and reserves none of them.
    if (cpu_paged) {
      float32(Region::Partials, {t, d});
      float32(Region::Maxima, {t});
      float32(Region::Denominators, {t});
      float32(Region::RowMaxima, {r, qh});
      float32(Region::RowDenominators, {r, qh});
      if (reduced_) {
        float32(Region::CandidateKeys, {r, kh, d});
        float32(Region::CandidateValues, {r, kh, d});
      }
    }
    float32(Region::Context, {r, qh, d});
    activation(Region::Merged, {r, workspace_dimension(checked_multiply(
                                       config.query_heads(layer),
                                       config.attention_head_dimension(layer),
                                       "Gemma4Moe context width overflow"))});
    activation(Region::Projected, {r, h});
    activation(Region::AttentionResidual, {r, h});
    activation(Region::DenseNorm, {r, h});
    activation(Region::DenseGate, {r, dense});
    activation(Region::DenseUp, {r, dense});
    activation(Region::DenseActivated, {r, dense});
    activation(Region::DenseProduct, {r, dense});
    activation(Region::DenseDown, {r, h});
    activation(Region::DensePost, {r, h});
    activation(Region::RouterNorm, {r, h});
    activation(Region::RouterScaled, {r, h});
    activation(Region::RouterLogits, {r, experts});
    activation(Region::ExpertNorm, {r, h});
    activation(Region::ExpertInput, {r, h});
    activation(Region::ExpertGate, {r, moe});
    activation(Region::ExpertUp, {r, moe});
    activation(Region::ExpertProduct, {r, moe});
    activation(Region::ExpertDown, {r, h});
    activation(Region::RoutedDown, {routed_rows, h});
    float32(Region::MoeMerged, {r, h});
    activation(Region::MoePost, {r, h});
    activation(Region::HybridSum, {r, h});
    activation(Region::HybridNorm, {r, h});
    activation(Region::HybridResidual, {r, h});
    if (config.ple_width) {
      const auto ple = workspace_dimension(config.ple_width);
      activation(Region::PleGate, {r, ple});
      activation(Region::PleActivated, {r, ple});
      activation(Region::PleProduct, {r, ple});
      activation(Region::PleProjected, {r, h});
      activation(Region::PleNorm, {r, h});
    }
    activation(Region::Output, {r, h});
  }

  std::size_t bytes() const { return inventory_.bytes(); }
  std::size_t elements() const noexcept { return inventory_.elements(); }
  std::size_t retained_elements() const noexcept {
    return inventory_.retained_elements();
  }

  // Preserve the declared projection-span conversion ceiling; physical
  // batcher conversion allocation remains with its existing owner.
  std::size_t conversion_elements() const {
    if (!reduced_)
      return 0;
    return checked_add(
        checked_add(inventory_.descriptor(Region::Query).element_count,
                    inventory_.descriptor(Region::Key).element_count,
                    "Gemma4Moe conversion scratch overflow"),
        inventory_.descriptor(Region::Value).element_count,
        "Gemma4Moe conversion scratch overflow");
  }

  // Allocate the frozen tensor sequence, then attach bounded routing metadata.
  // The caller supplies an alternating slot whose capacity covers this layout.
  LayerWorkspace acquire(TensorArena &arena, bool capture_routing_trace) const {
    const auto bindings = inventory_.acquire(arena);
    const auto get = [&](Region region) {
      const auto &binding = bindings[static_cast<std::size_t>(region)];
      return binding ? *binding : ModelExecutionTensorBinding{};
    };
    const auto candidate =
        [&](Region region) -> std::optional<ModelExecutionTensorBinding> {
      return reduced_ ? std::optional(get(region)) : std::nullopt;
    };
    const auto routed = checked_multiply(rows_, config_.active_expert_count,
                                         "Gemma4Moe routed rows overflow");
    return {get(Region::InputNorm),
            get(Region::Query),
            get(Region::Key),
            get(Region::Value),
            get(Region::NormalizedQuery),
            get(Region::NormalizedKey),
            get(Region::RotaryQuery),
            get(Region::RotaryKey),
            cpu_paged_
                ? std::optional<CpuFloat32PagedCachedAttentionWorkspace>(
                      CpuFloat32PagedCachedAttentionWorkspace{
                          get(Region::Partials), get(Region::Maxima),
                          get(Region::Denominators), get(Region::RowMaxima),
                          get(Region::RowDenominators),
                          candidate(Region::CandidateKeys),
                          candidate(Region::CandidateValues)})
                : std::nullopt,
            get(Region::Context),
            get(Region::Merged),
            get(Region::Projected),
            get(Region::AttentionResidual),
            get(Region::DenseNorm),
            get(Region::DenseGate),
            get(Region::DenseUp),
            get(Region::DenseActivated),
            get(Region::DenseProduct),
            get(Region::DenseDown),
            get(Region::DensePost),
            get(Region::RouterNorm),
            get(Region::RouterScaled),
            get(Region::RouterLogits),
            get(Region::ExpertNorm),
            get(Region::ExpertInput),
            get(Region::ExpertGate),
            get(Region::ExpertUp),
            get(Region::ExpertProduct),
            get(Region::ExpertDown),
            get(Region::RoutedDown),
            get(Region::MoeMerged),
            get(Region::MoePost),
            get(Region::HybridSum),
            get(Region::HybridNorm),
            get(Region::HybridResidual),
            get(Region::PleGate),
            get(Region::PleActivated),
            get(Region::PleProduct),
            get(Region::PleProjected),
            get(Region::PleNorm),
            get(Region::Output),
            std::vector<std::size_t>(routed),
            std::vector<float>(routed),
            std::vector<float>(config_.expert_count),
            std::vector<std::size_t>(config_.expert_count),
            capture_routing_trace ? prepared_routing_trace(rows_, config_)
                                  : nullptr,
            prepared_expert_rows(rows_, config_.expert_count)};
  }

private:
  // The model outlives this cold definition; acquired bindings independently
  // retain their physical tensor storage after the definition is released.
  const Gemma4MoeResolvedConfig &config_;
  std::size_t rows_;
  bool cpu_paged_, reduced_;
  Gemma4MoeTensorInventory<Region> inventory_;
};

// Owns the four request-global definitions in their actual allocation order.
// Logits remain Float32 while hidden/PLE/norm retain the selected activation.
class Gemma4MoeGlobalWorkspaceDefinition {
public:
  enum class Region { Hidden, Ple, FinalNorm, Logits, Count };
  using Bindings = Gemma4MoeTensorInventory<Region>::Bindings;
  Gemma4MoeGlobalWorkspaceDefinition(const Gemma4MoeResolvedConfig &config,
                                     std::size_t rows,
                                     ActivationStorageMode mode) {
    const auto r = workspace_dimension(rows),
               h = workspace_dimension(config.hidden_width);
    const auto dtype = activation_tensor_dtype(mode);
    inventory_.define(Region::Hidden, TensorDesc(dtype, {r, h}), true);
    if (config.ple_width)
      inventory_.define(
          Region::Ple,
          TensorDesc(dtype, {r, workspace_dimension(config.layer_count),
                             workspace_dimension(config.ple_width)}),
          true);
    inventory_.define(Region::FinalNorm, TensorDesc(dtype, {r, h}), true);
    inventory_.define(
        Region::Logits,
        TensorDesc::f32({r, workspace_dimension(config.vocabulary_size)}),
        false);
  }
  std::size_t bytes() const { return inventory_.bytes(); }
  std::size_t elements() const noexcept { return inventory_.elements(); }
  std::size_t retained_elements() const noexcept {
    return inventory_.retained_elements();
  }
  std::size_t logit_elements() const {
    return descriptor(Region::Logits).element_count;
  }
  const TensorDesc &descriptor(Region region) const {
    return inventory_.descriptor(region);
  }
  // The descriptor is the same value consumed by the requirements query.
  Bindings acquire(TensorArena &arena) const {
    return inventory_.acquire(arena);
  }

private:
  Gemma4MoeTensorInventory<Region> inventory_;
};

// Resolves one step's global and alternating-layer requirements. The component
// acquires their storage only after the caller checks its configured budget.
// Unit bindings retain shared allocations until their last consumer settles.
class Gemma4MoeStepWorkspace {
public:
  Gemma4MoeStepWorkspace(const Gemma4MoeResolvedConfig &config,
                         std::size_t rows, std::span<const std::size_t> tasks,
                         ActivationStorageMode mode, bool cpu_paged,
                         bool cpu_embedding)
      : global_(validated_config(config, rows, tasks, mode), rows, mode),
        mode_(mode) {
    definitions_.reserve(config.layer_count);
    std::size_t maximum_elements = 0, maximum_bytes = 0, maximum_conversion = 0;
    retained_elements_ = global_.retained_elements();
    std::size_t conversion_sum = 0;
    for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
      definitions_.emplace_back(config, rows, tasks[layer], layer, mode,
                                cpu_paged);
      const auto &definition = definitions_.back();
      maximum_elements = std::max(maximum_elements, definition.elements());
      maximum_bytes = std::max(maximum_bytes, definition.bytes());
      maximum_conversion =
          std::max(maximum_conversion, definition.conversion_elements());
      retained_elements_ =
          checked_add(retained_elements_, definition.retained_elements(),
                      "Gemma4Moe activation count overflow");
      conversion_sum =
          checked_add(conversion_sum, definition.conversion_elements(),
                      "Gemma4Moe conversion scratch overflow");
    }
    const auto slots = std::min(config.layer_count, std::size_t{2});
    const auto internal =
        checked_add(global_.elements(),
                    checked_multiply(slots, maximum_elements,
                                     "Gemma4Moe workspace plan overflow"),
                    "Gemma4Moe workspace plan overflow");
    if (cpu_embedding && mode != ActivationStorageMode::Float32 &&
        config.ple_width) {
      embedding_width_ = config.hidden_width;
      ple_conversion_width_ = config.ple_width;
    }
    const auto embedding_conversion =
        checked_add(embedding_width_, ple_conversion_width_,
                    "Gemma4Moe conversion scratch overflow");
    // The caller-owned result may coexist with arena logits at settlement.
    // Conversion spans preserve the existing physical-batcher budget policy.
    plan_ = {global_.elements(),
             maximum_elements,
             slots,
             internal,
             global_.logit_elements(),
             checked_add(checked_add(internal, global_.logit_elements(),
                                     "Gemma4Moe workspace plan overflow"),
                         embedding_conversion,
                         "Gemma4Moe workspace plan overflow"),
             global_.bytes(),
             maximum_bytes,
             checked_add(embedding_conversion, maximum_conversion,
                         "Gemma4Moe conversion scratch overflow")};
    conversion_observation_ =
        checked_add(embedding_conversion, conversion_sum,
                    "Gemma4Moe conversion scratch overflow");
  }
  const Gemma4MoeStepWorkspacePlan &requirements() const noexcept {
    return plan_;
  }
  // Allocate exactly the resolved block sizes. Individual views may share a
  // slot only because the existing sequential protocol preserves predecessor.
  void acquire() {
    TensorArena global_arena(Place::local_cpu(), TensorMemoryKind::HostPageable,
                             plan_.global_byte_capacity);
    globals_.emplace(global_.acquire(global_arena));
    slots_.reserve(plan_.layer_slot_count);
    for (std::size_t slot = 0; slot < plan_.layer_slot_count; ++slot) {
      TensorArena arena(Place::local_cpu(), TensorMemoryKind::HostPageable,
                        plan_.layer_slot_byte_capacity);
      slots_.push_back(arena.storage());
    }
  }
  ModelExecutionTensorBinding
  global(Gemma4MoeGlobalWorkspaceDefinition::Region region) const {
    return *(*globals_)[static_cast<std::size_t>(region)];
  }
  LayerWorkspace layer(std::size_t index, bool capture_routing_trace) {
    TensorArena arena(slots_.at(index % slots_.size()));
    return definitions_.at(index).acquire(arena, capture_routing_trace);
  }
  // These observations are logical per-unit inventories, not physical peak
  // bytes: the shared layer allocations are described by requirements().
  Gemma4MoeActivationStorageObservation observation() const {
    return {
        mode_, retained_elements_,
        checked_multiply(retained_elements_, activation_storage_size(mode_),
                         "Gemma4Moe retained activation byte count overflow"),
        conversion_observation_, global_.logit_elements()};
  }
  // Embedding conversion uses one row at a time. Its actual vectors and
  // budget are resolved here, without reconstructing geometry in the caller.
  void prepare_embedding_conversion(PreparedGemma4MoeUnitImpl &unit) const {
    unit.embedding_float32.resize(embedding_width_);
    unit.ple_projection_float32.resize(ple_conversion_width_);
  }

private:
  // Reject invalid query inputs before descriptor construction. This remains
  // independent of storage acquisition and precedes any KV transaction.
  static const Gemma4MoeResolvedConfig &
  validated_config(const Gemma4MoeResolvedConfig &config, std::size_t rows,
                   std::span<const std::size_t> tasks,
                   ActivationStorageMode mode) {
    if (!rows || tasks.size() != config.layer_count || !config.layer_count ||
        std::any_of(tasks.begin(), tasks.end(),
                    [](std::size_t count) { return count == 0; }))
      throw std::invalid_argument("invalid Gemma4Moe workspace plan");
    if (!valid_activation_storage_mode(mode))
      throw std::invalid_argument("invalid Gemma4Moe activation storage mode");
    return config;
  }
  Gemma4MoeGlobalWorkspaceDefinition global_;
  std::vector<Gemma4MoeLayerWorkspaceDefinition> definitions_;
  ActivationStorageMode mode_;
  Gemma4MoeStepWorkspacePlan plan_;
  std::size_t retained_elements_ = 0, embedding_width_ = 0,
              ple_conversion_width_ = 0, conversion_observation_ = 0;
  std::optional<Gemma4MoeGlobalWorkspaceDefinition::Bindings> globals_;
  std::vector<std::shared_ptr<TensorStorage>> slots_;
};

} // namespace

// Resolve an explicit per-layer task ceiling without allocating storage.
// GPU KV omits host attention and CPU embedding conversion inventories.
// CPU-KV queries remain conservative until the actual execution provider is
// selected.
Gemma4MoeStepWorkspacePlan plan_gemma4_moe_step_workspace(
    const Gemma4MoeResolvedConfig &config, std::size_t rows,
    std::size_t maximum_attention_tasks, ActivationStorageMode storage_mode,
    bool cpu_paged) {
  return Gemma4MoeStepWorkspace(
             config, rows,
             std::vector<std::size_t>(config.layer_count,
                                      maximum_attention_tasks),
             storage_mode, cpu_paged, cpu_paged)
      .requirements();
}

class Gemma4MoeStepPlan::Impl {
public:
  static void
  validate_preflight(const std::shared_ptr<const Gemma4MoeModelPackage> &model,
                     const std::shared_ptr<RequestPagedKvState> &paged,
                     ModelExecutionRequestId request_id,
                     std::span<const std::int64_t> tokens,
                     const Gemma4MoeRoutingTraceObserver &routing_observer) {
    if (!model || !paged || !request_id.is_valid() || tokens.empty() ||
        paged->config().request.value != request_id.raw_id() ||
        !std::cmp_equal(paged->config().layer_count,
                        model->config().layer_count) ||
        paged->config().layer_geometry.size() != model->config().layer_count ||
        paged->committed_tokens() < 0 ||
        static_cast<std::size_t>(paged->committed_tokens()) >
            model->config().maximum_sequence_length ||
        tokens.size() > model->config().maximum_sequence_length -
                            static_cast<std::size_t>(paged->committed_tokens()))
      throw std::invalid_argument("invalid Gemma 4 MoE step plan");
    for (std::size_t layer = 0; layer < model->config().layer_count; ++layer) {
      const auto &actual = paged->config().layer(static_cast<int>(layer));
      if (!std::cmp_equal(actual.kv_head_count,
                          model->config().kv_heads(layer)) ||
          !std::cmp_equal(actual.key_head_dim,
                          model->config().attention_head_dimension(layer)) ||
          !std::cmp_equal(actual.value_head_dim,
                          model->config().attention_head_dimension(layer)))
        throw std::invalid_argument("invalid Gemma 4 MoE step plan");
    }
    for (const auto token : tokens)
      if (token < 0 ||
          static_cast<std::size_t>(token) >= model->config().vocabulary_size)
        throw std::invalid_argument("Gemma 4 MoE token is out of range");
    if (routing_observer.enabled &&
        routing_observer.float_capacity <
            routing_trace_float_requirement(tokens.size(), model->config()))
      throw std::runtime_error("Gemma4Moe routing observer capacity exhausted");
  }

  Impl(std::shared_ptr<const Gemma4MoeModelPackage> model,
       std::shared_ptr<RequestPagedKvState> paged,
       ModelExecutionRequestId request_id, std::vector<std::int64_t> tokens,
       std::size_t tensor_arena_float_capacity,
       const Gemma4MoeRoutingTraceObserver &routing_observer
#ifdef VULFORMER_ENABLE_VULKAN
       ,
       std::shared_ptr<VulkanKvRequestReservation> gpu_reservation,
       std::shared_ptr<TransformerVulkanBackend> selected_backend
#endif
       ,
       std::shared_ptr<const DenseTransformerExecutionModel> cpu_model)
      : model(std::move(model)), paged(std::move(paged)),
        request_id(request_id), rows(tokens.size()) {
    validate_preflight(this->model, this->paged, request_id, tokens,
                       routing_observer);
#ifdef VULFORMER_ENABLE_VULKAN
    gpu_backing = this->paged->config().residency == KvPageResidencyTier::Gpu;
    if (gpu_backing != static_cast<bool>(gpu_reservation) ||
        (gpu_backing && !this->paged->binds_reservation(*gpu_reservation)))
      throw std::invalid_argument("Gemma 4 MoE GPU reservation mismatch");
    this->gpu_reservation = std::move(gpu_reservation);
#else
    if (this->paged->config().residency != KvPageResidencyTier::Cpu)
      throw std::invalid_argument("Gemma 4 MoE step requires CPU KV");
#endif
    const bool cpu_selected = !gpu_backing
#ifdef VULFORMER_ENABLE_VULKAN
                              && !selected_backend
#endif
        ;
    if (cpu_selected) {
      if (!cpu_model)
        cpu_model = adapt_gemma4_moe_for_common_execution(this->model);
      if (cpu_model->model_instance() != this->model->model_instance() ||
          cpu_model->semantic_owner().get() != this->model.get())
        throw std::invalid_argument("Gemma4Moe CPU package authority mismatch");
    } else if (cpu_model) {
      throw std::invalid_argument(
          "Gemma4Moe CPU model supplied to GPU execution");
    }
    positions.resize(rows);
    std::iota(positions.begin(), positions.end(),
              this->paged->committed_tokens());
    std::vector<std::size_t> attention_tasks;
    attention_tasks.reserve(this->model->config().layer_count);
    std::vector<CpuFloat32PagedCachedAttentionConfig> attention_configs;
    attention_configs.reserve(this->model->config().layer_count);
    for (std::size_t layer = 0; layer < this->model->config().layer_count;
         ++layer) {
      const bool sliding = this->model->config().layer_kinds[layer] ==
                           Gemma4MoeAttentionKind::Sliding;
      const CpuFloat32PagedCachedAttentionConfig attention_config{
          static_cast<int>(rows),
          static_cast<int>(this->model->config().query_heads(layer)),
          static_cast<int>(this->model->config().kv_heads(layer)),
          static_cast<int>(
              this->model->config().attention_head_dimension(layer)),
          static_cast<int>(
              this->model->config().attention_head_dimension(layer)),
          sliding ? PagedCachedAttentionVisibility::SlidingCausal
                  : PagedCachedAttentionVisibility::FullCausal,
          sliding ? static_cast<int>(this->model->config().sliding_window) : 0,
          1.0f,
          AttentionScoreTransform::None,
          0.0f,
          this->paged->config().tokens_per_page};
      attention_configs.push_back(attention_config);
      attention_tasks.push_back(paged_cached_attention_task_count(
          attention_config, positions,
          gpu_backing ? this->paged->config().tokens_per_page : 0));
    }
    const auto storage_mode = this->model->activation_storage();
    Gemma4MoeStepWorkspace workspace(this->model->config(), rows,
                                     attention_tasks, storage_mode,
                                     !gpu_backing, cpu_selected);
    const auto &workspace_plan = workspace.requirements();
    if (workspace_plan.internal_float_capacity > tensor_arena_float_capacity)
      throw std::runtime_error("Gemma4Moe tensor workspace capacity exhausted");
    workspace.acquire();
    using GlobalRegion = Gemma4MoeGlobalWorkspaceDefinition::Region;
    hidden = std::make_shared<ModelExecutionTensorBinding>(
        workspace.global(GlobalRegion::Hidden));
    if (this->model->config().ple_width)
      ple_conditioning = std::make_shared<ModelExecutionTensorBinding>(
          workspace.global(GlobalRegion::Ple));
    units.resize(this->model->config().layer_count + 2);
    auto embedding = std::make_shared<PreparedGemma4MoeUnitImpl>();
    embedding->kind = PreparedGemma4MoeUnitKind::Embedding;
    embedding->index = 0;
    embedding->rows = rows;
    embedding->tokens = std::move(tokens);
    embedding->model = this->model;
    embedding->request_id = request_id;
    embedding->result = hidden.get();
    embedding->ple_conditioning = ple_conditioning.get();
    workspace.prepare_embedding_conversion(*embedding);
    embedding->cpu_model = cpu_model;
    if (cpu_selected)
      embedding->cpu_embedding =
          std::make_unique<PreparedCpuFloat32Gemma4Embedding>(
              PreparedCpuFloat32Gemma4Embedding::BorrowedTokenIds{},
              embedding->tokens, cpu_model->global().token_embedding,
              *embedding->result, this->model->config().vocabulary_size,
              this->model->config().hidden_width);
    if (cpu_selected && this->model->config().ple_width) {
      embedding->cpu_ple_projections.reserve(this->model->config().layer_count);
      for (std::size_t layer = 0; layer < this->model->config().layer_count;
           ++layer)
        embedding->cpu_ple_projections.push_back(
            prepare_transformer_cpu_gemm(TransformerWeightParameter(
                cpu_model->layer(layer).ple_conditioning_projection_weight)));
    }
    units[0] = embedding;
    const ModelExecutionTensorBinding *current = hidden.get();
    for (std::size_t layer = 0; layer < this->model->config().layer_count;
         ++layer) {
      auto prepared = std::make_shared<PreparedGemma4MoeUnitImpl>();
      prepared->kind = PreparedGemma4MoeUnitKind::Layer;
      prepared->index = layer + 1;
      prepared->rows = rows;
      prepared->model = this->model;
      prepared->cpu_model = cpu_model;
      prepared->request_id = request_id;
      prepared->input = current;
      prepared->positions = positions;
      prepared->workspace = std::make_shared<LayerWorkspace>(
          workspace.layer(layer, routing_observer.enabled));
      prepared->ple_conditioning = ple_conditioning.get();
      auto &w = *prepared->workspace;
      prepared->result = &w.output;
      units[layer + 1] = prepared;
      current = &w.output;
    }
    auto finalization = std::make_shared<PreparedGemma4MoeUnitImpl>();
    finalization->kind = PreparedGemma4MoeUnitKind::Finalization;
    finalization->index = this->model->config().layer_count + 1;
    finalization->rows = rows;
    finalization->model = this->model;
    finalization->cpu_model = cpu_model;
    finalization->request_id = request_id;
    finalization->input = current;
    finalization->final_norm = std::make_shared<ModelExecutionTensorBinding>(
        workspace.global(GlobalRegion::FinalNorm));
    finalization->owned_result = std::make_shared<ModelExecutionTensorBinding>(
        workspace.global(GlobalRegion::Logits));
    finalization->result = finalization->owned_result.get();
    units[finalization->index] = finalization;
    this->paged->prepare_step(static_cast<int>(rows));
    for (std::size_t layer = 0; layer < this->model->config().layer_count;
         ++layer) {
      auto prepared = std::const_pointer_cast<PreparedGemma4MoeUnitImpl>(
          std::static_pointer_cast<const PreparedGemma4MoeUnitImpl>(
              units[layer + 1]));
      const auto &attention_config = attention_configs[layer];
      auto &w = *prepared->workspace;
      auto authorization =
          this->paged->authorize_prepared_layer(static_cast<int>(layer));
#ifdef VULFORMER_ENABLE_VULKAN
      if (gpu_backing) {
        if (!authorization.binds_reservation(*this->gpu_reservation) ||
            authorization.candidate_end() - authorization.candidate_begin() !=
                static_cast<int>(rows))
          throw std::invalid_argument(
              "Gemma 4 MoE GPU attention geometry mismatch");
        auto reader =
            this->paged->authorize_prepared_layer(static_cast<int>(layer));
        prepared->attention_plan.emplace<GpuResidentTransformerAttentionPlan>(
            GpuResidentTransformerAttentionPlan{
                std::make_shared<RequestPagedKvLayerGrants>(
                    std::move(authorization), std::move(reader),
                    *this->gpu_reservation),
                this->gpu_reservation, attention_config});
      } else
#endif
      {
        prepared->attention_plan =
            std::make_shared<const PreparedCpuFloat32PagedCachedAttention>(
                std::move(authorization), attention_config, positions,
                ModelExecutionTensorBinding::input(w.rotary_query.tensor()),
                ModelExecutionTensorBinding::input(w.rotary_key.tensor()),
                ModelExecutionTensorBinding::input(w.value.tensor()), *w.paged,
                w.context);
      }
    }
    std::vector<PreparedArchitectureSemanticUnit> semantic_units;
    semantic_units.reserve(units.size());
    for (const auto &unit : units) {
      const auto prepared =
          std::static_pointer_cast<const PreparedGemma4MoeUnitImpl>(unit);
      std::optional<ModelExecutionTensorBinding> input;
      if (prepared->input)
        input.emplace(
            ModelExecutionTensorBinding::input(prepared->input->tensor()));
      semantic_units.emplace_back(
          ModelExecutionUnitTensorBindings{{request_id, prepared->index},
                                           std::move(input),
                                           prepared->output()},
          prepared, gemma4_moe_unit_task,
          [prepared](ModelOperationIdentity operation) {
            prepared->bind_operation(operation);
          });
    }
    semantic_program = std::make_unique<PreparedArchitectureSemanticProgram>(
        ModelExecutionUnitSequence(request_id,
                                   this->model->config().layer_count),
        std::move(semantic_units));

    observation = workspace.observation();
  }

  void begin_step() {
    if (transaction.active())
      throw std::logic_error("Gemma4Moe step transaction already active");
    transaction = paged->begin_step(static_cast<int>(rows));
  }
  std::shared_ptr<const Gemma4MoeModelPackage> model;
  std::shared_ptr<RequestPagedKvState> paged;
  bool gpu_backing = false;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<VulkanKvRequestReservation> gpu_reservation;
#endif
  ModelExecutionRequestId request_id;
  std::size_t rows;
  RequestPagedKvStepTransaction transaction;
  std::vector<int> positions;
  std::shared_ptr<ModelExecutionTensorBinding> hidden;
  std::shared_ptr<ModelExecutionTensorBinding> ple_conditioning;
  std::vector<std::shared_ptr<const PreparedGemma4MoeUnit>> units;
  std::unique_ptr<PreparedArchitectureSemanticProgram> semantic_program;
  Gemma4MoeActivationStorageObservation observation;
};

Gemma4MoeStepPlan::Gemma4MoeStepPlan(
    std::shared_ptr<const Gemma4MoeModelPackage> model,
    std::shared_ptr<RequestPagedKvState> paged, ModelExecutionRequestId id,
    std::vector<std::int64_t> tokens, std::size_t tensor_arena_float_capacity,
    const Gemma4MoeRoutingTraceObserver &routing_observer
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    std::shared_ptr<VulkanKvRequestReservation> gpu_reservation,
    std::shared_ptr<TransformerVulkanBackend> selected_backend
#endif
    ,
    std::shared_ptr<const DenseTransformerExecutionModel> cpu_model)
    : impl_(std::make_unique<Impl>(
          std::move(model), std::move(paged), id, std::move(tokens),
          tensor_arena_float_capacity, routing_observer
#ifdef VULFORMER_ENABLE_VULKAN
          ,
          std::move(gpu_reservation), std::move(selected_backend)
#endif
                                          ,
          std::move(cpu_model))) {
}
Gemma4MoeStepPlan::~Gemma4MoeStepPlan() = default;
void Gemma4MoeStepPlan::begin_step() { impl_->begin_step(); }
std::unique_ptr<ModelExecutionRequestRuntimeController>
Gemma4MoeStepPlan::take_request_progression() {
  return impl_->semantic_program->take_progression();
}
const PreparedArchitectureSemanticProgram &
Gemma4MoeStepPlan::semantic_program() const noexcept {
  return *impl_->semantic_program;
}
std::span<const std::shared_ptr<const PreparedGemma4MoeUnit>>
Gemma4MoeStepPlan::prepared_units() const noexcept {
  return impl_->units;
}
#ifdef VULFORMER_ENABLE_VULKAN
std::optional<TransformerVulkanDecodeLayerView>
gemma4_moe_decode_layer_view(const Gemma4MoePhysicalMember &member,
                             std::size_t layer) {
  const auto &prepared = static_cast<const PreparedGemma4MoeUnitImpl &>(
      *member.evaluation_units[layer + 1]);
  const auto *gpu = prepared.gpu_attention();
  return TransformerVulkanDecodeLayerView{
      member.evaluation_operations[layer + 1], layer, prepared.positions,
      gpu ? *gpu : GpuResidentTransformerAttentionPlan{},
      gpu ? nullptr : prepared.cpu_attention()};
}
#endif
void Gemma4MoeStepPlan::validate_commit_preflight() const {
  impl_->transaction.validate_commit_preflight();
}
void Gemma4MoeStepPlan::commit_prevalidated() noexcept {
  impl_->transaction.commit_prevalidated();
}
std::span<const int> Gemma4MoeStepPlan::logical_positions() const noexcept {
  return impl_->positions;
}
const Gemma4MoeActivationStorageObservation &
Gemma4MoeStepPlan::activation_storage_observation() const noexcept {
  return impl_->observation;
}
std::vector<Gemma4MoeRoutingLayerTrace>
Gemma4MoeStepPlan::take_routing_trace() {
  std::vector<Gemma4MoeRoutingLayerTrace> result;
  result.reserve(impl_->model->config().layer_count);
  for (std::size_t unit = 1; unit <= impl_->model->config().layer_count;
       ++unit) {
    const auto prepared =
        std::dynamic_pointer_cast<const PreparedGemma4MoeUnitImpl>(
            impl_->units[unit]);
    if (!prepared || !prepared->workspace || !prepared->workspace->trace)
      throw std::runtime_error("Gemma4Moe routing trace is unavailable");
    result.push_back(std::move(*prepared->workspace->trace));
  }
  return result;
}

namespace {

// Binds one serving-compatible Gemma 4 MoE round to its exact prepared units
// and unit kind without claiming either CPU or Vulkan execution.
struct ValidatedGemma4MoeRound {
  std::span<const Gemma4MoePhysicalMember> members;
  std::vector<std::shared_ptr<const PreparedGemma4MoeUnitImpl>> prepared;
  PreparedGemma4MoeUnitKind kind;
};

// Validates tensor, operation, request, model, and unit associations for every
// member before provider selection or physical publication.
ValidatedGemma4MoeRound validate_gemma4_moe_round(
    std::span<const Gemma4MoePhysicalMember> members,
    const Gemma4MoePhysicalExecutionContext &physical_context) {
  if (members.empty())
    throw std::invalid_argument("empty Gemma 4 MoE unit round");
  std::vector<std::shared_ptr<const PreparedGemma4MoeUnitImpl>> prepared;
  prepared.reserve(members.size());
  for (const auto &member : members) {
    auto typed = std::dynamic_pointer_cast<const PreparedGemma4MoeUnitImpl>(
        member.prepared);
    if (!typed ||
        typed->index !=
            members.front().serving_operation.unit_identity.unit_index)
      throw std::invalid_argument("incompatible Gemma 4 MoE unit round");
    std::optional<ModelExecutionTensorBinding> input;
    if (typed->input)
      input.emplace(ModelExecutionTensorBinding::input(typed->input->tensor()));
    typed->validate_against(ModelExecutionUnitTensorBindings{
        member.serving_operation.unit_identity, input, typed->output()});
    typed->validate_serving_operation(member.serving_operation);
    if (member.serving_operation.request.value !=
            member.serving_operation.unit_identity.request_id.raw_id() ||
        member.serving_operation.yielded_kind !=
            ServingYieldedOperationKind::Gemma4MoeUnit ||
        (prepared.empty()
             ? reinterpret_cast<std::uintptr_t>(typed->model.get()) !=
                   physical_context.model_package_identity
             : typed->model.get() != prepared.front()->model.get()))
      throw std::invalid_argument("Gemma 4 MoE serving association mismatch");
    prepared.push_back(std::move(typed));
  }
  const auto kind = prepared.front()->kind;
  return {members, std::move(prepared), kind};
}

// Forms and executes one coalesced Gemma 4 MoE projection for all members of
// the validated round through the existing physical batcher owner.
template <typename InputSelector, typename OutputSelector>
void execute_gemma4_moe_projection(
    const ValidatedGemma4MoeRound &round,
    Gemma4MoePhysicalExecutionContext &physical_context,
    const TransformerWeightParameter &weight,
    const ModelExecutionTensorBinding *bias, InputSelector input_selector,
    OutputSelector output_selector, PhysicalGemmSemantic semantic,
    std::size_t alignment, Gemma4MoeUnitRoundMetrics &metrics) {
  std::vector<ModelExecutionTensorBinding> inputs;
  std::vector<ModelExecutionTensorBinding> outputs;
  inputs.reserve(round.prepared.size());
  outputs.reserve(round.prepared.size());
  for (const auto &prepared : round.prepared) {
    inputs.emplace_back(
        ModelExecutionTensorBinding::input(input_selector(*prepared).tensor()));
    outputs.emplace_back(ModelExecutionTensorBinding::output(
        output_selector(*prepared).tensor()));
  }
  (void)execute_physical_projection(physical_context, round.members, inputs,
                                    weight, bias, outputs, semantic, alignment,
                                    metrics);
}

#ifdef VULFORMER_ENABLE_VULKAN
// Submits a validated Gemma 4 MoE round to the common Vulkan backend, fills
// caller-owned results, and preserves PLE and deferred CPU attention.
void execute_gemma4_moe_vulkan_round(
    const ValidatedGemma4MoeRound &round,
    Gemma4MoePhysicalExecutionContext &physical_context,
    std::atomic<std::uint64_t> &next_group_identity,
    Gemma4MoeUnitRoundMetrics &metrics,
    std::vector<Gemma4MoeUnitResult> &results) {
  if (!physical_context.cpu_runtime)
    throw std::invalid_argument(
        "Gemma4Moe Vulkan CPU attention runtime is absent");
  if (round.kind == PreparedGemma4MoeUnitKind::Layer &&
      !round.members.front().evaluation_units.empty()) {
    const PreparedDecodeCohort cohort(
        round.members, physical_context.cpu_runtime, next_group_identity,
        gemma4_moe_decode_layer_view, false);
    if (auto tokens =
            cohort.try_execute_evaluation(*physical_context.vulkan_backend)) {
      if (tokens->size() != round.members.size())
        throw std::logic_error("Gemma4Moe compiled result count mismatch");
      for (std::size_t index = 0; index < tokens->size(); ++index)
        results.push_back(
            {round.prepared[index]->result->tensor(), (*tokens)[index], true});
      return;
    }
    if (cohort.try_begin(*physical_context.vulkan_backend)) {
      metrics.vulkan_attention_deferred = true;
      return;
    }
  }
  bool embedding_batched = false;
  if (round.kind == PreparedGemma4MoeUnitKind::Embedding)
    embedding_batched = execute_prepared_decode_embedding(
        *physical_context.vulkan_backend, round.members,
        [](const auto &member) -> std::span<const std::int64_t> {
          const auto &prepared =
              static_cast<const PreparedGemma4MoeUnitImpl &>(*member.prepared);
          return prepared.tokens;
        });
  std::vector<std::optional<std::int64_t>> finalization_tokens;
  if (round.kind == PreparedGemma4MoeUnitKind::Finalization) {
    std::vector<ServingOperation> operations;
    std::vector<ModelExecutionTensorBinding> outputs;
    std::vector<std::uint8_t> device_selection;
    std::vector<std::uint8_t> sampling_rows_only;
    operations.reserve(round.prepared.size());
    outputs.reserve(round.prepared.size());
    device_selection.reserve(round.prepared.size());
    sampling_rows_only.reserve(round.prepared.size());
    for (std::size_t index = 0; index < round.prepared.size(); ++index) {
      operations.push_back(round.members[index].serving_operation);
      outputs.push_back(ModelExecutionTensorBinding::output(
          round.prepared[index]->result->tensor()));
      device_selection.push_back(round.members[index].gpu_greedy_selection);
      sampling_rows_only.push_back(round.members[index].sampling_row_only);
    }
    finalization_tokens =
        physical_context.vulkan_backend->execute_sampling_finalization_batch(
            operations, outputs, device_selection, nullptr, sampling_rows_only);
  }
  const auto batched_layer = round.kind == PreparedGemma4MoeUnitKind::Layer &&
                             round.prepared.size() > 1;
  if (batched_layer) {
    std::vector<TransformerVulkanLayerBatchMember> members;
    members.reserve(round.prepared.size());
    for (std::size_t index = 0; index < round.prepared.size(); ++index) {
      const auto &prepared = round.prepared[index];
      const auto *gpu = prepared->gpu_attention();
      members.push_back(
          {round.members[index].serving_operation, prepared->index - 1,
           prepared->positions, gpu ? nullptr : prepared->cpu_attention(),
           physical_context.cpu_runtime,
           CpuExecutionGroupIdentity{
               next_group_identity.fetch_add(1, std::memory_order_relaxed)},
           gpu ? std::optional<GpuResidentTransformerAttentionPlan>(*gpu)
               : std::nullopt});
    }
    // Preserve the validated round as one common pre-attention cohort instead
    // of starving the device between independently submitted members.
    for (auto &member : members)
      member.separate_routed_continuation = true;
    physical_context.vulkan_backend->begin_retained_layer_batch(members);
  }
  for (std::size_t index = 0; index < round.prepared.size(); ++index) {
    const auto &prepared = round.prepared[index];
    const auto &operation = round.members[index].serving_operation;
    if (round.kind == PreparedGemma4MoeUnitKind::Embedding) {
      if (!embedding_batched)
        physical_context.vulkan_backend->execute_embedding(operation,
                                                           prepared->tokens);
      if (prepared->model->config().ple_width)
        physical_context.vulkan_backend->execute_ple_conditioning(
            operation, prepared->tokens);
    } else if (round.kind == PreparedGemma4MoeUnitKind::Layer &&
               !batched_layer) {
      const auto *gpu = prepared->gpu_attention();
      TransformerVulkanLayerBatchMember member{
          operation,
          prepared->index - 1,
          prepared->positions,
          gpu ? nullptr : prepared->cpu_attention(),
          physical_context.cpu_runtime,
          CpuExecutionGroupIdentity{
              next_group_identity.fetch_add(1, std::memory_order_relaxed)},
          gpu ? std::optional<GpuResidentTransformerAttentionPlan>(*gpu)
              : std::nullopt};
      member.separate_routed_continuation = true;
      physical_context.vulkan_backend->begin_retained_layer_batch(
          std::span(&member, 1));
    }
    if (round.kind != PreparedGemma4MoeUnitKind::Layer)
      results.push_back({prepared->result->tensor(),
          finalization_tokens.empty() ? std::optional<std::int64_t>{}
                                      : finalization_tokens[index], false});
    metrics.physical_gemm_rows += prepared->rows;
  }
  metrics.physical_publications += round.members.size();
  metrics.physical_claims += round.members.size();
  metrics.physical_deliveries += round.members.size();
  if (round.members.size() > 1)
    ++metrics.physical_multi_member_claims;
  if (round.kind == PreparedGemma4MoeUnitKind::Layer)
    metrics.vulkan_attention_deferred = true;
}
#endif

// Materializes scaled embeddings and per-layer PLE conditioning exactly once,
// then fills caller-owned results in serving-member order.
void execute_gemma4_moe_embedding(const ValidatedGemma4MoeRound &round,
                                  std::vector<Gemma4MoeUnitResult> &results) {
  const auto &config = round.prepared.front()->model->config();
  const auto hidden_width = config.hidden_width;
  for (const auto &prepared : round.prepared) {
    if (!prepared->cpu_embedding || !prepared->cpu_model)
      throw std::logic_error("Gemma4Moe CPU embedding is not prepared");
    const auto &global = prepared->cpu_model->global();
    const auto *ple_norm =
        config.ple_width ? read_float32(global.ple_projection_norm) : nullptr;
    for (std::size_t row = 0; row < prepared->rows; ++row) {
      CpuFloat32Gemma4EmbeddingExecutor{}.execute_row(
          *prepared->cpu_embedding, row, prepared->embedding_float32);
      if (!config.ple_width)
        continue;
      // PLE consumes the scaled F32 embedding before retained storage narrows
      // it. Float32 output is already that row; reduced storage borrows the
      // workspace owner's single reusable row, never a whole hidden mirror.
      const auto *input =
          prepared->embedding_float32.empty()
              ? read_float32(*prepared->result) + row * hidden_width
              : prepared->embedding_float32.data();
      for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
        const auto base = (row * config.layer_count + layer) * config.ple_width;
        auto *projected =
            prepared->ple_projection_float32.empty()
                ? write_float32(*prepared->ple_conditioning) + base
                : prepared->ple_projection_float32.data();
        execute_cpu_final_store_ple_conditioning_layer(
            prepared->cpu_ple_projections[layer], {input, hidden_width},
            {projected, config.ple_width}, *global.ple_token_embedding,
            {ple_norm, config.ple_width},
            static_cast<std::size_t>(prepared->tokens[row]), layer,
            *prepared->ple_conditioning, base, config.rms_norm_epsilon);
      }
    }
    results.push_back({prepared->result->tensor()});
  }
}

// Applies Gemma 4 MoE final normalization and tied vocabulary projection,
// then fills caller-owned member-ordered results.
void execute_gemma4_moe_finalization(
    const ValidatedGemma4MoeRound &round,
    Gemma4MoePhysicalExecutionContext &physical_context,
    Gemma4MoeUnitRoundMetrics &metrics,
    std::vector<Gemma4MoeUnitResult> &results) {
  for (const auto &prepared : round.prepared)
    rms_norm(*prepared->input,
             prepared->cpu_model->global().final_norm_weight,
             *prepared->final_norm, prepared->model->config().rms_norm_epsilon);
  execute_gemma4_moe_projection(
      round, physical_context,
      round.prepared.front()->cpu_model->global().lm_head, nullptr,
      [](const auto &prepared) -> const auto & { return *prepared.final_norm; },
      [](const auto &prepared) -> const auto & { return *prepared.result; },
      PhysicalGemmSemantic::FinalProjection, 1, metrics);
  for (const auto &prepared : round.prepared) {
    apply_cpu_gemma4_final_logit_softcap(
        *prepared->result, prepared->cpu_model->config().final_logit_softcap);
    results.push_back({prepared->result->tensor()});
  }
}

// Associates acknowledged Gemma 4 MoE attention with the exact validated
// round and layer whose dense and routed inputs are now complete.
struct Gemma4MoeAttentionRoundOutcome {
  const ValidatedGemma4MoeRound &round;
  std::size_t layer;
};

// Associates the completed dense branch and normalized routing inputs with
// the exact Gemma 4 MoE layer that produced them.
struct Gemma4MoeDenseBranchOutcome {
  const ValidatedGemma4MoeRound &round;
  std::size_t layer;
};

// Associates frozen logical experts, selected slots, and scaled weights with
// the exact Gemma 4 MoE hybrid layer that produced them.
struct Gemma4MoeRoutingSelection {
  const ValidatedGemma4MoeRound &round;
  std::size_t layer;
};

// Associates scattered expert outputs with the exact hybrid layer whose
// ordered routed/dense/PLE tail is now permitted.
struct Gemma4MoeExpertContributionSet {
  const ValidatedGemma4MoeRound &round;
  std::size_t layer;
};

// Retains one validated Gemma 4 MoE layer round while its typed family-local
// phases consume the existing CPU provider and physical-batcher authorities.
class Gemma4MoeCpuLayerFlow {
public:
  explicit Gemma4MoeCpuLayerFlow(const ValidatedGemma4MoeRound &round)
      : round_(round) {}

  // Applies Q/K/value normalization and partial full/sliding RoPE, settles
  // paged attention, and prepares the attention residual for both FFN paths.
  Gemma4MoeAttentionRoundOutcome
  execute_attention(CpuExecutionProducer &producer,
                    std::atomic<std::uint64_t> &next_group_identity,
                    Gemma4MoePhysicalExecutionContext &physical_context,
                    Gemma4MoeUnitRoundMetrics &metrics) const {
    const auto &round = round_;
    const auto &prepared = round.prepared;
    const auto layer = prepared.front()->index - 1;
    const auto &parameters = prepared.front()->cpu_model->layer(layer);
    const auto &config = prepared.front()->model->config();
    const auto hidden_width = config.hidden_width;
    const auto head_dimension = config.attention_head_dimension(layer);
    for (const auto &p : prepared) {
      if (auto *trace = p->workspace->trace.get()) {
        trace->layer = layer;
        trace->rows = p->rows;
        assign_activation(trace->hybrid_input, *p->input, 0,
                          p->rows * hidden_width);
      }
    }
    for (const auto &p : prepared)
      rms_norm(*p->input, p->cpu_model->layer(layer).input_norm_weight,
               p->workspace->input_norm, p->model->config().rms_norm_epsilon);
    execute_gemma4_moe_projection(
        round, physical_context, parameters.query_weight, nullptr,
        [](const auto &p) -> const auto & { return p.workspace->input_norm; },
        [](const auto &p) -> const auto & { return p.workspace->query; },
        PhysicalGemmSemantic::AttentionProjection, head_dimension, metrics);
    execute_gemma4_moe_projection(
        round, physical_context, parameters.key_weight, nullptr,
        [](const auto &p) -> const auto & { return p.workspace->input_norm; },
        [](const auto &p) -> const auto & { return p.workspace->key; },
        PhysicalGemmSemantic::AttentionProjection, head_dimension, metrics);
    if (parameters.value_weight) {
      execute_gemma4_moe_projection(
          round, physical_context, *parameters.value_weight, nullptr,
          [](const auto &p) -> const auto & { return p.workspace->input_norm; },
          [](const auto &p) -> const auto & { return p.workspace->value; },
          PhysicalGemmSemantic::AttentionProjection, head_dimension, metrics);
    } else {
      // K-derived V consumes the original projection, before K normalization
      // and rotation change its attention coordinates.
      for (const auto &p : prepared)
        for (std::size_t index = 0;
             index < p->workspace->key.tensor().desc().element_count; ++index)
          store_cpu_activation(p->workspace->value, index,
                               load_cpu_activation(p->workspace->key, index));
    }
    for (const auto &p : prepared) {
      direct_rms_norm_last(p->workspace->query, parameters.query_norm_weight,
                           p->workspace->normalized_query,
                           p->model->config().rms_norm_epsilon);
      direct_rms_norm_last(p->workspace->key, parameters.key_norm_weight,
                           p->workspace->normalized_key,
                           p->model->config().rms_norm_epsilon);
      direct_rms_norm_last(p->workspace->value, parameters.value_norm_weight,
                           p->workspace->value,
                           p->model->config().rms_norm_epsilon);
      const auto &source = p->cpu_model->config();
      const auto rotary_width = source.rotary_width(layer);
      const auto rotate = [&](const ModelExecutionTensorBinding &input,
                              const ModelExecutionTensorBinding &output,
                              std::size_t heads) {
        const CpuRotaryGeometry geometry{
            p->rows,      heads, head_dimension,
            rotary_width, 0,     source.split_half_rope ? head_dimension : 0};
        if (source.uses_resolved_rope_frequencies(layer))
          execute_cpu_rotary(
              ModelExecutionTensorBinding::input(input.tensor()), output,
              geometry,
              std::span<const float>(source.rope_inverse_frequencies)
                  .first(rotary_width / 2),
              source.rope_magnitude, source.split_half_rope, p->positions);
        else
          execute_cpu_power_rotary(
              ModelExecutionTensorBinding::input(input.tensor()), output,
              geometry, source.layer_theta(layer), source.rope_magnitude,
              source.split_half_rope, p->positions,
              source.layer_rope_factor(layer));
      };
      rotate(p->workspace->normalized_query, p->workspace->rotary_query,
             config.query_heads(layer));
      rotate(p->workspace->normalized_key, p->workspace->rotary_key,
             config.kv_heads(layer));
      auto submission = CpuPagedCachedAttentionRunnableSubmission::prepare(
          {next_group_identity.fetch_add(1, std::memory_order_relaxed)},
          p->cpu_attention());
      metrics.attention_tiles += submission.tile_count();
      auto publication = submission.take_publication();
      if (cpu_planned_admission_failed(
              admit_cpu_provider(producer, submission.group())))
        throw std::runtime_error("Gemma 4 MoE attention admission failed");
      ++metrics.admitted_groups;
      CpuCompletionRecord completion;
      require_paged_attention_completion(
          wait_take_cpu_provider_completion(producer, completion));
      ++metrics.completed_groups;
      publication.publish_and_acknowledge(producer, completion);
      ++metrics.acknowledged_groups;
      ++metrics.attention_reductions;
      store_cpu_activation_range(
          p->workspace->merged, 0,
          {read_float32(p->workspace->context),
           p->workspace->context.tensor().desc().element_count});
    }
    execute_gemma4_moe_projection(
        round, physical_context, parameters.output_weight, nullptr,
        [](const auto &p) -> const auto & { return p.workspace->merged; },
        [](const auto &p) -> const auto & { return p.workspace->projected; },
        PhysicalGemmSemantic::AttentionProjection, 1, metrics);
    for (const auto &p : prepared) {
      if (auto *trace = p->workspace->trace.get())
        assign_activation(trace->attention_result, p->workspace->projected, 0,
                          p->rows * hidden_width);
      rms_norm(p->workspace->projected, parameters.post_attention_norm_weight,
               p->workspace->attention_residual,
               p->model->config().rms_norm_epsilon);
      if (auto *trace = p->workspace->trace.get())
        assign_activation(trace->attention_post_norm,
                          p->workspace->attention_residual, 0,
                          p->rows * hidden_width);
      add(*p->input, p->workspace->attention_residual, p->workspace->projected);
      for (std::size_t index = 0; index < p->rows * hidden_width; ++index)
        store_cpu_activation(
            p->workspace->attention_residual, index,
            load_cpu_activation(p->workspace->projected, index));
      rms_norm(p->workspace->attention_residual,
               parameters.pre_feedforward_norm_weight, p->workspace->dense_norm,
               p->model->config().rms_norm_epsilon);
      if (auto *trace = p->workspace->trace.get()) {
        assign_activation(trace->attention_residual,
                          p->workspace->attention_residual, 0,
                          p->rows * hidden_width);
        assign_activation(trace->dense_pre_norm, p->workspace->dense_norm, 0,
                          p->rows * hidden_width);
      }
    }
    return {round, layer};
  }

  // Executes Gemma 4's always-active dense gate/up/GELU/down path and prepares
  // the separately normalized router and expert inputs.
  Gemma4MoeDenseBranchOutcome
  execute_dense_branch(Gemma4MoeAttentionRoundOutcome attention,
                       Gemma4MoePhysicalExecutionContext &physical_context,
                       Gemma4MoeUnitRoundMetrics &metrics) const {
    const auto &round = attention.round;
    const auto &prepared = round.prepared;
    const auto layer = attention.layer;
    const auto &parameters = prepared.front()->cpu_model->layer(layer);
    const auto &config = prepared.front()->model->config();
    const auto hidden_width = config.hidden_width;
    const auto dense_width = config.dense_intermediate_width;
    execute_gemma4_moe_projection(
        round, physical_context, parameters.gate_weight, nullptr,
        [](const auto &p) -> const auto & { return p.workspace->dense_norm; },
        [](const auto &p) -> const auto & { return p.workspace->dense_gate; },
        PhysicalGemmSemantic::FfnProjection, 1, metrics);
    execute_gemma4_moe_projection(
        round, physical_context, parameters.up_weight, nullptr,
        [](const auto &p) -> const auto & { return p.workspace->dense_norm; },
        [](const auto &p) -> const auto & { return p.workspace->dense_up; },
        PhysicalGemmSemantic::FfnProjection, 1, metrics);
    for (const auto &p : prepared)
      for (std::size_t index = 0; index < p->rows * dense_width; ++index) {
        const float gate = load_cpu_activation(p->workspace->dense_gate, index);
        const float activated = cpu_float32_gelu_pytorch_tanh(gate);
        store_cpu_activation(p->workspace->dense_activated, index, activated);
        store_cpu_activation(
            p->workspace->dense_product, index,
            activated * load_cpu_activation(p->workspace->dense_up, index));
      }
    for (const auto &p : prepared)
      if (auto *trace = p->workspace->trace.get()) {
        assign_activation(trace->dense_gate, p->workspace->dense_gate, 0,
                          p->rows * dense_width);
        assign_activation(trace->dense_up, p->workspace->dense_up, 0,
                          p->rows * dense_width);
        assign_activation(trace->dense_activated_gate,
                          p->workspace->dense_activated, 0,
                          p->rows * dense_width);
        assign_activation(trace->dense_product, p->workspace->dense_product, 0,
                          p->rows * dense_width);
      }
    execute_gemma4_moe_projection(
        round, physical_context, parameters.down_weight, nullptr,
        [](const auto &p) -> const auto & {
          return p.workspace->dense_product;
        },
        [](const auto &p) -> const auto & { return p.workspace->dense_down; },
        PhysicalGemmSemantic::FfnProjection, 1, metrics);
    for (const auto &p : prepared) {
      if (auto *trace = p->workspace->trace.get())
        assign_activation(trace->dense_down, p->workspace->dense_down, 0,
                          p->rows * hidden_width);
      rms_norm(p->workspace->dense_down,
               parameters.post_feedforward_norm_weight,
               p->workspace->dense_post, p->model->config().rms_norm_epsilon);
      prepare_cpu_normalized_router_input(
          p->workspace->attention_residual, parameters.router_scale,
          p->workspace->router_norm, p->workspace->router_scaled,
          p->model->config().rms_norm_epsilon);
      rms_norm(p->workspace->attention_residual,
               parameters.expert_pre_norm_weight, p->workspace->expert_norm,
               p->model->config().rms_norm_epsilon);
      if (auto *trace = p->workspace->trace.get()) {
        assign_activation(trace->dense_post_norm, p->workspace->dense_post, 0,
                          p->rows * hidden_width);
        assign_activation(trace->router_input, p->workspace->attention_residual,
                          0, p->rows * hidden_width);
        assign_activation(trace->router_norm, p->workspace->router_norm, 0,
                          p->rows * hidden_width);
        assign_activation(trace->router_scaled_input,
                          p->workspace->router_scaled, 0,
                          p->rows * hidden_width);
        assign_activation(trace->moe_input, p->workspace->expert_norm, 0,
                          p->rows * hidden_width);
      }
    }
    return {round, layer};
  }

  // Computes scaled router logits, normalized top-k routes, per-expert scales,
  // and clears the ordered routed contribution destination.
  Gemma4MoeRoutingSelection
  select_routes(Gemma4MoeDenseBranchOutcome dense,
                Gemma4MoePhysicalExecutionContext &physical_context,
                Gemma4MoeUnitRoundMetrics &metrics) const {
    const auto &round = dense.round;
    const auto &prepared = round.prepared;
    const auto layer = dense.layer;
    const auto &parameters = prepared.front()->cpu_model->layer(layer);
    const auto &config = prepared.front()->model->config();
    const auto hidden_width = config.hidden_width;
    const auto expert_count = config.expert_count;
    const auto active_expert_count = config.active_expert_count;
    execute_gemma4_moe_projection(
        round, physical_context, parameters.router_weight, nullptr,
        [](const auto &p) -> const auto & {
          return p.workspace->router_scaled;
        },
        [](const auto &p) -> const auto & {
          return p.workspace->router_logits;
        },
        PhysicalGemmSemantic::FfnProjection, 1, metrics);
    for (const auto &p : prepared) {
      auto *trace = p->workspace->trace.get();
      if (trace) {
        assign_activation(trace->router_logits, p->workspace->router_logits, 0,
                          p->rows * expert_count);
        trace->routing_probabilities.resize(p->rows * expert_count);
        trace->selected_expert_ids.resize(p->rows * active_expert_count);
        trace->selected_weights.resize(p->rows * active_expert_count);
        trace->selections.resize(p->rows * active_expert_count);
      }
      for (std::size_t row = 0; row < p->rows; ++row) {
        auto &probabilities = p->workspace->routing_probabilities;
        auto &order = p->workspace->routing_order;
        load_cpu_activation_range(p->workspace->router_logits,
                                  row * expert_count, probabilities);
        select_cpu_softmax_experts(
            probabilities, order,
            std::span(p->workspace->selected_expert_ids)
                .subspan(row * active_expert_count, active_expert_count),
            std::span(p->workspace->selected_weights)
                .subspan(row * active_expert_count, active_expert_count),
            true);
        if (trace)
          std::copy(probabilities.begin(), probabilities.end(),
                    trace->routing_probabilities.begin() + row * expert_count);
        for (std::size_t slot = 0; slot < active_expert_count; ++slot) {
          const auto selected = row * active_expert_count + slot;
          // Per-expert model scaling follows normalized selection. It is
          // source policy, distinct from a uniform routed scaling factor.
          const float selected_weight =
              p->workspace->selected_weights[selected] *
              read_float32(parameters.router_expert_scale)[order[slot]];
          p->workspace->selected_weights[selected] = selected_weight;
          if (trace) {
            trace->selected_expert_ids[selected] = order[slot];
            trace->selected_weights[selected] = selected_weight;
            auto &selection = trace->selections[selected];
            selection.logical_row = row;
            selection.selected_slot = slot;
            selection.expert_id = order[slot];
            selection.selected_weight = selected_weight;
            trace->per_expert_logical_rows[order[slot]].push_back({row, slot});
            assign_activation(selection.expert_input, p->workspace->expert_norm,
                              row * hidden_width, hidden_width);
          }
        }
      }
      std::fill_n(write_float32(p->workspace->moe_merged),
                  p->rows * hidden_width, 0.0f);
    }
    return {round, layer};
  }

  // Gathers selected rows, executes expert gate/up/GELU/down projections, and
  // scatters each result back to its exact logical row and selected slot.
  Gemma4MoeExpertContributionSet
  execute_expert_batches(Gemma4MoeRoutingSelection routing,
                         Gemma4MoePhysicalExecutionContext &physical_context,
                         Gemma4MoeUnitRoundMetrics &metrics) const {
    const auto &round = routing.round;
    const auto &members = round.members;
    const auto &prepared = round.prepared;
    const auto layer = routing.layer;
    const auto &config = prepared.front()->model->config();
    const auto hidden_width = config.hidden_width;
    const auto moe_width = config.moe_intermediate_width;
    const auto expert_count = config.expert_count;
    const auto active_expert_count = config.active_expert_count;
    for (std::size_t expert_id = 0; expert_id < expert_count; ++expert_id) {
      std::vector<std::size_t> active;
      std::vector<Gemma4MoePhysicalMember> expert_members;
      std::vector<ModelExecutionTensorBinding> gathered;
      std::vector<ModelExecutionTensorBinding> gates;
      std::vector<ModelExecutionTensorBinding> ups;
      std::vector<ModelExecutionTensorBinding> products;
      std::vector<ModelExecutionTensorBinding> expert_outputs;
      active.reserve(prepared.size());
      expert_members.reserve(prepared.size());
      gathered.reserve(prepared.size());
      gates.reserve(prepared.size());
      ups.reserve(prepared.size());
      products.reserve(prepared.size());
      expert_outputs.reserve(prepared.size());
      for (std::size_t member_index = 0; member_index < prepared.size();
           ++member_index) {
        const auto &p = prepared[member_index];
        auto &logical_rows = p->workspace->expert_rows[expert_id];
        logical_rows.clear();
        for (std::size_t row = 0; row < p->rows; ++row)
          if (std::find(p->workspace->selected_expert_ids.begin() +
                            row * active_expert_count,
                        p->workspace->selected_expert_ids.begin() +
                            (row + 1) * active_expert_count,
                        expert_id) !=
              p->workspace->selected_expert_ids.begin() +
                  (row + 1) * active_expert_count)
            logical_rows.push_back(row);
        if (logical_rows.empty())
          continue;
        const auto count = static_cast<std::int64_t>(logical_rows.size());
        active.push_back(member_index);
        expert_members.push_back(members[member_index]);
        gathered.push_back(
            workspace_view(p->workspace->expert_input,
                           {count, static_cast<std::int64_t>(hidden_width)},
                           ModelExecutionTensorBindingRole::Output));
        gates.push_back(
            workspace_view(p->workspace->expert_gate,
                           {count, static_cast<std::int64_t>(moe_width)},
                           ModelExecutionTensorBindingRole::Output));
        ups.push_back(
            workspace_view(p->workspace->expert_up,
                           {count, static_cast<std::int64_t>(moe_width)},
                           ModelExecutionTensorBindingRole::Output));
        products.push_back(
            workspace_view(p->workspace->expert_product,
                           {count, static_cast<std::int64_t>(moe_width)},
                           ModelExecutionTensorBindingRole::Output));
        expert_outputs.push_back(
            workspace_view(p->workspace->expert_down,
                           {count, static_cast<std::int64_t>(hidden_width)},
                           ModelExecutionTensorBindingRole::Output));
        for (std::size_t gathered_row = 0; gathered_row < logical_rows.size();
             ++gathered_row)
          for (std::size_t hidden = 0; hidden < hidden_width; ++hidden)
            store_cpu_activation(
                gathered.back(), gathered_row * hidden_width + hidden,
                load_cpu_activation(p->workspace->expert_norm,
                                    logical_rows[gathered_row] * hidden_width +
                                        hidden));
      }
      if (active.empty())
        continue;
      metrics.expert_memberships[expert_id] += active.size();
      for (const auto active_index : active)
        metrics.expert_routed_rows +=
            prepared[active_index]->workspace->expert_rows[expert_id].size();
      const auto run_expert_projection =
          [&](const std::vector<ModelExecutionTensorBinding> &input_bindings,
              const TransformerWeightParameter &weight,
              const std::vector<ModelExecutionTensorBinding> &output_bindings,
              Gemma4MoeExpertProjection projection) {
            std::vector<ModelExecutionTensorBinding> inputs;
            std::vector<ModelExecutionTensorBinding> outputs;
            inputs.reserve(input_bindings.size());
            outputs.reserve(output_bindings.size());
            for (const auto &binding : input_bindings)
              inputs.push_back(
                  ModelExecutionTensorBinding::input(binding.tensor()));
            for (const auto &binding : output_bindings)
              outputs.push_back(
                  ModelExecutionTensorBinding::output(binding.tensor()));
            const auto claims_before = metrics.physical_claims;
            (void)execute_physical_projection(
                physical_context, expert_members, inputs, weight, nullptr,
                outputs, PhysicalGemmSemantic::FfnProjection, 1, metrics,
                expert_id, projection);
            if (metrics.physical_claims != claims_before + 1)
              throw std::logic_error(
                  "Gemma4Moe expert projection claim accounting mismatch");
          };
      // The retained source owner supplies expert planes and exact row views.
      // Gate/up selection changes no arithmetic or physical source identity.
      const auto experts = prepared.front()
                               ->cpu_model->packed_expert_authority()
                               ->expert_layer(layer);
      const auto &gate_up_weight = experts.gguf_mlp1[expert_id];
      const auto gate_weight = experts.gguf_up.empty()
                                   ? gate_up_weight.row_subrange(0, moe_width)
                                   : gate_up_weight;
      const auto up_weight =
          experts.gguf_up.empty()
              ? gate_up_weight.row_subrange(moe_width, moe_width)
              : experts.gguf_up[expert_id];
      const auto &down_weight = experts.gguf_mlp2[expert_id];
      run_expert_projection(gathered, gate_weight, gates,
                            Gemma4MoeExpertProjection::Gate);
      run_expert_projection(gathered, up_weight, ups,
                            Gemma4MoeExpertProjection::Up);
      for (std::size_t active_index = 0; active_index < active.size();
           ++active_index) {
        const auto count = prepared[active[active_index]]
                               ->workspace->expert_rows[expert_id]
                               .size();
        for (std::size_t index = 0; index < count * moe_width; ++index) {
          const float value = load_cpu_activation(gates[active_index], index);
          store_cpu_activation(
              products[active_index], index,
              cpu_float32_gelu_pytorch_tanh(value) *
                  load_cpu_activation(ups[active_index], index));
        }
      }
      run_expert_projection(products, down_weight, expert_outputs,
                            Gemma4MoeExpertProjection::Down);
      for (std::size_t active_index = 0; active_index < active.size();
           ++active_index) {
        const auto &p = prepared[active[active_index]];
        auto &logical_rows = p->workspace->expert_rows[expert_id];
        auto *trace = p->workspace->trace.get();
        for (std::size_t gathered_row = 0; gathered_row < logical_rows.size();
             ++gathered_row) {
          const auto row = logical_rows[gathered_row];
          const auto found =
              std::find(p->workspace->selected_expert_ids.begin() +
                            row * active_expert_count,
                        p->workspace->selected_expert_ids.begin() +
                            (row + 1) * active_expert_count,
                        expert_id);
          const auto slot = static_cast<std::size_t>(
              found - (p->workspace->selected_expert_ids.begin() +
                       row * active_expert_count));
          for (std::size_t hidden = 0; hidden < hidden_width; ++hidden)
            store_cpu_activation(
                p->workspace->routed_expert_down,
                (row * active_expert_count + slot) * hidden_width + hidden,
                load_cpu_activation(expert_outputs[active_index],
                                    gathered_row * hidden_width + hidden));
          if (trace) {
            auto &selection =
                trace->selections[row * active_expert_count + slot];
            assign_activation(selection.gate_projection, gates[active_index],
                              gathered_row * moe_width, moe_width);
            assign_activation(selection.up_projection, ups[active_index],
                              gathered_row * moe_width, moe_width);
            selection.activated_gate.resize(moe_width);
            assign_activation(selection.gated_product, products[active_index],
                              gathered_row * moe_width, moe_width);
            for (std::size_t index = 0; index < moe_width; ++index) {
              const float gate_value = selection.gate_projection[index];
              selection.activated_gate[index] =
                  cpu_float32_gelu_pytorch_tanh(gate_value);
            }
            assign_activation(selection.down_projection,
                              expert_outputs[active_index],
                              gathered_row * hidden_width, hidden_width);
          }
        }
      }
    }
    return {round, layer};
  }

  // Merges routed contributions, combines dense/routed branches, applies PLE
  // and the layer scalar, and fills caller-owned member-ordered results.
  void execute_family_tail(Gemma4MoeExpertContributionSet contributions,
                           Gemma4MoePhysicalExecutionContext &physical_context,
                           Gemma4MoeUnitRoundMetrics &metrics,
                           std::vector<Gemma4MoeUnitResult> &results) const {
    const auto &round = contributions.round;
    const auto &prepared = round.prepared;
    const auto layer = contributions.layer;
    const auto &parameters = prepared.front()->cpu_model->layer(layer);
    const auto &config = prepared.front()->model->config();
    const auto hidden_width = config.hidden_width;
    const auto active_expert_count = config.active_expert_count;
    for (const auto &p : prepared) {
      auto *trace = p->workspace->trace.get();
      for (std::size_t row = 0; row < p->rows; ++row)
        for (std::size_t slot = 0; slot < active_expert_count; ++slot) {
          const float routing_weight =
              p->workspace->selected_weights[row * active_expert_count + slot];
          auto *selection =
              trace ? &trace->selections[row * active_expert_count + slot]
                    : nullptr;
          if (selection)
            selection->weighted_contribution.resize(hidden_width);
          for (std::size_t hidden = 0; hidden < hidden_width; ++hidden) {
            const float contribution = accumulate_cpu_expert_contribution(
                routing_weight,
                load_cpu_activation(
                    p->workspace->routed_expert_down,
                    (row * active_expert_count + slot) * hidden_width + hidden),
                write_float32(
                    p->workspace->moe_merged)[row * hidden_width + hidden]);
            if (selection)
              selection->weighted_contribution[hidden] = contribution;
          }
        }
      if (trace)
        trace->merged_moe_output.assign(read_float32(p->workspace->moe_merged),
                                        read_float32(p->workspace->moe_merged) +
                                            p->rows * hidden_width);
      rms_norm(p->workspace->moe_merged, parameters.expert_post_norm_weight,
               p->workspace->moe_post, p->model->config().rms_norm_epsilon);
      add(p->workspace->dense_post, p->workspace->moe_post,
          p->workspace->hybrid_sum);
      rms_norm(p->workspace->hybrid_sum, parameters.hybrid_post_norm_weight,
               p->workspace->hybrid_norm, p->model->config().rms_norm_epsilon);
      if (trace) {
        assign_activation(trace->moe_post_norm, p->workspace->moe_post, 0,
                          p->rows * hidden_width);
        assign_activation(trace->hybrid_post_norm, p->workspace->hybrid_norm, 0,
                          p->rows * hidden_width);
      }
      add(p->workspace->attention_residual, p->workspace->hybrid_norm,
          p->workspace->hybrid_residual);
    }
    if (!config.ple_width) {
      for (const auto &p : prepared) {
        const float scalar = read_float32(parameters.layer_scalar)[0];
        for (std::size_t index = 0; index < p->rows * hidden_width; ++index)
          store_cpu_activation(
              p->workspace->output, index,
              load_cpu_activation(p->workspace->hybrid_residual, index) *
                  scalar);
        if (auto *trace = p->workspace->trace.get())
          assign_activation(trace->layer_output, p->workspace->output, 0,
                            p->rows * hidden_width);
        results.push_back({p->workspace->output.tensor()});
      }
      return;
    }
    execute_gemma4_moe_projection(
        round, physical_context, parameters.ple_gate_weight, nullptr,
        [](const auto &p) -> const auto & {
          return p.workspace->hybrid_residual;
        },
        [](const auto &p) -> const auto & { return p.workspace->ple_gate; },
        PhysicalGemmSemantic::FfnProjection, 1, metrics);
    for (const auto &p : prepared) {
      for (std::size_t row = 0; row < p->rows; ++row)
        for (std::size_t dim = 0; dim < config.ple_width; ++dim) {
          const auto index = row * config.ple_width + dim;
          const float activated = cpu_float32_gelu_pytorch_tanh(
              load_cpu_activation(p->workspace->ple_gate, index));
          store_cpu_activation(p->workspace->ple_activated, index, activated);
          store_cpu_activation(
              p->workspace->ple_product, index,
              activated *
                  load_cpu_activation(*p->ple_conditioning,
                                      (row * config.layer_count + layer) *
                                              config.ple_width +
                                          dim));
        }
      if (auto *trace = p->workspace->trace.get()) {
        assign_activation(trace->ple_gate, p->workspace->ple_gate, 0,
                          p->rows * config.ple_width);
        assign_activation(trace->ple_product, p->workspace->ple_product, 0,
                          p->rows * config.ple_width);
      }
    }
    execute_gemma4_moe_projection(
        round, physical_context, parameters.ple_projection_weight, nullptr,
        [](const auto &p) -> const auto & { return p.workspace->ple_product; },
        [](const auto &p) -> const auto & {
          return p.workspace->ple_projected;
        },
        PhysicalGemmSemantic::FfnProjection, 1, metrics);
    for (const auto &p : prepared) {
      if (auto *trace = p->workspace->trace.get())
        assign_activation(trace->ple_projection, p->workspace->ple_projected, 0,
                          p->rows * hidden_width);
      rms_norm(p->workspace->ple_projected, parameters.post_ple_norm_weight,
               p->workspace->ple_norm, p->model->config().rms_norm_epsilon);
      if (auto *trace = p->workspace->trace.get())
        assign_activation(trace->ple_post_norm, p->workspace->ple_norm, 0,
                          p->rows * hidden_width);
      const float scalar = read_float32(parameters.layer_scalar)[0];
      for (std::size_t index = 0; index < p->rows * hidden_width; ++index)
        store_cpu_activation_scaled_sum(p->workspace->output, index,
                                        p->workspace->hybrid_residual, index,
                                        p->workspace->ple_norm, index, scalar);
      auto *trace = p->workspace->trace.get();
      if (trace)
        assign_activation(trace->layer_output, p->workspace->output, 0,
                          p->rows * hidden_width);
      results.push_back({p->workspace->output.tensor()});
    }
  }

private:
  const ValidatedGemma4MoeRound &round_;
};

} // namespace

// Validates one exact Gemma 4 MoE physical round, selects its resolved
// provider, and returns ordered results without settling KV or PLE state.
void execute_gemma4_moe_unit_round(
    CpuExecutionProducer *producer,
    std::atomic<std::uint64_t> &next_group_identity,
    std::span<const Gemma4MoePhysicalMember> members,
    Gemma4MoePhysicalExecutionContext &physical_context,
    Gemma4MoeUnitRoundMetrics &metrics,
    std::vector<Gemma4MoeUnitResult> &results) {
  const auto round = validate_gemma4_moe_round(members, physical_context);
  const auto &prepared = round.prepared;
  const auto &config = prepared.front()->model->config();
  const auto expert_count = config.expert_count;
  if (metrics.expert_memberships.empty())
    metrics.expert_memberships.resize(expert_count);
  else if (metrics.expert_memberships.size() != expert_count)
    throw std::invalid_argument("Gemma 4 MoE metrics geometry mismatch");
  if (!results.empty() || results.capacity() < prepared.size())
    throw std::invalid_argument("Gemma 4 MoE result capacity is insufficient");
#ifdef VULFORMER_ENABLE_VULKAN
  if (physical_context.vulkan_backend) {
    execute_gemma4_moe_vulkan_round(round, physical_context,
                                    next_group_identity, metrics, results);
    return;
  }
#endif
  if (round.kind == PreparedGemma4MoeUnitKind::Embedding) {
    execute_gemma4_moe_embedding(round, results);
    return;
  }
  if (!producer || !*producer || !physical_context.batcher)
    throw std::invalid_argument("Gemma 4 MoE compute unit has no CPU producer");
  if (round.kind == PreparedGemma4MoeUnitKind::Finalization) {
    execute_gemma4_moe_finalization(round, physical_context, metrics, results);
    return;
  }
  Gemma4MoeCpuLayerFlow layer_flow(round);
  const auto attention = layer_flow.execute_attention(
      *producer, next_group_identity, physical_context, metrics);
  const auto dense =
      layer_flow.execute_dense_branch(attention, physical_context, metrics);
  const auto routing =
      layer_flow.select_routes(dense, physical_context, metrics);
  const auto contributions =
      layer_flow.execute_expert_batches(routing, physical_context, metrics);
  layer_flow.execute_family_tail(contributions, physical_context, metrics,
                                 results);
}

Gemma4MoePhysicalMember
make_gemma4_moe_physical_member(const ServingOperation &operation,
                                const PendingModelOperation &pending) {
  operation.validate();
  if (pending.sequence != operation.model_operation ||
      pending.unit_identity != operation.unit_identity ||
      pending.kind != OperationKind::Gemma4MoeUnit)
    throw std::invalid_argument("Gemma 4 MoE pending operation mismatch");
  const auto *request = std::get_if<Gemma4MoeUnitRequest>(&pending.payload);
  if (!request || !request->prepared)
    throw std::invalid_argument("Gemma 4 MoE prepared unit is absent");
  request->prepared->validate_serving_operation(operation);
  return {operation, request->prepared};
}

Gemma4MoePhysicalRequirements plan_r8_1_gemma4_moe_step(
    const Gemma4MoeModelPackage &model, const RequestPagedKvState &paged,
    std::size_t token_count, std::size_t gemm_split_capacity) {
  const auto logit_elements =
      checked::try_multiply(token_count, model.config().vocabulary_size);
  if (!token_count || !gemm_split_capacity || paged.committed_tokens() < 0 ||
      static_cast<std::size_t>(paged.committed_tokens()) >
          model.config().maximum_sequence_length ||
      token_count > model.config().maximum_sequence_length -
                        static_cast<std::size_t>(paged.committed_tokens()) ||
      !logit_elements)
    throw std::runtime_error("invalid Gemma4Moe physical plan");
  std::vector<int> positions(token_count);
  std::iota(positions.begin(), positions.end(), paged.committed_tokens());
  const CpuFloat32PagedCachedAttentionConfig sliding_config{
      static_cast<int>(token_count),
      static_cast<int>(model.config().query_head_count),
      static_cast<int>(model.config().kv_head_count),
      static_cast<int>(model.config().head_dimension),
      static_cast<int>(model.config().head_dimension),
      PagedCachedAttentionVisibility::SlidingCausal,
      static_cast<int>(model.config().sliding_window),
      1.0f,
      AttentionScoreTransform::None,
      0.0f,
      paged.config().tokens_per_page};
  auto full_config = sliding_config;
  full_config.visibility = PagedCachedAttentionVisibility::FullCausal;
  full_config.sliding_window = 0;
  const auto attention_roots =
      std::max(paged_cached_attention_task_count(sliding_config, positions),
               paged_cached_attention_task_count(full_config, positions));
  std::size_t maximum_summary_stride = 0;
  for (std::size_t layer = 0; layer < model.config().layer_count; ++layer)
    maximum_summary_stride = std::max(
        maximum_summary_stride,
        checked_add(2, model.config().attention_head_dimension(layer),
                    "Gemma4Moe attention summary stride overflow"));
  const auto maximum_summary_floats = checked_multiply(
      attention_roots, maximum_summary_stride,
      "Gemma4Moe attention summary capacity overflow");
  const std::array gemm_shapes{
      std::pair{model.config().query_head_count * model.config().head_dimension,
                model.config().head_dimension},
      std::pair{model.config().kv_head_count * model.config().head_dimension,
                model.config().head_dimension},
      std::pair{model.config().expert_count, std::size_t{1}},
      std::pair{model.config().moe_intermediate_width, std::size_t{1}},
      std::pair{model.config().dense_intermediate_width, std::size_t{1}},
      std::pair{model.config().vocabulary_size, std::size_t{1}},
      std::pair{model.config().hidden_width, std::size_t{1}},
      std::pair{model.config().ple_width ? model.config().ple_width : 1,
                std::size_t{1}}};
  std::size_t maximum_gemm_roots = 0;
  for (const auto [width, alignment] : gemm_shapes)
    maximum_gemm_roots =
        std::max(maximum_gemm_roots,
                 planned_job_count(width, gemm_split_capacity, alignment));
  const auto routed_rows =
      checked_multiply(token_count, model.config().active_expert_count,
                       "Gemma4Moe routed-row capacity overflow");
  const auto expert_workspace = checked_add(
      checked_multiply(
          token_count,
          checked_add(checked_multiply(model.config().hidden_width,
                                       std::size_t{2},
                                       "Gemma4Moe expert workspace overflow"),
                      checked_multiply(model.config().moe_intermediate_width,
                                       std::size_t{3},
                                       "Gemma4Moe expert workspace overflow"),
                      "Gemma4Moe expert workspace overflow"),
          "Gemma4Moe expert workspace overflow"),
      checked_multiply(routed_rows, model.config().hidden_width,
                       "Gemma4Moe routed expert output overflow"),
      "Gemma4Moe expert workspace overflow");
  const auto physical_rows = routed_rows;
  const auto maximum_k = model.config().maximum_gemm_input_width();
  const auto maximum_n = model.config().maximum_gemm_output_width();
  const auto physical_per_row = checked_add(
      maximum_k, maximum_n, "Gemma4Moe physical workspace overflow");
  const auto physical_workspace = checked_multiply(
      physical_rows, physical_per_row, "Gemma4Moe physical workspace overflow");
  const auto routing_trace =
      routing_trace_float_requirement(token_count, model.config());
  const auto workspace = plan_gemma4_moe_step_workspace(
      model.config(), token_count, attention_roots, model.activation_storage(),
      paged.config().residency == KvPageResidencyTier::Cpu);
  return {workspace.provisional_float_capacity,
          maximum_gemm_roots,
          attention_roots,
          maximum_summary_floats,
          std::max(maximum_gemm_roots, attention_roots),
          1,
          1,
          1,
          1,
          routed_rows,
          expert_workspace,
          physical_workspace,
          routing_trace,
          workspace.conversion_scratch_float_capacity};
}

#ifdef VULFORMER_ENABLE_VULKAN
void resume_gemma4_moe_unit_round(
    TransformerVulkanBackend &backend,
    const std::shared_ptr<CpuAsyncExecutionRuntime> &runtime,
    std::atomic<std::uint64_t> &next_group_identity, std::size_t ple_width,
    Gemma4MoePhysicalContinuation resume) {
  backend.resume_layer_batch(resume.resume_routes, resume.resume_dispositions);
  const bool aggregate =
      std::all_of(resume.members.begin(), resume.members.end(),
                  [](const auto &member) {
                    return !member.evaluation_units.empty();
                  }) &&
      std::all_of(resume.submissions.begin(), resume.submissions.end(),
                  [&](const auto &submission) {
                    return backend.is_decode_cohort_submission(submission);
                  }) &&
      std::all_of(resume.resume_dispositions.begin(),
                  resume.resume_dispositions.end(), [](auto state) {
                    return state == TransformerVulkanLayerResume::Completed;
                  });
  if (aggregate) {
    const PreparedDecodeCohort cohort(
        std::span<const Gemma4MoePhysicalMember>(resume.members), runtime,
        next_group_identity, gemma4_moe_decode_layer_view, false);
    const auto tokens = cohort.complete(backend);
    if (tokens.size() != resume.members.size())
      process_fatal_invariant("Gemma4Moe compiled completion count");
    for (std::size_t index = 0; index < resume.members.size(); ++index)
      resume.results.push_back(
          {resume.members[index].prepared->output().tensor(), tokens[index],
           true});
    return;
  }
  resume.completed_members.resize(resume.members.size());
  std::size_t layer = 0;
  for (std::size_t index = 0; index < resume.members.size(); ++index) {
    if (resume.resume_dispositions[index] !=
        TransformerVulkanLayerResume::Completed)
      continue;
    const auto unit = resume.members[index].prepared->unit_index();
    if (!unit || resume.completed_operations.size() ==
                     resume.completed_operations.capacity())
      ::vulformer::process_fatal_invariant("gemma4 moe m17 execution invariant");
    layer = unit - 1;
    resume.completed_members[index] = 1;
    resume.completed_operations.push_back(
        resume.members[index].serving_operation);
  }
  if (resume.completed_operations.size() > 1)
    backend.execute_dense_and_routed_moe_batch(resume.completed_operations,
                                               layer);
  else if (resume.completed_operations.size() == 1)
    backend.execute_dense_and_routed_moe(resume.completed_operations.front(),
                                         layer);
  // The hybrid tail publishes its residual as the next PLE input; complete
  // per-layer conditioning before the service settles any resumed member.
  if (ple_width)
    for (const auto &operation : resume.completed_operations)
      backend.execute_ple(operation, layer);
  for (std::size_t index = 0; index < resume.members.size(); ++index)
    resume.results.push_back(resume.completed_members[index]
                                 ? Gemma4MoeUnitResult{resume.members[index]
                                                           .prepared->output()
                                                           .tensor()}
                                 : Gemma4MoeUnitResult{});
  return;
}
#endif

} // namespace vulformer
