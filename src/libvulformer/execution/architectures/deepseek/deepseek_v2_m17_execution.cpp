#include "execution/architectures/deepseek/deepseek_v2_m17_execution.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/architectures/deepseek/deepseek_cpu_physical_batcher_plan.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_expert_routes.hpp"
#include "execution/cpu_provider/cpu_packed_physical_gemm.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include "tensor_arena.hpp"

#include "execution/architecture_semantics/model_unit_authoring.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_rotary.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *owner) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw DeepSeekV2Invalid(std::string(owner) + " overflows");
  return result.value();
}

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *owner) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw DeepSeekV2Invalid(std::string(owner) + " overflows");
  return result.value();
}

const float *read(const ModelExecutionTensorBinding &binding) noexcept {
  return reinterpret_cast<const float *>(
      binding.tensor().storage()->host_ptr() + binding.tensor().offset_bytes());
}

float *write(const ModelExecutionTensorBinding &binding) noexcept {
  return reinterpret_cast<float *>(binding.tensor().storage()->host_ptr() +
                                   binding.tensor().offset_bytes());
}

ModelExecutionTensorBinding
as_input(const ModelExecutionTensorBinding &binding) {
  return ModelExecutionTensorBinding::input(binding.tensor());
}

// Keeps the V2 semantic call sites readable while delegating common storage
// conversion and the sole completed-value store to the CPU activation owner.
void rms_norm(const ModelExecutionTensorBinding &input,
              const ModelExecutionTensorBinding &weight,
              const ModelExecutionTensorBinding &output, std::size_t rows,
              std::size_t width, float epsilon) noexcept {
  try {
    PreparedCpuFloat32RmsNorm prepared(input, weight, output, epsilon,
                                       RmsNormWeightKind::Direct);
    const auto &shape = prepared.input().tensor().desc().shape;
    if (shape.size() != 2 || static_cast<std::size_t>(shape[0]) != rows ||
        static_cast<std::size_t>(shape[1]) != width)
      ::vulformer::process_fatal_invariant("deepseek v2 m17 execution invariant");
    CpuFloat32DensePrimitiveExecutor{}.execute(prepared);
  } catch (...) {
    ::vulformer::process_fatal_invariant("deepseek v2 m17 execution invariant");
  }
}

// Adds two retained or transient V2 activations through the common CPU owner.
void residual_add(const ModelExecutionTensorBinding &left,
                  const ModelExecutionTensorBinding &right,
                  const ModelExecutionTensorBinding &output,
                  std::size_t count) noexcept {
  try {
    PreparedCpuFloat32ResidualAdd prepared(as_input(left), as_input(right),
                                           output);
    if (prepared.output().tensor().desc().element_count != count)
      ::vulformer::process_fatal_invariant("deepseek v2 m17 execution invariant");
    CpuFloat32DensePrimitiveExecutor{}.execute(prepared);
  } catch (...) {
    ::vulformer::process_fatal_invariant("deepseek v2 m17 execution invariant");
  }
}

class DeepSeekV2TensorArena {
public:
  explicit DeepSeekV2TensorArena(std::size_t float_capacity)
      : capacity_bytes_(checked_multiply(float_capacity, sizeof(float),
                                         "DeepSeek V2 tensor arena")),
        storage_(TensorStorage::make_host(Place::local_cpu(),
                                          TensorMemoryKind::HostPageable,
                                          capacity_bytes_)) {}

  ModelExecutionTensorBinding output(const TensorDesc &desc) {
    const auto offset = layout_.append(desc, alignof(float));
    if (offset > capacity_bytes_ || desc.byte_size > capacity_bytes_ - offset)
      throw DeepSeekV2Invalid("DeepSeek V2 tensor arena capacity exceeded");
    return ModelExecutionTensorBinding::output(
        TensorHandle(desc, storage_, offset, desc.byte_size));
  }

  void reset() noexcept { layout_ = TensorArenaLayout{}; }

private:
  std::size_t capacity_bytes_ = 0;
  TensorArenaLayout layout_;
  std::shared_ptr<TensorStorage> storage_;
};

// Plans the exact byte arena for selected activations and Float32 logits.
std::size_t retained_arena_bytes(const DeepSeekV2ResolvedConfig &config,
                                 std::size_t rows, ActivationStorageMode mode) {
  const auto elements = checked_multiply(rows, config.hidden_width,
                                         "DeepSeek V2 retained activation");
  const auto selected = checked_multiply(
      checked_multiply(elements, std::size_t{3},
                       "DeepSeek V2 retained activation"),
      activation_storage_size(mode), "DeepSeek V2 retained activation");
  const auto aligned =
      checked_add(selected, std::size_t{3}, "DeepSeek V2 retained alignment") &
      ~std::size_t{3};
  return checked_add(
      aligned,
      checked_multiply(checked_multiply(rows, config.vocabulary_size,
                                        "DeepSeek V2 retained logits"),
                       sizeof(float), "DeepSeek V2 retained logits"),
      "DeepSeek V2 retained arena");
}

float silu(float value) noexcept { return value / (1.0f + std::exp(-value)); }

void rotate_deepseek_projection(const ModelExecutionTensorBinding &input,
                                const ModelExecutionTensorBinding &output,
                                std::size_t rows, std::size_t heads,
                                std::size_t width, std::size_t position_offset,
                                const DeepSeekV2RopeConfig &rope) {
  execute_cpu_rotary(
      input, output, {rows, heads, width, width, position_offset},
      rope.inverse_frequencies, rope.attention_factor, rope.split_half);
}

struct DeepSeekV2ProductionLayerPlan {
  ModelExecutionTensorBinding normalized;
  ModelExecutionTensorBinding query_ingress;
  ModelExecutionTensorBinding query;
  ModelExecutionTensorBinding kv_a;
  ModelExecutionTensorBinding latent;
  ModelExecutionTensorBinding raw_rotary;
  ModelExecutionTensorBinding rotary;
  ModelExecutionTensorBinding raw_query_rotary;
  ModelExecutionTensorBinding query_rotary;
  ModelExecutionTensorBinding visible_latent;
  ModelExecutionTensorBinding expanded_kv;
  ModelExecutionTensorBinding scores;
  ModelExecutionTensorBinding context;
  ModelExecutionTensorBinding attention_output;
  ModelExecutionTensorBinding attention_residual;
  ModelExecutionTensorBinding post_norm;
  ModelExecutionTensorBinding gate;
  ModelExecutionTensorBinding up;
  ModelExecutionTensorBinding product;
  ModelExecutionTensorBinding mlp_output;
  ModelExecutionTensorBinding router_logits;
  ModelExecutionTensorBinding routed_output;
  ModelExecutionTensorBinding shared_output;
  ModelExecutionTensorBinding expert_input;
  ModelExecutionTensorBinding expert_gate;
  ModelExecutionTensorBinding expert_up;
  ModelExecutionTensorBinding expert_product;
  ModelExecutionTensorBinding expert_output;
  std::vector<std::size_t> selected_ids;
  std::vector<float> selected_weights;
};

// One resolved inventory owns both admission bytes and exact allocation.
// Dense layers have no router, routed intermediate or selection allocation.
class DeepSeekV2LayerWorkspacePlan {
public:
  DeepSeekV2LayerWorkspacePlan(const DeepSeekV2ResolvedConfig &c,
                               DeepSeekV2LayerKind kind, std::size_t rows,
                               std::size_t visible_tokens) {
    const auto product = [](std::size_t left, std::size_t right) {
      return checked_multiply(left, right, "DeepSeek V2 layer workspace shape");
    };
    const auto sum = [](std::size_t left, std::size_t right) {
      return checked_add(left, right, "DeepSeek V2 layer workspace shape");
    };
    const auto add = [&](auto member,
                         std::initializer_list<std::size_t> shape) {
      std::vector<std::int64_t> dimensions;
      for (const auto value : shape) {
        const auto converted = checked::try_narrow<std::int64_t>(value);
        if (!converted)
          throw DeepSeekV2Invalid(
              "DeepSeek V2 layer workspace shape overflows");
        dimensions.push_back(converted.value());
      }
      auto desc = TensorDesc::f32(std::move(dimensions));
      layout_.append(desc, alignof(float));
      entries_.push_back({member, std::move(desc)});
    };
    using P = DeepSeekV2ProductionLayerPlan;
    add(&P::normalized, {rows, c.hidden_width});
    if (c.query_low_rank_width)
      add(&P::query_ingress, {rows, c.query_low_rank_width});
    add(&P::query,
        {rows, product(c.query_head_count, sum(c.query_key_nonrotary_width,
                                               c.query_key_rotary_width))});
    add(&P::kv_a, {rows, sum(c.kv_low_rank_width, c.query_key_rotary_width)});
    add(&P::latent, {rows, c.kv_low_rank_width});
    add(&P::raw_rotary, {rows, c.query_key_rotary_width});
    add(&P::rotary, {rows, c.query_key_rotary_width});
    add(&P::raw_query_rotary,
        {rows, product(c.query_head_count, c.query_key_rotary_width)});
    add(&P::query_rotary,
        {rows, product(c.query_head_count, c.query_key_rotary_width)});
    add(&P::visible_latent, {visible_tokens, c.kv_low_rank_width});
    add(&P::expanded_kv,
        {visible_tokens,
         product(c.query_head_count,
                 sum(c.query_key_nonrotary_width, c.value_head_width))});
    add(&P::scores, {rows, c.query_head_count, visible_tokens});
    add(&P::context, {rows, product(c.query_head_count, c.value_head_width)});
    add(&P::attention_output, {rows, c.hidden_width});
    add(&P::attention_residual, {rows, c.hidden_width});
    add(&P::post_norm, {rows, c.hidden_width});
    const auto intermediate = kind == DeepSeekV2LayerKind::Dense
                                  ? c.dense_intermediate_width
                                  : c.shared_expert_intermediate_width;
    add(&P::gate, {rows, intermediate});
    add(&P::up, {rows, intermediate});
    add(&P::product, {rows, intermediate});
    add(&P::mlp_output, {rows, c.hidden_width});
    if (kind == DeepSeekV2LayerKind::Moe) {
      add(&P::router_logits, {rows, c.routed_expert_count});
      add(&P::routed_output, {rows, c.hidden_width});
      add(&P::shared_output, {rows, c.hidden_width});
      // A selected expert occurs at most once per input row. Expert projections
      // gather one expert at a time, so they need rows, not rows * top_k.
      add(&P::expert_input, {rows, c.hidden_width});
      add(&P::expert_gate, {rows, c.routed_expert_intermediate_width});
      add(&P::expert_up, {rows, c.routed_expert_intermediate_width});
      add(&P::expert_product, {rows, c.routed_expert_intermediate_width});
      add(&P::expert_output, {rows, c.hidden_width});
      selection_count_ = product(rows, c.selected_expert_count);
    }
  }

  std::size_t float_capacity() const noexcept {
    return layout_.bytes() / sizeof(float);
  }

  DeepSeekV2ProductionLayerPlan allocate(DeepSeekV2TensorArena &arena) const {
    std::vector<ModelExecutionTensorBinding> bindings;
    bindings.reserve(entries_.size());
    for (const auto &entry : entries_)
      bindings.emplace_back(arena.output(entry.desc));
    const auto get = [&](auto member) {
      for (std::size_t index = 0; index < entries_.size(); ++index)
        if (entries_[index].member == member)
          return bindings[index];
      return ModelExecutionTensorBinding{};
    };
    using P = DeepSeekV2ProductionLayerPlan;
    return {get(&P::normalized),
            get(&P::query_ingress),
            get(&P::query),
            get(&P::kv_a),
            get(&P::latent),
            get(&P::raw_rotary),
            get(&P::rotary),
            get(&P::raw_query_rotary),
            get(&P::query_rotary),
            get(&P::visible_latent),
            get(&P::expanded_kv),
            get(&P::scores),
            get(&P::context),
            get(&P::attention_output),
            get(&P::attention_residual),
            get(&P::post_norm),
            get(&P::gate),
            get(&P::up),
            get(&P::product),
            get(&P::mlp_output),
            get(&P::router_logits),
            get(&P::routed_output),
            get(&P::shared_output),
            get(&P::expert_input),
            get(&P::expert_gate),
            get(&P::expert_up),
            get(&P::expert_product),
            get(&P::expert_output),
            std::vector<std::size_t>(selection_count_),
            std::vector<float>(selection_count_)};
  }

private:
  struct Entry {
    ModelExecutionTensorBinding DeepSeekV2ProductionLayerPlan::*member;
    TensorDesc desc;
  };
  TensorArenaLayout layout_;
  std::vector<Entry> entries_;
  std::size_t selection_count_ = 0;
};

DeepSeekV2ProductionLayerPlan make_layer_plan(
    DeepSeekV2TensorArena &arena, const DeepSeekV2ResolvedConfig &config,
    DeepSeekV2LayerKind kind, std::size_t rows, std::size_t visible_tokens) {
  return DeepSeekV2LayerWorkspacePlan(config, kind, rows, visible_tokens)
      .allocate(arena);
}

std::size_t production_layer_workspace_float_capacity(
    const DeepSeekV2ResolvedConfig &config, DeepSeekV2LayerKind kind,
    std::size_t rows, std::size_t visible_tokens) {
  return DeepSeekV2LayerWorkspacePlan(config, kind, rows, visible_tokens)
      .float_capacity();
}

enum class DeepSeekV2PreparedUnitKind { Embedding, Layer, Finalization };

class PreparedDeepSeekV2UnitImpl final : public PreparedDeepSeekV2Unit {
public:
  DeepSeekV2PreparedUnitKind kind = DeepSeekV2PreparedUnitKind::Embedding;
  std::size_t index = 0;
  std::size_t rows = 0;
  std::size_t prefix = 0;
  ModelExecutionRequestId request_id;
  std::shared_ptr<const DeepSeekV2ModelPackage> model;
  std::shared_ptr<DeepSeekV2MlaState> state;
  const ModelExecutionTensorBinding *input = nullptr;
  const ModelExecutionTensorBinding *result = nullptr;
  std::shared_ptr<const PreparedCpuFloat32EmbeddingLookup> embedding;
  std::vector<std::int64_t> tokens;
  std::shared_ptr<DeepSeekV2ProductionLayerPlan> layer;
  const ModelExecutionTensorBinding *final_normalized = nullptr;
  std::shared_ptr<const PreparedCpuFloat32RmsNorm> final_norm;
  std::shared_ptr<const PreparedCpuFloat32LinearProjection> final_projection;
  mutable std::optional<ModelOperationIdentity> bound_operation;

  const ModelExecutionTensorBinding &output() const noexcept override {
    return *result;
  }
  std::size_t unit_index() const noexcept override { return index; }
  void execute_cpu() const noexcept override {
    try {
      switch (kind) {
      case DeepSeekV2PreparedUnitKind::Embedding:
        CpuFloat32DensePrimitiveExecutor{}.execute(*embedding);
        return;
      case DeepSeekV2PreparedUnitKind::Layer:
        ::vulformer::process_fatal_invariant("deepseek v2 m17 execution invariant");
      case DeepSeekV2PreparedUnitKind::Finalization:
        CpuFloat32DensePrimitiveExecutor{}.execute(*final_norm);
        CpuFloat32DensePrimitiveExecutor{}.execute(*final_projection);
        return;
      }
    } catch (...) {
      ::vulformer::process_fatal_invariant("deepseek v2 m17 execution invariant");
    }
    ::vulformer::process_fatal_invariant("deepseek v2 m17 execution invariant");
  }
  void bind_operation(ModelOperationIdentity operation) const {
    if (bound_operation && *bound_operation != operation)
      throw DeepSeekV2Invalid("DeepSeek V2 operation rebound");
    bound_operation = operation;
  }
  void
  validate_serving_operation(const ServingOperation &operation) const override {
    operation.validate();
    if (!bound_operation || operation.model_operation != *bound_operation ||
        operation.unit_identity.request_id != request_id ||
        operation.unit_identity.unit_index != index ||
        operation.yielded_kind != ServingYieldedOperationKind::DeepSeekV2Unit)
      throw DeepSeekV2Invalid("DeepSeek V2 exact operation mismatch");
  }
  void
  validate_against(const ModelExecutionUnitTensorBindings &bindings) const {
    bindings.validate();
    if (bindings.unit_identity().request_id != request_id ||
        bindings.unit_identity().unit_index != index ||
        !same_model_execution_tensor_view(bindings.output().tensor(),
                                          output().tensor()))
      throw DeepSeekV2Invalid("DeepSeek V2 unit binding mismatch");
  }
};

ModelExecutionTask
deepseek_v2_unit_task(std::shared_ptr<const PreparedDeepSeekV2UnitImpl> plan) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  auto result = co_await unit.execute<OperationKind::DeepSeekV2Unit>(
      DeepSeekV2UnitRequest{std::move(plan)});
  co_return unit.finish(std::move(result.output));
}

} // namespace

DeepSeekV2M17Requirements
plan_r10_1b_deepseek_v2_step(const DeepSeekV2ModelPackage &model,
                             const DeepSeekV2MlaState &state,
                             std::size_t token_count) {
  const auto &config = model.config();
  if (!token_count || state.geometry().layer_count != config.layer_count ||
      state.geometry().kv_low_rank_width != config.kv_low_rank_width ||
      state.geometry().rotary_key_width != config.query_key_rotary_width)
    throw DeepSeekV2Invalid("invalid DeepSeek V2 M17 step geometry");
  return plan_r10_1b_deepseek_v2_step(model, token_count,
                                      state.committed_tokens(),
                                      state.geometry().token_capacity);
}

DeepSeekV2M17Requirements plan_r10_1b_deepseek_v2_step(
    const DeepSeekV2ModelPackage &model, std::size_t token_count,
    std::size_t committed_tokens, std::size_t state_token_capacity) {
  const auto &config = model.config();
  auto result = plan_r10_1b_deepseek_v2_geometry(
      config, token_count, committed_tokens, state_token_capacity);
  result.workspace_float_capacity = 0;
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    result.workspace_float_capacity =
        std::max(result.workspace_float_capacity,
                 production_layer_workspace_float_capacity(
                     config, model.layer(layer).kind, token_count,
                     committed_tokens + token_count));
  return result;
}

DeepSeekV2M17Requirements plan_r10_1b_deepseek_v2_geometry(
    const DeepSeekV2ResolvedConfig &config, std::size_t token_count,
    std::size_t committed_tokens, std::size_t state_token_capacity) {
  const auto planned = plan_r10_1a_deepseek_v2_execution(
      config, token_count, committed_tokens, state_token_capacity);
  DeepSeekV2M17Requirements result;
  const auto activation =
      checked_multiply(checked_multiply(token_count, config.hidden_width,
                                        "DeepSeek V2 activation rows"),
                       std::size_t{3}, "DeepSeek V2 activation arena");
  result.tensor_arena_float_capacity =
      checked_add(activation,
                  checked_multiply(token_count, config.vocabulary_size,
                                   "DeepSeek V2 logit arena"),
                  "DeepSeek V2 tensor arena");
  result.workspace_float_capacity = 0;
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    result.workspace_float_capacity =
        std::max(result.workspace_float_capacity,
                 production_layer_workspace_float_capacity(
                     config,
                     layer < config.first_moe_layer ? DeepSeekV2LayerKind::Dense
                                                    : DeepSeekV2LayerKind::Moe,
                     token_count, committed_tokens + token_count));
  result.expert_selection_capacity = planned.expert_selection_capacity;
  result.logit_float_capacity = planned.logit_float_capacity;
  return result;
}

class DeepSeekV2StepPlan::Impl {
public:
  Impl(std::shared_ptr<const DeepSeekV2ModelPackage> model,
       std::shared_ptr<DeepSeekV2MlaState> state,
       ModelExecutionRequestId request_id, std::vector<std::int64_t> tokens,
       DeepSeekV2M17ExecutionLimits limits,
       const DeepSeekV2TestAdmittedWorkGate &test_work_gate)
      : model(std::move(model)), state(std::move(state)),
        request_id(request_id),
        prefix(this->state ? this->state->committed_tokens() : 0),
        rows(tokens.size()), limits(limits),
        requirements(
            this->model && this->state
                ? plan_r10_1b_deepseek_v2_step(*this->model, *this->state, rows)
                : throw DeepSeekV2Invalid(
                      "invalid DeepSeek V2 step authority")),
        arena(Place::local_cpu(), TensorMemoryKind::HostPageable,
              retained_arena_bytes(this->model->config(), rows,
                                   this->model->activation_storage())),
        workspace_arena(requirements.workspace_float_capacity),
        gate(test_work_gate) {
    if (!request_id.is_valid() ||
        limits.tensor_arena_float_capacity <
            requirements.tensor_arena_float_capacity ||
        limits.workspace_float_capacity <
            requirements.workspace_float_capacity ||
        limits.expert_selection_capacity <
            requirements.expert_selection_capacity ||
        limits.logit_float_capacity < requirements.logit_float_capacity ||
        limits.continuation_capacity < requirements.continuation_capacity ||
        limits.completion_capacity < requirements.completion_capacity ||
        limits.group_capacity < requirements.group_capacity ||
        limits.producer_capacity < requirements.producer_capacity)
      throw DeepSeekV2Invalid("DeepSeek V2 M17 capacity exceeded");
    for (const auto token : tokens)
      if (token < 0 || static_cast<std::size_t>(token) >=
                           this->model->config().vocabulary_size)
        throw DeepSeekV2Invalid("DeepSeek V2 token is out of range");

    positions.resize(rows);
    std::iota(positions.begin(), positions.end(), static_cast<int>(prefix));
    const auto r = static_cast<std::int64_t>(rows);
    const auto h =
        static_cast<std::int64_t>(this->model->config().hidden_width);
    const auto activation_desc = [&](std::vector<std::int64_t> shape) {
      return TensorDesc(
          activation_tensor_dtype(this->model->activation_storage()),
          std::move(shape));
    };
    const auto retained = [&](std::vector<std::int64_t> shape) {
      return std::make_shared<ModelExecutionTensorBinding>(
          ModelExecutionTensorBinding::output(
              arena.allocate(activation_desc(std::move(shape)))));
    };
    activation_a = retained({r, h});
    activation_b = retained({r, h});
    final_normalized = retained({r, h});
    const auto logit_desc = TensorDesc::f32(
        {r, static_cast<std::int64_t>(this->model->config().vocabulary_size)});
    logits = std::make_shared<ModelExecutionTensorBinding>(
        ModelExecutionTensorBinding::output(arena.allocate(logit_desc)));
    observation.mode = this->model->activation_storage();
    observation.retained_activation_elements = checked_multiply(
        checked_multiply(rows, this->model->config().hidden_width,
                         "DeepSeek V2 retained activation observation"),
        std::size_t{3}, "DeepSeek V2 retained activation observation");
    observation.retained_activation_bytes =
        checked_multiply(observation.retained_activation_elements,
                         activation_storage_size(observation.mode),
                         "DeepSeek V2 retained activation observation");
    observation.final_logit_float_elements =
        checked_multiply(rows, this->model->config().vocabulary_size,
                         "DeepSeek V2 final logit observation");

    units.reserve(this->model->config().layer_count + 2);
    auto embedding = std::make_shared<PreparedDeepSeekV2UnitImpl>();
    embedding->kind = DeepSeekV2PreparedUnitKind::Embedding;
    embedding->index = 0;
    embedding->rows = rows;
    embedding->prefix = prefix;
    embedding->request_id = request_id;
    embedding->model = this->model;
    embedding->result = activation_a.get();
    embedding->tokens = tokens;
    embedding->embedding =
        std::make_shared<const PreparedCpuFloat32EmbeddingLookup>(
            std::move(tokens), this->model->global().token_embedding,
            *activation_a);
    units.push_back(embedding);

    for (std::size_t layer_index = 0;
         layer_index < this->model->config().layer_count; ++layer_index) {
      workspace_arena.reset();
      const auto &input =
          layer_index == 0
              ? *activation_a
              : ((layer_index % 2) ? *activation_b : *activation_a);
      const auto &output = (layer_index % 2) ? *activation_a : *activation_b;
      auto layer = std::make_shared<PreparedDeepSeekV2UnitImpl>();
      layer->kind = DeepSeekV2PreparedUnitKind::Layer;
      layer->index = layer_index + 1;
      layer->rows = rows;
      layer->prefix = prefix;
      layer->request_id = request_id;
      layer->model = this->model;
      layer->state = this->state;
      layer->input = &input;
      layer->result = &output;
      layer->layer =
          std::make_shared<DeepSeekV2ProductionLayerPlan>(make_layer_plan(
              workspace_arena, this->model->config(),
              this->model->layer(layer_index).kind, rows, prefix + rows));
      units.push_back(layer);
    }

    const auto &last =
        (this->model->config().layer_count % 2) ? *activation_b : *activation_a;
    auto final = std::make_shared<PreparedDeepSeekV2UnitImpl>();
    final->kind = DeepSeekV2PreparedUnitKind::Finalization;
    final->index = this->model->config().layer_count + 1;
    final->rows = rows;
    final->prefix = prefix;
    final->request_id = request_id;
    final->model = this->model;
    final->input = &last;
    final->result = logits.get();
    final->final_normalized = final_normalized.get();
    final->final_norm = std::make_shared<const PreparedCpuFloat32RmsNorm>(
        as_input(last), this->model->global().final_norm_weight,
        *final_normalized, this->model->config().rms_norm_epsilon,
        RmsNormWeightKind::Direct);
    final->final_projection =
        std::make_shared<const PreparedCpuFloat32LinearProjection>(
            as_input(*final_normalized), this->model->global().output_weight,
            std::nullopt, *logits);
    units.push_back(final);

    std::vector<PreparedArchitectureSemanticUnit> semantic_units;
    semantic_units.reserve(units.size());
    for (const auto &unit : units) {
      std::optional<ModelExecutionTensorBinding> input;
      if (unit->input)
        input.emplace(as_input(*unit->input));
      semantic_units.emplace_back(
          ModelExecutionUnitTensorBindings{{request_id, unit->unit_index()},
                                           std::move(input),
                                           unit->output()},
          unit, deepseek_v2_unit_task,
          [unit](ModelOperationIdentity operation) {
            unit->bind_operation(operation);
          });
    }
    semantic_program = std::make_unique<PreparedArchitectureSemanticProgram>(
        ModelExecutionUnitSequence(request_id,
                                   this->model->config().layer_count),
        std::move(semantic_units));

    if (gate.after_prepare_step)
      gate.after_prepare_step();
  }

  std::shared_ptr<const DeepSeekV2ModelPackage> model;
  std::shared_ptr<DeepSeekV2MlaState> state;
  ModelExecutionRequestId request_id;
  std::size_t prefix = 0;
  std::size_t rows = 0;
  DeepSeekV2M17ExecutionLimits limits;
  DeepSeekV2M17Requirements requirements;
  TensorArena arena;
  DeepSeekV2TensorArena workspace_arena;
  std::shared_ptr<ModelExecutionTensorBinding> activation_a;
  std::shared_ptr<ModelExecutionTensorBinding> activation_b;
  std::shared_ptr<ModelExecutionTensorBinding> final_normalized;
  std::shared_ptr<ModelExecutionTensorBinding> logits;
  std::vector<int> positions;
  std::vector<std::shared_ptr<const PreparedDeepSeekV2UnitImpl>> units;
  std::unique_ptr<PreparedArchitectureSemanticProgram> semantic_program;
  DeepSeekV2ActivationStorageObservation observation;
  DeepSeekV2TestAdmittedWorkGate gate;
  bool began = false;
  bool committed = false;
};

DeepSeekV2StepPlan::DeepSeekV2StepPlan(
    std::shared_ptr<const DeepSeekV2ModelPackage> model,
    std::shared_ptr<DeepSeekV2MlaState> state,
    ModelExecutionRequestId request_id, std::vector<std::int64_t> tokens,
    DeepSeekV2M17ExecutionLimits limits,
    const DeepSeekV2TestAdmittedWorkGate &test_work_gate)
    : impl_(std::make_unique<Impl>(std::move(model), std::move(state),
                                   request_id, std::move(tokens), limits,
                                   test_work_gate)) {}

DeepSeekV2StepPlan::~DeepSeekV2StepPlan() {
  if (impl_ && impl_->began && !impl_->committed)
    impl_->state->discard_step();
}

std::size_t deepseek_v2_physical_workspace_floats_per_row(
    const DeepSeekV2ResolvedConfig &config) {
  return plan_deepseek_cpu_physical_batcher(config, 1, 1, 1)
      .workspace_float_elements();
}

void DeepSeekV2StepPlan::begin_step() {
  if (impl_->began)
    throw DeepSeekV2Invalid("DeepSeek V2 step already began");
  if (impl_->state->gpu_paged())
    impl_->state->prepare_step(impl_->prefix, impl_->rows);
  impl_->state->begin_step(impl_->prefix, impl_->rows);
  impl_->began = true;
  if (impl_->gate.after_begin_step)
    impl_->gate.after_begin_step();
}

std::unique_ptr<ModelExecutionRequestRuntimeController>
DeepSeekV2StepPlan::take_request_progression() {
  return impl_->semantic_program->take_progression();
}

const PreparedArchitectureSemanticProgram &
DeepSeekV2StepPlan::semantic_program() const noexcept {
  return *impl_->semantic_program;
}

void DeepSeekV2StepPlan::validate_commit_preflight() const {
  if (!impl_->began || impl_->committed || !impl_->state->has_candidate_step())
    throw DeepSeekV2Invalid("DeepSeek V2 step is not committable");
}

void DeepSeekV2StepPlan::commit_prevalidated() noexcept {
  try {
    validate_commit_preflight();
    impl_->state->commit_step();
    impl_->committed = true;
  } catch (...) {
    ::vulformer::process_fatal_invariant("deepseek v2 m17 execution invariant");
  }
}

void DeepSeekV2StepPlan::discard() noexcept {
  if (impl_->began && !impl_->committed) {
    impl_->state->discard_step();
    impl_->began = false;
  }
}

std::span<const int> DeepSeekV2StepPlan::logical_positions() const noexcept {
  return impl_->positions;
}
const DeepSeekV2ActivationStorageObservation &
DeepSeekV2StepPlan::activation_storage_observation() const noexcept {
  return impl_->observation;
}

void DeepSeekV2StepPlan::copy_terminal_logits(
    std::span<float> destination) const {
  if (destination.size() != impl_->logits->tensor().desc().element_count)
    throw DeepSeekV2Invalid("DeepSeek V2 logit destination mismatch");
  std::copy_n(read(*impl_->logits), destination.size(), destination.begin());
}

DeepSeekV2PhysicalMember
make_deepseek_v2_physical_member(const ServingOperation &operation,
                                 const PendingModelOperation &pending) {
  operation.validate();
  if (pending.kind != OperationKind::DeepSeekV2Unit ||
      !std::holds_alternative<DeepSeekV2UnitRequest>(pending.payload))
    throw DeepSeekV2Invalid("DeepSeek V2 serving operation mismatch");
  const auto &request = std::get<DeepSeekV2UnitRequest>(pending.payload);
  if (!request.prepared)
    throw DeepSeekV2Invalid("DeepSeek V2 serving operation is null");
  request.prepared->validate_serving_operation(operation);
  return {operation, request.prepared};
}

namespace {

ModelExecutionTensorBinding
tensor_view(const ModelExecutionTensorBinding &storage,
            std::size_t float_offset, std::vector<std::int64_t> shape,
            ModelExecutionTensorBindingRole role) {
  const auto desc = TensorDesc::f32(std::move(shape));
  const auto byte_offset = checked_multiply(float_offset, sizeof(float),
                                            "DeepSeek V2 tensor view offset");
  if (byte_offset > storage.tensor().desc().byte_size ||
      desc.byte_size > storage.tensor().desc().byte_size - byte_offset)
    throw DeepSeekV2Invalid("DeepSeek V2 tensor view exceeds storage");
  TensorHandle tensor(desc, storage.tensor().storage(),
                      storage.tensor().offset_bytes() + byte_offset,
                      desc.byte_size);
  switch (role) {
  case ModelExecutionTensorBindingRole::Input:
    return ModelExecutionTensorBinding::input(std::move(tensor));
  case ModelExecutionTensorBindingRole::Output:
    return ModelExecutionTensorBinding::output(std::move(tensor));
  case ModelExecutionTensorBindingRole::Parameter:
    return ModelExecutionTensorBinding::parameter(std::move(tensor));
  }
  ::vulformer::process_fatal_invariant("deepseek v2 m17 execution invariant");
}

std::size_t target_width(std::size_t output_width, std::size_t planned_jobs,
                         std::size_t alignment) {
  if (!output_width || !planned_jobs || !alignment)
    throw DeepSeekV2Invalid("invalid DeepSeek V2 GEMM split");
  const auto capacity =
      checked_add(output_width, planned_jobs - 1, "DeepSeek V2 GEMM split") /
      planned_jobs;
  const auto minimum = std::max<std::size_t>(64, capacity);
  return checked_add(minimum, alignment - 1, "DeepSeek V2 GEMM alignment") /
         alignment * alignment;
}

std::size_t execute_physical_projection(
    DeepSeekV2PhysicalExecutionContext &context,
    std::span<const DeepSeekV2PhysicalMember> members,
    std::span<const ModelExecutionTensorBinding> inputs,
    const TransformerWeightParameter &weight,
    std::span<const ModelExecutionTensorBinding> outputs,
    PhysicalGemmSemantic semantic, std::size_t alignment,
    DeepSeekV2UnitRoundMetrics &metrics, std::size_t row_capacity = 0) {
  if (members.empty() || members.size() != inputs.size() ||
      members.size() != outputs.size() || !context.batcher ||
      !context.max_n_jobs)
    throw DeepSeekV2Invalid("invalid DeepSeek V2 physical projection");
  const auto n = weight.logical_n();
  const auto k = weight.logical_k();
  const auto width =
      std::min(n, target_width(n, context.max_n_jobs, alignment));
  auto gemm = prepare_transformer_cpu_gemm(weight);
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
  key.n_split_alignment = alignment;
  key.target_n_job_width = width;
  key.max_n_jobs = context.max_n_jobs;
  std::uint64_t identity = 1469598103934665603ULL;
  const auto hash = [&](std::uint64_t value) {
    identity ^= value;
    identity *= 1099511628211ULL;
  };
  hash(key.weight.storage_identity);
  hash(key.weight.offset_bytes);
  hash(key.execution_unit);
  hash(static_cast<std::uint64_t>(semantic));
  hash(k);
  hash(n);
  key.prepared_semantic_identity = identity ? identity : 1;
  auto backend = std::make_shared<CpuPhysicalGemmBinding>(
      std::move(gemm), key.prepared_semantic_identity);
  std::vector<PhysicalGemmOperation> operations;
  operations.reserve(members.size());
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto rows = inputs[index].tensor().desc().element_count / k;
    const auto &serving = members[index].serving_operation;
    if (!rows || outputs[index].tensor().desc().element_count != rows * n ||
        serving.unit_identity.unit_index != key.execution_unit)
      throw DeepSeekV2Invalid("incompatible DeepSeek V2 physical member");
    operations.push_back(
        {serving.request, serving.job, serving.unit_identity, serving.operation,
         serving.request_epoch, key, rows,
         cpu_host_physical_range(inputs[index]),
         cpu_host_physical_range(outputs[index]), backend,
         std::make_shared<ExactPhysicalGemmCompletionRoute>(serving)});
  }
  auto claim = context.ready.publish_batch_and_claim(
      std::move(operations),
      {context.max_members,
       row_capacity ? row_capacity : context.max_packed_rows});
  if (claim.members().size() != members.size())
    throw DeepSeekV2Invalid("DeepSeek V2 physical claim mismatch");
  context.batcher->prepare(std::move(claim));
  ++metrics.physical_claims;
  metrics.physical_publications += members.size();
  for (const auto &input : inputs)
    metrics.physical_rows += input.tensor().desc().element_count / k;
  if (members.size() > 1)
    ++metrics.physical_multi_member_claims;
  auto admission = context.batcher->try_admit();
  if (admission == CpuPhysicalBatcherAdmissionStatus::Backpressured)
    admission = context.batcher->wait_admit();
  if (admission != CpuPhysicalBatcherAdmissionStatus::Admitted)
    throw DeepSeekV2Invalid("DeepSeek V2 physical admission failed");
  context.batcher->wait_settle();
  ++metrics.admitted_groups;
  ++metrics.completed_groups;
  ++metrics.acknowledged_groups;
  metrics.physical_deliveries += members.size();
  return (n + width - 1) / width;
}

// This value retains one fully validated V2 cohort and its exact unit policy.
struct ValidatedDeepSeekV2Round {
  std::span<const DeepSeekV2PhysicalMember> members;
  std::vector<std::shared_ptr<const PreparedDeepSeekV2UnitImpl>> prepared;
  DeepSeekV2PreparedUnitKind kind = DeepSeekV2PreparedUnitKind::Embedding;
  std::size_t rows = 0;
  std::uint64_t *next_group_identity = nullptr;
};

// This phase validates and coalesces every V2 member before provider work.
ValidatedDeepSeekV2Round
validate_deepseek_v2_round(std::span<const DeepSeekV2PhysicalMember> members,
                           DeepSeekV2PhysicalExecutionContext &context,
                           std::uint64_t &next_group_identity) {
  if (members.empty() || members.size() > context.max_members)
    throw DeepSeekV2Invalid("DeepSeek V2 physical member capacity exceeded");
  ValidatedDeepSeekV2Round round;
  round.members = members;
  for (const auto &member : members)
    round.rows = checked_add(
        round.rows,
        static_cast<std::size_t>(member.serving_operation.token_count),
        "DeepSeek V2 physical rows");
  if (round.rows > context.max_packed_rows)
    throw DeepSeekV2Invalid("DeepSeek V2 physical row capacity exceeded");
  if (next_group_identity == std::numeric_limits<std::uint64_t>::max())
    throw DeepSeekV2Invalid("DeepSeek V2 group identity exhausted");
  ++next_group_identity;
  round.next_group_identity = &next_group_identity;
  round.prepared.reserve(members.size());
  for (const auto &member : members) {
    auto typed = std::dynamic_pointer_cast<const PreparedDeepSeekV2UnitImpl>(
        member.prepared);
    if (!typed ||
        typed->index !=
            members.front().serving_operation.unit_identity.unit_index ||
        (round.prepared.empty()
             ? reinterpret_cast<std::uintptr_t>(typed->model.get()) !=
                   context.model_package_identity
             : typed->model.get() != round.prepared.front()->model.get()))
      throw DeepSeekV2Invalid("incompatible DeepSeek V2 unit round");
    typed->validate_serving_operation(member.serving_operation);
    std::optional<ModelExecutionTensorBinding> input;
    if (typed->input)
      input.emplace(as_input(*typed->input));
    typed->validate_against({member.serving_operation.unit_identity,
                             std::move(input), typed->output()});
    round.prepared.push_back(std::move(typed));
  }
  round.kind = round.prepared.front()->kind;
  if (!std::all_of(
          round.prepared.begin(), round.prepared.end(),
          [&](const auto &value) { return value->kind == round.kind; }))
    throw DeepSeekV2Invalid("DeepSeek V2 unit semantics do not coalesce");
  return round;
}

// This phase executes a complete V2 embedding unit for the CPU provider.
std::vector<DeepSeekV2UnitResult>
execute_deepseek_v2_embedding(const ValidatedDeepSeekV2Round &round) {
  std::vector<DeepSeekV2UnitResult> results;
  results.reserve(round.prepared.size());
  for (const auto &value : round.prepared) {
    value->execute_cpu();
    results.push_back({value->output().tensor()});
  }
  return results;
}

// This phase executes V2 final normalization and the physical logit projection.
std::vector<DeepSeekV2UnitResult>
execute_deepseek_v2_finalization(const ValidatedDeepSeekV2Round &round,
                                 DeepSeekV2PhysicalExecutionContext &context,
                                 DeepSeekV2UnitRoundMetrics &metrics) {
  const auto &config = round.prepared.front()->model->config();
  std::vector<ModelExecutionTensorBinding> inputs;
  std::vector<ModelExecutionTensorBinding> outputs;
  inputs.reserve(round.prepared.size());
  outputs.reserve(round.prepared.size());
  for (const auto &value : round.prepared) {
    rms_norm(as_input(*value->input), value->model->global().final_norm_weight,
             *value->final_normalized, value->rows, config.hidden_width,
             config.rms_norm_epsilon);
    inputs.emplace_back(as_input(*value->final_normalized));
    outputs.emplace_back(
        ModelExecutionTensorBinding::output(value->result->tensor()));
  }
  execute_physical_projection(
      context, round.members, inputs,
      round.prepared.front()->model->global().output_weight, outputs,
      PhysicalGemmSemantic::FinalProjection, 1, metrics);
  std::vector<DeepSeekV2UnitResult> results;
  results.reserve(round.prepared.size());
  for (const auto &value : round.prepared)
    results.push_back({value->output().tensor()});
  return results;
}

// This owner advances one validated V2 CPU layer through its semantic phases.
class DeepSeekV2CpuLayerProgression {
public:
  DeepSeekV2CpuLayerProgression(const ValidatedDeepSeekV2Round &round,
                                DeepSeekV2PhysicalExecutionContext &context,
                                DeepSeekV2UnitRoundMetrics &metrics)
      : round_(round), context_(context), metrics_(metrics),
        config_(round.prepared.front()->model->config()),
        layer_index_(round.prepared.front()->index - 1),
        parameters_(round.prepared.front()->model->layer(layer_index_)) {}

  void prepare_low_rank_query_and_candidate();
  void publish_candidate();
  void execute_visible_compact_attention();
  void apply_attention_residual_and_norm();
  void execute_feed_forward();
  std::vector<DeepSeekV2UnitResult> finalize_ordered_results();

private:
  using PlanBinding =
      ModelExecutionTensorBinding DeepSeekV2ProductionLayerPlan::*;

  std::size_t project(PlanBinding input,
                      const TransformerWeightParameter &weight,
                      PlanBinding output, PhysicalGemmSemantic semantic,
                      std::size_t alignment = 1, std::size_t row_capacity = 0);
  void activate(const ModelExecutionTensorBinding &gate,
                const ModelExecutionTensorBinding &up,
                const ModelExecutionTensorBinding &product,
                std::size_t count) const noexcept;
  void execute_dense_feed_forward();
  void execute_routed_feed_forward();

  const ValidatedDeepSeekV2Round &round_;
  DeepSeekV2PhysicalExecutionContext &context_;
  DeepSeekV2UnitRoundMetrics &metrics_;
  const DeepSeekV2ResolvedConfig &config_;
  std::size_t layer_index_ = 0;
  const DeepSeekV2LayerParameters &parameters_;
};

// This helper submits one V2 plan-field projection through the physical owner.
std::size_t DeepSeekV2CpuLayerProgression::project(
    PlanBinding input, const TransformerWeightParameter &weight,
    PlanBinding output, PhysicalGemmSemantic semantic, std::size_t alignment,
    std::size_t row_capacity) {
  std::vector<ModelExecutionTensorBinding> inputs;
  std::vector<ModelExecutionTensorBinding> outputs;
  inputs.reserve(round_.prepared.size());
  outputs.reserve(round_.prepared.size());
  for (const auto &value : round_.prepared) {
    inputs.emplace_back(as_input(value->layer.get()->*input));
    outputs.emplace_back(ModelExecutionTensorBinding::output(
        (value->layer.get()->*output).tensor()));
  }
  return execute_physical_projection(context_, round_.members, inputs, weight,
                                     outputs, semantic, alignment, metrics_,
                                     row_capacity);
}

// This helper applies the established V2 SiLU-gate product in place.
void DeepSeekV2CpuLayerProgression::activate(
    const ModelExecutionTensorBinding &gate,
    const ModelExecutionTensorBinding &up,
    const ModelExecutionTensorBinding &product,
    std::size_t count) const noexcept {
  const auto *gate_data = read(gate);
  const auto *up_data = read(up);
  auto *product_data = write(product);
  for (std::size_t index = 0; index < count; ++index)
    product_data[index] = silu(gate_data[index]) * up_data[index];
}

// This phase prepares V2 query and compact candidate values without
// publication.
void DeepSeekV2CpuLayerProgression::prepare_low_rank_query_and_candidate() {
  const auto heads = config_.query_head_count;
  const auto nope = config_.query_key_nonrotary_width;
  const auto rope = config_.query_key_rotary_width;
  const auto qk = nope + rope;
  for (const auto &value : round_.prepared)
    rms_norm(as_input(*value->input), parameters_.input_norm_weight,
             value->layer->normalized, value->rows, config_.hidden_width,
             config_.rms_norm_epsilon);
  auto query_input = &DeepSeekV2ProductionLayerPlan::normalized;
  if (config_.query_low_rank_width) {
    // The nonlinear rank normalization belongs between the two source matrices;
    // use the same physical projection and CPU RMS owner as the KV ingress.
    project(query_input, *parameters_.attention.query_ingress_weight,
            &DeepSeekV2ProductionLayerPlan::query_ingress,
            PhysicalGemmSemantic::AttentionProjection);
    for (const auto &value : round_.prepared)
      rms_norm(as_input(value->layer->query_ingress),
               parameters_.attention.query_latent_norm_weight,
               value->layer->query_ingress, value->rows,
               config_.query_low_rank_width, config_.rms_norm_epsilon);
    query_input = &DeepSeekV2ProductionLayerPlan::query_ingress;
  }
  project(query_input, parameters_.attention.query_weight,
          &DeepSeekV2ProductionLayerPlan::query,
          PhysicalGemmSemantic::AttentionProjection, qk);
  project(&DeepSeekV2ProductionLayerPlan::normalized,
          parameters_.attention.kv_a_weight,
          &DeepSeekV2ProductionLayerPlan::kv_a,
          PhysicalGemmSemantic::AttentionProjection,
          config_.kv_low_rank_width + rope);
  for (const auto &value : round_.prepared) {
    auto &plan = *value->layer;
    const auto *kv_a = read(plan.kv_a);
    auto *latent = write(plan.latent);
    auto *raw_rotary = write(plan.raw_rotary);
    const auto kv_a_width = config_.kv_low_rank_width + rope;
    for (std::size_t row = 0; row < value->rows; ++row) {
      std::copy_n(kv_a + row * kv_a_width, config_.kv_low_rank_width,
                  latent + row * config_.kv_low_rank_width);
      std::copy_n(kv_a + row * kv_a_width + config_.kv_low_rank_width, rope,
                  raw_rotary + row * rope);
    }
    rms_norm(as_input(plan.latent), parameters_.attention.kv_a_norm_weight,
             plan.latent, value->rows, config_.kv_low_rank_width,
             config_.rms_norm_epsilon);
    rotate_deepseek_projection(as_input(plan.raw_rotary), plan.rotary,
                               value->rows, 1, rope, value->prefix,
                               config_.rope);
    const auto *query = read(plan.query);
    auto *raw_query_rotary = write(plan.raw_query_rotary);
    for (std::size_t row = 0; row < value->rows; ++row)
      for (std::size_t head = 0; head < heads; ++head)
        std::copy_n(query + (row * heads + head) * qk + nope, rope,
                    raw_query_rotary + (row * heads + head) * rope);
    rotate_deepseek_projection(as_input(plan.raw_query_rotary),
                               plan.query_rotary, value->rows, heads, rope,
                               value->prefix, config_.rope);
  }
}

// This phase publishes each exact V2 candidate through the established MLA
// state.
void DeepSeekV2CpuLayerProgression::publish_candidate() {
  for (const auto &value : round_.prepared) {
    auto &plan = *value->layer;
    value->state->publish_candidate_layer(
        layer_index_, value->prefix,
        {read(plan.latent), value->rows * config_.kv_low_rank_width},
        {read(plan.rotary), value->rows * config_.query_key_rotary_width});
    auto *visible = write(plan.visible_latent);
    for (std::size_t token = 0; token < value->prefix + value->rows; ++token) {
      value->state->read_normalized_latent(
          layer_index_, token,
          {visible + token * config_.kv_low_rank_width,
           config_.kv_low_rank_width});
    }
  }
}

// This phase executes V2 causal attention over the published compact state.
void DeepSeekV2CpuLayerProgression::execute_visible_compact_attention() {
  const auto heads = config_.query_head_count;
  const auto nope = config_.query_key_nonrotary_width;
  const auto rope = config_.query_key_rotary_width;
  const auto value_width = config_.value_head_width;
  const auto qk = nope + rope;
  project_deepseek_visible_compact_history(
      round_, context_.max_packed_rows, config_.kv_low_rank_width,
      heads * (nope + value_width), tensor_view,
      [&](std::size_t member, const auto &input, const auto &output) {
        execute_physical_projection(
            context_, round_.members.subspan(member, 1), std::span(&input, 1),
            parameters_.attention.kv_b_weight, std::span(&output, 1),
            PhysicalGemmSemantic::AttentionProjection, nope + value_width,
            metrics_);
      });

  const auto attention_scale = config_.attention_scale.value_or(
      1.0f / std::sqrt(static_cast<float>(qk)));
  for (const auto &value : round_.prepared) {
    auto &plan = *value->layer;
    const auto total = value->prefix + value->rows;
    const auto *query = read(plan.query);
    const auto *query_rotary = read(plan.query_rotary);
    const auto *expanded = read(plan.expanded_kv);
    auto *scores = write(plan.scores);
    auto *attention_context = write(plan.context);
    std::fill(attention_context,
              attention_context + value->rows * heads * value_width, 0.0f);
    for (std::size_t row = 0; row < value->rows; ++row)
      for (std::size_t head = 0; head < heads; ++head) {
        const auto visible = value->prefix + row + 1;
        auto *score_row = scores + (row * heads + head) * total;
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::size_t token = 0; token < visible; ++token) {
          const auto *expanded_head = expanded +
                                      token * heads * (nope + value_width) +
                                      head * (nope + value_width);
          float score = 0.0f;
          for (std::size_t column = 0; column < nope; ++column)
            score += query[(row * heads + head) * qk + column] *
                     expanded_head[column];
          const auto cached_rotary =
              value->state->rotary_key(layer_index_, token);
          for (std::size_t column = 0; column < rope; ++column)
            score += query_rotary[(row * heads + head) * rope + column] *
                     cached_rotary[column];
          score_row[token] = score * attention_scale;
          maximum = std::max(maximum, score_row[token]);
        }
        float denominator = 0.0f;
        for (std::size_t token = 0; token < visible; ++token) {
          score_row[token] = std::exp(score_row[token] - maximum);
          denominator += score_row[token];
        }
        for (std::size_t token = 0; token < visible; ++token) {
          const auto probability = score_row[token] / denominator;
          score_row[token] = probability;
          const auto *expanded_head = expanded +
                                      token * heads * (nope + value_width) +
                                      head * (nope + value_width) + nope;
          for (std::size_t column = 0; column < value_width; ++column)
            attention_context[(row * heads + head) * value_width + column] +=
                probability * expanded_head[column];
        }
      }
  }
  project(&DeepSeekV2ProductionLayerPlan::context,
          parameters_.attention.output_weight,
          &DeepSeekV2ProductionLayerPlan::attention_output,
          PhysicalGemmSemantic::AttentionProjection);
}

// This phase preserves the V2 attention residual and normalization order.
void DeepSeekV2CpuLayerProgression::apply_attention_residual_and_norm() {
  for (const auto &value : round_.prepared) {
    residual_add(as_input(*value->input), value->layer->attention_output,
                 value->layer->attention_residual,
                 value->rows * config_.hidden_width);
    rms_norm(as_input(value->layer->attention_residual),
             parameters_.post_attention_norm_weight, value->layer->post_norm,
             value->rows, config_.hidden_width, config_.rms_norm_epsilon);
  }
}

// This phase executes the V2 dense gate/up/activation/down sequence.
void DeepSeekV2CpuLayerProgression::execute_dense_feed_forward() {
  const auto &mlp = *parameters_.dense_mlp;
  project(&DeepSeekV2ProductionLayerPlan::post_norm, mlp.gate_weight,
          &DeepSeekV2ProductionLayerPlan::gate,
          PhysicalGemmSemantic::FfnProjection);
  project(&DeepSeekV2ProductionLayerPlan::post_norm, mlp.up_weight,
          &DeepSeekV2ProductionLayerPlan::up,
          PhysicalGemmSemantic::FfnProjection);
  for (const auto &value : round_.prepared)
    activate(value->layer->gate, value->layer->up, value->layer->product,
             value->rows * config_.dense_intermediate_width);
  project(&DeepSeekV2ProductionLayerPlan::product, mlp.down_weight,
          &DeepSeekV2ProductionLayerPlan::mlp_output,
          PhysicalGemmSemantic::FfnProjection);
}

// This phase executes V2 routing, experts, shared expert, and their merge.
void DeepSeekV2CpuLayerProgression::execute_routed_feed_forward() {
  const auto &moe = *parameters_.moe;
  project(&DeepSeekV2ProductionLayerPlan::post_norm, moe.router_weight,
          &DeepSeekV2ProductionLayerPlan::router_logits,
          PhysicalGemmSemantic::FfnProjection);
  for (const auto &value : round_.prepared) {
    auto &plan = *value->layer;
    select_r10_1a_deepseek_v2_routes(
        {read(plan.router_logits), value->rows * config_.routed_expert_count},
        config_.routed_expert_count, config_.selected_expert_count,
        config_.normalize_selected_probabilities, config_.routed_scaling_factor,
        plan.selected_ids, plan.selected_weights);
    std::fill(write(plan.routed_output),
              write(plan.routed_output) + value->rows * config_.hidden_width,
              0.0f);
  }
  for (std::size_t expert = 0; expert < config_.routed_expert_count; ++expert) {
    std::vector<DeepSeekV2PhysicalMember> expert_members;
    std::vector<std::size_t> active_members;
    std::vector<std::vector<std::size_t>> selected_indices;
    std::vector<ModelExecutionTensorBinding> expert_inputs;
    std::vector<ModelExecutionTensorBinding> expert_gate;
    std::vector<ModelExecutionTensorBinding> expert_up;
    std::vector<ModelExecutionTensorBinding> expert_product;
    std::vector<ModelExecutionTensorBinding> expert_output;
    for (std::size_t member_index = 0; member_index < round_.prepared.size();
         ++member_index) {
      const auto &value = round_.prepared[member_index];
      std::vector<std::size_t> selected_for_member;
      for (std::size_t selected = 0;
           selected < value->layer->selected_ids.size(); ++selected)
        if (value->layer->selected_ids[selected] == expert)
          selected_for_member.push_back(selected);
      if (selected_for_member.empty())
        continue;
      const auto count = selected_for_member.size();
      auto expert_input =
          tensor_view(value->layer->expert_input, 0,
                      {static_cast<std::int64_t>(count),
                       static_cast<std::int64_t>(config_.hidden_width)},
                      ModelExecutionTensorBindingRole::Input);
      auto *gathered = write(expert_input);
      const auto *post_norm = read(value->layer->post_norm);
      for (std::size_t gathered_row = 0; gathered_row < count; ++gathered_row) {
        const auto logical_row =
            selected_for_member[gathered_row] / config_.selected_expert_count;
        std::copy_n(post_norm + logical_row * config_.hidden_width,
                    config_.hidden_width,
                    gathered + gathered_row * config_.hidden_width);
      }
      expert_members.push_back(round_.members[member_index]);
      active_members.push_back(member_index);
      selected_indices.push_back(std::move(selected_for_member));
      expert_inputs.push_back(std::move(expert_input));
      const auto routed = config_.routed_expert_intermediate_width;
      expert_gate.push_back(tensor_view(
          value->layer->expert_gate, 0,
          {static_cast<std::int64_t>(count), static_cast<std::int64_t>(routed)},
          ModelExecutionTensorBindingRole::Output));
      expert_up.push_back(tensor_view(
          value->layer->expert_up, 0,
          {static_cast<std::int64_t>(count), static_cast<std::int64_t>(routed)},
          ModelExecutionTensorBindingRole::Output));
      expert_product.push_back(tensor_view(
          value->layer->expert_product, 0,
          {static_cast<std::int64_t>(count), static_cast<std::int64_t>(routed)},
          ModelExecutionTensorBindingRole::Output));
      expert_output.push_back(
          tensor_view(value->layer->expert_output, 0,
                      {static_cast<std::int64_t>(count),
                       static_cast<std::int64_t>(config_.hidden_width)},
                      ModelExecutionTensorBindingRole::Output));
    }
    if (expert_members.empty())
      continue;
    const auto &expert_parameters = moe.routed_experts[expert];
    execute_physical_projection(context_, expert_members, expert_inputs,
                                expert_parameters.gate_weight, expert_gate,
                                PhysicalGemmSemantic::FfnProjection, 1,
                                metrics_, context_.max_routed_rows);
    execute_physical_projection(context_, expert_members, expert_inputs,
                                expert_parameters.up_weight, expert_up,
                                PhysicalGemmSemantic::FfnProjection, 1,
                                metrics_, context_.max_routed_rows);
    for (std::size_t index = 0; index < expert_members.size(); ++index)
      activate(expert_gate[index], expert_up[index], expert_product[index],
               selected_indices[index].size() *
                   config_.routed_expert_intermediate_width);
    execute_physical_projection(context_, expert_members, expert_product,
                                expert_parameters.down_weight, expert_output,
                                PhysicalGemmSemantic::FfnProjection, 1,
                                metrics_, context_.max_routed_rows);
    for (std::size_t active = 0; active < active_members.size(); ++active) {
      auto &plan = *round_.prepared[active_members[active]]->layer;
      const auto *expert_values = read(expert_output[active]);
      auto *routed_values = write(plan.routed_output);
      for (std::size_t gathered_row = 0;
           gathered_row < selected_indices[active].size(); ++gathered_row) {
        const auto selected = selected_indices[active][gathered_row];
        const auto logical_row = selected / config_.selected_expert_count;
        for (std::size_t column = 0; column < config_.hidden_width; ++column)
          accumulate_cpu_expert_contribution(
              expert_values[gathered_row * config_.hidden_width + column],
              plan.selected_weights[selected],
              routed_values[logical_row * config_.hidden_width + column]);
      }
    }
  }
  project(&DeepSeekV2ProductionLayerPlan::post_norm,
          moe.shared_expert.gate_weight, &DeepSeekV2ProductionLayerPlan::gate,
          PhysicalGemmSemantic::FfnProjection);
  project(&DeepSeekV2ProductionLayerPlan::post_norm,
          moe.shared_expert.up_weight, &DeepSeekV2ProductionLayerPlan::up,
          PhysicalGemmSemantic::FfnProjection);
  for (const auto &value : round_.prepared)
    activate(value->layer->gate, value->layer->up, value->layer->product,
             value->rows * config_.shared_expert_intermediate_width);
  project(&DeepSeekV2ProductionLayerPlan::product,
          moe.shared_expert.down_weight,
          &DeepSeekV2ProductionLayerPlan::shared_output,
          PhysicalGemmSemantic::FfnProjection);
  for (const auto &value : round_.prepared)
    residual_add(as_input(value->layer->routed_output),
                 value->layer->shared_output, value->layer->mlp_output,
                 value->rows * config_.hidden_width);
}

// This phase executes the existing V2 dense or routed/shared FFN policy.
void DeepSeekV2CpuLayerProgression::execute_feed_forward() {
  if (parameters_.kind == DeepSeekV2LayerKind::Dense)
    execute_dense_feed_forward();
  else
    execute_routed_feed_forward();
}

// This phase merges the V2 layer output and transfers results in member order.
std::vector<DeepSeekV2UnitResult>
DeepSeekV2CpuLayerProgression::finalize_ordered_results() {
  std::vector<DeepSeekV2UnitResult> results;
  results.reserve(round_.prepared.size());
  for (const auto &value : round_.prepared) {
    residual_add(as_input(value->layer->attention_residual),
                 value->layer->mlp_output, *value->result,
                 value->rows * config_.hidden_width);
    results.push_back({value->output().tensor()});
  }
  return results;
}

} // namespace

std::vector<DeepSeekV2UnitResult> execute_deepseek_v2_unit_round(
    CpuExecutionProducer *producer, std::uint64_t &group_identity,
    std::span<const DeepSeekV2PhysicalMember> members,
    DeepSeekV2PhysicalExecutionContext &context,
    DeepSeekV2UnitRoundMetrics &metrics) {
  auto round = validate_deepseek_v2_round(members, context, group_identity);
  metrics.model_coroutine_units += round.members.size();

  if (round.kind == DeepSeekV2PreparedUnitKind::Embedding)
    return execute_deepseek_v2_embedding(round);
  if (!producer || !*producer || !context.batcher)
    throw DeepSeekV2Invalid("DeepSeek V2 CPU physical owner is unavailable");
  if (round.kind == DeepSeekV2PreparedUnitKind::Finalization)
    return execute_deepseek_v2_finalization(round, context, metrics);

  DeepSeekV2CpuLayerProgression progression(round, context, metrics);
  progression.prepare_low_rank_query_and_candidate();
  progression.publish_candidate();
  progression.execute_visible_compact_attention();
  progression.apply_attention_residual_and_norm();
  progression.execute_feed_forward();
  return progression.finalize_ordered_results();
}

} // namespace vulformer
