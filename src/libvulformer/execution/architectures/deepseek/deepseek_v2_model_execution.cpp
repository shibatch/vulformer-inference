#include "execution/architectures/deepseek/deepseek_v2_model_execution.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"

#include "execution/architectures/common/operation_driver.hpp"
#include "execution/cpu_provider/cpu_expert_routes.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_rotary.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "gemm_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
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

std::size_t vector_count(std::initializer_list<std::size_t> values,
                         const char *owner) {
  std::size_t result = 0;
  for (const auto value : values)
    result = checked_add(result, value, owner);
  return result;
}

std::size_t
layer_workspace_float_capacity(const DeepSeekV2ResolvedConfig &config,
                               std::size_t rows, std::size_t visible_tokens,
                               DeepSeekV2LayerKind kind) {
  const auto hidden = checked_multiply(rows, config.hidden_width,
                                       "DeepSeek V2 hidden workspace");
  const auto query = checked_multiply(
      rows,
      checked_multiply(config.query_head_count,
                       checked_add(config.query_key_nonrotary_width,
                                   config.query_key_rotary_width,
                                   "DeepSeek V2 query/key width"),
                       "DeepSeek V2 query row width"),
      "DeepSeek V2 query workspace");
  const auto query_nonrotary = checked_multiply(
      rows,
      checked_multiply(config.query_head_count,
                       config.query_key_nonrotary_width,
                       "DeepSeek V2 non-rotary query row width"),
      "DeepSeek V2 non-rotary query workspace");
  const auto query_rotary = checked_multiply(
      rows,
      checked_multiply(config.query_head_count, config.query_key_rotary_width,
                       "DeepSeek V2 rotary query row width"),
      "DeepSeek V2 rotary query workspace");
  const auto latent = checked_multiply(rows, config.kv_low_rank_width,
                                       "DeepSeek V2 latent workspace");
  const auto rotary = checked_multiply(rows, config.query_key_rotary_width,
                                       "DeepSeek V2 rotary workspace");
  const auto expanded_row = checked_multiply(
      config.query_head_count,
      checked_add(config.query_key_nonrotary_width, config.value_head_width,
                  "DeepSeek V2 expanded KV head width"),
      "DeepSeek V2 expanded KV row width");
  const auto scores =
      checked_multiply(checked_multiply(rows, config.query_head_count,
                                        "DeepSeek V2 attention score rows"),
                       visible_tokens, "DeepSeek V2 attention score workspace");
  const auto context = checked_multiply(
      rows,
      checked_multiply(config.query_head_count, config.value_head_width,
                       "DeepSeek V2 context row width"),
      "DeepSeek V2 context workspace");
  const auto intermediate =
      kind == DeepSeekV2LayerKind::Dense
          ? config.dense_intermediate_width
          : std::max(config.routed_expert_intermediate_width,
                     config.shared_expert_intermediate_width);
  const auto mlp =
      checked_multiply(rows, intermediate, "DeepSeek V2 MLP workspace");
  auto result = vector_count(
      {checked_multiply(hidden, 11, "DeepSeek V2 hidden vector count"), query,
       checked_multiply(rows, config.query_low_rank_width,
                        "DeepSeek V2 query ingress workspace"),
       checked_multiply(query_rotary, 3,
                        "DeepSeek V2 rotary-query vector count"),
       query_nonrotary,
       checked_multiply(latent, 5, "DeepSeek V2 latent vector count"),
       checked_multiply(rotary, 4, "DeepSeek V2 rotary vector count"), scores,
       checked_multiply(context, 2, "DeepSeek V2 context vector count"),
       checked_multiply(mlp, 3, "DeepSeek V2 MLP vector count"), expanded_row},
      "DeepSeek V2 layer workspace capacity");
  if (kind == DeepSeekV2LayerKind::Moe) {
    const auto router = checked_multiply(rows, config.routed_expert_count,
                                         "DeepSeek V2 router workspace");
    const auto selected =
        checked_multiply(rows, config.selected_expert_count,
                         "DeepSeek V2 selected-expert workspace");
    result = checked_add(
        result,
        vector_count(
            {checked_multiply(hidden, 4, "DeepSeek V2 MoE hidden vector count"),
             checked_multiply(router, 2, "DeepSeek V2 router vector count"),
             checked_multiply(selected, 2,
                              "DeepSeek V2 selected-weight vector count")},
            "DeepSeek V2 MoE workspace capacity"),
        "DeepSeek V2 layer workspace capacity");
  }
  return result;
}

const float *read_parameter(const ModelExecutionTensorBinding &binding) {
  binding.validate();
  const auto &tensor = binding.tensor();
  const auto &storage = std::as_const(*tensor.storage());
  if (binding.role() != ModelExecutionTensorBindingRole::Parameter ||
      tensor.desc().dtype != TensorDType::Float32 ||
      tensor.place() != Place::local_cpu() || !storage.host_ptr())
    throw DeepSeekV2Invalid("invalid DeepSeek V2 Float32 parameter binding");
  return reinterpret_cast<const float *>(storage.host_ptr() +
                                         tensor.offset_bytes());
}

const float *read_tensor(const ModelExecutionTensorBinding &binding) noexcept {
  const auto &tensor = binding.tensor();
  return reinterpret_cast<const float *>(
      std::as_const(*tensor.storage()).host_ptr() + tensor.offset_bytes());
}

float *write_tensor(const ModelExecutionTensorBinding &binding) noexcept {
  const auto &tensor = binding.tensor();
  return reinterpret_cast<float *>(tensor.storage()->host_ptr() +
                                   tensor.offset_bytes());
}

ModelExecutionTensorBinding make_binding(const TensorDesc &desc, bool output) {
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  TensorHandle tensor(desc, std::move(storage), 0, desc.byte_size);
  return output ? ModelExecutionTensorBinding::output(std::move(tensor))
                : ModelExecutionTensorBinding::input(std::move(tensor));
}

ModelExecutionTensorBinding
as_input(const ModelExecutionTensorBinding &binding) {
  return ModelExecutionTensorBinding::input(binding.tensor());
}

void linear(std::span<const float> input, std::size_t rows,
            std::size_t input_width, const TransformerWeightParameter &weight,
            std::size_t output_width, std::span<float> output) {
  if (!weight.float32_binding_if()) {
    prepare_transformer_cpu_gemm(weight).execute(
        {output.data(), input.data(), static_cast<int>(rows)});
    return;
  }
  const auto *matrix = read_parameter(weight.float32_binding());
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t out = 0; out < output_width; ++out) {
      float value = 0.0f;
      for (std::size_t in = 0; in < input_width; ++in)
        value += input[row * input_width + in] * matrix[out * input_width + in];
      output[row * output_width + out] = value;
    }
}

void rms_norm(std::span<const float> input, std::size_t rows, std::size_t width,
              const ModelExecutionTensorBinding &weight, float epsilon,
              std::span<float> output) noexcept {
  const auto *scale = read_parameter(weight);
  for (std::size_t row = 0; row < rows; ++row) {
    float variance = 0.0f;
    for (std::size_t column = 0; column < width; ++column) {
      const auto value = input[row * width + column];
      variance += value * value;
    }
    variance /= static_cast<float>(width);
    const auto inverse = 1.0f / std::sqrt(variance + epsilon);
    for (std::size_t column = 0; column < width; ++column)
      output[row * width + column] =
          input[row * width + column] * inverse * scale[column];
  }
}

float silu(float value) noexcept { return value / (1.0f + std::exp(-value)); }

void gated_mlp(std::span<const float> input, std::size_t rows,
               std::size_t hidden, std::size_t intermediate,
               const DeepSeekV2MlpParameters &parameters, std::span<float> gate,
               std::span<float> up, std::span<float> product,
               std::span<float> output) {
  linear(input, rows, hidden, parameters.gate_weight, intermediate, gate);
  linear(input, rows, hidden, parameters.up_weight, intermediate, up);
  for (std::size_t index = 0; index < rows * intermediate; ++index)
    product[index] = silu(gate[index]) * up[index];
  linear(product.first(rows * intermediate), rows, intermediate,
         parameters.down_weight, hidden, output);
}

void rotate_deepseek_projection(std::span<const float> input,
                                std::span<float> output, std::size_t rows,
                                std::size_t heads, std::size_t width,
                                std::size_t position_offset,
                                const DeepSeekV2RopeConfig &rope) {
  execute_cpu_rotary(
      input, output, {rows, heads, width, width, position_offset},
      rope.inverse_frequencies, rope.attention_factor, rope.split_half);
}

ModelExecutionTask embedding_task(
    std::shared_ptr<const PreparedCpuFloat32EmbeddingLookup> prepared) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  auto result = co_await unit.execute<OperationKind::EmbeddingLookup>(
      EmbeddingLookupRequest{std::move(prepared)});
  co_return unit.finish(std::move(result.output));
}

ModelExecutionTask
layer_task(std::shared_ptr<const PreparedCpuFloat32DeepSeekV2Layer> prepared) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  auto result = co_await unit.execute<OperationKind::DeepSeekV2Layer>(
      DeepSeekV2LayerRequest{std::move(prepared)});
  co_return unit.finish(std::move(result.output));
}

ModelExecutionTask finalization_task(
    std::shared_ptr<const PreparedCpuFloat32RmsNorm> norm,
    std::shared_ptr<const PreparedCpuFloat32LinearProjection> logits) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  (void)co_await unit.execute<OperationKind::DensePrimitive>(
      DensePrimitiveRequest{std::move(norm)});
  auto result = co_await unit.execute<OperationKind::DensePrimitive>(
      DensePrimitiveRequest{std::move(logits)});
  co_return unit.finish(std::move(result.output));
}

} // namespace

DeepSeekV2ExecutionRequirements
plan_r10_1a_deepseek_v2_execution(const DeepSeekV2ResolvedConfig &config,
                                  std::size_t rows, std::size_t prefix_tokens,
                                  std::size_t state_token_capacity) {
  if (!rows || prefix_tokens > state_token_capacity ||
      rows > state_token_capacity - prefix_tokens || !config.layer_count ||
      !config.hidden_width || !config.vocabulary_size ||
      !config.maximum_sequence_length ||
      prefix_tokens > config.maximum_sequence_length ||
      rows > config.maximum_sequence_length - prefix_tokens)
    throw DeepSeekV2Invalid("invalid DeepSeek V2 execution geometry");
  const auto total =
      checked_add(prefix_tokens, rows, "DeepSeek V2 visible token count");
  const auto selected =
      checked_multiply(rows, config.selected_expert_count,
                       "DeepSeek V2 route selection capacity");
  DeepSeekV2ExecutionRequirements result;
  const auto state_rows = checked_multiply(
      config.layer_count, state_token_capacity, "DeepSeek V2 state rows");
  result.state_float_capacity = checked_multiply(
      state_rows,
      checked_add(config.kv_low_rank_width, config.query_key_rotary_width,
                  "DeepSeek V2 state row width"),
      "DeepSeek V2 state floats");
  const auto dense_layers =
      std::min(config.first_moe_layer, config.layer_count);
  const auto moe_layers = config.layer_count - dense_layers;
  result.workspace_float_capacity = checked_add(
      checked_multiply(layer_workspace_float_capacity(
                           config, rows, total, DeepSeekV2LayerKind::Dense),
                       dense_layers,
                       "DeepSeek V2 dense-layer workspace capacity"),
      checked_multiply(layer_workspace_float_capacity(config, rows, total,
                                                      DeepSeekV2LayerKind::Moe),
                       moe_layers, "DeepSeek V2 MoE-layer workspace capacity"),
      "DeepSeek V2 complete-plan workspace capacity");
  result.expert_selection_capacity = checked_multiply(
      checked_multiply(selected, 2,
                       "DeepSeek V2 per-layer route identity capacity"),
      moe_layers, "DeepSeek V2 complete-plan route capacity");
  result.logit_float_capacity = checked_multiply(rows, config.vocabulary_size,
                                                 "DeepSeek V2 logit capacity");
  return result;
}

void select_r10_1a_deepseek_v2_routes(
    std::span<const float> router_logits, std::size_t routed_expert_count,
    std::size_t selected_expert_count, bool normalize_selected_probabilities,
    float scaling_factor, std::span<std::size_t> selected_expert_ids,
    std::span<float> selected_expert_weights) {
  if (!routed_expert_count || !selected_expert_count ||
      selected_expert_count > routed_expert_count || router_logits.empty() ||
      router_logits.size() % routed_expert_count ||
      selected_expert_ids.size() !=
          router_logits.size() / routed_expert_count * selected_expert_count ||
      selected_expert_weights.size() != selected_expert_ids.size() ||
      !std::isfinite(scaling_factor) || !(scaling_factor > 0.0f) ||
      !std::all_of(router_logits.begin(), router_logits.end(),
                   [](float value) { return std::isfinite(value); }))
    throw DeepSeekV2Invalid("invalid DeepSeek V2 route selection");
  const auto rows = router_logits.size() / routed_expert_count;
  CpuSoftmaxExpertSelection selection(routed_expert_count);
  for (std::size_t row = 0; row < rows; ++row)
    selection.select(
        router_logits.subspan(row * routed_expert_count, routed_expert_count),
        selected_expert_ids.subspan(row * selected_expert_count,
                                    selected_expert_count),
        selected_expert_weights.subspan(row * selected_expert_count,
                                        selected_expert_count),
        normalize_selected_probabilities, scaling_factor);
}

class PreparedCpuFloat32DeepSeekV2Layer::Impl {
public:
  Impl(std::shared_ptr<const DeepSeekV2ModelPackage> package, std::size_t layer,
       ModelExecutionTensorBinding input, ModelExecutionTensorBinding output,
       std::shared_ptr<DeepSeekV2MlaState> state, std::size_t prefix,
       std::size_t rows, DeepSeekV2LayerTrace *trace)
      : package(std::move(package)), layer(layer), input(std::move(input)),
        output(std::move(output)), state(std::move(state)), prefix(prefix),
        rows(rows), trace(trace) {
    if (!this->package || !this->state || !this->trace)
      throw DeepSeekV2Invalid("invalid DeepSeek V2 layer operation authority");
    const auto &c = this->package->config();
    const auto total = prefix + rows;
    const auto h = rows * c.hidden_width;
    const auto qk = c.query_key_nonrotary_width + c.query_key_rotary_width;
    const auto query_count = rows * c.query_head_count * qk;
    const auto latent_count = rows * c.kv_low_rank_width;
    const auto rotary_count = rows * c.query_key_rotary_width;
    const auto context_count = rows * c.query_head_count * c.value_head_width;
    trace->layer = layer;
    trace->kind = this->package->layer(layer).kind;
    const auto intermediate =
        trace->kind == DeepSeekV2LayerKind::Dense
            ? c.dense_intermediate_width
            : std::max(c.routed_expert_intermediate_width,
                       c.shared_expert_intermediate_width);
    normalized.resize(h);
    query_ingress.resize(checked_multiply(
        rows, c.query_low_rank_width, "DeepSeek V2 query ingress workspace"));
    query.resize(query_count);
    query_rotated.resize(rows * c.query_head_count * c.query_key_rotary_width);
    kv_a.resize(latent_count + rotary_count);
    latent_norm.resize(latent_count);
    rotary_rotated.resize(rotary_count);
    scores.resize(rows * c.query_head_count * total);
    context.resize(context_count);
    attention_output.resize(h);
    attention_residual.resize(h);
    post_norm.resize(h);
    gate.resize(rows * intermediate);
    up.resize(rows * intermediate);
    product.resize(rows * intermediate);
    mlp_output.resize(h);
    if (trace->kind == DeepSeekV2LayerKind::Moe) {
      router_logits.resize(rows * c.routed_expert_count);
      selected_ids.resize(rows * c.selected_expert_count);
      selected_weights.resize(selected_ids.size());
      routed_output.resize(h);
      shared_output.resize(h);
    }
    compressed_latent.resize(latent_count);
    raw_rotary.resize(rotary_count);
    raw_query_rotary.resize(query_rotated.size());
    expanded_token.resize(c.query_head_count *
                          (c.query_key_nonrotary_width + c.value_head_width));

    trace->input_normalized.resize(h);
    trace->query_nonrotary.resize(rows * c.query_head_count *
                                  c.query_key_nonrotary_width);
    trace->query_rotary.resize(query_rotated.size());
    trace->compressed_latent.resize(latent_count);
    trace->normalized_latent.resize(latent_count);
    trace->rotary_key.resize(rotary_count);
    trace->attention_context.resize(context_count);
    trace->attention_output.resize(h);
    trace->attention_residual.resize(h);
    trace->post_attention_normalized.resize(h);
    trace->mlp_output.resize(h);
    trace->layer_output.resize(h);
    if (trace->kind == DeepSeekV2LayerKind::Moe) {
      trace->router_logits.resize(router_logits.size());
      trace->selected_expert_ids.resize(selected_ids.size());
      trace->selected_expert_weights.resize(selected_weights.size());
      trace->routed_expert_merge.resize(h);
      trace->shared_expert_output.resize(h);
    }
    const auto actual_workspace =
        vector_count({normalized.size(),
                      query_ingress.size(),
                      query.size(),
                      query_rotated.size(),
                      kv_a.size(),
                      latent_norm.size(),
                      rotary_rotated.size(),
                      scores.size(),
                      context.size(),
                      attention_output.size(),
                      attention_residual.size(),
                      post_norm.size(),
                      gate.size(),
                      up.size(),
                      product.size(),
                      mlp_output.size(),
                      router_logits.size(),
                      selected_weights.size(),
                      routed_output.size(),
                      shared_output.size(),
                      compressed_latent.size(),
                      raw_rotary.size(),
                      raw_query_rotary.size(),
                      expanded_token.size(),
                      trace->input_normalized.size(),
                      trace->query_nonrotary.size(),
                      trace->query_rotary.size(),
                      trace->compressed_latent.size(),
                      trace->normalized_latent.size(),
                      trace->rotary_key.size(),
                      trace->attention_context.size(),
                      trace->attention_output.size(),
                      trace->attention_residual.size(),
                      trace->post_attention_normalized.size(),
                      trace->router_logits.size(),
                      trace->selected_expert_weights.size(),
                      trace->routed_expert_merge.size(),
                      trace->shared_expert_output.size(),
                      trace->mlp_output.size(),
                      trace->layer_output.size()},
                     "DeepSeek V2 actual layer workspace capacity");
    const auto actual_expert_selection =
        selected_ids.size() + trace->selected_expert_ids.size();
    const auto expected_expert_selection =
        trace->kind == DeepSeekV2LayerKind::Moe
            ? 2 * rows * c.selected_expert_count
            : 0;
    if (actual_workspace !=
            layer_workspace_float_capacity(c, rows, total, trace->kind) ||
        actual_expert_selection != expected_expert_selection)
      throw DeepSeekV2Invalid(
          "DeepSeek V2 layer capacity authority is disconnected");
  }
  std::shared_ptr<const DeepSeekV2ModelPackage> package;
  std::size_t layer;
  ModelExecutionTensorBinding input, output;
  std::shared_ptr<DeepSeekV2MlaState> state;
  std::size_t prefix, rows;
  DeepSeekV2LayerTrace *trace;
  std::vector<float> normalized, query_ingress, query, query_rotated, kv_a,
      latent_norm, rotary_rotated, scores, context, attention_output,
      attention_residual, post_norm, gate, up, product, mlp_output,
      router_logits, selected_weights, routed_output, shared_output;
  std::vector<float> compressed_latent, raw_rotary, raw_query_rotary,
      expanded_token;
  std::vector<std::size_t> selected_ids;
};

PreparedCpuFloat32DeepSeekV2Layer::PreparedCpuFloat32DeepSeekV2Layer(
    std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {
  if (!impl_)
    throw DeepSeekV2Invalid("DeepSeek V2 layer operation is null");
}
PreparedCpuFloat32DeepSeekV2Layer::~PreparedCpuFloat32DeepSeekV2Layer() =
    default;
const ModelExecutionTensorBinding &
PreparedCpuFloat32DeepSeekV2Layer::output() const noexcept {
  return impl_->output;
}

void CpuFloat32DeepSeekV2LayerExecutor::execute(
    const PreparedCpuFloat32DeepSeekV2Layer &prepared) const noexcept {
  try {
    auto &p = *prepared.impl_;
    const auto &c = p.package->config();
    const auto &layer = p.package->layer(p.layer);
    const auto h = c.hidden_width;
    const auto heads = c.query_head_count;
    const auto nope = c.query_key_nonrotary_width;
    const auto rope = c.query_key_rotary_width;
    const auto value = c.value_head_width;
    const auto qk = nope + rope;
    const auto *input = read_tensor(p.input);
    auto *output = write_tensor(p.output);
    rms_norm({input, p.rows * h}, p.rows, h, layer.input_norm_weight,
             c.rms_norm_epsilon, p.normalized);
    if (c.query_low_rank_width) {
      linear(p.normalized, p.rows, h, *layer.attention.query_ingress_weight,
             c.query_low_rank_width, p.query_ingress);
      rms_norm(p.query_ingress, p.rows, c.query_low_rank_width,
               layer.attention.query_latent_norm_weight, c.rms_norm_epsilon,
               p.query_ingress);
      linear(p.query_ingress, p.rows, c.query_low_rank_width,
             layer.attention.query_weight, heads * qk, p.query);
    } else {
      linear(p.normalized, p.rows, h, layer.attention.query_weight, heads * qk,
             p.query);
    }
    linear(p.normalized, p.rows, h, layer.attention.kv_a_weight,
           c.kv_low_rank_width + rope, p.kv_a);
    for (std::size_t row = 0; row < p.rows; ++row) {
      std::copy_n(p.kv_a.data() + row * (c.kv_low_rank_width + rope),
                  c.kv_low_rank_width,
                  p.latent_norm.data() + row * c.kv_low_rank_width);
    }
    std::copy(p.latent_norm.begin(), p.latent_norm.end(),
              p.compressed_latent.begin());
    rms_norm(p.latent_norm, p.rows, c.kv_low_rank_width,
             layer.attention.kv_a_norm_weight, c.rms_norm_epsilon,
             p.latent_norm);
    for (std::size_t row = 0; row < p.rows; ++row)
      std::copy_n(p.kv_a.data() + row * (c.kv_low_rank_width + rope) +
                      c.kv_low_rank_width,
                  rope, p.rotary_rotated.data() + row * rope);
    std::copy(p.rotary_rotated.begin(), p.rotary_rotated.end(),
              p.raw_rotary.begin());
    rotate_deepseek_projection(p.raw_rotary, p.rotary_rotated, p.rows, 1, rope,
                               p.prefix, c.rope);
    for (std::size_t row = 0; row < p.rows; ++row)
      for (std::size_t head = 0; head < heads; ++head)
        std::copy_n(p.query.data() + (row * heads + head) * qk + nope, rope,
                    p.query_rotated.data() + (row * heads + head) * rope);
    std::copy(p.query_rotated.begin(), p.query_rotated.end(),
              p.raw_query_rotary.begin());
    rotate_deepseek_projection(p.raw_query_rotary, p.query_rotated, p.rows,
                               heads, rope, p.prefix, c.rope);
    p.state->publish_candidate_layer(p.layer, p.prefix, p.latent_norm,
                                     p.rotary_rotated);

    const auto total = p.prefix + p.rows;
    const auto scale =
        c.attention_scale.value_or(1.0f / std::sqrt(static_cast<float>(qk)));
    std::vector<float> decoded_latent;
    if (p.state->latent_format())
      decoded_latent.resize(c.kv_low_rank_width);
    const auto stored_latent = [&](std::size_t token) -> std::span<const float> {
      if (!p.state->latent_format())
        return p.state->normalized_latent(p.layer, token);
      p.state->read_normalized_latent(p.layer, token, decoded_latent);
      return decoded_latent;
    };
    std::fill(p.context.begin(), p.context.end(), 0.0f);
    for (std::size_t row = 0; row < p.rows; ++row)
      for (std::size_t head = 0; head < heads; ++head) {
        const auto visible = p.prefix + row + 1;
        auto score_row = std::span<float>(p.scores).subspan(
            (row * heads + head) * total, total);
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::size_t token = 0; token < visible; ++token) {
          linear(stored_latent(token), 1,
                 c.kv_low_rank_width, layer.attention.kv_b_weight,
                 heads * (nope + value), p.expanded_token);
          float score = 0.0f;
          for (std::size_t column = 0; column < nope; ++column)
            score += p.query[(row * heads + head) * qk + column] *
                     p.expanded_token[head * (nope + value) + column];
          const auto cached_rotary = p.state->rotary_key(p.layer, token);
          for (std::size_t column = 0; column < rope; ++column)
            score += p.query_rotated[(row * heads + head) * rope + column] *
                     cached_rotary[column];
          score *= scale;
          score_row[token] = score;
          maximum = std::max(maximum, score);
        }
        float denominator = 0.0f;
        for (std::size_t token = 0; token < visible; ++token) {
          score_row[token] = std::exp(score_row[token] - maximum);
          denominator += score_row[token];
        }
        for (std::size_t token = 0; token < visible; ++token) {
          const auto probability = score_row[token] / denominator;
          score_row[token] = probability;
          linear(stored_latent(token), 1,
                 c.kv_low_rank_width, layer.attention.kv_b_weight,
                 heads * (nope + value), p.expanded_token);
          for (std::size_t column = 0; column < value; ++column)
            p.context[(row * heads + head) * value + column] +=
                probability *
                p.expanded_token[head * (nope + value) + nope + column];
        }
      }
    linear(p.context, p.rows, heads * value, layer.attention.output_weight, h,
           p.attention_output);
    for (std::size_t index = 0; index < p.rows * h; ++index)
      p.attention_residual[index] = input[index] + p.attention_output[index];
    rms_norm(p.attention_residual, p.rows, h, layer.post_attention_norm_weight,
             c.rms_norm_epsilon, p.post_norm);

    if (layer.kind == DeepSeekV2LayerKind::Dense) {
      gated_mlp(p.post_norm, p.rows, h, c.dense_intermediate_width,
                *layer.dense_mlp, p.gate, p.up, p.product, p.mlp_output);
    } else {
      const auto &moe = *layer.moe;
      linear(p.post_norm, p.rows, h, moe.router_weight, c.routed_expert_count,
             p.router_logits);
      select_r10_1a_deepseek_v2_routes(
          p.router_logits, c.routed_expert_count, c.selected_expert_count,
          c.normalize_selected_probabilities, c.routed_scaling_factor,
          p.selected_ids, p.selected_weights);
      std::fill(p.routed_output.begin(), p.routed_output.end(), 0.0f);
      for (std::size_t row = 0; row < p.rows; ++row)
        for (std::size_t slot = 0; slot < c.selected_expert_count; ++slot) {
          const auto selected = row * c.selected_expert_count + slot;
          const auto expert = p.selected_ids[selected];
          gated_mlp(std::span<const float>(p.post_norm).subspan(row * h, h), 1,
                    h, c.routed_expert_intermediate_width,
                    {moe.routed_experts[expert].gate_weight,
                     moe.routed_experts[expert].up_weight,
                     moe.routed_experts[expert].down_weight},
                    p.gate, p.up, p.product, p.mlp_output);
          for (std::size_t column = 0; column < h; ++column)
            p.routed_output[row * h + column] +=
                p.mlp_output[column] * p.selected_weights[selected];
        }
      gated_mlp(p.post_norm, p.rows, h, c.shared_expert_intermediate_width,
                moe.shared_expert, p.gate, p.up, p.product, p.shared_output);
      for (std::size_t index = 0; index < p.rows * h; ++index)
        p.mlp_output[index] = p.routed_output[index] + p.shared_output[index];
    }
    for (std::size_t index = 0; index < p.rows * h; ++index)
      output[index] = p.attention_residual[index] + p.mlp_output[index];

    auto &trace = *p.trace;
    std::copy(p.normalized.begin(), p.normalized.end(),
              trace.input_normalized.begin());
    for (std::size_t row = 0; row < p.rows; ++row)
      for (std::size_t head = 0; head < heads; ++head)
        std::copy_n(p.query.data() + (row * heads + head) * qk, nope,
                    trace.query_nonrotary.data() + (row * heads + head) * nope);
    std::copy(p.query_rotated.begin(), p.query_rotated.end(),
              trace.query_rotary.begin());
    std::copy(p.compressed_latent.begin(), p.compressed_latent.end(),
              trace.compressed_latent.begin());
    std::copy(p.latent_norm.begin(), p.latent_norm.end(),
              trace.normalized_latent.begin());
    std::copy(p.rotary_rotated.begin(), p.rotary_rotated.end(),
              trace.rotary_key.begin());
    std::copy(p.context.begin(), p.context.end(),
              trace.attention_context.begin());
    std::copy(p.attention_output.begin(), p.attention_output.end(),
              trace.attention_output.begin());
    std::copy(p.attention_residual.begin(), p.attention_residual.end(),
              trace.attention_residual.begin());
    std::copy(p.post_norm.begin(), p.post_norm.end(),
              trace.post_attention_normalized.begin());
    std::copy(p.mlp_output.begin(), p.mlp_output.end(),
              trace.mlp_output.begin());
    std::copy_n(output, p.rows * h, trace.layer_output.begin());
    if (layer.kind == DeepSeekV2LayerKind::Moe) {
      std::copy(p.router_logits.begin(), p.router_logits.end(),
                trace.router_logits.begin());
      std::copy(p.selected_ids.begin(), p.selected_ids.end(),
                trace.selected_expert_ids.begin());
      std::copy(p.selected_weights.begin(), p.selected_weights.end(),
                trace.selected_expert_weights.begin());
      std::copy(p.routed_output.begin(), p.routed_output.end(),
                trace.routed_expert_merge.begin());
      std::copy(p.shared_output.begin(), p.shared_output.end(),
                trace.shared_expert_output.begin());
    }
  } catch (...) {
    ::vulformer::process_fatal_invariant("deepseek v2 model execution invariant");
  }
}

std::shared_ptr<const PreparedCpuFloat32DeepSeekV2Layer>
prepare_cpu_float32_deepseek_v2_layer(
    std::shared_ptr<const DeepSeekV2ModelPackage> package, std::size_t layer,
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding output,
    std::shared_ptr<DeepSeekV2MlaState> state, std::size_t prefix,
    std::size_t rows, DeepSeekV2LayerTrace *trace) {
  return std::make_shared<const PreparedCpuFloat32DeepSeekV2Layer>(
      std::make_shared<PreparedCpuFloat32DeepSeekV2Layer::Impl>(
          std::move(package), layer, std::move(input), std::move(output),
          std::move(state), prefix, rows, trace));
}

DeepSeekV2ModelExecutionResult execute_r10_1a_deepseek_v2_model(
    std::shared_ptr<const DeepSeekV2ModelPackage> package,
    std::span<const int> token_ids, std::shared_ptr<DeepSeekV2MlaState> state,
    DeepSeekV2ExecutionLimits limits, OperationDriver &driver) {
  if (!package || !state || token_ids.empty())
    throw DeepSeekV2Invalid("invalid DeepSeek V2 execution request");
  const auto &c = package->config();
  if (state->geometry().layer_count != c.layer_count ||
      state->geometry().kv_low_rank_width != c.kv_low_rank_width ||
      state->geometry().rotary_key_width != c.query_key_rotary_width)
    throw DeepSeekV2Invalid("DeepSeek V2 MLA state geometry mismatch");
  const auto prefix = state->committed_tokens();
  const auto rows = token_ids.size();
  const auto requirements = plan_r10_1a_deepseek_v2_execution(
      c, rows, prefix, state->geometry().token_capacity);
  if (state->required_float_capacity() != requirements.state_float_capacity ||
      limits.workspace_float_capacity < requirements.workspace_float_capacity ||
      limits.expert_selection_capacity <
          requirements.expert_selection_capacity ||
      limits.logit_float_capacity < requirements.logit_float_capacity)
    throw DeepSeekV2Invalid("DeepSeek V2 execution capacity exceeded");
  for (const auto token : token_ids)
    if (token < 0 || static_cast<std::size_t>(token) >= c.vocabulary_size)
      throw DeepSeekV2Invalid("DeepSeek V2 token is out of range");

  DeepSeekV2ModelExecutionResult result;
  result.prefix_tokens = prefix;
  result.rows = rows;
  result.layers.resize(c.layer_count);
  result.embedding.resize(rows * c.hidden_width);
  result.final_normalized.resize(rows * c.hidden_width);
  result.logits.resize(rows * c.vocabulary_size);
  result.argmax_tokens.resize(rows);
  result.publications.reserve(c.layer_count + 3);
  const auto hidden_desc =
      TensorDesc::f32({static_cast<std::int64_t>(rows),
                       static_cast<std::int64_t>(c.hidden_width)});
  auto activation_a = make_binding(hidden_desc, true);
  auto activation_b = make_binding(hidden_desc, true);
  auto final_normalized = make_binding(hidden_desc, true);
  const auto logits_desc =
      TensorDesc::f32({static_cast<std::int64_t>(rows),
                       static_cast<std::int64_t>(c.vocabulary_size)});
  auto logits = make_binding(logits_desc, true);

  std::vector<std::int64_t> tokens(token_ids.begin(), token_ids.end());
  auto embedding = std::make_shared<const PreparedCpuFloat32EmbeddingLookup>(
      std::move(tokens), package->global().token_embedding, activation_a);
  std::vector<std::shared_ptr<const PreparedCpuFloat32DeepSeekV2Layer>> layers;
  layers.reserve(c.layer_count);
  for (std::size_t layer = 0; layer < c.layer_count; ++layer) {
    const auto &input =
        layer == 0 ? activation_a : ((layer % 2) ? activation_b : activation_a);
    const auto &output = (layer % 2) ? activation_a : activation_b;
    layers.push_back(prepare_cpu_float32_deepseek_v2_layer(
        package, layer, as_input(input), output, state, prefix, rows,
        &result.layers[layer]));
  }
  const auto &last = (c.layer_count % 2) ? activation_b : activation_a;
  auto final_norm = std::make_shared<const PreparedCpuFloat32RmsNorm>(
      as_input(last), package->global().final_norm_weight, final_normalized,
      c.rms_norm_epsilon, RmsNormWeightKind::Direct);
  auto final_logits =
      std::make_shared<const PreparedCpuFloat32LinearProjection>(
          as_input(final_normalized), package->global().output_weight,
          std::nullopt, logits);

  std::vector<ModelExecutionTask> tasks;
  tasks.reserve(c.layer_count + 2);
  tasks.push_back(embedding_task(std::move(embedding)));
  for (const auto &layer : layers)
    tasks.push_back(layer_task(layer));
  tasks.push_back(
      finalization_task(std::move(final_norm), std::move(final_logits)));

  ModelExecutionRequestRuntimeController runtime(
      ModelExecutionUnitSequence(ModelExecutionRequestId{1}, c.layer_count));
  state->begin_step(prefix, rows);
  const auto run_unit = [&](ModelExecutionTask task,
                            std::optional<ModelExecutionTensorBinding> input,
                            const ModelExecutionTensorBinding &output) {
    const auto identity = runtime.current_unit_identity();
    runtime.start_current_unit(
        std::move(task),
        ModelExecutionUnitTensorBindings(identity, std::move(input), output));
    while (runtime.has_pending_operation()) {
      result.publications.push_back(runtime.get_pending_operation().kind);
      execute_pending_operation(runtime, driver);
    }
  };
  run_unit(std::move(tasks[0]), std::nullopt, activation_a);
  std::copy_n(read_tensor(as_input(activation_a)), rows * c.hidden_width,
              result.embedding.begin());
  for (std::size_t layer = 0; layer < c.layer_count; ++layer) {
    const auto &input =
        layer == 0 ? activation_a : ((layer % 2) ? activation_b : activation_a);
    const auto &output = (layer % 2) ? activation_a : activation_b;
    run_unit(std::move(tasks[layer + 1]), as_input(input), output);
  }
  run_unit(std::move(tasks.back()), as_input(last), logits);
  if (!runtime.has_terminal_result() || !state->has_candidate_step())
    throw DeepSeekV2Invalid("DeepSeek V2 execution did not settle");
  auto terminal = runtime.take_terminal_result();
  (void)terminal;
  state->commit_step();
  if (state->committed_tokens() != prefix + rows)
    throw DeepSeekV2Invalid("DeepSeek V2 execution did not commit");
  std::copy_n(read_tensor(as_input(final_normalized)), rows * c.hidden_width,
              result.final_normalized.begin());
  std::copy_n(read_tensor(as_input(logits)), rows * c.vocabulary_size,
              result.logits.begin());
  for (std::size_t row = 0; row < rows; ++row) {
    const auto begin = result.logits.begin() + row * c.vocabulary_size;
    result.argmax_tokens[row] = static_cast<int>(std::distance(
        begin, std::max_element(begin, begin + c.vocabulary_size)));
  }
  return result;
}

} // namespace vulformer
