#include "execution/architectures/deepseek/deepseek_v3_model_execution.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"

#include "execution/architectures/common/operation_driver.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>

namespace vulformer {
namespace {

std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *owner) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw DeepSeekV3Invalid(std::string(owner) + " overflows");
  return result.value();
}

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *owner) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw DeepSeekV3Invalid(std::string(owner) + " overflows");
  return result.value();
}

std::size_t vector_count(std::initializer_list<std::size_t> values,
                         const char *owner) {
  std::size_t result = 0;
  for (const auto value : values)
    result = checked_add(result, value, owner);
  return result;
}

const float *read_parameter(const ModelExecutionTensorBinding &binding) {
  binding.validate();
  const auto &tensor = binding.tensor();
  const auto &storage = std::as_const(*tensor.storage());
  if (binding.role() != ModelExecutionTensorBindingRole::Parameter ||
      tensor.desc().dtype != TensorDType::Float32 ||
      tensor.place() != Place::local_cpu() || !storage.host_ptr())
    throw DeepSeekV3Invalid("invalid DeepSeek V3 Float32 parameter binding");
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
            std::size_t input_width, const ModelExecutionTensorBinding &weight,
            std::size_t output_width, std::span<float> output) noexcept {
  const auto *matrix = read_parameter(weight);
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

template <class Mlp>
void gated_mlp(std::span<const float> input, std::size_t rows,
               std::size_t hidden, std::size_t intermediate,
               const Mlp &parameters, std::span<float> gate,
               std::span<float> up, std::span<float> product,
               std::span<float> output) noexcept {
  linear(input, rows, hidden, parameters.gate_weight, intermediate, gate);
  linear(input, rows, hidden, parameters.up_weight, intermediate, up);
  for (std::size_t index = 0; index < rows * intermediate; ++index)
    product[index] = silu(gate[index]) * up[index];
  linear(product.first(rows * intermediate), rows, intermediate,
         parameters.down_weight, hidden, output);
}

// The source stores even/odd coordinates interleaved but the official eager
// operation concatenates all rotated-even values before all rotated-odd values.
void rotate_source_interleaved(std::span<const float> input,
                               std::span<float> output, std::size_t rows,
                               std::size_t heads, std::size_t width,
                               std::size_t position_offset,
                               const DeepSeekV3RopeConfig &rope) noexcept {
  const auto half = width / 2;
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t head = 0; head < heads; ++head)
      for (std::size_t pair = 0; pair < half; ++pair) {
        const auto input_base = (row * heads + head) * width + 2 * pair;
        const auto output_base = (row * heads + head) * width;
        const auto angle = static_cast<float>(position_offset + row) *
                           rope.inverse_frequencies[pair];
        const auto cosine = std::cos(angle) * rope.attention_factor;
        const auto sine = std::sin(angle) * rope.attention_factor;
        output[output_base + pair] =
            input[input_base] * cosine - input[input_base + 1] * sine;
        output[output_base + half + pair] =
            input[input_base + 1] * cosine + input[input_base] * sine;
      }
}

ModelExecutionTask embedding_task(
    std::shared_ptr<const PreparedCpuFloat32EmbeddingLookup> prepared) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  auto result = co_await unit.execute<OperationKind::EmbeddingLookup>(
      EmbeddingLookupRequest{std::move(prepared)});
  co_return unit.finish(std::move(result.output));
}

ModelExecutionTask
layer_task(std::shared_ptr<const PreparedCpuFloat32DeepSeekV3Layer> prepared) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  auto result = co_await unit.execute<OperationKind::DeepSeekV3Layer>(
      DeepSeekV3LayerRequest{std::move(prepared)});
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

std::size_t layer_workspace_float_capacity(const DeepSeekV3ResolvedConfig &c,
                                           std::size_t rows,
                                           std::size_t visible_tokens,
                                           DeepSeekV3LayerKind kind) {
  const auto h =
      checked_multiply(rows, c.hidden_width, "DeepSeek V3 hidden workspace");
  const auto heads = c.query_head_count;
  const auto q_rank = checked_multiply(rows, c.query_low_rank_width,
                                       "DeepSeek V3 query-rank workspace");
  const auto query_rows =
      checked_multiply(rows, heads, "DeepSeek V3 query head rows");
  const auto query_nonrotary =
      checked_multiply(query_rows, c.query_key_nonrotary_width,
                       "DeepSeek V3 nonrotary query workspace");
  const auto query_rotary =
      checked_multiply(query_rows, c.query_key_rotary_width,
                       "DeepSeek V3 rotary query workspace");
  const auto latent = checked_multiply(rows, c.kv_low_rank_width,
                                       "DeepSeek V3 latent workspace");
  const auto rotary = checked_multiply(rows, c.query_key_rotary_width,
                                       "DeepSeek V3 rotary workspace");
  const auto score_rows =
      checked_multiply(rows, heads, "DeepSeek V3 attention score rows");
  const auto scores = checked_multiply(score_rows, visible_tokens,
                                       "DeepSeek V3 attention scores");
  const auto context_width = checked_multiply(
      heads, c.value_head_width, "DeepSeek V3 attention context width");
  const auto context =
      checked_multiply(rows, context_width, "DeepSeek V3 attention context");
  const auto expanded = checked_multiply(
      heads,
      checked_add(c.query_key_nonrotary_width, c.value_head_width,
                  "DeepSeek V3 expanded KV width"),
      "DeepSeek V3 expanded KV row");
  const auto intermediate = kind == DeepSeekV3LayerKind::Dense
                                ? c.dense_intermediate_width
                                : std::max(c.routed_expert_intermediate_width,
                                           c.shared_expert_intermediate_width);
  const auto mlp =
      checked_multiply(rows, intermediate, "DeepSeek V3 MLP workspace");
  auto result = vector_count(
      {checked_multiply(11, h, "DeepSeek V3 hidden vectors"),
       checked_multiply(4, q_rank, "DeepSeek V3 query-rank vectors"),
       checked_multiply(3, query_nonrotary,
                        "DeepSeek V3 nonrotary query vectors"),
       checked_multiply(5, query_rotary, "DeepSeek V3 rotary query vectors"),
       checked_multiply(5, latent, "DeepSeek V3 latent vectors"),
       checked_multiply(5, rotary, "DeepSeek V3 rotary vectors"), scores,
       checked_multiply(2, context, "DeepSeek V3 context vectors"),
       checked_multiply(3, mlp, "DeepSeek V3 MLP vectors"), expanded},
      "DeepSeek V3 layer workspace");
  if (kind == DeepSeekV3LayerKind::Moe) {
    const auto routes =
        checked_multiply(rows, c.routed_expert_count, "DeepSeek V3 route rows");
    const auto selected = checked_multiply(rows, c.selected_expert_count,
                                           "DeepSeek V3 selected rows");
    result = checked_add(
        result,
        vector_count(
            {checked_multiply(4, routes, "DeepSeek V3 route vectors"),
             checked_multiply(2, selected, "DeepSeek V3 selected vectors"),
             checked_multiply(checked_add(c.selected_expert_count, 5,
                                          "DeepSeek V3 expert trace count"),
                              h, "DeepSeek V3 expert trace workspace")},
            "DeepSeek V3 route workspace"),
        "DeepSeek V3 layer workspace");
  }
  return result;
}

std::size_t layer_expert_selection_capacity(const DeepSeekV3ResolvedConfig &c,
                                            std::size_t rows,
                                            DeepSeekV3LayerKind kind) {
  if (kind != DeepSeekV3LayerKind::Moe)
    return 0;
  const auto group_width = c.routed_expert_count / c.expert_group_count;
  return vector_count({c.expert_group_count, group_width, c.routed_expert_count,
                       c.expert_group_count,
                       checked_multiply(rows, c.selected_group_count,
                                        "DeepSeek V3 selected group slots"),
                       checked_multiply(rows, c.selected_expert_count,
                                        "DeepSeek V3 selected expert slots")},
                      "DeepSeek V3 expert selection slots");
}

using RouteCandidate = std::pair<float, std::size_t>;

bool valid_route_geometry(const DeepSeekV3ResolvedConfig &config) noexcept {
  if (!config.routed_expert_count || !config.expert_group_count ||
      config.routed_expert_count % config.expert_group_count ||
      config.routed_expert_count / config.expert_group_count < 2 ||
      !config.selected_group_count ||
      config.selected_group_count > config.expert_group_count ||
      !config.selected_expert_count ||
      config.selected_expert_count > config.routed_expert_count ||
      config.selected_expert_count >
          config.selected_group_count *
              (config.routed_expert_count / config.expert_group_count) ||
      !config.normalize_selected_probabilities ||
      config.router_score_function != DeepSeekV3RouterScoreFunction::Sigmoid ||
      config.router_topk_method !=
          DeepSeekV3RouterTopkMethod::CorrectionBiasGroupLimited ||
      config.moe_layer_frequency != 1 ||
      !std::isfinite(config.routed_scaling_factor) ||
      !(config.routed_scaling_factor > 0.0f))
    return false;
  return true;
}

void source_topk(std::span<RouteCandidate> values, std::size_t count) {
  const auto greater = [](const auto &left, const auto &right) {
    if (left.first != right.first)
      return left.first > right.first;
    return left.second < right.second;
  };
  std::partial_sort(values.begin(), values.begin() + count, values.end(),
                    greater);
}

void select_routes_into(std::span<const float> router_logits,
                        std::span<const float> correction_bias,
                        const DeepSeekV3ResolvedConfig &config,
                        DeepSeekV3RouteSelection &result,
                        std::span<RouteCandidate> group_candidates,
                        std::span<RouteCandidate> group_local_candidates,
                        std::span<RouteCandidate> expert_candidates,
                        std::span<std::uint8_t> admitted_groups) {
  const auto experts = config.routed_expert_count;
  if (!experts || router_logits.empty() || router_logits.size() % experts ||
      correction_bias.size() != experts || !valid_route_geometry(config))
    throw DeepSeekV3Invalid("invalid DeepSeek V3 route selection");
  const auto finite = [](float value) { return std::isfinite(value); };
  if (!std::all_of(router_logits.begin(), router_logits.end(), finite) ||
      !std::all_of(correction_bias.begin(), correction_bias.end(), finite))
    throw DeepSeekV3Invalid("non-finite DeepSeek V3 route selection");

  const auto rows = router_logits.size() / experts;
  const auto group_width = experts / config.expert_group_count;
  const auto group_outputs = checked_multiply(rows, config.selected_group_count,
                                              "DeepSeek V3 selected groups");
  const auto expert_outputs = checked_multiply(
      rows, config.selected_expert_count, "DeepSeek V3 selected experts");
  if (result.sigmoid_scores.size() != router_logits.size() ||
      result.selection_scores.size() != router_logits.size() ||
      result.selected_groups.size() != group_outputs ||
      result.selected_expert_ids.size() != expert_outputs ||
      result.contribution_scores.size() != expert_outputs ||
      result.selected_expert_weights.size() != expert_outputs ||
      group_candidates.size() != config.expert_group_count ||
      group_local_candidates.size() != group_width ||
      expert_candidates.size() != experts ||
      admitted_groups.size() != config.expert_group_count)
    throw DeepSeekV3Invalid("invalid DeepSeek V3 route workspace");

  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t expert = 0; expert < experts; ++expert) {
      const auto index = row * experts + expert;
      result.sigmoid_scores[index] =
          1.0f / (1.0f + std::exp(-router_logits[index]));
      result.selection_scores[index] =
          result.sigmoid_scores[index] + correction_bias[expert];
    }
    for (std::size_t group = 0; group < config.expert_group_count; ++group) {
      for (std::size_t local = 0; local < group_width; ++local)
        group_local_candidates[local] = {
            result
                .selection_scores[row * experts + group * group_width + local],
            local};
      source_topk(group_local_candidates, 2);
      group_candidates[group] = {group_local_candidates[0].first +
                                     group_local_candidates[1].first,
                                 group};
    }
    source_topk(group_candidates, config.selected_group_count);
    std::fill(admitted_groups.begin(), admitted_groups.end(), std::uint8_t{0});
    for (std::size_t slot = 0; slot < config.selected_group_count; ++slot) {
      const auto group = group_candidates[slot].second;
      admitted_groups[group] = 1;
      result.selected_groups[row * config.selected_group_count + slot] = group;
    }
    std::size_t choice_count = 0;
    for (std::size_t expert = 0; expert < experts; ++expert)
      if (admitted_groups[expert / group_width])
        expert_candidates[choice_count++] = {
            result.selection_scores[row * experts + expert], expert};
    source_topk(expert_candidates.first(choice_count),
                config.selected_expert_count);
    float denominator = 1.0e-20f;
    for (std::size_t slot = 0; slot < config.selected_expert_count; ++slot) {
      const auto output = row * config.selected_expert_count + slot;
      const auto expert = expert_candidates[slot].second;
      result.selected_expert_ids[output] = expert;
      result.contribution_scores[output] =
          result.sigmoid_scores[row * experts + expert];
      denominator += result.contribution_scores[output];
    }
    for (std::size_t slot = 0; slot < config.selected_expert_count; ++slot) {
      const auto output = row * config.selected_expert_count + slot;
      result.selected_expert_weights[output] =
          result.contribution_scores[output] / denominator *
          config.routed_scaling_factor;
    }
  }
}

} // namespace

DeepSeekV3ExecutionRequirements
plan_r10_2a_deepseek_v3_execution(const DeepSeekV3ResolvedConfig &config,
                                  std::size_t rows, std::size_t prefix_tokens,
                                  std::size_t state_token_capacity) {
  if (!rows || prefix_tokens > state_token_capacity ||
      rows > state_token_capacity - prefix_tokens || !config.layer_count ||
      !config.hidden_width || !config.vocabulary_size ||
      prefix_tokens > config.maximum_sequence_length ||
      rows > config.maximum_sequence_length - prefix_tokens)
    throw DeepSeekV3Invalid("invalid DeepSeek V3 execution geometry");
  const auto total =
      checked_add(prefix_tokens, rows, "DeepSeek V3 visible token count");
  const auto dense_layers =
      std::min(config.first_moe_layer, config.layer_count);
  const auto moe_layers = config.layer_count - dense_layers;
  if (config.first_moe_layer > config.layer_count ||
      (moe_layers && !valid_route_geometry(config)))
    throw DeepSeekV3Invalid("invalid DeepSeek V3 execution geometry");
  const auto state_rows = checked_multiply(
      config.layer_count, state_token_capacity, "DeepSeek V3 state rows");
  DeepSeekV3ExecutionRequirements result;
  result.state_float_capacity = checked_multiply(
      state_rows,
      checked_add(config.kv_low_rank_width, config.query_key_rotary_width,
                  "DeepSeek V3 compact state row"),
      "DeepSeek V3 compact state capacity");
  const auto layer_workspace = checked_add(
      checked_multiply(layer_workspace_float_capacity(
                           config, rows, total, DeepSeekV3LayerKind::Dense),
                       dense_layers, "DeepSeek V3 dense workspace"),
      checked_multiply(layer_workspace_float_capacity(config, rows, total,
                                                      DeepSeekV3LayerKind::Moe),
                       moe_layers, "DeepSeek V3 MoE workspace"),
      "DeepSeek V3 complete workspace");
  const auto top_level_hidden =
      checked_multiply(checked_multiply(rows, config.hidden_width,
                                        "DeepSeek V3 top-level hidden extent"),
                       5, "DeepSeek V3 top-level hidden ownership");
  result.workspace_float_capacity = checked_add(
      layer_workspace, top_level_hidden, "DeepSeek V3 complete workspace");
  result.expert_selection_capacity =
      moe_layers ? checked_multiply(layer_expert_selection_capacity(
                                        config, rows, DeepSeekV3LayerKind::Moe),
                                    moe_layers, "DeepSeek V3 route capacity")
                 : 0;
  result.logit_float_capacity =
      checked_multiply(checked_multiply(rows, config.vocabulary_size,
                                        "DeepSeek V3 logit extent"),
                       2, "DeepSeek V3 retained and execution logits");
  return result;
}

DeepSeekV3RouteSelection
select_r10_2a_deepseek_v3_routes(std::span<const float> router_logits,
                                 std::span<const float> correction_bias,
                                 const DeepSeekV3ResolvedConfig &config) {
  const auto experts = config.routed_expert_count;
  if (!experts || router_logits.empty() || router_logits.size() % experts ||
      correction_bias.size() != experts || !valid_route_geometry(config))
    throw DeepSeekV3Invalid("invalid DeepSeek V3 route selection");
  const auto finite = [](float value) { return std::isfinite(value); };
  if (!std::all_of(router_logits.begin(), router_logits.end(), finite) ||
      !std::all_of(correction_bias.begin(), correction_bias.end(), finite))
    throw DeepSeekV3Invalid("non-finite DeepSeek V3 route selection");
  const auto rows = router_logits.size() / experts;
  const auto group_width = experts / config.expert_group_count;
  DeepSeekV3RouteSelection result;
  result.sigmoid_scores.resize(router_logits.size());
  result.selection_scores.resize(router_logits.size());
  const auto group_outputs = checked_multiply(rows, config.selected_group_count,
                                              "DeepSeek V3 selected groups");
  const auto expert_outputs = checked_multiply(
      rows, config.selected_expert_count, "DeepSeek V3 selected experts");
  result.selected_groups.resize(group_outputs);
  result.selected_expert_ids.resize(expert_outputs);
  result.contribution_scores.resize(expert_outputs);
  result.selected_expert_weights.resize(expert_outputs);
  DeepSeekV3RouteScratch scratch{
      std::vector<RouteCandidate>(config.expert_group_count),
      std::vector<RouteCandidate>(group_width),
      std::vector<RouteCandidate>(experts),
      std::vector<std::uint8_t>(config.expert_group_count)};
  select_deepseek_v3_routes_into(router_logits, correction_bias, config, result,
                                 scratch);
  return result;
}

void select_deepseek_v3_routes_into(std::span<const float> router_logits,
                                    std::span<const float> correction_bias,
                                    const DeepSeekV3ResolvedConfig &config,
                                    DeepSeekV3RouteSelection &result,
                                    DeepSeekV3RouteScratch &scratch) {
  select_routes_into(router_logits, correction_bias, config, result,
                     scratch.group_candidates, scratch.group_local_candidates,
                     scratch.expert_candidates, scratch.admitted_groups);
}

class PreparedCpuFloat32DeepSeekV3Layer::Impl {
public:
  Impl(std::shared_ptr<const DeepSeekV3ModelPackage> package, std::size_t layer,
       ModelExecutionTensorBinding input, ModelExecutionTensorBinding output,
       std::shared_ptr<DeepSeekV3MlaState> state, std::size_t prefix,
       std::size_t rows, DeepSeekV3LayerTrace *trace)
      : package(std::move(package)), layer(layer), input(std::move(input)),
        output(std::move(output)), state(std::move(state)), prefix(prefix),
        rows(rows), trace(trace) {
    if (!this->package || !this->state || !this->trace || !rows ||
        layer >= this->package->config().layer_count)
      throw DeepSeekV3Invalid("invalid DeepSeek V3 layer operation");
    this->input.validate();
    this->output.validate();
    const auto &c = this->package->config();
    const auto expected =
        TensorDesc::f32({static_cast<std::int64_t>(rows),
                         static_cast<std::int64_t>(c.hidden_width)});
    if (this->input.role() != ModelExecutionTensorBindingRole::Input ||
        this->output.role() != ModelExecutionTensorBindingRole::Output ||
        this->input.tensor().desc() != expected ||
        this->output.tensor().desc() != expected)
      throw DeepSeekV3Invalid("invalid DeepSeek V3 layer tensor binding");
    const auto &p = this->package->layer(layer);
    const auto h = checked_multiply(rows, c.hidden_width,
                                    "DeepSeek V3 prepared hidden extent");
    const auto qrank = checked_multiply(rows, c.query_low_rank_width,
                                        "DeepSeek V3 prepared query rank");
    const auto qk =
        checked_add(c.query_key_nonrotary_width, c.query_key_rotary_width,
                    "DeepSeek V3 prepared query/key width");
    const auto query_rows = checked_multiply(
        rows, c.query_head_count, "DeepSeek V3 prepared query heads");
    const auto query_count =
        checked_multiply(query_rows, qk, "DeepSeek V3 prepared query extent");
    const auto nope =
        checked_multiply(query_rows, c.query_key_nonrotary_width,
                         "DeepSeek V3 prepared nonrotary query extent");
    const auto qrope =
        checked_multiply(query_rows, c.query_key_rotary_width,
                         "DeepSeek V3 prepared rotary query extent");
    const auto latent = checked_multiply(rows, c.kv_low_rank_width,
                                         "DeepSeek V3 prepared latent extent");
    const auto rotary =
        checked_multiply(rows, c.query_key_rotary_width,
                         "DeepSeek V3 prepared rotary key extent");
    const auto total =
        checked_add(prefix, rows, "DeepSeek V3 prepared visible tokens");
    const auto context = checked_multiply(
        query_rows, c.value_head_width, "DeepSeek V3 prepared context extent");
    const auto intermediate =
        p.kind == DeepSeekV3LayerKind::Dense
            ? c.dense_intermediate_width
            : std::max(c.routed_expert_intermediate_width,
                       c.shared_expert_intermediate_width);
    normalized.resize(h);
    query_compressed.resize(qrank);
    query_normalized.resize(qrank);
    query.resize(query_count);
    query_nonrotary.resize(nope);
    query_rotary_unrotated.resize(qrope);
    query_rotary.resize(qrope);
    kv_a.resize(checked_add(latent, rotary,
                            "DeepSeek V3 prepared KV projection extent"));
    compressed_latent.resize(latent);
    normalized_latent.resize(latent);
    rotary_unrotated.resize(rotary);
    rotary_key.resize(rotary);
    scores.resize(checked_multiply(query_rows, total,
                                   "DeepSeek V3 prepared attention scores"));
    context_values.resize(context);
    attention_output.resize(h);
    attention_residual.resize(h);
    post_norm.resize(h);
    const auto intermediate_extent = checked_multiply(
        rows, intermediate, "DeepSeek V3 prepared intermediate extent");
    gate.resize(intermediate_extent);
    up.resize(intermediate_extent);
    product.resize(intermediate_extent);
    mlp_output.resize(h);
    expanded_token.resize(checked_multiply(
        c.query_head_count,
        checked_add(c.query_key_nonrotary_width, c.value_head_width,
                    "DeepSeek V3 prepared expanded KV width"),
        "DeepSeek V3 prepared expanded KV extent"));
    if (p.kind == DeepSeekV3LayerKind::Moe) {
      router_logits.resize(checked_multiply(
          rows, c.routed_expert_count, "DeepSeek V3 prepared router extent"));
      routed_output.resize(h);
      shared_output.resize(h);
      expert_output.resize(h);
      group_candidates.resize(c.expert_group_count);
      group_local_candidates.resize(c.routed_expert_count /
                                    c.expert_group_count);
      expert_candidates.resize(c.routed_expert_count);
      admitted_groups.resize(c.expert_group_count);
    }

    this->trace->layer = layer;
    this->trace->kind = p.kind;
    this->trace->input_normalized.resize(h);
    this->trace->query_compressed.resize(qrank);
    this->trace->query_normalized.resize(qrank);
    this->trace->query_nonrotary.resize(nope);
    this->trace->query_rotary_unrotated.resize(qrope);
    this->trace->query_rotary.resize(qrope);
    this->trace->compressed_latent.resize(latent);
    this->trace->normalized_latent.resize(latent);
    this->trace->rotary_key_unrotated.resize(rotary);
    this->trace->rotary_key.resize(rotary);
    this->trace->attention_context.resize(context);
    this->trace->attention_output.resize(h);
    this->trace->attention_residual.resize(h);
    this->trace->post_attention_normalized.resize(h);
    this->trace->mlp_output.resize(h);
    this->trace->layer_output.resize(h);
    if (p.kind == DeepSeekV3LayerKind::Moe) {
      this->trace->router_logits.resize(router_logits.size());
      this->trace->routing.sigmoid_scores.resize(router_logits.size());
      this->trace->routing.selection_scores.resize(router_logits.size());
      this->trace->routing.selected_groups.resize(
          checked_multiply(rows, c.selected_group_count,
                           "DeepSeek V3 prepared selected groups"));
      const auto selected =
          checked_multiply(rows, c.selected_expert_count,
                           "DeepSeek V3 prepared selected experts");
      this->trace->routing.selected_expert_ids.resize(selected);
      this->trace->routing.contribution_scores.resize(selected);
      this->trace->routing.selected_expert_weights.resize(selected);
      this->trace->routed_expert_contributions.assign(
          selected, std::vector<float>(c.hidden_width));
      this->trace->routed_expert_merge.resize(h);
      this->trace->shared_expert_output.resize(h);
    }
  }

  std::size_t logical_workspace_float_count() const {
    auto result = vector_count({normalized.size(),
                                query_compressed.size(),
                                query_normalized.size(),
                                query.size(),
                                query_nonrotary.size(),
                                query_rotary_unrotated.size(),
                                query_rotary.size(),
                                kv_a.size(),
                                compressed_latent.size(),
                                normalized_latent.size(),
                                rotary_unrotated.size(),
                                rotary_key.size(),
                                scores.size(),
                                context_values.size(),
                                attention_output.size(),
                                attention_residual.size(),
                                post_norm.size(),
                                gate.size(),
                                up.size(),
                                product.size(),
                                mlp_output.size(),
                                expanded_token.size(),
                                router_logits.size(),
                                routed_output.size(),
                                shared_output.size(),
                                expert_output.size(),
                                trace->input_normalized.size(),
                                trace->query_compressed.size(),
                                trace->query_normalized.size(),
                                trace->query_nonrotary.size(),
                                trace->query_rotary_unrotated.size(),
                                trace->query_rotary.size(),
                                trace->compressed_latent.size(),
                                trace->normalized_latent.size(),
                                trace->rotary_key_unrotated.size(),
                                trace->rotary_key.size(),
                                trace->attention_context.size(),
                                trace->attention_output.size(),
                                trace->attention_residual.size(),
                                trace->post_attention_normalized.size(),
                                trace->router_logits.size(),
                                trace->routing.sigmoid_scores.size(),
                                trace->routing.selection_scores.size(),
                                trace->routing.contribution_scores.size(),
                                trace->routing.selected_expert_weights.size(),
                                trace->routed_expert_merge.size(),
                                trace->shared_expert_output.size(),
                                trace->mlp_output.size(),
                                trace->layer_output.size()},
                               "DeepSeek V3 observed layer Float32 ownership");
    for (const auto &contribution : trace->routed_expert_contributions)
      result = checked_add(result, contribution.size(),
                           "DeepSeek V3 observed routed trace ownership");
    return result;
  }

  std::size_t logical_expert_selection_count() const {
    return vector_count({group_candidates.size(), group_local_candidates.size(),
                         expert_candidates.size(), admitted_groups.size(),
                         trace->routing.selected_groups.size(),
                         trace->routing.selected_expert_ids.size()},
                        "DeepSeek V3 observed expert selection ownership");
  }

  std::shared_ptr<const DeepSeekV3ModelPackage> package;
  std::size_t layer;
  ModelExecutionTensorBinding input;
  ModelExecutionTensorBinding output;
  std::shared_ptr<DeepSeekV3MlaState> state;
  std::size_t prefix;
  std::size_t rows;
  DeepSeekV3LayerTrace *trace;
  std::vector<float> normalized, query_compressed, query_normalized, query,
      query_nonrotary, query_rotary_unrotated, query_rotary, kv_a,
      compressed_latent, normalized_latent, rotary_unrotated, rotary_key,
      scores, context_values, attention_output, attention_residual, post_norm,
      gate, up, product, mlp_output, expanded_token, router_logits,
      routed_output, shared_output, expert_output;
  std::vector<RouteCandidate> group_candidates, group_local_candidates,
      expert_candidates;
  std::vector<std::uint8_t> admitted_groups;
};

PreparedCpuFloat32DeepSeekV3Layer::PreparedCpuFloat32DeepSeekV3Layer(
    std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {
  if (!impl_)
    throw DeepSeekV3Invalid("DeepSeek V3 layer operation is null");
}
PreparedCpuFloat32DeepSeekV3Layer::~PreparedCpuFloat32DeepSeekV3Layer() =
    default;
const ModelExecutionTensorBinding &
PreparedCpuFloat32DeepSeekV3Layer::output() const noexcept {
  return impl_->output;
}
std::size_t
PreparedCpuFloat32DeepSeekV3Layer::logical_workspace_float_count() const {
  return impl_->logical_workspace_float_count();
}
std::size_t
PreparedCpuFloat32DeepSeekV3Layer::logical_expert_selection_count() const {
  return impl_->logical_expert_selection_count();
}

void CpuFloat32DeepSeekV3LayerExecutor::execute(
    const PreparedCpuFloat32DeepSeekV3Layer &prepared) const noexcept {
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
    linear(p.normalized, p.rows, h, layer.attention.query_a_weight,
           c.query_low_rank_width, p.query_compressed);
    rms_norm(p.query_compressed, p.rows, c.query_low_rank_width,
             layer.attention.query_a_norm_weight, c.rms_norm_epsilon,
             p.query_normalized);
    linear(p.query_normalized, p.rows, c.query_low_rank_width,
           layer.attention.query_b_weight, heads * qk, p.query);
    linear(p.normalized, p.rows, h, layer.attention.kv_a_weight,
           c.kv_low_rank_width + rope, p.kv_a);

    for (std::size_t row = 0; row < p.rows; ++row) {
      std::copy_n(p.kv_a.data() + row * (c.kv_low_rank_width + rope),
                  c.kv_low_rank_width,
                  p.compressed_latent.data() + row * c.kv_low_rank_width);
      std::copy_n(p.kv_a.data() + row * (c.kv_low_rank_width + rope) +
                      c.kv_low_rank_width,
                  rope, p.rotary_unrotated.data() + row * rope);
      for (std::size_t head = 0; head < heads; ++head) {
        std::copy_n(p.query.data() + (row * heads + head) * qk, nope,
                    p.query_nonrotary.data() + (row * heads + head) * nope);
        std::copy_n(p.query.data() + (row * heads + head) * qk + nope, rope,
                    p.query_rotary_unrotated.data() +
                        (row * heads + head) * rope);
      }
    }
    rms_norm(p.compressed_latent, p.rows, c.kv_low_rank_width,
             layer.attention.kv_a_norm_weight, c.rms_norm_epsilon,
             p.normalized_latent);
    rotate_source_interleaved(p.query_rotary_unrotated, p.query_rotary, p.rows,
                              heads, rope, p.prefix, c.rope);
    rotate_source_interleaved(p.rotary_unrotated, p.rotary_key, p.rows, 1, rope,
                              p.prefix, c.rope);
    p.state->publish_candidate_layer(p.layer, p.prefix, p.normalized_latent,
                                     p.rotary_key);

    const auto total = p.prefix + p.rows;
    const auto scale = 1.0f / std::sqrt(static_cast<float>(qk));
    std::vector<float> decoded_latent;
    if (p.state->latent_format())
      decoded_latent.resize(c.kv_low_rank_width);
    const auto stored_latent = [&](std::size_t token) -> std::span<const float> {
      if (!p.state->latent_format())
        return p.state->normalized_latent(p.layer, token);
      p.state->read_normalized_latent(p.layer, token, decoded_latent);
      return decoded_latent;
    };
    std::fill(p.context_values.begin(), p.context_values.end(), 0.0f);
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
            score += p.query_nonrotary[(row * heads + head) * nope + column] *
                     p.expanded_token[head * (nope + value) + column];
          const auto cached_rotary = p.state->rotary_key(p.layer, token);
          for (std::size_t column = 0; column < rope; ++column)
            score += p.query_rotary[(row * heads + head) * rope + column] *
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
            p.context_values[(row * heads + head) * value + column] +=
                probability *
                p.expanded_token[head * (nope + value) + nope + column];
        }
      }
    linear(p.context_values, p.rows, heads * value,
           layer.attention.output_weight, h, p.attention_output);
    for (std::size_t index = 0; index < p.rows * h; ++index)
      p.attention_residual[index] = input[index] + p.attention_output[index];
    rms_norm(p.attention_residual, p.rows, h, layer.post_attention_norm_weight,
             c.rms_norm_epsilon, p.post_norm);

    if (layer.kind == DeepSeekV3LayerKind::Dense) {
      gated_mlp(p.post_norm, p.rows, h, c.dense_intermediate_width,
                *layer.dense_mlp, p.gate, p.up, p.product, p.mlp_output);
    } else {
      const auto &moe = *layer.moe;
      linear(p.post_norm, p.rows, h, moe.router_weight, c.routed_expert_count,
             p.router_logits);
      const auto correction = std::span<const float>(
          read_parameter(moe.correction_bias), c.routed_expert_count);
      select_routes_into(p.router_logits, correction, c, p.trace->routing,
                         p.group_candidates, p.group_local_candidates,
                         p.expert_candidates, p.admitted_groups);
      std::fill(p.routed_output.begin(), p.routed_output.end(), 0.0f);
      for (std::size_t row = 0; row < p.rows; ++row)
        for (std::size_t slot = 0; slot < c.selected_expert_count; ++slot) {
          const auto selected = row * c.selected_expert_count + slot;
          const auto expert = p.trace->routing.selected_expert_ids[selected];
          gated_mlp(std::span<const float>(p.post_norm).subspan(row * h, h), 1,
                    h, c.routed_expert_intermediate_width,
                    moe.routed_experts[expert], p.gate, p.up, p.product,
                    p.expert_output);
          auto &checkpoint = p.trace->routed_expert_contributions[selected];
          for (std::size_t column = 0; column < h; ++column) {
            checkpoint[column] =
                p.expert_output[column] *
                p.trace->routing.selected_expert_weights[selected];
            p.routed_output[row * h + column] += checkpoint[column];
          }
        }
      gated_mlp(p.post_norm, p.rows, h, c.shared_expert_intermediate_width,
                moe.shared_expert, p.gate, p.up, p.product, p.shared_output);
      for (std::size_t index = 0; index < p.rows * h; ++index)
        p.mlp_output[index] = p.routed_output[index] + p.shared_output[index];
    }
    for (std::size_t index = 0; index < p.rows * h; ++index)
      output[index] = p.attention_residual[index] + p.mlp_output[index];

    auto &trace = *p.trace;
    const auto copy_trace = [](std::span<const float> source,
                               std::vector<float> &destination) {
      std::copy(source.begin(), source.end(), destination.begin());
    };
    copy_trace(p.normalized, trace.input_normalized);
    copy_trace(p.query_compressed, trace.query_compressed);
    copy_trace(p.query_normalized, trace.query_normalized);
    copy_trace(p.query_nonrotary, trace.query_nonrotary);
    copy_trace(p.query_rotary_unrotated, trace.query_rotary_unrotated);
    copy_trace(p.query_rotary, trace.query_rotary);
    copy_trace(p.compressed_latent, trace.compressed_latent);
    copy_trace(p.normalized_latent, trace.normalized_latent);
    copy_trace(p.rotary_unrotated, trace.rotary_key_unrotated);
    copy_trace(p.rotary_key, trace.rotary_key);
    copy_trace(p.context_values, trace.attention_context);
    copy_trace(p.attention_output, trace.attention_output);
    copy_trace(p.attention_residual, trace.attention_residual);
    copy_trace(p.post_norm, trace.post_attention_normalized);
    copy_trace(p.mlp_output, trace.mlp_output);
    std::copy_n(output, p.rows * h, trace.layer_output.begin());
    if (layer.kind == DeepSeekV3LayerKind::Moe) {
      copy_trace(p.router_logits, trace.router_logits);
      copy_trace(p.routed_output, trace.routed_expert_merge);
      copy_trace(p.shared_output, trace.shared_expert_output);
    }
  } catch (...) {
    ::vulformer::process_fatal_invariant("deepseek v3 model execution invariant");
  }
}

std::shared_ptr<const PreparedCpuFloat32DeepSeekV3Layer>
prepare_cpu_float32_deepseek_v3_layer(
    std::shared_ptr<const DeepSeekV3ModelPackage> package, std::size_t layer,
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding output,
    std::shared_ptr<DeepSeekV3MlaState> state, std::size_t prefix,
    std::size_t rows, DeepSeekV3LayerTrace *trace) {
  return std::make_shared<const PreparedCpuFloat32DeepSeekV3Layer>(
      std::make_shared<PreparedCpuFloat32DeepSeekV3Layer::Impl>(
          std::move(package), layer, std::move(input), std::move(output),
          std::move(state), prefix, rows, trace));
}

DeepSeekV3ModelExecutionResult execute_r10_2a_deepseek_v3_model(
    std::shared_ptr<const DeepSeekV3ModelPackage> package,
    std::span<const int> token_ids, std::shared_ptr<DeepSeekV3MlaState> state,
    DeepSeekV3ExecutionLimits limits, OperationDriver &driver) {
  if (!package || !state || token_ids.empty())
    throw DeepSeekV3Invalid("invalid DeepSeek V3 execution request");
  const auto &c = package->config();
  if (state->geometry().layer_count != c.layer_count ||
      state->geometry().kv_low_rank_width != c.kv_low_rank_width ||
      state->geometry().rotary_key_width != c.query_key_rotary_width)
    throw DeepSeekV3Invalid("DeepSeek V3 compact MLA geometry mismatch");
  const auto prefix = state->committed_tokens();
  const auto rows = token_ids.size();
  const auto requirements = plan_r10_2a_deepseek_v3_execution(
      c, rows, prefix, state->geometry().token_capacity);
  if (state->required_float_capacity() != requirements.state_float_capacity ||
      limits.workspace_float_capacity < requirements.workspace_float_capacity ||
      limits.expert_selection_capacity <
          requirements.expert_selection_capacity ||
      limits.logit_float_capacity < requirements.logit_float_capacity)
    throw DeepSeekV3Invalid("DeepSeek V3 execution capacity exceeded");
  for (const auto token : token_ids)
    if (token < 0 || static_cast<std::size_t>(token) >= c.vocabulary_size)
      throw DeepSeekV3Invalid("DeepSeek V3 token is out of range");

  DeepSeekV3ModelExecutionResult result;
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
  std::vector<std::shared_ptr<const PreparedCpuFloat32DeepSeekV3Layer>> layers;
  layers.reserve(c.layer_count);
  for (std::size_t layer = 0; layer < c.layer_count; ++layer) {
    const auto &input =
        layer == 0 ? activation_a : ((layer % 2) ? activation_b : activation_a);
    const auto &output = (layer % 2) ? activation_a : activation_b;
    layers.push_back(prepare_cpu_float32_deepseek_v3_layer(
        package, layer, as_input(input), output, state, prefix, rows,
        &result.layers[layer]));
  }
  result.observed_workspace_float_capacity =
      vector_count({result.embedding.size(), result.final_normalized.size(),
                    activation_a.tensor().desc().byte_size / sizeof(float),
                    activation_b.tensor().desc().byte_size / sizeof(float),
                    final_normalized.tensor().desc().byte_size / sizeof(float)},
                   "DeepSeek V3 observed top-level Float32 ownership");
  for (const auto &layer : layers) {
    result.observed_workspace_float_capacity =
        checked_add(result.observed_workspace_float_capacity,
                    layer->logical_workspace_float_count(),
                    "DeepSeek V3 observed complete Float32 ownership");
    result.observed_expert_selection_capacity =
        checked_add(result.observed_expert_selection_capacity,
                    layer->logical_expert_selection_count(),
                    "DeepSeek V3 observed complete selection ownership");
  }
  result.observed_logit_float_capacity = checked_add(
      result.logits.size(), logits.tensor().desc().byte_size / sizeof(float),
      "DeepSeek V3 observed logit ownership");
  if (result.observed_workspace_float_capacity !=
          requirements.workspace_float_capacity ||
      result.observed_expert_selection_capacity !=
          requirements.expert_selection_capacity ||
      result.observed_logit_float_capacity != requirements.logit_float_capacity)
    throw DeepSeekV3Invalid(
        "DeepSeek V3 prepared ownership differs from capacity plan");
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
    throw DeepSeekV3Invalid("DeepSeek V3 execution did not settle");
  (void)runtime.take_terminal_result();
  state->commit_step();
  if (state->committed_tokens() != prefix + rows)
    throw DeepSeekV3Invalid("DeepSeek V3 execution did not commit");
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
