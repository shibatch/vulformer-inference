#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_semantic_program.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_semantic_program_internal.hpp"

#include "core/checked/checked.hpp"
#include "execution/architecture_semantics/model_unit_authoring.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

std::size_t semantic_checked_add(std::size_t left, std::size_t right,
                                 const char *message) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

std::size_t semantic_checked_multiply(std::size_t left, std::size_t right,
                                      const char *message) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

ModelExecutionTask
gpt_oss_semantic_unit_task(std::shared_ptr<const PreparedGptOssM17Unit> unit) {
  const auto context = co_await GetModelUnitContextAwaiter{};
  auto result = co_await context.execute<OperationKind::GptOssM17Unit>(
      GptOssM17UnitRequest{std::move(unit)});
  co_return context.finish(std::move(result.output));
}

} // namespace

namespace gpt_oss_detail {

namespace {

const float *
semantic_read(const ModelExecutionTensorBinding &binding) noexcept {
  return reinterpret_cast<const float *>(
      binding.tensor().storage()->host_ptr() + binding.tensor().offset_bytes());
}

class GptOssExpertPreparedGemm final : public PreparedGemmImpl {
public:
  GptOssExpertPreparedGemm(
      std::shared_ptr<const PreparedCpuFloat32RoutedExperts> routed,
      bool gate_up, std::size_t physical_expert, std::string label)
      : routed_(std::move(routed)), gate_up_(gate_up),
        physical_expert_(physical_expert), label_(std::move(label)) {
    if (!routed_ || physical_expert_ >= static_cast<std::size_t>(
                                            routed_->config().expert_count))
      throw std::invalid_argument("GPT-OSS expert GEMM has no routed plan");
  }

  void execute(const PreparedGemmExecutionRequest &request) const override {
    execute_n_range({request.output, request.input,
                     static_cast<std::size_t>(request.b),
                     static_cast<std::size_t>(output_dim()), 0,
                     static_cast<std::size_t>(output_dim())});
  }

  void execute_n_range(
      const PreparedGemmNRangeExecutionRequest &request) const override {
    const auto &parameters = routed_->parameters();
    const auto output_width = static_cast<std::size_t>(output_dim());
    if (!request.input || !request.output || !request.row_count ||
        request.output_row_stride != output_width ||
        request.n_begin >= request.n_end || request.n_end > output_width)
      ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
    const auto &weight_binding =
        gate_up_ ? parameters.gate_up_weight : parameters.down_weight;
    const auto &bias_binding =
        gate_up_ ? parameters.gate_up_bias : parameters.down_bias;
    const float *weight = semantic_read(weight_binding);
    const float *bias = semantic_read(bias_binding);
    const int input_width = input_dim();
    for (std::size_t choice = 0; choice < request.row_count; ++choice) {
      for (std::size_t out = request.n_begin; out < request.n_end; ++out) {
        float sum = bias[physical_expert_ * output_width + out];
        for (int in = 0; in < input_width; ++in)
          sum += request.input[choice * input_width + in] *
                 weight[(physical_expert_ * input_width + in) * output_width +
                        out];
        request.output[choice * request.output_row_stride + out] = sum;
      }
    }
  }

  void execute_resident(
      const PreparedGemmResidentExecutionRequest &) const override {
    ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
  }
  int input_dim() const override {
    return gate_up_ ? routed_->config().hidden_width
                    : routed_->config().intermediate_width;
  }
  int output_dim() const override {
    return gate_up_ ? 2 * routed_->config().intermediate_width
                    : routed_->config().hidden_width;
  }
  GemmBackendKind backend_kind() const override { return GemmBackendKind::Cpu; }
  const Place &place() const override {
    static const Place value = Place::local_cpu();
    return value;
  }
  const std::string &label() const override { return label_; }
  const float *borrowed_weight_data() const noexcept override {
    const auto &binding = gate_up_ ? routed_->parameters().gate_up_weight
                                   : routed_->parameters().down_weight;
    return semantic_read(binding) +
           physical_expert_ * input_dim() * output_dim();
  }
  const float *borrowed_bias_data() const noexcept override {
    const auto &binding = gate_up_ ? routed_->parameters().gate_up_bias
                                   : routed_->parameters().down_bias;
    return semantic_read(binding) + physical_expert_ * output_dim();
  }

private:
  std::shared_ptr<const PreparedCpuFloat32RoutedExperts> routed_;
  bool gate_up_ = false;
  std::size_t physical_expert_ = 0;
  std::string label_;
};

} // namespace

PreparedGemm prepare_float32_expert_gemm(
    std::shared_ptr<const PreparedCpuFloat32RoutedExperts> routed, bool gate_up,
    std::size_t physical_expert, std::string label) {
  return PreparedGemm(std::make_shared<const GptOssExpertPreparedGemm>(
      std::move(routed), gate_up, physical_expert, std::move(label)));
}

EmbeddingPlan::EmbeddingPlan(
    std::shared_ptr<const PreparedCpuFloat32EmbeddingLookup> value)
    : prepared(std::move(value)) {}

void EmbeddingPlan::validate_against(
    const ModelExecutionUnitTensorBindings &bindings) const {
  bindings.validate();
  if (bindings.unit_identity().unit_index != 0 || bindings.input() ||
      !same_model_execution_tensor_view(bindings.output().tensor(),
                                        prepared->output().tensor()))
    throw std::runtime_error("GPT-OSS embedding binding mismatch");
}

const ModelExecutionTensorBinding &EmbeddingPlan::output() const noexcept {
  return prepared->output();
}

std::size_t EmbeddingPlan::unit_index() const noexcept { return 0; }

void LayerPlan::validate_against(
    const ModelExecutionUnitTensorBindings &bindings) const {
  bindings.validate();
  if (bindings.unit_identity().unit_index != layer + 1 || !bindings.input() ||
      !same_model_execution_tensor_view(bindings.input()->tensor(),
                                        input_norm->input().tensor()) ||
      !same_model_execution_tensor_view(bindings.output().tensor(),
                                        output_residual->output().tensor()))
    throw std::runtime_error("GPT-OSS complete layer binding mismatch");
}

const ModelExecutionTensorBinding &LayerPlan::output() const noexcept {
  return output_residual->output();
}

std::size_t LayerPlan::unit_index() const noexcept { return layer + 1; }

void FinalizationPlan::validate_against(
    const ModelExecutionUnitTensorBindings &bindings) const {
  bindings.validate();
  if (bindings.unit_identity().unit_index != unit || !bindings.input() ||
      !same_model_execution_tensor_view(bindings.input()->tensor(),
                                        norm->input().tensor()) ||
      !same_model_execution_tensor_view(bindings.output().tensor(),
                                        projection->output().tensor()))
    throw std::runtime_error("GPT-OSS finalization binding mismatch");
}

const ModelExecutionTensorBinding &FinalizationPlan::output() const noexcept {
  return projection->output();
}

std::size_t FinalizationPlan::unit_index() const noexcept { return unit; }

PreparedSemanticRequest
prepare_semantic_request(const std::shared_ptr<const GptOssModelPackage> &model,
                         RequestPagedKvState &paged,
                         std::vector<std::int64_t> tokens,
                         GptOssCompleteRequestTensors &tensors,
                         std::span<const int> logical_to_physical
#ifdef VULFORMER_ENABLE_VULKAN
                         , std::shared_ptr<VulkanKvRequestReservation> gpu_reservation
#endif
                         ) {
  if (!model || tokens.empty())
    throw std::invalid_argument("invalid GPT-OSS semantic request");
  PreparedSemanticRequest result;
  const auto rows = tokens.size();
  const int logical_token_begin = paged.committed_tokens();
  result.positions.reserve(rows);
  for (std::size_t row = 0; row < rows; ++row)
    result.positions.push_back(logical_token_begin + static_cast<int>(row));
  result.embedding = std::make_shared<const EmbeddingPlan>(
      std::make_shared<const PreparedCpuFloat32EmbeddingLookup>(
          tokens, model->global().token_embedding, tensors.embedding_output));
  result.token_ids = std::move(tokens);
  result.layers.resize(model->config().layer_count);
  for (std::size_t index = 0; index < result.layers.size(); ++index) {
    const auto &parameters = model->layer(index);
    auto &workspace = tensors.layers[index];
    const auto &input = index == 0 ? tensors.embedding_output
                                   : tensors.layers[index - 1].output;
    auto layer = std::make_shared<LayerPlan>();
    layer->layer = index;
    layer->packed_choices.resize(
        semantic_checked_multiply(rows, model->config().experts_per_token,
                                  "GPT-OSS expert order overflow"));
    layer->expert_offsets.resize(
        semantic_checked_add(model->config().expert_count, 1,
                             "GPT-OSS expert offset size overflows"));
    layer->expert_cursors.resize(layer->expert_offsets.size());
    layer->input_norm = std::make_shared<const PreparedCpuFloat32RmsNorm>(
        ModelExecutionTensorBinding::input(input.tensor()),
        parameters.input_norm_weight, workspace.input_norm,
        model->config().rms_norm_epsilon, RmsNormWeightKind::Direct);
    layer->attention = prepare_gpt_oss_paged_attention(
        model, index, paged.authorize_prepared_layer(index), result.positions,
        ModelExecutionTensorBinding::input(workspace.input_norm.tensor()),
        workspace.attention, workspace.attention_output, 32
#ifdef VULFORMER_ENABLE_VULKAN
        , gpu_reservation,
        gpu_reservation
            ? std::optional<RequestPagedKvLayerAuthorization>(
                  paged.authorize_prepared_layer(static_cast<int>(index)))
            : std::nullopt
#endif
        );
    layer->attention_residual =
        std::make_shared<const PreparedCpuFloat32ResidualAdd>(
            ModelExecutionTensorBinding::input(input.tensor()),
            ModelExecutionTensorBinding::input(
                workspace.attention_output.tensor()),
            workspace.attention_residual);
    layer->post_attention_norm =
        std::make_shared<const PreparedCpuFloat32RmsNorm>(
            ModelExecutionTensorBinding::input(
                workspace.attention_residual.tensor()),
            parameters.post_attention_norm_weight,
            workspace.post_attention_norm, model->config().rms_norm_epsilon,
            RmsNormWeightKind::Direct);
    layer->routed = prepare_gpt_oss_routed_experts(
        model, index, rows,
        ModelExecutionTensorBinding::input(
            workspace.post_attention_norm.tensor()),
        logical_to_physical, workspace.routed, workspace.routed_output);
    layer->output_residual =
        std::make_shared<const PreparedCpuFloat32ResidualAdd>(
            ModelExecutionTensorBinding::input(
                workspace.attention_residual.tensor()),
            ModelExecutionTensorBinding::input(
                workspace.routed_output.tensor()),
            workspace.output);
    std::uint64_t group_identity = 1469598103934665603ULL;
    const auto add_group_identity = [&](std::uint64_t value) {
      group_identity ^= value;
      group_identity *= 1099511628211ULL;
    };
    add_group_identity(paged.config().request.value);
    add_group_identity(layer->attention->transaction());
    add_group_identity(index + 1);
    if (!group_identity)
      throw std::overflow_error("GPT-OSS attention identity exhausted");
    layer->attention_group_identity = CpuExecutionGroupIdentity{group_identity};
    if (layer->attention->paged_attention())
      layer->attention_submission.emplace(
          CpuPagedCachedAttentionRunnableSubmission::prepare(
              layer->attention_group_identity,
              layer->attention->paged_attention()));
    result.layers[index] = std::move(layer);
  }
  auto final = std::make_shared<FinalizationPlan>();
  final->unit = semantic_checked_add(model->config().layer_count, 1,
                                     "GPT-OSS final unit index overflows");
  final->norm = std::make_shared<const PreparedCpuFloat32RmsNorm>(
      ModelExecutionTensorBinding::input(tensors.layers.back().output.tensor()),
      model->global().final_norm_weight, tensors.final_norm,
      model->config().rms_norm_epsilon, RmsNormWeightKind::Direct);
  final->projection =
      std::make_shared<const PreparedCpuFloat32LinearProjection>(
          ModelExecutionTensorBinding::input(tensors.final_norm.tensor()),
          model->global().lm_head, std::nullopt, tensors.logits);
  result.finalization = std::move(final);

  const ModelExecutionRequestId request_id{paged.config().request.value};
  result.prepared_results.reserve(model->config().layer_count + 2);
  result.prepared_results.emplace_back(
      GptOssM17UnitResult{result.embedding->output().tensor()});
  for (const auto &layer : result.layers)
    result.prepared_results.emplace_back(
        GptOssM17UnitResult{layer->output().tensor()});
  result.prepared_results.emplace_back(
      GptOssM17UnitResult{result.finalization->output().tensor()});
  std::vector<ModelExecutionUnitTensorBindings> bindings;
  std::vector<std::shared_ptr<const PreparedGptOssM17Unit>> units;
  bindings.reserve(model->config().layer_count + 2);
  units.reserve(model->config().layer_count + 2);
  bindings.emplace_back(ModelExecutionUnitIdentity{request_id, 0}, std::nullopt,
                        result.embedding->output());
  units.push_back(result.embedding);
  for (std::size_t index = 0; index < result.layers.size(); ++index) {
    bindings.emplace_back(ModelExecutionUnitIdentity{request_id, index + 1},
                          result.layers[index]->input_norm->input(),
                          result.layers[index]->output());
    units.push_back(result.layers[index]);
  }
  bindings.emplace_back(
      ModelExecutionUnitIdentity{request_id, model->config().layer_count + 1},
      result.finalization->norm->input(), result.finalization->output());
  units.push_back(result.finalization);
  result.program = std::make_unique<GptOssSemanticProgram>(
      request_id, model->config(),
      model->packed_cpu_authority() ? GptOssSemanticRepresentation::PackedMxfp4
                                    : GptOssSemanticRepresentation::Float32,
      logical_to_physical, std::move(bindings), std::move(units));
  result.progression = result.program->take_progression();
  return result;
}

void plan_expert_order(const PreparedCpuFloat32RoutedExperts &routed,
                       std::span<const int> logical_to_physical,
                       std::span<std::size_t> packed_choices,
                       std::span<std::size_t> expert_offsets,
                       std::span<std::size_t> expert_cursors) noexcept {
  const auto &config = routed.config();
  const auto choices = static_cast<std::size_t>(config.rows) * config.top_k;
  const auto ids = routed.workspace().selected_logical_experts.values();
  if (packed_choices.size() != choices ||
      expert_offsets.size() != logical_to_physical.size() + 1 ||
      expert_cursors.size() != expert_offsets.size())
    ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
  std::fill(expert_offsets.begin(), expert_offsets.end(), 0);
  for (std::size_t choice = 0; choice < choices; ++choice) {
    const int logical = ids[choice];
    if (logical < 0 ||
        static_cast<std::size_t>(logical) >= logical_to_physical.size())
      ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
    const int physical = logical_to_physical[logical];
    if (physical < 0 ||
        static_cast<std::size_t>(physical) >= logical_to_physical.size())
      ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
    ++expert_offsets[static_cast<std::size_t>(physical) + 1];
  }
  for (std::size_t expert = 1; expert < expert_offsets.size(); ++expert)
    expert_offsets[expert] += expert_offsets[expert - 1];
  std::copy(expert_offsets.begin(), expert_offsets.end(),
            expert_cursors.begin());
  for (std::size_t choice = 0; choice < choices; ++choice) {
    const auto physical =
        static_cast<std::size_t>(logical_to_physical[ids[choice]]);
    const auto packed = expert_cursors[physical]++;
    if (packed >= packed_choices.size())
      ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
    packed_choices[packed] = choice;
  }
}

void apply_swiglu(std::span<const float> gate_up, std::span<float> activated,
                  std::span<float> product, std::size_t begin, std::size_t end,
                  std::size_t choices, std::size_t intermediate_width,
                  float gate_limit, float gate_alpha) noexcept {
  if (begin > end || end > choices ||
      gate_up.size() != choices * 2 * intermediate_width ||
      activated.size() != choices * intermediate_width ||
      product.size() != activated.size())
    ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
  // Partition policy stays with the rendezvous; arithmetic has one CPU owner.
  if (begin == end)
    return;
  const auto offset = begin * intermediate_width;
  const auto count = (end - begin) * intermediate_width;
  apply_cpu_float32_clipped_swiglu(gate_up.subspan(2 * offset, 2 * count),
                                   end - begin, intermediate_width, gate_alpha,
                                   gate_limit, activated.subspan(offset, count),
                                   product.subspan(offset, count));
}

void apply_expert_weights_and_merge(std::span<const int> logical_experts,
                                    std::span<const std::size_t> packed_choices,
                                    std::span<const float> expert_output,
                                    std::span<const float> weights,
                                    std::span<float> weighted,
                                    std::span<float> merged, std::size_t rows,
                                    std::size_t top_k, std::size_t hidden_width,
                                    std::size_t expert_count) noexcept {
  const auto choices = rows * top_k;
  if (packed_choices.size() != choices ||
      expert_output.size() != choices * hidden_width ||
      weights.size() != choices || weighted.size() != expert_output.size())
    ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
  for (std::size_t packed = 0; packed < choices; ++packed) {
    const auto choice = packed_choices[packed];
    if (choice >= choices)
      ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
    for (std::size_t hidden = 0; hidden < hidden_width; ++hidden) {
      const float value =
          expert_output[packed * hidden_width + hidden] * weights[choice];
      if (!std::isfinite(value))
        ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
      weighted[choice * hidden_width + hidden] = value;
    }
  }
  merge_gpt_oss_weighted_experts_logical_order(logical_experts, weighted,
                                               merged, rows, top_k,
                                               hidden_width, expert_count);
}

} // namespace gpt_oss_detail

class GptOssSemanticProgram::Impl {
public:
  Impl(ModelExecutionRequestId request_id, const GptOssResolvedConfig &config,
       GptOssSemanticRepresentation representation,
       std::span<const int> logical_to_physical,
       std::vector<ModelExecutionUnitTensorBindings> bindings,
       std::vector<std::shared_ptr<const PreparedGptOssM17Unit>> units)
      : representation(representation),
        logical_to_physical(logical_to_physical.begin(),
                            logical_to_physical.end()) {
    if (!request_id.is_valid() ||
        config.layer_kinds.size() != config.layer_count ||
        bindings.size() != config.layer_count + 2 ||
        units.size() != bindings.size() ||
        this->logical_to_physical.size() != config.expert_count)
      throw std::invalid_argument("invalid GPT-OSS semantic program");

    model_policy = {config.hidden_width,
                    config.layer_count,
                    config.maximum_sequence_length,
                    config.sliding_window,
                    config.rms_norm_epsilon,
                    config.rope_theta,
                    config.rope_factor,
                    config.rope_beta_fast,
                    config.rope_beta_slow,
                    config.original_context_length,
                    config.rope_truncate,
                    config.attention_bias,
                    true,
                    config.intermediate_width,
                    config.swiglu_limit,
                    config.vocabulary_size,
                    config.tied_embeddings};

    std::vector<bool> seen(config.expert_count, false);
    for (const int physical : this->logical_to_physical) {
      if (physical < 0 || static_cast<std::size_t>(physical) >= seen.size() ||
          seen[static_cast<std::size_t>(physical)])
        throw std::invalid_argument("invalid GPT-OSS semantic expert mapping");
      seen[static_cast<std::size_t>(physical)] = true;
    }

    layers.reserve(config.layer_count);
    for (std::size_t layer = 0; layer < config.layer_count; ++layer)
      layers.push_back({layer, config.layer_kinds[layer],
                        config.query_head_count, config.kv_head_count,
                        config.head_dimension, config.expert_count,
                        config.experts_per_token});

    std::vector<PreparedArchitectureSemanticUnit> semantic_units;
    semantic_units.reserve(units.size());
    for (std::size_t index = 0; index < units.size(); ++index) {
      if (!units[index] || units[index]->unit_index() != index ||
          bindings[index].unit_identity().request_id != request_id ||
          bindings[index].unit_identity().unit_index != index)
        throw std::invalid_argument("invalid GPT-OSS semantic unit order");
      semantic_units.emplace_back(bindings[index], units[index],
                                  gpt_oss_semantic_unit_task);
    }
    program = std::make_unique<PreparedArchitectureSemanticProgram>(
        ModelExecutionUnitSequence(request_id, config.layer_count),
        std::move(semantic_units));
  }

  GptOssSemanticRepresentation representation;
  GptOssSemanticModelPolicy model_policy;
  std::vector<GptOssSemanticLayerPolicy> layers;
  std::vector<int> logical_to_physical;
  std::unique_ptr<PreparedArchitectureSemanticProgram> program;
};

GptOssSemanticProgram::GptOssSemanticProgram(
    ModelExecutionRequestId request_id, const GptOssResolvedConfig &config,
    GptOssSemanticRepresentation representation,
    std::span<const int> logical_to_physical,
    std::vector<ModelExecutionUnitTensorBindings> bindings,
    std::vector<std::shared_ptr<const PreparedGptOssM17Unit>> units)
    : impl_(std::make_unique<Impl>(request_id, config, representation,
                                   logical_to_physical, std::move(bindings),
                                   std::move(units))) {}

GptOssSemanticProgram::~GptOssSemanticProgram() = default;

std::unique_ptr<ModelExecutionRequestRuntimeController>
GptOssSemanticProgram::take_progression() {
  return impl_->program->take_progression();
}

std::vector<PendingModelOperation>
GptOssSemanticProgram::prepare_first_operations(
    ModelExecutionRequestRuntimeController &progression) const {
  return impl_->program->prepare_first_operations(progression);
}

void GptOssSemanticProgram::start_current_unit(
    ModelExecutionRequestRuntimeController &progression) const {
  impl_->program->start_current_unit(progression);
}

GptOssSemanticRepresentation
GptOssSemanticProgram::representation() const noexcept {
  return impl_->representation;
}

const GptOssSemanticModelPolicy &
GptOssSemanticProgram::model_policy() const noexcept {
  return impl_->model_policy;
}

std::span<const GptOssSemanticLayerPolicy>
GptOssSemanticProgram::layers() const noexcept {
  return impl_->layers;
}

std::span<const int>
GptOssSemanticProgram::logical_to_physical() const noexcept {
  return impl_->logical_to_physical;
}

void merge_gpt_oss_weighted_experts_logical_order(
    std::span<const int> logical_experts, std::span<const float> weighted,
    std::span<float> merged, std::size_t rows, std::size_t top_k,
    std::size_t hidden_width, std::size_t expert_count) noexcept {
  if (!rows || !top_k || !hidden_width || !expert_count ||
      logical_experts.size() != rows * top_k ||
      weighted.size() != rows * top_k * hidden_width ||
      merged.size() != rows * hidden_width)
    ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t hidden = 0; hidden < hidden_width; ++hidden) {
      float sum = 0.0F;
      for (std::size_t logical = 0; logical < expert_count; ++logical)
        for (std::size_t selected = 0; selected < top_k; ++selected) {
          const auto choice = row * top_k + selected;
          if (logical_experts[choice] == static_cast<int>(logical))
            sum += weighted[choice * hidden_width + hidden];
        }
      if (!std::isfinite(sum))
        ::vulformer::process_fatal_invariant("gpt oss semantic program invariant");
      merged[row * hidden_width + hidden] = sum;
    }
}

} // namespace vulformer
