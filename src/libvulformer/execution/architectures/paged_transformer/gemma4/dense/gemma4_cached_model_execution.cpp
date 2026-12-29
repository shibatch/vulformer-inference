#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_cached_model_execution.hpp"
#include "core/checked/checked.hpp"
#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#endif

#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {
bool overlaps(const ModelExecutionTensorBinding &a,
              const ModelExecutionTensorBinding &b) noexcept {
  const auto &left = a.tensor(), &right = b.tensor();
  return left.storage() == right.storage() &&
         left.offset_bytes() < right.offset_bytes() + right.desc().byte_size &&
         right.offset_bytes() < left.offset_bytes() + left.desc().byte_size;
}

void validate_cached_model_overlap(const Gemma4DenseModelPackage &model,
                                   const Gemma4CachedStepTensors &tensors) {
  std::vector<const ModelExecutionTensorBinding *> immutable{
      &model.global().final_norm_weight};
  for (const auto *weight :
       {&model.global().token_embedding, &model.global().lm_head})
    if (const auto *binding = weight->float32_binding_if())
      immutable.push_back(binding);
  if (model.config().ple_enabled) {
    if (const auto *binding =
            model.global().ple_token_embedding->float32_binding_if())
      immutable.push_back(binding);
    immutable.insert(immutable.end(), {&model.global().ple_model_projection,
                                       &model.global().ple_projection_norm});
  }
  for (std::size_t index = 0; index < model.config().layer_count; ++index) {
    const auto &p = model.layer(index);
    immutable.insert(immutable.end(),
                     {&p.input_norm_weight, &p.query_norm_weight,
                      &p.post_attention_norm_weight, &p.pre_ffn_norm_weight,
                      &p.post_ffn_norm_weight, &p.layer_scalar});
    for (const auto *weight :
         {&p.query_weight, &p.output_weight, &p.ffn_gate_weight,
          &p.ffn_up_weight, &p.ffn_down_weight})
      if (const auto *binding = weight->float32_binding_if())
        immutable.push_back(binding);
    if (p.key_weight)
      if (const auto *binding = p.key_weight->float32_binding_if())
        immutable.push_back(binding);
    if (p.value_weight)
      if (const auto *binding = p.value_weight->float32_binding_if())
        immutable.push_back(binding);
    if (p.key_norm_weight)
      immutable.push_back(&*p.key_norm_weight);
    if (model.config().ple_enabled)
      immutable.insert(immutable.end(),
                       {&p.ple_gate_weight, &p.ple_projection_weight,
                        &p.post_ple_norm_weight});
    for (const auto *optional :
         {&p.query_bias, &p.key_bias, &p.value_bias, &p.output_bias,
          &p.ffn_gate_bias, &p.ffn_up_bias, &p.ffn_down_bias})
      if (*optional)
        immutable.push_back(&**optional);
  }
  std::vector<const ModelExecutionTensorBinding *> writable{
      &tensors.embedding_output, &tensors.final_norm, &tensors.logits};
  if (model.config().ple_enabled)
    writable.insert(
        writable.end(),
        {&tensors.ple_conditioning,
         &tensors.ple_conditioning_scratch.token_identity_scaled,
         &tensors.ple_conditioning_scratch.context_projection_raw,
         &tensors.ple_conditioning_scratch.context_projection_scaled,
         &tensors.ple_conditioning_scratch.context_projection_normalized});
  if (tensors.layers.size() != model.config().layer_count)
    throw std::runtime_error("Gemma 4 cached layer count mismatch");
  for (std::size_t index = 0; index < model.config().layer_count; ++index) {
    const auto &d = tensors.layers[index];
    writable.insert(writable.end(),
                    {&d.output, &d.attention_residual, &d.ffn.pre_norm,
                     &d.ffn.gate, &d.ffn.up, &d.ffn.activated_gate,
                     &d.ffn.gated_product, &d.ffn.down, &d.ffn.post_norm});
    if (model.config().ple_enabled)
      writable.insert(writable.end(),
                      {&d.ffn_residual, &d.ple.gate, &d.ple.activated_gate,
                       &d.ple.gated_input, &d.ple.projected, &d.ple.post_norm,
                       &d.ple.residual_sum});
    const auto &c = d.attention;
    writable.insert(writable.end(),
                    {&c.attention_pre_norm, &c.query_projected,
                     &c.key_projected, &c.value_projected, &c.query_post_norm,
                     &c.key_post_norm, &c.value_post_norm, &c.query_post_rope,
                     &c.key_post_rope, &c.paged.weighted_values,
                     &c.paged.maxima, &c.paged.denominators, &c.paged_context,
                     &c.merged, &c.attention_projection,
                     &c.attention_post_norm});
    if (c.paged.reduced_maxima)
      writable.push_back(&*c.paged.reduced_maxima);
    if (c.paged.reduced_denominators)
      writable.push_back(&*c.paged.reduced_denominators);
    if (c.paged.candidate_keys_float32)
      writable.push_back(&*c.paged.candidate_keys_float32);
    if (c.paged.candidate_values_float32)
      writable.push_back(&*c.paged.candidate_values_float32);
  }
  for (const auto *binding : immutable)
    binding->validate();
  for (const auto *binding : writable)
    binding->validate();
  for (const auto *output : writable)
    for (const auto *parameter : immutable)
      if (overlaps(*output, *parameter))
        throw std::runtime_error(
            "Gemma 4 cached writable overlaps immutable parameter");
  for (std::size_t left = 0; left < writable.size(); ++left)
    for (std::size_t right = left + 1; right < writable.size(); ++right)
      if (overlaps(*writable[left], *writable[right]))
        throw std::runtime_error("Gemma 4 cached writable roles overlap");
}

class CachedLayerPlan {
public:
  std::size_t index;
  std::shared_ptr<const PreparedCpuFloat32Gemma4PagedAttentionEnvelope>
      attention;
  std::shared_ptr<const PreparedCpuFloat32DenseFfn> ffn;
  std::shared_ptr<const PreparedCpuFloat32Gemma4Ple> ple;
  const ModelExecutionTensorBinding &output() const noexcept {
    return ple ? ple->output() : ffn->output();
  }
  void validate_against(const ModelExecutionUnitTensorBindings &b) const {
    b.validate();
    if (b.unit_identity().unit_index != index + 1 || !b.input() ||
        !same_model_execution_tensor_view(b.input()->tensor(),
                                          attention->input().tensor()) ||
        !same_model_execution_tensor_view(b.output().tensor(),
                                          output().tensor()))
      throw std::runtime_error("Gemma 4 cached layer binding mismatch");
  }
};
ModelExecutionTask
cached_layer_task(std::shared_ptr<const CachedLayerPlan> plan) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  co_await unit.execute<OperationKind::Gemma4PagedAttentionEnvelope>(
      Gemma4PagedAttentionEnvelopeRequest{plan->attention});
  const auto ffn = co_await unit.execute<OperationKind::DenseFfn>(
      DenseFfnRequest{plan->ffn});
  if (!plan->ple)
    co_return unit.finish(ffn.output);
  const auto ple = co_await unit.execute<OperationKind::Gemma4Ple>(
      Gemma4PleRequest{plan->ple});
  co_return unit.finish(ple.output);
}

CpuFloat32DenseSelfAttentionConfig
cached_attention_config(const Gemma4DenseModelPackage &model, std::size_t rows,
                        std::size_t layer) {
  const auto &c = model.config();
  const auto &geometry = c.attention(layer);
  return CpuFloat32DenseSelfAttentionConfig(
      rows, c.hidden_width, geometry.query_head_count, geometry.kv_head_count,
      geometry.query_head_dimension,
      static_cast<float>(geometry.rotary_dimension) /
          static_cast<float>(geometry.query_head_dimension),
      geometry.rope_theta, c.rms_norm_epsilon, geometry.attention_scale,
      geometry.rotary_layout,
      geometry.kind == Gemma4DenseAttentionKind::Sliding
          ? CpuFloat32DenseCausalVisibility::Sliding
          : CpuFloat32DenseCausalVisibility::Full,
      geometry.sliding_window, geometry.rope_inverse_frequencies);
}
} // namespace

class Gemma4CachedModelExecutionPlan::Impl {
public:
  Impl(std::shared_ptr<const Gemma4DenseModelPackage> model,
       std::shared_ptr<RequestPagedKvState> paged,
       ModelExecutionRequestId request_id, std::vector<std::int64_t> tokens,
       Gemma4CachedStepTensors tensors
#ifdef VULFORMER_ENABLE_VULKAN
       , std::shared_ptr<VulkanKvRequestReservation> gpu_reservation
#endif
       )
      : model(std::move(model)), paged(std::move(paged)),
        request_id(request_id), rows(tokens.size()),
        tensors(std::move(tensors)) {
    if (!this->model || !this->paged || !request_id.is_valid() || rows == 0 ||
        rows > this->model->config().maximum_sequence_length ||
        this->paged->config().request.value != request_id.raw_id() ||
        this->paged->config().layer_count !=
            static_cast<int>(this->model->config().layer_count) ||
        this->paged->config().layer_geometry.size() !=
            this->model->config().layer_geometry.size())
      throw std::runtime_error("invalid Gemma 4 cached request association");
#ifdef VULFORMER_ENABLE_VULKAN
    const bool gpu_backing =
        this->paged->config().backing == KvPageBackingKind::GpuMemory;
    if (gpu_backing != static_cast<bool>(gpu_reservation) ||
        (gpu_backing && !this->paged->binds_reservation(*gpu_reservation)))
      throw std::invalid_argument("Gemma 4 cached KV owner mismatch");
#endif
    for (std::size_t layer = 0;
         layer < this->model->config().layer_geometry.size(); ++layer) {
      const auto &expected = this->model->config().attention(layer);
      const auto &actual = this->paged->config().layer(static_cast<int>(layer));
      if (actual.kv_head_count != static_cast<int>(expected.kv_head_count) ||
          actual.key_head_dim !=
              static_cast<int>(expected.key_head_dimension) ||
          actual.value_head_dim !=
              static_cast<int>(expected.value_head_dimension))
        throw std::runtime_error("invalid Gemma 4 cached layer geometry");
    }
    validate_cached_model_overlap(*this->model, this->tensors);
    const int logical_token_begin = this->paged->committed_tokens();
    const auto maximum_sequence_length =
        this->model->config().maximum_sequence_length;
    if (logical_token_begin < 0 ||
        rows > maximum_sequence_length -
                   std::min(maximum_sequence_length,
                            static_cast<std::size_t>(logical_token_begin)))
      throw std::runtime_error(
          "Gemma 4 cached maximum sequence length exceeded");
    this->paged->prepare_step(static_cast<int>(rows));
    positions.reserve(rows);
    for (std::size_t row = 0; row < rows; ++row)
      positions.push_back(logical_token_begin + static_cast<int>(row));
    const auto &config = this->model->config();
    if (this->tensors.layers.size() != config.layer_count)
      throw std::runtime_error("Gemma 4 cached tensor layer count mismatch");
    layers.resize(config.layer_count);
    auto embedding_prepared =
        std::make_shared<const PreparedCpuFloat32Gemma4Embedding>(
            tokens, this->model->global().token_embedding,
            this->tensors.embedding_output, config.vocabulary_size,
            config.hidden_width);
    std::shared_ptr<const PreparedCpuFloat32Gemma4PleConditioning>
        ple_conditioning;
    if (config.ple_enabled)
      ple_conditioning =
          std::make_shared<const PreparedCpuFloat32Gemma4PleConditioning>(
              tokens,
              ModelExecutionTensorBinding::input(
                  this->tensors.embedding_output.tensor()),
              *this->model->global().ple_token_embedding,
              this->model->global().ple_model_projection,
              this->model->global().ple_projection_norm,
              this->tensors.ple_conditioning_scratch,
              this->tensors.ple_conditioning, config.layer_count,
              config.hidden_width, config.ple_width, config.ple_vocabulary_size,
              config.rms_norm_epsilon);
    embedding = std::make_shared<const Gemma4EmbeddingExecutionPlan>(
        std::move(embedding_prepared), std::move(ple_conditioning));
    for (std::size_t index = 0; index < layers.size(); ++index) {
      auto layer = std::make_shared<CachedLayerPlan>();
      layer->index = index;
      const auto &p = this->model->layer(index);
      const auto &kv = this->model->layer(config.kv_storage_layer(index));
      if (!kv.key_weight || !kv.key_norm_weight)
        throw std::runtime_error(
            "Gemma 4 cached KV owner parameters are absent");
      auto &workspace = this->tensors.layers[index];
      const auto &input = index == 0 ? this->tensors.embedding_output
                                     : this->tensors.layers[index - 1].output;
      auto authorization =
          this->paged->authorize_prepared_layer(static_cast<int>(index));
#ifdef VULFORMER_ENABLE_VULKAN
      const bool candidate_page_resident =
          authorization.candidate_is_page_resident();
#endif
      const auto attention_config =
          cached_attention_config(*this->model, rows, index);
      auto parameters = CpuFloat32Gemma4AttentionEnvelopeParameters{
              p.input_norm_weight,
              CpuFloat32DenseSelfAttentionParameters{
                  p.query_weight, p.query_bias, *kv.key_weight, p.key_bias,
                  kv.value_weight ? *kv.value_weight : *kv.key_weight,
                  p.value_bias, p.query_norm_weight, *kv.key_norm_weight,
                  p.output_weight, p.output_bias},
              p.post_attention_norm_weight,
              config.attention(index).value_source ==
                  Gemma4DenseValueSource::KeyProjection};
#ifdef VULFORMER_ENABLE_VULKAN
      if (gpu_backing) {
        if (!authorization.binds_reservation(*gpu_reservation) ||
            authorization.candidate_end() - authorization.candidate_begin() !=
                static_cast<int>(rows))
          throw std::invalid_argument(
              "Gemma 4 cached GPU attention geometry mismatch");
        auto reader =
            this->paged->authorize_prepared_layer(static_cast<int>(index));
        const CpuFloat32PagedCachedAttentionConfig paged_config{
            static_cast<int>(rows),
            static_cast<int>(attention_config.query_head_count()),
            static_cast<int>(attention_config.kv_head_count()),
            static_cast<int>(attention_config.head_dimension()),
            static_cast<int>(attention_config.head_dimension()),
            attention_config.visibility() ==
                    CpuFloat32DenseCausalVisibility::Sliding
                ? PagedCachedAttentionVisibility::SlidingCausal
                : PagedCachedAttentionVisibility::FullCausal,
            static_cast<int>(attention_config.sliding_window()),
            attention_config.score_scale(), AttentionScoreTransform::None,
            0.0f, this->paged->config().tokens_per_page};
        layer->attention = std::make_shared<
            const PreparedCpuFloat32Gemma4PagedAttentionEnvelope>(
            GpuResidentTransformerAttentionPlan{
                std::make_shared<RequestPagedKvLayerGrants>(
                    std::move(authorization), std::move(reader),
                    *gpu_reservation),
                gpu_reservation, paged_config},
            candidate_page_resident, attention_config, positions,
            ModelExecutionTensorBinding::input(input.tensor()),
            std::move(parameters), workspace.attention,
            workspace.attention_residual, static_cast<int>(index));
      } else
#endif
      {
        layer->attention = std::make_shared<
            const PreparedCpuFloat32Gemma4PagedAttentionEnvelope>(
            std::move(authorization), attention_config, positions,
            ModelExecutionTensorBinding::input(input.tensor()),
            std::move(parameters), workspace.attention,
            workspace.attention_residual, static_cast<int>(index));
      }
      const auto ffn_output =
          config.ple_enabled ? workspace.ffn_residual : workspace.output;
      layer->ffn = std::make_shared<const PreparedCpuFloat32DenseFfn>(
          CpuFloat32DenseFfnConfig(
              rows, config.hidden_width, config.feed_forward_width(index),
              config.rms_norm_epsilon,
              CpuFloat32DenseFfnActivation::GeluPytorchTanh),
          ModelExecutionTensorBinding::input(
              workspace.attention_residual.tensor()),
          CpuFloat32DenseFfnParameters{
              p.pre_ffn_norm_weight, p.ffn_gate_weight, p.ffn_gate_bias,
              p.ffn_up_weight, p.ffn_up_bias, p.ffn_down_weight,
              p.ffn_down_bias, p.post_ffn_norm_weight,
              config.ple_enabled
                  ? std::nullopt
                  : std::optional<ModelExecutionTensorBinding>(p.layer_scalar)},
          workspace.ffn, ffn_output);
      if (config.ple_enabled) {
        const auto row_width =
            config.ple_width *
            activation_storage_size(this->model->activation_storage());
        const auto row_stride = config.layer_count * row_width;
        layer->ple = std::make_shared<const PreparedCpuFloat32Gemma4Ple>(
            rows, config.hidden_width, config.ple_width,
            config.rms_norm_epsilon,
            ModelExecutionTensorBinding::input(workspace.ffn_residual.tensor()),
            ModelExecutionTensorBinding::input(
                this->tensors.ple_conditioning.tensor()),
            index, config.layer_count, row_stride, row_width,
            CpuFloat32Gemma4PleParameters{
                p.ple_gate_weight, p.ple_projection_weight,
                p.post_ple_norm_weight, p.layer_scalar},
            workspace.ple, workspace.output);
      }
      if (!same_model_execution_tensor_view(layer->attention->output().tensor(),
                                            layer->ffn->input().tensor()))
        throw std::runtime_error("Gemma 4 cached layer chain mismatch");
      layers[index] = std::move(layer);
    }
    finalization = std::make_shared<const Gemma4FinalizationExecutionPlan>(
        std::make_shared<const PreparedCpuFloat32Gemma4Finalization>(
            ModelExecutionTensorBinding::input(
                layers.back()->output().tensor()),
            this->model->global().final_norm_weight,
            this->model->global().lm_head, this->tensors.final_norm,
            this->tensors.logits, config.rms_norm_epsilon,
            config.rms_norm_weight_kind, config.final_logit_softcap),
        config.layer_count + 1);
    std::vector<PreparedArchitectureSemanticUnit> semantic_units;
    semantic_units.reserve(layers.size() + 2);
    semantic_units.emplace_back(
        ModelExecutionUnitTensorBindings{
            {request_id, 0}, std::nullopt, embedding->embedding()->output()},
        embedding, make_gemma4_embedding_unit_task);
    for (std::size_t index = 0; index < layers.size(); ++index) {
      const auto &layer = layers[index];
      semantic_units.emplace_back(
          ModelExecutionUnitTensorBindings{{request_id, index + 1},
                                           layer->attention->input(),
                                           layer->output()},
          layer, cached_layer_task);
    }
    semantic_units.emplace_back(
        ModelExecutionUnitTensorBindings{{request_id, layers.size() + 1},
                                         finalization->prepared()->input(),
                                         finalization->prepared()->output()},
        finalization, make_gemma4_finalization_unit_task);
    semantic_program = std::make_unique<PreparedArchitectureSemanticProgram>(
        ModelExecutionUnitSequence(request_id, layers.size()),
        std::move(semantic_units));
    transaction = this->paged->begin_step(static_cast<int>(rows));
    initialize_activation_observation();
  }

  // Counts exact plan allocations by their selected, conversion, or terminal
  // owner after every prepared operation has validated its tensor contract.
  void initialize_activation_observation() {
    observation.mode = model->activation_storage();
    const auto selected_dtype = activation_tensor_dtype(observation.mode);
    const auto add = [](std::size_t &total, std::size_t amount,
                        const char *diagnostic) {
      const auto sum = checked::try_add(total, amount);
      if (!sum)
        throw std::overflow_error(diagnostic);
      total = sum.value();
    };
    const auto add_selected = [&](const ModelExecutionTensorBinding &binding) {
      if (binding.tensor().desc().dtype != selected_dtype)
        throw std::runtime_error(
            "Gemma 4 retained activation storage mode mismatch");
      add(observation.retained_activation_elements,
          binding.tensor().desc().element_count,
          "Gemma 4 retained activation count overflow");
    };
    add_selected(tensors.embedding_output);
    if (model->config().ple_enabled) {
      add_selected(tensors.ple_conditioning);
      add_selected(tensors.ple_conditioning_scratch.token_identity_scaled);
      add_selected(tensors.ple_conditioning_scratch.context_projection_raw);
      add_selected(tensors.ple_conditioning_scratch.context_projection_scaled);
      add_selected(
          tensors.ple_conditioning_scratch.context_projection_normalized);
    }
    for (const auto &layer : tensors.layers) {
      for (const auto *binding : {&layer.output,
                                  &layer.attention_residual,
                                  &layer.ffn.pre_norm,
                                  &layer.ffn.gate,
                                  &layer.ffn.up,
                                  &layer.ffn.activated_gate,
                                  &layer.ffn.gated_product,
                                  &layer.ffn.down,
                                  &layer.ffn.post_norm,
                                  &layer.attention.attention_pre_norm,
                                  &layer.attention.query_projected,
                                  &layer.attention.key_projected,
                                  &layer.attention.value_projected,
                                  &layer.attention.query_post_norm,
                                  &layer.attention.key_post_norm,
                                  &layer.attention.value_post_norm,
                                  &layer.attention.query_post_rope,
                                  &layer.attention.key_post_rope,
                                  &layer.attention.merged,
                                  &layer.attention.attention_projection,
                                  &layer.attention.attention_post_norm})
        add_selected(*binding);
      if (model->config().ple_enabled) {
        for (const auto *binding :
             {&layer.ffn_residual, &layer.ple.gate, &layer.ple.activated_gate,
              &layer.ple.gated_input, &layer.ple.projected,
              &layer.ple.post_norm, &layer.ple.residual_sum})
          add_selected(*binding);
      }
      const std::array conversion{
          layer.attention.paged.candidate_keys_float32
              ? &*layer.attention.paged.candidate_keys_float32
              : nullptr,
          layer.attention.paged.candidate_values_float32
              ? &*layer.attention.paged.candidate_values_float32
              : nullptr};
      for (const auto *binding : conversion) {
        if (!binding)
          continue;
        if (binding->tensor().desc().dtype != TensorDType::Float32)
          throw std::runtime_error(
              "Gemma 4 conversion scratch must remain Float32");
        add(observation.conversion_scratch_float_elements,
            binding->tensor().desc().element_count,
            "Gemma 4 conversion scratch count overflow");
      }
    }
    add_selected(tensors.final_norm);
    if (tensors.logits.tensor().desc().dtype != TensorDType::Float32)
      throw std::runtime_error("Gemma 4 terminal logits must remain Float32");
    observation.final_logit_float_elements =
        tensors.logits.tensor().desc().element_count;
    const auto bytes =
        checked::try_multiply(observation.retained_activation_elements,
                              activation_storage_size(observation.mode));
    if (!bytes)
      throw std::overflow_error("Gemma 4 retained activation bytes overflow");
    observation.retained_activation_bytes = bytes.value();
  }
  std::shared_ptr<const Gemma4DenseModelPackage> model;
  std::shared_ptr<RequestPagedKvState> paged;
  ModelExecutionRequestId request_id;
  std::size_t rows;
  Gemma4CachedStepTensors tensors;
  RequestPagedKvStepTransaction transaction;
  std::vector<int> positions;
  std::shared_ptr<const Gemma4EmbeddingExecutionPlan> embedding;
  std::vector<std::shared_ptr<const CachedLayerPlan>> layers;
  std::shared_ptr<const Gemma4FinalizationExecutionPlan> finalization;
  std::unique_ptr<PreparedArchitectureSemanticProgram> semantic_program;
  Gemma4DenseActivationStorageObservation observation;
};

Gemma4CachedModelExecutionPlan::Gemma4CachedModelExecutionPlan(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    std::shared_ptr<RequestPagedKvState> paged, ModelExecutionRequestId id,
    std::vector<std::int64_t> tokens, Gemma4CachedStepTensors tensors
#ifdef VULFORMER_ENABLE_VULKAN
    , std::shared_ptr<VulkanKvRequestReservation> gpu_reservation
#endif
    )
    : impl_(std::make_unique<Impl>(std::move(model), std::move(paged), id,
                                   std::move(tokens), std::move(tensors)
#ifdef VULFORMER_ENABLE_VULKAN
                                   , std::move(gpu_reservation)
#endif
                                   )) {}
Gemma4CachedModelExecutionPlan::~Gemma4CachedModelExecutionPlan() = default;
const std::shared_ptr<RequestPagedKvState> &
Gemma4CachedModelExecutionPlan::paged_kv_state() const noexcept {
  return impl_->paged;
}
const TensorHandle &
Gemma4CachedModelExecutionPlan::terminal_logits() const noexcept {
  return impl_->finalization->prepared()->output().tensor();
}
const Gemma4DenseActivationStorageObservation &
Gemma4CachedModelExecutionPlan::activation_storage_observation()
    const noexcept {
  return impl_->observation;
}
std::size_t Gemma4CachedModelExecutionPlan::layer_count() const noexcept {
  return impl_->layers.size();
}
bool Gemma4CachedModelExecutionPlan::ple_enabled() const noexcept {
  return impl_->model->config().ple_enabled;
}
std::span<const int>
Gemma4CachedModelExecutionPlan::cache_positions() const noexcept {
  return impl_->positions;
}
const std::shared_ptr<const PreparedCpuFloat32Gemma4PagedAttentionEnvelope> &
Gemma4CachedModelExecutionPlan::layer_attention(std::size_t layer) const {
  if (layer >= impl_->layers.size())
    throw std::out_of_range("Gemma 4 cached layer is out of range");
  return impl_->layers[layer]->attention;
}
void Gemma4CachedModelExecutionPlan::commit_prevalidated() noexcept {
  impl_->transaction.commit_prevalidated();
}
void Gemma4CachedModelExecutionPlan::validate_commit_preflight() const {
  impl_->transaction.validate_commit_preflight();
}
std::unique_ptr<ModelExecutionRequestRuntimeController>
Gemma4CachedModelExecutionPlan::take_request_progression() {
  return impl_->semantic_program->take_progression();
}
const PreparedArchitectureSemanticProgram &
Gemma4CachedModelExecutionPlan::semantic_program() const noexcept {
  return *impl_->semantic_program;
}
#ifdef VULFORMER_ENABLE_VULKAN
std::vector<TransformerVulkanDecodeLayerView>
Gemma4CachedModelExecutionPlan::make_vulkan_decode_layers(
    std::span<const ServingOperation> operations) const {
  if (operations.size() != impl_->layers.size() + 2 ||
      impl_->layers.empty())
    throw std::invalid_argument("Gemma 4 Vulkan decode operation shape");
  std::vector<TransformerVulkanDecodeLayerView> result;
  result.reserve(impl_->layers.size());
  for (std::size_t layer = 0; layer < impl_->layers.size(); ++layer) {
    const auto &prepared = impl_->layers[layer]->attention;
    const auto *gpu = prepared->gpu_attention();
    if (prepared->positions().size() != 1)
      throw std::invalid_argument("Gemma 4 Vulkan decode layer shape");
    // Preserve the selected attention grant and its lifetime for retained
    // compilation, independently of where the request stores KV pages.
    result.push_back(
        {operations[layer + 1], layer, prepared->positions(),
         gpu ? *gpu : GpuResidentTransformerAttentionPlan{},
         gpu ? nullptr : prepared->paged_attention()});
  }
  return result;
}

const ModelExecutionTensorBinding &
Gemma4CachedModelExecutionPlan::final_output() const noexcept {
  return impl_->finalization->prepared()->output();
}
#endif

} // namespace vulformer
