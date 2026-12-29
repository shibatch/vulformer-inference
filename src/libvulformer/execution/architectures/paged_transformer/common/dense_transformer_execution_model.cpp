#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"

#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/gguf_weight_parameter_adapter.hpp"
#include "model/gguf/packed_gguf_model_package.hpp"
#include "model/hf/hf_model.hpp"
#include "model_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace vulformer {
ModelExecutionTensorBinding resolve_transformer_gguf_decay_log(
    const ModelExecutionTensorBinding &negative_decay) {
  // GGUF stores -exp(A_log); common gate kernels consume its log magnitude.
  const auto &input = negative_decay.tensor();
  auto storage = TensorStorage::make_host(Place::local_cpu(),
      TensorMemoryKind::HostPageable, input.desc().byte_size);
  const auto *values = reinterpret_cast<const float *>(
      std::as_const(*input.storage()).host_ptr() + input.offset_bytes());
  auto *output = reinterpret_cast<float *>(storage->host_ptr());
  for (std::size_t index = 0; index < input.desc().element_count; ++index) {
    if (!std::isfinite(values[index]) || values[index] > 0)
      throw std::invalid_argument("GGUF recurrent decay must be finite and nonpositive: " +
                                  std::string(negative_decay.source_name()));
    output[index] = std::log(-values[index]);
  }
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(input.desc(), std::move(storage), 0, input.desc().byte_size),
      std::string(negative_decay.source_name()));
}

namespace {

TransformerWeightParameter
packed_weight(const std::shared_ptr<const PackedGgufModelPackage> &package,
              const std::string &name, PackedGgufTensorRole role) {
  return make_transformer_packed_gguf_weight_parameter(
      package, package->tensor(name), role);
}

ModelExecutionTensorBinding
retained_parameter(const std::shared_ptr<const PackedGgufModelPackage> &package,
                   const std::string &name) {
  return make_transformer_retained_gguf_parameter(package,
                                                  package->tensor(name));
}

// Source-resolved composition selects the actual common tensor roles. Absent
// routed-only dense slots remain empty and cannot create residency or work.
// Parameter factories retain original bytes and own representation conversion.
TransformerLayerParameters
load_packed_layer(const std::shared_ptr<const PackedGgufModelPackage> &package,
                  std::size_t layer) {
  const auto prefix = "blk." + std::to_string(layer) + ".";
  const auto &source = package->model_config();
  const bool recurrent = source.gated_delta && source.gated_delta->recurrent_layers[layer];
  const bool routed = source.expert_count != 0;
  const bool dense = !routed || source.shared_expert_feed_forward_length != 0;
  const auto ffn_suffix = routed ? "_shexp.weight" : ".weight";
  const auto weight = [&](const std::string &name, PackedGgufTensorRole role) {
    return packed_weight(package, prefix + name, role);
  };
  const auto parameter = [&](const std::string &name) {
    return retained_parameter(package, prefix + name);
  };
  std::optional<TransformerGatedDeltaLayerParameters> delta;
  if (recurrent) {
    const bool split = source.gated_delta->split_input_projection[layer];
    const bool split_gates = source.gated_delta->split_gate_projection[layer];
    const auto source_convolution = parameter("ssm_conv1d.weight");
    const auto &tensor = source_convolution.tensor();
    const auto &shape = tensor.desc().shape;
    const auto desc = TensorDesc::f32({shape.at(0), 1, shape.at(1)});
    auto convolution = ModelExecutionTensorBinding::parameter(
        TensorHandle(desc, tensor.storage(), tensor.offset_bytes(), desc.byte_size),
        std::string(source_convolution.source_name()));
    auto decay = resolve_transformer_gguf_decay_log(parameter("ssm_a"));
    delta.emplace(TransformerGatedDeltaLayerParameters{
        weight(split ? "attn_qkv.weight" : "ssm_in.weight", PackedGgufTensorRole::AttentionProjection),
        weight(split_gates ? "ssm_beta.weight" : "ssm_ba.weight", PackedGgufTensorRole::AttentionProjection),
        std::move(convolution), std::move(decay), parameter("ssm_dt.bias"),
        parameter("ssm_norm.weight"),
        split ? std::optional(weight("attn_gate.weight", PackedGgufTensorRole::AttentionProjection))
              : std::nullopt,
        split_gates ? std::optional(weight("ssm_alpha.weight", PackedGgufTensorRole::AttentionProjection))
                    : std::nullopt});
  }
  const auto absent = ModelExecutionTensorBinding{};
  return {
      .input_norm_weight = parameter("attn_norm.weight"),
      .query_weight = recurrent ? TransformerWeightParameter(absent) :
          weight("attn_q.weight", PackedGgufTensorRole::AttentionProjection),
      .key_weight = recurrent ? TransformerWeightParameter(absent) :
          weight("attn_k.weight", PackedGgufTensorRole::AttentionProjection),
      .value_weight =
          package->contains_tensor(prefix + "attn_v.weight")
              ? std::optional<TransformerWeightParameter>(weight(
                    "attn_v.weight", PackedGgufTensorRole::AttentionProjection))
              : std::nullopt,
      .output_weight = weight(recurrent ? "ssm_out.weight" : "attn_output.weight",
                              PackedGgufTensorRole::AttentionProjection),
      .post_attention_norm_weight = parameter(source.gated_delta ? "post_attention_norm.weight" : "ffn_norm.weight"),
      .gate_weight =
          dense ? weight(std::string("ffn_gate") + ffn_suffix,
                         PackedGgufTensorRole::FfnProjection)
                : TransformerWeightParameter(ModelExecutionTensorBinding{}),
      .up_weight =
          dense ? weight(std::string("ffn_up") + ffn_suffix,
                         PackedGgufTensorRole::FfnProjection)
                : TransformerWeightParameter(ModelExecutionTensorBinding{}),
      .down_weight =
          dense ? weight(std::string("ffn_down") + ffn_suffix,
                         PackedGgufTensorRole::FfnProjection)
                : TransformerWeightParameter(ModelExecutionTensorBinding{}),
      .query_norm_weight = source.qk_norm && !recurrent ? parameter("attn_q_norm.weight")
                                          : ModelExecutionTensorBinding{},
      .key_norm_weight = source.qk_norm && !recurrent ? parameter("attn_k_norm.weight")
                                        : ModelExecutionTensorBinding{},
      .query_bias = source.query_key_value_bias ? parameter("attn_q.bias")
                                                : ModelExecutionTensorBinding{},
      .key_bias = source.query_key_value_bias ? parameter("attn_k.bias")
                                              : ModelExecutionTensorBinding{},
      .value_bias = source.query_key_value_bias ? parameter("attn_v.bias")
                                                : ModelExecutionTensorBinding{},
      .output_bias = source.output_bias ? parameter("attn_output.bias")
                                        : ModelExecutionTensorBinding{},
      .router_weight = routed ? parameter("ffn_gate_inp.weight")
                              : ModelExecutionTensorBinding{},
      .shared_expert_gate_weight = source.shared_expert_gate
                                       ? parameter("ffn_gate_inp_shexp.weight")
                                       : ModelExecutionTensorBinding{},
      .gated_delta = std::move(delta)};
}

// Read and validate one source tensor once, preserving its original bytes for
// retained BF16 matrices and expert-major planes. Family policy supplies roles.
struct HfTensorBytes {
  std::string dtype;
  std::vector<std::uint8_t> bytes;
};

HfTensorBytes read_hf_tensor(HFModel &reader, const std::string &name,
                            const std::vector<std::int64_t> &shape) {
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info))
    throw DenseTransformerRepresentationError(
        DenseTransformerRepresentationErrorKind::MissingTensor, name);
  const std::vector<std::size_t> expected(shape.begin(), shape.end());
  if (shape.empty() || std::any_of(shape.begin(), shape.end(),
                                  [](auto size) { return size <= 0; }) ||
      info.shape != expected ||
      (info.dtype != "F32" && info.dtype != "F16" && info.dtype != "BF16"))
    throw DenseTransformerRepresentationError(
        DenseTransformerRepresentationErrorKind::UnsupportedTensor, name);
  std::size_t elements = 1;
  for (const auto dimension : expected) {
    const auto product = checked::try_multiply(elements, dimension);
    if (!product)
      throw DenseTransformerRepresentationError(
          DenseTransformerRepresentationErrorKind::TensorShapeOverflow, name);
    elements = product.value();
  }
  std::vector<std::uint8_t> raw;
  if (!reader.read_tensor_data(name, raw))
    throw DenseTransformerRepresentationError(
        DenseTransformerRepresentationErrorKind::UnreadableTensor, name);
  const auto bytes_per_element = info.dtype == "F32" ? sizeof(float)
                                                    : sizeof(std::uint16_t);
  const auto expected_bytes = checked::try_multiply(elements, bytes_per_element);
  if (!expected_bytes || raw.size() != expected_bytes.value())
    throw DenseTransformerRepresentationError(
        DenseTransformerRepresentationErrorKind::TensorByteExtentMismatch, name);
  return {std::move(info.dtype), std::move(raw)};
}

// Parameters use canonical Float32; F32/F16 matrix sources use the same path.
// BF16 matrices retain their source representation below instead of decoding.
ModelExecutionTensorBinding decode_hf_parameter(
    HfTensorBytes source, const std::string &name,
    const std::vector<std::int64_t> &shape) {
  const auto desc = TensorDesc::f32(shape);
  const auto values = HFModel::to_float32(source.bytes, source.dtype);
  if (values.size() != desc.element_count)
    throw DenseTransformerRepresentationError(
        DenseTransformerRepresentationErrorKind::TensorConversionFailed, name);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), values.data(), desc.byte_size);
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
}

} // namespace

ModelExecutionTensorBinding load_transformer_hf_parameter(
    HFModel &reader, const std::string &name,
    const std::vector<std::int64_t> &shape) {
  return decode_hf_parameter(read_hf_tensor(reader, name, shape), name, shape);
}

TransformerWeightParameter load_transformer_hf_weight(
    HFModel &reader, const std::string &name,
    const std::vector<std::int64_t> &shape) {
  if (shape.size() != 2)
    throw DenseTransformerRepresentationError(
        DenseTransformerRepresentationErrorKind::UnsupportedTensor, name);
  auto source = read_hf_tensor(reader, name, shape);
  if (source.dtype == "BF16")
    return TransformerWeightParameter(TransformerBf16WeightBinding(
        std::make_shared<const std::vector<std::uint8_t>>(std::move(source.bytes)),
        name, shape[0], shape[1]));
  return TransformerWeightParameter(
      decode_hf_parameter(std::move(source), name, shape));
}

std::vector<TransformerWeightParameter> load_transformer_hf_expert_weights(
    HFModel &reader, const std::string &name,
    const std::vector<std::int64_t> &shape) {
  if (shape.size() != 3)
    throw DenseTransformerRepresentationError(
        DenseTransformerRepresentationErrorKind::UnsupportedTensor, name);
  auto source = read_hf_tensor(reader, name, shape);
  std::vector<TransformerWeightParameter> planes;
  planes.reserve(shape[0]);
  if (source.dtype == "BF16") {
    const auto owner = std::make_shared<const std::vector<std::uint8_t>>(
        std::move(source.bytes));
    const auto plane_bytes = owner->size() / static_cast<std::size_t>(shape[0]);
    for (std::size_t expert = 0; expert < static_cast<std::size_t>(shape[0]); ++expert)
      planes.emplace_back(TransformerBf16WeightBinding(
          owner, owner->data() + expert * plane_bytes, plane_bytes, name,
          shape[1], shape[2]));
  } else {
    const auto tensor = decode_hf_parameter(std::move(source), name, shape);
    for (std::size_t expert = 0; expert < static_cast<std::size_t>(shape[0]); ++expert)
      planes.push_back(bind_transformer_float32_expert_plane(tensor, expert));
  }
  return planes;
}

TransformerRetainedExpertAuthority::Layer load_transformer_hf_routed_experts(
    HFModel &reader, const std::string &prefix, std::size_t expert_count,
    std::size_t hidden_width, std::size_t intermediate_width) {
  const auto count = to_int64_checked(expert_count);
  const auto hidden = to_int64_checked(hidden_width);
  const auto inner = to_int64_checked(intermediate_width);
  TransformerRetainedExpertAuthority::Layer result;
  HFModel::TensorInfo combined;
  if (reader.get_tensor_info(prefix + "gate_up_proj", combined)) {
    result.gate_up = load_transformer_hf_expert_weights(
        reader, prefix + "gate_up_proj",
        {count, to_int64_checked(checked_mul(std::size_t{2}, intermediate_width)), hidden});
    result.down = load_transformer_hf_expert_weights(
        reader, prefix + "down_proj", {count, hidden, inner});
  } else {
    for (std::size_t expert = 0; expert < expert_count; ++expert) {
      const auto key = prefix + std::to_string(expert) + ".";
      result.gate_up.push_back(load_transformer_hf_weight(
          reader, key + "gate_proj.weight", {inner, hidden}));
      result.up.push_back(load_transformer_hf_weight(
          reader, key + "up_proj.weight", {inner, hidden}));
      result.down.push_back(load_transformer_hf_weight(
          reader, key + "down_proj.weight", {hidden, inner}));
    }
  }
  return result;
}

namespace {

TransformerLayerParameters
load_hf_layer(HFModel &reader, std::size_t layer,
              const TransformerExecutionConfig &config) {
  const auto prefix = "model.layers." + std::to_string(layer) + ".";
  const auto hidden = to_int64_checked(config.hidden_width);
  const auto intermediate = to_int64_checked(config.intermediate_width);
  const auto kv = to_int64_checked(
      checked_mul(config.kv_head_count, config.head_dimension));
  const auto query = to_int64_checked(
      checked_mul(config.query_head_count, config.head_dimension));
  return {
      load_transformer_hf_parameter(reader, prefix + "input_layernorm.weight", {hidden}),
      load_transformer_hf_weight(reader, prefix + "self_attn.q_proj.weight", {query, hidden}),
      load_transformer_hf_weight(reader, prefix + "self_attn.k_proj.weight", {kv, hidden}),
      load_transformer_hf_weight(reader, prefix + "self_attn.v_proj.weight", {kv, hidden}),
      load_transformer_hf_weight(reader, prefix + "self_attn.o_proj.weight", {hidden, query}),
      load_transformer_hf_parameter(reader, prefix + "post_attention_layernorm.weight",
                   {hidden}),
      load_transformer_hf_weight(reader, prefix + "mlp.gate_proj.weight",
                {intermediate, hidden}),
      load_transformer_hf_weight(reader, prefix + "mlp.up_proj.weight", {intermediate, hidden}),
      load_transformer_hf_weight(reader, prefix + "mlp.down_proj.weight",
                {hidden, intermediate})};
}

} // namespace

class DenseTransformerExecutionModel::Impl {
public:
  Impl(ModelInstanceAuthority model_instance, TransformerExecutionConfig config,
       TransformerGlobalParameters global,
       std::vector<TransformerLayerParameters> layers,
       std::shared_ptr<const PackedGgufModelPackage> packed_source,
       std::shared_ptr<const void> semantic_owner,
       std::shared_ptr<const TransformerPackedExpertAuthority>
           packed_expert_authority,
       ActivationStorageMode activation_storage, bool packed_weights,
       bool bf16_weights, std::shared_ptr<const Qwen4MoeModelPackage> qwen4)
      : model_instance(model_instance), config(std::move(config)),
        global(std::move(global)), layers(std::move(layers)),
        packed_source(std::move(packed_source)),
        semantic_owner(std::move(semantic_owner)),
        packed_expert_authority(std::move(packed_expert_authority)),
        has_packed_weights(packed_weights), has_bf16_weights(bf16_weights),
        activation_storage(activation_storage), qwen4(std::move(qwen4)) {
    if (!valid_activation_storage_mode(this->activation_storage))
      throw std::invalid_argument(
          "invalid dense Transformer activation storage");
    // The validated common description owns selected representation facts. CPU
    // consumers must not independently count unselected layer parameters.
  }

  ModelInstanceAuthority model_instance;
  TransformerExecutionConfig config;
  TransformerGlobalParameters global;
  std::vector<TransformerLayerParameters> layers;
  std::shared_ptr<const PackedGgufModelPackage> packed_source;
  std::shared_ptr<const void> semantic_owner;
  std::shared_ptr<const TransformerPackedExpertAuthority>
      packed_expert_authority;
  bool has_packed_weights = false;
  bool has_bf16_weights = false;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
  std::shared_ptr<const Qwen4MoeModelPackage> qwen4;
};

DenseTransformerExecutionModel::DenseTransformerExecutionModel(
    ModelInstanceAuthority model_instance, TransformerExecutionConfig config,
    TransformerGlobalParameters global,
    std::vector<TransformerLayerParameters> layers,
    std::shared_ptr<const PackedGgufModelPackage> packed_source,
    std::shared_ptr<const void> semantic_owner,
    std::shared_ptr<const TransformerPackedExpertAuthority>
        packed_expert_authority,
    ActivationStorageMode activation_storage,
    std::shared_ptr<const Qwen4MoeModelPackage> qwen4) {
  if ((qwen4 ? qwen4->streams : 0) != config.parallel_residual_streams ||
      (qwen4 && (qwen4->layers.size() != config.layer_count ||
                 activation_storage != ActivationStorageMode::Float32)))
    throw std::invalid_argument("Invalid parallel residual stream execution model");
  // Source bindings retain the real storage. Semantic validation does not need
  // a physical profile or the former fabricated package-lifetime root.
  TransformerExecutionDescription validated(
      model_instance, std::move(config), global, layers, packed_source,
      packed_expert_authority, qwen4.get());
  impl_ = std::make_unique<Impl>(
      model_instance, validated.config(), std::move(global), std::move(layers),
      std::move(packed_source), std::move(semantic_owner),
      std::move(packed_expert_authority), activation_storage,
      validated.has_packed_weights(), validated.has_bf16_weights(),
      std::move(qwen4));
}

DenseTransformerExecutionModel::~DenseTransformerExecutionModel() = default;

const Qwen4MoeModelPackage *DenseTransformerExecutionModel::qwen4() const noexcept {
  return impl_->qwen4.get();
}

std::optional<CausalGroupSelection>
DenseTransformerExecutionModel::attention_selected_groups(std::size_t layer) const {
  if (const auto *source = qwen4())
    if (const auto &indexer = source->layers.at(layer).indexer)
      return CausalGroupSelection(indexer->group_size, indexer->token_budget);
  return std::nullopt;
}

ModelInstanceAuthority
DenseTransformerExecutionModel::model_instance() const noexcept {
  return impl_->model_instance;
}

const TransformerExecutionConfig &
DenseTransformerExecutionModel::config() const noexcept {
  return impl_->config;
}

const TransformerGlobalParameters &
DenseTransformerExecutionModel::global() const noexcept {
  return impl_->global;
}

const TransformerLayerParameters &
DenseTransformerExecutionModel::layer(std::size_t index) const {
  if (index >= impl_->layers.size())
    throw std::out_of_range("dense Transformer layer index");
  return impl_->layers[index];
}

bool DenseTransformerExecutionModel::has_packed_weights() const noexcept {
  return impl_->has_packed_weights;
}

bool DenseTransformerExecutionModel::has_bf16_weights() const noexcept {
  return impl_->has_bf16_weights;
}

ActivationStorageMode
DenseTransformerExecutionModel::activation_storage() const noexcept {
  return impl_->activation_storage;
}

const std::shared_ptr<const PackedGgufModelPackage> &
DenseTransformerExecutionModel::packed_source() const noexcept {
  return impl_->packed_source;
}

const std::shared_ptr<const void> &
DenseTransformerExecutionModel::semantic_owner() const noexcept {
  return impl_->semantic_owner;
}

const std::shared_ptr<const TransformerPackedExpertAuthority> &
DenseTransformerExecutionModel::packed_expert_authority() const noexcept {
  return impl_->packed_expert_authority;
}

DenseTransformerRepresentationError::DenseTransformerRepresentationError(
    DenseTransformerRepresentationErrorKind kind, std::string tensor)
    : std::runtime_error("dense Transformer representation loading failed"),
      kind_(kind), tensor_(std::move(tensor)) {}

DenseTransformerRepresentationErrorKind
DenseTransformerRepresentationError::kind() const noexcept {
  return kind_;
}

const std::string &
DenseTransformerRepresentationError::tensor() const noexcept {
  return tensor_;
}

DenseTransformerLoadedRepresentation
load_dense_transformer_packed_representation(
    std::shared_ptr<const PackedGgufModelPackage> packed) {
  if (!packed)
    throw std::invalid_argument("dense Transformer packed source is absent");
  TransformerGlobalParameters global{
      packed_weight(packed, "token_embd.weight",
                    PackedGgufTensorRole::TokenEmbedding),
      retained_parameter(packed, "output_norm.weight"),
      packed_weight(packed,
                    packed->contains_tensor("output.weight")
                        ? "output.weight"
                        : "token_embd.weight",
                    packed->contains_tensor("output.weight")
                        ? PackedGgufTensorRole::OutputProjection
                        : PackedGgufTensorRole::TokenEmbedding)};
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(packed->model_config().layer_count);
  for (std::size_t layer = 0; layer < packed->model_config().layer_count;
       ++layer)
    layers.push_back(load_packed_layer(packed, layer));
  std::shared_ptr<const TransformerPackedExpertAuthority> expert_authority;
  const auto &source = packed->model_config();
  // Slice each declared three-dimensional plane through the canonical source
  // binding owner. The immutable inventory borrows those exact ranges instead
  // of joining or expanding all experts into an additional weight allocation.
  if (source.expert_count) {
    std::vector<TransformerRetainedExpertAuthority::Layer> experts;
    experts.reserve(source.layer_count);
    for (std::size_t index = 0; index < source.layer_count; ++index) {
      const auto prefix = "blk." + std::to_string(index) + ".";
      TransformerRetainedExpertAuthority::Layer layer;
      const auto bind =
          [&](const char *suffix,
              std::vector<TransformerWeightParameter> &destination) {
            const auto &tensor = packed->tensor(prefix + suffix);
            destination.reserve(source.expert_count);
            for (std::size_t expert = 0; expert < source.expert_count; ++expert)
              destination.push_back(
                  make_transformer_gguf_expert_weight_parameter(
                      packed, tensor, PackedGgufTensorRole::FfnProjection,
                      expert));
          };
      bind("ffn_gate_exps.weight", layer.gate_up);
      bind("ffn_up_exps.weight", layer.up);
      bind("ffn_down_exps.weight", layer.down);
      experts.push_back(std::move(layer));
    }
    expert_authority =
        std::make_shared<const TransformerRetainedExpertAuthority>(
            std::move(experts));
  }
  return {std::move(global),           std::move(layers),
          std::move(packed),           {},
          std::move(expert_authority), {}};
}

DenseTransformerLoadedRepresentation load_dense_transformer_hf_representation(
    const std::string &model_directory,
    const TransformerExecutionConfig &config) {
  HFModel reader;
  reader.load_config(model_directory);
  reader.load_tensor_metadata(model_directory);
  const auto query_width =
      checked::try_multiply(config.query_head_count, config.head_dimension);
  if (config.query_head_count < config.kv_head_count ||
      config.query_head_count % config.kv_head_count != 0 || !query_width)
    throw DenseTransformerRepresentationError(
        DenseTransformerRepresentationErrorKind::UnsupportedAttentionGeometry);

  const auto vocabulary = to_int64_checked(config.vocabulary_size);
  const auto hidden = to_int64_checked(config.hidden_width);
  auto token =
      load_transformer_hf_weight(reader, "model.embed_tokens.weight", {vocabulary, hidden});
  auto final_norm = load_transformer_hf_parameter(reader, "model.norm.weight", {hidden});
  auto lm_head = config.tied_embeddings ? token
                                        : load_transformer_hf_weight(reader, "lm_head.weight",
                                                    {vocabulary, hidden});
  TransformerGlobalParameters global{std::move(token), std::move(final_norm),
                                     std::move(lm_head)};
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    layers.push_back(load_hf_layer(reader, layer, config));
  return {std::move(global),
          std::move(layers),
          {},
          {},
          {},
          reader.loaded_source_identity()};
}

} // namespace vulformer
