#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"
#include "execution/architectures/paged_transformer/mixtral/mixtral_model_package.hpp"
#include "core/checked/checked.hpp"
#include "core/identity/stable_identity.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"

#include "gguf_model.hpp"
#include "model/hf/hf_config_utils.hpp"
#include "model/hf/hf_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace vulformer {
namespace {

void require_parameter(const ModelExecutionTensorBinding &binding,
                       const std::vector<std::int64_t> &shape) {
  binding.validate();
  const auto &tensor = binding.tensor();
  if (binding.role() != ModelExecutionTensorBindingRole::Parameter ||
      tensor.desc() != TensorDesc::f32(shape) ||
      tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable ||
      !tensor.storage()->is_host_visible() || !tensor.storage()->host_ptr())
    throw std::runtime_error("invalid immutable Mixtral parameter");
}

ModelExecutionTensorBinding parameter(HFModel &reader, const std::string &name,
                                      std::vector<std::int64_t> shape) {
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info))
    throw std::runtime_error("missing Mixtral tensor: " + name);
  const std::vector<std::size_t> expected(shape.begin(), shape.end());
  if (info.shape != expected ||
      (info.dtype != "F32" && info.dtype != "F16" && info.dtype != "BF16"))
    throw std::runtime_error("unsupported Mixtral tensor shape or dtype: " +
                             name);
  std::vector<std::uint8_t> bytes;
  if (!reader.read_tensor_data(name, bytes))
    throw std::runtime_error("unreadable Mixtral tensor: " + name);
  const auto values = HFModel::to_float32(bytes, info.dtype);
  const auto desc = TensorDesc::f32(std::move(shape));
  if (values.size() != desc.element_count)
    throw std::runtime_error("Mixtral tensor byte extent mismatch: " + name);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), values.data(), desc.byte_size);
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
}

ModelExecutionTensorBinding
gguf_parameter(GGUFModel &reader, const std::string &name,
               const std::vector<std::int64_t> &shape, std::size_t slice = 0,
               std::size_t slice_count = 1) {
  const auto found = reader.get_tensors().find(name);
  if (found == reader.get_tensors().end() || found->second.type != 0)
    throw std::runtime_error("missing Float32 Llama MoE tensor: " + name);
  std::vector<std::size_t> expected_dimensions;
  expected_dimensions.reserve(shape.size() + (slice_count > 1 ? 1 : 0));
  for (auto dimension = shape.rbegin(); dimension != shape.rend(); ++dimension)
    expected_dimensions.push_back(static_cast<std::size_t>(*dimension));
  if (slice_count > 1)
    expected_dimensions.push_back(slice_count);
  if (found->second.dims != expected_dimensions || slice >= slice_count)
    throw std::runtime_error("unsupported Llama MoE tensor shape: " + name);
  std::vector<std::uint8_t> bytes;
  if (!reader.read_tensor_data(name, bytes))
    throw std::runtime_error("unreadable Llama MoE tensor: " + name);
  const auto desc = TensorDesc::f32(shape);
  const auto required_bytes =
      checked::try_multiply(desc.byte_size, slice_count);
  if (!required_bytes)
    throw std::runtime_error("Llama MoE tensor byte extent overflow: " + name);
  if (bytes.size() != required_bytes.value())
    throw std::runtime_error("Llama MoE tensor byte extent mismatch: " + name);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), bytes.data() + slice * desc.byte_size,
              desc.byte_size);
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
}

MixtralLayerParameters load_layer(HFModel &reader, std::size_t layer,
                                  const MixtralResolvedConfig &config) {
  const auto prefix = "model.layers." + std::to_string(layer) + ".";
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto f = static_cast<std::int64_t>(config.intermediate_width);
  const auto q = static_cast<std::int64_t>(config.query_head_count *
                                           config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  MixtralLayerParameters result{
      parameter(reader, prefix + "input_layernorm.weight", {h}),
      parameter(reader, prefix + "self_attn.q_proj.weight", {q, h}),
      parameter(reader, prefix + "self_attn.k_proj.weight", {kv, h}),
      parameter(reader, prefix + "self_attn.v_proj.weight", {kv, h}),
      parameter(reader, prefix + "self_attn.o_proj.weight", {h, q}),
      parameter(reader, prefix + "post_attention_layernorm.weight", {h}),
      parameter(reader, prefix + "block_sparse_moe.gate.weight",
                {static_cast<std::int64_t>(config.expert_count), h}),
      {}};
  result.experts.reserve(config.expert_count);
  for (std::size_t expert = 0; expert < config.expert_count; ++expert) {
    const auto expert_prefix =
        prefix + "block_sparse_moe.experts." + std::to_string(expert) + ".";
    result.experts.push_back(
        {parameter(reader, expert_prefix + "w1.weight", {f, h}),
         parameter(reader, expert_prefix + "w2.weight", {h, f}),
         parameter(reader, expert_prefix + "w3.weight", {f, h})});
  }
  return result;
}

} // namespace

class MixtralModelPackage::Impl {
public:
  Impl(MixtralModelIdentity identity, MixtralResolvedConfig config,
       MixtralGlobalParameters global,
       std::vector<MixtralLayerParameters> layers,
       ActivationStorageMode activation_storage)
      : identity(std::move(identity)), config(config),
        global(std::move(global)), layers(std::move(layers)),
        activation_storage(activation_storage) {}
  MixtralModelIdentity identity;
  MixtralResolvedConfig config;
  MixtralGlobalParameters global;
  std::vector<MixtralLayerParameters> layers;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
};

MixtralModelPackage::MixtralModelPackage(
    MixtralModelIdentity identity, MixtralResolvedConfig config,
    MixtralGlobalParameters global, std::vector<MixtralLayerParameters> layers,
    ActivationStorageMode activation_storage) {
  if (!valid_activation_storage_mode(activation_storage))
    throw std::invalid_argument("invalid Mixtral activation storage mode");
  if (!identity.model_instance.is_valid())
    identity.model_instance = issue_model_instance_authority();
  const auto int64_max =
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
  const auto query_width =
      checked::try_multiply(config.query_head_count, config.head_dimension);
  const auto kv_width =
      checked::try_multiply(config.kv_head_count, config.head_dimension);
  if (!config.vocabulary_size || !config.hidden_width ||
      !config.intermediate_width || !config.layer_count ||
      !config.maximum_sequence_length || !config.query_head_count ||
      !config.kv_head_count || !config.head_dimension ||
      config.head_dimension % 2 ||
      config.query_head_count < config.kv_head_count ||
      config.query_head_count % config.kv_head_count || !query_width ||
      query_width.value() != config.hidden_width || !kv_width ||
      config.vocabulary_size > int64_max || config.hidden_width > int64_max ||
      config.intermediate_width > int64_max || !config.expert_count ||
      !config.active_expert_count ||
      config.active_expert_count > config.expert_count ||
      !std::isfinite(config.rms_norm_epsilon) || config.rms_norm_epsilon <= 0 ||
      !std::isfinite(config.rope_theta) || config.rope_theta <= 0 ||
      !std::isfinite(config.rope_factor) || config.rope_factor <= 0 ||
      !std::isfinite(config.rope_low_frequency_factor) ||
      config.rope_low_frequency_factor <= 0 ||
      !std::isfinite(config.rope_high_frequency_factor) ||
      config.rope_high_frequency_factor <= 0 ||
      !config.rope_original_sequence_length ||
      layers.size() != config.layer_count)
    throw std::runtime_error("unsupported Mixtral identity/configuration");
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto f = static_cast<std::int64_t>(config.intermediate_width);
  const auto v = static_cast<std::int64_t>(config.vocabulary_size);
  const auto q = static_cast<std::int64_t>(query_width.value());
  const auto kv = static_cast<std::int64_t>(kv_width.value());
  require_parameter(global.token_embedding, {v, h});
  require_parameter(global.final_norm_weight, {h});
  require_parameter(global.output_weight, {v, h});
  const bool tied = same_model_execution_tensor_view(
      global.token_embedding.tensor(), global.output_weight.tensor());
  if (tied != config.tied_embeddings)
    throw std::runtime_error("Mixtral output embedding ownership mismatch");
  for (const auto &layer : layers) {
    require_parameter(layer.input_norm_weight, {h});
    require_parameter(layer.query_weight, {q, h});
    require_parameter(layer.key_weight, {kv, h});
    require_parameter(layer.value_weight, {kv, h});
    require_parameter(layer.output_weight, {h, q});
    require_parameter(layer.post_attention_norm_weight, {h});
    require_parameter(layer.router_weight,
                      {static_cast<std::int64_t>(config.expert_count), h});
    if (layer.experts.size() != config.expert_count)
      throw std::runtime_error("Mixtral expert inventory mismatch");
    for (const auto &expert : layer.experts) {
      require_parameter(expert.gate_weight, {f, h});
      require_parameter(expert.down_weight, {h, f});
      require_parameter(expert.up_weight, {f, h});
    }
  }
  impl_ = std::make_unique<Impl>(std::move(identity), config, std::move(global),
                                 std::move(layers), activation_storage);
}

MixtralModelPackage::~MixtralModelPackage() = default;
const MixtralModelIdentity &MixtralModelPackage::identity() const noexcept {
  return impl_->identity;
}
const MixtralResolvedConfig &MixtralModelPackage::config() const noexcept {
  return impl_->config;
}
const MixtralGlobalParameters &MixtralModelPackage::global() const noexcept {
  return impl_->global;
}
const MixtralLayerParameters &
MixtralModelPackage::layer(std::size_t index) const {
  if (index >= impl_->layers.size())
    throw std::out_of_range("Mixtral layer index");
  return impl_->layers[index];
}
ActivationStorageMode MixtralModelPackage::activation_storage() const noexcept {
  return impl_->activation_storage;
}

std::shared_ptr<const MixtralModelPackage>
make_mixtral_activation_storage_package(const MixtralModelPackage &source,
                                        ActivationStorageMode mode) {
  if (!valid_activation_storage_mode(mode))
    throw std::invalid_argument("invalid Mixtral activation storage mode");
  auto identity = source.identity();
  identity.model_instance = issue_model_instance_authority();
  std::vector<MixtralLayerParameters> layers;
  layers.reserve(source.config().layer_count);
  for (std::size_t layer = 0; layer < source.config().layer_count; ++layer)
    layers.push_back(source.layer(layer));
  return std::make_shared<const MixtralModelPackage>(
      std::move(identity), source.config(), source.global(), std::move(layers),
      mode);
}

std::shared_ptr<const MixtralModelPackage>
load_r6_3_mixtral_model_package(const std::string &model_directory) {
  HFModel reader;
  if (!reader.load_config(model_directory) ||
      !reader.load_tensor_metadata(model_directory))
    throw std::runtime_error("Mixtral model is incomplete");
  const auto &source = reader.get_config();
  const auto parsed = parse_hf_config(source);
  const bool llama3_rope = parsed.rope_scaling_type == "llama3";
  const bool default_rope =
      parsed.rope_scaling_type.empty() || parsed.rope_scaling_type == "default";
  if (!parsed.is_mixtral ||
      parsed.ffn_activation_kind != FfnActivationKind::Silu ||
      parsed.has_qkv_bias || parsed.attn_softcap != 0.0f ||
      parsed.final_softcap != 0.0f || (!llama3_rope && !default_rope) ||
      parsed.dim <= 0 || parsed.hidden_dim <= 0 || parsed.n_layers <= 0 ||
      parsed.seq_len <= 0 || parsed.n_heads <= 0 || parsed.n_kv_heads <= 0 ||
      parsed.head_size <= 0 || parsed.vocab_size <= 0 ||
      parsed.n_experts <= 0 || parsed.n_experts_active <= 0)
    throw std::runtime_error("unsupported Mixtral configuration");
  MixtralResolvedConfig config{
      static_cast<std::size_t>(parsed.vocab_size),
      static_cast<std::size_t>(parsed.dim),
      static_cast<std::size_t>(parsed.hidden_dim),
      static_cast<std::size_t>(parsed.n_layers),
      static_cast<std::size_t>(parsed.seq_len),
      static_cast<std::size_t>(parsed.n_heads),
      static_cast<std::size_t>(parsed.n_kv_heads),
      static_cast<std::size_t>(parsed.head_size),
      parsed.rms_norm_eps,
      parsed.rope_freq_base,
      llama3_rope ? parsed.rope_scaling_factor : 1.0f,
      llama3_rope ? parsed.rope_scaling_low_freq_factor : 1.0f,
      llama3_rope ? parsed.rope_scaling_high_freq_factor : 1.0f,
      llama3_rope ? static_cast<std::size_t>(parsed.rope_scaling_orig_max_pos)
                  : static_cast<std::size_t>(parsed.seq_len),
      static_cast<std::size_t>(parsed.n_experts),
      static_cast<std::size_t>(parsed.n_experts_active),
      parsed.tie_word_embeddings,
      llama3_rope,
      true};
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto v = static_cast<std::int64_t>(config.vocabulary_size);
  auto embedding = parameter(reader, "model.embed_tokens.weight", {v, h});
  auto output =
      config.tied_embeddings
          ? ModelExecutionTensorBinding::parameter(
                embedding.tensor(), std::string(embedding.source_name()))
          : parameter(reader, "lm_head.weight", {v, h});
  MixtralGlobalParameters global{std::move(embedding),
                                 parameter(reader, "model.norm.weight", {h}),
                                 std::move(output)};
  std::vector<MixtralLayerParameters> layers;
  layers.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    layers.push_back(load_layer(reader, layer, config));
  return std::make_shared<const MixtralModelPackage>(
      MixtralModelIdentity{
          source.value("_name_or_path",
                       source.value("model_type", std::string("mixtral"))),
          {},
          reader.loaded_source_identity()},
      std::move(config), std::move(global), std::move(layers));
}

std::shared_ptr<const MixtralModelPackage>
load_llama_moe_gguf_model_package(const std::string &gguf_path) {
  GGUFModel reader;
  reader.load(gguf_path);
  const auto *architecture =
      reader.get_metadata_value<std::string>("general.architecture");
  if (!architecture || *architecture != "llama")
    throw std::runtime_error("Llama MoE GGUF architecture is invalid");
  const auto positive = [&](const std::string &key) {
    const auto value = reader.get_int(key, -1);
    if (value <= 0)
      throw std::runtime_error("Llama MoE GGUF metadata is invalid: " + key);
    return static_cast<std::size_t>(value);
  };
  MixtralResolvedConfig config;
  config.hidden_width = positive("llama.embedding_length");
  config.intermediate_width = positive("llama.feed_forward_length");
  config.layer_count = positive("llama.block_count");
  config.maximum_sequence_length = positive("llama.context_length");
  config.query_head_count = positive("llama.attention.head_count");
  config.kv_head_count = positive("llama.attention.head_count_kv");
  config.head_dimension = reader.get_int("llama.attention.key_length") > 0
                              ? positive("llama.attention.key_length")
                              : config.hidden_width / config.query_head_count;
  config.vocabulary_size = reader.get_int("llama.vocab_size") > 0
                               ? positive("llama.vocab_size")
                               : reader.get_array_size("tokenizer.ggml.tokens");
  config.rms_norm_epsilon =
      reader.get_float("llama.attention.layer_norm_rms_epsilon", 1.0e-5F);
  config.rope_theta = reader.get_float("llama.rope.freq_base", 10000.0F);
  config.rope_factor = 1.0F;
  config.rope_low_frequency_factor = 1.0F;
  config.rope_high_frequency_factor = 1.0F;
  config.rope_original_sequence_length = config.maximum_sequence_length;
  config.expert_count = positive("llama.expert_count");
  config.active_expert_count = positive("llama.expert_used_count");
  config.tied_embeddings =
      reader.get_tensors().find("output.weight") == reader.get_tensors().end();
  config.llama3_rope_scaling = false;
  config.split_half_rope = false;

  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto f = static_cast<std::int64_t>(config.intermediate_width);
  const auto v = static_cast<std::int64_t>(config.vocabulary_size);
  const auto q = static_cast<std::int64_t>(config.query_head_count *
                                           config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  auto embedding = gguf_parameter(reader, "token_embd.weight", {v, h});
  auto output =
      config.tied_embeddings
          ? ModelExecutionTensorBinding::parameter(
                embedding.tensor(), std::string(embedding.source_name()))
          : gguf_parameter(reader, "output.weight", {v, h});
  MixtralGlobalParameters global{
      std::move(embedding), gguf_parameter(reader, "output_norm.weight", {h}),
      std::move(output)};
  std::vector<MixtralLayerParameters> layers;
  layers.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    MixtralLayerParameters parameters{
        gguf_parameter(reader, prefix + "attn_norm.weight", {h}),
        gguf_parameter(reader, prefix + "attn_q.weight", {q, h}),
        gguf_parameter(reader, prefix + "attn_k.weight", {kv, h}),
        gguf_parameter(reader, prefix + "attn_v.weight", {kv, h}),
        gguf_parameter(reader, prefix + "attn_output.weight", {h, q}),
        gguf_parameter(reader, prefix + "ffn_norm.weight", {h}),
        gguf_parameter(reader, prefix + "ffn_gate_inp.weight",
                       {static_cast<std::int64_t>(config.expert_count), h}),
        {}};
    parameters.experts.reserve(config.expert_count);
    for (std::size_t expert = 0; expert < config.expert_count; ++expert) {
      parameters.experts.push_back(
          {gguf_parameter(reader, prefix + "ffn_gate_exps.weight", {f, h},
                          expert, config.expert_count),
           gguf_parameter(reader, prefix + "ffn_down_exps.weight", {h, f},
                          expert, config.expert_count),
           gguf_parameter(reader, prefix + "ffn_up_exps.weight", {f, h}, expert,
                          config.expert_count)});
    }
    layers.push_back(std::move(parameters));
  }
  identity::LoadedSourceIdentityBuilder identity("llama-moe-gguf-model-v1");
  identity.record("architecture", *architecture);
  identity.record("file-bytes", std::to_string(reader.get_file_size()));
  identity.record("data-offset", std::to_string(reader.get_data_offset()));
  identity.record("tensor-count", std::to_string(reader.get_tensors().size()));
  const auto data_offset =
      checked::try_narrow<std::size_t>(reader.get_data_offset());
  const auto file_bytes = reader.get_file_bytes();
  if (!data_offset || !file_bytes || data_offset.value() > file_bytes->size())
    throw std::logic_error("validated GGUF data offset is not representable");
  identity.record_model_source_component(
      "header",
      std::span<const std::uint8_t>(*file_bytes).first(data_offset.value()));
  identity.record_bounded_sample(
      "tensor-payload",
      std::span<const std::uint8_t>(*file_bytes).subspan(data_offset.value()));
  const auto source_identity = identity.finish();
  const auto *name = reader.get_metadata_value<std::string>("general.name");
  return std::make_shared<const MixtralModelPackage>(
      MixtralModelIdentity{name ? *name : "llama-moe", {}, source_identity},
      std::move(config), std::move(global), std::move(layers));
}

TransformerExecutionConfig
common_mixtral_execution_config(const MixtralModelPackage &package) {
  const auto &source = package.config();
  TransformerExecutionConfig config;
  config.activation_storage = package.activation_storage();
  config.vocabulary_size = source.vocabulary_size;
  config.hidden_width = source.hidden_width;
  config.intermediate_width = source.intermediate_width;
  config.layer_count = source.layer_count;
  config.maximum_sequence_length = source.maximum_sequence_length;
  config.query_head_count = source.query_head_count;
  config.kv_head_count = source.kv_head_count;
  config.head_dimension = source.head_dimension;
  config.rms_norm_epsilon = source.rms_norm_epsilon;
  config.rope_theta = source.rope_theta;
  config.tied_embeddings = source.tied_embeddings;
  config.rotary_dimension = source.head_dimension;
  config.rope_scaling_factor =
      source.llama3_rope_scaling ? source.rope_factor : 1.0f;
  config.rope_type = source.llama3_rope_scaling ? "llama3" : "default";
  config.activation = "silu";
  config.split_half_rope = source.split_half_rope;
  config.uses_rope = TransformerLayerSchedule::all_rope(source.layer_count);
  config.embedding_scale = 1.0f;
  config.feed_forward_composition =
      TransformerFeedForwardComposition::RoutedExpertsOnly;
  config.expert_count = source.expert_count;
  config.active_expert_count = source.active_expert_count;
  config.normalize_topk_probabilities = true;
  config.cpu_expert_contribution_order =
      CpuExpertContributionOrder::SelectedSlot;
  config.rope_inverse_frequencies.resize(source.head_dimension / 2);
  for (std::size_t pair = 0; pair < source.head_dimension / 2; ++pair) {
    float frequency = std::pow(source.rope_theta,
                               -static_cast<float>(pair * 2) /
                                   static_cast<float>(source.head_dimension));
    if (source.llama3_rope_scaling) {
      const float wavelength = 2.0f * std::numbers::pi_v<float> / frequency;
      const float low_wavelength =
          static_cast<float>(source.rope_original_sequence_length) /
          source.rope_low_frequency_factor;
      const float high_wavelength =
          static_cast<float>(source.rope_original_sequence_length) /
          source.rope_high_frequency_factor;
      if (wavelength > low_wavelength)
        frequency /= source.rope_factor;
      else if (wavelength >= high_wavelength) {
        const float smooth =
            (static_cast<float>(source.rope_original_sequence_length) /
                 wavelength -
             source.rope_low_frequency_factor) /
            (source.rope_high_frequency_factor -
             source.rope_low_frequency_factor);
        frequency = (1.0f - smooth) * frequency / source.rope_factor +
                    smooth * frequency;
      }
    }
    config.rope_inverse_frequencies[pair] = frequency;
  }

  return config;
}

std::shared_ptr<const DenseTransformerExecutionModel>
adapt_mixtral_for_common_execution(
    std::shared_ptr<const MixtralModelPackage> package) {
  if (!package)
    throw std::invalid_argument("Mixtral execution adapter package is absent");
  const auto &source = package->config();
  auto config = common_mixtral_execution_config(*package);
  // The package owns each original expert matrix. Retain those immutable
  // views through the common inventory instead of joining full F32 payloads.
  std::vector<TransformerRetainedExpertAuthority::Layer> experts;
  experts.reserve(source.layer_count);
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(source.layer_count);
  for (std::size_t layer = 0; layer < source.layer_count; ++layer) {
    const auto &p = package->layer(layer);
    TransformerRetainedExpertAuthority::Layer matrices;
    matrices.gate_up.reserve(source.expert_count);
    matrices.up.reserve(source.expert_count);
    matrices.down.reserve(source.expert_count);
    for (const auto &expert : p.experts) {
      matrices.gate_up.emplace_back(expert.gate_weight);
      matrices.up.emplace_back(expert.up_weight);
      matrices.down.emplace_back(expert.down_weight);
    }
    experts.push_back(std::move(matrices));
    layers.push_back({
        .input_norm_weight = p.input_norm_weight,
        .query_weight = TransformerWeightParameter(p.query_weight),
        .key_weight = TransformerWeightParameter(p.key_weight),
        .value_weight = TransformerWeightParameter(p.value_weight),
        .output_weight = TransformerWeightParameter(p.output_weight),
        .post_attention_norm_weight = p.post_attention_norm_weight,
        // Routed layers never prepare the dense FFN path.  Keep the common
        // package's non-nullable dense weight slots bound to immutable model
        // authority rather than inventing a synthetic tensor.
        .gate_weight = TransformerWeightParameter(p.query_weight),
        .up_weight = TransformerWeightParameter(p.query_weight),
        .down_weight = TransformerWeightParameter(p.query_weight),
        .router_weight = p.router_weight,
    });
  }
  const auto &global = package->global();
  return std::make_shared<const DenseTransformerExecutionModel>(
      package->identity().model_instance, std::move(config),
      TransformerGlobalParameters{
          TransformerWeightParameter(global.token_embedding),
          global.final_norm_weight,
          TransformerWeightParameter(global.output_weight)},
      std::move(layers), nullptr,
      std::shared_ptr<const void>(package, package.get()),
      std::make_shared<const TransformerRetainedExpertAuthority>(
          std::move(experts)),
      package->activation_storage());
}

// Provider selection adds physical policy to the same immutable source model.
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_mixtral_for_common_vulkan(
    std::shared_ptr<const MixtralModelPackage> package) {
  auto model = adapt_mixtral_for_common_execution(package);
  return adapt_dense_transformer_execution_for_common_vulkan(
      std::move(model), std::shared_ptr<const void>(package, package.get()),
      TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort);
}

} // namespace vulformer
