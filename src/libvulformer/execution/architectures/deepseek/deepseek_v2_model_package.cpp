#include "execution/architectures/deepseek/deepseek_v2_model_package.hpp"

#include "core/checked/checked.hpp"
#include "model/hf/hf_model.hpp"
#include "model/hf/hf_tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>
#include <string_view>

namespace vulformer {
namespace {

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *owner) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw DeepSeekV2Invalid(std::string(owner) + " overflows");
  return result.value();
}

std::int64_t tensor_dimension(std::size_t value, const char *owner) {
  const auto result = checked::try_narrow<std::int64_t>(value);
  if (!result)
    throw DeepSeekV2Invalid(std::string(owner) + " is not representable");
  return result.value();
}

std::size_t positive_size(const nlohmann::json &source, const char *key) {
  const auto found = source.find(key);
  if (found == source.end() ||
      (!found->is_number_integer() && !found->is_number_unsigned()))
    throw DeepSeekV2Invalid(std::string("invalid DeepSeek V2 ") + key);
  try {
    const auto value = found->get<std::int64_t>();
    if (value <= 0)
      throw DeepSeekV2Invalid(std::string("invalid DeepSeek V2 ") + key);
    return static_cast<std::size_t>(value);
  } catch (const DeepSeekV2Invalid &) {
    throw;
  } catch (...) {
    throw DeepSeekV2Invalid(std::string("invalid DeepSeek V2 ") + key);
  }
}

double finite_number(const nlohmann::json &source, const char *key) {
  const auto found = source.find(key);
  if (found == source.end() || !found->is_number())
    throw DeepSeekV2Invalid(std::string("invalid DeepSeek V2 ") + key);
  const auto value = found->get<double>();
  if (!std::isfinite(value))
    throw DeepSeekV2Invalid(std::string("invalid DeepSeek V2 ") + key);
  return value;
}

float finite_float(const nlohmann::json &source, const char *key) {
  const auto value = static_cast<float>(finite_number(source, key));
  if (!std::isfinite(value))
    throw DeepSeekV2Invalid(std::string("invalid DeepSeek V2 ") + key);
  return value;
}

bool exact_bool(const nlohmann::json &source, const char *key) {
  const auto found = source.find(key);
  if (found == source.end() || !found->is_boolean())
    throw DeepSeekV2Invalid(std::string("invalid DeepSeek V2 ") + key);
  return found->get<bool>();
}

void require_string(const nlohmann::json &source, const char *key,
                    std::string_view expected) {
  const auto found = source.find(key);
  if (found == source.end() || !found->is_string() ||
      found->get_ref<const std::string &>() != expected)
    throw DeepSeekV2Unsupported(std::string("unsupported DeepSeek V2 ") + key);
}

void require_null(const nlohmann::json &source, const char *key) {
  const auto found = source.find(key);
  if (found == source.end() || !found->is_null())
    throw DeepSeekV2Unsupported(std::string("unsupported DeepSeek V2 ") + key);
}

DeepSeekV2ResolvedConfig resolve_config(const nlohmann::json &source) {
  if (!source.is_object())
    throw DeepSeekV2Invalid("invalid DeepSeek V2 configuration root");
  const auto model_type = source.find("model_type");
  if (model_type == source.end() || !model_type->is_string())
    throw DeepSeekV2Invalid("invalid DeepSeek V2 model_type");
  const auto &model_type_value = model_type->get_ref<const std::string &>();
  if (model_type_value != "deepseek_v2" && model_type_value != "deepseek2")
    throw DeepSeekV2Unsupported("unsupported DeepSeek V2 model_type");
  const auto architectures = source.find("architectures");
  if (architectures == source.end() || !architectures->is_array() ||
      architectures->size() != 1 || !(*architectures)[0].is_string() ||
      (*architectures)[0].get_ref<const std::string &>() !=
          "DeepseekV2ForCausalLM")
    throw DeepSeekV2Unsupported("unsupported DeepSeek V2 architecture");
  require_string(source, "dtype", "float32");
  require_string(source, "hidden_act", "silu");
  require_string(source, "topk_method", "greedy");
  require_null(source, "n_group");
  require_null(source, "topk_group");
  if (exact_bool(source, "attention_bias") || exact_bool(source, "mlp_bias") ||
      finite_number(source, "attention_dropout") != 0.0)
    throw DeepSeekV2Unsupported("DeepSeek V2 bias or dropout is unsupported");
  if (positive_size(source, "pretraining_tp") != 1)
    throw DeepSeekV2Unsupported(
        "DeepSeek V2 tensor parallel weights are unsupported");

  DeepSeekV2ResolvedConfig result;
  result.vocabulary_size = positive_size(source, "vocab_size");
  result.hidden_width = positive_size(source, "hidden_size");
  result.layer_count = positive_size(source, "num_hidden_layers");
  result.maximum_sequence_length =
      positive_size(source, "max_position_embeddings");
  result.query_head_count = positive_size(source, "num_attention_heads");
  result.kv_head_count = positive_size(source, "num_key_value_heads");
  result.query_key_nonrotary_width = positive_size(source, "qk_nope_head_dim");
  result.query_key_rotary_width = positive_size(source, "qk_rope_head_dim");
  result.value_head_width = positive_size(source, "v_head_dim");
  result.kv_low_rank_width = positive_size(source, "kv_lora_rank");
  result.dense_intermediate_width = positive_size(source, "intermediate_size");
  result.first_moe_layer = positive_size(source, "first_k_dense_replace");
  result.routed_expert_count = positive_size(source, "n_routed_experts");
  result.selected_expert_count = positive_size(source, "num_experts_per_tok");
  result.routed_expert_intermediate_width =
      positive_size(source, "moe_intermediate_size");
  result.shared_expert_count = positive_size(source, "n_shared_experts");
  result.shared_expert_intermediate_width = checked_multiply(
      result.shared_expert_count, result.routed_expert_intermediate_width,
      "DeepSeek V2 shared expert width");
  result.rms_norm_epsilon = finite_float(source, "rms_norm_eps");
  result.routed_scaling_factor = finite_float(source, "routed_scaling_factor");
  result.normalize_selected_probabilities =
      exact_bool(source, "norm_topk_prob");
  result.tied_embeddings = exact_bool(source, "tie_word_embeddings");

  const auto query_rank = source.find("q_lora_rank");
  if (query_rank == source.end())
    throw DeepSeekV2Invalid(
        "DeepSeek V2 q_lora_rank must preserve null/value state");
  if (!query_rank->is_null()) {
    if (!query_rank->is_number_integer() && !query_rank->is_number_unsigned())
      throw DeepSeekV2Invalid("invalid DeepSeek V2 q_lora_rank");
    const auto value = query_rank->get<std::int64_t>();
    if (value <= 0)
      throw DeepSeekV2Invalid("invalid DeepSeek V2 q_lora_rank");
    result.query_low_rank_width = positive_size(source, "q_lora_rank");
  }

  const auto rope = source.find("rope_parameters");
  if (rope == source.end() || !rope->is_object())
    throw DeepSeekV2Invalid("invalid DeepSeek V2 rope_parameters");
  require_string(*rope, "rope_type", "default");
  result.rope.theta = finite_float(*rope, "rope_theta");
  result.rope.attention_factor = 1.0f;
  if (!(result.rope.theta > 0.0f) || result.rope.theta == 1.0f ||
      !(result.rms_norm_epsilon > 0.0f) ||
      !(result.routed_scaling_factor > 0.0f) ||
      result.query_key_rotary_width % 2 ||
      result.kv_head_count != result.query_head_count ||
      result.first_moe_layer >= result.layer_count ||
      result.selected_expert_count > result.routed_expert_count ||
      !result.tied_embeddings || result.normalize_selected_probabilities)
    throw DeepSeekV2Unsupported("unsupported DeepSeek V2 semantic subset");

  result.rope.inverse_frequencies.reserve(result.query_key_rotary_width / 2);
  for (std::size_t pair = 0; pair < result.query_key_rotary_width / 2; ++pair) {
    const auto exponent = static_cast<double>(2 * pair) /
                          static_cast<double>(result.query_key_rotary_width);
    result.rope.inverse_frequencies.push_back(static_cast<float>(
        1.0 / std::pow(static_cast<double>(result.rope.theta), exponent)));
  }
  checked_multiply(result.query_head_count,
                   result.query_key_nonrotary_width +
                       result.query_key_rotary_width,
                   "DeepSeek V2 query projection width");
  checked_multiply(result.query_head_count,
                   result.query_key_nonrotary_width + result.value_head_width,
                   "DeepSeek V2 KV expansion width");
  checked_multiply(result.layer_count, result.maximum_sequence_length,
                   "DeepSeek V2 layer/token extent");
  if (result.vocabulary_size >
      static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw DeepSeekV2Unsupported(
        "DeepSeek V2 vocabulary exceeds tokenizer representation");
  return result;
}

ModelExecutionTensorBinding parameter(HFModel &reader, const std::string &name,
                                      std::vector<std::int64_t> shape,
                                      std::set<std::string> &expected) {
  if (!expected.insert(name).second)
    throw DeepSeekV2Invalid("duplicate DeepSeek V2 tensor role: " + name);
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info))
    throw DeepSeekV2Invalid("missing DeepSeek V2 tensor: " + name);
  std::vector<std::size_t> expected_shape;
  expected_shape.reserve(shape.size());
  for (const auto dimension : shape) {
    if (dimension <= 0)
      throw DeepSeekV2Invalid("invalid DeepSeek V2 tensor dimension: " + name);
    expected_shape.push_back(static_cast<std::size_t>(dimension));
  }
  if (info.dtype != "F32" || info.shape != expected_shape)
    throw DeepSeekV2Invalid("invalid DeepSeek V2 tensor shape or dtype: " +
                            name);
  std::vector<std::uint8_t> bytes;
  if (!reader.read_tensor_data(name, bytes))
    throw DeepSeekV2Invalid("unreadable DeepSeek V2 tensor: " + name);
  const auto desc = TensorDesc::f32(std::move(shape));
  if (bytes.size() != desc.byte_size)
    throw DeepSeekV2Invalid("invalid DeepSeek V2 tensor byte extent: " + name);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), bytes.data(), bytes.size());
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
}

DeepSeekV2MlpParameters load_mlp(HFModel &reader, const std::string &prefix,
                                 std::size_t hidden, std::size_t intermediate,
                                 std::set<std::string> &expected) {
  const auto h = tensor_dimension(hidden, "DeepSeek V2 hidden dimension");
  const auto i =
      tensor_dimension(intermediate, "DeepSeek V2 intermediate dimension");
  return {parameter(reader, prefix + "gate_proj.weight", {i, h}, expected),
          parameter(reader, prefix + "up_proj.weight", {i, h}, expected),
          parameter(reader, prefix + "down_proj.weight", {h, i}, expected)};
}

DeepSeekV2LayerParameters load_layer(HFModel &reader, std::size_t index,
                                     const DeepSeekV2ResolvedConfig &config,
                                     std::set<std::string> &expected) {
  const auto prefix = "model.layers." + std::to_string(index) + ".";
  const auto attention = prefix + "self_attn.";
  const auto h =
      tensor_dimension(config.hidden_width, "DeepSeek V2 hidden dimension");
  const auto heads = config.query_head_count;
  const auto qk =
      config.query_key_nonrotary_width + config.query_key_rotary_width;
  const auto q = tensor_dimension(
      checked_multiply(heads, qk, "DeepSeek V2 query projection dimension"),
      "DeepSeek V2 query projection dimension");
  const auto kva =
      tensor_dimension(config.kv_low_rank_width + config.query_key_rotary_width,
                       "DeepSeek V2 compressed projection dimension");
  const auto kvb = tensor_dimension(
      checked_multiply(
          heads, config.query_key_nonrotary_width + config.value_head_width,
          "DeepSeek V2 expanded KV projection dimension"),
      "DeepSeek V2 expanded KV projection dimension");
  const auto rank =
      tensor_dimension(config.query_low_rank_width ? config.query_low_rank_width
                                                   : config.hidden_width,
                       "DeepSeek V2 query-rank dimension");
  DeepSeekV2LayerParameters result{
      index < config.first_moe_layer ? DeepSeekV2LayerKind::Dense
                                     : DeepSeekV2LayerKind::Moe,
      parameter(reader, prefix + "input_layernorm.weight", {h}, expected),
      {parameter(reader,
                 attention + (config.query_low_rank_width ? "q_b_proj.weight"
                                                          : "q_proj.weight"),
                 {q, config.query_low_rank_width
                         ? tensor_dimension(config.query_low_rank_width,
                                            "DeepSeek V2 query-rank dimension")
                         : h},
                 expected),
       parameter(reader, attention + "kv_a_proj_with_mqa.weight", {kva, h},
                 expected),
       parameter(reader, attention + "kv_a_layernorm.weight",
                 {tensor_dimension(config.kv_low_rank_width,
                                   "DeepSeek V2 KV-rank dimension")},
                 expected),
       parameter(reader, attention + "kv_b_proj.weight",
                 {kvb, static_cast<std::int64_t>(config.kv_low_rank_width)},
                 expected),
       parameter(
           reader, attention + "o_proj.weight",
           {h, tensor_dimension(
                   checked_multiply(heads, config.value_head_width,
                                    "DeepSeek V2 value projection dimension"),
                   "DeepSeek V2 value projection dimension")},
           expected),
       config.query_low_rank_width
           ? std::optional<TransformerWeightParameter>{parameter(
                 reader, attention + "q_a_proj.weight", {rank, h}, expected)}
           : std::nullopt,
       config.query_low_rank_width
           ? parameter(reader, attention + "q_a_layernorm.weight", {rank},
                       expected)
           : ModelExecutionTensorBinding{}},
      parameter(reader, prefix + "post_attention_layernorm.weight", {h},
                expected),
      std::nullopt,
      std::nullopt};
  if (result.kind == DeepSeekV2LayerKind::Dense) {
    result.dense_mlp.emplace(
        load_mlp(reader, prefix + "mlp.", config.hidden_width,
                 config.dense_intermediate_width, expected));
  } else {
    DeepSeekV2MoeParameters moe{
        parameter(reader, prefix + "mlp.gate.weight",
                  {tensor_dimension(config.routed_expert_count,
                                    "DeepSeek V2 routed-expert dimension"),
                   h},
                  expected),
        {},
        load_mlp(reader, prefix + "mlp.shared_experts.", config.hidden_width,
                 config.shared_expert_intermediate_width, expected)};
    moe.routed_experts.reserve(config.routed_expert_count);
    for (std::size_t expert = 0; expert < config.routed_expert_count;
         ++expert) {
      const auto ep = prefix + "mlp.experts." + std::to_string(expert) + ".";
      const auto loaded =
          load_mlp(reader, ep, config.hidden_width,
                   config.routed_expert_intermediate_width, expected);
      moe.routed_experts.push_back(
          {loaded.gate_weight, loaded.up_weight, loaded.down_weight});
    }
    result.moe.emplace(std::move(moe));
  }
  return result;
}

} // namespace

class DeepSeekV2ModelPackage::Impl {
public:
  Impl(DeepSeekV2ModelIdentity identity, DeepSeekV2ResolvedConfig config,
       DeepSeekV2GlobalParameters global,
       std::vector<DeepSeekV2LayerParameters> layers,
       std::shared_ptr<Tokenizer> tokenizer,
       ActivationStorageMode activation_storage,
       std::shared_ptr<const PackedGgufModelPackage> packed_source)
      : identity(std::move(identity)), config(std::move(config)),
        global(std::move(global)), layers(std::move(layers)),
        tokenizer(std::move(tokenizer)), activation_storage(activation_storage),
        packed_source(std::move(packed_source)) {}
  DeepSeekV2ModelIdentity identity;
  DeepSeekV2ResolvedConfig config;
  DeepSeekV2GlobalParameters global;
  std::vector<DeepSeekV2LayerParameters> layers;
  std::shared_ptr<Tokenizer> tokenizer;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
  std::shared_ptr<const PackedGgufModelPackage> packed_source;
};

DeepSeekV2ModelPackage::DeepSeekV2ModelPackage(
    DeepSeekV2ModelIdentity identity, DeepSeekV2ResolvedConfig config,
    DeepSeekV2GlobalParameters global,
    std::vector<DeepSeekV2LayerParameters> layers,
    std::shared_ptr<Tokenizer> tokenizer,
    ActivationStorageMode activation_storage,
    std::shared_ptr<const PackedGgufModelPackage> packed_source)
    : impl_(std::make_unique<Impl>(std::move(identity), std::move(config),
                                   std::move(global), std::move(layers),
                                   std::move(tokenizer), activation_storage,
                                   std::move(packed_source))) {
  if (!valid_activation_storage_mode(activation_storage))
    throw std::invalid_argument("invalid DeepSeek V2 activation storage mode");
  if (!impl_->identity.model_instance.is_valid())
    impl_->identity.model_instance = issue_model_instance_authority();
  if (!impl_->tokenizer || impl_->layers.size() != impl_->config.layer_count)
    throw DeepSeekV2Invalid("invalid immutable DeepSeek V2 package");
}
DeepSeekV2ModelPackage::~DeepSeekV2ModelPackage() = default;
const DeepSeekV2ResolvedConfig &
DeepSeekV2ModelPackage::config() const noexcept {
  return impl_->config;
}
const DeepSeekV2ModelIdentity &
DeepSeekV2ModelPackage::identity() const noexcept {
  return impl_->identity;
}
const DeepSeekV2GlobalParameters &
DeepSeekV2ModelPackage::global() const noexcept {
  return impl_->global;
}
const DeepSeekV2LayerParameters &
DeepSeekV2ModelPackage::layer(std::size_t index) const {
  return impl_->layers.at(index);
}
const Tokenizer &DeepSeekV2ModelPackage::tokenizer() const noexcept {
  return *impl_->tokenizer;
}
std::shared_ptr<Tokenizer>
DeepSeekV2ModelPackage::tokenizer_owner() const noexcept {
  return impl_->tokenizer;
}
const std::shared_ptr<const PackedGgufModelPackage> &
DeepSeekV2ModelPackage::packed_source() const noexcept {
  return impl_->packed_source;
}
ActivationStorageMode
DeepSeekV2ModelPackage::activation_storage() const noexcept {
  return impl_->activation_storage;
}

std::shared_ptr<const DeepSeekV2ModelPackage>
make_deepseek_v2_activation_storage_package(
    const DeepSeekV2ModelPackage &source, ActivationStorageMode mode) {
  if (!valid_activation_storage_mode(mode))
    throw std::invalid_argument("invalid DeepSeek V2 activation storage mode");
  if (source.packed_source() && mode != ActivationStorageMode::Float32)
    throw DeepSeekV2Unsupported(
        "DeepSeek GGUF reduced activation projection is pending");
  auto identity = source.identity();
  identity.model_instance = issue_model_instance_authority();
  return std::shared_ptr<const DeepSeekV2ModelPackage>(
      new DeepSeekV2ModelPackage(std::move(identity), source.config(),
                                 source.global(), source.impl_->layers,
                                 source.impl_->tokenizer, mode,
                                 source.packed_source()));
}

std::shared_ptr<const DeepSeekV2ModelPackage>
load_r10_1a_deepseek_v2_model_package(const std::string &model_directory) {
  try {
    HFModel reader;
    if (!reader.load_config(model_directory) ||
        !reader.load_tensor_metadata(model_directory))
      throw DeepSeekV2Invalid("unable to load DeepSeek V2 package");
    auto config = resolve_config(reader.get_config());
    DeepSeekV2ModelIdentity identity{
        reader.get_config().value("_name_or_path", std::string("deepseek_v2")),
        {reader.loaded_source_identity(), {}}};
    auto tokenizer = std::make_shared<HFTokenizer>(
        model_directory, HFTokenizer::Admission::ExactProduction);
    identity.source_identity.tokenizer = tokenizer->loaded_source_identity();
    for (std::size_t token = 0; token <= config.vocabulary_size; ++token) {
      if (!tokenizer->contains_exact_token(static_cast<int>(token))) {
        config.tokenizer_size = token;
        break;
      }
    }
    if (!config.tokenizer_size ||
        config.tokenizer_size > config.vocabulary_size)
      throw DeepSeekV2Invalid("invalid DeepSeek V2 tokenizer vocabulary");

    std::set<std::string> expected;
    const auto h =
        tensor_dimension(config.hidden_width, "DeepSeek V2 hidden dimension");
    const auto v = tensor_dimension(config.vocabulary_size,
                                    "DeepSeek V2 vocabulary dimension");
    auto embedding =
        parameter(reader, "model.embed_tokens.weight", {v, h}, expected);
    DeepSeekV2GlobalParameters global{
        embedding, parameter(reader, "model.norm.weight", {h}, expected),
        embedding};
    std::vector<DeepSeekV2LayerParameters> layers;
    layers.reserve(config.layer_count);
    for (std::size_t layer = 0; layer < config.layer_count; ++layer)
      layers.push_back(load_layer(reader, layer, config, expected));
    const auto actual = reader.tensor_infos();
    if (actual.size() != expected.size())
      throw DeepSeekV2Invalid("DeepSeek V2 tensor inventory count mismatch");
    for (const auto &tensor : actual)
      if (!expected.contains(tensor.name))
        throw DeepSeekV2Invalid("unexpected DeepSeek V2 tensor: " +
                                tensor.name);
    return std::shared_ptr<const DeepSeekV2ModelPackage>(
        new DeepSeekV2ModelPackage(std::move(identity), std::move(config),
                                   std::move(global), std::move(layers),
                                   std::move(tokenizer)));
  } catch (const ModelInstanceAuthorityExhausted &) {
    throw;
  } catch (const DeepSeekV2Invalid &) {
    throw;
  } catch (const DeepSeekV2Unsupported &) {
    throw;
  } catch (const std::bad_alloc &) {
    throw;
  } catch (const std::exception &) {
    throw DeepSeekV2Invalid("unable to load DeepSeek V2 package");
  }
}

DeepSeekV2ProductionAssets
load_r10_1b_deepseek_v2_production_assets(const std::string &model_directory) {
  auto model = load_r10_1a_deepseek_v2_model_package(model_directory);
  auto tokenizer = model->tokenizer_owner();
  if (!tokenizer || tokenizer->get_vocab_size() <= 0 ||
      static_cast<std::size_t>(tokenizer->get_vocab_size()) >
          model->config().vocabulary_size)
    throw DeepSeekV2Invalid("invalid DeepSeek V2 tokenizer authority");
  return {model, std::move(tokenizer), model->identity().source_identity};
}

} // namespace vulformer
