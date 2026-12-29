#include "execution/architectures/deepseek/deepseek_v3_model_package.hpp"

#include "core/checked/checked.hpp"
#include "io/file/file_io.hpp"
#include "model/hf/hf_model.hpp"
#include "model/hf/hf_tokenizer.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string_view>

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

std::int64_t tensor_dimension(std::size_t value, const char *owner) {
  const auto result = checked::try_narrow<std::int64_t>(value);
  if (!result)
    throw DeepSeekV3Invalid(std::string(owner) + " is not representable");
  return result.value();
}

std::size_t nonnegative_size(const nlohmann::json &source, const char *key) {
  const auto found = source.find(key);
  if (found == source.end() ||
      (!found->is_number_integer() && !found->is_number_unsigned()))
    throw DeepSeekV3Invalid(std::string("invalid DeepSeek V3 ") + key);
  try {
    const auto value = found->get<std::int64_t>();
    if (value < 0)
      throw DeepSeekV3Invalid(std::string("invalid DeepSeek V3 ") + key);
    return static_cast<std::size_t>(value);
  } catch (const DeepSeekV3Invalid &) {
    throw;
  } catch (...) {
    throw DeepSeekV3Invalid(std::string("invalid DeepSeek V3 ") + key);
  }
}

std::size_t positive_size(const nlohmann::json &source, const char *key) {
  const auto value = nonnegative_size(source, key);
  if (!value)
    throw DeepSeekV3Invalid(std::string("invalid DeepSeek V3 ") + key);
  return value;
}

double finite_number(const nlohmann::json &source, const char *key) {
  const auto found = source.find(key);
  if (found == source.end() || !found->is_number())
    throw DeepSeekV3Invalid(std::string("invalid DeepSeek V3 ") + key);
  const auto value = found->get<double>();
  if (!std::isfinite(value))
    throw DeepSeekV3Invalid(std::string("invalid DeepSeek V3 ") + key);
  return value;
}

float finite_float(const nlohmann::json &source, const char *key) {
  const auto value = static_cast<float>(finite_number(source, key));
  if (!std::isfinite(value))
    throw DeepSeekV3Invalid(std::string("invalid DeepSeek V3 ") + key);
  return value;
}

bool exact_bool(const nlohmann::json &source, const char *key) {
  const auto found = source.find(key);
  if (found == source.end() || !found->is_boolean())
    throw DeepSeekV3Invalid(std::string("invalid DeepSeek V3 ") + key);
  return found->get<bool>();
}

void require_string(const nlohmann::json &source, const char *key,
                    std::string_view expected) {
  const auto found = source.find(key);
  if (found == source.end() || !found->is_string() ||
      found->get_ref<const std::string &>() != expected)
    throw DeepSeekV3Unsupported(std::string("unsupported DeepSeek V3 ") + key);
}

void require_optional_string(const nlohmann::json &source, const char *key,
                             std::string_view expected) {
  const auto found = source.find(key);
  if (found == source.end())
    return;
  if (!found->is_string() || found->get_ref<const std::string &>() != expected)
    throw DeepSeekV3Unsupported(std::string("unsupported DeepSeek V3 ") + key);
}

std::size_t optional_positive_size(const nlohmann::json &source,
                                   const char *key, std::size_t default_value) {
  if (source.find(key) == source.end())
    return default_value;
  return positive_size(source, key);
}

std::string read_retained_payload(std::ifstream &source, const char *owner) {
  auto payload = file_io::read_binary_to_eof_checked(
      file_io::BorrowedSeekableInput(source));
  if (!payload)
    throw DeepSeekV3Invalid(std::string("unable to read DeepSeek V3 ") + owner);
  return std::move(payload).value();
}

DeepSeekV3ResolvedConfig resolve_config(const nlohmann::json &source) {
  if (!source.is_object())
    throw DeepSeekV3Invalid("invalid DeepSeek V3 configuration root");
  const auto model_type = source.find("model_type");
  if (model_type == source.end() || !model_type->is_string())
    throw DeepSeekV3Invalid("invalid DeepSeek V3 model_type");
  const auto &model_type_value = model_type->get_ref<const std::string &>();
  if (model_type_value != "deepseek_v3" && model_type_value != "deepseek3")
    throw DeepSeekV3Unsupported("unsupported DeepSeek V3 model_type");
  const auto architectures = source.find("architectures");
  if (architectures == source.end() || !architectures->is_array() ||
      architectures->size() != 1 || !(*architectures)[0].is_string() ||
      (*architectures)[0].get_ref<const std::string &>() !=
          "DeepseekV3ForCausalLM")
    throw DeepSeekV3Unsupported("unsupported DeepSeek V3 architecture");
  require_string(source, "dtype", "float32");
  require_string(source, "hidden_act", "silu");
  require_optional_string(source, "scoring_func", "sigmoid");
  require_optional_string(source, "topk_method", "noaux_tc");
  if (exact_bool(source, "attention_bias") ||
      finite_number(source, "attention_dropout") != 0.0 ||
      positive_size(source, "pretraining_tp") != 1)
    throw DeepSeekV3Unsupported(
        "DeepSeek V3 bias, dropout, or tensor parallelism is unsupported");

  DeepSeekV3ResolvedConfig result;
  result.vocabulary_size = positive_size(source, "vocab_size");
  result.hidden_width = positive_size(source, "hidden_size");
  result.layer_count = positive_size(source, "num_hidden_layers");
  result.maximum_sequence_length =
      positive_size(source, "max_position_embeddings");
  result.query_head_count = positive_size(source, "num_attention_heads");
  result.query_key_nonrotary_width = positive_size(source, "qk_nope_head_dim");
  result.query_key_rotary_width = positive_size(source, "qk_rope_head_dim");
  result.value_head_width = positive_size(source, "v_head_dim");
  result.query_low_rank_width = positive_size(source, "q_lora_rank");
  result.kv_low_rank_width = positive_size(source, "kv_lora_rank");
  result.dense_intermediate_width = positive_size(source, "intermediate_size");
  result.first_moe_layer = nonnegative_size(source, "first_k_dense_replace");
  result.routed_expert_count = positive_size(source, "n_routed_experts");
  result.selected_expert_count = positive_size(source, "num_experts_per_tok");
  result.expert_group_count = positive_size(source, "n_group");
  result.selected_group_count = positive_size(source, "topk_group");
  result.routed_expert_intermediate_width =
      positive_size(source, "moe_intermediate_size");
  result.shared_expert_count = positive_size(source, "n_shared_experts");
  result.shared_expert_intermediate_width = checked_multiply(
      result.shared_expert_count, result.routed_expert_intermediate_width,
      "DeepSeek V3 shared expert width");
  result.router_score_function = DeepSeekV3RouterScoreFunction::Sigmoid;
  result.router_topk_method =
      DeepSeekV3RouterTopkMethod::CorrectionBiasGroupLimited;
  result.moe_layer_frequency =
      optional_positive_size(source, "moe_layer_freq", 1);
  if (result.moe_layer_frequency != 1)
    throw DeepSeekV3Unsupported("unsupported DeepSeek V3 moe_layer_freq");
  result.rms_norm_epsilon = finite_float(source, "rms_norm_eps");
  result.routed_scaling_factor = finite_float(source, "routed_scaling_factor");
  result.normalize_selected_probabilities =
      exact_bool(source, "norm_topk_prob");
  result.tied_embeddings = exact_bool(source, "tie_word_embeddings");
  result.rope_interleave = exact_bool(source, "rope_interleave");
  result.mtp_layer_count = nonnegative_size(source, "num_nextn_predict_layers");

  const auto qk = positive_size(source, "qk_head_dim");
  const auto kv_heads = positive_size(source, "num_key_value_heads");
  const auto rope = source.find("rope_parameters");
  if (rope == source.end() || !rope->is_object())
    throw DeepSeekV3Invalid("invalid DeepSeek V3 rope_parameters");
  require_string(*rope, "rope_type", "default");
  result.rope.theta = finite_float(*rope, "rope_theta");

  const auto group_width =
      result.routed_expert_count / result.expert_group_count;
  const auto admitted_experts =
      checked_multiply(result.selected_group_count, group_width,
                       "DeepSeek V3 admitted route capacity");
  if (!(result.rope.theta > 0.0f) || !(result.rms_norm_epsilon > 0.0f) ||
      !(result.routed_scaling_factor > 0.0f) ||
      result.query_key_rotary_width % 2 ||
      qk != checked_add(result.query_key_nonrotary_width,
                        result.query_key_rotary_width,
                        "DeepSeek V3 query/key width") ||
      kv_heads != result.query_head_count ||
      result.first_moe_layer > result.layer_count ||
      result.selected_expert_count > result.routed_expert_count ||
      result.routed_expert_count % result.expert_group_count ||
      group_width < 2 ||
      result.selected_group_count > result.expert_group_count ||
      result.selected_expert_count > admitted_experts ||
      !result.normalize_selected_probabilities || !result.tied_embeddings ||
      !result.rope_interleave)
    throw DeepSeekV3Unsupported("unsupported DeepSeek V3 semantic subset");
  if (result.mtp_layer_count != 0)
    throw DeepSeekV3Unsupported("DeepSeek V3 MTP is unsupported");

  result.rope.inverse_frequencies.reserve(result.query_key_rotary_width / 2);
  for (std::size_t pair = 0; pair < result.query_key_rotary_width / 2; ++pair) {
    const auto exponent = static_cast<double>(2 * pair) /
                          static_cast<double>(result.query_key_rotary_width);
    result.rope.inverse_frequencies.push_back(static_cast<float>(
        1.0 / std::pow(static_cast<double>(result.rope.theta), exponent)));
  }
  checked_multiply(result.query_head_count, qk,
                   "DeepSeek V3 query projection width");
  checked_multiply(result.query_head_count,
                   checked_add(result.query_key_nonrotary_width,
                               result.value_head_width,
                               "DeepSeek V3 expanded KV head width"),
                   "DeepSeek V3 KV expansion width");
  checked_multiply(result.layer_count, result.maximum_sequence_length,
                   "DeepSeek V3 layer/token extent");
  if (result.vocabulary_size >
      static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw DeepSeekV3Unsupported(
        "DeepSeek V3 vocabulary exceeds tokenizer representation");
  return result;
}

ModelExecutionTensorBinding parameter(HFModel &reader, const std::string &name,
                                      std::vector<std::int64_t> shape,
                                      std::set<std::string> &expected) {
  if (!expected.insert(name).second)
    throw DeepSeekV3Invalid("duplicate DeepSeek V3 tensor role: " + name);
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info))
    throw DeepSeekV3Invalid("missing DeepSeek V3 tensor: " + name);
  std::vector<std::size_t> expected_shape;
  expected_shape.reserve(shape.size());
  for (const auto dimension : shape) {
    if (dimension <= 0)
      throw DeepSeekV3Invalid("invalid DeepSeek V3 tensor dimension: " + name);
    expected_shape.push_back(static_cast<std::size_t>(dimension));
  }
  if (info.dtype != "F32")
    throw DeepSeekV3Unsupported("unsupported DeepSeek V3 tensor dtype: " +
                                name);
  if (info.shape != expected_shape)
    throw DeepSeekV3Invalid("invalid DeepSeek V3 tensor shape: " + name);
  std::vector<std::uint8_t> bytes;
  if (!reader.read_tensor_data(name, bytes))
    throw DeepSeekV3Invalid("unreadable DeepSeek V3 tensor: " + name);
  const auto desc = TensorDesc::f32(std::move(shape));
  if (bytes.size() != desc.byte_size)
    throw DeepSeekV3Invalid("invalid DeepSeek V3 tensor byte extent: " + name);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), bytes.data(), bytes.size());
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size));
}

DeepSeekV3MlpParameters load_mlp(HFModel &reader, const std::string &prefix,
                                 std::size_t hidden, std::size_t intermediate,
                                 std::set<std::string> &expected) {
  const auto h = tensor_dimension(hidden, "DeepSeek V3 hidden dimension");
  const auto i =
      tensor_dimension(intermediate, "DeepSeek V3 intermediate dimension");
  return {parameter(reader, prefix + "gate_proj.weight", {i, h}, expected),
          parameter(reader, prefix + "up_proj.weight", {i, h}, expected),
          parameter(reader, prefix + "down_proj.weight", {h, i}, expected)};
}

DeepSeekV3LayerParameters load_layer(HFModel &reader, std::size_t index,
                                     const DeepSeekV3ResolvedConfig &config,
                                     std::set<std::string> &expected) {
  const auto prefix = "model.layers." + std::to_string(index) + ".";
  const auto attention = prefix + "self_attn.";
  const auto h =
      tensor_dimension(config.hidden_width, "DeepSeek V3 hidden dimension");
  const auto q = tensor_dimension(
      checked_multiply(config.query_head_count,
                       checked_add(config.query_key_nonrotary_width,
                                   config.query_key_rotary_width,
                                   "DeepSeek V3 query/key width"),
                       "DeepSeek V3 query projection dimension"),
      "DeepSeek V3 query projection dimension");
  const auto kva = tensor_dimension(
      checked_add(config.kv_low_rank_width, config.query_key_rotary_width,
                  "DeepSeek V3 compressed projection width"),
      "DeepSeek V3 compressed projection dimension");
  const auto kvb = tensor_dimension(
      checked_multiply(config.query_head_count,
                       checked_add(config.query_key_nonrotary_width,
                                   config.value_head_width,
                                   "DeepSeek V3 expanded KV head width"),
                       "DeepSeek V3 expanded KV projection dimension"),
      "DeepSeek V3 expanded KV projection dimension");
  const auto qr = tensor_dimension(config.query_low_rank_width,
                                   "DeepSeek V3 query rank dimension");
  DeepSeekV3LayerParameters result{
      index < config.first_moe_layer ? DeepSeekV3LayerKind::Dense
                                     : DeepSeekV3LayerKind::Moe,
      parameter(reader, prefix + "input_layernorm.weight", {h}, expected),
      {parameter(reader, attention + "q_a_proj.weight", {qr, h}, expected),
       parameter(reader, attention + "q_a_layernorm.weight", {qr}, expected),
       parameter(reader, attention + "q_b_proj.weight", {q, qr}, expected),
       parameter(reader, attention + "kv_a_proj_with_mqa.weight", {kva, h},
                 expected),
       parameter(reader, attention + "kv_a_layernorm.weight",
                 {tensor_dimension(config.kv_low_rank_width,
                                   "DeepSeek V3 KV-rank dimension")},
                 expected),
       parameter(reader, attention + "kv_b_proj.weight",
                 {kvb, tensor_dimension(config.kv_low_rank_width,
                                        "DeepSeek V3 KV-rank dimension")},
                 expected),
       parameter(reader, attention + "o_proj.weight",
                 {h, tensor_dimension(
                         checked_multiply(
                             config.query_head_count, config.value_head_width,
                             "DeepSeek V3 value projection dimension"),
                         "DeepSeek V3 value projection dimension")},
                 expected)},
      parameter(reader, prefix + "post_attention_layernorm.weight", {h},
                expected),
      std::nullopt,
      std::nullopt};
  if (result.kind == DeepSeekV3LayerKind::Dense) {
    result.dense_mlp.emplace(
        load_mlp(reader, prefix + "mlp.", config.hidden_width,
                 config.dense_intermediate_width, expected));
  } else {
    const auto experts = tensor_dimension(config.routed_expert_count,
                                          "DeepSeek V3 expert dimension");
    DeepSeekV3MoeParameters moe{
        parameter(reader, prefix + "mlp.gate.weight", {experts, h}, expected),
        parameter(reader, prefix + "mlp.gate.e_score_correction_bias",
                  {experts}, expected),
        {},
        load_mlp(reader, prefix + "mlp.shared_experts.", config.hidden_width,
                 config.shared_expert_intermediate_width, expected)};
    moe.routed_experts.reserve(config.routed_expert_count);
    for (std::size_t expert = 0; expert < config.routed_expert_count;
         ++expert) {
      const auto loaded = load_mlp(
          reader, prefix + "mlp.experts." + std::to_string(expert) + ".",
          config.hidden_width, config.routed_expert_intermediate_width,
          expected);
      moe.routed_experts.push_back(
          {loaded.gate_weight, loaded.up_weight, loaded.down_weight});
    }
    result.moe.emplace(std::move(moe));
  }
  return result;
}

} // namespace

class DeepSeekV3ModelPackage::Impl {
public:
  Impl(DeepSeekV3ModelIdentity identity, DeepSeekV3ResolvedConfig config,
       DeepSeekV3GlobalParameters global,
       std::vector<DeepSeekV3LayerParameters> layers,
       std::shared_ptr<HFTokenizer> tokenizer,
       ActivationStorageMode activation_storage)
      : identity(std::move(identity)), config(std::move(config)),
        global(std::move(global)), layers(std::move(layers)),
        tokenizer(std::move(tokenizer)),
        activation_storage(activation_storage) {}
  DeepSeekV3ModelIdentity identity;
  DeepSeekV3ResolvedConfig config;
  DeepSeekV3GlobalParameters global;
  std::vector<DeepSeekV3LayerParameters> layers;
  std::shared_ptr<HFTokenizer> tokenizer;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
};

DeepSeekV3ModelPackage::DeepSeekV3ModelPackage(
    DeepSeekV3ModelIdentity identity, DeepSeekV3ResolvedConfig config,
    DeepSeekV3GlobalParameters global,
    std::vector<DeepSeekV3LayerParameters> layers,
    std::shared_ptr<HFTokenizer> tokenizer,
    ActivationStorageMode activation_storage)
    : impl_(std::make_unique<Impl>(std::move(identity), std::move(config),
                                   std::move(global), std::move(layers),
                                   std::move(tokenizer), activation_storage)) {
  if (!valid_activation_storage_mode(activation_storage))
    throw std::invalid_argument("invalid DeepSeek V3 activation storage mode");
  if (!impl_->identity.model_instance.is_valid())
    impl_->identity.model_instance = issue_model_instance_authority();
  if (!impl_->tokenizer || impl_->layers.size() != impl_->config.layer_count)
    throw DeepSeekV3Invalid("invalid immutable DeepSeek V3 package");
}

DeepSeekV3ModelPackage::~DeepSeekV3ModelPackage() = default;
const DeepSeekV3ResolvedConfig &
DeepSeekV3ModelPackage::config() const noexcept {
  return impl_->config;
}
const DeepSeekV3ModelIdentity &
DeepSeekV3ModelPackage::identity() const noexcept {
  return impl_->identity;
}
const DeepSeekV3GlobalParameters &
DeepSeekV3ModelPackage::global() const noexcept {
  return impl_->global;
}
const DeepSeekV3LayerParameters &
DeepSeekV3ModelPackage::layer(std::size_t index) const {
  return impl_->layers.at(index);
}
const HFTokenizer &DeepSeekV3ModelPackage::tokenizer() const noexcept {
  return *impl_->tokenizer;
}
std::shared_ptr<Tokenizer>
DeepSeekV3ModelPackage::tokenizer_owner() const noexcept {
  return impl_->tokenizer;
}
ActivationStorageMode
DeepSeekV3ModelPackage::activation_storage() const noexcept {
  return impl_->activation_storage;
}

std::shared_ptr<const DeepSeekV3ModelPackage>
make_deepseek_v3_activation_storage_package(
    const DeepSeekV3ModelPackage &source, ActivationStorageMode mode) {
  if (!valid_activation_storage_mode(mode))
    throw std::invalid_argument("invalid DeepSeek V3 activation storage mode");
  auto identity = source.identity();
  identity.model_instance = issue_model_instance_authority();
  return std::shared_ptr<const DeepSeekV3ModelPackage>(
      new DeepSeekV3ModelPackage(std::move(identity), source.config(),
                                 source.global(), source.impl_->layers,
                                 source.impl_->tokenizer, mode));
}

std::shared_ptr<const DeepSeekV3ModelPackage>
load_r10_2a_deepseek_v3_model_package(const std::string &model_directory) {
  try {
    const std::filesystem::path root(model_directory);
    std::ifstream config_source(root / "config.json", std::ios::binary);
    auto tensor_source = std::make_shared<std::ifstream>(
        root / "model.safetensors", std::ios::binary);
    std::ifstream tokenizer_source(root / "tokenizer.json", std::ios::binary);
    std::ifstream tokenizer_config_source(root / "tokenizer_config.json",
                                          std::ios::binary);
    std::ifstream generation_source(root / "generation_config.json",
                                    std::ios::binary);
    if (!config_source || !*tensor_source || !tokenizer_source ||
        !tokenizer_config_source)
      throw DeepSeekV3Invalid("unable to open DeepSeek V3 retained source");
    // Open every required source before consuming any of them. Atomic path
    // replacement after this point cannot mix a new tokenizer or tensor file
    // into the retained set used for one immutable package publication.
    auto config_payload = read_retained_payload(config_source, "configuration");
    auto tokenizer_payload =
        read_retained_payload(tokenizer_source, "tokenizer source");
    auto tokenizer_config_payload = read_retained_payload(
        tokenizer_config_source, "tokenizer configuration");
    std::string generation_payload;
    if (generation_source)
      generation_payload =
          read_retained_payload(generation_source, "generation configuration");
    HFModel reader;
    if (!reader.load_config_payload(config_payload) ||
        !reader.load_single_tensor_metadata_stream(std::move(tensor_source)))
      throw DeepSeekV3Invalid("unable to load DeepSeek V3 package");
    auto config = resolve_config(reader.get_config());
    const auto model_id =
        reader.get_config().value("_name_or_path", std::string("deepseek_v3"));
    auto tokenizer = std::make_shared<HFTokenizer>(
        tokenizer_payload, tokenizer_config_payload, generation_payload,
        HFTokenizer::LoadedPayloads{});
    for (std::size_t token = 0; token <= config.vocabulary_size; ++token) {
      if (!tokenizer->contains_exact_token(static_cast<int>(token))) {
        config.tokenizer_size = token;
        break;
      }
    }
    if (!config.tokenizer_size ||
        config.tokenizer_size > config.vocabulary_size)
      throw DeepSeekV3Invalid("invalid DeepSeek V3 tokenizer vocabulary");

    std::set<std::string> expected;
    const auto h =
        tensor_dimension(config.hidden_width, "DeepSeek V3 hidden dimension");
    const auto v = tensor_dimension(config.vocabulary_size,
                                    "DeepSeek V3 vocabulary dimension");
    auto embedding =
        parameter(reader, "model.embed_tokens.weight", {v, h}, expected);
    DeepSeekV3GlobalParameters global{
        embedding, parameter(reader, "model.norm.weight", {h}, expected),
        embedding};
    std::vector<DeepSeekV3LayerParameters> layers;
    layers.reserve(config.layer_count);
    for (std::size_t layer = 0; layer < config.layer_count; ++layer)
      layers.push_back(load_layer(reader, layer, config, expected));
    const auto actual = reader.tensor_infos();
    if (actual.size() != expected.size())
      throw DeepSeekV3Invalid("DeepSeek V3 tensor inventory count mismatch");
    for (const auto &tensor : actual)
      if (!expected.contains(tensor.name))
        throw DeepSeekV3Invalid("unexpected DeepSeek V3 tensor: " +
                                tensor.name);
    // Finalize semantic identity only after every admitted tensor payload was
    // consumed from the retained stream. The header alone is not a model
    // content identity.
    DeepSeekV3ModelIdentity identity{
        model_id,
        {reader.loaded_source_identity(), tokenizer->loaded_source_identity()}};
    return std::shared_ptr<const DeepSeekV3ModelPackage>(
        new DeepSeekV3ModelPackage(std::move(identity), std::move(config),
                                   std::move(global), std::move(layers),
                                   std::move(tokenizer)));
  } catch (const ModelInstanceAuthorityExhausted &) {
    throw;
  } catch (const DeepSeekV3Invalid &) {
    throw;
  } catch (const DeepSeekV3Unsupported &) {
    throw;
  } catch (const std::bad_alloc &) {
    throw;
  } catch (const std::exception &) {
    throw DeepSeekV3Invalid("unable to load DeepSeek V3 package");
  }
}

DeepSeekV3ProductionAssets
load_r10_2b_deepseek_v3_production_assets(const std::string &model_directory) {
  auto model = load_r10_2a_deepseek_v3_model_package(model_directory);
  auto tokenizer = model->tokenizer_owner();
  if (!tokenizer || tokenizer->get_vocab_size() <= 0 ||
      static_cast<std::size_t>(tokenizer->get_vocab_size()) >
          model->config().vocabulary_size)
    throw DeepSeekV3Invalid("invalid DeepSeek V3 tokenizer authority");
  return {model, std::move(tokenizer), model->identity().source_identity};
}

} // namespace vulformer
