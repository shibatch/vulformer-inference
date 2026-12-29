#include "execution/architectures/paged_transformer/llama_dense/llama_dense_model_package.hpp"

#include "core/checked/checked.hpp"
#include "execution/architectures/paged_transformer/llama_dense/llama_hf_adapter.hpp"
#include "gguf_model.hpp"
#include "model/gguf/gguf_tokenizer.hpp"
#include "model/gguf/packed_gguf_model_package.hpp"
#include "model/hf/hf_model.hpp"
#include "model/hf/hf_tokenizer.hpp"

#include <filesystem>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

void validate_llama_hf_geometry(const LlamaDenseResolvedConfig &config) {
  if (config.vocabulary_size >
      static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::overflow_error(
        "dense Llama tokenizer vocabulary is not representable");
  const auto int64_max =
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
  const auto kv_width =
      checked::try_multiply(config.kv_head_count, config.head_dimension);
  if (config.hidden_width > int64_max ||
      config.intermediate_width > int64_max ||
      config.vocabulary_size > int64_max || !kv_width ||
      kv_width.value() > int64_max)
    throw std::overflow_error(
        "dense Llama tensor geometry is not representable");
}

[[noreturn]] void rethrow_llama_representation_error(
    const DenseTransformerRepresentationError &error) {
  const auto &tensor = error.tensor();
  switch (error.kind()) {
  case DenseTransformerRepresentationErrorKind::MissingTensor:
    throw std::runtime_error("missing dense Llama tensor: " + tensor);
  case DenseTransformerRepresentationErrorKind::UnsupportedTensor:
    throw std::runtime_error("unsupported dense Llama tensor shape or dtype: " +
                             tensor);
  case DenseTransformerRepresentationErrorKind::TensorShapeOverflow:
    throw std::runtime_error("dense Llama tensor shape overflows: " + tensor);
  case DenseTransformerRepresentationErrorKind::UnreadableTensor:
    throw std::runtime_error("unreadable dense Llama tensor: " + tensor);
  case DenseTransformerRepresentationErrorKind::TensorByteExtentMismatch:
    throw std::runtime_error("dense Llama tensor byte extent mismatch: " +
                             tensor);
  case DenseTransformerRepresentationErrorKind::TensorConversionFailed:
    throw std::runtime_error("dense Llama tensor conversion failed: " + tensor);
  case DenseTransformerRepresentationErrorKind::UnsupportedAttentionGeometry:
    throw std::runtime_error("unsupported dense Llama attention geometry");
  }
  throw std::runtime_error("dense Llama representation loading failed");
}

} // namespace

class LlamaDenseModelPackage::Impl {
public:
  Impl(LlamaDenseModelIdentity identity, LlamaDenseResolvedConfig config,
       std::shared_ptr<const DenseTransformerExecutionModel> execution)
      : identity(std::move(identity)), config(std::move(config)),
        execution(std::move(execution)) {}

  LlamaDenseModelIdentity identity;
  LlamaDenseResolvedConfig config;
  std::shared_ptr<const DenseTransformerExecutionModel> execution;
};

LlamaDenseModelPackage::LlamaDenseModelPackage(
    LlamaDenseModelIdentity identity, LlamaDenseResolvedConfig config,
    TransformerGlobalParameters global,
    std::vector<TransformerLayerParameters> layers,
    std::shared_ptr<const PackedGgufModelPackage> packed_source,
    std::shared_ptr<const void> semantic_owner,
    std::shared_ptr<const TransformerPackedExpertAuthority>
        packed_expert_authority,
    ActivationStorageMode activation_storage) {
  if (!identity.model_instance.is_valid())
    identity.model_instance = issue_model_instance_authority();
  const bool representation_layout =
      packed_source ? config.split_half_rope ==
                          packed_source->model_config().split_half_rope
                    : (config.split_half_rope || semantic_owner);
  if (!representation_layout)
    throw std::runtime_error("unsupported dense Llama identity/configuration");
  auto execution = std::make_shared<const DenseTransformerExecutionModel>(
      identity.model_instance, static_cast<TransformerExecutionConfig>(config),
      std::move(global), std::move(layers), std::move(packed_source),
      std::move(semantic_owner), std::move(packed_expert_authority),
      activation_storage);
  static_cast<TransformerExecutionConfig &>(config) = execution->config();
  impl_ = std::make_unique<Impl>(std::move(identity), std::move(config),
                                 std::move(execution));
}

LlamaDenseModelPackage::~LlamaDenseModelPackage() = default;

const LlamaDenseModelIdentity &
LlamaDenseModelPackage::identity() const noexcept {
  return impl_->identity;
}

const LlamaDenseResolvedConfig &
LlamaDenseModelPackage::config() const noexcept {
  return impl_->config;
}

const TransformerGlobalParameters &
LlamaDenseModelPackage::global() const noexcept {
  return impl_->execution->global();
}

const TransformerLayerParameters &
LlamaDenseModelPackage::layer(std::size_t index) const {
  return impl_->execution->layer(index);
}

bool LlamaDenseModelPackage::has_packed_weights() const noexcept {
  return impl_->execution->has_packed_weights();
}

bool LlamaDenseModelPackage::has_bf16_weights() const noexcept {
  return impl_->execution->has_bf16_weights();
}

const std::shared_ptr<const PackedGgufModelPackage> &
LlamaDenseModelPackage::packed_source() const noexcept {
  return impl_->execution->packed_source();
}

const std::shared_ptr<const void> &
LlamaDenseModelPackage::semantic_owner() const noexcept {
  return impl_->execution->semantic_owner();
}

const std::shared_ptr<const TransformerPackedExpertAuthority> &
LlamaDenseModelPackage::packed_expert_authority() const noexcept {
  return impl_->execution->packed_expert_authority();
}

const std::shared_ptr<const DenseTransformerExecutionModel> &
LlamaDenseModelPackage::execution_model() const noexcept {
  return impl_->execution;
}

std::shared_ptr<const LlamaDenseModelPackage>
load_r4_1_llama_dense_model_package(const std::string &gguf_path) {
  return load_q3_2_llama_dense_production_assets(gguf_path).package;
}

LlamaDenseProductionAssets
load_r4_2_llama_dense_production_assets(const std::string &gguf_path) {
  return load_q3_2_llama_dense_production_assets(gguf_path);
}

LlamaDenseProductionAssets
load_q3_2_llama_dense_production_assets(const std::string &gguf_path) {
  auto packed = load_q1_2_packed_gguf_model_package(gguf_path);
  const auto &source = packed->model_config();
  if (source.architecture != "llama")
    throw std::runtime_error("unsupported dense Llama GGUF architecture");
  if (!source.head_count || source.embedding_length % source.head_count != 0)
    throw std::runtime_error("invalid packed dense Llama head geometry");

  LlamaDenseResolvedConfig config;
  config.vocabulary_size = source.vocabulary_size;
  config.hidden_width = source.embedding_length;
  config.intermediate_width = source.feed_forward_length;
  config.layer_count = source.layer_count;
  config.maximum_sequence_length = source.context_length;
  config.query_head_count = source.head_count;
  config.kv_head_count = source.kv_head_count;
  config.head_dimension = source.head_dimension;
  config.rms_norm_epsilon = source.rms_norm_epsilon;
  config.rope_theta = source.rope_frequency_base;
  config.tied_embeddings = !packed->contains_tensor("output.weight");
  config.rotary_dimension = source.head_dimension;
  config.rope_scaling_factor = source.rope_scaling_factor;
  config.rope_type = source.rope_type;
  config.activation = "silu";
  config.split_half_rope = false;
  config.uses_rope = TransformerLayerSchedule::from_binary_values(
      source.uses_rope, source.layer_count);
  config.rope_inverse_frequencies = source.rope_inverse_frequencies;
  auto representation = load_dense_transformer_packed_representation(packed);
  auto package = std::make_shared<const LlamaDenseModelPackage>(
      LlamaDenseModelIdentity{packed->capability().model_id,
                              packed->capability().source_identity},
      std::move(config), std::move(representation.global),
      std::move(representation.layers), packed,
      std::move(representation.semantic_owner),
      std::move(representation.packed_expert_authority));

  GGUFModel reader;
  reader.load(packed->storage_view(), packed->capability().capability_id);
  auto tokenizer = std::make_shared<GGUFTokenizer>(
      reader, GGUFTokenizer::Admission::ExactProduction);
  const auto vocabulary = tokenizer->get_vocab_size();
  const auto bos = tokenizer->get_bos_id();
  const auto eos = tokenizer->get_eos_id();
  if (source.vocabulary_size >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      vocabulary != static_cast<int>(source.vocabulary_size) || bos < 0 ||
      bos >= vocabulary || eos < 0 || eos >= vocabulary ||
      !tokenizer->is_eos(eos))
    throw std::runtime_error("invalid packed dense Llama tokenizer metadata");
  const auto source_identity = packed->capability().source_identity;
  return {
      std::move(package), std::move(tokenizer),
      {source_identity, source_identity}};
}

LlamaDenseProductionAssets
load_hf_llama_dense_production_assets(const std::string &model_directory) {
  HFModel reader;
  reader.load_config(model_directory);
  auto config = resolve_hf_llama_dense_config(reader.get_config());
  validate_llama_hf_geometry(config);
  auto representation = [&]() -> DenseTransformerLoadedRepresentation {
    try {
      return load_dense_transformer_hf_representation(model_directory, config);
    } catch (const DenseTransformerRepresentationError &error) {
      rethrow_llama_representation_error(error);
    }
  }();
  const auto model_source_identity = representation.model_source_identity;
  auto package = std::make_shared<const LlamaDenseModelPackage>(
      LlamaDenseModelIdentity{
          std::filesystem::path(model_directory).filename().string(),
          model_source_identity},
      std::move(config), std::move(representation.global),
      std::move(representation.layers), std::move(representation.packed_source),
      std::move(representation.semantic_owner),
      std::move(representation.packed_expert_authority));
  auto tokenizer = std::make_shared<HFTokenizer>(
      model_directory, HFTokenizer::Admission::ExactProduction);
  const auto tokenizer_vocabulary = tokenizer->get_vocab_size();
  const auto eos = tokenizer->get_eos_id();
  if (tokenizer_vocabulary <= 0 ||
      static_cast<std::size_t>(tokenizer_vocabulary) !=
          package->config().vocabulary_size ||
      eos < 0 || eos >= tokenizer_vocabulary || !tokenizer->is_eos(eos))
    throw std::runtime_error("invalid dense Llama HF tokenizer metadata");
  const auto tokenizer_source_identity = tokenizer->loaded_source_identity();
  return {std::move(package),
          std::move(tokenizer),
          {model_source_identity, tokenizer_source_identity}};
}

std::shared_ptr<const LlamaDenseModelPackage>
make_llama_dense_activation_storage_package(
    const LlamaDenseModelPackage &source, ActivationStorageMode mode) {
  if (!valid_activation_storage_mode(mode))
    throw std::invalid_argument("invalid dense Llama activation storage mode");
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(source.config().layer_count);
  for (std::size_t layer = 0; layer < source.config().layer_count; ++layer)
    layers.push_back(source.layer(layer));
  auto identity = source.identity();
  identity.model_instance = issue_model_instance_authority();
  return std::make_shared<const LlamaDenseModelPackage>(
      std::move(identity), source.config(), source.global(), std::move(layers),
      source.packed_source(), source.semantic_owner(),
      source.packed_expert_authority(), mode);
}

} // namespace vulformer
