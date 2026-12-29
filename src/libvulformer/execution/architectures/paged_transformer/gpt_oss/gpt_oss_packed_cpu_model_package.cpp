#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"
#include "execution/cpu_provider/gguf_weight_parameter_adapter.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_packed_cpu_model_package.hpp"
#include "core/checked/checked.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

constexpr std::string_view kConversionRevision = "a3-bf16-le-f32-v1";

std::size_t checked_multiply(std::size_t a, std::size_t b,
                             const char *diagnostic) {
  const auto result = checked::try_multiply(a, b);
  if (!result)
    throw std::overflow_error(diagnostic);
  return result.value();
}

std::size_t checked_add(std::size_t a, std::size_t b, const char *diagnostic) {
  const auto result = checked::try_add(a, b);
  if (!result)
    throw std::overflow_error(diagnostic);
  return result.value();
}

std::vector<std::int64_t>
signed_shape(const std::vector<std::uint64_t> &shape) {
  std::vector<std::int64_t> result;
  result.reserve(shape.size());
  for (const auto dimension : shape) {
    const auto signed_dimension = checked::try_narrow<std::int64_t>(dimension);
    if (!dimension || !signed_dimension)
      throw std::invalid_argument("A3 BF16 tensor shape is invalid");
    result.push_back(signed_dimension.value());
  }
  return result;
}

std::size_t element_count(const std::vector<std::uint64_t> &shape) {
  std::size_t result = 1;
  for (const auto dimension : shape) {
    if (dimension > std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("A3 BF16 element count overflows");
    result = checked_multiply(result, static_cast<std::size_t>(dimension),
                              "A3 BF16 element count overflows");
  }
  return result;
}

GptOssDerivedFloat32Placement
decode_bf16(const std::shared_ptr<const GptOssMxfp4PackedModelPackage> &package,
            const GptOssSafetensorsTensorDescriptor &source) {
  if (!package ||
      source.classification != GptOssSafetensorsPhysicalClass::Bf16 ||
      source.dtype != "BF16" || source.logical_dtype != "BF16" ||
      source.physical_format != "bf16-le-v1")
    throw std::invalid_argument("A3 retained BF16 descriptor is invalid");
  const auto count = element_count(source.shape);
  const auto expected_bytes =
      checked_multiply(count, std::size_t{2}, "A3 BF16 byte size overflows");
  const auto bytes = package->bytes(source);
  if (bytes.storage_identity() != package->storage_identity() ||
      bytes.bytes().size() != expected_bytes ||
      source.byte_size != expected_bytes)
    throw std::invalid_argument("A3 retained BF16 byte range is invalid");
  const auto desc = TensorDesc::f32(signed_shape(source.shape));
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  auto *output = reinterpret_cast<float *>(storage->host_ptr());
  for (std::size_t index = 0; index < count; ++index) {
    const auto offset =
        checked_multiply(index, std::size_t{2}, "A3 BF16 offset overflows");
    const std::uint32_t bits =
        (static_cast<std::uint32_t>(bytes.bytes()[offset]) |
         (static_cast<std::uint32_t>(bytes.bytes()[offset + 1]) << 8))
        << 16;
    output[index] = std::bit_cast<float>(bits);
  }
  const void *derived_identity = storage.get();
  auto binding = ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), source.name);
  return {source.name,        &source,
          std::move(binding), package->storage_identity(),
          derived_identity,   std::string(kConversionRevision)};
}

GptOssResolvedConfig resolve_config(const nlohmann::json &source,
                                    std::size_t package_layers,
                                    std::size_t package_experts) {
  const auto positive = [&](const char *name) -> std::size_t {
    if (!source.contains(name) || !source.at(name).is_number_integer())
      throw std::invalid_argument(std::string("A3 GPT-OSS config missing ") +
                                  name);
    const auto value = source.at(name).get<std::int64_t>();
    if (value <= 0)
      throw std::invalid_argument(std::string("A3 GPT-OSS config invalid ") +
                                  name);
    return static_cast<std::size_t>(value);
  };
  if (source.value("model_type", "") != "gpt_oss" ||
      source.value("attention_bias", false) != true ||
      source.value("tie_word_embeddings", true) != false)
    throw std::invalid_argument("A3 GPT-OSS configuration is unsupported");
  GptOssResolvedConfig result{};
  result.hidden_width = positive("hidden_size");
  result.layer_count = positive("num_hidden_layers");
  result.query_head_count = positive("num_attention_heads");
  result.kv_head_count = positive("num_key_value_heads");
  result.head_dimension = positive("head_dim");
  result.maximum_sequence_length = positive("max_position_embeddings");
  result.sliding_window = positive("sliding_window");
  result.expert_count = positive("num_local_experts");
  result.experts_per_token = positive("num_experts_per_tok");
  result.intermediate_width = positive("intermediate_size");
  result.vocabulary_size = positive("vocab_size");
  result.rms_norm_epsilon = source.value("rms_norm_eps", 0.0f);
  result.swiglu_limit = source.value("swiglu_limit", 0.0f);
  const auto &rope = source.contains("rope_parameters")
                         ? source.at("rope_parameters")
                         : source.at("rope_scaling");
  result.rope_theta =
      source.value("rope_theta", rope.value("rope_theta", 0.0f));
  result.rope_factor = rope.value("factor", 0.0f);
  result.rope_beta_fast = rope.value("beta_fast", 0.0f);
  result.rope_beta_slow = rope.value("beta_slow", 0.0f);
  result.original_context_length = positive("initial_context_length");
  if (rope.contains("original_max_position_embeddings")) {
    const auto original =
        rope.at("original_max_position_embeddings").get<std::int64_t>();
    if (original <= 0)
      throw std::invalid_argument("A3 GPT-OSS RoPE configuration is invalid");
    result.original_context_length = static_cast<std::size_t>(original);
  }
  result.rope_truncate = rope.value("truncate", false);
  result.attention_bias = true;
  result.tied_embeddings = false;
  if (result.layer_count != package_layers ||
      result.expert_count != package_experts ||
      result.experts_per_token > result.expert_count ||
      result.query_head_count % result.kv_head_count ||
      checked_multiply(result.query_head_count, result.head_dimension,
                       "A3 query width overflows") == 0 ||
      !std::isfinite(result.rms_norm_epsilon) ||
      result.rms_norm_epsilon <= 0.0f || !std::isfinite(result.swiglu_limit) ||
      result.swiglu_limit <= 0.0f || !std::isfinite(result.rope_theta) ||
      result.rope_theta <= 0.0f || !std::isfinite(result.rope_factor) ||
      result.rope_factor < 1.0f || !std::isfinite(result.rope_beta_fast) ||
      !std::isfinite(result.rope_beta_slow) ||
      result.rope_beta_fast <= result.rope_beta_slow)
    throw std::invalid_argument("A3 GPT-OSS geometry is unsupported");
  const auto &kinds = source.at("layer_types");
  if (!kinds.is_array() || kinds.size() != result.layer_count)
    throw std::invalid_argument("A3 GPT-OSS attention sequence is invalid");
  result.layer_kinds.reserve(result.layer_count);
  for (const auto &kind : kinds) {
    if (kind == "sliding_attention")
      result.layer_kinds.push_back(GptOssAttentionKind::Sliding);
    else if (kind == "full_attention")
      result.layer_kinds.push_back(GptOssAttentionKind::Full);
    else
      throw std::invalid_argument("A3 GPT-OSS attention kind is unsupported");
  }
  return result;
}

const GptOssMxfp4ExpertWeightDescriptor &
find_weight(const GptOssMxfp4PackedModelPackage &package, std::size_t layer,
            std::string_view projection) {
  const GptOssMxfp4ExpertWeightDescriptor *result = nullptr;
  for (const auto &candidate : package.expert_weights())
    if (candidate.layer == layer && candidate.projection == projection) {
      if (result)
        throw std::invalid_argument("A3 MXFP4 projection is duplicated");
      result = &candidate;
    }
  if (!result)
    throw std::invalid_argument("A3 MXFP4 projection is missing");
  return *result;
}

ModelExecutionTensorBinding
slice_rows(const ModelExecutionTensorBinding &source, std::size_t row_begin,
           std::size_t row_count, std::size_t row_width) {
  const auto count =
      checked_multiply(row_count, row_width, "A3 tensor slice overflows");
  const auto offset_elements =
      checked_multiply(row_begin, row_width, "A3 tensor slice overflows");
  if (offset_elements > source.tensor().desc().element_count ||
      count > source.tensor().desc().element_count - offset_elements)
    throw std::invalid_argument("A3 tensor slice is out of range");
  const auto desc = TensorDesc::f32({static_cast<std::int64_t>(row_count),
                                     static_cast<std::int64_t>(row_width)});
  const auto offset =
      checked_add(source.tensor().offset_bytes(),
                  checked_multiply(offset_elements, sizeof(float),
                                   "A3 tensor slice offset overflows"),
                  "A3 tensor slice offset overflows");
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, source.tensor().storage(), offset, desc.byte_size),
      std::string(source.source_name()));
}

ModelExecutionTensorBinding
slice_vector(const ModelExecutionTensorBinding &source, std::size_t begin,
             std::size_t count) {
  if (begin > source.tensor().desc().element_count ||
      count > source.tensor().desc().element_count - begin)
    throw std::invalid_argument("A3 vector slice is out of range");
  const auto desc = TensorDesc::f32({static_cast<std::int64_t>(count)});
  const auto offset = checked_add(
      source.tensor().offset_bytes(),
      checked_multiply(begin, sizeof(float), "A3 vector offset overflows"),
      "A3 vector offset overflows");
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, source.tensor().storage(), offset, desc.byte_size),
      std::string(source.source_name()));
}

// Prepares both expert projections once per layer, retaining their exact
// package/plane identity for either the CPU or Vulkan provider.
std::vector<GptOssPackedCpuExpertLayer> bind_expert_layers(
    const std::shared_ptr<const GptOssMxfp4PackedModelPackage> &package,
    const GptOssResolvedConfig &resolved, bool test_authority) {
  const auto experts = resolved.expert_count;
  std::vector<GptOssPackedCpuExpertLayer> result(resolved.layer_count);
  for (std::size_t layer = 0; layer < resolved.layer_count; ++layer) {
    const auto &mlp1 = find_weight(*package, layer, "mlp1_weight");
    const auto &mlp2 = find_weight(*package, layer, "mlp2_weight");
    if (mlp1.physical.logical_k != resolved.hidden_width ||
        mlp1.output_dimension !=
            checked_multiply(2, resolved.intermediate_width,
                             "GPT-OSS gate/up width overflows") ||
        mlp2.physical.logical_k != resolved.intermediate_width ||
        mlp2.output_dimension != resolved.hidden_width ||
        mlp1.expert_count != experts || mlp2.expert_count != experts)
      throw std::invalid_argument("GPT-OSS packed expert geometry is invalid");
    auto &out = result[layer];
    out.mlp1.reserve(experts);
    out.mlp2.reserve(experts);
    for (std::size_t expert = 0; expert < experts; ++expert) {
      const auto bind = [&](const GptOssMxfp4ExpertWeightDescriptor &weight) {
        return bind_mxfp4_weight(
            test_authority
                ? make_q2_3_mxfp4_weight_binding_request_for_test(
                      package, weight, expert)
                : make_mxfp4_weight_binding_request(package, weight,
                                                        expert));
      };
      out.mlp1.push_back(bind(mlp1));
      out.mlp2.push_back(bind(mlp2));
    }
  }
  return result;
}

std::shared_ptr<const GptOssModelPackage>
make_model(std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
           const nlohmann::json &config, GptOssModelIdentity identity,
           bool test_authority) {
  if (!package)
    throw std::invalid_argument("A3 packed package is null");
  const auto &cap = package->capability();
  if (package->expert_weights().empty())
    throw std::invalid_argument("A3 packed expert inventory is empty");
  std::size_t layers = 0;
  std::size_t experts = package->expert_weights().front().expert_count;
  for (const auto &weight : package->expert_weights())
    layers = std::max(layers,
                      checked_add(weight.layer, 1, "A3 layer count overflows"));
  auto resolved = resolve_config(config, layers, experts);
  std::vector<GptOssDerivedFloat32Placement> derived_placements;
  std::map<std::string, std::size_t> derived_indices;
  std::size_t derived_float_count = 0;
  derived_placements.reserve(package->bf16_tensors().size());
  for (const auto *source : package->bf16_tensors()) {
    if (!source || derived_indices.contains(source->name))
      throw std::invalid_argument("A3 BF16 placement identity is duplicated");
    const auto index = derived_placements.size();
    auto placement = decode_bf16(package, *source);
    derived_float_count = checked_add(
        derived_float_count, placement.binding.tensor().desc().element_count,
        "A3 BF16 derived cache size overflows");
    derived_indices.emplace(source->name, index);
    derived_placements.push_back(std::move(placement));
  }
  if (derived_placements.size() != cap.retained_bf16_tensor_count)
    throw std::invalid_argument("A3 BF16 placement inventory is incomplete");
  std::vector<int> logical_to_physical(experts);
  for (std::size_t expert = 0; expert < experts; ++expert)
    logical_to_physical[expert] = static_cast<int>(expert);
  auto packed_layers = bind_expert_layers(package, resolved, test_authority);
  std::map<std::string, TransformerWeightParameter> retained_weights;
  // CPU composition needs the historical F32 cache, but Vulkan must retain
  // the original BF16 matrix, including exact contiguous Q/K/V row slices.
  const auto retain_matrix = [&](const std::string &semantic,
                                 const std::string &source_name,
                                 std::size_t begin, std::size_t n,
                                 std::size_t k) {
    const auto &source = package->tensor(source_name);
    const auto view = package->bytes(source);
    const auto offset = checked_multiply(
        checked_multiply(begin, k, "GPT-OSS BF16 row offset overflows"), 2,
        "GPT-OSS BF16 row offset overflows");
    const auto extent = checked_multiply(
        checked_multiply(n, k, "GPT-OSS BF16 matrix size overflows"), 2,
        "GPT-OSS BF16 matrix size overflows");
    if (offset > view.bytes().size() || extent > view.bytes().size() - offset)
      throw std::invalid_argument("GPT-OSS BF16 matrix slice is invalid");
    retained_weights.emplace(
        semantic, TransformerWeightParameter(TransformerBf16WeightBinding(
                      view.owner(), view.bytes().data() + offset, extent,
                      source_name, n, k)));
  };
  retain_matrix("token_embd.weight", "embedding.weight", 0,
                resolved.vocabulary_size, resolved.hidden_width);
  retain_matrix("output.weight", "unembedding.weight", 0,
                resolved.vocabulary_size, resolved.hidden_width);
  const auto &placement =
      [&](const std::string &name) -> const ModelExecutionTensorBinding & {
    const auto found = derived_indices.find(name);
    if (found == derived_indices.end())
      throw std::invalid_argument("A3 BF16 placement is missing: " + name);
    return derived_placements.at(found->second).binding;
  };
  GptOssGlobalParameters global{placement("embedding.weight"),
                                placement("norm.scale"),
                                placement("unembedding.weight")};
  std::vector<GptOssLayerParameters> model_layers;
  model_layers.reserve(layers);
  const auto q_width =
      checked_multiply(resolved.query_head_count, resolved.head_dimension,
                       "A3 Q width overflows");
  const auto kv_width = checked_multiply(
      resolved.kv_head_count, resolved.head_dimension, "A3 KV width overflows");
  (void)checked_add(q_width,
                    checked_multiply(2, kv_width, "A3 QKV width overflows"),
                    "A3 QKV width overflows");
  for (std::size_t layer = 0; layer < layers; ++layer) {
    const auto prefix = "block." + std::to_string(layer) + ".";
    const auto root = "blk." + std::to_string(layer) + ".";
    retain_matrix(root + "attn_q.weight", prefix + "attn.qkv.weight", 0,
                  q_width, resolved.hidden_width);
    retain_matrix(root + "attn_k.weight", prefix + "attn.qkv.weight", q_width,
                  kv_width, resolved.hidden_width);
    retain_matrix(root + "attn_v.weight", prefix + "attn.qkv.weight",
                  q_width + kv_width, kv_width, resolved.hidden_width);
    retain_matrix(root + "attn_output.weight", prefix + "attn.out.weight", 0,
                  resolved.hidden_width, q_width);
    const auto &qkv_weight = placement(prefix + "attn.qkv.weight");
    const auto &qkv_bias = placement(prefix + "attn.qkv.bias");
    CpuFloat32GptOssAttentionParameters attention{
        slice_rows(qkv_weight, 0, q_width, resolved.hidden_width),
        slice_vector(qkv_bias, 0, q_width),
        slice_rows(qkv_weight, q_width, kv_width, resolved.hidden_width),
        slice_vector(qkv_bias, q_width, kv_width),
        slice_rows(qkv_weight, q_width + kv_width, kv_width,
                   resolved.hidden_width),
        slice_vector(qkv_bias, q_width + kv_width, kv_width),
        placement(prefix + "attn.out.weight"),
        placement(prefix + "attn.out.bias"),
        placement(prefix + "attn.sinks")};
    CpuFloat32RoutedExpertsParameters mlp{placement(prefix + "mlp.gate.weight"),
                                          placement(prefix + "mlp.gate.bias"),
                                          {},
                                          placement(prefix + "mlp.mlp1_bias"),
                                          {},
                                          placement(prefix + "mlp.mlp2_bias")};
    model_layers.push_back({placement(prefix + "attn.norm.scale"),
                            placement(prefix + "mlp.norm.scale"),
                            std::move(attention), std::move(mlp)});
  }
  auto authority = std::make_shared<const GptOssPackedCpuModelAuthority>(
      package, std::move(derived_placements), std::move(derived_indices),
      std::move(packed_layers), std::move(logical_to_physical),
      derived_float_count, !test_authority, std::move(retained_weights));
  return std::make_shared<const GptOssModelPackage>(
      std::move(identity), std::move(resolved), std::move(global),
      std::move(model_layers), std::move(authority));
}

} // namespace

GptOssPackedCpuModelAuthority::GptOssPackedCpuModelAuthority(
    std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
    std::vector<GptOssDerivedFloat32Placement> derived_placements,
    std::map<std::string, std::size_t> derived_indices,
    std::vector<GptOssPackedCpuExpertLayer> layers,
    std::vector<int> logical_to_physical, std::size_t derived_float_count,
    bool official_authority,
    std::map<std::string, TransformerWeightParameter> retained_weights,
    std::weak_ptr<const PackedGgufModelPackage> gguf_source)
    : package_(std::move(package)),
      derived_placements_(std::move(derived_placements)),
      derived_indices_(std::move(derived_indices)), layers_(std::move(layers)),
      logical_to_physical_(std::move(logical_to_physical)),
      derived_float_count_(derived_float_count),
      official_authority_(official_authority),
      retained_weights_(std::move(retained_weights)),
      gguf_source_(std::move(gguf_source)) {
  if (!package_ || derived_placements_.empty() ||
      derived_placements_.size() != derived_indices_.size() ||
      layers_.empty() || logical_to_physical_.empty() || !derived_float_count_)
    throw std::invalid_argument("A3 packed authority is incomplete");
}

const std::shared_ptr<const GptOssMxfp4PackedModelPackage> &
GptOssPackedCpuModelAuthority::package() const noexcept {
  return package_;
}
const std::vector<GptOssDerivedFloat32Placement> &
GptOssPackedCpuModelAuthority::derived_placements() const noexcept {
  return derived_placements_;
}
const GptOssDerivedFloat32Placement &
GptOssPackedCpuModelAuthority::derived_placement(
    const std::string &name) const {
  const auto found = derived_indices_.find(name);
  if (found == derived_indices_.end())
    throw std::invalid_argument("A3 BF16 placement is missing: " + name);
  return derived_placements_.at(found->second);
}
const GptOssPackedCpuExpertLayer &
GptOssPackedCpuModelAuthority::layer(std::size_t index) const {
  return layers_.at(index);
}

TransformerPackedExpertLayerView
GptOssPackedCpuModelAuthority::expert_layer(std::size_t index) const {
  const auto &value = layer(index);
  return {value.mlp1, value.mlp2, {}, {}, true};
}
std::span<const int>
GptOssPackedCpuModelAuthority::logical_to_physical() const noexcept {
  return logical_to_physical_;
}
std::size_t
GptOssPackedCpuModelAuthority::derived_float_count() const noexcept {
  return derived_float_count_;
}
std::size_t GptOssPackedCpuModelAuthority::derived_bytes() const noexcept {
  return derived_float_count_ * sizeof(float);
}
bool GptOssPackedCpuModelAuthority::official_authority() const noexcept {
  return official_authority_;
}

const TransformerWeightParameter *
GptOssPackedCpuModelAuthority::retained_weight(const std::string &name) const {
  const auto found = retained_weights_.find(name);
  return found == retained_weights_.end() ? nullptr : &found->second;
}

std::shared_ptr<const PackedGgufModelPackage>
GptOssPackedCpuModelAuthority::gguf_source() const noexcept {
  return gguf_source_.lock();
}

std::shared_ptr<const GptOssModelPackage> make_gpt_oss_packed_gguf_model(
    std::shared_ptr<const PackedGgufModelPackage> source,
    GptOssModelIdentity identity) {
  if (!source || source->model_config().architecture != "gpt-oss")
    throw PackedGgufModelInvalid("GPT-OSS GGUF model source is invalid");
  const auto &cfg = source->model_config();
  GptOssResolvedConfig resolved{};
  resolved.hidden_width = cfg.embedding_length;
  resolved.layer_count = cfg.layer_count;
  resolved.query_head_count = cfg.head_count;
  resolved.kv_head_count = cfg.kv_head_count;
  resolved.head_dimension = cfg.head_dimension;
  resolved.maximum_sequence_length = cfg.context_length;
  resolved.sliding_window = cfg.sliding_window;
  resolved.rms_norm_epsilon = cfg.rms_norm_epsilon;
  resolved.rope_theta = cfg.rope_frequency_base;
  resolved.rope_factor = cfg.rope_scaling_factor;
  resolved.rope_beta_fast = cfg.rope_beta_fast;
  resolved.rope_beta_slow = cfg.rope_beta_slow;
  resolved.original_context_length = cfg.rope_original_context_length;
  // GGUF YaRN's correction dimensions are rounded; OpenAI's source config
  // instead explicitly retains its unrounded correction ramp.
  resolved.rope_truncate = true;
  resolved.attention_bias = true;
  resolved.expert_count = cfg.expert_count;
  resolved.experts_per_token = cfg.active_expert_count;
  resolved.intermediate_width = cfg.expert_feed_forward_length;
  resolved.vocabulary_size = cfg.vocabulary_size;
  resolved.tied_embeddings = false;
  // These are GPT-OSS architecture semantics, not geometry/capacity limits.
  resolved.swiglu_limit = 7.0F;
  for (const auto local : cfg.layer_sliding_attention)
    resolved.layer_kinds.push_back(local ? GptOssAttentionKind::Sliding
                                         : GptOssAttentionKind::Full);
  auto package = make_gpt_oss_mxfp4_layout_from_gguf(source);
  auto expert_layers = bind_expert_layers(package, resolved, false);
  std::vector<int> logical_to_physical(resolved.expert_count);
  for (std::size_t expert = 0; expert < resolved.expert_count; ++expert) {
    const auto index = checked::try_narrow<int>(expert);
    if (!index)
      throw PackedGgufModelInvalid("GPT-OSS expert index is unrepresentable");
    logical_to_physical[expert] = index.value();
  }
  std::vector<GptOssDerivedFloat32Placement> placements;
  std::map<std::string, std::size_t> indices;
  std::map<std::string, TransformerWeightParameter> retained;
  std::size_t derived_elements = 0;
  // Each original matrix has separate retained-provider and CPU-cache
  // authorities. No CPU cache is uploaded as a substitute for Q8/BF16.
  const auto parameter = [&](const std::string &name, bool matrix = false) {
    const auto &tensor = source->tensor(name);
    auto binding = materialize_gguf_float32_parameter(source, tensor);
    if (matrix)
      retained.emplace(name, make_transformer_packed_gguf_weight_parameter(
                                 source, tensor, tensor.role));
    derived_elements =
        checked_add(derived_elements, binding.tensor().desc().element_count,
                    "GPT-OSS CPU matrix cache size overflows");
    indices.emplace(name, placements.size());
    placements.push_back({name, nullptr, binding,
                          source->bytes(tensor).storage_identity(),
                          binding.tensor().storage().get(),
                          "gguf-retained-or-decoded-f32-v1"});
    return binding;
  };
  GptOssGlobalParameters global{parameter("token_embd.weight", true),
                                parameter("output_norm.weight"),
                                parameter("output.weight", true)};
  std::vector<GptOssLayerParameters> layers;
  layers.reserve(resolved.layer_count);
  for (std::size_t layer = 0; layer < resolved.layer_count; ++layer) {
    const auto root = "blk." + std::to_string(layer) + ".";
    CpuFloat32GptOssAttentionParameters attention{
        parameter(root + "attn_q.weight", true),
        parameter(root + "attn_q.bias"),
        parameter(root + "attn_k.weight", true),
        parameter(root + "attn_k.bias"),
        parameter(root + "attn_v.weight", true),
        parameter(root + "attn_v.bias"),
        parameter(root + "attn_output.weight", true),
        parameter(root + "attn_output.bias"),
        parameter(root + "attn_sinks.weight")};
    const auto gate_bias = parameter(root + "ffn_gate_exps.bias");
    const auto up_bias = parameter(root + "ffn_up_exps.bias");
    const auto width = checked_multiply(2, resolved.intermediate_width,
                                        "GPT-OSS gate/up bias width overflows");
    const auto experts =
        checked::try_narrow<std::int64_t>(resolved.expert_count);
    const auto represented_width = checked::try_narrow<std::int64_t>(width);
    if (!experts || !represented_width)
      throw PackedGgufModelInvalid("GPT-OSS gate/up bias shape overflows");
    const auto desc =
        TensorDesc::f32({experts.value(), represented_width.value()});
    auto bias_storage = TensorStorage::make_host(
        Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
    auto *bias = reinterpret_cast<float *>(bias_storage->host_ptr());
    const auto read = [](const ModelExecutionTensorBinding &value) {
      return reinterpret_cast<const float *>(
          value.tensor().storage()->host_ptr() + value.tensor().offset_bytes());
    };
    for (std::size_t at = 0; at < desc.element_count / 2; ++at) {
      bias[2 * at] = read(gate_bias)[at];
      bias[2 * at + 1] = read(up_bias)[at];
    }
    derived_elements = checked_add(derived_elements, desc.element_count,
                                   "GPT-OSS CPU bias cache size overflows");
    CpuFloat32RoutedExpertsParameters mlp{
        parameter(root + "ffn_gate_inp.weight"),
        parameter(root + "ffn_gate_inp.bias"),
        {},
        ModelExecutionTensorBinding::parameter(
            TensorHandle(desc, std::move(bias_storage))),
        {},
        parameter(root + "ffn_down_exps.bias")};
    layers.push_back({parameter(root + "attn_norm.weight"),
                      parameter(root + "post_attention_norm.weight"),
                      std::move(attention), std::move(mlp)});
  }
  auto authority = std::make_shared<const GptOssPackedCpuModelAuthority>(
      std::move(package), std::move(placements), std::move(indices),
      std::move(expert_layers), std::move(logical_to_physical),
      derived_elements, true, std::move(retained), source);
  return std::make_shared<const GptOssModelPackage>(
      std::move(identity), std::move(resolved), std::move(global),
      std::move(layers), std::move(authority));
}

std::shared_ptr<const GptOssModelPackage> make_a3_gpt_oss_packed_cpu_model(
    std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
    const nlohmann::json &config, GptOssModelIdentity identity) {
  return make_model(std::move(package), config, std::move(identity), false);
}

std::shared_ptr<const GptOssModelPackage>
make_a3_gpt_oss_packed_cpu_model_for_testing(
    std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
    const nlohmann::json &config, GptOssModelIdentity identity) {
  return make_model(std::move(package), config, std::move(identity), true);
}

} // namespace vulformer
