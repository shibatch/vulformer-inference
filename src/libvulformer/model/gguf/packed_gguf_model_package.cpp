#include "core/diagnostic_record.hpp"
#include "model/gguf/packed_gguf_model_package.hpp"
#include "core/checked/checked.hpp"
#include "core/identity/stable_identity.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"

#include "format/gguf/gguf_document.hpp"
#include "io/file/file_io.hpp"
#include "model/rotary/yarn_frequencies.hpp"
#include "model/rotary/power_frequencies.hpp"
#include "representation/four_bit_import/gguf_q4_0_lossless_import.hpp"
#include "representation/four_bit_import/gguf_import_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <type_traits>

namespace vulformer {

namespace {

bool package_representation_supported(std::uint32_t type) noexcept {
  switch (type) {
  case 0:
  case 1:
  case 2:
  case 6:
  case 7:
  case 8:
  case 11:
  case 12:
  case 14:
  case 13:
  case 20:
  case 23:
  case 30:
  case 39:
    return true;
  default:
    return false;
  }
}

bool lossless_q4_source(std::uint32_t type) noexcept {
  return type == 34 || type == 35 || type == 41 || type == 42;
}

bool common_palette_source(std::uint32_t type) noexcept {
  switch (type) {
  case 10: // Q2_K
  case 16: // IQ2_XXS
  case 17: // IQ2_XS
  case 18: // IQ3_XXS
  case 19: // IQ1_S
  case 21: // IQ3_S
  case 22: // IQ2_S
  case 29: // IQ1_M
  case 40: // NVFP4
    return true;
  default:
    return false;
  }
}

gguf::TensorTypeGeometry package_format(std::uint32_t type,
                                        std::string_view tensor_name) {
  const auto geometry = gguf::Document::tensor_type_geometry(type);
  if (!geometry || !package_representation_supported(type))
    throw PackedGgufRepresentationUnsupported(
        "GGUF tensor representation has no production provider: tensor=" +
        std::string(tensor_name) + " type=" + std::to_string(type) +
        " format=" +
        (geometry ? std::string(geometry->physical_format) : "unknown"));
  return *geometry;
}

constexpr std::size_t kCanonicalSmolLm3NoRopeInterval = 4;
constexpr std::size_t kCanonicalGemma3SlidingWindowPattern = 6;

using RequiredTensor = PackedGgufTensorRequirement;

struct ValidatedRequiredTensor {
  const RequiredTensor *expected = nullptr;
  const gguf::Document::TensorInfo *info = nullptr;
  const gguf::Document *source = nullptr;
  std::size_t byte_size = 0;
  std::size_t source_offset = 0;
};

struct PaletteImportJob {
  std::size_t tensor_index = 0;
  bytes::ImmutableByteView source;
  four_bit_import::GgufSourceFormat format;
  std::size_t rows = 0;
  std::size_t logical_k = 0;
};

std::vector<std::shared_ptr<const four_bit_import::Owner>>
build_palette_import_owners(const std::vector<PaletteImportJob> &jobs,
                            std::size_t tensor_count, std::size_t layer_count,
                            std::span<std::exception_ptr> errors) {
  std::vector<std::shared_ptr<const four_bit_import::Owner>> owners(
      tensor_count);
  if (jobs.empty())
    return owners;
  const auto build_one = [&](std::size_t index) noexcept {
    const auto &job = jobs[index];
    try {
      four_bit_import::PlannedGgufFourBitImport pending(
          job.source, job.format, job.rows, job.logical_k);
      owners[job.tensor_index] = std::make_shared<const four_bit_import::Owner>(
          std::move(pending).build());
    } catch (...) {
      errors[job.tensor_index] = std::current_exception();
    }
  };
  const auto worker_count = std::min(
      {jobs.size(), std::max(std::size_t{1}, layer_count),
       std::max(std::size_t{1}, static_cast<std::size_t>(
                                    std::thread::hardware_concurrency()))});
  if (worker_count == 1) {
    for (std::size_t index = 0; index < jobs.size(); ++index)
      build_one(index);
  } else {
    // Package loading precedes the inference service runtime. Use the same
    // bounded Runnable executor for this temporary, independently owned load
    // group; no package map or descriptor is mutated by its workers.
    CpuAsyncExecutionRuntime runtime({worker_count, 1, jobs.size(), 1, 1, 1});
    CpuExecutionGroupPreparation preparation;
    preparation.identity = {1};
    preparation.joins = {{jobs.size(), std::nullopt}};
    preparation.ready_capacity = jobs.size();
    preparation.runnables.reserve(jobs.size());
    for (std::size_t index = 0; index < jobs.size(); ++index)
      preparation.runnables.push_back(
          {0, index, true, [&, index] { build_one(index); }});
    auto group = CpuExecutionGroup::prepare(std::move(preparation));
    if (runtime.admit(group) != CpuAdmissionStatus::Admitted)
      throw std::logic_error("palette import Runnable admission failed");
    CpuCompletionRecord completed;
    if (runtime.wait_take_completion(completed) !=
            CpuCompletionTakeStatus::Taken ||
        runtime.acknowledge(completed) !=
            CpuCompletionAckStatus::Acknowledged ||
        runtime.shutdown() != CpuShutdownStatus::Complete)
      throw std::logic_error("palette import Runnable completion failed");
  }
  return owners;
}

std::size_t checked_add(std::size_t a, std::size_t b, const char *message) {
  const auto result = checked::try_add(a, b);
  if (!result)
    throw std::invalid_argument(message);
  return result.value();
}

std::size_t checked_multiply(std::size_t a, std::size_t b,
                             const char *message) {
  const auto result = checked::try_multiply(a, b);
  if (!result)
    throw std::invalid_argument(message);
  return result.value();
}

PackedGgufTensorRole role_for(std::string_view name) {
  if (name == "token_embd.weight" || name == "per_layer_token_embd.weight")
    return PackedGgufTensorRole::TokenEmbedding;
  if (name == "output.weight")
    return PackedGgufTensorRole::OutputProjection;
  if (name.find(".ssm_in.weight") != std::string_view::npos ||
      name.find(".ssm_ba.weight") != std::string_view::npos ||
      name.find(".ssm_alpha.weight") != std::string_view::npos ||
      name.find(".ssm_beta.weight") != std::string_view::npos ||
      name.find(".ssm_out.weight") != std::string_view::npos)
    return PackedGgufTensorRole::AttentionProjection;
  if (name.find("attn_") != std::string_view::npos &&
      name.find("norm") == std::string_view::npos)
    return PackedGgufTensorRole::AttentionProjection;
  if (name.find("ffn_") != std::string_view::npos &&
      name.find("norm") == std::string_view::npos)
    return PackedGgufTensorRole::FfnProjection;
  if (name.find("norm") != std::string_view::npos)
    return PackedGgufTensorRole::Normalization;
  return PackedGgufTensorRole::RetainedFloatingOperation;
}

std::size_t positive_size(const gguf::Document &model, const char *key) {
  const auto value = model.get_int(key, -1);
  const auto narrowed = checked::try_narrow<std::size_t>(value);
  if (value <= 0 || !narrowed)
    throw std::invalid_argument(
        std::string("dense Llama GGUF metadata is invalid: ") + key);
  return narrowed.value();
}

// Optional ranks and schedule counts permit zero, while still rejecting
// negative or unrepresentable source declarations before tensor construction.
std::size_t nonnegative_size(const gguf::Document &model,
                             const std::string &key,
                             std::size_t default_value = 0) {
  const auto found = model.get_metadata().find(key);
  if (found == model.get_metadata().end())
    return default_value;
  return std::visit(
      [&](const auto &value) -> std::size_t {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
          const auto narrowed = checked::try_narrow<std::size_t>(value);
          if (narrowed)
            return narrowed.value();
        }
        throw PackedGgufModelInvalid("GGUF nonnegative metadata is invalid: " +
                                     key);
      },
      found->second.value);
}

// Optional numerical policy metadata must not silently treat a present wrong
// type as omission. The Document still owns binary decoding and conversion.
float optional_float(const gguf::Document &model, const std::string &key,
                     float default_value) {
  if (!model.get_metadata().contains(key))
    return default_value;
  if (!model.get_metadata_value<float>(key) &&
      !model.get_metadata_value<double>(key))
    throw PackedGgufModelInvalid("GGUF floating metadata is invalid: " + key);
  const auto value = model.get_float(key);
  if (!std::isfinite(value))
    throw PackedGgufModelInvalid("GGUF floating metadata is invalid: " + key);
  return value;
}

// Resolve only source geometry and physical projection layout. Matrix/range
// validation remains in the common inventory and Document owners.
PackedGgufMlaGeometry resolve_mla_geometry(const gguf::Document &parsed,
                                           const std::string &prefix,
                                           std::size_t layers, std::size_t rope,
                                           std::size_t value_dimension) {
  PackedGgufMlaGeometry mla;
  // Geometry comes from source declarations, never the Lite model name or
  // layer count. Both producer layouts share this semantic MLA authority.
  mla.query_low_rank_width =
      nonnegative_size(parsed, prefix + "attention.q_lora_rank");
  mla.kv_low_rank_width =
      positive_size(parsed, (prefix + "attention.kv_lora_rank").c_str());
  mla.rotary_width =
      nonnegative_size(parsed, prefix + "rope.dimension_count", rope);
  mla.value_head_width = value_dimension;
  if (mla.rotary_width >= rope || mla.rotary_width % 2 != 0)
    throw PackedGgufModelInvalid("GGUF MLA rotary geometry is invalid");
  mla.key_nonrotary_width = rope - mla.rotary_width;
  mla.layer_split_kv_b.reserve(layers);
  for (std::size_t layer = 0; layer < layers; ++layer) {
    const auto tensor_prefix = "blk." + std::to_string(layer) + ".";
    // Old producers emit fused rows. Current producers transpose the key
    // branch and retain a separate value branch; inventory checks both.
    mla.layer_split_kv_b.push_back(static_cast<std::uint8_t>(
        !parsed.get_tensors().contains(tensor_prefix + "attn_kv_b.weight")));
  }
  return mla;
}

// Retain the producer's router/YaRN policy without claiming that an MLA
// numerical adapter is available. Zero weight scale means an identity factor.
void resolve_mla_numerical_policy(const gguf::Document &parsed,
                                  const std::string &prefix,
                                  PackedGgufModelConfigSnapshot &cfg) {
  const auto norm_key = prefix + "expert_weights_norm";
  const auto *norm = parsed.get_metadata_value<bool>(norm_key);
  if (parsed.get_metadata().contains(norm_key) && !norm)
    throw PackedGgufModelInvalid("GGUF boolean metadata is invalid: " +
                                 norm_key);
  cfg.normalize_topk_probabilities = norm && *norm;
  cfg.routed_scaling_factor =
      optional_float(parsed, prefix + "expert_weights_scale", 1.0F);
  // The producer's zero means no extra multiplier, just like omission.
  if (cfg.routed_scaling_factor == 0.0F)
    cfg.routed_scaling_factor = 1.0F;
  const auto gating = checked::try_narrow<std::uint32_t>(
      nonnegative_size(parsed, prefix + "expert_gating_func"));
  if (!gating)
    throw PackedGgufModelInvalid(
        "GGUF expert gating declaration is not representable");
  cfg.expert_gating_function = gating.value();
  const auto *scaling =
      parsed.get_metadata_value<std::string>(prefix + "rope.scaling.type");
  if (parsed.get_metadata().contains(prefix + "rope.scaling.type") && !scaling)
    throw PackedGgufModelInvalid("GGUF MLA RoPE type is invalid");
  cfg.rope_type = scaling ? *scaling : "default";
  cfg.rope_scaling_factor =
      optional_float(parsed, prefix + "rope.scaling.factor", 1.0F);
  cfg.rope_beta_fast =
      optional_float(parsed, prefix + "rope.scaling.yarn_beta_fast", 32.0F);
  cfg.rope_beta_slow =
      optional_float(parsed, prefix + "rope.scaling.yarn_beta_slow", 1.0F);
  cfg.rope_yarn_log_multiplier =
      optional_float(parsed, prefix + "rope.scaling.yarn_log_multiplier", 0.0F);
  cfg.rope_attention_factor =
      optional_float(parsed, prefix + "rope.scaling.attn_factor", 1.0F);
  cfg.rope_original_context_length =
      nonnegative_size(parsed, prefix + "rope.scaling.original_context_length",
                       cfg.context_length);
  if (cfg.rope_scaling_factor < 1.0F || cfg.rope_attention_factor <= 0.0F ||
      !cfg.rope_original_context_length || cfg.rope_beta_slow <= 0.0F ||
      cfg.rope_beta_fast <= cfg.rope_beta_slow)
    throw PackedGgufModelInvalid("GGUF MLA RoPE metadata is invalid");
  // DeepSeek GGUF retains adjacent rotary coordinates: the HF converter
  // does not permute Q/K rows, and GGML declares NORMAL rather than NEOX.
  cfg.split_half_rope = false;
  if (cfg.rope_type == "yarn")
    cfg.rope_inverse_frequencies = resolve_yarn_frequencies_float32(
        {cfg.mla->rotary_width, cfg.rope_frequency_base,
         cfg.rope_scaling_factor, cfg.rope_original_context_length,
         cfg.rope_beta_fast, cfg.rope_beta_slow});
}

std::vector<RequiredTensor> required_inventory(
    std::size_t layers, std::size_t hidden, std::size_t intermediate,
    std::size_t query_width, std::size_t kv_width, std::size_t head_dimension,
    std::size_t vocabulary, bool tied_embeddings, bool qk_norm,
    bool query_key_value_bias, bool output_bias, bool four_norm_gemma,
    bool materialized_rope_factors, std::size_t expert_count = 0,
    std::size_t expert_intermediate = 0, std::size_t shared_intermediate = 0,
    const PackedGgufMlaGeometry *mla = nullptr,
    std::size_t leading_dense_layers = 0, bool shared_gate = true,
    const PackedGgufGatedDeltaGeometry *gated_delta = nullptr) {
  std::vector<RequiredTensor> result;
  result.reserve(layers * (qk_norm ? 15 : 13) + (tied_embeddings ? 2 : 3));
  const auto add = [&](std::string name, std::vector<std::uint64_t> shape,
                       bool floating_only = false) {
    const auto role = role_for(name);
    result.push_back({std::move(name), std::move(shape), role, floating_only});
  };
  add("token_embd.weight", {hidden, vocabulary});
  add("output_norm.weight", {hidden}, true);
  if (materialized_rope_factors)
    add("rope_freqs.weight", {mla ? mla->rotary_width / 2 : head_dimension / 2},
        true);
  if (!tied_embeddings)
    add("output.weight", {hidden, vocabulary});
  for (std::size_t layer = 0; layer < layers; ++layer) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    add(prefix + "attn_norm.weight", {hidden}, true);
    const bool recurrent = gated_delta && gated_delta->recurrent_layers[layer];
    if (qk_norm && !recurrent) {
      add(prefix + "attn_q_norm.weight", {head_dimension}, true);
      add(prefix + "attn_k_norm.weight", {head_dimension}, true);
    }
    if (recurrent) {
      constexpr std::size_t kQueryAndKeyPlanes = 2;
      constexpr std::size_t kBetaAndDecayPlanes = 2;
      const auto &g = *gated_delta;
      const auto keys = checked_multiply(g.key_heads, g.key_dimension,
                                         "GGUF recurrent key width overflows");
      const auto values = checked_multiply(g.value_heads, g.value_dimension,
                                           "GGUF recurrent value width overflows");
      const auto convolution = checked_add(
          checked_multiply(kQueryAndKeyPlanes, keys, "GGUF recurrent Q/K width overflows"),
          values, "GGUF recurrent convolution width overflows");
      if (g.split_input_projection[layer]) {
        add(prefix + "attn_qkv.weight", {hidden, convolution});
        add(prefix + "attn_gate.weight", {hidden, values});
      } else {
        add(prefix + "ssm_in.weight", {hidden, checked_add(convolution, values,
            "GGUF recurrent fused projection width overflows")});
      }
      if (g.split_gate_projection[layer]) {
        add(prefix + "ssm_beta.weight", {hidden, g.value_heads});
        add(prefix + "ssm_alpha.weight", {hidden, g.value_heads});
      } else {
        add(prefix + "ssm_ba.weight", {hidden, checked_multiply(kBetaAndDecayPlanes,
            g.value_heads, "GGUF recurrent gate width overflows")});
      }
      add(prefix + "ssm_conv1d.weight", {g.convolution_kernel, convolution}, true);
      add(prefix + "ssm_dt.bias", {g.value_heads}, true);
      add(prefix + "ssm_a", {g.value_heads}, true);
      add(prefix + "ssm_norm.weight", {g.value_dimension}, true);
      add(prefix + "ssm_out.weight", {values, hidden});
    } else if (mla) {
      // MLA changes projection roles, while the FFN inventory below remains
      // common to direct/shared routed and ordinary dense layer policies.
      if (mla->query_low_rank_width) {
        add(prefix + "attn_q_a.weight", {hidden, mla->query_low_rank_width});
        add(prefix + "attn_q_a_norm.weight", {mla->query_low_rank_width}, true);
        add(prefix + "attn_q_b.weight",
            {mla->query_low_rank_width, query_width});
      } else {
        add(prefix + "attn_q.weight", {hidden, query_width});
      }
      add(prefix + "attn_kv_a_mqa.weight",
          {hidden, checked_add(mla->kv_low_rank_width, mla->rotary_width,
                               "GGUF MLA compressed projection overflows")});
      add(prefix + "attn_kv_a_norm.weight", {mla->kv_low_rank_width}, true);
      // Expansion weights have one plane per query head. Compact MLA may
      // separately declare one KV head for its absorbed latent representation.
      const auto expansion_heads = query_width / head_dimension;
      if (mla->layer_split_kv_b[layer]) {
        add(prefix + "attn_k_b.weight",
            {mla->key_nonrotary_width, mla->kv_low_rank_width,
             expansion_heads});
        add(prefix + "attn_v_b.weight",
            {mla->kv_low_rank_width, mla->value_head_width, expansion_heads});
      } else {
        add(prefix + "attn_kv_b.weight",
            {mla->kv_low_rank_width,
             checked_multiply(expansion_heads,
                              checked_add(mla->key_nonrotary_width,
                                          mla->value_head_width,
                                          "GGUF MLA expansion width overflows"),
                              "GGUF MLA expansion head width overflows")});
      }
      add(prefix + "attn_output.weight",
          {checked_multiply(query_width / head_dimension, mla->value_head_width,
                            "GGUF MLA context width overflows"),
           hidden});
    } else {
      constexpr std::size_t kQueryAndGatePlanes = 2;
      add(prefix + "attn_q.weight", {hidden, gated_delta
          ? checked_multiply(kQueryAndGatePlanes, query_width, "GGUF gated query width overflows")
          : query_width});
      add(prefix + "attn_k.weight", {hidden, kv_width});
      add(prefix + "attn_v.weight", {hidden, kv_width});
      add(prefix + "attn_output.weight", {query_width, hidden});
    }
    if (query_key_value_bias) {
      add(prefix + "attn_q.bias", {query_width}, true);
      add(prefix + "attn_k.bias", {kv_width}, true);
      add(prefix + "attn_v.bias", {kv_width}, true);
    }
    if (output_bias)
      add(prefix + "attn_output.bias", {hidden}, true);
    add(prefix + (gated_delta ? "post_attention_norm.weight" : "ffn_norm.weight"), {hidden}, true);
    // A leading dense schedule and shared gating select roles, not another
    // tensor parser, expert storage owner or allocation mechanism.
    if (expert_count && layer >= leading_dense_layers) {
      add(prefix + "ffn_gate_inp.weight", {hidden, expert_count}, true);
      add(prefix + "ffn_gate_exps.weight",
          {hidden, expert_intermediate, expert_count});
      add(prefix + "ffn_up_exps.weight",
          {hidden, expert_intermediate, expert_count});
      add(prefix + "ffn_down_exps.weight",
          {expert_intermediate, hidden, expert_count});
      if (shared_intermediate) {
        if (shared_gate)
          add(prefix + "ffn_gate_inp_shexp.weight", {hidden}, true);
        add(prefix + "ffn_gate_shexp.weight", {hidden, shared_intermediate});
        add(prefix + "ffn_up_shexp.weight", {hidden, shared_intermediate});
        add(prefix + "ffn_down_shexp.weight", {shared_intermediate, hidden});
      }
    } else {
      add(prefix + "ffn_gate.weight", {hidden, intermediate});
      add(prefix + "ffn_up.weight", {hidden, intermediate});
      add(prefix + "ffn_down.weight", {intermediate, hidden});
    }
    if (four_norm_gemma) {
      add(prefix + "post_attention_norm.weight", {hidden}, true);
      add(prefix + "post_ffw_norm.weight", {hidden}, true);
    }
  }
  return result;
}

std::vector<std::size_t> positive_size_array(const gguf::Document &model,
                                             const std::string &key,
                                             std::size_t expected,
                                             bool allow_zero = false) {
  const auto *values =
      model.get_metadata_value<std::vector<gguf::Document::MetadataValue>>(key);
  if (!values || values->size() != expected)
    throw PackedGgufModelInvalid("Gemma 4 GGUF array metadata is invalid: " +
                                 key);
  std::vector<std::size_t> result;
  result.reserve(values->size());
  for (const auto &value : *values) {
    std::uint64_t resolved = 0;
    if (const auto *v = std::get_if<std::uint32_t>(&value.value))
      resolved = *v;
    else if (const auto *v = std::get_if<std::uint64_t>(&value.value))
      resolved = *v;
    else if (const auto *v = std::get_if<bool>(&value.value)) {
      if (!allow_zero)
        throw PackedGgufModelInvalid(
            "Gemma 4 GGUF array element type is invalid: " + key);
      resolved = static_cast<std::uint64_t>(*v);
    } else if (const auto *v = std::get_if<std::int32_t>(&value.value)) {
      if (*v < 0 || (!allow_zero && *v == 0))
        throw PackedGgufModelInvalid("Gemma 4 GGUF array element is invalid: " +
                                     key);
      resolved = static_cast<std::uint64_t>(*v);
    } else if (const auto *v = std::get_if<std::int64_t>(&value.value)) {
      if (*v < 0 || (!allow_zero && *v == 0))
        throw PackedGgufModelInvalid("Gemma 4 GGUF array element is invalid: " +
                                     key);
      resolved = static_cast<std::uint64_t>(*v);
    } else
      throw PackedGgufModelInvalid(
          "Gemma 4 GGUF array element type is invalid: " + key);
    const auto narrowed = checked::try_narrow<std::size_t>(resolved);
    if ((!allow_zero && !resolved) || !narrowed)
      throw PackedGgufModelInvalid("Gemma 4 GGUF array element is invalid: " +
                                   key);
    result.push_back(narrowed.value());
  }
  return result;
}

// Resolves either the GGUF scalar form or an exact layer-local array into one
// immutable width per layer.
std::vector<std::size_t> positive_size_per_layer(const gguf::Document &model,
                                                 const std::string &key,
                                                 std::size_t layers) {
  if (model.get_metadata_value<std::vector<gguf::Document::MetadataValue>>(key))
    return positive_size_array(model, key, layers);
  return std::vector<std::size_t>(layers, positive_size(model, key.c_str()));
}

std::vector<RequiredTensor> required_gemma4_inventory(
    std::size_t layers, std::size_t hidden,
    std::span<const std::size_t> intermediate, std::size_t heads,
    std::span<const std::size_t> kv_heads,
    std::span<const std::size_t> head_dimensions, std::size_t vocabulary,
    bool materialized_rope_factors, std::size_t expert_count,
    std::size_t expert_intermediate, std::size_t ple_width,
    std::span<const std::uint8_t> inventory_has_kv_projection,
    std::span<const std::uint8_t> inventory_has_value_projection) {
  std::vector<RequiredTensor> result;
  const auto add = [&](std::string name, std::vector<std::uint64_t> shape,
                       bool floating_only = false) {
    const auto role = role_for(name);
    result.push_back({std::move(name), std::move(shape), role, floating_only});
  };
  add("token_embd.weight", {hidden, vocabulary});
  add("output_norm.weight", {hidden}, true);
  if (ple_width) {
    const auto packed_ple =
        checked_multiply(layers, ple_width, "Gemma 4 PLE width overflows");
    add("per_layer_token_embd.weight", {packed_ple, vocabulary});
    add("per_layer_model_proj.weight", {hidden, packed_ple});
    add("per_layer_proj_norm.weight", {ple_width}, true);
  }
  if (materialized_rope_factors)
    add("rope_freqs.weight", {head_dimensions.back() / 2}, true);
  for (std::size_t layer = 0; layer < layers; ++layer) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    const auto q = checked_multiply(heads, head_dimensions[layer],
                                    "Gemma 4 query width overflows");
    const auto kv = checked_multiply(kv_heads[layer], head_dimensions[layer],
                                     "Gemma 4 KV width overflows");
    add(prefix + "attn_norm.weight", {hidden}, true);
    add(prefix + "attn_q_norm.weight", {head_dimensions[layer]}, true);
    add(prefix + "attn_q.weight", {hidden, q});
    // A shared-KV layer may retain optional local source projections even
    // though execution consumes an earlier physical KV owner. Inventory
    // validation retains those known tensors without granting them semantic
    // ownership or allowing an arbitrary extra role.
    if (inventory_has_kv_projection[layer]) {
      add(prefix + "attn_k_norm.weight", {head_dimensions[layer]}, true);
      add(prefix + "attn_k.weight", {hidden, kv});
      if (inventory_has_value_projection[layer])
        add(prefix + "attn_v.weight", {hidden, kv});
    }
    add(prefix + "attn_output.weight", {q, hidden});
    add(prefix + "ffn_norm.weight", {hidden}, true);
    add(prefix + "ffn_gate.weight", {hidden, intermediate[layer]});
    add(prefix + "ffn_up.weight", {hidden, intermediate[layer]});
    add(prefix + "ffn_down.weight", {intermediate[layer], hidden});
    add(prefix + "post_attention_norm.weight", {hidden}, true);
    add(prefix + "post_ffw_norm.weight", {hidden}, true);
    add(prefix + "layer_output_scale.weight", {1}, true);
    if (ple_width) {
      add(prefix + "inp_gate.weight", {hidden, ple_width});
      add(prefix + "proj.weight", {ple_width, hidden});
      add(prefix + "post_norm.weight", {hidden}, true);
    }
    if (expert_count) {
      add(prefix + "ffn_gate_inp.weight", {hidden, expert_count}, true);
      add(prefix + "ffn_gate_inp.scale", {hidden}, true);
      add(prefix + "ffn_gate_up_exps.weight",
          {hidden,
           checked_multiply(expert_intermediate, std::size_t{2},
                            "Gemma 4 expert gate/up width overflows"),
           expert_count});
      add(prefix + "ffn_down_exps.weight",
          {expert_intermediate, hidden, expert_count});
      add(prefix + "ffn_down_exps.scale", {expert_count}, true);
      add(prefix + "pre_ffw_norm_2.weight", {hidden}, true);
      add(prefix + "post_ffw_norm_1.weight", {hidden}, true);
      add(prefix + "post_ffw_norm_2.weight", {hidden}, true);
    }
  }
  return result;
}

bytes::ImmutableByteView mapped_source_view(
    const std::shared_ptr<const file_io::ReadOnlyMappedFile> &mapping) {
  const auto complete = bytes::try_byte_range(
      0, static_cast<std::uint64_t>(mapping->bytes().size()));
  if (!complete)
    throw std::ios_base::failure("packed GGUF source size is invalid");
  auto view = bytes::try_immutable_byte_view(
      std::static_pointer_cast<const void>(mapping), mapping->bytes(),
      complete.value());
  if (!view)
    throw std::logic_error("mapped packed GGUF source view is invalid");
  return std::move(view).value();
}

// GGUF stores GPT-OSS's expert gate and up projections separately. Keep
// those semantic roots distinct until the model-owned layout conversion.
std::vector<RequiredTensor>
required_gpt_oss_inventory(std::size_t layers, std::size_t hidden,
                           std::size_t intermediate, std::size_t query,
                           std::size_t kv, std::size_t heads,
                           std::size_t vocabulary, std::size_t experts) {
  std::vector<RequiredTensor> result;
  const auto add = [&](const std::string &name,
                       std::vector<std::uint64_t> shape,
                       bool floating = false) {
    result.push_back({name, std::move(shape), role_for(name), floating});
  };
  add("token_embd.weight", {hidden, vocabulary});
  add("output.weight", {hidden, vocabulary});
  add("output_norm.weight", {hidden}, true);
  for (std::size_t layer = 0; layer < layers; ++layer) {
    const auto root = "blk." + std::to_string(layer) + ".";
    add(root + "attn_norm.weight", {hidden}, true);
    add(root + "post_attention_norm.weight", {hidden}, true);
    for (const auto &[name, width] :
         {std::pair{"attn_q", query}, {"attn_k", kv}, {"attn_v", kv}}) {
      add(root + name + ".weight", {hidden, width});
      add(root + name + ".bias", {width}, true);
    }
    add(root + "attn_output.weight", {query, hidden});
    add(root + "attn_output.bias", {hidden}, true);
    add(root + "attn_sinks.weight", {heads}, true);
    add(root + "ffn_gate_inp.weight", {hidden, experts}, true);
    add(root + "ffn_gate_inp.bias", {experts}, true);
    for (const auto name : {"ffn_gate_exps", "ffn_up_exps"}) {
      add(root + name + ".weight", {hidden, intermediate, experts});
      add(root + name + ".bias", {intermediate, experts}, true);
    }
    add(root + "ffn_down_exps.weight", {intermediate, hidden, experts});
    add(root + "ffn_down_exps.bias", {hidden, experts}, true);
  }
  return result;
}

} // namespace

const PackedGgufCapabilitySnapshot &
PackedGgufModelPackage::capability() const noexcept {
  return capability_;
}
const PackedGgufModelConfigSnapshot &
PackedGgufModelPackage::model_config() const noexcept {
  return model_config_;
}
const std::vector<PackedGgufTensorDescriptor> &
PackedGgufModelPackage::tensors() const noexcept {
  return tensors_;
}
bool PackedGgufModelPackage::contains_tensor(
    const std::string &name) const noexcept {
  return tensor_indices_.contains(name);
}
const PackedGgufTensorDescriptor &
PackedGgufModelPackage::tensor(const std::string &name) const {
  return tensors_.at(tensor_indices_.at(name));
}
bytes::ImmutableByteView
PackedGgufModelPackage::bytes(const PackedGgufTensorDescriptor &tensor) const {
  const auto found = tensor_indices_.find(tensor.name);
  if (found == tensor_indices_.end() || &tensors_[found->second] != &tensor)
    throw std::invalid_argument(
        "packed GGUF tensor descriptor does not belong to package");
  if (const auto imported = imported_tensors_.find(tensor.name);
      imported != imported_tensors_.end())
    return imported->second;
  if (imported_four_bit_tensors_.contains(tensor.name))
    throw PackedGgufRepresentationUnsupported(
        "common four-bit palette has no flat GGUF byte view or production provider");
  const auto range =
      bytes::try_byte_range(tensor.storage_offset, tensor.byte_size);
  if (!range)
    throw std::invalid_argument("packed GGUF tensor range overflows");
  auto view = bytes::try_immutable_byte_view(storage_.owner(), storage_.bytes(),
                                             range.value());
  if (!view)
    throw std::invalid_argument(
        "packed GGUF tensor range exceeds retained storage");
  return view.value();
}
std::shared_ptr<const four_bit_import::Owner>
PackedGgufModelPackage::four_bit_import_owner(
    const PackedGgufTensorDescriptor &tensor) const {
  const auto found = tensor_indices_.find(tensor.name);
  if (found == tensor_indices_.end() || &tensors_[found->second] != &tensor)
    throw std::invalid_argument(
        "packed GGUF tensor descriptor does not belong to package");
  const auto imported = imported_four_bit_tensors_.find(tensor.name);
  return imported == imported_four_bit_tensors_.end() ? nullptr
                                                      : imported->second;
}
bytes::ImmutableByteView PackedGgufModelPackage::four_bit_import_view(
    const PackedGgufTensorDescriptor &tensor) const {
  const auto owner = four_bit_import_owner(tensor);
  if (!owner)
    throw PackedGgufRepresentationUnsupported(
        "tensor has no common four-bit palette representation");
  const auto data = owner->bytes();
  const auto range = bytes::try_byte_range(0, data.size());
  if (!range)
    throw std::length_error("common four-bit palette extent overflows");
  auto view = bytes::try_immutable_byte_view(
      std::shared_ptr<const void>(owner, owner.get()), data, range.value());
  if (!view)
    throw std::logic_error("common four-bit palette owner is invalid");
  return std::move(view).value();
}
const bytes::ImmutableByteView &
PackedGgufModelPackage::storage_view() const noexcept {
  return storage_;
}
const std::shared_ptr<const void> &
PackedGgufModelPackage::storage_owner() const noexcept {
  return storage_.owner();
}
std::span<const std::uint8_t>
PackedGgufModelPackage::storage_bytes() const noexcept {
  return storage_.bytes();
}

void PackedGgufModelPackage::discard_source_resident_pages() const noexcept {
  if (source_mapping_)
    (void)source_mapping_->discard_resident_pages();
}

void PackedGgufModelPackage::bind_declared_tensors(
    std::span<const gguf::Document> sources,
    std::span<const PackedGgufTensorRequirement> required, bool require_exact_inventory) {
  std::set<std::string> observed_formats;
  std::vector<ValidatedRequiredTensor> validated;
  validated.reserve(required.size());
  std::map<std::string_view, const gguf::Document *, std::less<>> tensor_sources;
  for (const auto &source : sources) {
    if (source.get_alignment() > (1U << 20))
      throw PackedGgufModelInvalid("packed GGUF tensor alignment is invalid");
    for (const auto &[name, info] : source.get_tensors())
      if (!tensor_sources.emplace(name, &source).second)
        throw PackedGgufModelInvalid("packed GGUF tensor is duplicated: " + name);
  }
  std::map<const gguf::Document *, std::vector<const gguf::Document::TensorInfo *>> ranges;
  for (const auto &expected : required) {
    const auto found = tensor_sources.find(expected.name);
    if (found == tensor_sources.end())
      throw PackedGgufModelInvalid("packed GGUF tensor is missing: " + expected.name);
    const auto *source = found->second;
    const auto &info = source->get_tensors().at(expected.name);
    if (info.dims != expected.shape || info.n_dims != expected.shape.size())
      throw PackedGgufModelInvalid("dense Llama GGUF tensor shape mismatch: " + expected.name);
    if (expected.floating_only && info.type != 0 && info.type != 1 && info.type != 30)
      throw PackedGgufModelInvalid("packed GGUF parameter format is unsupported: " + expected.name);
    const auto byte_size = checked::try_narrow<std::size_t>(info.byte_size);
    const auto offset = checked::try_narrow<std::size_t>(info.absolute_offset);
    if (!byte_size || !offset)
      throw PackedGgufModelInvalid("packed GGUF tensor range is not addressable: " + expected.name);
    validated.push_back({&expected, &info, source, byte_size.value(), offset.value()});
    ranges[source].push_back(&info);
  }
  if (require_exact_inventory && tensor_sources.size() != required.size())
    throw PackedGgufModelInvalid("Gemma 3 GGUF tensor inventory contains an ambiguous role");
  for (const auto &[source, required_ranges] : ranges)
    if (!source->tensor_ranges_are_disjoint(required_ranges))
      throw PackedGgufModelInvalid("packed GGUF tensor ranges overlap");
  std::vector<PaletteImportJob> palette_jobs;
  palette_jobs.reserve(validated.size());
  std::vector<std::exception_ptr> palette_errors(validated.size());
  for (std::size_t index = 0; index < validated.size(); ++index) {
    const auto &info = *validated[index].info;
    if (!common_palette_source(info.type))
      continue;
    try {
      const auto source_format =
          four_bit_import::find_gguf_four_bit_source_format(info.type);
      if (!source_format)
        throw std::logic_error("palette source lacks registered decoder");
      const auto row_count = checked_multiply(
          static_cast<std::size_t>(info.dims[1]),
          info.dims.size() == 3 ? static_cast<std::size_t>(info.dims[2]) : 1U,
          "palette source row count overflows");
      palette_jobs.push_back({index, validated[index].source->retained_tensor_view(info),
                              *source_format, row_count,
                              static_cast<std::size_t>(info.dims.front())});
    } catch (...) {
      // Preserve the source-order diagnostic after earlier descriptors have
      // been checked, without preventing other independent import jobs.
      palette_errors[index] = std::current_exception();
    }
  }
  auto palette_owners = build_palette_import_owners(
      palette_jobs, validated.size(), model_config_.layer_count,
      palette_errors);
  for (std::size_t index = 0; index < validated.size(); ++index) {
    const auto &validated_tensor = validated[index];
    const auto &expected = *validated_tensor.expected;
    const auto &info = *validated_tensor.info;
    const bool imported_q4 = lossless_q4_source(info.type);
    const bool imported_palette = common_palette_source(info.type);
    const auto palette_source =
        imported_palette
            ? four_bit_import::find_gguf_four_bit_source_format(info.type)
            : std::nullopt;
    if (imported_palette && !palette_source)
      throw std::logic_error("palette source lacks registered decoder");
    auto format =
        imported_palette
            ? gguf::TensorTypeGeometry{palette_source->block_values,
                                       palette_source->block_bytes,
                                       palette_source->physical_format, false}
            : package_format(imported_q4 ? 2U : info.type, expected.name);
    const auto row_values = static_cast<std::size_t>(info.dims.front());
    if (row_values % format.block_values != 0)
      throw std::invalid_argument(
          "packed GGUF tensor block divisibility mismatch: " + expected.name);
    auto blocks_per_row = row_values / format.block_values;
    auto row_bytes =
        checked_multiply(blocks_per_row, format.block_bytes,
                         "packed GGUF tensor row byte size overflows");
    std::size_t resident_bytes = validated_tensor.byte_size;
    if (imported_q4) {
      const auto source_format =
          four_bit_import::find_gguf_four_bit_source_format(info.type);
      if (!source_format)
        throw std::logic_error("lossless Q4 source lacks registered decoder");
      const auto row_count = checked_multiply(
          static_cast<std::size_t>(info.dims[1]),
          info.dims.size() == 3 ? static_cast<std::size_t>(info.dims[2]) : 1U,
          "lossless Q4 source row count overflows");
      four_bit_import::PlannedGgufQ4ZeroImport pending(
          validated_tensor.source->retained_tensor_view(info),
          *source_format, row_count, row_values);
      resident_bytes = pending.plan().resident_bytes;
      auto converted = std::make_shared<const std::vector<std::uint8_t>>(
          std::move(pending).build());
      const auto converted_range =
          bytes::try_byte_range(0, converted->size());
      if (!converted_range)
        throw std::length_error("lossless Q4 resident range overflows");
      auto converted_view = bytes::try_immutable_byte_view(
          std::shared_ptr<const void>(converted, converted->data()),
          std::span<const std::uint8_t>(*converted), converted_range.value());
      if (!converted_view)
        throw std::logic_error("lossless Q4 resident owner is invalid");
      imported_tensors_.emplace(expected.name,
                                          std::move(converted_view).value());
    } else if (imported_palette) {
      if (palette_errors[index])
        std::rethrow_exception(palette_errors[index]);
      auto owner = std::move(palette_owners[index]);
      if (!owner)
        throw std::logic_error("palette import owner is missing");
      resident_bytes = owner->plan().resident_bytes;
      const auto group_width = owner->plan().layout.group_width;
      imported_four_bit_tensors_.emplace(expected.name,
                                                  std::move(owner));
      format = {group_width, group_width / 2, "internal-four-bit-palette-v1",
                false};
      blocks_per_row = row_values / group_width;
      row_bytes = checked_multiply(blocks_per_row, group_width / 2,
                                   "palette source row byte size overflows");
    } else if (validated_tensor.source != &sources.front()) {
      imported_tensors_.emplace(expected.name,
                                 validated_tensor.source->retained_tensor_view(info));
    }
    const auto alignment = static_cast<std::size_t>(validated_tensor.source->get_alignment());
    PackedGgufTensorDescriptor descriptor{
        expected.name,
        std::string(format.physical_format),
        expected.role,
        (format.retained_floating ||
         (expected.floating_only && info.type == 1) || info.type == 30)
            ? PackedGgufTensorClass::RetainedFloating
            : PackedGgufTensorClass::Packed,
        info.dims,
        imported_palette ? std::numeric_limits<std::uint32_t>::max()
                         : imported_q4 ? 2U : info.type,
        format.block_values,
        format.block_bytes,
        blocks_per_row,
        row_bytes,
        validated_tensor.source_offset,
        (imported_q4 || imported_palette) ? 0U
                                          : validated_tensor.source_offset,
        resident_bytes,
        (imported_q4 || imported_palette) ? 1U : alignment,
        info.type,
        validated_tensor.byte_size,
        static_cast<std::size_t>(validated_tensor.source - sources.data())};
    if (!tensor_indices_
             .emplace(descriptor.name, tensors_.size())
             .second)
      throw std::invalid_argument("packed GGUF tensor name is duplicated");
    tensors_.push_back(std::move(descriptor));
    const std::string physical_format(format.physical_format);
    if (tensors_.back().classification ==
        PackedGgufTensorClass::RetainedFloating)
      capability_.retained_floating_formats.insert(physical_format);
    observed_formats.insert(physical_format);
    ++capability_.tensor_count_by_format[physical_format];
    capability_.bytes_by_format[physical_format] = checked_add(
        capability_.bytes_by_format[physical_format],
        resident_bytes, "packed GGUF format byte total overflows");
    capability_.total_payload_bytes = checked_add(
        capability_.total_payload_bytes, resident_bytes,
        "packed GGUF payload byte total overflows");
  }
  capability_.required_physical_formats = observed_formats;
  capability_.tensor_count = tensors_.size();

}

void PackedGgufModelPackage::record_source_identity(
    std::span<const gguf::Document> sources) {
  // Bounded diagnostic association. Source identity does not replace the
  // actual storage owners used to bind executable tensors.
  identity::LoadedSourceIdentityBuilder identity("packed-gguf-structural-source-v1");
  identity.record("capability", capability_.capability_id);
  identity.record("architecture", model_config_.architecture);
  identity.record("model", capability_.model_id);
  identity.record("file-bytes", std::to_string(capability_.source_file_bytes));
  identity.record("data-offset", std::to_string(sources.front().get_data_offset()));
  identity.record("tensor-count", std::to_string(capability_.tensor_count));
  for (std::size_t index = 0; index < sources.size(); ++index) {
    const auto &source = sources[index];
    const auto bytes = source.get_file_view().bytes();
    const auto offset = checked::try_narrow<std::size_t>(source.get_data_offset());
    if (!offset || offset.value() > bytes.size())
      throw std::logic_error("validated GGUF data offset is not representable");
    const auto shard = sources.size() > 1 ? "/" + std::to_string(index) : "";
    identity.record_model_source_component("header" + shard, bytes.first(offset.value()));
    identity.record_bounded_sample("tensor-payload" + shard, bytes.subspan(offset.value()));
  }
  capability_.source_identity = identity.finish();
}

std::shared_ptr<const PackedGgufModelPackage> retain_packed_gguf_tensors(
    std::span<const gguf::Document> sources, PackedGgufModelConfigSnapshot config,
    std::string capability_id, std::span<const PackedGgufTensorRequirement> required) {
  if (sources.empty() || required.empty() || capability_id.empty())
    throw PackedGgufModelInvalid("packed GGUF tensor inventory is empty");
  const auto *architecture = sources.front().get_metadata_value<std::string>("general.architecture");
  if (!architecture || *architecture != config.architecture)
    throw PackedGgufModelInvalid("packed GGUF inventory architecture does not match its source");
  auto package = std::make_shared<PackedGgufModelPackage>();
  package->storage_ = sources.front().get_file_view();
  package->model_config_ = std::move(config);
  package->capability_.capability_id = std::move(capability_id);
  const auto *name = sources.front().get_metadata_value<std::string>("general.name");
  package->capability_.model_id = name ? *name : *architecture;
  for (const auto &source : sources) {
    const auto bytes = source.get_file_view().bytes();
    if (bytes.empty())
      throw PackedGgufModelInvalid("packed GGUF source has no retained mapping");
    package->capability_.source_file_bytes = checked_add(
        package->capability_.source_file_bytes, bytes.size(), "packed GGUF shard bytes overflow");
  }
  package->bind_declared_tensors(sources, required);
  package->record_source_identity(sources);
  return package;
}

std::shared_ptr<const PackedGgufModelPackage>
load_packed_gguf_model_package(const std::filesystem::path &path) {
  auto mapping = std::make_shared<const file_io::ReadOnlyMappedFile>(
      path, "packed GGUF source");
  auto storage = mapped_source_view(mapping);

  gguf::Document parsed;
  parsed.load(storage, "retained-packed-gguf");
  const auto *architecture =
      parsed.get_metadata_value<std::string>("general.architecture");
  if (!architecture ||
      (*architecture != "llama" && *architecture != "qwen2" &&
       *architecture != "qwen3" && *architecture != "smollm3" &&
       *architecture != "gemma2" && *architecture != "gemma3" &&
       *architecture != "gemma4" && *architecture != "gpt-oss" &&
       *architecture != "qwen2moe" && *architecture != "qwen3moe" &&
       *architecture != "deepseek2" && *architecture != "qwen3next" &&
       *architecture != "qwen35"))
    throw std::invalid_argument("GGUF architecture is unsupported");
  if (const auto sink = diagnostic_system_sink.load(std::memory_order_acquire)) {
    // This metadata is numeric, and the validated architecture is above.
    if (const auto file_type = parsed.get_int("general.file_type", -1); file_type >= 0)
      sink("gguf_file_type", std::to_string(file_type));
  }
  const bool qwen3_next = *architecture == "qwen3next";
  const bool qwen35 = *architecture == "qwen35";
  const bool qwen_hybrid = qwen3_next || qwen35;
  const bool qwen3_moe = *architecture == "qwen3moe";
  const bool qwen3 = *architecture == "qwen3" || qwen3_moe;
  const bool qwen2_moe = *architecture == "qwen2moe";
  const bool qwen2 = *architecture == "qwen2" || qwen2_moe;
  const bool smollm3 = *architecture == "smollm3";
  const bool gemma2 = *architecture == "gemma2";
  const bool gemma3 = *architecture == "gemma3";
  const bool gemma4 = *architecture == "gemma4";
  const bool gpt_oss = *architecture == "gpt-oss";
  const bool deepseek2 = *architecture == "deepseek2";
  const std::string prefix = *architecture + ".";
  const bool llama_moe = *architecture == "llama" &&
                         parsed.get_int(prefix + "expert_count", 0) > 0;
  const bool standard_routed = qwen2_moe || qwen3_moe || llama_moe || qwen3_next;
  if (!gemma2 && !gemma3 && !gemma4 && !gpt_oss &&
      parsed.get_int(prefix + "attention.sliding_window", 0) != 0)
    throw std::invalid_argument("GGUF sliding attention is unsupported");
  const auto *scaling =
      parsed.get_metadata_value<std::string>(prefix + "rope.scaling.type");
  if (scaling && *scaling != "none" && *scaling != "linear" &&
      !((gpt_oss || deepseek2) && *scaling == "yarn"))
    throw std::invalid_argument("GGUF RoPE scaling is unsupported");
  const auto declared_layers = positive_size(parsed, (prefix + "block_count").c_str());
  // Qwen3.5 GGUF counts appended NextN/MTP prediction blocks in block_count.
  // Normal autoregressive inference executes only the preceding decoder stack;
  // auxiliary prediction tensors stay source-owned and are never routed as
  // recurrent decoder layers. Metadata, rather than a model name, owns this.
  const auto prediction_layers = qwen35
      ? nonnegative_size(parsed, prefix + "nextn_predict_layers") : 0;
  if (prediction_layers >= declared_layers)
    throw PackedGgufModelInvalid("GGUF prediction layer count leaves no decoder layers");
  const auto layers = declared_layers - prediction_layers;
  const auto context =
      positive_size(parsed, (prefix + "context_length").c_str());
  const auto hidden =
      positive_size(parsed, (prefix + "embedding_length").c_str());
  std::vector<std::size_t> gemma4_intermediate;
  const auto intermediate =
      gemma4 ? (gemma4_intermediate = positive_size_per_layer(
                    parsed, prefix + "feed_forward_length", layers),
                *std::max_element(gemma4_intermediate.begin(),
                                  gemma4_intermediate.end()))
             : positive_size(parsed, (prefix + "feed_forward_length").c_str());
  const auto heads =
      positive_size(parsed, (prefix + "attention.head_count").c_str());
  const auto routed_experts =
      standard_routed || deepseek2
          ? positive_size(parsed, (prefix + "expert_count").c_str())
      : (gemma4 || gpt_oss)
          ? static_cast<std::size_t>(std::max<std::int64_t>(
                parsed.get_int(prefix + "expert_count", 0), 0))
          : 0;
  const auto routed_active_experts =
      routed_experts
          ? positive_size(parsed, (prefix + "expert_used_count").c_str())
          : 0;
  // Qwen2 MoE's older GGUF producers omit the two branch widths or write zero.
  // Resolve their specified defaults once; consumers never infer them again.
  const auto defaulted_width = [&](const std::string &key) {
    return !parsed.get_metadata().contains(key) || parsed.get_int(key, -1) == 0;
  };
  const bool derive_expert_width =
      (qwen2_moe || qwen3_moe) &&
      defaulted_width(prefix + "expert_feed_forward_length");
  const auto routed_expert_intermediate =
      derive_expert_width ? intermediate / routed_active_experts
      : llama_moe         ? intermediate
      : routed_experts
          ? positive_size(parsed,
                          (prefix + "expert_feed_forward_length").c_str())
          : 0;
  const auto shared_expert_count =
      deepseek2 ? nonnegative_size(parsed, prefix + "expert_shared_count") : 0;
  const auto leading_dense_layers =
      deepseek2 ? nonnegative_size(parsed, prefix + "leading_dense_block_count")
                : 0;
  if (leading_dense_layers > layers)
    throw PackedGgufModelInvalid(
        "GGUF leading dense layer count exceeds layer count");
  const auto shared_expert_intermediate =
      qwen2_moe || qwen3_next
          ? (defaulted_width(prefix + "expert_shared_feed_forward_length")
                 ? intermediate
                 : positive_size(
                       parsed,
                       (prefix + "expert_shared_feed_forward_length").c_str()))
      : deepseek2
          ? checked_multiply(shared_expert_count, routed_expert_intermediate,
                             "GGUF shared expert width overflows")
          : 0;
  if (standard_routed && !routed_expert_intermediate)
    throw PackedGgufModelInvalid("routed GGUF derived expert width is zero");
  if (routed_active_experts > routed_experts)
    throw PackedGgufModelInvalid(
        deepseek2 ? "DeepSeek GGUF active expert count exceeds expert count"
        : standard_routed
            ? "routed GGUF active expert count exceeds expert count"
        : gpt_oss ? "GPT-OSS GGUF active expert count exceeds expert count"
                  : "Gemma 4 GGUF active expert count exceeds expert count");
  std::vector<std::size_t> gemma4_kv_heads;
  std::vector<std::size_t> gemma4_heads;
  std::vector<std::uint8_t> gemma4_sliding;
  std::vector<std::uint8_t> gemma4_value_from_key;
  std::vector<std::uint8_t> gemma4_inventory_has_kv;
  std::vector<std::uint8_t> gemma4_inventory_has_value;
  const auto gemma4_ple_value =
      gemma4 ? parsed.get_int(prefix + "embedding_length_per_layer_input", 0)
             : 0;
  const auto gemma4_ple_width_value =
      checked::try_narrow<std::size_t>(gemma4_ple_value);
  if (!gemma4_ple_width_value)
    throw PackedGgufModelInvalid("Gemma 4 PLE width is invalid");
  const auto gemma4_ple_width = gemma4_ple_width_value.value();
  const auto gemma4_shared_value =
      gemma4 ? parsed.get_int(prefix + "attention.shared_kv_layers", 0) : 0;
  const auto gemma4_shared_layers =
      checked::try_narrow<std::size_t>(gemma4_shared_value);
  if (!gemma4_shared_layers || gemma4_shared_layers.value() > layers)
    throw PackedGgufModelInvalid(
        "Gemma 4 GGUF shared KV layer count is invalid");
  const auto kv_heads =
      gemma4 ? (gemma4_kv_heads = positive_size_per_layer(
                    parsed, prefix + "attention.head_count_kv", layers),
                gemma4_kv_heads.front())
      : deepseek2
          ? nonnegative_size(parsed, prefix + "attention.head_count_kv", heads)
          : positive_size(parsed, (prefix + "attention.head_count_kv").c_str());
  if (gemma4) {
    const auto local =
        positive_size(parsed, (prefix + "attention.key_length_swa").c_str());
    const auto global =
        positive_size(parsed, (prefix + "attention.key_length").c_str());
    const auto pattern = positive_size_array(
        parsed, prefix + "attention.sliding_window_pattern", layers, true);
    gemma4_heads.reserve(layers);
    gemma4_sliding.reserve(layers);
    gemma4_value_from_key.reserve(layers);
    gemma4_inventory_has_kv.reserve(layers);
    gemma4_inventory_has_value.reserve(layers);
    const auto shared_begin = layers - gemma4_shared_layers.value();
    for (const auto value : pattern) {
      if (value > 1)
        throw PackedGgufModelInvalid("Gemma 4 GGUF layer schedule is invalid");
      gemma4_sliding.push_back(static_cast<std::uint8_t>(value));
      gemma4_heads.push_back(value ? local : global);
    }
    for (std::size_t layer = 0; layer < layers; ++layer) {
      const bool owns_kv = layer < shared_begin;
      const auto tensor_prefix = "blk." + std::to_string(layer) + ".";
      const bool has_key =
          parsed.get_tensors().contains(tensor_prefix + "attn_k.weight");
      const bool has_key_norm =
          parsed.get_tensors().contains(tensor_prefix + "attn_k_norm.weight");
      const bool has_value =
          parsed.get_tensors().contains(tensor_prefix + "attn_v.weight");
      gemma4_value_from_key.push_back(
          static_cast<std::uint8_t>(owns_kv && !has_value));
      gemma4_inventory_has_kv.push_back(static_cast<std::uint8_t>(
          owns_kv || has_key || has_key_norm || has_value));
      gemma4_inventory_has_value.push_back(
          static_cast<std::uint8_t>(has_value));
    }
  }
  const auto mla_key_length =
      deepseek2 ? nonnegative_size(parsed, prefix + "attention.key_length_mla")
                : 0;
  const auto mla_value_length =
      deepseek2
          ? nonnegative_size(parsed, prefix + "attention.value_length_mla")
          : 0;
  // Absorbed KV metadata is distinct only when both expanded widths are
  // declared, matching the producer's joint MLA geometry authority.
  const bool expanded_mla_widths = mla_key_length && mla_value_length;
  const auto rope =
      expanded_mla_widths ? mla_key_length
      : gemma4            ? gemma4_heads.back()
      : parsed.get_int(prefix + "attention.key_length", -1) > 0
          ? positive_size(parsed, (prefix + "attention.key_length").c_str())
          : (hidden % heads == 0 ? hidden / heads : 0);
  const auto value_dimension =
      expanded_mla_widths ? mla_value_length
      : parsed.get_int(prefix + "attention.value_length", -1) > 0
          ? positive_size(parsed, (prefix + "attention.value_length").c_str())
          : rope;
  const auto resolved_query_width = checked::try_multiply(heads, rope);
  if (rope == 0 || kv_heads == 0 ||
      (!deepseek2 && (rope % 2 != 0 || value_dimension != rope)) ||
      !resolved_query_width)
    throw std::invalid_argument(
        "dense Llama GGUF attention geometry is unsupported");
  const auto token_count = parsed.get_array_size("tokenizer.ggml.tokens");
  const auto declared_vocab = parsed.get_int(prefix + "vocab_size", -1);
  const auto vocabulary = declared_vocab > 0
                              ? static_cast<std::size_t>(declared_vocab)
                              : token_count;
  if (!vocabulary || token_count != vocabulary)
    throw std::invalid_argument(
        "dense Llama GGUF tokenizer vocabulary is invalid");
  const auto kv_width =
      checked_multiply(kv_heads, rope, "dense model KV width overflows");
  const auto query_width =
      checked_multiply(heads, rope, "dense model query width overflows");
  const auto mla =
      deepseek2 ? std::optional(resolve_mla_geometry(parsed, prefix, layers,
                                                     rope, value_dimension))
                : std::nullopt;
  const bool tied_embeddings =
      !qwen2_moe &&
      parsed.get_tensors().find("output.weight") == parsed.get_tensors().end();
  const auto has_tensor = [&](std::string_view suffix) {
    return parsed.get_tensors().contains("blk.0." + std::string(suffix));
  };
  const bool query_key_value_bias = qwen2 || has_tensor("attn_q.bias") ||
                                    has_tensor("attn_k.bias") ||
                                    has_tensor("attn_v.bias");
  const bool output_bias = !qwen2 && has_tensor("attn_output.bias");
  const bool materialized_rope_factors =
      parsed.get_tensors().contains("rope_freqs.weight");
  if (materialized_rope_factors && scaling && *scaling != "none")
    throw std::invalid_argument("GGUF contains conflicting RoPE authorities");
  if (smollm3 && (query_key_value_bias || output_bias))
    throw std::invalid_argument(
        "SmolLM3 GGUF contains a forbidden attention-bias tensor role");
  std::optional<PackedGgufGatedDeltaGeometry> gated_delta;
  if (qwen_hybrid) {
    auto &g = gated_delta.emplace();
    // Qwen35 GGUF tiles all V-related payloads across K heads. Retain those
    // packed bytes and resolve their Q/K pairing in the common recurrence.
    g.head_order = qwen35 ? GatedDeltaHeadOrder::TiledAcrossKeys
                         : GatedDeltaHeadOrder::GroupedByKey;
    g.key_heads = positive_size(parsed, (prefix + "ssm.group_count").c_str());
    g.value_heads = positive_size(parsed, (prefix + "ssm.time_step_rank").c_str());
    g.key_dimension = positive_size(parsed, (prefix + "ssm.state_size").c_str());
    g.convolution_kernel = positive_size(parsed, (prefix + "ssm.conv_kernel").c_str());
    const auto inner = positive_size(parsed, (prefix + "ssm.inner_size").c_str());
    if (g.value_heads % g.key_heads || inner % g.value_heads)
      throw PackedGgufModelInvalid("GGUF recurrent head geometry is not divisible");
    g.value_dimension = inner / g.value_heads;
    const auto recurrent_key = prefix + "attention.recurrent_layers";
    if (parsed.get_metadata().contains(recurrent_key)) {
      const auto declared = positive_size_array(parsed, recurrent_key, declared_layers, true);
      for (const auto value : std::span(declared).first(layers)) {
        if (value > 1) throw PackedGgufModelInvalid("GGUF recurrent layer flag is invalid");
        g.recurrent_layers.push_back(static_cast<std::uint8_t>(value));
      }
    } else {
      constexpr std::size_t kDefaultFullAttentionInterval = 4;
      const auto interval = parsed.get_metadata().contains(prefix + "full_attention_interval")
          ? positive_size(parsed, (prefix + "full_attention_interval").c_str())
          : kDefaultFullAttentionInterval;
      for (std::size_t layer = 0; layer < layers; ++layer)
        g.recurrent_layers.push_back((layer + 1) % interval != 0);
    }
    for (std::size_t layer = 0; layer < layers; ++layer) {
      const auto name = "blk." + std::to_string(layer) + ".";
      const bool fused = parsed.get_tensors().contains(name + "ssm_in.weight");
      const bool qkv = parsed.get_tensors().contains(name + "attn_qkv.weight");
      const bool z = parsed.get_tensors().contains(name + "attn_gate.weight");
      if (g.recurrent_layers[layer] && (fused == qkv || qkv != z))
        throw PackedGgufModelInvalid("GGUF recurrent input must declare one complete fused or split projection: " + name);
      g.split_input_projection.push_back(qkv);
      const bool ba = parsed.get_tensors().contains(name + "ssm_ba.weight");
      const bool beta = parsed.get_tensors().contains(name + "ssm_beta.weight");
      const bool alpha = parsed.get_tensors().contains(name + "ssm_alpha.weight");
      if (g.recurrent_layers[layer] && (ba == beta || beta != alpha))
        throw PackedGgufModelInvalid("GGUF recurrent gates must declare one complete fused or split projection: " + name);
      g.split_gate_projection.push_back(beta);
    }
  }
  const auto required =
      gpt_oss ? required_gpt_oss_inventory(
                    layers, hidden, routed_expert_intermediate, query_width,
                    kv_width, heads, vocabulary, routed_experts)
      : gemma4
          ? required_gemma4_inventory(
                layers, hidden, gemma4_intermediate, heads, gemma4_kv_heads,
                gemma4_heads, vocabulary, materialized_rope_factors,
                routed_experts, routed_expert_intermediate, gemma4_ple_width,
                gemma4_inventory_has_kv, gemma4_inventory_has_value)
          : required_inventory(
                layers, hidden, intermediate, query_width, kv_width, rope,
                vocabulary, tied_embeddings, qwen3 || gemma3 || qwen_hybrid,
                query_key_value_bias, output_bias, gemma2 || gemma3,
                materialized_rope_factors,
                standard_routed || deepseek2 ? routed_experts : 0,
                standard_routed || deepseek2 ? routed_expert_intermediate : 0,
                shared_expert_intermediate, mla ? &*mla : nullptr,
                leading_dense_layers, !deepseek2, gated_delta ? &*gated_delta : nullptr);
  if (qwen2) {
    for (std::size_t layer = 0; layer < layers; ++layer) {
      const auto prefix = "blk." + std::to_string(layer) + ".";
      if (parsed.get_tensors().contains(prefix + "attn_q_norm.weight") ||
          parsed.get_tensors().contains(prefix + "attn_k_norm.weight") ||
          parsed.get_tensors().contains(prefix + "attn_output.bias"))
        throw std::invalid_argument(
            "dense Qwen2 GGUF contains a forbidden semantic tensor role");
    }
  }

  auto package = std::make_shared<PackedGgufModelPackage>();
  package->storage_ = storage;
  package->source_mapping_ = std::move(mapping);
  package->capability_.capability_id = qwen35 ? "qwen35-dense-gguf-v1"
                                       : qwen3_next ? "qwen3-next-gguf-v1"
                                       : gpt_oss     ? "gpt-oss-gguf-v1"
                                       : deepseek2 ? "deepseek2-gguf-v1"
                                       : qwen2_moe ? "qwen2-moe-gguf-v1"
                                       : qwen3_moe ? "qwen3-moe-gguf-v1"
                                       : llama_moe ? "llama-moe-gguf-v1"
                                       : qwen3     ? "dense-qwen3-gguf-v1"
                                       : qwen2     ? "dense-qwen2-gguf-v1"
                                       : smollm3   ? "smollm3-gguf-v1"
                                       : gemma2    ? "dense-gemma2-gguf-v1"
                                       : gemma3    ? "dense-gemma3-gguf-v1"
                                       : gemma4 && routed_experts
                                           ? "gemma4-moe-gguf-v1"
                                       : gemma4 ? "dense-gemma4-gguf-v1"
                                                : "dense-llama-gguf-v1";
  if (const auto *name = parsed.get_metadata_value<std::string>("general.name");
      name && !name->empty())
    package->capability_.model_id = *name;
  else
    package->capability_.model_id = *architecture;
  package->capability_.source_file_bytes = storage.bytes().size();
  package->capability_.retained_floating_formats = {"f32-le-v1"};
  std::vector<std::uint8_t> uses_rope(layers, 1);
  if (smollm3)
    for (std::size_t layer = 0; layer < layers; ++layer)
      uses_rope[layer] = static_cast<std::uint8_t>(
          (layer + 1) % kCanonicalSmolLm3NoRopeInterval != 0);
  std::vector<std::uint8_t> gemma3_sliding;
  std::vector<float> gemma3_rope_theta;
  std::size_t gemma3_pattern = kCanonicalGemma3SlidingWindowPattern;
  if (gemma3) {
    const auto declared_pattern = parsed.get_int(
        prefix + "attention.sliding_window_pattern",
        static_cast<std::int64_t>(kCanonicalGemma3SlidingWindowPattern));
    if (declared_pattern <= 0 ||
        static_cast<std::uint64_t>(declared_pattern) > layers)
      throw PackedGgufModelInvalid(
          "Gemma 3 GGUF sliding-window pattern is invalid");
    gemma3_pattern = static_cast<std::size_t>(declared_pattern);
    gemma3_sliding.reserve(layers);
    gemma3_rope_theta.reserve(layers);
    const float full_theta =
        parsed.get_float(prefix + "rope.freq_base", 1000000.0F);
    const float sliding_theta =
        parsed.get_float(prefix + "rope.freq_base_swa", 10000.0F);
    if (!std::isfinite(full_theta) || full_theta <= 0.0F ||
        !std::isfinite(sliding_theta) || sliding_theta <= 0.0F)
      throw PackedGgufModelInvalid("Gemma 3 GGUF RoPE metadata is invalid");
    for (std::size_t layer = 0; layer < layers; ++layer) {
      const bool sliding = (layer + 1) % gemma3_pattern != 0;
      gemma3_sliding.push_back(static_cast<std::uint8_t>(sliding));
      gemma3_rope_theta.push_back(sliding ? sliding_theta : full_theta);
    }
  }
  const float query_pre_attn_scalar =
      gemma3 ? (layers == 62
                    ? static_cast<float>(hidden) / static_cast<float>(heads)
                    : static_cast<float>(rope))
             : 0.0F;
  const auto declared_sliding_window =
      gemma2 || gemma3 || gemma4 || gpt_oss
          ? parsed.get_int(prefix + "attention.sliding_window", 0)
          : 0;
  if (gemma3 && (declared_sliding_window <= 0 ||
                 declared_sliding_window > std::numeric_limits<int>::max()))
    throw PackedGgufModelInvalid(
        "Gemma 3 GGUF sliding window is outside implementation range");
  package->model_config_ = {
      *architecture,
      context,
      hidden,
      intermediate,
      layers,
      heads,
      kv_heads,
      rope,
      vocabulary,
      parsed.get_float(prefix + "attention.layer_norm_rms_epsilon", 1e-5F),
      parsed.get_float(prefix + "rope.freq_base", 10000.0F),
      query_pre_attn_scalar,
      tied_embeddings,
      query_key_value_bias,
      output_bias,
      qwen3,
      std::move(uses_rope),
      gemma2 || gemma3
          ? parsed.get_float(prefix + "attn_logit_softcapping", 0.0F)
          : 0.0F,
      gemma2 || gemma3
          ? parsed.get_float(prefix + "final_logit_softcapping", 0.0F)
          : 0.0F,
      gemma2 || gemma3 || gemma4 || gpt_oss
          ? static_cast<std::size_t>(declared_sliding_window)
          : 0,
  };
  if (standard_routed) {
    auto &cfg = package->model_config_;
    cfg.expert_count = routed_experts;
    cfg.active_expert_count = routed_active_experts;
    cfg.expert_feed_forward_length = routed_expert_intermediate;
    cfg.shared_expert_feed_forward_length = shared_expert_intermediate;
    cfg.shared_expert_gate = qwen2_moe || qwen3_next;
    cfg.normalize_topk_probabilities = !qwen2_moe;
  }
  if (qwen_hybrid) {
    auto &cfg = package->model_config_;
    cfg.gated_delta = std::move(gated_delta);
    cfg.qk_norm = true;
    cfg.split_half_rope = true;
    const auto dimension = positive_size(parsed, (prefix + "rope.dimension_count").c_str());
    if (dimension > rope || dimension % 2)
      throw PackedGgufModelInvalid("GGUF recurrent-family rotary dimension is invalid");
    cfg.layer_rotary_dimension.assign(layers, dimension);
    for (std::size_t layer = 0; layer < layers; ++layer)
      cfg.uses_rope[layer] = !cfg.gated_delta->recurrent_layers[layer];
  }
  if (deepseek2) {
    auto &cfg = package->model_config_;
    cfg.mla = mla;
    cfg.leading_dense_layer_count = leading_dense_layers;
    cfg.expert_count = routed_experts;
    cfg.active_expert_count = routed_active_experts;
    cfg.expert_feed_forward_length = routed_expert_intermediate;
    cfg.shared_expert_count = shared_expert_count;
    cfg.shared_expert_feed_forward_length = shared_expert_intermediate;
    resolve_mla_numerical_policy(parsed, prefix, cfg);
  }
  if (gpt_oss) {
    auto &cfg = package->model_config_;
    cfg.expert_count = routed_experts;
    cfg.active_expert_count = routed_active_experts;
    cfg.expert_feed_forward_length = routed_expert_intermediate;
    cfg.rope_type = scaling ? *scaling : "default";
    cfg.rope_scaling_factor =
        parsed.get_float(prefix + "rope.scaling.factor", 1.0F);
    cfg.rope_beta_fast =
        parsed.get_float(prefix + "rope.scaling.yarn_beta_fast", 32.0F);
    cfg.rope_beta_slow =
        parsed.get_float(prefix + "rope.scaling.yarn_beta_slow", 1.0F);
    cfg.rope_original_context_length = positive_size(
        parsed, (prefix + "rope.scaling.original_context_length").c_str());
    cfg.split_half_rope = true;
    // The GGUF GPT-OSS profile alternates local/full layers, unless it
    // explicitly provides another positive sliding-window period.
    const auto pattern_key = prefix + "attention.sliding_window_pattern";
    const bool array_pattern =
        parsed.get_metadata_value<std::vector<gguf::Document::MetadataValue>>(
            pattern_key) != nullptr;
    const auto period = array_pattern ? std::size_t{2}
                        : parsed.get_metadata().contains(pattern_key)
                            ? positive_size(parsed, pattern_key.c_str())
                            : std::size_t{2};
    if (period <= 0 || !cfg.expert_count || !cfg.active_expert_count ||
        cfg.active_expert_count > cfg.expert_count || !cfg.sliding_window ||
        tied_embeddings || cfg.rope_type != "yarn" ||
        !std::isfinite(cfg.rope_scaling_factor) ||
        cfg.rope_scaling_factor < 1.0F || !std::isfinite(cfg.rope_beta_fast) ||
        !std::isfinite(cfg.rope_beta_slow) || cfg.rope_beta_slow <= 0.0F ||
        cfg.rope_beta_fast <= cfg.rope_beta_slow)
      throw PackedGgufModelInvalid("GPT-OSS GGUF configuration is invalid");
    if (array_pattern) {
      const auto pattern =
          positive_size_array(parsed, pattern_key, layers, true);
      for (const auto local : pattern) {
        if (local > 1)
          throw PackedGgufModelInvalid(
              "GPT-OSS GGUF attention pattern is invalid");
        cfg.layer_sliding_attention.push_back(static_cast<std::uint8_t>(local));
      }
    } else {
      for (std::size_t layer = 0; layer < layers; ++layer)
        cfg.layer_sliding_attention.push_back(
            static_cast<std::uint8_t>((layer + 1) % period != 0));
    }
  }
  if (gemma3) {
    package->model_config_.qk_norm = true;
    package->model_config_.layer_sliding_attention = std::move(gemma3_sliding);
    package->model_config_.layer_rope_theta = std::move(gemma3_rope_theta);
  }
  if (gemma4) {
    package->model_config_.layer_feed_forward_length =
        std::move(gemma4_intermediate);
    package->model_config_.layer_kv_head_count = gemma4_kv_heads;
    package->model_config_.layer_head_dimension = gemma4_heads;
    package->model_config_.layer_sliding_attention = gemma4_sliding;
    package->model_config_.kv_shared_layers = gemma4_shared_layers.value();
    package->model_config_.ple_width = gemma4_ple_width;
    package->model_config_.attention_k_eq_v = true;
    package->model_config_.layer_value_from_key_projection =
        std::move(gemma4_value_from_key);
    package->model_config_.expert_count = routed_experts;
    package->model_config_.active_expert_count = routed_active_experts;
    package->model_config_.expert_feed_forward_length =
        routed_expert_intermediate;
    package->model_config_.final_logit_softcap =
        parsed.get_float(prefix + "final_logit_softcapping", 0.0F);
    package->model_config_.layer_rotary_dimension.reserve(layers);
    package->model_config_.layer_rope_theta.reserve(layers);
    for (std::size_t layer = 0; layer < layers; ++layer) {
      package->model_config_.layer_rotary_dimension.push_back(
          gemma4_sliding[layer]
              ? positive_size(parsed,
                              (prefix + "rope.dimension_count_swa").c_str())
              : positive_size(parsed,
                              (prefix + "rope.dimension_count").c_str()));
      package->model_config_.layer_rope_theta.push_back(parsed.get_float(
          prefix +
              (gemma4_sliding[layer] ? "rope.freq_base_swa" : "rope.freq_base"),
          0.0F));
    }
  }
  if (!(package->model_config_.rms_norm_epsilon > 0.0F) ||
      !(package->model_config_.rope_frequency_base > 0.0F) ||
      (gemma3 && (!(package->model_config_.query_pre_attn_scalar > 0.0F) ||
                  package->model_config_.sliding_window == 0)))
    throw std::invalid_argument(
        "dense Llama GGUF floating metadata is invalid");

  package->bind_declared_tensors(std::span(&parsed, 1), required, gemma3 || gemma4);
  if (scaling && *scaling == "linear") {
    const float factor = parsed.get_float(prefix + "rope.scaling.factor", 0.0F);
    if (!std::isfinite(factor) || factor < 1.0F)
      throw PackedGgufModelInvalid("GGUF linear RoPE factor is invalid");
    package->model_config_.rope_scaling_factor = factor;
    package->model_config_.rope_type = "linear";
    const auto rotary_width =
        deepseek2 ? package->model_config_.mla->rotary_width : rope;
    package->model_config_.rope_inverse_frequencies.resize(rotary_width / 2);
    for (std::size_t pair = 0; pair < rotary_width / 2; ++pair)
      package->model_config_.rope_inverse_frequencies[pair] =
          std::pow(package->model_config_.rope_frequency_base,
                   -static_cast<float>(pair * 2) /
                       static_cast<float>(rotary_width)) /
          factor;
  } else if (materialized_rope_factors) {
    const auto &tensor = package->tensor("rope_freqs.weight");
    const auto bytes = package->bytes(tensor).bytes();
    package->model_config_.rope_type = "llama3";
    const auto rotary_width =
        deepseek2 ? package->model_config_.mla->rotary_width : rope;
    package->model_config_.rope_inverse_frequencies.resize(rotary_width / 2);
    float maximum_factor = 1.0F;
    for (std::size_t pair = 0; pair < rotary_width / 2; ++pair) {
      float factor = 0.0F;
      std::memcpy(&factor, bytes.data() + pair * sizeof(float), sizeof(float));
      if (!std::isfinite(factor) || factor < 1.0F)
        throw PackedGgufModelInvalid(
            "GGUF materialized RoPE factor is invalid");
      maximum_factor = std::max(maximum_factor, factor);
      package->model_config_.rope_inverse_frequencies[pair] =
          std::pow(package->model_config_.rope_frequency_base,
                   -static_cast<float>(pair * 2) /
                       static_cast<float>(rotary_width)) /
          factor;
    }
    package->model_config_.rope_scaling_factor = maximum_factor;
  }
  if (qwen_hybrid) {
    auto &cfg = package->model_config_;
    cfg.rope_inverse_frequencies = resolve_reciprocal_power_frequencies_float32(
        cfg.rope_frequency_base, cfg.layer_rotary_dimension.front(), cfg.rope_scaling_factor);
    cfg.rope_type = "materialized";
  }
  // These GGUF families retain unpermuted Q/K rows; RoPE pairs span half a
  // head rather than adjacent elements.
  if (qwen2 || qwen3 || gemma4)
    package->model_config_.split_half_rope = true;
  if (gemma3) {
    package->model_config_.split_half_rope = true;
    package->model_config_.layer_rope_scaling_factor.reserve(layers);
    for (const auto sliding : package->model_config_.layer_sliding_attention)
      package->model_config_.layer_rope_scaling_factor.push_back(
          sliding ? 1.0F : package->model_config_.rope_scaling_factor);
  }
  if (gemma4) {
    // Materialized rope_freqs factors belong to full-attention layers only.
    // Sliding layers use their own theta without inheriting the full-layer
    // scaling factor retained in the common GGUF configuration.
    package->model_config_.layer_rope_scaling_factor.reserve(layers);
    for (const auto sliding : package->model_config_.layer_sliding_attention)
      package->model_config_.layer_rope_scaling_factor.push_back(
          sliding ? 1.0F : package->model_config_.rope_scaling_factor);
  }
  package->record_source_identity(std::span(&parsed, 1));
  return std::shared_ptr<const PackedGgufModelPackage>(std::move(package));
}

std::shared_ptr<const PackedGgufModelPackage>
with_packed_gguf_execution_capabilities(
    std::shared_ptr<const PackedGgufModelPackage> package,
    bool complete_cpu_packed_execution_available,
    bool complete_vulkan_packed_execution_available) {
  if (!package)
    throw std::invalid_argument("packed GGUF package owner is null");
  auto result = std::make_shared<PackedGgufModelPackage>(*package);
  result->capability_.complete_cpu_packed_execution_available =
      complete_cpu_packed_execution_available;
  result->capability_.complete_vulkan_packed_execution_available =
      complete_vulkan_packed_execution_available;
  return std::shared_ptr<const PackedGgufModelPackage>(std::move(result));
}

} // namespace vulformer
