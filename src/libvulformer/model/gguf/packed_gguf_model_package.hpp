#pragma once

#include "core/bytes/byte_range.hpp"
#include "execution/protocol/gated_delta_head_order.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::four_bit_import {
class Owner;
}
namespace vulformer::file_io {
class ReadOnlyMappedFile;
}
namespace vulformer::gguf {
class Document;
}

namespace vulformer {

class PackedGgufRepresentationUnsupported final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class PackedGgufModelInvalid final : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

enum class PackedGgufTensorRole {
  TokenEmbedding,
  AttentionProjection,
  FfnProjection,
  OutputProjection,
  Normalization,
  RetainedFloatingOperation,
};

enum class PackedGgufTensorClass { Packed, RetainedFloating };

struct PackedGgufTensorRequirement {
  std::string name;
  std::vector<std::uint64_t> shape;
  PackedGgufTensorRole role;
  bool floating_only = false;
};

struct PackedGgufTensorDescriptor {
  std::string name;
  std::string physical_format;
  PackedGgufTensorRole role = PackedGgufTensorRole::RetainedFloatingOperation;
  PackedGgufTensorClass classification =
      PackedGgufTensorClass::RetainedFloating;
  std::vector<std::uint64_t> logical_shape;
  std::uint32_t ggml_type = 0;
  std::size_t block_values = 0;
  std::size_t encoded_block_bytes = 0;
  std::size_t blocks_per_row = 0;
  std::size_t physical_row_bytes = 0;
  std::size_t source_offset = 0; // Original GGUF byte interval.
  std::size_t storage_offset = 0; // Executable owner byte interval.
  std::size_t byte_size = 0;
  std::size_t required_alignment = 0;
  // The serialized type remains visible when a lossless load-time import
  // selects a different executable physical representation.
  std::uint32_t source_ggml_type = 0;
  std::size_t source_byte_size = 0; // Original encoded byte extent.
  std::size_t source_shard = 0;
};

struct PackedGgufCapabilitySnapshot {
  std::string capability_id;
  std::string model_id;
  // Stable structural association only; live package/storage authorities own
  // execution identity and this value never authenticates tensor payloads.
  std::string source_identity;
  std::size_t source_file_bytes = 0;
  std::size_t tensor_count = 0;
  std::set<std::string> required_physical_formats;
  std::set<std::string> retained_floating_formats;
  std::map<std::string, std::size_t> tensor_count_by_format;
  std::map<std::string, std::size_t> bytes_by_format;
  std::size_t total_payload_bytes = 0;
  bool complete_cpu_packed_execution_available = false;
  bool complete_vulkan_packed_execution_available = false;
};

// Describes latent/rotary MLA source geometry independently of expanded GQA
// rows. The per-layer flag distinguishes old fused KV_B rows from the
// newer split/transposed K_B and V_B physical representation.
struct PackedGgufMlaGeometry {
  std::size_t query_low_rank_width = 0;
  std::size_t kv_low_rank_width = 0;
  std::size_t rotary_width = 0;
  std::size_t key_nonrotary_width = 0;
  std::size_t value_head_width = 0;
  std::vector<std::uint8_t> layer_split_kv_b;
};

// Source-declared Gated DeltaNet geometry. Packed matrices keep their original
// layouts; the execution adapter resolves their numerical projection roles.
struct PackedGgufGatedDeltaGeometry {
  GatedDeltaHeadOrder head_order = GatedDeltaHeadOrder::GroupedByKey;
  std::size_t key_heads = 0;
  std::size_t value_heads = 0;
  std::size_t key_dimension = 0;
  std::size_t value_dimension = 0;
  std::size_t convolution_kernel = 0;
  std::vector<std::uint8_t> recurrent_layers;
  std::vector<std::uint8_t> split_input_projection;
  std::vector<std::uint8_t> split_gate_projection;
};

struct PackedGgufModelConfigSnapshot {
  std::string architecture;
  std::size_t context_length = 0;
  std::size_t embedding_length = 0;
  std::size_t feed_forward_length = 0;
  std::size_t layer_count = 0;
  std::size_t head_count = 0;
  std::size_t kv_head_count = 0;
  std::size_t head_dimension = 0;
  std::size_t vocabulary_size = 0;
  float rms_norm_epsilon = 0.0F;
  float rope_frequency_base = 0.0F;
  float query_pre_attn_scalar = 0.0F;
  bool tied_embeddings = false;
  bool query_key_value_bias = false;
  bool output_bias = false;
  bool qk_norm = false;
  std::vector<std::uint8_t> uses_rope;
  float attention_softcap = 0.0F;
  float final_logit_softcap = 0.0F;
  std::size_t sliding_window = 0;
  float rope_scaling_factor = 1.0F;
  std::string rope_type = "default";
  bool split_half_rope = false;
  std::vector<float> rope_inverse_frequencies;
  std::vector<std::size_t> layer_kv_head_count;
  std::vector<std::size_t> layer_head_dimension;
  std::vector<std::size_t> layer_rotary_dimension;
  std::vector<float> layer_rope_theta;
  std::vector<float> layer_rope_scaling_factor;
  std::vector<std::uint8_t> layer_sliding_attention;
  std::size_t kv_shared_layers = 0;
  std::size_t ple_width = 0;
  bool attention_k_eq_v = false;
  std::vector<std::uint8_t> layer_value_from_key_projection;
  std::size_t expert_count = 0;
  std::size_t active_expert_count = 0;
  std::size_t expert_feed_forward_length = 0;
  // Exact layer-local dense FFN widths. A scalar GGUF authority is expanded
  // to one entry per layer so downstream execution never infers geometry.
  std::vector<std::size_t> layer_feed_forward_length;
  float rope_beta_fast = 0.0F;
  float rope_beta_slow = 0.0F;
  std::size_t rope_original_context_length = 0;
  // Shared expert geometry is independent of the routed expert width. Zero
  // means that the model has no shared branch; a gate is model semantics.
  std::size_t shared_expert_feed_forward_length = 0;
  bool shared_expert_gate = false;
  bool normalize_topk_probabilities = true;
  std::optional<PackedGgufMlaGeometry> mla;
  std::size_t leading_dense_layer_count = 0;
  std::size_t shared_expert_count = 0;
  float routed_scaling_factor = 1.0F;
  float rope_yarn_log_multiplier = 0.0F;
  float rope_attention_factor = 1.0F;
  // Retain the GGUF gating declaration. Zero denotes the producer default;
  // numerical adapters resolve that policy before advertising execution.
  std::uint32_t expert_gating_function = 0;
  std::optional<PackedGgufGatedDeltaGeometry> gated_delta;
};

class PackedGgufModelPackage final {
public:
  const PackedGgufCapabilitySnapshot &capability() const noexcept;
  const PackedGgufModelConfigSnapshot &model_config() const noexcept;
  const std::vector<PackedGgufTensorDescriptor> &tensors() const noexcept;
  bool contains_tensor(const std::string &name) const noexcept;
  const PackedGgufTensorDescriptor &tensor(const std::string &name) const;
  bytes::ImmutableByteView
  bytes(const PackedGgufTensorDescriptor &tensor) const;
  std::shared_ptr<const four_bit_import::Owner>
  four_bit_import_owner(const PackedGgufTensorDescriptor &tensor) const;
  bytes::ImmutableByteView four_bit_import_view(
      const PackedGgufTensorDescriptor &tensor) const;
  const bytes::ImmutableByteView &storage_view() const noexcept;
  const std::shared_ptr<const void> &storage_owner() const noexcept;
  std::span<const std::uint8_t> storage_bytes() const noexcept;
  void discard_source_resident_pages() const noexcept;

private:
  friend std::shared_ptr<const PackedGgufModelPackage> retain_packed_gguf_tensors(
      std::span<const gguf::Document>, PackedGgufModelConfigSnapshot,
      std::string, std::span<const PackedGgufTensorRequirement>);
  void bind_declared_tensors(
      std::span<const gguf::Document>, std::span<const PackedGgufTensorRequirement>,
      bool require_exact_inventory = false);
  void record_source_identity(std::span<const gguf::Document>);
  // A test-only support archive constructs one exact wide Q5_0 projection;
  // production package construction still goes exclusively through GGUF load.
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_q5_0_scalar_m8_package_for_test();
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_q8act1_q5_0_package_for_test(bool full_k);
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_captured_q5_0_package_for_test(std::vector<std::uint8_t> bytes,
                                      std::size_t logical_k,
                                      std::size_t logical_n);
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_q8ext1_q8_0_package_for_test(bool complete_k);
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_q8ext2_q4_0_package_for_test(bool complete_k);
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_q8ext3_q5_1_package_for_test(std::size_t k, std::size_t n);
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_q8ext4_q6_k_package_for_test(std::size_t n, bool complete_k);
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_q8ext5_q4_k_package_for_test(std::size_t n, bool complete_k);
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_q5_k_floating_package_for_test(bool complete_k);
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_q3_k_package_for_test(bool embedding);
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_iq4_nl_package_for_test(std::size_t logical_k,
                               std::size_t logical_n);
  friend std::shared_ptr<const PackedGgufModelPackage>
  make_iq4_xs_package_for_test(bool embedding, std::size_t logical_k,
                               std::size_t logical_n);
  friend std::shared_ptr<const PackedGgufModelPackage>
  load_packed_gguf_model_package(const std::filesystem::path &);
  friend std::shared_ptr<const PackedGgufModelPackage>
  with_packed_gguf_execution_capabilities(
      std::shared_ptr<const PackedGgufModelPackage>, bool, bool);
  PackedGgufCapabilitySnapshot capability_;
  PackedGgufModelConfigSnapshot model_config_;
  std::vector<PackedGgufTensorDescriptor> tensors_;
  std::map<std::string, std::size_t> tensor_indices_;
  bytes::ImmutableByteView storage_;
  std::shared_ptr<const file_io::ReadOnlyMappedFile> source_mapping_;
  std::map<std::string, bytes::ImmutableByteView> imported_tensors_;
  std::map<std::string, std::shared_ptr<const four_bit_import::Owner>>
      imported_four_bit_tensors_;
};

std::shared_ptr<const PackedGgufModelPackage>
load_packed_gguf_model_package(const std::filesystem::path &path);

// The architecture declares roles and extents. The shared container loader
// applies the same validation and retained/converted storage policy to them.
std::shared_ptr<const PackedGgufModelPackage> retain_packed_gguf_tensors(
    std::span<const gguf::Document> sources, PackedGgufModelConfigSnapshot config,
    std::string capability_id, std::span<const PackedGgufTensorRequirement> required);

std::shared_ptr<const PackedGgufModelPackage>
with_packed_gguf_execution_capabilities(
    std::shared_ptr<const PackedGgufModelPackage> package,
    bool complete_cpu_packed_execution_available,
    bool complete_vulkan_packed_execution_available);

} // namespace vulformer
