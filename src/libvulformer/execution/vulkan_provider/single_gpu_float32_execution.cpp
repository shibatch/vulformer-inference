#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"

#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"
#include "execution/vulkan_provider/vulkan_invocation_operands.hpp"
#include "execution/vulkan_provider/vulkan_reverse_exchange.hpp"
#include "execution/vulkan_provider/vulkan_rotation.hpp"
#include "execution/vulkan_provider/compressed_relocation_program.hpp"
#include "execution/vulkan_provider/relocation_bands.hpp"
#include "shaders/relocation_bands.spv.hpp"
#include "shaders/relocation_wave.spv.hpp"
#include "shaders/relocation_chain.spv.hpp"
#include "shaders/relocation_compressed.spv.hpp"
#include "shaders/relocation_memmove.spv.hpp"
#include "shaders/relocation_memmove_quad.spv.hpp"
#include "shaders/relocation_chain_quad.spv.hpp"
#include "execution/vulkan_provider/vulkan_timing.hpp"

#include "shaders/reverse_exchange.spv.hpp"
#include "shaders/rotation_tiled.spv.hpp"
#include "shaders/f16_embedding_gather.spv.hpp"
#include "shaders/four_bit_palette_gather_c0.spv.hpp"
#include "shaders/four_bit_palette_gather_c1.spv.hpp"
#include "shaders/four_bit_palette_gather_invocation_c0.spv.hpp"
#include "shaders/four_bit_palette_gather_invocation_c1.spv.hpp"

#include "shaders/a4_2_gpt_oss_swiglu_fp32.spv.hpp"
#include "shaders/argmax_finite_direct.spv.hpp"
#include "shaders/argmax_fixed_direct_fp32.spv.hpp"
#include "shaders/argmax_fixed_fp32.spv.hpp"
#include "shaders/argmax_sampling.spv.hpp"
#include "shaders/argmax_sampling_direct.spv.hpp"
#include "shaders/bf16_wide_rows_gemm.spv.hpp"
#include "shaders/integer_sampling_cdf.spv.hpp"
#include "shaders/integer_sampling_cdf_direct.spv.hpp"
#include "shaders/integer_sampling_nucleus.spv.hpp"
#include "shaders/integer_sampling_nucleus_direct.spv.hpp"
#include "shaders/integer_sampling_radix_0.spv.hpp"
#include "shaders/integer_sampling_radix_0_direct.spv.hpp"
#include "shaders/integer_sampling_radix_1.spv.hpp"
#include "shaders/integer_sampling_radix_1_direct.spv.hpp"
#include "shaders/integer_sampling_radix_2.spv.hpp"
#include "shaders/integer_sampling_radix_2_direct.spv.hpp"
#include "shaders/integer_sampling_mass.spv.hpp"
#include "shaders/integer_sampling_mass_direct.spv.hpp"
#include "shaders/compact_mla_query_rope_fp32.spv.hpp"
#include "shaders/dtype4_activation_inventory.spv.hpp"
#include "shaders/elementwise_gelu_mul_fp32.spv.hpp"
#include "shaders/elementwise_silu_mul_fp32.spv.hpp"
#include "shaders/elementwise_unary_fp32.spv.hpp"
#include "shaders/m19_residual_add_fp32.spv.hpp"
#include "shaders/m19_rmsnorm_fp32.spv.hpp"

#include "shaders/rowsigmoidmultiply_fixed_correctness_fp32.spv.hpp"
#include "shaders/rowsigmoidmultiply_fixed_fp32.spv.hpp"
#include "shaders/m19_residual_rmsnorm_fixed_fp32.spv.hpp"
#include "shaders/token_embedding_fp32_fixed_bank_fp32.spv.hpp"
#include "shaders/token_embedding_fp32_fixed_bank_correctness_fp32.spv.hpp"
#include "shaders/token_embedding_fp32_fixed_direct_fp32.spv.hpp"
#include "shaders/token_embedding_fp32_fixed_direct_correctness_fp32.spv.hpp"
#include "shaders/token_embedding_fp32_fixed_bank_f16.spv.hpp"
#include "shaders/token_embedding_fp32_fixed_direct_f16.spv.hpp"
#include "shaders/token_embedding_fp32_fixed_bank_bf16.spv.hpp"
#include "shaders/token_embedding_fp32_fixed_direct_bf16.spv.hpp"
#include "shaders/token_embedding_bf16_fixed_bank_f16.spv.hpp"
#include "shaders/token_embedding_bf16_fixed_direct_f16.spv.hpp"
#include "shaders/token_embedding_bf16_fixed_bank_bf16.spv.hpp"
#include "shaders/token_embedding_bf16_fixed_direct_bf16.spv.hpp"
#include "shaders/token_embedding_bf16_fixed_bank_fp32.spv.hpp"
#include "shaders/token_embedding_bf16_fixed_bank_correctness_fp32.spv.hpp"
#include "shaders/token_embedding_bf16_fixed_direct_fp32.spv.hpp"
#include "shaders/token_embedding_bf16_fixed_direct_correctness_fp32.spv.hpp"
#include "shaders/dmc_packed_embedding_inventory.spv.hpp"
#include "shaders/m19_token_embedding_gather_bf16.spv.hpp"
#include "shaders/m19_token_embedding_gather_fp32.spv.hpp"
#include "shaders/q4_0_embedding_gather.spv.hpp"
#include "shaders/q4_k_embedding_gather.spv.hpp"
#include "shaders/q5_0_embedding_gather.spv.hpp"
#include "shaders/q5_1_embedding_gather.spv.hpp"
#include "shaders/q5_k_embedding_gather.spv.hpp"
#include "shaders/q6_k_embedding_gather.spv.hpp"
#include "shaders/q8_0_embedding_gather.spv.hpp"

#include <algorithm>
#include <map>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace vulformer {
namespace {

[[noreturn]] void
execution_invariant_fault(const vulformer::SourceLocation location =
                              vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("single-GPU Float32 execution", location);
}

std::uint32_t to_u32(std::size_t value, const char *message) {
  if (value == 0 || value > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument(message);
  return static_cast<std::uint32_t>(value);
}

std::uint32_t to_u32_offset(std::size_t value, const char *message) {
  if (value > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument(message);
  return static_cast<std::uint32_t>(value);
}

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *message) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *message) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

void validate_slice(const VulkanBufferSlice &slice, const Place &place,
                    std::size_t required_bytes, const char *message,
                    vk::BufferUsageFlags required_usage =
                        vk::BufferUsageFlagBits::eStorageBuffer) {
  if (!slice.buffer.is_valid() || slice.place != place ||
      slice.buffer.place() != place ||
      (slice.buffer.usage() & required_usage) != required_usage ||
      slice.offset_bytes % sizeof(float) != 0 ||
      slice.size_bytes != required_bytes ||
      slice.offset_bytes > slice.buffer.size() ||
      required_bytes > slice.buffer.size() - slice.offset_bytes)
    throw std::invalid_argument(message);
}


bool overlaps(const VulkanBufferSlice &left, std::size_t left_bytes,
              const VulkanBufferSlice &right, std::size_t right_bytes) {
  if (left.buffer.storage_identity() != right.buffer.storage_identity())
    return false;
  return left.offset_bytes < right.offset_bytes + right_bytes &&
         right.offset_bytes < left.offset_bytes + left_bytes;
}

// Tracks accesses since the last whole-batch dependency. Read/read overlap
// is harmless; every RAW, WAR or WAW edge starts a new ordered wave. Captured
// NVIDIA relocations also require a dependency when switching between transfer
// and shader work, even on different backings: that overlap corrupts captured
// opaque payloads. Within one pipeline, accesses retain byte-range precision.
// Buffer identities retain the same alias meaning as validated copy operands. Range
// unions keep probes logarithmic even when many copies read one shared source.
// For N copies, merged insertion/query work is O(N log N), metadata is O(N),
// and neither byte lengths nor physical backing capacity affect the scan.
class CopyBatchHazards final {
  enum class Pipeline { Transfer, Compute };
  class Ranges final {
  public:
    bool intersects(const VulkanBufferSlice &slice) const {
      const auto id = slice.buffer.storage_identity();
      const auto range = bytes::try_byte_range(slice.offset_bytes,
                                               slice.size_bytes).value();
      const auto next = intervals_.lower_bound({id, range.offset()});
      if (next != intervals_.end() && next->first.first == id &&
          next->first.second < range.end())
        return true;
      if (next == intervals_.begin())
        return false;
      const auto previous = std::prev(next);
      return previous->first.first == id && previous->second > range.offset();
    }

    // Coalesce touching/overlapping accesses, without widening across a gap
    // or another physical allocation. Erased entries amortize over insertions.
    void insert(const VulkanBufferSlice &slice) {
      const auto id = slice.buffer.storage_identity();
      const auto range = bytes::try_byte_range(slice.offset_bytes,
                                               slice.size_bytes).value();
      auto begin = range.offset(), end = range.end();
      auto next = intervals_.lower_bound({id, begin});
      if (next != intervals_.begin()) {
        const auto previous = std::prev(next);
        if (previous->first.first == id && previous->second >= begin) {
          begin = previous->first.second;
          end = std::max(end, previous->second);
          next = intervals_.erase(previous);
        }
      }
      while (next != intervals_.end() && next->first.first == id &&
             next->first.second <= end) {
        end = std::max(end, next->second);
        next = intervals_.erase(next);
      }
      intervals_.emplace_hint(next, std::pair{id, begin}, end);
    }
    void clear() noexcept { intervals_.clear(); }

  private:
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t> intervals_;
  };

public:
  // Both endpoints of a reverse exchange are read and written. Ordinary
  // copies read only their source and write only their destination. A rotation
  // also reads/writes its exact saved-head prefix when that prefix is used.
  bool append(const SingleGpuFloat32DeviceCopy &copy,
              const VulkanBufferSlice *heads = nullptr, bool memmove = false) {
    const auto pipeline = memmove || copy.reverse_exchange || copy.rotation_left_bytes
        ? Pipeline::Compute : Pipeline::Transfer;
    const bool barrier = (pipeline_ && *pipeline_ != pipeline) ||
                         writes_.intersects(copy.source) ||
                         reads_.intersects(copy.destination) ||
                         writes_.intersects(copy.destination) ||
                         (copy.reverse_exchange && reads_.intersects(copy.source)) ||
                         (heads && (reads_.intersects(*heads) ||
                                    writes_.intersects(*heads)));
    if (barrier) {
      reads_.clear();
      writes_.clear();
    }
    pipeline_ = pipeline;
    reads_.insert(copy.source);
    writes_.insert(copy.destination);
    if (copy.reverse_exchange) {
      reads_.insert(copy.destination);
      writes_.insert(copy.source);
    }
    if (heads) {
      reads_.insert(*heads);
      writes_.insert(*heads);
    }
    return barrier;
  }

private:
  Ranges reads_, writes_;
  std::optional<Pipeline> pipeline_;
};

bool exact_slice(const VulkanBufferSlice &left, std::size_t left_bytes,
                 const VulkanBufferSlice &right,
                 std::size_t right_bytes) noexcept {
  return left_bytes == right_bytes &&
         left.buffer.storage_identity() == right.buffer.storage_identity() &&
         left.offset_bytes == right.offset_bytes;
}

bool same_buffer(const VulkanBufferSlice &slice,
                 const std::shared_ptr<TensorStorage> &storage,
                 const PhysicalStorageRange &range) noexcept {
  return storage && storage->is_vulkan_storage() &&
         slice.buffer.storage_identity() ==
             storage->vulkan_buffer().storage_identity() &&
         slice.buffer.runtime() == storage->vulkan_buffer().runtime() &&
         slice.offset_bytes >= storage->vulkan_base_offset_bytes() &&
         slice.offset_bytes - storage->vulkan_base_offset_bytes() ==
             range.offset_bytes &&
         slice.size_bytes == range.size_bytes;
}

bool same_range(const PhysicalStorageRange &left,
                const PhysicalStorageRange &right) noexcept {
  return left.storage_identity == right.storage_identity &&
         left.offset_bytes == right.offset_bytes &&
         left.size_bytes == right.size_bytes && left.kind == right.kind &&
         left.place == right.place && left.memory_kind == right.memory_kind &&
         left.owner.get() == right.owner.get() &&
         !left.owner.owner_before(right.owner) &&
         !right.owner.owner_before(left.owner);
}

bool same_transfer(
    const std::optional<PhysicalBridgeTransfer> &left,
    const std::optional<PhysicalBridgeTransfer> &right) noexcept {
  if (static_cast<bool>(left) != static_cast<bool>(right))
    return false;
  return !left || (left->contract == right->contract &&
                   same_range(left->source, right->source) &&
                   same_range(left->destination, right->destination));
}

bool same_operation_authority(const PhysicalGemmOperation &left,
                              const PhysicalGemmOperation &right) noexcept {
  return left.request == right.request && left.job == right.job &&
         left.unit == right.unit && left.operation == right.operation &&
         left.request_epoch == right.request_epoch && left.rows == right.rows &&
         left.compatibility == right.compatibility &&
         same_range(left.input, right.input) &&
         same_range(left.output, right.output) &&
         left.backend_binding == right.backend_binding &&
         left.completion_route == right.completion_route &&
         same_transfer(left.input_transfer, right.input_transfer) &&
         same_transfer(left.output_transfer, right.output_transfer);
}

struct RmsNormPushConstants {
  std::uint32_t rows;
  std::uint32_t width;
  float epsilon;
  std::uint32_t one_plus_weight;
  std::uint32_t input_offset;
  std::uint32_t weight_offset;
  std::uint32_t output_offset;
  std::uint32_t input_row_stride;
  vk::DeviceAddress argument_address = 0;
  vk::DeviceAddress weight_address = 0;
  std::array<vk::DeviceAddress, 2> fixed_addresses{
      vk::DeviceAddress{0},
      vk::DeviceAddress{0}};
};
static_assert(sizeof(RmsNormPushConstants) == 64);

struct ArgmaxPushConstants {
  std::uint32_t rows;
  std::uint32_t width;
  std::uint32_t mask_rows;
  std::uint32_t reserved;
  vk::DeviceAddress argument_address = 0;
  std::array<vk::DeviceAddress, 4> direct_addresses{};
};
static_assert(sizeof(ArgmaxPushConstants) == 56);

struct FiniteArgmaxPushConstants {
  ArgmaxPushConstants common;
  vk::DeviceAddress suppression_address = 0;
};
static_assert(offsetof(FiniteArgmaxPushConstants, suppression_address) == 56);
static_assert(sizeof(FiniteArgmaxPushConstants) == 64);

struct IntegerSamplingCdfPushConstants {
  std::uint32_t rows;
  std::uint32_t width;
  vk::DeviceAddress argument_address;
  std::array<vk::DeviceAddress, 4> direct_addresses;
};
static_assert(sizeof(IntegerSamplingCdfPushConstants) == 48);

struct SamplingNucleusPushConstants {
  std::uint32_t rows;
  std::uint32_t width;
  vk::DeviceAddress argument_address;
  std::array<vk::DeviceAddress, 2> direct_addresses;
};
static_assert(sizeof(SamplingNucleusPushConstants) == 32);

struct SamplingMassPushConstants {
  std::uint32_t rows;
  std::uint32_t width;
  vk::DeviceAddress argument_address;
  std::array<vk::DeviceAddress, 6> direct_addresses;
  std::uint32_t mask_rows;
  std::uint32_t ordered_candidates;
};
static_assert(sizeof(SamplingMassPushConstants) == 72);

// Same six-pointer frame for every radix phase and byte; only immutable pass
// geometry changes between recordings. Caller owns all index/count storage.
struct SamplingRadixPushConstants {
  std::uint32_t rows;
  std::uint32_t width;
  vk::DeviceAddress argument_address;
  std::array<vk::DeviceAddress, 6> direct_addresses;
  std::uint32_t pass_byte;
  std::uint32_t mask_rows;
};
static_assert(sizeof(SamplingRadixPushConstants) == 72);

struct ResidualPushConstants {
  std::uint32_t count;
  std::uint32_t lhs_offset;
  std::uint32_t rhs_offset;
  std::uint32_t output_offset;
  vk::DeviceAddress argument_address = 0;
  std::array<vk::DeviceAddress, 3> fixed_addresses{
      vk::DeviceAddress{0},
      vk::DeviceAddress{0},
      vk::DeviceAddress{0}};
};

struct ResidualRmsNormPushConstants {
  std::uint32_t rows;
  std::uint32_t width;
  float epsilon;
  std::uint32_t one_plus_weight;
  std::uint32_t lhs_offset;
  std::uint32_t rhs_offset;
  std::uint32_t weight_offset;
  std::uint32_t residual_output_offset;
  std::uint32_t norm_output_offset;
  std::uint32_t address_alignment_padding;
  std::array<vk::DeviceAddress, 5> fixed_addresses;
};

struct SiluMultiplyPushConstants {
  std::uint32_t count;
  std::uint32_t gate_offset;
  std::uint32_t up_offset;
  std::uint32_t output_offset;
  vk::DeviceAddress argument_address;
  std::array<vk::DeviceAddress, 3> fixed_addresses;
};

struct ClippedSwiGluPushConstants {
  std::uint32_t count;
  std::uint32_t gate_offset;
  std::uint32_t up_offset;
  std::uint32_t output_offset;
  float limit;
  std::uint32_t address_alignment_padding;
  vk::DeviceAddress argument_address;
  std::array<vk::DeviceAddress, 3> fixed_addresses;
};

struct RowSigmoidPushConstants {
  std::uint32_t count;
  std::uint32_t width;
  std::uint32_t gate_row_stride;
  std::uint32_t gate_column_stride;
  std::uint32_t input_offset;
  std::uint32_t gate_offset;
  std::uint32_t output_offset;
  std::uint32_t address_alignment_padding;
  vk::DeviceAddress argument_address;
  std::array<vk::DeviceAddress, 3> fixed_addresses;
};

static_assert(sizeof(RowSigmoidPushConstants) == 64);

struct GroupedGateActivationPushConstants {
  std::uint32_t rows;
  std::uint32_t width;
  std::uint32_t input_row_stride;
  std::uint32_t output_row_stride;
  std::uint32_t input_offset;
  std::uint32_t output_offset;
  std::uint32_t operation;
  float clipped_swiglu_limit;
  std::uint32_t interleaved;
  std::uint32_t address_alignment_padding;
  vk::DeviceAddress argument_address;
  std::array<vk::DeviceAddress, 2> direct_addresses;
};

static_assert(sizeof(GroupedGateActivationPushConstants) == 64);

struct UnaryPushConstants {
  std::uint32_t count;
  // Normal unary: row strides. Candidate-write specialization: port/width.
  std::uint32_t input_layout;
  std::uint32_t output_layout;
  std::uint32_t operation;
  float parameter;
  // Normal unary: row width (zero is contiguous). Candidate write: page tokens.
  std::uint32_t layout_width = 0;
  vk::DeviceAddress argument_address = 0;
  std::array<vk::DeviceAddress, 2> fixed_addresses{
      vk::DeviceAddress{0},
      vk::DeviceAddress{0}};
};

struct SplitHalfRopePushConstants {
  std::uint32_t rows;
  std::uint32_t position_rows;
  std::uint32_t query_heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dimension;
  std::uint32_t rotary_dimension;
  std::uint32_t pairing_span;
  std::uint32_t key_offset;
  std::uint32_t cosine_offset;
  std::uint32_t sine_offset;
  std::uint32_t query_output_offset;
  std::uint32_t key_output_offset;
};

struct SplitHalfRopeFixedPushConstants {
  SplitHalfRopePushConstants base;
  std::array<vk::DeviceAddress, 6> pointers;
};
static_assert(sizeof(SplitHalfRopeFixedPushConstants) == 96);

struct CompiledRopePushConstants {
  std::uint32_t rows;
  std::uint32_t query_heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dimension;
  std::uint32_t rotary_dimension;
  std::uint32_t position_capacity;
  std::uint32_t parameter_stride;
  std::uint32_t pairing_span;
  std::uint32_t cosine_offset;
  std::uint32_t sine_offset;
  std::uint32_t query_input_head_stride;
  std::uint32_t key_input_head_stride;
  std::uint32_t rows_per_request;
  std::uint32_t position_word;
  std::uint32_t original_context_length;
  std::uint32_t long_table_offset;
};
static_assert(sizeof(CompiledRopePushConstants) == 64);

struct CompiledRopeFixedPushConstants {
  CompiledRopePushConstants base;
  std::array<vk::DeviceAddress, 8> pointers;
};
static_assert(sizeof(CompiledRopeFixedPushConstants) == 128);

struct CompactMlaQueryRopePushConstants {
  std::uint32_t rows;
  std::uint32_t heads;
  std::uint32_t nonrotary_width;
  std::uint32_t rotary_width;
  vk::DeviceAddress argument_address;
  std::uint32_t split_half_output;
  std::uint32_t padding = 0;

};

struct TokenEmbeddingGatherPushConstants {
  std::uint32_t rows;
  std::uint32_t vocabulary_size;
  std::uint32_t hidden_width;
  std::uint32_t token_offset;
  std::uint32_t embedding_offset;
  std::uint32_t output_offset;
  std::uint32_t embedding_row_stride;
  std::uint32_t embedding_column_offset;
  std::uint32_t output_group_width;
  float output_scale;
};
static_assert(sizeof(TokenEmbeddingGatherPushConstants) == 40);

struct TokenEmbeddingFixedPushConstants {
  TokenEmbeddingGatherPushConstants base;
  vk::DeviceAddress embedding_address;
  vk::DeviceAddress argument_address;
};
static_assert(sizeof(TokenEmbeddingFixedPushConstants) == 56);

struct TokenEmbeddingFixedDirectPushConstants {
  TokenEmbeddingFixedPushConstants base;
  vk::DeviceAddress token_address;
  vk::DeviceAddress output_address;
};
static_assert(sizeof(TokenEmbeddingFixedDirectPushConstants) == 72);

struct RoutedMoePushConstants {
  std::uint32_t rows;
  std::uint32_t hidden_width;
  std::uint32_t intermediate_width;
  std::uint32_t expert_count;
  std::uint32_t active_expert_count;
  std::uint32_t normalize_selected;
  std::uint32_t normalize_router_input;
  std::uint32_t apply_router_scale;
  std::uint32_t apply_expert_scale;
  std::uint32_t gelu_activation;
  std::uint32_t swiglu_activation;
  std::uint32_t apply_bias;
  float router_normalization_epsilon;
  float router_input_multiplier;
  float swiglu_limit;
  std::uint32_t router_input_offset;
  std::uint32_t expert_input_offset;
  std::uint32_t router_offset;
  std::uint32_t router_scale_offset;
  std::uint32_t expert_scale_offset;
  std::uint32_t gate_offset;
  std::uint32_t up_offset;
  std::uint32_t down_offset;
  std::uint32_t router_bias_offset;
  std::uint32_t gate_bias_offset;
  std::uint32_t up_bias_offset;
  std::uint32_t down_bias_offset;
  std::uint32_t output_offset;
  float routed_scaling_factor;
  std::uint32_t argument_alignment_padding;
  vk::DeviceAddress argument_address;
};
static_assert(sizeof(RoutedMoePushConstants) == 128);

struct ExpertRouteSelectFixedPushConstants {
  std::uint32_t rows;
  std::uint32_t hidden_width;
  std::uint32_t expert_count;
  std::uint32_t active_expert_count;
  std::uint32_t normalize_selected;
  std::uint32_t normalize_router_input;
  std::uint32_t apply_router_scale;
  std::uint32_t apply_expert_scale;
  std::uint32_t apply_bias;
  float router_normalization_epsilon;
  float router_input_multiplier;
  std::uint32_t logits_precomputed;
  float routed_scaling_factor;
  std::uint32_t address_alignment_padding;
  std::array<VulkanBufferInvocationAddress, 8> addresses;
};
static_assert(sizeof(ExpertRouteSelectFixedPushConstants) == 120);

struct ExpertRouteCompactPushConstants {
  std::uint32_t rows;
  std::uint32_t hidden_width;
  std::uint32_t expert_count;
  std::uint32_t active_expert_count;
  std::uint32_t input_offset;
  std::uint32_t selected_expert_offset;
  std::uint32_t compact_input_offset;
  std::uint32_t compact_choice_offset;
  std::uint32_t expert_count_offset;
  std::array<vk::DeviceAddress, 5> addresses;
};

struct ExpertRouteScatterPushConstants {
  std::uint32_t row_capacity;
  std::uint32_t hidden_width;
  std::uint32_t compact_output_offset;
  std::uint32_t compact_choice_offset;
  std::uint32_t expert_count_offset;
  std::uint32_t contribution_offset;
  std::array<vk::DeviceAddress, 4> addresses;
};

struct ExpertContributionMergePushConstants {
  std::uint32_t rows;
  std::uint32_t hidden_width;
  std::uint32_t active_expert_count;
  std::uint32_t contribution_offset;
  std::uint32_t weight_offset;
  std::uint32_t output_offset;
  std::array<vk::DeviceAddress, 3> fixed_addresses{};
};

struct GemmNoBiasPushConstants {
  std::uint32_t k;
  std::uint32_t n;
  std::uint32_t rows;
  std::uint32_t n_begin;
  std::uint32_t n_end;
  std::uint32_t input_offset;
  std::uint32_t weight_offset;
  std::uint32_t output_offset;
};

struct GemmBiasPushConstants {
  std::uint32_t k;
  std::uint32_t n;
  std::uint32_t rows;
  std::uint32_t n_begin;
  std::uint32_t n_end;
  std::uint32_t input_offset;
  std::uint32_t weight_offset;
  std::uint32_t bias_offset;
  std::uint32_t output_offset;
};

struct GemmNoBiasFixedPushConstants {
  GemmNoBiasPushConstants base;
  vk::DeviceAddress weight_address;
  vk::DeviceAddress argument_address;
};
static_assert(sizeof(GemmNoBiasFixedPushConstants) == 48);

struct GemmBiasFixedPushConstants {
  GemmBiasPushConstants base;
  std::uint32_t address_alignment_padding = 0;
  vk::DeviceAddress weight_address;
  vk::DeviceAddress bias_address;
  vk::DeviceAddress argument_address;
};
static_assert(sizeof(GemmBiasFixedPushConstants) == 64);

struct GemmNoBiasFixedDirectPushConstants {
  GemmNoBiasFixedPushConstants base;
  vk::DeviceAddress input_address;
  vk::DeviceAddress output_address;
};
static_assert(sizeof(GemmNoBiasFixedDirectPushConstants) == 64);

struct GemmBiasFixedDirectPushConstants {
  GemmBiasFixedPushConstants base;
  vk::DeviceAddress input_address;
  vk::DeviceAddress output_address;
};
static_assert(sizeof(GemmBiasFixedDirectPushConstants) == 80);

using DescriptorBinding = VulkanOperandDescriptorBinding;

DescriptorBinding bf16_descriptor_binding(const VulkanBufferSlice &slice,
                                          std::size_t logical_bytes,
                                          const VulkanRuntime &runtime) {
  if (logical_bytes == 0 || logical_bytes % 2 != 0)
    throw std::invalid_argument("invalid BF16 descriptor byte range");
  const auto alignment = std::max<std::size_t>(
      1, runtime.capability_snapshot().min_storage_buffer_offset_alignment);
  const auto descriptor_offset =
      slice.offset_bytes - slice.offset_bytes % alignment;
  const auto relative_offset = slice.offset_bytes - descriptor_offset;
  const auto unrounded_range = checked::try_add(relative_offset, logical_bytes);
  if (!unrounded_range)
    throw std::overflow_error("BF16 descriptor range overflows");
  const auto rounded_range =
      checked::try_add(unrounded_range.value(), std::size_t{3});
  if (!rounded_range)
    throw std::overflow_error("BF16 descriptor range overflows");
  const auto range = rounded_range.value() & ~std::size_t{3};
  if (range > runtime.capability_snapshot().single_storage_buffer_limit() ||
      descriptor_offset > slice.buffer.size() ||
      range > slice.buffer.size() - descriptor_offset ||
      relative_offset % 2 != 0 ||
      relative_offset / 2 > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("Vulkan BF16 operand range exceeds enabled device limit");
  return {{slice.buffer.buffer(), descriptor_offset, range},
          {0, static_cast<std::uint32_t>(relative_offset / 2)}};
}

DescriptorBinding descriptor_binding(const VulkanBufferSlice &slice,
                                     std::size_t required_bytes,
                                     const VulkanRuntime &runtime) {
  const auto alignment = std::max<std::size_t>(
      1, runtime.capability_snapshot().min_storage_buffer_offset_alignment);
  const auto descriptor_offset =
      slice.offset_bytes - slice.offset_bytes % alignment;
  const auto relative_offset = slice.offset_bytes - descriptor_offset;
  const auto range = checked::try_add(relative_offset, required_bytes);
  if (!range ||
      range.value() > runtime.capability_snapshot().single_storage_buffer_limit() ||
      relative_offset % sizeof(float) != 0 ||
      relative_offset / sizeof(float) >
          std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("Vulkan Float32 operand range exceeds enabled device limit");
  return {{slice.buffer.buffer(), descriptor_offset, range.value()},
          {0, static_cast<std::uint32_t>(relative_offset / sizeof(float))}};
}


// Keep at least 128 workgroups for wide one-dimensional vector paths.
constexpr std::uint64_t min_vector_words = 65536;
bool aligned16(std::uint64_t address) { return address % 16 == 0; }

struct RelocationMemmoveArguments {
  std::uint64_t source, destination, scratch, words, delta, tile;
  std::uint32_t phase;
};
static_assert(sizeof(RelocationMemmoveArguments) == 56);

struct RelocationChainArguments {
  std::uint32_t words = 0, count = 0;
  std::array<std::uint64_t, relocation::max_chain_links + 1> address{};
};
static_assert(sizeof(RelocationChainArguments) == 128);

struct PendingBufferCopy {
  vk::Buffer source;
  vk::Buffer destination;
  vk::BufferCopy region;
  std::uint64_t source_storage_identity = 0;
  std::uint64_t destination_storage_identity = 0;
  vk::DeviceAddress swap_source = 0, swap_destination = 0;
  std::optional<VulkanRotationArguments> rotation;
  std::optional<RelocationMemmoveArguments> memmove;
  bool vectorized = false;
  std::size_t band = 0;
  std::size_t chain = 0; // One-based index into the immutable chain arguments.
};

} // namespace

class PreparedSingleGpuFloat32Dispatch::Impl {
public:
  enum class State { Prepared, Suspended, Submitted };

  std::shared_ptr<VulkanRuntime> runtime;
  std::vector<VulkanDeviceBuffer> retained_buffers;
  std::shared_ptr<const VulkanComputePipelineResources> pipeline;
  VulkanCommandBufferLease command;
  // Logical packing candidates retain resources without an unused encoding.
  bool command_encoded = false;
  bool logical_packing_candidate = false;
  VulkanFenceLease fence;
  VulkanQueueSubmissionIdentity batch_submission;
  PreparedVulkanDispatch dispatch;
  SingleGpuFloat32DispatchObservation observation;
  std::vector<std::byte> push_constants;
  std::vector<PendingBufferCopy> pre_copies;
  std::vector<PendingBufferCopy> post_copies;
  // Only an aggregate evaluation command can delegate final publication to
  // the adjacent consumer encoded in that same command buffer.
  bool evaluation_owned_fence = false;
  PreparedVulkanCopyTiming pre_copy_timing;
  PreparedVulkanCopyTiming post_copy_timing;
  std::optional<SingleGpuTokenUploadAuthority> token_upload_authority;
  struct GemmBuffers {
    VulkanBufferSlice input;
    VulkanBufferSlice weight;
    std::optional<VulkanBufferSlice> bias;
    VulkanBufferSlice output;
    std::vector<SingleGpuFloat32GemmSpec::Member> members;
    std::size_t k = 0;
    std::size_t n = 0;
    std::size_t n_begin = 0;
    std::size_t n_end = 0;
    std::size_t packed_rows = 0;
    PhysicalGemmWeightFormat weight_format = PhysicalGemmWeightFormat::Float32;
    VulkanActivationKernelBinding activation;
    bool uses_argument_frame = false;
  };
  std::optional<GemmBuffers> gemm_buffers;
  // Retains logical member ranges when one physical RMSNorm command gathers
  // and scatters multiple compatible request rows.
  struct RmsNormBuffers {
    VulkanBufferSlice input;
    VulkanBufferSlice weight;
    VulkanBufferSlice output;
    std::vector<SingleGpuFloat32RmsNormSpec::Member> members;
    std::size_t packed_rows = 0;
    std::size_t width = 0;
    float epsilon = 0.0F;
    RmsNormWeightKind weight_kind = RmsNormWeightKind::Direct;
    bool gather_members = true;
    bool scatter_members = true;
    VulkanActivationKernelBinding activation;
    std::size_t input_row_stride = 0;
    std::size_t weight_rows = 1;
  };
  std::optional<RmsNormBuffers> rmsnorm_buffers;
  // Retains the exact contiguous activation and shared-position ranges which
  // may be replaced by one request-cohort RoPE dispatch.
  struct RopeBuffers {
    SingleGpuFloat32SplitHalfRopeSpec spec;
    bool split_half = false;
  };
  std::optional<RopeBuffers> rope_buffers;
  enum class BinaryElementwiseKind { ResidualAdd, SiluMultiply, GeluMultiply };
  // Retains the exact logical read/write ranges replaced by one packed binary
  // elementwise command.
  struct BinaryElementwiseBuffers {
    VulkanBufferSlice left;
    VulkanBufferSlice right;
    VulkanBufferSlice output;
    std::vector<SingleGpuFloat32BinaryMember> members;
    std::size_t element_count = 0;
    std::size_t width = 0;
    BinaryElementwiseKind kind = BinaryElementwiseKind::ResidualAdd;
    bool gather_left_members = true;
    VulkanActivationKernelBinding activation;
    bool rhs_float32 = false;
  };
  std::optional<BinaryElementwiseBuffers> binary_elementwise_buffers;
  void (*before_command_pool_access)(void *) noexcept = nullptr;
  void (*during_command_pool_access)(void *) noexcept = nullptr;
  void *command_pool_access_context = nullptr;
  // Set only when this physical body is lent by a retained program. Logical
  // completion returns it to that owner after all actual GPU readers settle.
  std::shared_ptr<RetainedSingleGpuFloat32Program::State> retained_program;
  bool reusable_command = false;
  std::optional<VulkanBufferSlice> invocation_arguments;
  std::optional<VulkanBufferSlice> invocation_root;

  std::optional<vk::DeviceAddress> primary_invocation_frame() const noexcept {
    if (!invocation_root)
      return std::nullopt;
    return invocation_arguments->buffer.device_address() +
           invocation_arguments->offset_bytes;
  }
  // Every invocation frame carries complete BDA pointers. Its owner keeps the
  // storage and command lifetime; rebinding never updates a descriptor set.
  void install_fixed_invocation(const VulkanBufferSlice &bank) {
    invocation_arguments = bank;
  }
  State state = State::Prepared;
};

class RetainedSingleGpuFloat32Program::State final {
public:
  explicit State(const VulkanRecordedDispatch &record, std::size_t input_extent)
      : kernel(record.kernel), groups(record.workgroups),
        workload(record.workload), geometry_correlation(record.correlation),
        input_bytes(input_extent) {}

private:
  std::mutex mutex;
  std::unique_ptr<PreparedSingleGpuFloat32Dispatch::Impl> idle;
  std::variant<SingleGpuFloat32UnarySpec, SingleGpuFloat32GemmSpec,
               SingleGpuFloat32RmsNormSpec, SingleGpuFloat32ResidualAddSpec,
               SingleGpuFloat32SiluMultiplySpec,
               SingleGpuFloat32ClippedSwiGluSpec,
               SingleGpuFloat32GroupedGateActivationSpec,
               SingleGpuFloat32RowSigmoidMultiplySpec,
               SingleGpuFloat32ResidualRmsNormSpec,
               std::shared_ptr<const VulkanInvocationOperation>>
      geometry;
  const VulkanKernelIdentity kernel;
  const VulkanDispatchWorkgroups groups;
  const VulkanDeviceWorkload workload;
  const VulkanDispatchCorrelation geometry_correlation;
  const std::size_t input_bytes;
  VulkanBufferSlice arguments;

  friend class RetainedSingleGpuFloat32Program;
  friend class PreparedSingleGpuFloat32Dispatch;
};

struct CompressedRelocationArguments {
  std::uint64_t nodes, groups, direct_addresses, scratch, workers, limit;
  std::uint32_t group_count, stage_boundaries;
};
static_assert(sizeof(CompressedRelocationArguments) == 56);

struct PreparedSingleGpuFloat32CopyBatch::Impl {
  std::shared_ptr<const VulkanComputePipelineResources> swap_pipeline;
  std::shared_ptr<const VulkanComputePipelineResources> rotation_pipeline;
  std::shared_ptr<const VulkanComputePipelineResources> compressed_pipeline;
  std::array<std::shared_ptr<const VulkanComputePipelineResources>, 2> memmove_pipelines, chain_pipelines;
  std::shared_ptr<const VulkanComputePipelineResources> band_pipeline;
  std::vector<relocation::BandDispatch> bands;
  std::vector<RelocationChainArguments> chains;
  std::size_t chained_regions = 0, vector_records = 0;
  CompressedRelocationArguments compressed_args{};
  std::uint32_t compressed_workgroups = 0;
  std::shared_ptr<VulkanRuntime> runtime;
  std::vector<VulkanDeviceBuffer> retained_buffers;
  std::vector<PendingBufferCopy> copies;
  VulkanCommandBufferLease command;
  VulkanFenceLease fence;
  VulkanQueueSubmissionIdentity queue_submission;
  std::size_t bytes = 0;
  std::size_t movement_commands = 0;
  std::size_t recorded_barriers = 0;
  std::size_t additional_copy_regions = 0;
  // One entry per original copy boundary, followed by the final region count.
  std::vector<std::size_t> split_region_boundaries;
  std::vector<vk::BufferCopy> split_regions;
  std::vector<std::size_t> grouped_ends;
  std::vector<bool> barrier_before;
  bool submitted = false;

  [[noreturn]] void fault(const char *owner, SourceLocation location =
                             SourceLocation::current()) const noexcept {
    const ProcessFatalContextValue context[] = {
        {"runtime", runtime->runtime_identity()},
        {"commands", movement_commands},
        {"bytes", bytes},
        {"compressed_dag_groups", compressed_args.group_count},
        {"compressed_dispatch_groups", compressed_workgroups},
    };
    process_fatal_invariant_with_context(owner, context, location);
  }
};

// Encodes the complete immutable copy dependency body. Standalone and
// evaluation-wide commands share this owner so their barriers cannot drift.
void PreparedSingleGpuFloat32CopyBatch::encode_body(
    PreparedSingleGpuFloat32CopyBatch::Impl &impl, vk::CommandBuffer command) {
  impl.recorded_barriers = 0;
  const auto all_stages = vk::PipelineStageFlagBits::eTransfer |
                          vk::PipelineStageFlagBits::eComputeShader;
  const auto all_access = vk::AccessFlagBits::eTransferRead |
                          vk::AccessFlagBits::eTransferWrite |
                          vk::AccessFlagBits::eShaderRead |
                          vk::AccessFlagBits::eShaderWrite;
  const auto has_compute = bool(impl.swap_pipeline || impl.rotation_pipeline ||
                                impl.compressed_pipeline || impl.memmove_pipelines[0] ||
                                impl.memmove_pipelines[1] || impl.chain_pipelines[0] || impl.chain_pipelines[1] ||
                                impl.band_pipeline);
  const vk::PipelineStageFlags stages = has_compute ? all_stages
      : vk::PipelineStageFlags(vk::PipelineStageFlagBits::eTransfer);
  const vk::AccessFlags access = has_compute ? all_access
      : vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
  const auto barrier = [&](vk::PipelineStageFlags from, vk::PipelineStageFlags to,
                           vk::AccessFlags source, vk::AccessFlags destination) {
    command.pipelineBarrier(from, to, {}, vk::MemoryBarrier(source, destination), {}, {});
    ++impl.recorded_barriers;
  };
  const VulkanComputePipelineResources *active = nullptr;
  const auto bind = [&](const auto &pipeline) {
    if (active != pipeline.get()) {
      command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline->pipeline());
      active = pipeline.get();
    }
  };
  // These two external boundaries remain even when every body operation is
  // independent. Internal barriers preserve byte hazards and transfer/compute
  // phase boundaries, including those across distinct backings.
  if (impl.compressed_pipeline || impl.band_pipeline)
    barrier(all_stages | vk::PipelineStageFlagBits::eHost, stages,
            all_access | vk::AccessFlagBits::eHostWrite, access);
  else
    barrier(all_stages, stages, all_access, access);
  for (std::size_t index = 0; index < impl.copies.size();) {
    if (impl.barrier_before[index]) barrier(stages, stages, access, access);
    const auto &copy = impl.copies[index];
    const auto end_index = impl.grouped_ends.empty() ? index + 1 : impl.grouped_ends[index];
    if (copy.band) {
      bind(impl.band_pipeline);
      const auto &args = impl.bands[copy.band - 1];
      command.pushConstants(impl.band_pipeline->pipeline_layout(), vk::ShaderStageFlagBits::eCompute,
                            0, sizeof(args), &args);
      command.dispatch(std::min(args.groups, 65535u), 1, 1);
    } else if (copy.chain) {
      const auto &pipeline = impl.chain_pipelines[copy.vectorized];
      bind(pipeline);
      const auto &args = impl.chains[copy.chain - 1];
      command.pushConstants(pipeline->pipeline_layout(), vk::ShaderStageFlagBits::eCompute,
                            0, sizeof(args), &args);
      command.dispatch(std::min(1u + (args.words - 1u) / 128u, 65535u), 1, 1);
    } else if (copy.memmove) {
      const auto &pipeline = impl.memmove_pipelines[copy.vectorized];
      bind(pipeline);
      auto args = *copy.memmove;
      const auto dispatch = [&](std::uint64_t groups) {
        command.pushConstants(pipeline->pipeline_layout(), vk::ShaderStageFlagBits::eCompute,
                              0, sizeof(args), &args);
        command.dispatch(static_cast<std::uint32_t>(std::min<std::uint64_t>(groups, 65535u)), 1, 1);
      };
      if (args.tile == args.words) {
        args.phase = 1;
        dispatch(1);
      } else if (args.tile) {
        const auto boundaries = (args.words - 1) / args.tile;
        dispatch(1 + (boundaries * args.delta - 1) / 128);
        barrier(stages, stages, access, access);
        args.phase = 1;
        dispatch(boundaries + 1);
        // Another independent Move in this wave can reuse the same scratch.
        barrier(stages, stages, access, access);
      } else {
        dispatch(1 + (args.delta - 1) / 128);
      }
    } else if (copy.rotation) {
      bind(impl.rotation_pipeline);
      auto args = *copy.rotation;
      const auto groups = vulkan_rotation_groups(args);
      const auto x = static_cast<std::uint32_t>(std::min<std::uint64_t>(vulkan_rotation_group_limit, groups));
      const auto y = args.chunks == 1 ? 1u : static_cast<std::uint32_t>((groups + x - 1) / x);
      if (args.chunks > 1) {
        args.phase = 0;
        command.pushConstants(impl.rotation_pipeline->pipeline_layout(), vk::ShaderStageFlagBits::eCompute,
                              0, sizeof(args), &args);
        command.dispatch(x, y, 1);
        barrier(stages, stages, access, access);
      }
      args.phase = 1;
      command.pushConstants(impl.rotation_pipeline->pipeline_layout(), vk::ShaderStageFlagBits::eCompute,
                            0, sizeof(args), &args);
      command.dispatch(x, y, 1);
    } else if (copy.swap_source) {
      bind(impl.swap_pipeline);
      for_each_vulkan_reverse_exchange_window(
          copy.swap_source, copy.swap_destination, copy.region.size,
          [&](const auto &args, std::uint32_t groups) {
            command.pushConstants(impl.swap_pipeline->pipeline_layout(), vk::ShaderStageFlagBits::eCompute,
                                  0, sizeof(args), &args);
            command.dispatch(groups, 1, 1);
          });
    } else if (!impl.split_region_boundaries.empty() &&
               impl.split_region_boundaries[index] !=
                   impl.split_region_boundaries[index + 1]) {
      const auto begin = impl.split_region_boundaries[index];
      const auto count = impl.split_region_boundaries[end_index] - begin;
      command.copyBuffer(copy.source, copy.destination,
                         vk::ArrayProxy<const vk::BufferCopy>(
                             static_cast<std::uint32_t>(count),
                             impl.split_regions.data() + begin));
    } else {
      command.copyBuffer(copy.source, copy.destination, copy.region);
    }
    index = end_index;
  }
  if (impl.compressed_pipeline) {
    constexpr auto compute = vk::PipelineStageFlagBits::eComputeShader;
    const auto shader_access = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
    if (!impl.copies.empty())
      barrier(stages, compute, access, shader_access);
    const auto &pipeline = *impl.compressed_pipeline;
    command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline());
    auto args = impl.compressed_args;
    const auto dispatch = [&] {
      command.pushConstants(pipeline.pipeline_layout(), vk::ShaderStageFlagBits::eCompute,
                            0, sizeof(args), &args);
      command.dispatch(impl.compressed_workgroups, 1, 1);
    };
    if (args.stage_boundaries) {
      dispatch();
      barrier(compute, compute, shader_access, shader_access);
      args.stage_boundaries = 0;
    }
    dispatch();
  }
  barrier(stages, all_stages, access, all_access);
}

namespace {

// Encodes current gather ranges and producer dependencies before the compute
// interval. Kept separate so a primary can own ranges that change per invocation.
void encode_dispatch_inputs(PreparedSingleGpuFloat32Dispatch::Impl &impl,
                            vk::CommandBuffer command, bool replay,
                            bool retained) {
  if (const auto frame = impl.primary_invocation_frame()) {
    const std::array addresses{*frame};
    auto root = *impl.invocation_root;
    root.size_bytes = sizeof(vk::DeviceAddress);
    record_vulkan_invocation_roots(
        command, root, std::as_bytes(std::span(addresses)));
  }
  // A packed elementwise dispatch gathers request-local inputs that may have
  // been written by the preceding shader or scatter command. Make those
  // writes visible before any transfer read from the logical member ranges.
  if (!impl.pre_copies.empty()) {
    const vk::MemoryBarrier producer_to_gather(
        vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite);
    command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer |
                                vk::PipelineStageFlagBits::eComputeShader,
                            vk::PipelineStageFlagBits::eTransfer, {},
                            producer_to_gather, {}, {});
  }
  if (impl.pre_copy_timing) {
    if (retained)
      impl.pre_copy_timing.adopt_retained_encoding();
    else if (replay)
      impl.pre_copy_timing.replay_begin(command);
    else
      impl.pre_copy_timing.encode_begin(command);
  }
  for (const auto &copy : impl.pre_copies)
    command.copyBuffer(copy.source, copy.destination, copy.region);
  if (impl.pre_copy_timing && !retained) {
    if (replay)
      impl.pre_copy_timing.replay_end(command);
    else
      impl.pre_copy_timing.encode_end(command);
  }
  // All host writes (including coherent invocation addresses) precede queue
  // submission, which publishes them to the device domain. Only earlier GPU
  // producers need dependencies here; a mapped metadata descriptor must not
  // add HOST writes to every activation dependency in a retained graph.
  const auto producer_stages = vk::PipelineStageFlagBits::eTransfer |
                               vk::PipelineStageFlagBits::eComputeShader;
  const auto producer_access = vk::AccessFlagBits::eTransferWrite |
                               vk::AccessFlagBits::eShaderWrite;
  // BDA operands can move between invocations. Preserve the existing global
  // write-to-read/write dependency without tying it to cached operand ranges.
  const vk::MemoryBarrier producer_to_compute(
      producer_access,
      vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
  command.pipelineBarrier(producer_stages,
                          vk::PipelineStageFlagBits::eComputeShader, {},
                          producer_to_compute, {}, {});
}

// Records the selected BDA pipeline, address arguments and dispatch. This is the
// compute body; it does not acquire resources or change command ownership.
void bind_dispatch_compute(PreparedSingleGpuFloat32Dispatch::Impl &impl,
                           vk::CommandBuffer command) {
  command.bindPipeline(vk::PipelineBindPoint::eCompute,
                       impl.pipeline->pipeline());
  command.pushConstants(impl.pipeline->pipeline_layout(),
                        vk::ShaderStageFlagBits::eCompute, 0,
                        impl.push_constants.size(), impl.push_constants.data());
}

void encode_dispatch_compute(PreparedSingleGpuFloat32Dispatch::Impl &impl,
                             vk::CommandBuffer command, bool replay,
                             bool retained) {
  bind_dispatch_compute(impl, command);
  if (retained)
    impl.dispatch.encode_retained(command);
  else if (replay)
    impl.dispatch.replay(command);
  else
    impl.dispatch.encode(command);
}

// Publishes the compute result and encodes current scatter ranges, preserving
// the standalone versus covering-fence dependency contract.
void encode_dispatch_outputs(PreparedSingleGpuFloat32Dispatch::Impl &impl,
                             vk::CommandBuffer command, bool replay,
                             bool retained, bool composed) {
  const auto kernel = impl.dispatch.record().kernel.id();
  const bool selection = kernel == VulkanKernelId::Float32Argmax ||
                         kernel == VulkanKernelId::IntegerSamplingCdf;
  const bool transfer = !impl.post_copies.empty() || !(composed && impl.evaluation_owned_fence);
  // A fence settles execution. A mapped token/status read additionally needs
  // shader writes to be made available to the host, including in retained
  // evaluation commands. Keep this dependency independent of operand addresses.
  if (selection || transfer) {
    vk::PipelineStageFlags consumers;
    vk::AccessFlags accesses;
    if (selection) {
      consumers |= vk::PipelineStageFlagBits::eHost;
      accesses |= vk::AccessFlagBits::eHostRead;
    }
    if (transfer) {
      consumers |= vk::PipelineStageFlagBits::eTransfer;
      accesses |= vk::AccessFlagBits::eTransferRead;
    }
    command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, consumers, {},
                            vk::MemoryBarrier(vk::AccessFlagBits::eShaderWrite, accesses),
                            {}, {});
  }
  if (transfer) {
    if (impl.post_copy_timing) {
      if (retained)
        impl.post_copy_timing.adopt_retained_encoding();
      else if (replay)
        impl.post_copy_timing.replay_begin(command);
      else
        impl.post_copy_timing.encode_begin(command);
    }
    for (const auto &copy : impl.post_copies)
      command.copyBuffer(copy.source, copy.destination, copy.region);
    if (impl.post_copy_timing && !retained) {
      if (replay)
        impl.post_copy_timing.replay_end(command);
      else
        impl.post_copy_timing.encode_end(command);
    }
  }
}

void encode_dispatch_command_body(PreparedSingleGpuFloat32Dispatch::Impl &impl,
                                  vk::CommandBuffer command, bool replay,
                                  bool retained, bool composed) {
  if (impl.during_command_pool_access)
    impl.during_command_pool_access(impl.command_pool_access_context);
  encode_dispatch_inputs(impl, command, replay, retained);
  encode_dispatch_compute(impl, command, replay, retained);
  encode_dispatch_outputs(impl, command, replay, retained, composed);
}

void encode_dispatch_command(PreparedSingleGpuFloat32Dispatch::Impl &impl,
                             vk::CommandBuffer command) {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::VulkanPreparationCommandRecording);
  command.begin(vk::CommandBufferBeginInfo(
      impl.reusable_command ? vk::CommandBufferUsageFlags{}
                            : vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
  encode_dispatch_command_body(impl, command, false, impl.reusable_command,
                               false);
  command.end();
  impl.command_encoded = true;
}

// Materializes a selected singleton in its pre-acquired command. No pipeline,
// descriptor, buffer, fence, or timestamp capacity is acquired at this
// boundary.
void ensure_dispatch_command(
    PreparedSingleGpuFloat32Dispatch::Impl &impl) noexcept {
  if (impl.command_encoded)
    return;
  try {
    if (impl.before_command_pool_access)
      impl.before_command_pool_access(impl.command_pool_access_context);
    auto access = impl.command.acquire_host_access();
    encode_dispatch_command(impl, access.command_buffer());
  } catch (...) {
    execution_invariant_fault();
  }
}

void prepare_dispatch_invocation(
    const PreparedSingleGpuFloat32Dispatch::Impl &physical,
    const VulkanKernelIdentity &kernel, VulkanDispatchWorkgroups groups,
    VulkanDispatchCorrelation correlation, PreparedVulkanDispatch &invocation,
    VulkanDeviceWorkload workload = {}) {
  VulkanDeviceOperationDetail detail;
  detail.workload = workload;
  detail.execution_unit = correlation.unit.unit_index;
  detail.cohort_members = 1;
  detail.producer_to_gather_barriers = physical.pre_copies.empty() ? 0 : 1;
  detail.producer_to_compute_barriers = 1;
  detail.compute_to_transfer_barriers =
      (!physical.post_copies.empty() || !physical.evaluation_owned_fence) ? 1
                                                                          : 0;
  if (prepare_vulkan_dispatch(physical.runtime, kernel, groups, correlation,
                              invocation, workload,
                              detail) != VulkanDispatchPrepareStatus::Prepared)
    throw std::length_error("M19.1 timestamp query capacity is occupied");
}

// Validates and retains BDA operands immediately. Logical packing candidates
// postpone encoding until physical selection; no descriptor set is acquired.
PreparedSingleGpuFloat32Dispatch make_dispatch(
    std::shared_ptr<VulkanRuntime> runtime,
    std::span<const std::uint32_t> shader_words,
    std::vector<VulkanDeviceBuffer> retained_buffers,
    std::span<const vk::DescriptorBufferInfo> buffer_infos,
    std::span<const std::byte> push_constants, VulkanKernelId kernel,
    VulkanDispatchWorkgroups groups, VulkanDispatchCorrelation correlation,
    std::span<const PendingBufferCopy> pre_copies = {},
    std::span<const PendingBufferCopy> post_copies = {},
    VulkanDeviceWorkload workload = {},
    VulkanComputePipelineVariant pipeline_variant =
        VulkanComputePipelineVariant::Canonical,
    bool time_device_copies = false, bool logical_packing_candidate = false,
    bool defer_initial_command_recording = false,
    std::span<const VulkanComputeSpecializationConstant> specialization = {}) {
  std::optional<ExecutionDiagnosticTimingScope> object_timing(
      std::in_place,
      ExecutionDiagnosticStage::VulkanPreparationObjectConstruction);
  auto impl = std::make_unique<PreparedSingleGpuFloat32Dispatch::Impl>();
  impl->runtime = std::move(runtime);
  impl->logical_packing_candidate = logical_packing_candidate;
  impl->retained_buffers = std::move(retained_buffers);
  impl->push_constants.assign(push_constants.begin(), push_constants.end());
  impl->pre_copies.assign(pre_copies.begin(), pre_copies.end());
  impl->post_copies.assign(post_copies.begin(), post_copies.end());
  impl->evaluation_owned_fence = correlation.evaluation_owned_fence;
  object_timing.reset();
  if (correlation.command_generation == 0)
    correlation.command_generation = impl->runtime->next_command_generation();
  const auto packed_input_copy_id = vulkan_packed_member_copy_operation_id(
      static_cast<std::uint32_t>(kernel), false);
  const auto packed_output_copy_id = vulkan_packed_member_copy_operation_id(
      static_cast<std::uint32_t>(kernel), true);
  const auto copy_detail = [&](std::span<const PendingBufferCopy> copies,
                               bool output) {
    std::size_t bytes = 0;
    for (const auto &copy : copies)
      bytes = checked_add(bytes, static_cast<std::size_t>(copy.region.size),
                          "packed Vulkan copy bytes overflow");
    VulkanDeviceWorkload copy_workload;
    copy_workload.rows = workload.rows;
    if (output)
      copy_workload.output_bytes = bytes;
    else
      copy_workload.input_bytes = bytes;
    VulkanDeviceOperationDetail detail{
        copy_workload, 0, 0, 0, correlation.unit.unit_index, 0, copies.size()};
    detail.copy_regions = copies.size();
    detail.transfer_bytes = bytes;
    for (const auto &copy : copies)
      detail.transfer_range_fingerprint = vulkan_transfer_range_fingerprint(
          detail.transfer_range_fingerprint, copy.source_storage_identity,
          copy.region.srcOffset, copy.destination_storage_identity,
          copy.region.dstOffset, copy.region.size);
    if (!copies.empty()) {
      detail.first_source_storage_identity =
          copies.front().source_storage_identity;
      detail.first_source_offset_bytes = copies.front().region.srcOffset;
      detail.first_destination_storage_identity =
          copies.front().destination_storage_identity;
      detail.first_destination_offset_bytes = copies.front().region.dstOffset;
    }
    return detail;
  };

  const auto push_constant_bytes =
      checked::try_narrow<std::uint32_t>(push_constants.size());
  if (!push_constant_bytes)
    throw std::length_error("Vulkan compute pipeline layout is too large");
  const auto &kernel_identity =
      kernel == VulkanKernelId::PreparedFloat32Gemm
          ? vulkan_gemm_kernel_identity(PhysicalGemmKernelFamily::VulkanFloat32,
                                        1)
          : vulkan_kernel_identity(kernel);
  {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanPreparationResourceAcquisition);
    // Every caller uses physical-storage-buffer pointers. Table-size metadata
    // must not create descriptor layouts or split otherwise identical pipelines.
    std::vector<VulkanComputeSpecializationConstant> bda_specialization;
    bda_specialization.reserve(specialization.size());
    for (const auto &constant : specialization)
      if (constant.id() != 10)
        bda_specialization.push_back(constant);
    impl->pipeline = impl->runtime->acquire_compute_pipeline(
        kernel_identity, pipeline_variant, shader_words,
        std::span<const std::uint32_t>{}, push_constant_bytes.value(), 0,
        bda_specialization, 0);
    for (const auto &info : buffer_infos) {
      const auto found = std::find_if(
          impl->retained_buffers.begin(), impl->retained_buffers.end(),
          [&](const VulkanDeviceBuffer &buffer) {
            return buffer.is_valid() && buffer.buffer() == info.buffer;
          });
      if (found == impl->retained_buffers.end())
        throw std::logic_error("Vulkan descriptor buffer is not retained");
    }
    if (!correlation.evaluation_owned_fence)
      impl->command = impl->runtime->acquire_command_buffer();
    if (!correlation.evaluation_owned_fence)
      impl->fence = impl->runtime->acquire_deferred_fence();
    if (time_device_copies && !impl->pre_copies.empty() &&
        prepare_vulkan_copy_timing(
            impl->runtime,
            {VulkanDeviceOperationKind::DeviceToDeviceCopy,
             packed_input_copy_id, 1},
            correlation.command_generation, impl->pre_copy_timing,
            copy_detail(impl->pre_copies, false)) !=
            VulkanDispatchPrepareStatus::Prepared)
      throw std::length_error(
          "packed input copy timestamp capacity is occupied");
    prepare_dispatch_invocation(*impl, kernel_identity, groups, correlation,
                                impl->dispatch, workload);
    if (time_device_copies && !impl->post_copies.empty() &&
        prepare_vulkan_copy_timing(
            impl->runtime,
            {VulkanDeviceOperationKind::DeviceToDeviceCopy,
             packed_output_copy_id, 1},
            correlation.command_generation, impl->post_copy_timing,
            copy_detail(impl->post_copies, true)) !=
            VulkanDispatchPrepareStatus::Prepared)
      throw std::length_error(
          "packed output copy timestamp capacity is occupied");
  }

  try {
    if (!correlation.evaluation_owned_fence && !logical_packing_candidate &&
        !defer_initial_command_recording) {
      auto access = impl->command.acquire_host_access();
      encode_dispatch_command(*impl, access.command_buffer());
    }
  } catch (...) {
    impl->dispatch.cancel_before_submission();
    throw;
  }
  return PreparedSingleGpuFloat32Dispatch(std::move(impl));
}

std::shared_ptr<VulkanRuntime> common_runtime(const VulkanBufferSlice &first,
                                              const VulkanBufferSlice &last) {
  if (!first.buffer.is_valid() || !last.buffer.is_valid() ||
      !first.buffer.runtime() || first.place != last.place ||
      !first.place.is_gpu() || !first.place.is_local_only() ||
      first.buffer.runtime() != last.buffer.runtime())
    throw std::invalid_argument("M19.1 buffers require one exact GPU runtime");
  return first.buffer.runtime();
}

} // namespace

PreparedSingleGpuFloat32Dispatch
detail::prepare_single_gpu_float32_internal_shader(
    const SingleGpuFloat32InternalShaderDispatchSpec &spec,
    const SingleGpuFloat32InternalShaderInvocation *invocation_spec) {
  if (invocation_spec && invocation_spec->shader_words.empty())
    throw std::invalid_argument("internal invocation requires BDA shader arguments");
  if (!spec.runtime || spec.shader_words.empty() || spec.operands.empty() ||
      spec.push_constants.empty() ||
      spec.kernel == static_cast<VulkanKernelId>(0) || spec.groups.x == 0 ||
      spec.groups.y == 0 || spec.groups.z == 0)
    throw std::invalid_argument("internal Vulkan shader dispatch is invalid");
  const auto &capability = spec.runtime->capability_snapshot();
  if (spec.groups.x > capability.max_workgroup_count_x ||
      spec.groups.y > capability.max_workgroup_count_y ||
      spec.groups.z > capability.max_workgroup_count_z)
    throw std::invalid_argument(
        "internal Vulkan shader dispatch exceeds device limits");
  std::vector<VulkanDeviceBuffer> retained;
  retained.reserve(spec.operands.size());
  for (std::size_t index = 0; index < spec.operands.size(); ++index) {
    auto operand = spec.operands[index];

    if (!operand.buffer.is_valid() ||
        operand.place != spec.runtime->place() ||
        operand.buffer.place() != spec.runtime->place() ||
        operand.buffer.runtime() != spec.runtime ||
        !(operand.buffer.usage() &
          vk::BufferUsageFlagBits::eStorageBuffer) ||
        operand.size_bytes == 0 ||
        operand.offset_bytes > operand.buffer.size() ||
        operand.size_bytes >
            operand.buffer.size() - operand.offset_bytes)
      throw std::invalid_argument(
          "internal Vulkan shader operand is invalid: kernel=" +
          std::to_string(static_cast<unsigned>(spec.kernel)) +
          " operand=" + std::to_string(index) +
          " offset=" + std::to_string(operand.offset_bytes) +
          " bytes=" + std::to_string(operand.size_bytes));
    retained.push_back(operand.buffer);
  }
  std::vector<std::byte> push;
  std::span<const std::byte> active_push = spec.push_constants;
  auto shader = spec.shader_words;
  auto variant = spec.pipeline_variant;
  if (invocation_spec) {
    const auto &args = *invocation_spec;
    if (args.invocation_root) {
      const auto &root = *args.invocation_root;
      validate_invocation_argument_root(root, spec.runtime);
      if (overlaps(root, sizeof(vk::DeviceAddress), args.bank, args.bank.size_bytes))
        throw std::invalid_argument("internal shader root aliases its frame");
      for (const auto &operand : spec.operands)
        if (overlaps(root, sizeof(vk::DeviceAddress), operand, operand.size_bytes))
          throw std::invalid_argument("internal shader root aliases an operand");
      for (const auto &operand : args.operands)
        if (overlaps(root, sizeof(vk::DeviceAddress), operand.slice,
                     operand.slice.size_bytes))
          throw std::invalid_argument("internal shader root aliases an operand");
    }
    push.assign(spec.push_constants.begin(), spec.push_constants.end());
    active_push = push;

    validate_invocation_argument_bank(args.bank, spec.runtime,
                                      args.operands.size());
    for (const auto &operand : spec.operands)
      if (overlaps(args.bank, args.bank.size_bytes, operand,
                   operand.size_bytes))
        throw std::invalid_argument(
            "internal fixed shader argument bank aliases an operand");
    if (args.argument_push_offset > push.size() ||
        sizeof(VulkanBufferInvocationAddress) >
            push.size() - args.argument_push_offset)
      throw std::invalid_argument(
          "internal fixed shader argument pointer is absent");
    for (const auto &operand : args.operands) {
      validate_vulkan_operand_slice(
          operand.slice, spec.runtime->place(), operand.slice.size_bytes,
          operand.element_bytes, "invalid internal fixed shader operand");
      if (operand.slice.buffer.runtime() != spec.runtime ||
          !operand.windows.empty() ||
          overlaps(args.bank, args.bank.size_bytes, operand.slice,
                   operand.slice.size_bytes))
        throw std::invalid_argument(
            "internal fixed shader operand or bank is invalid");
    }

    const auto &recorded_root =
        args.invocation_root ? *args.invocation_root : args.bank;
    const auto root = recorded_root.buffer.device_address() +
                      recorded_root.offset_bytes;
    std::memcpy(push.data() + args.argument_push_offset, &root,
                sizeof(root));
    std::vector<VulkanBufferSlice> operands;
    operands.reserve(args.operands.size());
    for (const auto &operand : args.operands)
      operands.push_back(operand.slice);
    write_invocation_device_addresses(args.bank, operands);

    retained.push_back(args.bank.buffer);
    shader = args.shader_words;
    variant = args.pipeline_variant == VulkanComputePipelineVariant::HistoryCheckpoint
        ? VulkanComputePipelineVariant::InvocationHistoryCheckpoint
        : static_cast<VulkanComputePipelineVariant>(
              static_cast<std::uint32_t>(args.pipeline_variant) + 0x100);
  }
  const std::array specialization{VulkanComputeSpecializationConstant(
      12, invocation_spec && invocation_spec->invocation_root ? 1u : 0u)};
  auto prepared = make_dispatch(
      spec.runtime, shader, std::move(retained), {}, active_push,
      spec.kernel, spec.groups, spec.correlation, {}, {}, spec.workload,
      variant, false, false, invocation_spec != nullptr, specialization);
  if (invocation_spec) {
    prepared.impl_->invocation_root = invocation_spec->invocation_root;
    prepared.impl_->install_fixed_invocation(invocation_spec->bank);

  }
  prepared.impl_->observation = spec.observation;
  prepared.impl_->observation.kernel = spec.kernel;
  prepared.impl_->observation.descriptor_sets = 0;
  prepared.impl_->observation.descriptors = 0;
  prepared.impl_->observation.shared_fixed_descriptor_table = false;
  // Buffer retention is not a physical GEMM claim. The arithmetic owner
  // supplies any claim/member demand; this boundary adds only resources that
  // it actually acquired while preparing the raw shader dispatch.
  prepared.impl_->observation.timestamp_query_reserved =
      prepared.record().timestamp_query_slot.has_value();
  prepared.impl_->observation.execution_authority_active = true;
  return prepared;
}

PreparedSingleGpuFloat32Dispatch::PreparedSingleGpuFloat32Dispatch() noexcept =
    default;
PreparedSingleGpuFloat32Dispatch::PreparedSingleGpuFloat32Dispatch(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

PreparedSingleGpuFloat32CopyBatch::
    PreparedSingleGpuFloat32CopyBatch() noexcept = default;
PreparedSingleGpuFloat32CopyBatch::PreparedSingleGpuFloat32CopyBatch(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
PreparedSingleGpuFloat32CopyBatch::PreparedSingleGpuFloat32CopyBatch(
    PreparedSingleGpuFloat32CopyBatch &&) noexcept = default;
PreparedSingleGpuFloat32CopyBatch &PreparedSingleGpuFloat32CopyBatch::operator=(
    PreparedSingleGpuFloat32CopyBatch &&other) noexcept {
  if (impl_)
    execution_invariant_fault();
  impl_ = std::move(other.impl_);
  return *this;
}
PreparedSingleGpuFloat32CopyBatch::~PreparedSingleGpuFloat32CopyBatch() {
  if (impl_)
    discard();
}
PreparedSingleGpuFloat32CopyBatch::operator bool() const noexcept {
  return static_cast<bool>(impl_);
}
std::size_t PreparedSingleGpuFloat32CopyBatch::copy_count() const noexcept {
  // Physical copy/compute commands, including address-window dispatch splits.
  return impl_ ? impl_->movement_commands : 0;
}
std::size_t PreparedSingleGpuFloat32CopyBatch::copy_bytes() const noexcept {
  return impl_ ? impl_->bytes : 0;
}
std::size_t PreparedSingleGpuFloat32CopyBatch::barrier_count() const noexcept {
  return impl_ ? impl_->recorded_barriers : 0;
}
std::size_t
PreparedSingleGpuFloat32CopyBatch::additional_copy_regions() const noexcept {
  return impl_ ? impl_->additional_copy_regions : 0;
}
std::size_t PreparedSingleGpuFloat32CopyBatch::band_dispatches() const noexcept {
  return impl_ ? impl_->bands.size() : 0;
}
std::size_t PreparedSingleGpuFloat32CopyBatch::vector_records() const noexcept {
  return impl_ ? impl_->vector_records : 0;
}
std::size_t PreparedSingleGpuFloat32CopyBatch::chain_dispatches() const noexcept {
  return impl_ ? impl_->chains.size() : 0;
}
std::size_t PreparedSingleGpuFloat32CopyBatch::chained_regions() const noexcept {
  return impl_ ? impl_->chained_regions : 0;
}
void PreparedSingleGpuFloat32CopyBatch::submit() noexcept {
  if (!impl_)
    process_fatal_invariant("missing Vulkan copy batch at submission");
  if (impl_->submitted)
    impl_->fault("Vulkan copy batch submitted twice");
  try {
    const auto command = impl_->command.submission_handle();
    impl_->command.mark_submitted();
    {
      std::lock_guard lock(impl_->runtime->queue_mutex());
      impl_->runtime->reset_fence_for_submission(impl_->fence);
      impl_->queue_submission =
          impl_->runtime->prepare_queue_submission_locked(*impl_->fence);
      impl_->runtime->submit_compute_queue(vk::SubmitInfo({}, {}, command),
                                           *impl_->fence);
      impl_->runtime->finish_queue_submission_locked(impl_->queue_submission);
    }
    impl_->submitted = true;
  } catch (...) {
    impl_->fault("Vulkan copy batch submission failed");
  }
}
bool PreparedSingleGpuFloat32CopyBatch::ready_for_composed_batch(
    const std::shared_ptr<VulkanRuntime> &runtime) const noexcept {
  return impl_ && !impl_->submitted && runtime && impl_->runtime == runtime;
}
vk::CommandBuffer
PreparedSingleGpuFloat32CopyBatch::command_for_composed_batch() const noexcept {
  if (!impl_ || impl_->submitted)
    execution_invariant_fault();
  return impl_->command.submission_handle();
}
void PreparedSingleGpuFloat32CopyBatch::replay_into_composed_command(
    vk::CommandBuffer command) noexcept {
  if (!impl_ || impl_->submitted || !command)
    execution_invariant_fault();
  try {
    encode_body(*impl_, command);
  } catch (...) {
    execution_invariant_fault();
  }
}
void PreparedSingleGpuFloat32CopyBatch::
    mark_composed_batch_command_pending() noexcept {
  if (!impl_ || impl_->submitted)
    execution_invariant_fault();
  impl_->command.mark_submitted();
}
void PreparedSingleGpuFloat32CopyBatch::mark_composed_batch_submitted(
    const VulkanQueueSubmissionIdentity &submission) noexcept {
  if (!impl_ || impl_->submitted || !submission)
    execution_invariant_fault();
  impl_->queue_submission = submission;
  impl_->submitted = true;
}
void PreparedSingleGpuFloat32CopyBatch::mark_replayed_composed_batch_submitted(
    const VulkanQueueSubmissionIdentity &submission) noexcept {
  if (!impl_ || impl_->submitted || !submission)
    execution_invariant_fault();
  impl_->queue_submission = submission;
  impl_->submitted = true;
}
void PreparedSingleGpuFloat32CopyBatch::complete() noexcept {
  if (!impl_)
    process_fatal_invariant("missing Vulkan copy batch at completion");
  if (!impl_->submitted)
    impl_->fault("Vulkan copy batch completion precedes submission");
  try {
    if (!impl_->runtime->wait_for_queue_submission(
            impl_->queue_submission,
            ExecutionDiagnosticFenceRole::BufferCopy, impl_->movement_commands, 0))
      impl_->fault("Vulkan copy batch completion authority missing");
    impl_->command.mark_settled();
  } catch (...) {
    impl_->fault("Vulkan copy batch fence wait or settlement failed");
  }
  impl_.reset();
}
void PreparedSingleGpuFloat32CopyBatch::complete_covered(
    const VulkanQueueCompletionAuthority &covering_completion) noexcept {
  if (!impl_ || !impl_->submitted ||
      !covering_completion.covers(impl_->queue_submission))
    execution_invariant_fault();
  impl_->command.mark_settled();
  impl_.reset();
}
void PreparedSingleGpuFloat32CopyBatch::complete_replayed_covered(
    const VulkanQueueCompletionAuthority &covering_completion) noexcept {
  if (!impl_ || !impl_->submitted ||
      !covering_completion.covers(impl_->queue_submission))
    execution_invariant_fault();
  impl_.reset();
}
void PreparedSingleGpuFloat32CopyBatch::execute() noexcept {
  submit();
  complete();
}
void PreparedSingleGpuFloat32CopyBatch::discard() noexcept {
  if (!impl_ || impl_->submitted)
    execution_invariant_fault();
  impl_.reset();
}

namespace {

// Mesa ISL searches for factors of the linear surface's element count.
// Make each bulk length divisible by one full-width row at the smallest
// element size, 1 byte, and by a usable height at every width up to 16 bytes.
// A bulk region then has a 2D solution with no more than 16,384 candidate
// heights. The remainder is small enough for the driver's ordinary search.
void append_anv_copy_regions(const vk::BufferCopy &copy,
                            std::vector<vk::BufferCopy> &regions) {
  constexpr vk::DeviceSize max_surface_dimension = 16'384;
  constexpr vk::DeviceSize largest_element_bytes = 16;
  constexpr vk::DeviceSize length_alignment = 64 * 1024;
  const auto element_bytes = vk::DeviceSize{1} << std::countr_zero(
      copy.srcOffset | copy.dstOffset | largest_element_bytes);
  const auto max_bulk_bytes = max_surface_dimension *
      std::min(length_alignment, max_surface_dimension * element_bytes);
  const auto bulk_bytes = copy.size - copy.size % length_alignment;
  if (bulk_bytes == 0 || (bulk_bytes == copy.size && copy.size <= max_bulk_bytes))
    return;
  // The original ranges have been validated and do not overlap. Splitting
  // their corresponding subranges preserves dependencies and byte traffic.
  for (vk::DeviceSize offset = 0; offset < copy.size;) {
    const auto bytes = offset < bulk_bytes
        ? std::min(max_bulk_bytes, bulk_bytes - offset)
        : copy.size - offset;
    regions.emplace_back(copy.srcOffset + offset, copy.dstOffset + offset, bytes);
    offset += bytes;
  }
}

} // namespace

// Keep a short scalar tail separate from the aligned bulk. Both pieces
// retain the original hazard boundary and share one Vulkan copy command.
void relocation::append_copy_regions(vk::BufferCopy copy, bool intel,
                                     std::vector<vk::BufferCopy> &regions) {
  constexpr vk::DeviceSize limit = 2ull << 30;
  while (copy.size) {
    auto bytes = std::min(copy.size, limit);
    if (bytes >= 16)
      bytes -= bytes % 16;
    const vk::BufferCopy region(copy.srcOffset, copy.dstOffset, bytes);
    const auto before = regions.size();
    if (intel)
      append_anv_copy_regions(region, regions);
    if (regions.size() == before)
      regions.push_back(region);
    copy.srcOffset += bytes;
    copy.dstOffset += bytes;
    copy.size -= bytes;
  }
}

PreparedSingleGpuFloat32CopyBatch prepare_compressed_relocation(
    const CompressedRelocation &plan, const CompressedRelocationPartition &p,
    std::span<const VulkanBufferSlice> backings, const VulkanBufferSlice &scratch,
    std::size_t *metadata_bytes, vk::QueryPool measurement) {
  if (metadata_bytes)
    *metadata_bytes = 0;
  if (!plan.writes)
    return {};
  if (plan.unit != sizeof(std::uint32_t))
    throw std::invalid_argument("compressed Vulkan relocation requires four-byte units");

  using Index = CompressedRelocation::Index;
  using Range = std::pair<Index, Index>;
  if (plan.backings.front().buffer_id >= backings.size())
    throw std::invalid_argument("compressed relocation has an unknown backing");
  const auto runtime = backings[plan.backings.front().buffer_id].buffer.runtime();
  if (!runtime || !runtime->capability_snapshot().shader_int64)
    throw std::invalid_argument("compressed relocation requires Vulkan shaderInt64");

  auto impl = std::make_unique<PreparedSingleGpuFloat32CopyBatch::Impl>();
  impl->runtime = runtime;
  std::vector<Range> backing_addresses;
  backing_addresses.reserve(plan.backings.size());
  for (const auto &b : plan.backings) {
    if (b.buffer_id >= backings.size())
      throw std::invalid_argument("compressed relocation has an unknown backing");
    const auto &slice = backings[b.buffer_id];
    validate_slice(slice, runtime->place(), slice.size_bytes, "invalid compressed relocation backing");
    if (slice.buffer.runtime() != runtime || !slice.buffer.device_address())
      throw std::invalid_argument("compressed relocation backing lacks a local device address");
    const auto start = checked_add(slice.buffer.device_address(), slice.offset_bytes,
                                   "compressed relocation address overflows");
    backing_addresses.emplace_back(start, checked_add(start, slice.size_bytes,
                                                       "compressed relocation address overflows"));
    impl->retained_buffers.push_back(slice.buffer);
  }
  Index scratch_address = 0;
  if (p.peak_scratch_units()) {
    const auto bytes = checked_multiply(p.peak_scratch_units(), plan.unit, "compressed scratch overflows");
    validate_slice(scratch, runtime->place(), scratch.size_bytes, "invalid compressed relocation scratch");
    if (scratch.buffer.runtime() != runtime || !scratch.buffer.device_address() || bytes > scratch.size_bytes)
      throw std::invalid_argument("compressed relocation scratch lacks a local device address");
    scratch_address = checked_add(scratch.buffer.device_address(), scratch.offset_bytes,
                                  "compressed scratch address overflows");
    backing_addresses.emplace_back(scratch_address, checked_add(scratch_address, bytes,
                                                               "compressed scratch address overflows"));
    impl->retained_buffers.push_back(scratch.buffer);
  }
  std::ranges::sort(backing_addresses);
  for (std::size_t i = 1; i < backing_addresses.size(); ++i)
    if (backing_addresses[i - 1].second > backing_addresses[i].first)
      throw std::invalid_argument("compressed relocation backings alias");

  // The host-written address table follows the batch through its fence.
  const auto upload_metadata = [&](std::span<const Index> metadata) {
    const auto bytes = checked_multiply(metadata.size(), sizeof(Index), "compressed metadata overflows");
    auto storage = runtime->create_buffer(bytes, vk::BufferUsageFlagBits::eStorageBuffer,
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    const auto address = storage.device_address();
    if (!address || address % alignof(Index))
      throw std::runtime_error("compressed relocation metadata lacks an aligned Vulkan address");
    storage.upload(metadata.data(), bytes);
    if (metadata_bytes)
      *metadata_bytes = bytes;
    impl->retained_buffers.push_back(std::move(storage));

    return address;
  };

  // The ordered compiler reserves the low scratch range through its last
  // restore. Move boundary saves use only the disjoint upper slice. Waves
  // can reuse the entire grant before the later cursor dispatch.
  if (!p.waves.empty() || p.ordered()) {
    if (p.ordered() && (!p.waves.empty() || p.segments || p.scratch ||
                        p.program.calls != p.program.transfers.size()))
      throw std::logic_error("compressed relocation mixes incompatible schedules");
    const auto reserved = checked_multiply(p.program.peak, plan.unit, "snapshot size overflows");
    const auto tile_address = checked_add(scratch_address, reserved, "Move scratch overflows");
    const bool intel = runtime->uses_intel_mesa_driver();
    CopyBatchHazards hazards;
    Index managed = 0, saved = 0, tiled = 0;
    impl->split_region_boundaries.push_back(0);
    using Transfer = CompressedRelocationPartition::Transfer;
    relocation::BandTable table;
    const auto emit = [&](relocation::BandDispatch args) {
      impl->bands.push_back(args);
      impl->barrier_before.push_back(!impl->copies.empty());
      impl->copies.emplace_back().band = impl->bands.size();
      impl->split_region_boundaries.push_back(impl->split_regions.size());
    };
    const auto operands = [&](const Transfer &region) {
      const auto endpoint = [&](VulkanKvPageLocation at, bool temporary,
                                vk::BufferUsageFlagBits usage) {
        if ((!temporary && at.buffer_id >= backings.size()) || (temporary && at.buffer_id))
          throw std::invalid_argument("compressed transfer has an unknown backing");
        auto slice = temporary ? scratch : backings[at.buffer_id];
        const auto extent = temporary ? reserved : slice.size_bytes;
        if (!region.bytes || region.bytes % plan.unit || at.byte_offset > extent ||
            region.bytes > extent - at.byte_offset)
          throw std::invalid_argument("compressed transfer exceeds its granted backing");
        slice.offset_bytes += at.byte_offset;
        slice.size_bytes = region.bytes;
        validate_slice(slice, runtime->place(), region.bytes, "invalid compressed operand", usage);
        return slice;
      };
      if (!region.destination_is_scratch && !plan.permits_write(region.destination, region.bytes))
        throw std::logic_error("compressed transfer leaves the requested destinations");
      const auto src = endpoint(region.source, region.source_is_scratch,
                                vk::BufferUsageFlagBits::eTransferSrc);
      const auto dst = endpoint(region.destination, region.destination_is_scratch,
                                vk::BufferUsageFlagBits::eTransferDst);
      const auto words = region.bytes / plan.unit;
      auto &counter = region.destination_is_scratch ? saved : managed;
      counter = checked_add(counter, words, "compressed transfer total overflows");
      return std::pair{src, dst};
    };
    const auto append = [&](const Transfer &region, bool wave_boundary) {
      const auto [src, dst] = operands(region);
      const auto words = region.bytes / plan.unit;
      const bool overlap = region.overlapping();
      // A wave has already proved independence. Ordered programs additionally
      // need dependencies between saves, consumers and successive lifetimes.
      bool barrier = wave_boundary;
      if (p.bands)
        barrier = !impl->copies.empty();
      else if (p.ordered())
        barrier = hazards.append({src, dst}, nullptr, overlap);
      const bool after_chain = !impl->copies.empty() && impl->copies.back().chain;
      impl->barrier_before.push_back(barrier || after_chain);
      impl->copies.push_back({src.buffer.buffer(), dst.buffer.buffer(),
                              {src.offset_bytes, dst.offset_bytes, region.bytes}});
      if (overlap) {
        const auto delta = (std::max(src.offset_bytes, dst.offset_bytes) -
                            std::min(src.offset_bytes, dst.offset_bytes)) / plan.unit;
        if (src.buffer.buffer() != dst.buffer.buffer() || !delta || delta >= words ||
            (region.tile_words && (region.tile_words <= delta || region.tile_words >= words)))
          throw std::logic_error("invalid overlapping Move geometry");
        if (region.tile_words) {
          const auto heads = (words - 1) / region.tile_words * delta;
          if (heads > p.tile_peak)
            throw std::logic_error("Move exceeds its tile scratch");
          tiled = checked_add(tiled, heads, "Move traffic overflows");
        }
        auto &copy = impl->copies.back();
        auto &args = copy.memmove.emplace(RelocationMemmoveArguments{
            src.buffer.device_address() + src.offset_bytes,
            dst.buffer.device_address() + dst.offset_bytes,
            tile_address, words, delta, region.tile_words, 0});
        // Few independent residues leave a workgroup idle. Stream one
        // ordered tile without a boundary save in this case.
        if (!args.tile && args.delta < 128 && words >= relocation::tile_units)
          args.tile = words;
        const bool saves = args.tile && args.tile < words;
        copy.vectorized = (args.tile || (intel && delta >= min_vector_words)) &&
                          aligned16(args.source | args.destination | (saves ? tile_address : 0)) &&
                          ((words | delta | args.tile) % 4 == 0);
        if (copy.vectorized) {
          ++impl->vector_records;
          args.words /= 4;
          args.delta /= 4;
          args.tile /= 4;
        }
        auto &pipeline = impl->memmove_pipelines[copy.vectorized];
        if (!pipeline) {
          const auto shader = copy.vectorized ? std::span<const std::uint32_t>(k_relocation_memmove_quad_spv)
                                             : std::span<const std::uint32_t>(kRelocationMemmoveSpv);
          pipeline = runtime->acquire_compute_pipeline(
              vulkan_kernel_identity(VulkanKernelId::RelocationMemmove),
              VulkanComputePipelineVariant::Canonical, shader, 0,
              sizeof(RelocationMemmoveArguments), copy.vectorized ? 4 : 0);
        }
      } else {
        const auto before = impl->split_regions.size();
        relocation::append_copy_regions(impl->copies.back().region, intel, impl->split_regions);
        impl->additional_copy_regions += impl->split_regions.size() - before - 1;
      }
      impl->split_region_boundaries.push_back(impl->split_regions.size());
    };
    // Read all addresses through the same grant validation as native copies.
    // The rotation omits both scratch endpoints and closes on the old head.
    Index elided = 0;
    const auto append_group = [&](std::span<const Transfer> group, bool boundary) {
      const auto &first = group.front();
      if (first.overlapping() && group.size() != 1)
        throw std::logic_error("relocation Move entered a chain");
      if (first.overlapping() || (!p.bands && group.size() == 1)) {
        table.flush(emit);
        append(first, boundary);
        return;
      }
      std::array<Index, relocation::max_rotation_links + 2> addresses;
      std::size_t count = 0;
      for (const auto &link : group) {
        const auto [src, dst] = operands(link);
        if (!count)
          addresses[count++] = dst.buffer.device_address() + dst.offset_bytes;
        else if (link.bytes != first.bytes ||
                 addresses[count - 1] != dst.buffer.device_address() + dst.offset_bytes)
          throw std::logic_error("compressed chain store differs from its checked destination");
        addresses[count++] = src.buffer.device_address() + src.offset_bytes;
      }
      const auto words = first.bytes / plan.unit;
      auto list = std::span<Index>(addresses).first(count);
      if (first.register_rotation) {
        if (!p.bands || !first.destination_is_scratch || count < 4 || list.front() != list.back())
          throw std::logic_error("invalid relocation register rotation");
        list = list.subspan(1);
        list.back() = list.front();
        elided += words;
      }
      if (p.bands) {
        table.append(list, words, first.register_rotation, !p.ordered(), emit);
        return;
      }
      const bool vector = words >= min_vector_words && words % 4 == 0 &&
                          std::ranges::all_of(list, aligned16);
      auto &pipeline = impl->chain_pipelines[vector];
      if (!pipeline) {
        const auto shader = vector ? std::span<const std::uint32_t>(k_relocation_chain_quad_spv)
                                   : std::span<const std::uint32_t>(kRelocationChainSpv);
        pipeline = runtime->acquire_compute_pipeline(
            vulkan_kernel_identity(VulkanKernelId::RelocationChain),
            VulkanComputePipelineVariant::Canonical, shader, 0,
            sizeof(RelocationChainArguments), vector ? 4 : 0);
      }
      auto &args = impl->chains.emplace_back();
      args.words = static_cast<std::uint32_t>(vector ? words / 4 : words);
      args.count = static_cast<std::uint32_t>(group.size());
      std::ranges::copy(list, args.address.begin());
      impl->barrier_before.push_back(!impl->copies.empty());
      impl->copies.emplace_back().chain = impl->chains.size();
      impl->copies.back().vectorized = vector;
      impl->vector_records += vector;
      impl->chained_regions += group.size();
      impl->split_region_boundaries.push_back(impl->split_regions.size());
    };
    for (const auto &wave : p.waves) {
      bool boundary = !impl->copies.empty();
      for (const auto &region : wave) {
        append_group({&region, 1}, boundary);
        boundary = false;
      }
      table.flush(emit);
    }
    auto pending = std::span(p.program.transfers);
    while (!pending.empty()) {
      const auto count = pending.front().chain_length;
      const auto limit = pending.front().register_rotation ? relocation::max_rotation_links + 1
                                                           : relocation::max_chain_links;
      if (!count || count > limit || count > pending.size())
        throw std::logic_error("invalid ordered relocation chain length");
      append_group(pending.first(count), false);
      pending = pending.subspan(count);
    }
    table.flush(emit);
    if (!impl->bands.empty()) {
      impl->vector_records += table.vector_records;
      const auto address = upload_metadata(table.data);
      for (auto &args : impl->bands)
        args.table = address;
      const auto id = p.ordered() ? VulkanKernelId::RelocationBands : VulkanKernelId::RelocationWave;
      const std::span<const std::uint32_t> shader = p.ordered()
          ? std::span<const std::uint32_t>(k_relocation_bands_spv)
          : std::span<const std::uint32_t>(k_relocation_wave_spv);
      impl->band_pipeline = runtime->acquire_compute_pipeline(
          vulkan_kernel_identity(id), VulkanComputePipelineVariant::Canonical,
          shader, 0, sizeof(relocation::BandDispatch));
    }
    if ((!p.bands && (impl->chains.size() != p.program.chain_dispatches ||
                      impl->chained_regions != p.program.chained_regions)) ||
        elided != p.elided_saves ||
        managed != p.wave_units + p.program.managed || saved != p.program.saved ||
        tiled != p.tile_saves || (p.ordered() && managed != plan.writes + p.provisional))
      throw std::logic_error("compressed transfer traffic differs from selected plan");

    // Preserve the Intel Mesa per-copy encoding. Other drivers may share
    // a command only within one hazard-free run on the same buffer pair.
    impl->grouped_ends.resize(impl->copies.size());
    for (std::size_t first = 0; first < impl->copies.size();) {
      const auto &key = impl->copies[first];
      auto next = first + 1;
      while (!intel && !key.memmove && !key.chain && !key.band && next < impl->copies.size() &&
             !impl->barrier_before[next] && !impl->copies[next].memmove &&
             impl->copies[next].source == key.source && impl->copies[next].destination == key.destination)
        ++next;
      impl->grouped_ends[first] = next;
      const bool staged = key.memmove && key.memmove->tile && key.memmove->tile < key.memmove->words;
      impl->movement_commands += staged ? 2 : 1;
      first = next;
    }
  }

  impl->bytes = checked_multiply(checked_add(plan.writes, p.extra_write_units(),
      "compressed write count overflows"), plan.unit, "compressed byte count overflows");
  if (p.segments) {
    const auto to_device = [&](Index logical, Index units, bool written) {
      const auto location = plan.location(logical);
      const auto &slice = backings[location.buffer_id];
      const auto bytes = checked_multiply(units, plan.unit, "compressed move size overflows");
      if (location.byte_offset > slice.size_bytes || bytes > slice.size_bytes - location.byte_offset)
        throw std::invalid_argument("compressed relocation leaves its granted backing");
      if (written && !plan.permits_write(location, bytes))
        throw std::logic_error("compressed DAG leaves the requested destinations");
      return slice.buffer.device_address() + slice.offset_bytes + location.byte_offset;
    };

    // Each GPU node has the same layout as Node in relocation_compressed.comp.
    // Virtual leaves encode no payload address and the shader removes them.
    std::vector<Index> metadata;
    for (std::size_t i = 0; i < plan.nodes.size(); ++i) {
      const auto &node = plan.nodes[i];
      auto left = node.left, right = node.right;
      if (node.kind == CompressedRelocation::Kind::Leaf && node.writes) {
        const auto &move = plan.moves[left];
        left = to_device(move.source, move.length, false);
        right = to_device(move.destination, move.length, true);
      }
      const auto &run = p.runs[i];
      metadata.insert(metadata.end(), {static_cast<Index>(node.kind), left, right,
                                       node.offset, static_cast<Index>(node.stride), node.count,
                                       node.edges, node.virtuals, run.prefix, run.suffix, run.cuts});
    }
    const auto groups_offset = checked_multiply(metadata.size(), sizeof(Index), "compressed metadata overflows");
    Index workers = 0, logical_workers = 0, scratch_used = 0;
    std::vector<Index> direct_addresses;
    bool direct_only = true;
    std::uint32_t groups = 0;
    if (plan.nodes.size() > std::numeric_limits<std::uint32_t>::max())
      throw std::length_error("compressed relocation exceeds Vulkan node index range");
    for (const auto &group : plan.groups) {
      const auto count = plan.group_segments(group, p);
      if (!count)
        continue;
      // Balanced endpoint products must fit in the shader's unsigned arithmetic.
      if (plan.nodes[group.root].edges > std::numeric_limits<std::uint32_t>::max())
        throw std::length_error("compressed relocation exceeds Vulkan chain extent");
      logical_workers += count;
      const auto address_offset = direct_addresses.size();
      Index direct_count = 0;
      if (plan.uses_direct_cycle(group, p)) {
        direct_count = plan.nodes[group.root].edges;
        for (Index rank = 0; rank < direct_count; ++rank) {
          const auto edge = plan.edge_at(group.root, 0, rank);
          direct_addresses.push_back(to_device(edge.source, group.width, true));
        }
      } else {
        direct_only = false;
      }
      // Bit 32 is free because address-table indices fit in 32 bits.
      const bool vector = direct_count && group.width >= min_vector_words && group.width % 4 == 0 &&
          std::ranges::all_of(std::span(direct_addresses).subspan(address_offset), aligned16);
      impl->vector_records += vector;
      const Index stride = vector ? 4 : 1;
      workers += count / stride;
      metadata.insert(metadata.end(),
                      {workers, scratch_used, group.width / stride, group.root,
                       address_offset | (Index(vector) << 32), direct_count});
      scratch_used += plan.group_scratch(group, p);
      ++groups;
    }
    if (logical_workers != p.segments || scratch_used != p.scratch)
      throw std::logic_error("compressed relocation metadata differs from partition");
    if (direct_addresses.size() > std::numeric_limits<std::uint32_t>::max())
      throw std::length_error("compressed relocation exceeds Vulkan direct address index range");
    const auto addresses_offset = checked_multiply(metadata.size(), sizeof(Index),
                                                   "compressed metadata overflows");
    metadata.insert(metadata.end(), direct_addresses.begin(), direct_addresses.end());
    const auto address = upload_metadata(metadata);
    impl->compressed_args = {address, address + groups_offset, address + addresses_offset,
                             scratch_address, workers, p.limit, groups,
                             std::uint32_t(p.scratch != 0)};
    impl->compressed_workgroups = static_cast<std::uint32_t>(std::min<Index>(
        std::min(65535u, runtime->physical_device().getProperties().limits.maxComputeWorkGroupCount[0]),
        (workers - 1) / 128 + 1));
    impl->movement_commands += p.dag_dispatches();
    const std::array specialization{VulkanComputeSpecializationConstant{0, direct_only ? 1u : 0u}};
    impl->compressed_pipeline = runtime->acquire_compute_pipeline(
        vulkan_kernel_identity(VulkanKernelId::CompressedRelocation),
        VulkanComputePipelineVariant::Canonical, kRelocationCompressedSpv, 0,
        sizeof(impl->compressed_args), 0, specialization);
  }
  if (!impl->movement_commands || impl->movement_commands > p.command_bound())
    impl->fault("compressed relocation command count violates its selected plan");
  impl->command = runtime->acquire_command_buffer();
  impl->fence = runtime->acquire_fence();
  {
    auto access = impl->command.acquire_host_access();
    const auto command = access.command_buffer();
    command.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    if (measurement) {
      command.resetQueryPool(measurement, 0, 2);
      command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, measurement, 0);
    }
    PreparedSingleGpuFloat32CopyBatch::encode_body(*impl, command);
    if (measurement)
      command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, measurement, 1);
    command.end();
  }
  return PreparedSingleGpuFloat32CopyBatch(std::move(impl));
}

PreparedSingleGpuFloat32CopyBatch prepare_single_gpu_float32_copy_batch(
    std::span<const SingleGpuFloat32DeviceCopy> copies,
    bool evaluation_owned_fence, VulkanDeviceCopyOrdering ordering,
    const VulkanBufferSlice *rotation_scratch, VulkanCopyRegionLayout region_layout,
    bool batch_disjoint_regions) {
  if (batch_disjoint_regions && ordering != VulkanDeviceCopyOrdering::Sequential)
    throw std::invalid_argument("batched regions require sequential byte hazard tracking");
  if (copies.empty())
    throw std::invalid_argument("device copy batch is empty");
  auto runtime =
      common_runtime(copies.front().source, copies.front().destination);
  // Instruction selection preserves devices without Int64 and rotations
  // beyond this direct kernel's index width. It never rejects the allocation.
  std::vector<SingleGpuFloat32DeviceCopy> lowered;
  const auto requires_windowed = [&](const auto &copy) {
    return copy.rotation_left_bytes &&
        (!runtime->capability_snapshot().shader_int64 ||
         copy.source.size_bytes > vulkan_rotation_max_payload_bytes);
  };
  if (std::any_of(copies.begin(), copies.end(), requires_windowed)) {
    std::size_t rotations = 0;
    for (const auto &copy : copies) {
      if (!requires_windowed(copy)) { lowered.push_back(copy); continue; }
      validate_slice(copy.source, runtime->place(), copy.source.size_bytes,
                     "invalid windowed rotation", vk::BufferUsageFlagBits::eStorageBuffer);
      validate_slice(copy.destination, runtime->place(), copy.destination.size_bytes,
                     "invalid windowed rotation destination", vk::BufferUsageFlagBits::eStorageBuffer);
      if (copy.reverse_exchange || copy.rotation_left_bytes >= copy.source.size_bytes ||
          copy.destination.buffer.runtime() != runtime ||
          (copy.rotation_left_bytes | copy.source.size_bytes) % sizeof(std::uint32_t) ||
          copy.source.buffer.buffer() != copy.destination.buffer.buffer() ||
          copy.source.offset_bytes != copy.destination.offset_bytes ||
          copy.source.size_bytes != copy.destination.size_bytes)
        throw std::invalid_argument("invalid in-place rotation operands");
      for_each_vulkan_rotation_reversal(copy.source.size_bytes, copy.rotation_left_bytes,
          [&](std::size_t first, std::size_t last, std::size_t half) {
            auto low = copy.source, high = copy.source;
            low.offset_bytes += first;
            high.offset_bytes += last;
            low.size_bytes = high.size_bytes = half;
            lowered.push_back({low, high, true});
          });
      ++rotations;
    }
    std::fprintf(stderr,
        "KV rotation: severity=warning performance_fallback=1 windowed_rotations=%zu reason=direct_rotation_encoding_unavailable shader_int64=%d\n",
        rotations, int(runtime->capability_snapshot().shader_int64));
    copies = lowered;
  }
  auto impl = std::make_unique<PreparedSingleGpuFloat32CopyBatch::Impl>();
  impl->runtime = runtime;
  impl->retained_buffers.reserve(copies.size() * 2);
  impl->copies.reserve(copies.size());
  impl->barrier_before.reserve(copies.size());
  const bool split_for_anv = region_layout == VulkanCopyRegionLayout::IntelMesaSurface;
  if (split_for_anv || batch_disjoint_regions) {
    impl->split_region_boundaries.reserve(copies.size() + 1);
    impl->split_region_boundaries.push_back(0);
  }
  CopyBatchHazards hazards;
  for (std::size_t index = 0; index < copies.size(); ++index) {
    const auto &copy = copies[index];
    if (copy.source.size_bytes == 0 ||
        copy.source.size_bytes != copy.destination.size_bytes ||
        copy.source.buffer.runtime() != runtime ||
        copy.destination.buffer.runtime() != runtime)
      throw std::invalid_argument("invalid device copy batch range");
    validate_slice(copy.source, runtime->place(), copy.source.size_bytes,
                   "invalid device copy source",
                   vk::BufferUsageFlagBits::eTransferSrc);
    validate_slice(copy.destination, runtime->place(),
                   copy.destination.size_bytes,
                   "invalid device copy destination",
                   vk::BufferUsageFlagBits::eTransferDst);
    if (!copy.rotation_left_bytes && overlaps(copy.source, copy.source.size_bytes, copy.destination,
                 copy.destination.size_bytes))
      throw std::invalid_argument("device copy source and destination overlap");
    for (std::size_t prior = 0;
         ordering == VulkanDeviceCopyOrdering::Independent && prior < index;
         ++prior)
      if (overlaps(copy.destination, copy.destination.size_bytes,
                   copies[prior].destination,
                   copies[prior].destination.size_bytes))
        throw std::invalid_argument("device copy destinations overlap");
    impl->copies.push_back(
        {copy.source.buffer.buffer(),
         copy.destination.buffer.buffer(),
         {copy.source.offset_bytes, copy.destination.offset_bytes,
          copy.source.size_bytes}});
    std::optional<VulkanBufferSlice> head_access;
    if (copy.rotation_left_bytes) {
      if (copy.reverse_exchange || ordering != VulkanDeviceCopyOrdering::Sequential ||
          copy.source.offset_bytes % sizeof(std::uint32_t) ||
          (rotation_scratch && rotation_scratch->offset_bytes % sizeof(std::uint32_t)) ||
          copy.source.buffer.buffer() != copy.destination.buffer.buffer() ||
          copy.source.offset_bytes != copy.destination.offset_bytes || !rotation_scratch ||
          rotation_scratch->buffer.runtime() != runtime ||
          overlaps(copy.source, copy.source.size_bytes, *rotation_scratch, rotation_scratch->size_bytes))
        throw std::invalid_argument("rotation requires exact in-place storage and disjoint existing scratch");
      validate_slice(copy.source, runtime->place(), copy.source.size_bytes,
                     "invalid rotation storage", vk::BufferUsageFlagBits::eStorageBuffer);
      validate_slice(*rotation_scratch, runtime->place(), rotation_scratch->size_bytes,
                     "invalid rotation scratch", vk::BufferUsageFlagBits::eStorageBuffer);
      auto args = vulkan_rotation_geometry(copy.source.size_bytes,
                                           copy.rotation_left_bytes, rotation_scratch->size_bytes);
      args.values = copy.source.buffer.device_address() + copy.source.offset_bytes;
      args.heads = rotation_scratch->buffer.device_address() + rotation_scratch->offset_bytes;
      if (!impl->rotation_pipeline)
        impl->rotation_pipeline = runtime->acquire_compute_pipeline(
            vulkan_kernel_identity(VulkanKernelId::TiledRotation),
            VulkanComputePipelineVariant::Canonical, kRotationTiledSpv, 0, sizeof(args));
      impl->copies.back().rotation = args;
      if (const auto bytes = vulkan_rotation_head_bytes(args)) {
        head_access = *rotation_scratch;
        head_access->size_bytes = bytes;
      }
      impl->retained_buffers.push_back(rotation_scratch->buffer);
      impl->movement_commands += args.chunks > 1 ? 2 : 1;
      impl->bytes = checked_add(impl->bytes, vulkan_rotation_head_bytes(args), "rotation scratch bytes overflow");
    } else if (copy.reverse_exchange) {
      if (ordering != VulkanDeviceCopyOrdering::Sequential ||
          (copy.source.size_bytes | copy.source.offset_bytes | copy.destination.offset_bytes) % sizeof(uint32_t))
        throw std::invalid_argument("invalid reverse exchange batch");
      validate_slice(copy.source, runtime->place(), copy.source.size_bytes,
                     "invalid swap source", vk::BufferUsageFlagBits::eStorageBuffer);
      validate_slice(copy.destination, runtime->place(), copy.destination.size_bytes,
                     "invalid swap destination", vk::BufferUsageFlagBits::eStorageBuffer);
      if (!impl->swap_pipeline)
        impl->swap_pipeline = runtime->acquire_compute_pipeline(
            vulkan_kernel_identity(VulkanKernelId::ReverseExchange),
            VulkanComputePipelineVariant::Canonical, kReverseExchangeSpv, 0, sizeof(VulkanReverseExchangeArguments));
      impl->copies.back().swap_source = copy.source.buffer.device_address() + copy.source.offset_bytes;
      impl->copies.back().swap_destination = copy.destination.buffer.device_address() + copy.destination.offset_bytes;
      impl->movement_commands += for_each_vulkan_reverse_exchange_window(
          impl->copies.back().swap_source, impl->copies.back().swap_destination,
          copy.source.size_bytes, [](const auto &, std::uint32_t) {});
      impl->bytes = checked_add(impl->bytes, copy.source.size_bytes, "swap batch bytes overflow");
    } else {
      ++impl->movement_commands;
      if (!impl->split_region_boundaries.empty()) {
        const auto before = impl->split_regions.size();
        if (split_for_anv)
          append_anv_copy_regions(impl->copies.back().region, impl->split_regions);
        else
          impl->split_regions.push_back(impl->copies.back().region);
        const auto count = impl->split_regions.size() - before;
        if (!checked::try_narrow<std::uint32_t>(count))
          throw std::overflow_error("Vulkan copy region count overflow");
        if (count)
          impl->additional_copy_regions += count - 1;
      }
    }
    if (!impl->split_region_boundaries.empty())
      impl->split_region_boundaries.push_back(impl->split_regions.size());
    impl->barrier_before.push_back(
        ordering == VulkanDeviceCopyOrdering::Sequential &&
        hazards.append(copy, head_access ? &*head_access : nullptr));
    impl->retained_buffers.push_back(copy.source.buffer);
    impl->retained_buffers.push_back(copy.destination.buffer);
    impl->bytes = checked_add(impl->bytes, copy.source.size_bytes,
                              "device copy batch bytes overflow");
  }
  // Intel Mesa returned incorrect bytes after independently planned regions
  // shared a command, both within one backing and during multi-buffer cycles.
  // Its per-copy bulk/tail encoding remains independently validated.
  if (batch_disjoint_regions && !runtime->uses_intel_mesa_driver()) {
    // A group never crosses a byte hazard, shader or buffer pair. Vulkan sees
    // one command containing the original regions and ordering is unchanged.
    impl->grouped_ends.resize(impl->copies.size());
    const auto ordinary = [](const auto &copy) {
      return !copy.rotation && !copy.swap_source;
    };
    for (std::size_t begin = 0; begin < impl->copies.size();) {
      const auto &first = impl->copies[begin];
      auto end = begin + 1;
      while (ordinary(first) && end < impl->copies.size() &&
             !impl->barrier_before[end] && ordinary(impl->copies[end]) &&
             first.source == impl->copies[end].source &&
             first.destination == impl->copies[end].destination &&
             checked::try_narrow<std::uint32_t>(impl->split_region_boundaries[end + 1] -
                                               impl->split_region_boundaries[begin]))
        ++end;
      impl->grouped_ends[begin] = end;
      impl->movement_commands -= end - begin - 1;
      begin = end;
    }
  }
  if (!evaluation_owned_fence)
    impl->command = runtime->acquire_command_buffer();
  if (!evaluation_owned_fence)
    impl->fence = runtime->acquire_fence();
  if (!evaluation_owned_fence) {
    auto access = impl->command.acquire_host_access();
    auto command = access.command_buffer();
    command.begin(vk::CommandBufferBeginInfo(
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    PreparedSingleGpuFloat32CopyBatch::encode_body(*impl, command);
    command.end();
  }
  return PreparedSingleGpuFloat32CopyBatch(std::move(impl));
}
PreparedSingleGpuFloat32Dispatch::PreparedSingleGpuFloat32Dispatch(
    PreparedSingleGpuFloat32Dispatch &&) noexcept = default;
PreparedSingleGpuFloat32Dispatch &PreparedSingleGpuFloat32Dispatch::operator=(
    PreparedSingleGpuFloat32Dispatch &&other) noexcept {
  if (impl_)
    execution_invariant_fault();
  impl_ = std::move(other.impl_);
  return *this;
}
PreparedSingleGpuFloat32Dispatch::~PreparedSingleGpuFloat32Dispatch() {
  if (impl_)
    cancel_before_submission();
}
void PreparedSingleGpuFloat32Dispatch::set_transformer_stage(
    VulkanTransformerStage stage) noexcept {
  if (!impl_ || (impl_->state != Impl::State::Prepared &&
                 impl_->state != Impl::State::Suspended))
    execution_invariant_fault();
  impl_->dispatch.set_transformer_stage(stage);
  if (impl_->pre_copy_timing)
    impl_->pre_copy_timing.set_transformer_stage(stage);
  if (impl_->post_copy_timing)
    impl_->post_copy_timing.set_transformer_stage(stage);
}
PreparedSingleGpuFloat32Dispatch::operator bool() const noexcept {
  return impl_ != nullptr;
}

bool PreparedSingleGpuFloat32Dispatch::retains_storage(
    std::uint64_t storage_identity) const noexcept {
  if (!impl_ || storage_identity == 0)
    return false;
  return std::any_of(impl_->retained_buffers.begin(),
                     impl_->retained_buffers.end(),
                     [storage_identity](const VulkanDeviceBuffer &buffer) {
                       return buffer.storage_identity() == storage_identity;
                     });
}
const SingleGpuFloat32DispatchObservation &
PreparedSingleGpuFloat32Dispatch::observation() const noexcept {
  if (!impl_)
    execution_invariant_fault();
  return impl_->observation;
}

bool PreparedSingleGpuFloat32Dispatch::uses_fixed_storage_table() const noexcept {
  return false;
}

void PreparedSingleGpuFloat32Dispatch::suspend_execution_authority() noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    execution_invariant_fault();
  // Packed copy timing belongs to a physical command that is never selected
  // as one suspendable logical GEMM authority.
  if (impl_->pre_copy_timing || impl_->post_copy_timing)
    execution_invariant_fault();
  impl_->dispatch.defer_before_submission();
  try {
    if (impl_->command_encoded) {
      if (impl_->before_command_pool_access)
        impl_->before_command_pool_access(impl_->command_pool_access_context);
      auto access = impl_->command.acquire_host_access();
      access.reset_command_buffer();
      impl_->command_encoded = false;
    }
  } catch (...) {
    execution_invariant_fault();
  }
  impl_->observation.execution_authority_active = false;
  impl_->state = Impl::State::Suspended;
}

void PreparedSingleGpuFloat32Dispatch::resume_execution_authority() noexcept {
  if (!impl_ || impl_->state != Impl::State::Suspended)
    execution_invariant_fault();
  try {
    if (!impl_->dispatch.resume_deferred())
      execution_invariant_fault();
    // Float32 physical selection happens after resume. Restore the query
    // authority here, but do not encode a logical member that may be replaced.
    if (!impl_->logical_packing_candidate)
      ensure_dispatch_command(*impl_);
  } catch (...) {
    execution_invariant_fault();
  }
  impl_->observation.execution_authority_active = true;
  impl_->state = Impl::State::Prepared;
}

void PreparedSingleGpuFloat32Dispatch::
    resume_execution_authority_for_secondary_recording() noexcept {
  if (!impl_ || impl_->state != Impl::State::Suspended)
    execution_invariant_fault();
  try {
    if (!impl_->dispatch.resume_deferred())
      execution_invariant_fault();
  } catch (...) {
    execution_invariant_fault();
  }
  impl_->observation.execution_authority_active = true;
  impl_->state = Impl::State::Prepared;
}
std::size_t VulkanDispatchTestPeer::device_copy_count(
    const PreparedSingleGpuFloat32Dispatch &prepared) noexcept {
  if (!prepared.impl_)
    execution_invariant_fault();
  return checked_add(prepared.impl_->pre_copies.size(),
                     prepared.impl_->post_copies.size(),
                     "Float32 test copy count overflows");
}
void VulkanDispatchTestPeer::set_command_pool_access_control(
    PreparedSingleGpuFloat32Dispatch &prepared,
    void (*before_access)(void *) noexcept,
    void (*during_access)(void *) noexcept, void *context) noexcept {
  if (!prepared.impl_)
    execution_invariant_fault();
  prepared.impl_->before_command_pool_access = before_access;
  prepared.impl_->during_command_pool_access = during_access;
  prepared.impl_->command_pool_access_context = context;
}
void VulkanDispatchTestPeer::replace_kernel(
    PreparedSingleGpuFloat32Dispatch &prepared, VulkanKernelId id) noexcept {
  if (!prepared.impl_ || !prepared.impl_->dispatch.record_)
    execution_invariant_fault();
  prepared.impl_->dispatch.record_->kernel = vulkan_kernel_identity(id);
}
void VulkanDispatchTestPeer::replace_query_generation(
    PreparedSingleGpuFloat32Dispatch &prepared,
    std::uint64_t generation) noexcept {
  if (!prepared.impl_ || !prepared.impl_->dispatch.record_)
    execution_invariant_fault();
  prepared.impl_->dispatch.record_->timestamp_query_generation = generation;
}
void VulkanDispatchTestPeer::replace_query_slot(
    PreparedSingleGpuFloat32Dispatch &prepared, std::size_t slot) noexcept {
  if (!prepared.impl_ || !prepared.impl_->dispatch.record_)
    execution_invariant_fault();
  prepared.impl_->dispatch.record_->timestamp_query_slot = slot;
}
void VulkanDispatchTestPeer::swap_query_slots(
    PreparedSingleGpuFloat32Dispatch &left,
    PreparedSingleGpuFloat32Dispatch &right) noexcept {
  if (!left.impl_ || !right.impl_ || !left.impl_->dispatch.record_ ||
      !right.impl_->dispatch.record_ ||
      !left.impl_->dispatch.record_->timestamp_query_slot ||
      !right.impl_->dispatch.record_->timestamp_query_slot)
    execution_invariant_fault();
  std::swap(left.impl_->dispatch.record_->timestamp_query_slot,
            right.impl_->dispatch.record_->timestamp_query_slot);
}
const VulkanRecordedDispatch &
PreparedSingleGpuFloat32Dispatch::record() const noexcept {
  if (!impl_)
    execution_invariant_fault();
  return impl_->dispatch.record();
}
void PreparedSingleGpuFloat32Dispatch::submit() noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    execution_invariant_fault();
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanQueueSubmission);
    const auto command = command_for_composed_batch();
    impl_->command.mark_submitted();
    VulkanQueueSubmissionIdentity submission;
    {
      std::lock_guard lock(impl_->runtime->queue_mutex());
      impl_->runtime->reset_fence_for_submission(impl_->fence);
      submission =
          impl_->runtime->prepare_queue_submission_locked(*impl_->fence);
      impl_->runtime->submit_compute_queue(vk::SubmitInfo({}, {}, command),
                                           *impl_->fence);
      impl_->runtime->finish_queue_submission_locked(submission);
    }
    if (impl_->pre_copy_timing)
      impl_->pre_copy_timing.mark_submitted(&submission);
    impl_->dispatch.mark_submitted(&submission);
    if (impl_->post_copy_timing)
      impl_->post_copy_timing.mark_submitted(&submission);
  } catch (...) {
    execution_invariant_fault();
  }
  impl_->state = Impl::State::Submitted;
}
void PreparedSingleGpuFloat32Dispatch::complete() noexcept {
  if (!impl_ || impl_->state != Impl::State::Submitted)
    execution_invariant_fault();
  try {
    const auto operations =
        std::uint64_t{1} +
        static_cast<std::uint64_t>(!!impl_->pre_copy_timing) +
        static_cast<std::uint64_t>(!!impl_->post_copy_timing);
    const auto cohort_members =
        impl_->gemm_buffers
            ? std::max<std::size_t>(1, impl_->gemm_buffers->packed_rows)
            : 1;
    if (wait_for_vulkan_fence(impl_->runtime->device(), *impl_->fence,
                              impl_->runtime->runtime_identity(),
                              ExecutionDiagnosticFenceRole::Float32Dispatch,
                              operations,
                              cohort_members) != vk::Result::eSuccess)
      execution_invariant_fault();
  } catch (...) {
    execution_invariant_fault();
  }
  impl_->command.mark_settled();
  if (impl_->pre_copy_timing)
    impl_->pre_copy_timing.consume_after_completion();
  impl_->dispatch.consume_after_completion();
  if (impl_->post_copy_timing)
    impl_->post_copy_timing.consume_after_completion();
  release_settled_resources();
}

bool PreparedSingleGpuFloat32Dispatch::ready_for_composed_batch(
    const std::shared_ptr<VulkanRuntime> &runtime) const noexcept {
  return impl_ && impl_->state == Impl::State::Prepared &&
         impl_->runtime == runtime;
}

std::shared_ptr<VulkanRuntime>
PreparedSingleGpuFloat32Dispatch::runtime_for_composed_batch() const noexcept {
  return impl_ ? impl_->runtime : nullptr;
}

vk::CommandBuffer
PreparedSingleGpuFloat32Dispatch::command_for_composed_batch() const noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    execution_invariant_fault();
  ensure_dispatch_command(*impl_);
  return impl_->command.submission_handle();
}

VulkanRecordedCommandInventory
PreparedSingleGpuFloat32Dispatch::command_inventory_for_composed_batch()
    const noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    execution_invariant_fault();
  VulkanRecordedCommandInventory result;
  result.kernel = impl_->dispatch.record().kernel.id();
  result.kernel_revision = impl_->dispatch.record().kernel.revision();
  result.workgroups = impl_->dispatch.record().workgroups;
  result.dispatch_commands = 1;
  result.device_to_device_copies =
      checked_add(impl_->pre_copies.size(), impl_->post_copies.size(),
                  "Float32 diagnostic copy count overflows");
  for (const auto &copy : impl_->pre_copies)
    result.device_to_device_bytes =
        checked_add(result.device_to_device_bytes,
                    static_cast<std::size_t>(copy.region.size),
                    "Float32 diagnostic copy bytes overflow");
  for (const auto &copy : impl_->post_copies)
    result.device_to_device_bytes =
        checked_add(result.device_to_device_bytes,
                    static_cast<std::size_t>(copy.region.size),
                    "Float32 diagnostic copy bytes overflow");
  result.producer_to_gather_barriers = impl_->pre_copies.empty() ? 0 : 1;
  result.producer_to_compute_barriers = 1;
  result.compute_to_transfer_barriers =
      (!impl_->post_copies.empty() || !impl_->evaluation_owned_fence) ? 1 : 0;
  return result;
}

void PreparedSingleGpuFloat32Dispatch::replay_into_composed_command(
    vk::CommandBuffer command) noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared || !command)
    execution_invariant_fault();
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanPreparationCommandRecording);
    // The caller already holds the destination command's lane lock. Encode
    // directly there; acquiring our local lease would reenter that same lock.
    encode_dispatch_command_body(*impl_, command,
                                 impl_->dispatch.has_encoding(), false, true);
  } catch (...) {
    execution_invariant_fault();
  }
}

void PreparedSingleGpuFloat32Dispatch::record_into_retained_composed_command(
    vk::CommandBuffer command) noexcept {
  if (!retained_composed_command_compatible() || !command)
    execution_invariant_fault();
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanPreparationCommandRecording);
    encode_dispatch_command_body(*impl_, command, false, true, true);
  } catch (...) {
    execution_invariant_fault();
  }
}

void PreparedSingleGpuFloat32Dispatch::record_retained_compute(
    vk::CommandBuffer command) noexcept {
  if (!retained_composed_command_compatible() || !command)
    execution_invariant_fault();
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanPreparationCommandRecording);
    bind_dispatch_compute(*impl_, command);
    impl_->dispatch.encode_retained_secondary(command);
  } catch (...) {
    execution_invariant_fault();
  }
}

void PreparedSingleGpuFloat32Dispatch::record_retained_compute_call(
    vk::CommandBuffer primary, vk::CommandBuffer secondary) noexcept {
  if (!retained_composed_command_compatible() || !primary || !secondary)
    execution_invariant_fault();
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanPreparationCommandRecording);
    if (impl_->during_command_pool_access)
      impl_->during_command_pool_access(impl_->command_pool_access_context);
    encode_dispatch_inputs(*impl_, primary, false, true);
    impl_->dispatch.execute_retained_secondary(primary, secondary);
    encode_dispatch_outputs(*impl_, primary, false, true, true);
  } catch (...) {
    execution_invariant_fault();
  }
}

void PreparedSingleGpuFloat32Dispatch::adopt_retained_compute() noexcept {
  if (!retained_composed_command_compatible())
    execution_invariant_fault();
  impl_->dispatch.adopt_retained_encoding();
}

void PreparedSingleGpuFloat32Dispatch::
    adopt_retained_composed_command() noexcept {
  if (!retained_composed_command_compatible())
    execution_invariant_fault();
  if (impl_->pre_copy_timing)
    impl_->pre_copy_timing.adopt_retained_encoding();
  impl_->dispatch.adopt_retained_encoding();
  if (impl_->post_copy_timing)
    impl_->post_copy_timing.adopt_retained_encoding();
}

bool PreparedSingleGpuFloat32Dispatch::retained_composed_command_compatible()
    const noexcept {
  // Program-generation ownership fixes packed-copy sources, destinations, and
  // regions along with recorded BDA roots. Retained recording adopts
  // their logical timing records instead of embedding reusable query slots.
  // RoPE push constants carry the current token position. It stays on the
  // fresh-command side until that changing scalar moves to device storage.
  return impl_ && impl_->state == Impl::State::Prepared && !impl_->rope_buffers;
}

bool PreparedSingleGpuFloat32Dispatch::retained_composed_command_matches()
    const noexcept {
  return retained_composed_command_compatible();
}

bool PreparedSingleGpuFloat32Dispatch::uses_invocation_argument_bank()
    const noexcept {
  return impl_ && impl_->invocation_arguments.has_value();
}

bool PreparedSingleGpuFloat32Dispatch::has_invocation_arguments() const noexcept {
  return impl_ && impl_->invocation_arguments.has_value();
}

std::optional<SingleGpuRetainedFloat32CommandBinding>
PreparedSingleGpuFloat32Dispatch::capture_retained_command_binding(
    bool compute_only) const {
  // The token upload is already settled before gather preparation. Its fresh
  // authority remains with this invocation until the retained command settles;
  // the recorded binding depends on the stable device range, not token values.
  if (!retained_composed_command_compatible() ||
      !impl_->pipeline)
    return std::nullopt;
  const auto &record = impl_->dispatch.record();
  // BDA computation never binds the legacy table, so its handle cannot
  // distinguish otherwise identical recorded commands.
  SingleGpuRetainedFloat32CommandBinding binding{
      impl_->pipeline->pipeline(),
      record.kernel.id(), record.kernel.revision(), record.workgroups,
      impl_->push_constants, impl_->evaluation_owned_fence};
  if (compute_only)
    return binding;
  binding.primary_invocation_frame = impl_->primary_invocation_frame();
  binding.pre_copies.reserve(impl_->pre_copies.size());
  binding.post_copies.reserve(impl_->post_copies.size());
  for (const auto &copy : impl_->pre_copies)
    binding.pre_copies.emplace_back(copy);
  for (const auto &copy : impl_->post_copies)
    binding.post_copies.emplace_back(copy);
  return binding;
}

std::optional<PreparedSingleGpuFloat32Dispatch::RootedComputeBody>
PreparedSingleGpuFloat32Dispatch::rooted_compute_body() const {
  if (!impl_ || !impl_->invocation_root || !impl_->invocation_arguments)
    return std::nullopt;
  switch (impl_->dispatch.record().kernel.id()) {
    case VulkanKernelId::Float32RmsNorm:
    case VulkanKernelId::Float32CompiledInterleavedRope:
    case VulkanKernelId::Float32CompiledSplitHalfRope:
      break;
    default:
      return std::nullopt;
  }
  auto binding = capture_retained_command_binding(true);
  if (!binding)
    return std::nullopt;
  return RootedComputeBody{impl_->pipeline, std::move(*binding)};
}

void PreparedSingleGpuFloat32Dispatch::RootedComputeBody::set_cohort(
    VulkanCommandRecordingCohort cohort) {
  if (!cohort.rows || !cohort.rows_per_request ||
      cohort.rows % cohort.rows_per_request != 0)
    execution_invariant_fault();
  const auto write_word = [&](std::size_t offset, std::uint32_t value) {
    std::memcpy(binding.push_constants.data() + offset, &value, sizeof(value));
  };
  switch (binding.kernel) {
    case VulkanKernelId::Float32RmsNorm:
      if (binding.push_constants.size() != sizeof(RmsNormPushConstants))
        execution_invariant_fault();
      binding.workgroups.x = cohort.rows;
      write_word(offsetof(RmsNormPushConstants, rows), cohort.rows);
      return;
    case VulkanKernelId::Float32CompiledInterleavedRope:
    case VulkanKernelId::Float32CompiledSplitHalfRope:
      if (binding.push_constants.size() != sizeof(CompiledRopeFixedPushConstants))
        execution_invariant_fault();
      binding.workgroups.z = cohort.rows;
      write_word(offsetof(CompiledRopePushConstants, rows), cohort.rows);
      write_word(offsetof(CompiledRopePushConstants, rows_per_request),
                 cohort.rows_per_request);
      return;
    default:
      execution_invariant_fault();
  }
}

void PreparedSingleGpuFloat32Dispatch::RootedComputeBody::encode(vk::CommandBuffer command) const {
  command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline->pipeline());
  command.pushConstants(pipeline->pipeline_layout(), vk::ShaderStageFlagBits::eCompute,
                        0, binding.push_constants.size(), binding.push_constants.data());
  command.dispatch(binding.workgroups.x, binding.workgroups.y, binding.workgroups.z);
}

bool PreparedSingleGpuFloat32Dispatch::matches_retained_compute_binding(
    const SingleGpuRetainedFloat32CommandBinding &binding) const noexcept {
  if (!retained_composed_command_matches() ||
      !impl_->pipeline)
    return false;
  const auto &record = impl_->dispatch.record();
  // BDA computation never binds the legacy table, so its handle cannot
  // distinguish otherwise identical recorded commands.
  const auto selected_pipeline = impl_->pipeline->pipeline();
  const auto kernel = record.kernel.id();
  const auto revision = record.kernel.revision();
  // Match the same typed value projection used by captured compute keys.
  // The tuple borrows the existing push bytes without allocation.
  return std::tie(selected_pipeline, kernel, revision,
                  record.workgroups.x, record.workgroups.y, record.workgroups.z,
                  impl_->push_constants) ==
         binding.compute_key();
}

bool PreparedSingleGpuFloat32Dispatch::matches_retained_command_binding(
    const SingleGpuRetainedFloat32CommandBinding &binding) const noexcept {
  if (!matches_retained_compute_binding(binding) ||
      impl_->primary_invocation_frame() != binding.primary_invocation_frame ||
      impl_->evaluation_owned_fence != binding.evaluation_owned_fence ||
      impl_->pre_copies.size() != binding.pre_copies.size() ||
      impl_->post_copies.size() != binding.post_copies.size())
    return false;
  for (std::size_t index = 0; index < binding.pre_copies.size(); ++index)
    if (!binding.pre_copies[index].matches(impl_->pre_copies[index]))
      return false;
  for (std::size_t index = 0; index < binding.post_copies.size(); ++index)
    if (!binding.post_copies[index].matches(impl_->post_copies[index]))
      return false;
  return true;
}

vk::Fence
PreparedSingleGpuFloat32Dispatch::fence_for_composed_batch() const noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    execution_invariant_fault();
  try {
    impl_->runtime->materialize_fence_for_submission(impl_->fence);
  } catch (...) {
    execution_invariant_fault();
  }
  return *impl_->fence;
}

void PreparedSingleGpuFloat32Dispatch::
    reset_fence_for_composed_batch() noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    execution_invariant_fault();
  try {
    impl_->runtime->reset_fence_for_submission(impl_->fence);
  } catch (...) {
    execution_invariant_fault();
  }
}

void PreparedSingleGpuFloat32Dispatch::mark_composed_batch_submitted(
    const VulkanQueueSubmissionIdentity &submission) noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    execution_invariant_fault();
  if (impl_->pre_copy_timing)
    impl_->pre_copy_timing.mark_submitted(&submission);
  impl_->dispatch.mark_submitted(&submission);
  if (impl_->post_copy_timing)
    impl_->post_copy_timing.mark_submitted(&submission);
  impl_->state = Impl::State::Submitted;
}

void PreparedSingleGpuFloat32Dispatch::mark_secondary_composed_batch_submitted(
    const VulkanQueueSubmissionIdentity &submission) noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    execution_invariant_fault();
  if (impl_->pre_copy_timing)
    impl_->pre_copy_timing.mark_submitted(&submission);
  impl_->dispatch.mark_submitted(&submission);
  if (impl_->post_copy_timing)
    impl_->post_copy_timing.mark_submitted(&submission);
  impl_->state = Impl::State::Submitted;
}

void PreparedSingleGpuFloat32Dispatch::
    mark_composed_batch_command_pending() noexcept {
  if (!impl_ || impl_->state != Impl::State::Prepared)
    execution_invariant_fault();
  impl_->command.mark_submitted();
}

void PreparedSingleGpuFloat32Dispatch::
    complete_composed_batch_without_wait() noexcept {
  if (!impl_ || impl_->state != Impl::State::Submitted)
    execution_invariant_fault();
  if (impl_->pre_copy_timing)
    impl_->pre_copy_timing.consume_after_completion();
  impl_->dispatch.consume_after_completion();
  if (impl_->post_copy_timing)
    impl_->post_copy_timing.consume_after_completion();
  impl_->command.mark_settled();
  release_settled_resources();
}

void PreparedSingleGpuFloat32Dispatch::
    complete_secondary_composed_batch_without_wait() noexcept {
  if (!impl_ || impl_->state != Impl::State::Submitted)
    execution_invariant_fault();
  if (impl_->pre_copy_timing)
    impl_->pre_copy_timing.consume_after_completion();
  impl_->dispatch.consume_after_completion();
  if (impl_->post_copy_timing)
    impl_->post_copy_timing.consume_after_completion();
  release_settled_resources();
}

VulkanQueueSubmissionIdentity
PreparedSingleGpuFloat32Dispatch::submit_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches,
    std::vector<vk::CommandBuffer> &command_scratch) noexcept {
  if (dispatches.empty() || command_scratch.capacity() < dispatches.size())
    execution_invariant_fault();
  auto *first = dispatches.front();
  if (!first || !first->impl_ || first->impl_->state != Impl::State::Prepared)
    execution_invariant_fault();
  const auto runtime = first->impl_->runtime;
  command_scratch.clear();
  for (std::size_t index = 0; index < dispatches.size(); ++index) {
    auto *dispatch = dispatches[index];
    if (!dispatch || !dispatch->impl_ ||
        dispatch->impl_->state != Impl::State::Prepared ||
        dispatch->impl_->runtime != runtime ||
        std::find(dispatches.begin(), dispatches.begin() + index, dispatch) !=
            dispatches.begin() + index)
      execution_invariant_fault();
    command_scratch.push_back(dispatch->command_for_composed_batch());
  }
  try {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanQueueSubmission);
    for (auto *dispatch : dispatches)
      dispatch->impl_->command.mark_submitted();
    VulkanQueueSubmissionIdentity submission;
    {
      std::lock_guard lock(runtime->queue_mutex());
      runtime->reset_fence_for_submission(dispatches.back()->impl_->fence);
      submission = runtime->prepare_queue_submission_locked(
          *dispatches.back()->impl_->fence);
      runtime->submit_compute_queue(vk::SubmitInfo({}, {}, command_scratch),
                                    *dispatches.back()->impl_->fence);
      runtime->finish_queue_submission_locked(submission);
    }
    runtime->instrumentation().batched_queue_submission_count.fetch_add(
        1, std::memory_order_relaxed);
    runtime->instrumentation().batched_command_buffer_count.fetch_add(
        command_scratch.size(), std::memory_order_relaxed);
    auto maximum =
        runtime->instrumentation().maximum_batched_command_buffer_count.load(
            std::memory_order_relaxed);
    while (maximum < command_scratch.size() &&
           !runtime->instrumentation()
                .maximum_batched_command_buffer_count.compare_exchange_weak(
                    maximum, command_scratch.size(), std::memory_order_relaxed,
                    std::memory_order_relaxed)) {
    }
    for (auto *dispatch : dispatches) {
      if (dispatch->impl_->pre_copy_timing)
        dispatch->impl_->pre_copy_timing.mark_submitted(&submission);
      dispatch->impl_->dispatch.mark_submitted(&submission);
      if (dispatch->impl_->post_copy_timing)
        dispatch->impl_->post_copy_timing.mark_submitted(&submission);
      dispatch->impl_->batch_submission = submission;
      dispatch->impl_->state = Impl::State::Submitted;
    }
    return submission;
  } catch (...) {
    execution_invariant_fault();
  }
}

VulkanQueueCompletionAuthority PreparedSingleGpuFloat32Dispatch::complete_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches,
    bool return_queue_completion) noexcept {
  if (dispatches.empty())
    execution_invariant_fault();
  auto *last = dispatches.back();
  if (!last || !last->impl_ || last->impl_->state != Impl::State::Submitted)
    execution_invariant_fault();
  const auto runtime = last->impl_->runtime;
  VulkanQueueCompletionAuthority completion;
  for (const auto *dispatch : dispatches)
    if (!dispatch || !dispatch->impl_ ||
        dispatch->impl_->state != Impl::State::Submitted ||
        dispatch->impl_->runtime != runtime)
      execution_invariant_fault();
  try {
    std::size_t operations = 0;
    std::size_t cohort_members = 0;
    for (const auto *dispatch : dispatches) {
      operations = checked_add(operations, std::size_t{1},
                               "Float32 fence operation count overflow");
      operations = checked_add(
          operations,
          static_cast<std::size_t>(!!dispatch->impl_->pre_copy_timing),
          "Float32 fence operation count overflow");
      operations = checked_add(
          operations,
          static_cast<std::size_t>(!!dispatch->impl_->post_copy_timing),
          "Float32 fence operation count overflow");
      cohort_members =
          checked_add(cohort_members,
                      dispatch->impl_->gemm_buffers
                          ? std::max<std::size_t>(
                                1, dispatch->impl_->gemm_buffers->packed_rows)
                          : 1,
                      "Float32 fence cohort count overflow");
    }
    if (return_queue_completion) {
      const auto &submission = last->impl_->batch_submission;
      if (!submission)
        execution_invariant_fault();
      completion = runtime->wait_for_queue_submission(
          submission, ExecutionDiagnosticFenceRole::Float32Dispatch,
          operations, cohort_members);
      if (!completion)
        execution_invariant_fault();
    } else if (wait_for_vulkan_fence(
                   runtime->device(), *last->impl_->fence, runtime->runtime_identity(),
                   ExecutionDiagnosticFenceRole::Float32Dispatch, operations,
                   cohort_members) != vk::Result::eSuccess) {
      execution_invariant_fault();
    }
  } catch (...) {
    execution_invariant_fault();
  }
  for (auto *dispatch : dispatches)
    dispatch->complete_composed_batch_without_wait();
  return completion;
}

void PreparedSingleGpuFloat32Dispatch::complete_batch_covered(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches,
    const VulkanQueueCompletionAuthority &completion) noexcept {
  if (dispatches.empty() || !completion)
    execution_invariant_fault();
  for (auto *dispatch : dispatches) {
    if (!dispatch || !dispatch->impl_ ||
        !completion.covers(dispatch->impl_->batch_submission))
      execution_invariant_fault();
    dispatch->complete_composed_batch_without_wait();
  }
}
void PreparedSingleGpuFloat32Dispatch::cancel_before_submission() noexcept {
  if (!impl_ || (impl_->state != Impl::State::Prepared &&
                 impl_->state != Impl::State::Suspended))
    execution_invariant_fault();
  impl_->dispatch.cancel_before_submission();
  release_settled_resources();
}

void PreparedSingleGpuFloat32Dispatch::release_settled_resources() noexcept {
  auto owner = std::move(impl_->retained_program);
  if (!owner) {
    impl_.reset();
    return;
  }
  // The ordinary consume/cancel operation above is the only settlement
  // authority. Do not infer ownership from shared_ptr reference counts.
  impl_->dispatch = {};
  impl_->observation.inputs.clear();
  impl_->observation.outputs.clear();
  if (impl_->invocation_arguments)
    impl_->invocation_arguments->retained_storage.reset();
  if (impl_->invocation_root)
    impl_->invocation_root->retained_storage.reset();
  impl_->state = Impl::State::Prepared;
  std::lock_guard lock(owner->mutex);
  if (owner->idle)
    execution_invariant_fault();
  owner->idle = std::move(impl_);
}

namespace {

struct PreparedBinaryElementwisePacking {
  std::vector<VulkanDeviceBuffer> retained;
  std::vector<PendingBufferCopy> pre_copies;
  std::vector<PendingBufferCopy> post_copies;
};

// Invocation arguments are writable command inputs. Keep them separate from
// every copy that this same physical dispatch will actually read or write;
// logical members omitted by gather/scatter policy add no access here.
void validate_invocation_copy_separation(
    const VulkanBufferSlice &arguments, std::size_t frame_bytes,
    std::span<const PendingBufferCopy> copies) {
  if (copies.empty())
    return;
  const auto bank = bytes::try_byte_range(arguments.offset_bytes, frame_bytes);
  if (!bank)
    throw std::invalid_argument("invocation copy argument range overflows");
  for (const auto &copy : copies) {
    const auto aliases = [&](std::uint64_t storage, vk::DeviceSize offset) {
      if (storage != arguments.buffer.storage_identity())
        return false;
      const auto range = bytes::try_byte_range(offset, copy.region.size);
      if (!range)
        throw std::invalid_argument("invocation copy range overflows");
      return bytes::ranges_overlap(bank.value(), range.value());
    };
    if (aliases(copy.source_storage_identity, copy.region.srcOffset) ||
        aliases(copy.destination_storage_identity, copy.region.dstOffset))
      throw std::invalid_argument(
          "invocation argument bank aliases a packed copy");
  }
}

// Direct invocation keeps its original metadata size. Packed preparation must
// additionally retain every member copy endpoint through covering completion.
// Freezes the logical member ranges and their pack/unpack copies before one
// binary-elementwise physical dispatch is admitted.
PreparedBinaryElementwisePacking prepare_binary_elementwise_packing(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const VulkanBufferSlice &packed_left, const VulkanBufferSlice &packed_right,
    const VulkanBufferSlice &packed_output, std::size_t element_count,
    std::span<const SingleGpuFloat32BinaryMember> members, bool gather_members,
    bool scatter_members, bool gather_left_members, std::size_t element_bytes,
    std::size_t right_element_bytes = 0) {
  if (!right_element_bytes)
    right_element_bytes = element_bytes;
  PreparedBinaryElementwisePacking packing{
      {packed_left.buffer, packed_right.buffer, packed_output.buffer}, {}, {}};
  if (members.empty())
    return packing;
  packing.retained.reserve(3 + members.size() * 3);
  packing.pre_copies.reserve(members.size() * 2);
  packing.post_copies.reserve(members.size());
  const auto exact_range = [](const VulkanBufferSlice &member,
                              const VulkanBufferSlice &packed,
                              std::size_t packed_offset) {
    return member.buffer.storage_identity() ==
               packed.buffer.storage_identity() &&
           member.offset_bytes == packed_offset;
  };
  std::size_t expected_element = 0;
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto &member = members[index];
    if (member.element_begin != expected_element ||
        member.element_end <= member.element_begin ||
        member.element_end > element_count)
      throw std::invalid_argument("invalid packed binary member range");
    const auto member_elements = member.element_end - member.element_begin;
    const auto member_bytes = checked_multiply(
        member_elements, element_bytes, "packed binary member bytes overflow");
    const auto right_bytes =
        checked_multiply(member_elements, right_element_bytes,
                         "packed binary RHS bytes overflow");
    validate_vulkan_operand_slice(member.left, runtime->place(), member_bytes,
                                  element_bytes,
                                  "invalid packed binary left input");
    validate_vulkan_operand_slice(member.right, runtime->place(), right_bytes,
                                  right_element_bytes,
                                  "invalid packed binary right input");
    validate_vulkan_operand_slice(member.output, runtime->place(), member_bytes,
                                  element_bytes,
                                  "invalid packed binary output");
    if (member.left.buffer.runtime() != runtime ||
        member.right.buffer.runtime() != runtime ||
        member.output.buffer.runtime() != runtime)
      throw std::invalid_argument("packed binary members use another runtime");
    for (std::size_t prior_index = 0; prior_index < index; ++prior_index) {
      const auto &prior = members[prior_index];
      const auto prior_bytes = checked_multiply(
          prior.element_end - prior.element_begin, element_bytes,
          "packed binary prior member bytes overflow");
      const auto prior_right_bytes = checked_multiply(
          prior.element_end - prior.element_begin, right_element_bytes,
          "packed binary prior RHS bytes overflow");
      if (overlaps(member.output, member_bytes, prior.output, prior_bytes) ||
          overlaps(member.output, member_bytes, prior.left, prior_bytes) ||
          overlaps(member.output, member_bytes, prior.right,
                   prior_right_bytes) ||
          overlaps(prior.output, prior_bytes, member.left, member_bytes) ||
          overlaps(prior.output, prior_bytes, member.right, right_bytes))
        throw std::invalid_argument(
            "packed binary member access overlaps: member=" +
            std::to_string(index) + " prior=" + std::to_string(prior_index) +
            " bytes=" + std::to_string(member_bytes) +
            " prior_bytes=" + std::to_string(prior_bytes) +
            " left=" + std::to_string(member.left.buffer.storage_identity()) +
            ":" + std::to_string(member.left.offset_bytes) +
            " right=" + std::to_string(member.right.buffer.storage_identity()) +
            ":" + std::to_string(member.right.offset_bytes) +
            " output=" + std::to_string(member.output.buffer.storage_identity()) +
            ":" + std::to_string(member.output.offset_bytes) +
            " prior_left=" + std::to_string(prior.left.buffer.storage_identity()) +
            ":" + std::to_string(prior.left.offset_bytes) +
            " prior_right=" + std::to_string(prior.right.buffer.storage_identity()) +
            ":" + std::to_string(prior.right.offset_bytes) +
            " prior_output=" + std::to_string(prior.output.buffer.storage_identity()) +
            ":" + std::to_string(prior.output.offset_bytes));
    }
    const auto packed_offset =
        checked_multiply(member.element_begin, element_bytes,
                         "packed binary member offset overflow");
    const auto left_offset =
        checked_add(packed_left.offset_bytes, packed_offset,
                    "packed binary left offset overflow");
    const auto right_offset =
        checked_add(packed_right.offset_bytes,
                    checked_multiply(member.element_begin, right_element_bytes,
                                     "packed binary RHS offset overflow"),
                    "packed binary right offset overflow");
    const auto output_offset =
        checked_add(packed_output.offset_bytes, packed_offset,
                    "packed binary output offset overflow");
    if (gather_members) {
      // Cohort-major graph banks already present one operand at its physical
      // offset. Retain only copies that actually gather request-local ranges;
      // encoding an overlapping Vulkan self-copy is neither a synchronization
      // operation nor a valid way to preserve that resident value.
      if (gather_left_members &&
          !exact_range(member.left, packed_left, left_offset))
        packing.pre_copies.push_back(
            {member.left.buffer.buffer(),
             packed_left.buffer.buffer(),
             {member.left.offset_bytes, left_offset, member_bytes},
             member.left.buffer.storage_identity(),
             packed_left.buffer.storage_identity()});
      if (!exact_range(member.right, packed_right, right_offset))
        packing.pre_copies.push_back(
            {member.right.buffer.buffer(),
             packed_right.buffer.buffer(),
             {member.right.offset_bytes, right_offset, right_bytes},
             member.right.buffer.storage_identity(),
             packed_right.buffer.storage_identity()});
    }
    // Exact affine outputs already name the physical result. An overlapping
    // self-copy would be redundant and invalid under Vulkan's copy rules.
    if (scatter_members && (packed_output.buffer.storage_identity() !=
                                member.output.buffer.storage_identity() ||
                            output_offset != member.output.offset_bytes))
      packing.post_copies.push_back(
          {packed_output.buffer.buffer(),
           member.output.buffer.buffer(),
           {output_offset, member.output.offset_bytes, member_bytes},
           packed_output.buffer.storage_identity(),
           member.output.buffer.storage_identity()});
    packing.retained.push_back(member.left.buffer);
    packing.retained.push_back(member.right.buffer);
    packing.retained.push_back(member.output.buffer);
    expected_element = member.element_end;
  }
  if (expected_element != element_count)
    throw std::invalid_argument("packed binary members do not cover elements");
  return packing;
}

void publish_float_scalar(const VulkanBufferSlice &bank,
                          std::size_t pointer_slots, float scalar) noexcept {
  const std::array words{std::bit_cast<std::uint32_t>(scalar)};
  write_invocation_scalar_words(bank, pointer_slots, words);
}

void publish_norm_scalars(const VulkanBufferSlice &bank, std::size_t pointer_slots,
                          float epsilon, RmsNormWeightKind weight_kind) noexcept {
  const std::array words{std::bit_cast<std::uint32_t>(epsilon),
                         static_cast<std::uint32_t>(
                             weight_kind == RmsNormWeightKind::OnePlusWeight)};
  write_invocation_scalar_words(bank, pointer_slots, words);
}

// Both initial preparation and retained replay publish the coefficient root.
// The caller selects the coefficient slot in its validated norm frame; neither
// publication grants a new reader nor changes the recorded command.
void publish_norm_weight_argument(
    const VulkanBufferSlice &bank, const VulkanBufferSlice &weight,
    std::size_t slot) {
  auto tail = bank;
  tail.offset_bytes += slot * sizeof(vk::DeviceAddress);
  tail.size_bytes = sizeof(vk::DeviceAddress);
  const std::array operand{weight};
  write_invocation_device_addresses(tail, operand);
}


} // namespace

// Retain argmax over the current rows, preserving the existing tie-breaking
// kernel and reading current input/output addresses from the invocation frame.

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_argmax(
    const SingleGpuFloat32ArgmaxSpec &spec,
    const VulkanBufferSlice *invocation_arguments) {
  const auto rows = to_u32(spec.rows, "invalid Float32 argmax rows");
  const auto width = to_u32(spec.width, "invalid Float32 argmax width");
  const auto input_elements = checked_multiply(
      spec.rows, spec.width, "Float32 argmax input extent overflows");
  const auto input_bytes = checked_multiply(
      input_elements, sizeof(float), "Float32 argmax input bytes overflow");
  const auto output_bytes = checked_multiply(
      spec.rows, sizeof(std::uint32_t), "Float32 argmax output bytes overflow");
  auto runtime = common_runtime(spec.input, spec.output);
  validate_slice(spec.input, runtime->place(), input_bytes,
                 "invalid Float32 argmax input");
  validate_slice(spec.output, runtime->place(), output_bytes,
                 "invalid Float32 argmax output");
  if (overlaps(spec.input, input_bytes, spec.output, output_bytes))
    throw std::invalid_argument("Float32 argmax output aliases input");
  const bool masked = spec.sampling_parameters.has_value();
  if (masked != spec.suppression_masks.has_value())
    throw std::invalid_argument("sampling argmax requires parameters and mask backing");
  if (spec.finite_prefix_columns > spec.width ||
      ((masked || invocation_arguments) && spec.finite_prefix_columns) ||
      ((spec.validate_full_row || spec.verification_feedback ||
        spec.finite_suppression_mask) &&
       !spec.finite_prefix_columns) ||
      (spec.verification_tokens &&
       (!spec.finite_prefix_columns ||
        spec.finite_prefix_columns > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))))
    throw std::invalid_argument("Float32 argmax finite prefix is incompatible with its row layout");
  std::vector<VulkanBufferSlice> operands{spec.input, spec.output};
  if (spec.verification_tokens) {
    const auto &tokens = *spec.verification_tokens;
    validate_slice(tokens, runtime->place(), output_bytes,
                   "invalid Float32 argmax verification token range");
    if (overlaps(tokens, output_bytes, spec.output, output_bytes))
      throw std::invalid_argument("argmax verification input aliases its result");
    operands.push_back(tokens);
  }
  if (spec.verification_feedback) {
    const auto &feedback = *spec.verification_feedback;
    validate_slice(feedback, runtime->place(), output_bytes,
                   "invalid Float32 argmax device feedback range");
    for (const auto &operand : operands)
      if (overlaps(operand, operand.size_bytes, feedback, output_bytes))
        throw std::invalid_argument("argmax feedback aliases a bound range");
  }
  // The unmasked shader uses this field to request full-row validation.
  std::uint32_t mask_rows = spec.validate_full_row ? 1 : 0;
  if (masked) {
    const auto &parameters = *spec.sampling_parameters;
    const auto &masks = *spec.suppression_masks;
    common_runtime(parameters, spec.output);
    common_runtime(masks, spec.output);
    validate_slice(parameters, runtime->place(), checked_multiply(spec.rows,
        kVulkanSamplingParameterWords * 4, "sampling argmax parameter bytes overflow"),
        "invalid sampling argmax parameters");
    const auto mask_row_bytes = checked_multiply(spec.width / 32 + (spec.width % 32 != 0),
                                                4, "argmax mask row overflows");
    if (masks.size_bytes % mask_row_bytes != 0)
      throw std::invalid_argument("argmax mask backing has an incomplete row");
    mask_rows = to_u32(masks.size_bytes / mask_row_bytes, "argmax mask backing is empty");
    validate_slice(masks, runtime->place(), masks.size_bytes, "invalid argmax mask backing");
    for (const auto &operand : {parameters, masks})
      if (overlaps(operand, operand.size_bytes, spec.output, output_bytes))
        throw std::invalid_argument("argmax mask input aliases output");
    operands.push_back(parameters);
    operands.push_back(masks);
  }
  if (spec.invocation_root && !invocation_arguments)
    throw std::invalid_argument("argmax root requires an invocation frame");
  ArgmaxPushConstants push{rows, width, mask_rows,
      static_cast<std::uint32_t>(spec.finite_prefix_columns), 0, {}};
  if (!invocation_arguments)
    for (std::size_t port = 0; port < operands.size(); ++port)
      push.direct_addresses[port] = operands[port].buffer.device_address() +
                                    operands[port].offset_bytes;
  if (spec.verification_feedback) {
    const auto &feedback = *spec.verification_feedback;
    push.direct_addresses[3] = feedback.buffer.device_address() + feedback.offset_bytes;
    operands.push_back(feedback);
  }
  FiniteArgmaxPushConstants finite_push{push};
  if (spec.finite_suppression_mask) {
    const auto &mask = *spec.finite_suppression_mask;
    const auto bytes = (spec.width / 32 + (spec.width % 32 != 0)) * sizeof(std::uint32_t);
    validate_slice(mask, runtime->place(), bytes, "invalid finite argmax suppression mask");
    if (overlaps(mask, bytes, spec.output, output_bytes) ||
        (spec.verification_feedback &&
         overlaps(mask, bytes, *spec.verification_feedback, output_bytes)))
      throw std::invalid_argument("finite argmax suppression aliases its result");
    finite_push.suppression_address = mask.buffer.device_address() + mask.offset_bytes;
    operands.push_back(mask);
  }
  std::vector<VulkanInvocationOperand> ports;
  ports.reserve(operands.size());
  for (const auto &operand : operands) ports.push_back({operand, 4, {}});
  const auto variant = masked ? VulkanComputePipelineVariant::SamplingMaskedArgmax
      : spec.finite_prefix_columns ? VulkanComputePipelineVariant::FiniteArgmax
                                   : VulkanComputePipelineVariant::Canonical;
  const auto direct_shader = masked
      ? std::span<const std::uint32_t>(kArgmaxSamplingDirectSpv)
      : spec.finite_prefix_columns
          ? std::span<const std::uint32_t>(kArgmaxFiniteDirectSpv)
          : std::span<const std::uint32_t>(kArgmaxFixedDirectFp32Spv);
  const auto frame_shader = masked
      ? std::span<const std::uint32_t>(kArgmaxSamplingSpv)
      : std::span<const std::uint32_t>(kArgmaxFixedFp32Spv);
  std::optional<detail::SingleGpuFloat32InternalShaderInvocation> invocation;
  if (invocation_arguments)
    invocation.emplace(detail::SingleGpuFloat32InternalShaderInvocation{
        *invocation_arguments, ports,
        // Preserve the existing unmasked frame identity0x101. The common
        // owner adds0x100 to this operation-specific invocation ordinal.
        masked ? variant : static_cast<VulkanComputePipelineVariant>(1), frame_shader,
        offsetof(ArgmaxPushConstants, argument_address), spec.invocation_root});
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.width;
  SingleGpuFloat32DispatchObservation observation;
  observation.inputs = {spec.input};
  if (masked) {
    observation.inputs.push_back(*spec.sampling_parameters);
    observation.inputs.push_back(*spec.suppression_masks);
  }
  if (spec.verification_tokens)
    observation.inputs.push_back(*spec.verification_tokens);
  if (spec.finite_suppression_mask)
    observation.inputs.push_back(*spec.finite_suppression_mask);
  observation.outputs = {spec.output};
  if (spec.verification_feedback)
    observation.outputs.push_back(*spec.verification_feedback);
  const auto push_bytes = spec.finite_prefix_columns
      ? std::as_bytes(std::span(&finite_push, 1)) : std::as_bytes(std::span(&push, 1));
  return detail::prepare_single_gpu_float32_internal_shader(
      {runtime, direct_shader, std::move(operands), push_bytes,
       VulkanKernelId::Float32Argmax, {rows, 1, 1}, correlation,
       {spec.rows, spec.width, 0, input_bytes, 0, output_bytes,
        input_elements > spec.rows ? input_elements - spec.rows : 0},
       variant, std::move(observation)}, invocation ? &*invocation : nullptr);
}

// Prepare one exact CDF operation through the common BDA dispatch/retained
// machinery. This owns no RNG, vocabulary scratch, result publication or wait;
// those remain with the initialized caller and its covering completion.
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_integer_sampling_cdf(
    const SingleGpuIntegerSamplingCdfSpec &spec,
    const VulkanBufferSlice *invocation_arguments) {
  const auto rows = to_u32(spec.rows, "invalid integer sampling rows");
  const auto width = to_u32(spec.width, "invalid integer sampling width");
  const auto elements = checked_multiply(spec.rows, spec.width,
                                         "integer sampling extent overflows");
  // The BDA word accessor uses one32-bit word index inside each operand.
  to_u32(checked_multiply(elements, 2, "sampling word extent overflows"),
         "integer sampling word index overflows");
  const std::array operands{spec.masses, spec.candidates, spec.draws,
                            spec.output};
  const std::array sizes{
      checked_multiply(elements, 8, "sampling mass bytes overflow"),
      checked_multiply(elements, 4, "sampling candidate bytes overflow"),
      checked_multiply(spec.rows, 8, "sampling draw bytes overflow"),
      checked_multiply(spec.rows, 8, "sampling result bytes overflow")};
  auto runtime = common_runtime(spec.masses, spec.output);
  for (std::size_t index = 0; index < operands.size(); ++index) {
    if (common_runtime(operands[index], spec.output) != runtime)
      throw std::invalid_argument("sampling operands use different runtimes");
    validate_slice(operands[index], runtime->place(), sizes[index],
                   "invalid integer sampling operand extent");
    if (index != 3 && overlaps(operands[index], sizes[index], spec.output,
                               sizes[3]))
      throw std::invalid_argument("sampling result aliases an input");
  }
  if (spec.invocation_root && !invocation_arguments)
    throw std::invalid_argument("sampling root requires an invocation frame");
  IntegerSamplingCdfPushConstants push{rows, width, 0, {}};
  // Frame commands keep unused direct-pointer bytes zero, so operand
  // movement cannot change their recorded-command identity.
  if (!invocation_arguments)
    for (std::size_t index = 0; index < operands.size(); ++index)
      push.direct_addresses[index] = operands[index].buffer.device_address() +
                                    operands[index].offset_bytes;
  const std::array invocation_operands{
      VulkanInvocationOperand{spec.masses, 4, {}},
      VulkanInvocationOperand{spec.candidates, 4, {}},
      VulkanInvocationOperand{spec.draws, 4, {}},
      VulkanInvocationOperand{spec.output, 4, {}}};
  std::optional<detail::SingleGpuFloat32InternalShaderInvocation> invocation;
  if (invocation_arguments)
    invocation.emplace(detail::SingleGpuFloat32InternalShaderInvocation{
        *invocation_arguments, invocation_operands,
        VulkanComputePipelineVariant::Canonical, kIntegerSamplingCdfSpv,
        offsetof(IntegerSamplingCdfPushConstants, argument_address),
        spec.invocation_root});
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.width;
  SingleGpuFloat32DispatchObservation observation;
  observation.inputs = {spec.masses, spec.candidates, spec.draws};
  observation.outputs = {spec.output};
  return detail::prepare_single_gpu_float32_internal_shader(
      {runtime, kIntegerSamplingCdfDirectSpv,
       {spec.masses, spec.candidates, spec.draws, spec.output},
       std::as_bytes(std::span(&push, 1)), VulkanKernelId::IntegerSamplingCdf,
       {rows, 1, 1}, correlation,
       {spec.rows, spec.width, 0, sizes[0] + sizes[1] + sizes[2], 0, sizes[3], 0},
       VulkanComputePipelineVariant::Canonical, std::move(observation)},
      invocation ? &*invocation : nullptr);
}

// Validate only mass-preparation geometry/aliases here; the existing internal
// shader owner publishes BDA pointers and retains the covering command state.
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_sampling_mass(
    const SingleGpuSamplingMassSpec &spec,
    const VulkanBufferSlice *invocation_arguments) {
  const auto rows = to_u32(spec.rows, "invalid sampling preparation rows");
  const auto width = to_u32(spec.width, "invalid sampling preparation width");
  const auto elements = checked_multiply(spec.rows, spec.width,
                                        "sampling preparation extent overflows");
  to_u32(checked_multiply(elements, 2, "sampling mass words overflow"),
         "sampling mass word index overflows");
  const auto masks = spec.suppression_masks.value_or(spec.parameters);
  const auto mask_row_bytes = checked_multiply(
      spec.width / 32 + (spec.width % 32 != 0), 4, "sampling mask row overflows");
  const auto mask_rows = spec.suppression_masks ?
      to_u32(masks.size_bytes / mask_row_bytes, "sampling mask capacity is empty") : 0;
  if (spec.suppression_masks && masks.size_bytes % mask_row_bytes != 0)
    throw std::invalid_argument("sampling mask backing has an incomplete row");
  const std::array operands{spec.logits, spec.peaks, spec.parameters,
                            spec.masses, spec.candidates, masks};
  const std::array sizes{
      checked_multiply(elements, 4, "sampling logits bytes overflow"),
      checked_multiply(spec.rows, 4, "sampling peak bytes overflow"),
      checked_multiply(spec.rows, kVulkanSamplingParameterWords * 4, "sampling parameter bytes overflow"),
      checked_multiply(elements, 8, "sampling mass bytes overflow"),
      checked_multiply(elements, 4, "sampling candidate bytes overflow"),
      masks.size_bytes};
  auto runtime = common_runtime(spec.logits, spec.masses);
  for (std::size_t index = 0; index < operands.size(); ++index) {
    common_runtime(operands[index], spec.masses);
    validate_slice(operands[index], runtime->place(), sizes[index],
                   "invalid sampling preparation operand extent");
    for (const auto output : {std::size_t{3}, std::size_t{4}})
      if (index != output && overlaps(operands[index], sizes[index],
                                      operands[output], sizes[output]))
        throw std::invalid_argument("sampling preparation output aliases an operand");
  }
  if (spec.invocation_root && !invocation_arguments)
    throw std::invalid_argument("sampling preparation root requires a frame");
  SamplingMassPushConstants push{rows, width, 0, {}, mask_rows,
                                 spec.ordered_candidates ? 1u : 0u};
  // Frame commands keep unused direct-pointer bytes zero, so operand
  // movement cannot change their recorded-command identity.
  if (!invocation_arguments)
    for (std::size_t index = 0; index < operands.size(); ++index)
      push.direct_addresses[index] = operands[index].buffer.device_address() +
                                    operands[index].offset_bytes;
  const std::array invocation_operands{
      VulkanInvocationOperand{spec.logits, 4, {}},
      VulkanInvocationOperand{spec.peaks, 4, {}},
      VulkanInvocationOperand{spec.parameters, 4, {}},
      VulkanInvocationOperand{spec.masses, 4, {}},
      VulkanInvocationOperand{spec.candidates, 4, {}},
      VulkanInvocationOperand{masks, 4, {}}};
  std::optional<detail::SingleGpuFloat32InternalShaderInvocation> invocation;
  if (invocation_arguments)
    invocation.emplace(detail::SingleGpuFloat32InternalShaderInvocation{
        *invocation_arguments, invocation_operands,
        VulkanComputePipelineVariant::Canonical, kIntegerSamplingMassSpv,
        offsetof(SamplingMassPushConstants, argument_address), spec.invocation_root});
  SingleGpuFloat32DispatchObservation observation;
  observation.inputs = {spec.logits, spec.peaks, spec.parameters};
  if (spec.suppression_masks) observation.inputs.push_back(masks);
  observation.outputs = {spec.masses, spec.candidates};
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.width;
  return detail::prepare_single_gpu_float32_internal_shader(
      {runtime, kIntegerSamplingMassDirectSpv,
       {spec.logits, spec.peaks, spec.parameters, spec.masses, spec.candidates, masks},
       std::as_bytes(std::span(&push, 1)), VulkanKernelId::IntegerSamplingMass,
       {std::min(width / 256u + (width % 256u != 0),
                 runtime->capability_snapshot().max_workgroup_count_x), rows, 1}, correlation,
       {spec.rows, spec.width, 0, sizes[0] + sizes[1] + sizes[2], 0,
        sizes[3] + sizes[4], 0},
       VulkanComputePipelineVariant::Canonical, std::move(observation)},
      invocation ? &*invocation : nullptr);
}

// Derive one vocabulary-sized inventory for planning and acquisition. Masses
// need2N words; A plus the rounded histogram supplies at least that much space.
SingleGpuSamplingScratchLayout::SingleGpuSamplingScratchLayout(std::size_t width)
    : width_(width),
      histogram_words_(checked_multiply(width / 256 + (width % 256 != 0), 256,
                                         "sampling scratch histogram overflows")),
      byte_size_(checked_multiply(checked_add(checked_multiply(width, 2,
          "sampling scratch indices overflow"), histogram_words_,
          "sampling scratch words overflow"), 4, "sampling scratch bytes overflow")) {
  to_u32(width, "invalid sampling scratch vocabulary");
  to_u32(checked_multiply(width, 2, "sampling mass words overflow"),
         "sampling mass word index overflows");
  to_u32(histogram_words_, "sampling histogram word index overflows");
}

// Borrow an exact range with its original storage owner. This changes no
// allocation or reservation; the caller orders the aliased phases on the GPU.
VulkanBufferSlice SingleGpuSamplingScratchLayout::view(
    const VulkanBufferSlice &backing, Role role) const {
  const auto runtime = common_runtime(backing, backing);
  validate_slice(backing, runtime->place(), byte_size_, "invalid sampling scratch backing extent");
  std::size_t offset = 0, words = 0;
  switch (role) {
  case Role::IndexA: words = width_; break;
  case Role::Histogram: offset = width_; words = histogram_words_; break;
  case Role::IndexB: offset = width_ + histogram_words_; words = width_; break;
  case Role::Masses: words = width_ * 2; break;
  default: throw std::invalid_argument("unknown sampling scratch role");
  }
  auto result = backing;
  result.offset_bytes = checked_add(backing.offset_bytes, offset * 4,
                                    "sampling scratch view offset overflows");
  result.size_bytes = words * 4;
  return result;
}

// Prepare one radix phase using the same caller-owned generations and common
// BDA command owner. No allocation policy, candidate policy or wait lives here.
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_sampling_radix(
    const SingleGpuSamplingRadixSpec &spec, SingleGpuSamplingRadixPhase phase,
    unsigned pass_byte, const VulkanBufferSlice *invocation_arguments) {
  if (pass_byte >= 4)
    throw std::invalid_argument("invalid sampling radix byte");
  const auto rows = to_u32(spec.rows, "invalid sampling radix rows");
  const auto width = to_u32(spec.width, "invalid sampling radix width");
  const auto blocks = width / 256u + (width % 256u != 0);
  const auto elements = checked_multiply(spec.rows, spec.width,
                                         "sampling radix extent overflows");
  const auto counters = checked_multiply(
      checked_multiply(spec.rows, blocks, "sampling radix blocks overflow"),
      256, "sampling radix counters overflow");
  to_u32(elements, "sampling radix index overflows");
  to_u32(counters, "sampling radix histogram index overflows");
  const auto masks = spec.suppression_masks.value_or(spec.parameters);
  const auto mask_row_bytes = checked_multiply(
      spec.width / 32 + (spec.width % 32 != 0), 4,
      "sampling radix mask row overflows");
  const auto mask_rows = spec.suppression_masks ?
      to_u32(masks.size_bytes / mask_row_bytes, "sampling radix mask is empty") : 0;
  if (spec.suppression_masks && masks.size_bytes % mask_row_bytes != 0)
    throw std::invalid_argument("sampling radix mask has incomplete row");
  to_u32(masks.size_bytes / 4, "sampling radix mask index overflows");
  const std::array operands{spec.logits, spec.parameters, spec.index_a,
                            spec.index_b, spec.histogram, masks};
  const std::array sizes{
      checked_multiply(elements, 4, "sampling radix logits bytes overflow"),
      checked_multiply(spec.rows, kVulkanSamplingParameterWords * 4,
                       "sampling radix parameters overflow"),
      checked_multiply(elements, 4, "sampling radix index bytes overflow"),
      checked_multiply(elements, 4, "sampling radix index bytes overflow"),
      checked_multiply(counters, 4, "sampling radix histogram bytes overflow"),
      masks.size_bytes};
  auto runtime = common_runtime(spec.logits, spec.index_b);
  for (std::size_t index = 0; index < operands.size(); ++index) {
    common_runtime(operands[index], spec.index_b);
    validate_slice(operands[index], runtime->place(), sizes[index],
                   "invalid sampling radix operand extent");
    for (const auto output : {std::size_t{2}, std::size_t{3}, std::size_t{4}})
      if (index != output && overlaps(operands[index], sizes[index],
                                      operands[output], sizes[output]))
        throw std::invalid_argument("sampling radix scratch aliases an operand");
  }
  if (spec.invocation_root && !invocation_arguments)
    throw std::invalid_argument("sampling radix root requires a frame");
  std::span<const std::uint32_t> direct_shader, frame_shader;
  VulkanKernelId kernel;
  switch (phase) {
  case SingleGpuSamplingRadixPhase::Histogram:
    direct_shader = kIntegerSamplingRadix0DirectSpv;
    frame_shader = kIntegerSamplingRadix0Spv;
    kernel = VulkanKernelId::IntegerSamplingHistogram;
    break;
  case SingleGpuSamplingRadixPhase::Prefix:
    direct_shader = kIntegerSamplingRadix1DirectSpv;
    frame_shader = kIntegerSamplingRadix1Spv;
    kernel = VulkanKernelId::IntegerSamplingBinPrefix;
    break;
  case SingleGpuSamplingRadixPhase::Scatter:
    direct_shader = kIntegerSamplingRadix2DirectSpv;
    frame_shader = kIntegerSamplingRadix2Spv;
    kernel = VulkanKernelId::IntegerSamplingScatter;
    break;
  default:
    throw std::invalid_argument("invalid sampling radix phase");
  }
  SamplingRadixPushConstants push{rows, width, 0, {}, pass_byte, mask_rows};
  if (!invocation_arguments)
    for (std::size_t index = 0; index < operands.size(); ++index)
      push.direct_addresses[index] = operands[index].buffer.device_address() +
                                    operands[index].offset_bytes;
  const std::array ports{
      VulkanInvocationOperand{spec.logits, 4, {}},
      VulkanInvocationOperand{spec.parameters, 4, {}},
      VulkanInvocationOperand{spec.index_a, 4, {}},
      VulkanInvocationOperand{spec.index_b, 4, {}},
      VulkanInvocationOperand{spec.histogram, 4, {}},
      VulkanInvocationOperand{masks, 4, {}}};
  std::optional<detail::SingleGpuFloat32InternalShaderInvocation> invocation;
  if (invocation_arguments)
    invocation.emplace(detail::SingleGpuFloat32InternalShaderInvocation{
        *invocation_arguments, ports, VulkanComputePipelineVariant::Canonical,
        frame_shader, offsetof(SamplingRadixPushConstants, argument_address),
        spec.invocation_root});
  SingleGpuFloat32DispatchObservation observation;
  observation.inputs = {spec.logits, spec.parameters, spec.index_a, spec.index_b};
  if (spec.suppression_masks) observation.inputs.push_back(masks);
  observation.outputs = {spec.index_a, spec.index_b, spec.histogram};
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.width;
  const VulkanDispatchWorkgroups groups =
      phase == SingleGpuSamplingRadixPhase::Prefix
          ? VulkanDispatchWorkgroups{rows, 1, 1}
          : VulkanDispatchWorkgroups{std::min(blocks,
                runtime->capability_snapshot().max_workgroup_count_x), rows, 1};
  return detail::prepare_single_gpu_float32_internal_shader(
      {runtime, direct_shader,
       {spec.logits, spec.parameters, spec.index_a, spec.index_b, spec.histogram, masks},
       std::as_bytes(std::span(&push, 1)), kernel, groups, correlation,
       {spec.rows, spec.width, 0, sizes[0] + sizes[1], 0, sizes[2] + sizes[4], 0},
       VulkanComputePipelineVariant::Canonical, std::move(observation)},
      invocation ? &*invocation : nullptr);
}

// Declare the in-place mass mutation and retain it through the existing BDA
// owner. Exact top-p arithmetic and invalid-row handling stay on the device;
// this preparation does not read a logit/mass or create a host dependency.
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_sampling_nucleus(
    const SingleGpuSamplingNucleusSpec &spec,
    const VulkanBufferSlice *invocation_arguments) {
  const auto rows = to_u32(spec.rows, "invalid sampling nucleus rows");
  const auto width = to_u32(spec.width, "invalid sampling nucleus width");
  const auto elements = checked_multiply(spec.rows, spec.width,
                                         "sampling nucleus extent overflows");
  to_u32(checked_multiply(elements, 2, "sampling nucleus mass words overflow"),
         "sampling nucleus mass index overflows");
  const auto parameter_words = checked_multiply(
      spec.rows, kVulkanSamplingParameterWords, "sampling nucleus parameters overflow");
  to_u32(parameter_words, "sampling nucleus parameter index overflows");
  const auto mass_bytes = checked_multiply(elements, 8, "sampling nucleus mass bytes overflow");
  const auto parameter_bytes = checked_multiply(parameter_words, 4,
                                               "sampling nucleus parameter bytes overflow");
  auto runtime = common_runtime(spec.masses, spec.parameters);
  validate_slice(spec.masses, runtime->place(), mass_bytes,
                 "invalid sampling nucleus mass extent");
  validate_slice(spec.parameters, runtime->place(), parameter_bytes,
                 "invalid sampling nucleus parameter extent");
  if (overlaps(spec.masses, mass_bytes, spec.parameters, parameter_bytes))
    throw std::invalid_argument("sampling nucleus parameters alias masses");
  if (spec.invocation_root && !invocation_arguments)
    throw std::invalid_argument("sampling nucleus root requires a frame");
  SamplingNucleusPushConstants push{rows, width, 0, {}};
  if (!invocation_arguments) {
    push.direct_addresses[0] = spec.masses.buffer.device_address() + spec.masses.offset_bytes;
    push.direct_addresses[1] = spec.parameters.buffer.device_address() + spec.parameters.offset_bytes;
  }
  const std::array ports{VulkanInvocationOperand{spec.masses, 4, {}},
                          VulkanInvocationOperand{spec.parameters, 4, {}}};
  std::optional<detail::SingleGpuFloat32InternalShaderInvocation> invocation;
  if (invocation_arguments)
    invocation.emplace(detail::SingleGpuFloat32InternalShaderInvocation{
        *invocation_arguments, ports, VulkanComputePipelineVariant::Canonical,
        kIntegerSamplingNucleusSpv, offsetof(SamplingNucleusPushConstants, argument_address),
        spec.invocation_root});
  SingleGpuFloat32DispatchObservation observation;
  observation.inputs = {spec.masses, spec.parameters};
  observation.outputs = {spec.masses};
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.width;
  return detail::prepare_single_gpu_float32_internal_shader(
      {runtime, kIntegerSamplingNucleusDirectSpv, {spec.masses, spec.parameters},
       std::as_bytes(std::span(&push, 1)), VulkanKernelId::IntegerSamplingNucleus,
       {rows, 1, 1}, correlation, {spec.rows, spec.width, 0, mass_bytes, 0, mass_bytes, 0},
       VulkanComputePipelineVariant::Canonical, std::move(observation)},
      invocation ? &*invocation : nullptr);
}

// Checks compatibility without consuming any prepared logical dispatch.
bool can_prepare_single_gpu_float32_rmsnorm_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches) {
  if (dispatches.size() < 2)
    return false;
  const auto *first_impl =
      dispatches.front() ? dispatches.front()->impl_.get() : nullptr;
  if (!first_impl || !first_impl->rmsnorm_buffers ||
      first_impl->rmsnorm_buffers->members.size() != 1)
    return false;
  const auto &first = *first_impl->rmsnorm_buffers;
  // This optional merger replaces compact physical banks. A strided bank
  // already executes all selected rows through the same canonical dispatch;
  // preserve its range rather than applying the compact override contract.
  if (first.input_row_stride != first.width)
    return false;
  std::size_t expected_contiguous_input_offset = first.input.offset_bytes;
  for (const auto *dispatch : dispatches) {
    const auto *impl = dispatch ? dispatch->impl_.get() : nullptr;
    if (!impl || !impl->rmsnorm_buffers ||
        impl->rmsnorm_buffers->members.size() != 1)
      return false;
    const auto &rmsnorm = *impl->rmsnorm_buffers;
    const auto contiguous_input =
        !first.gather_members &&
        rmsnorm.input.buffer.storage_identity() ==
            first.input.buffer.storage_identity() &&
        rmsnorm.input.offset_bytes == expected_contiguous_input_offset;
    const auto gathered_input =
        first.gather_members &&
        rmsnorm.input.buffer.storage_identity() ==
            first.input.buffer.storage_identity() &&
        rmsnorm.input.offset_bytes == first.input.offset_bytes;
    if (rmsnorm.input_row_stride != first.input_row_stride ||
        rmsnorm.width != first.width || rmsnorm.epsilon != first.epsilon ||
        rmsnorm.weight_kind != first.weight_kind ||
        rmsnorm.activation != first.activation ||
        rmsnorm.gather_members != first.gather_members ||
        rmsnorm.scatter_members != first.scatter_members ||
        rmsnorm.weight_rows != first.weight_rows ||
        (!contiguous_input && !gathered_input) ||
        rmsnorm.output.buffer.storage_identity() !=
            first.output.buffer.storage_identity() ||
        rmsnorm.output.offset_bytes != first.output.offset_bytes ||
        rmsnorm.weight.buffer.storage_identity() !=
            first.weight.buffer.storage_identity() ||
        rmsnorm.weight.offset_bytes != first.weight.offset_bytes ||
        rmsnorm.weight.size_bytes != first.weight.size_bytes)
      return false;
    if (!first.gather_members) {
      const auto next = checked::try_add(expected_contiguous_input_offset,
                                         rmsnorm.input.size_bytes);
      if (!next)
        return false;
      expected_contiguous_input_offset = next.value();
    }
  }
  return true;
}

// Replaces a compatible RMSNorm set transactionally after physical
// preparation succeeds.
PreparedSingleGpuFloat32Dispatch try_prepare_single_gpu_float32_rmsnorm_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches,
    std::optional<VulkanBufferSlice> packed_input_override, bool gather_members,
    std::optional<VulkanBufferSlice> packed_output_override) {
  if (!can_prepare_single_gpu_float32_rmsnorm_batch(dispatches))
    return {};
  const auto &first = *dispatches.front()->impl_->rmsnorm_buffers;
  std::size_t packed_rows = 0;
  std::vector<SingleGpuFloat32RmsNormSpec::Member> members;
  members.reserve(dispatches.size());
  for (const auto *dispatch : dispatches) {
    const auto &rmsnorm = *dispatch->impl_->rmsnorm_buffers;
    const auto begin = packed_rows;
    packed_rows = checked_add(begin, rmsnorm.packed_rows,
                              "RMSNorm batch row count overflows");
    auto member = rmsnorm.members.front();
    member.packed_row_begin = begin;
    member.packed_row_end = packed_rows;
    members.push_back(std::move(member));
  }
  auto packed_input = first.input;
  auto packed_output = first.output;
  const auto bytes = checked_multiply(
      checked_multiply(packed_rows, first.width,
                       "RMSNorm batch size overflows"),
      first.activation.input_element_bytes, "RMSNorm batch bytes overflow");
  const auto output_bytes = checked_multiply(
      packed_rows * first.width, first.activation.output_element_bytes,
      "RMSNorm batch output bytes overflow");
  packed_input.size_bytes = bytes;
  packed_output.size_bytes = output_bytes;
  if (packed_input_override) {
    if (packed_input_override->size_bytes < bytes)
      throw std::invalid_argument("packed RMSNorm input is too small");
    packed_input = *packed_input_override;
    packed_input.size_bytes = bytes;
  }
  if (packed_output_override) {
    if (packed_output_override->size_bytes < output_bytes)
      throw std::invalid_argument("packed RMSNorm output is too small");
    packed_output = *packed_output_override;
    packed_output.size_bytes = output_bytes;
  }
  const auto *invocation_arguments =
      dispatches.front()->impl_->invocation_arguments
          ? &*dispatches.front()->impl_->invocation_arguments
          : nullptr;
  auto combined = prepare_single_gpu_float32_rmsnorm(
      {packed_input, first.weight, packed_output, packed_rows, first.width,
       first.epsilon, first.weight_kind,
       dispatches.front()->record().correlation, std::move(members),
       gather_members && first.gather_members, first.scatter_members,
       first.activation, first.input_row_stride,
       dispatches.front()->impl_->invocation_root, first.weight_rows},
      invocation_arguments);
  for (auto *dispatch : dispatches)
    dispatch->cancel_before_submission();
  return combined;
}


// Preserves the materialized residual as an independently observable output,
// then reloads that selected-width value before normalization. This matches
// the storage boundary of the two-dispatch form while removing its second
// command and global synchronization point.
namespace {

// One pure lowering preserves the ordinary fused operation's storage boundary,
// dual-output alias rules and immutable-weight authority for every invocation.
class ValidatedResidualRmsNormOperands final {
public:
  const std::uint32_t rows, width;
  const std::size_t bytes, weight_bytes;
  const std::shared_ptr<VulkanRuntime> runtime;
  const DescriptorBinding lhs_binding, rhs_binding, weight_binding,
      residual_binding, norm_binding;
  const VulkanDeviceWorkload workload;
};

ValidatedResidualRmsNormOperands
validate_float32_operands(const SingleGpuFloat32ResidualRmsNormSpec &spec) {
  if (!std::isfinite(spec.epsilon) || spec.epsilon <= 0.0f ||
      (spec.weight_kind != RmsNormWeightKind::Direct &&
       spec.weight_kind != RmsNormWeightKind::OnePlusWeight))
    throw std::invalid_argument("invalid fused residual/RMSNorm parameters");
  const auto rows = to_u32(spec.rows, "invalid fused residual/RMSNorm rows");
  const auto width = to_u32(spec.width, "invalid fused residual/RMSNorm width");
  const auto elements = checked_multiply(
      spec.rows, spec.width, "fused residual/RMSNorm size overflow");
  if (spec.activation.input != VulkanActivationStorageImplementation::Float32 ||
      spec.activation.output !=
          VulkanActivationStorageImplementation::Float32 ||
      spec.activation.input_element_bytes != sizeof(float) ||
      spec.activation.output_element_bytes != sizeof(float))
    throw std::invalid_argument(
        "fused residual/RMSNorm requires Float32 activation storage");
  const auto bytes =
      checked_multiply(elements, spec.activation.input_element_bytes,
                       "fused residual/RMSNorm byte size overflow");
  const auto weight_bytes = checked_multiply(
      spec.width, sizeof(float), "fused residual/RMSNorm weight overflow");
  auto runtime = common_runtime(spec.lhs, spec.residual_output);
  validate_vulkan_operand_slice(spec.lhs, runtime->place(), bytes,
                                spec.activation.input_element_bytes,
                                "invalid fused residual/RMSNorm lhs");
  validate_vulkan_operand_slice(spec.rhs, runtime->place(), bytes,
                                spec.activation.input_element_bytes,
                                "invalid fused residual/RMSNorm rhs");
  validate_slice(spec.weight, runtime->place(), weight_bytes,
                 "invalid fused residual/RMSNorm weight");
  validate_vulkan_operand_slice(spec.residual_output, runtime->place(), bytes,
                                spec.activation.output_element_bytes,
                                "invalid fused residual output");
  validate_vulkan_operand_slice(spec.norm_output, runtime->place(), bytes,
                                spec.activation.output_element_bytes,
                                "invalid fused RMSNorm output");
  if (spec.rhs.buffer.runtime() != runtime ||
      spec.weight.buffer.runtime() != runtime ||
      spec.norm_output.buffer.runtime() != runtime)
    throw std::invalid_argument(
        "fused residual/RMSNorm buffers use different runtimes");
  const auto exact_alias = [](const auto &left, const auto &right) {
    return left.buffer.storage_identity() == right.buffer.storage_identity() &&
           left.offset_bytes == right.offset_bytes;
  };
  if ((overlaps(spec.lhs, bytes, spec.residual_output, bytes) &&
       !exact_alias(spec.lhs, spec.residual_output)) ||
      (overlaps(spec.rhs, bytes, spec.residual_output, bytes) &&
       !exact_alias(spec.rhs, spec.residual_output)) ||
      overlaps(spec.norm_output, bytes, spec.lhs, bytes) ||
      overlaps(spec.norm_output, bytes, spec.rhs, bytes) ||
      overlaps(spec.norm_output, bytes, spec.residual_output, bytes) ||
      overlaps(spec.weight, weight_bytes, spec.residual_output, bytes) ||
      overlaps(spec.weight, weight_bytes, spec.norm_output, bytes))
    throw std::invalid_argument(
        "invalid fused residual/RMSNorm ownership or alias");

  const auto lhs_binding = vulkan_operand_descriptor_binding(
      spec.lhs, bytes, spec.activation.input_element_bytes, *runtime);
  const auto rhs_binding = vulkan_operand_descriptor_binding(
      spec.rhs, bytes, spec.activation.input_element_bytes, *runtime);
  const auto weight_binding =
      descriptor_binding(spec.weight, weight_bytes, *runtime);
  const auto residual_binding = vulkan_operand_descriptor_binding(
      spec.residual_output, bytes, spec.activation.output_element_bytes,
      *runtime);
  const auto norm_binding = vulkan_operand_descriptor_binding(
      spec.norm_output, bytes, spec.activation.output_element_bytes, *runtime);
  const auto input_read_bytes =
      checked_multiply(bytes, std::size_t{4},
                       "fused residual/RMSNorm input-read bytes overflow");
  const auto output_bytes = checked_multiply(
      bytes, std::size_t{2}, "fused residual/RMSNorm output bytes overflow");
  const auto per_element_operations =
      spec.weight_kind == RmsNormWeightKind::OnePlusWeight ? std::size_t{6}
                                                           : std::size_t{5};
  const auto element_operations =
      checked_multiply(elements, per_element_operations,
                       "fused residual/RMSNorm useful work overflows");
  const auto row_operations = checked_multiply(
      spec.rows, std::size_t{3}, "fused residual/RMSNorm row work overflows");
  const VulkanDeviceWorkload workload{
      spec.rows,
      spec.width,
      0,
      input_read_bytes,
      weight_bytes,
      output_bytes,
      checked_add(element_operations, row_operations,
                  "fused residual/RMSNorm useful work overflows")};
  return {rows,
          width,
          bytes,
          weight_bytes,
          std::move(runtime),
          lhs_binding,
          rhs_binding,
          weight_binding,
          residual_binding,
          norm_binding,
          workload};
}

} // namespace

// Checks binary-elementwise compatibility without consuming logical owners.
bool can_prepare_single_gpu_float32_binary_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches) {
  if (dispatches.size() < 2)
    return false;
  const auto *first_impl =
      dispatches.front() ? dispatches.front()->impl_.get() : nullptr;
  if (!first_impl || !first_impl->binary_elementwise_buffers ||
      first_impl->binary_elementwise_buffers->members.size() != 1)
    return false;
  const auto &first = *first_impl->binary_elementwise_buffers;
  std::size_t expected_contiguous_left_offset = first.left.offset_bytes;
  for (const auto *dispatch : dispatches) {
    const auto *impl = dispatch ? dispatch->impl_.get() : nullptr;
    if (!impl || !impl->binary_elementwise_buffers ||
        impl->binary_elementwise_buffers->members.size() != 1)
      return false;
    const auto &binary = *impl->binary_elementwise_buffers;
    const auto contiguous_left =
        !first.gather_left_members &&
        binary.left.buffer.storage_identity() ==
            first.left.buffer.storage_identity() &&
        binary.left.offset_bytes == expected_contiguous_left_offset;
    const auto gathered_left =
        first.gather_left_members &&
        binary.left.buffer.storage_identity() ==
            first.left.buffer.storage_identity() &&
        binary.left.offset_bytes == first.left.offset_bytes;
    const auto contiguous_in_place_output =
        !first.gather_left_members &&
        binary.output.buffer.storage_identity() ==
            binary.left.buffer.storage_identity() &&
        binary.output.offset_bytes == binary.left.offset_bytes;
    const auto gathered_output =
        first.gather_left_members &&
        binary.output.buffer.storage_identity() ==
            first.output.buffer.storage_identity() &&
        binary.output.offset_bytes == first.output.offset_bytes;
    if (binary.kind != first.kind || binary.width != first.width ||
        binary.activation != first.activation ||
        binary.rhs_float32 != first.rhs_float32 ||
        binary.gather_left_members != first.gather_left_members ||
        (!contiguous_left && !gathered_left) ||
        binary.right.buffer.storage_identity() !=
            first.right.buffer.storage_identity() ||
        binary.right.offset_bytes != first.right.offset_bytes ||
        (!contiguous_in_place_output && !gathered_output))
      return false;
    if (!first.gather_left_members) {
      const auto next = checked::try_add(expected_contiguous_left_offset,
                                         binary.left.size_bytes);
      if (!next)
        return false;
      expected_contiguous_left_offset = next.value();
    }
  }
  return true;
}

// Replaces compatible binary-elementwise commands only after exact physical
// gather, compute, and scatter preparation succeeds.
PreparedSingleGpuFloat32Dispatch try_prepare_single_gpu_float32_binary_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches,
    std::optional<VulkanBufferSlice> packed_output_override,
    bool scatter_members, std::optional<VulkanBufferSlice> packed_left_override,
    std::optional<VulkanBufferSlice> packed_right_override,
    bool gather_overridden_left) {
  if (!can_prepare_single_gpu_float32_binary_batch(dispatches))
    return {};
  const auto &first = *dispatches.front()->impl_->binary_elementwise_buffers;
  std::size_t element_count = 0;
  std::vector<SingleGpuFloat32BinaryMember> members;
  members.reserve(dispatches.size());
  for (const auto *dispatch : dispatches) {
    const auto &binary = *dispatch->impl_->binary_elementwise_buffers;
    const auto begin = element_count;
    element_count = checked_add(begin, binary.element_count,
                                "binary batch element count overflows");
    auto member = binary.members.front();
    member.element_begin = begin;
    member.element_end = element_count;
    members.push_back(std::move(member));
  }
  auto packed_left = first.left;
  auto packed_right = first.right;
  auto packed_output = first.output;
  const auto bytes =
      checked_multiply(element_count, first.activation.input_element_bytes,
                       "binary batch bytes overflow");
  const auto right_bytes = checked_multiply(
      element_count,
      first.rhs_float32 ? sizeof(float) : first.activation.input_element_bytes,
      "binary batch RHS bytes overflow");
  packed_left.size_bytes = bytes;
  packed_right.size_bytes = right_bytes;
  packed_output.size_bytes = bytes;
  if (packed_left_override) {
    if (packed_left_override->size_bytes < bytes)
      throw std::invalid_argument("packed binary left input is too small");
    packed_left = *packed_left_override;
    packed_left.size_bytes = bytes;
  }
  if (packed_right_override) {
    if (packed_right_override->size_bytes < right_bytes)
      throw std::invalid_argument("packed binary right input is too small");
    packed_right = *packed_right_override;
    packed_right.size_bytes = right_bytes;
  }
  if (packed_output_override) {
    if (packed_output_override->size_bytes < bytes)
      throw std::invalid_argument("packed binary output is too small");
    packed_output = *packed_output_override;
    packed_output.size_bytes = bytes;
  }
  const auto *invocation_arguments =
      dispatches.front()->impl_->invocation_arguments
          ? &*dispatches.front()->impl_->invocation_arguments
          : nullptr;
  PreparedSingleGpuFloat32Dispatch combined;
  switch (first.kind) {
  case PreparedSingleGpuFloat32Dispatch::Impl::BinaryElementwiseKind::
      ResidualAdd:
    if (first.width == 0 || element_count % first.width != 0)
      throw std::invalid_argument("invalid residual batch row geometry");
    combined = prepare_single_gpu_float32_residual_add(
        {packed_left, packed_right, packed_output, element_count / first.width,
         first.width, dispatches.front()->record().correlation,
         std::move(members), true, scatter_members,
         (!packed_left_override || gather_overridden_left) &&
             first.gather_left_members,
         first.activation, first.rhs_float32,
         dispatches.front()->impl_->invocation_root},
        invocation_arguments);
    break;
  case PreparedSingleGpuFloat32Dispatch::Impl::BinaryElementwiseKind::
      SiluMultiply:
    combined = prepare_single_gpu_float32_silu_multiply(
        {packed_left, packed_right, packed_output, element_count,
         dispatches.front()->record().correlation, std::move(members), false,
         first.activation, dispatches.front()->impl_->invocation_root},
        invocation_arguments);
    break;
  case PreparedSingleGpuFloat32Dispatch::Impl::BinaryElementwiseKind::
      GeluMultiply:
    throw std::invalid_argument("GELU batching is not prepared");
  }
  for (auto *dispatch : dispatches)
    dispatch->cancel_before_submission();
  return combined;
}

namespace {

// Ordinary and retained preparation share the same geometry/range/alias
// contract. These immutable results carry no invocation lease of their own.
class ValidatedGroupedGateOperands final {
public:
  const std::size_t count, input_bytes, output_bytes;
  const std::uint32_t operation;
  const std::shared_ptr<VulkanRuntime> runtime;
  const DescriptorBinding input_binding, output_binding;
};

ValidatedGroupedGateOperands validate_float32_operands(
    const SingleGpuFloat32GroupedGateActivationSpec &spec) {
  if (!spec.rows || !spec.width ||
      spec.combined_row_stride_elements <
          checked_multiply(spec.width, std::size_t{2},
                           "grouped gate activation width overflows") ||
      spec.output_row_stride_elements < spec.width ||
      spec.activation.input != spec.activation.output ||
      spec.activation.input_element_bytes !=
          spec.activation.output_element_bytes)
    throw std::invalid_argument("invalid grouped gate activation geometry");
  const auto operation = [&] {
    switch (spec.kind) {
    case SingleGpuFloat32GatedActivationKind::SiluMultiply:
      return std::uint32_t{0};
    case SingleGpuFloat32GatedActivationKind::GeluMultiply:
      return std::uint32_t{1};
    case SingleGpuFloat32GatedActivationKind::ClippedSwiGlu:
      if (!std::isfinite(spec.clipped_swiglu_limit) ||
          spec.clipped_swiglu_limit <= 0.0f)
        throw std::invalid_argument("invalid grouped clipped SwiGLU limit");
      return std::uint32_t{2};
    }
    throw std::invalid_argument("invalid grouped gate activation kind");
  }();
  const auto input_elements = checked_add(
      checked_multiply(spec.rows - 1, spec.combined_row_stride_elements,
                       "grouped gate activation input extent overflows"),
      checked_multiply(spec.width, std::size_t{2},
                       "grouped gate activation input extent overflows"),
      "grouped gate activation input extent overflows");
  const auto output_elements = checked_add(
      checked_multiply(spec.rows - 1, spec.output_row_stride_elements,
                       "grouped gate activation output extent overflows"),
      spec.width, "grouped gate activation output extent overflows");
  const auto input_bytes =
      checked_multiply(input_elements, spec.activation.input_element_bytes,
                       "grouped gate activation input bytes overflow");
  const auto output_bytes =
      checked_multiply(output_elements, spec.activation.output_element_bytes,
                       "grouped gate activation output bytes overflow");
  const auto count = checked_multiply(
      spec.rows, spec.width, "grouped gate activation count overflows");
  (void)to_u32(count, "grouped gate activation count exceeds shader range");
  auto runtime = common_runtime(spec.combined, spec.output);
  validate_vulkan_operand_slice(spec.combined, runtime->place(), input_bytes,
                                spec.activation.input_element_bytes,
                                "invalid grouped gate activation input");
  validate_vulkan_operand_slice(spec.output, runtime->place(), output_bytes,
                                spec.activation.output_element_bytes,
                                "invalid grouped gate activation output");
  if (overlaps(spec.combined, input_bytes, spec.output, output_bytes))
    throw std::invalid_argument(
        "grouped gate activation output aliases its input");
  const auto input_binding = vulkan_operand_descriptor_binding(
      spec.combined, input_bytes, spec.activation.input_element_bytes,
      *runtime);
  const auto output_binding = vulkan_operand_descriptor_binding(
      spec.output, output_bytes, spec.activation.output_element_bytes,
      *runtime);
  return {count,         input_bytes,        output_bytes,
          operation,     std::move(runtime), input_binding,
          output_binding};
}

class ValidatedRowSigmoidOperands final {
public:
  const std::uint32_t count;
  const std::size_t bytes, gate_bytes;
  const std::shared_ptr<VulkanRuntime> runtime;
  const DescriptorBinding input, gate, output;
};

ValidatedRowSigmoidOperands
validate_float32_operands(const SingleGpuFloat32RowSigmoidMultiplySpec &spec) {
  if (!spec.rows || !spec.width ||
      spec.activation.input != spec.activation.output ||
      spec.activation.input_element_bytes !=
          spec.activation.output_element_bytes)
    throw std::invalid_argument("invalid row sigmoid geometry or storage");
  const auto elements = checked_multiply(spec.rows, spec.width,
                                         "row sigmoid element count overflows");
  const auto count = to_u32(elements, "row sigmoid count exceeds shader range");
  const auto bytes =
      checked_multiply(elements, spec.activation.input_element_bytes,
                       "row sigmoid byte count overflows");
  const auto gate_last = checked_add(
      checked_multiply(spec.rows - 1, spec.gate_row_stride_elements,
                        "row sigmoid gate row extent overflows"),
      checked_multiply(spec.width - 1, spec.gate_column_stride_elements,
                        "row sigmoid gate column extent overflows"),
      "row sigmoid gate extent overflows");
  (void)to_u32_offset(gate_last, "row sigmoid gate exceeds shader range");
  const auto gate_bytes = checked_multiply(
      checked_add(gate_last, 1, "row sigmoid gate extent overflows"),
      spec.activation.input_element_bytes, "row sigmoid gate bytes overflow");
  auto runtime = common_runtime(spec.input, spec.output);
  validate_vulkan_operand_slice(spec.input, runtime->place(), bytes,
                                spec.activation.input_element_bytes,
                                "invalid row sigmoid input");
  validate_vulkan_operand_slice(spec.gates, runtime->place(), gate_bytes,
                                spec.activation.input_element_bytes,
                                "invalid row sigmoid gates");
  validate_vulkan_operand_slice(spec.output, runtime->place(), bytes,
                                spec.activation.output_element_bytes,
                                "invalid row sigmoid output");
  if (spec.gates.buffer.runtime() != runtime)
    throw std::invalid_argument("row sigmoid buffers use different runtimes");
  const bool exact_input = spec.input.buffer.storage_identity() ==
                               spec.output.buffer.storage_identity() &&
                           spec.input.offset_bytes == spec.output.offset_bytes;
  if ((overlaps(spec.input, bytes, spec.output, bytes) && !exact_input) ||
      overlaps(spec.gates, gate_bytes, spec.output, bytes))
    throw std::invalid_argument("row sigmoid output aliases live input");
  const auto input = vulkan_operand_descriptor_binding(
      spec.input, bytes, spec.activation.input_element_bytes, *runtime);
  const auto gate = vulkan_operand_descriptor_binding(
      spec.gates, gate_bytes, spec.activation.input_element_bytes, *runtime);
  const auto output = vulkan_operand_descriptor_binding(
      spec.output, bytes, spec.activation.output_element_bytes, *runtime);
  return {count, bytes, gate_bytes, std::move(runtime), input, gate, output};
}

} // namespace

namespace {

// One immutable lowering of the ordinary projection contract. Reusable operand
// binding must use this same validator rather than reconstructing its range,
// activation-transition or immutable-weight alias rules independently.
// Arithmetic kind owns only its real policy/diagnostic variation. All gates
// share one current-range, alias and descriptor validation mechanism.
class GatedActivationMessages final {
public:
  const char *const count;
  const char *const storage;
  const char *const bytes;
  const char *const gate;
  const char *const up;
  const char *const output;
  const char *const runtime;
  const char *const alias;
};

std::size_t gated_activation_index(SingleGpuFloat32GatedActivationKind kind) {
  switch (kind) {
  case SingleGpuFloat32GatedActivationKind::SiluMultiply:
    return 0;
  case SingleGpuFloat32GatedActivationKind::GeluMultiply:
    return 1;
  case SingleGpuFloat32GatedActivationKind::ClippedSwiGlu:
    return 2;
  }
  throw std::invalid_argument("invalid gated activation kind");
}

SingleGpuFloat32GatedActivationKind
gated_activation_kind(VulkanKernelId kernel) {
  switch (kernel) {
  case VulkanKernelId::Float32SiluMultiply:
    return SingleGpuFloat32GatedActivationKind::SiluMultiply;
  case VulkanKernelId::Float32GeluMultiply:
    return SingleGpuFloat32GatedActivationKind::GeluMultiply;
  case VulkanKernelId::Float32GptOssSwiGlu:
    return SingleGpuFloat32GatedActivationKind::ClippedSwiGlu;
  default:
    throw std::logic_error("retained gated activation kernel is invalid");
  }
}

class ValidatedGatedActivationOperands final {
public:
  const std::uint32_t count;
  const std::size_t bytes;
  const std::shared_ptr<VulkanRuntime> runtime;
  const DescriptorBinding gate_binding, up_binding, output_binding;
};

ValidatedGatedActivationOperands
validate_gated_activation_operands(const SingleGpuFloat32SiluMultiplySpec &spec,
                                   SingleGpuFloat32GatedActivationKind kind,
                                   float limit) {
  static constexpr std::array messages{
      GatedActivationMessages{"invalid M19.3 SiLU element count",
                              "SiLU activation storage is not uniform",
                              "M19.3 SiLU byte size overflow",
                              "invalid SiLU gate", "invalid SiLU up",
                              "invalid SiLU output",
                              "M19.3 SiLU buffers use different runtimes",
                              "partial M19.3 SiLU output alias is invalid"},
      GatedActivationMessages{"invalid API4.1 GELU element count",
                              "GELU activation storage is not uniform",
                              "API4.1 GELU byte size overflow",
                              "invalid GELU gate", "invalid GELU up",
                              "invalid GELU output",
                              "API4.1 GELU buffers use different runtimes",
                              "partial API4.1 GELU output alias is invalid"},
      GatedActivationMessages{
          "invalid clipped SwiGLU element count",
          "clipped SwiGLU storage is not uniform",
          "clipped SwiGLU byte size overflow", "invalid clipped SwiGLU gate",
          "invalid clipped SwiGLU up", "invalid clipped SwiGLU output",
          "clipped SwiGLU buffers use different runtimes",
          "partial clipped SwiGLU output alias is invalid"}};
  const auto &diagnostic = messages[gated_activation_index(kind)];
  const auto count = to_u32(spec.element_count, diagnostic.count);
  if (kind == SingleGpuFloat32GatedActivationKind::ClippedSwiGlu &&
      (!std::isfinite(limit) || limit <= 0.0f))
    throw std::invalid_argument("invalid clipped SwiGLU limit");
  if (spec.activation.input != spec.activation.output ||
      spec.activation.input_element_bytes !=
          spec.activation.output_element_bytes)
    throw std::invalid_argument(diagnostic.storage);
  const auto bytes =
      checked_multiply(spec.element_count, spec.activation.input_element_bytes,
                       diagnostic.bytes);
  auto runtime = common_runtime(spec.gate, spec.output);
  validate_vulkan_operand_slice(spec.gate, runtime->place(), bytes,
                                spec.activation.input_element_bytes,
                                diagnostic.gate);
  validate_vulkan_operand_slice(spec.up, runtime->place(), bytes,
                                spec.activation.input_element_bytes,
                                diagnostic.up);
  validate_vulkan_operand_slice(spec.output, runtime->place(), bytes,
                                spec.activation.output_element_bytes,
                                diagnostic.output);
  if (spec.up.buffer.runtime() != runtime)
    throw std::invalid_argument(diagnostic.runtime);
  const auto exact_alias = [](const auto &left, const auto &right) {
    return left.buffer.storage_identity() == right.buffer.storage_identity() &&
           left.offset_bytes == right.offset_bytes;
  };
  if ((overlaps(spec.gate, bytes, spec.output, bytes) &&
       !exact_alias(spec.gate, spec.output)) ||
      (overlaps(spec.up, bytes, spec.output, bytes) &&
       !exact_alias(spec.up, spec.output)))
    throw std::invalid_argument(diagnostic.alias);
  const auto gate_binding = vulkan_operand_descriptor_binding(
      spec.gate, bytes, spec.activation.input_element_bytes, *runtime);
  const auto up_binding = vulkan_operand_descriptor_binding(
      spec.up, bytes, spec.activation.input_element_bytes, *runtime);
  const auto output_binding = vulkan_operand_descriptor_binding(
      spec.output, bytes, spec.activation.output_element_bytes, *runtime);
  return {count,        bytes,      std::move(runtime),
          gate_binding, up_binding, output_binding};
}

SingleGpuFloat32SiluMultiplySpec
gated_activation_spec(const SingleGpuFloat32ClippedSwiGluSpec &spec) {
  SingleGpuFloat32SiluMultiplySpec selected;
  selected.gate = spec.gate;
  selected.up = spec.up;
  selected.output = spec.output;
  selected.element_count = spec.element_count;
  selected.correlation = spec.correlation;
  selected.activation = spec.activation;


  selected.invocation_root = spec.invocation_root;
  return selected;
}

ValidatedGatedActivationOperands
validate_float32_operands(const SingleGpuFloat32SiluMultiplySpec &spec,
                          SingleGpuFloat32GatedActivationKind kind) {
  return validate_gated_activation_operands(spec, kind, 0.0f);
}

ValidatedGatedActivationOperands
validate_float32_operands(const SingleGpuFloat32ClippedSwiGluSpec &spec) {
  return validate_gated_activation_operands(
      gated_activation_spec(spec),
      SingleGpuFloat32GatedActivationKind::ClippedSwiGlu, spec.limit);
}

class ValidatedResidualOperands final {
public:
  const std::size_t elements;
  const std::uint32_t count;
  const std::size_t bytes, rhs_bytes, rhs_element_bytes;
  const VulkanActivationKernelBinding shader_binding;
  const std::shared_ptr<VulkanRuntime> runtime;
  const DescriptorBinding lhs_binding, rhs_binding, output_binding;
};

ValidatedResidualOperands
validate_float32_operands(const SingleGpuFloat32ResidualAddSpec &spec) {
  const auto elements = checked_multiply(spec.packed_rows, spec.width,
                                         "M19.1 residual size overflow");
  const auto count = to_u32(elements, "invalid M19.1 residual element count");
  if (spec.activation.input != spec.activation.output ||
      spec.activation.input_element_bytes !=
          spec.activation.output_element_bytes)
    throw std::invalid_argument("residual activation storage is not uniform");
  const auto bytes =
      checked_multiply(elements, spec.activation.input_element_bytes,
                       "M19.1 residual byte size overflow");
  const auto rhs_element_bytes =
      spec.rhs_float32 ? sizeof(float) : spec.activation.input_element_bytes;
  const auto rhs_bytes = checked_multiply(elements, rhs_element_bytes,
                                          "residual RHS bytes overflow");
  auto shader_binding = spec.activation;
  if (spec.rhs_float32) {
    shader_binding.input = VulkanActivationStorageImplementation::Float32;
    shader_binding.input_element_bytes = sizeof(float);
  }
  auto runtime = common_runtime(spec.lhs, spec.output);
  validate_vulkan_operand_slice(spec.lhs, runtime->place(), bytes,
                                spec.activation.input_element_bytes,
                                "invalid residual lhs");
  validate_vulkan_operand_slice(spec.rhs, runtime->place(), rhs_bytes,
                                rhs_element_bytes, "invalid residual rhs");
  validate_vulkan_operand_slice(spec.output, runtime->place(), bytes,
                                spec.activation.output_element_bytes,
                                "invalid residual output");
  if (spec.rhs.buffer.runtime() != runtime)
    throw std::invalid_argument("residual buffers use different runtimes");
  const auto exact_alias = [](const auto &left, const auto &right) {
    return left.buffer.storage_identity() == right.buffer.storage_identity() &&
           left.offset_bytes == right.offset_bytes;
  };
  if ((overlaps(spec.lhs, bytes, spec.output, bytes) &&
       !exact_alias(spec.lhs, spec.output)) ||
      (overlaps(spec.rhs, rhs_bytes, spec.output, bytes) &&
       (rhs_bytes != bytes || !exact_alias(spec.rhs, spec.output))))
    throw std::invalid_argument("partial residual output alias is invalid");
  const auto lhs_binding = vulkan_operand_descriptor_binding(
      spec.lhs, bytes, spec.activation.input_element_bytes, *runtime);
  const auto rhs_binding = vulkan_operand_descriptor_binding(
      spec.rhs, rhs_bytes, rhs_element_bytes, *runtime);
  const auto output_binding = vulkan_operand_descriptor_binding(
      spec.output, bytes, spec.activation.output_element_bytes, *runtime);
  return {elements,
          count,
          bytes,
          rhs_bytes,
          rhs_element_bytes,
          shader_binding,
          std::move(runtime),
          lhs_binding,
          rhs_binding,
          output_binding};
}

class ValidatedRmsNormOperands final {
public:
  const std::uint32_t rows, width;
  const std::size_t input_stride, input_bytes, output_bytes, weight_bytes;
  const std::shared_ptr<VulkanRuntime> runtime;
  const DescriptorBinding input_binding, weight_binding, output_binding;
  const VulkanDeviceWorkload workload;
};

ValidatedRmsNormOperands
validate_float32_operands(const SingleGpuFloat32RmsNormSpec &spec) {
  if (!std::isfinite(spec.epsilon) || spec.epsilon <= 0.0f ||
      (spec.weight_kind != RmsNormWeightKind::Direct &&
       spec.weight_kind != RmsNormWeightKind::OnePlusWeight))
    throw std::invalid_argument("invalid M19.1 RMSNorm parameters");
  const auto rows = to_u32(spec.packed_rows, "invalid M19.1 RMSNorm rows");
  const auto width = to_u32(spec.width, "invalid M19.1 RMSNorm width");
  const auto input_stride = spec.input_row_stride_elements
                                ? spec.input_row_stride_elements
                                : spec.width;
  if (input_stride < spec.width)
    throw std::invalid_argument("invalid RMSNorm input row stride");
  const auto input_elements =
      checked_add(checked_multiply(spec.packed_rows - 1, input_stride,
                                   "RMSNorm strided input extent overflows"),
                  spec.width, "RMSNorm strided input extent overflows");
  (void)to_u32(input_elements, "RMSNorm input exceeds shader index range");
  const auto input_bytes =
      checked_multiply(input_elements, spec.activation.input_element_bytes,
                       "RMSNorm strided input bytes overflow");
  const auto elements = checked_multiply(spec.packed_rows, spec.width,
                                         "M19.1 RMSNorm size overflow");
  const auto bytes =
      checked_multiply(elements, spec.activation.output_element_bytes,
                       "M19.1 RMSNorm byte size overflow");
  if (!spec.weight_rows || spec.packed_rows % spec.weight_rows)
    throw std::invalid_argument("RMSNorm requires complete weight row groups");
  const auto weight_elements = checked_multiply(
      spec.width, spec.weight_rows, "RMSNorm weight row extent overflows");
  (void)to_u32(weight_elements, "RMSNorm weight exceeds shader index range");
  const auto weight_bytes = checked_multiply(weight_elements, sizeof(float),
                                             "M19.1 RMSNorm weight overflow");
  const auto input_read_bytes = checked_multiply(
      checked_multiply(elements, spec.activation.input_element_bytes,
                       "RMSNorm input bytes overflow"),
      std::size_t{2}, "M19.1 RMSNorm input-read bytes overflow");
  const auto per_element_operations =
      spec.weight_kind == RmsNormWeightKind::OnePlusWeight ? std::size_t{5}
                                                           : std::size_t{4};
  const auto element_operations = checked_multiply(
      elements, per_element_operations, "M19.1 RMSNorm useful work overflows");
  const auto row_operations = checked_multiply(
      spec.packed_rows, std::size_t{3}, "M19.1 RMSNorm row work overflows");
  const VulkanDeviceWorkload workload{
      spec.packed_rows,
      spec.width,
      0,
      input_read_bytes,
      weight_bytes,
      bytes,
      checked_add(element_operations, row_operations,
                  "M19.1 RMSNorm useful work overflows")};
  auto runtime = common_runtime(spec.input, spec.output);
  validate_vulkan_operand_slice(spec.input, runtime->place(), input_bytes,
                                spec.activation.input_element_bytes,
                                "invalid RMSNorm input");
  validate_slice(spec.weight, runtime->place(), weight_bytes,
                 "invalid RMSNorm weight");
  validate_vulkan_operand_slice(spec.output, runtime->place(), bytes,
                                spec.activation.output_element_bytes,
                                "invalid RMSNorm output");
  if (spec.weight.buffer.runtime() != runtime ||
      (overlaps(spec.input, input_bytes, spec.output, bytes) &&
       !exact_slice(spec.input, input_bytes, spec.output, bytes)) ||
      overlaps(spec.weight, weight_bytes, spec.output, bytes))
    throw std::invalid_argument("invalid M19.1 RMSNorm ownership or alias");
  const auto input_binding = vulkan_operand_descriptor_binding(
      spec.input, input_bytes, spec.activation.input_element_bytes, *runtime);
  const auto weight_binding =
      descriptor_binding(spec.weight, weight_bytes, *runtime);
  const auto output_binding = vulkan_operand_descriptor_binding(
      spec.output, bytes, spec.activation.output_element_bytes, *runtime);
  return {rows,
          width,
          input_stride,
          input_bytes,
          bytes,
          weight_bytes,
          std::move(runtime),
          input_binding,
          weight_binding,
          output_binding,
          workload};
}

class ValidatedFloat32GemmOperands final {
public:
  const std::uint32_t rows, k, n, n_begin, n_end;
  const bool bf16;
  const std::size_t input_bytes, weight_bytes, output_bytes;
  const std::shared_ptr<VulkanRuntime> runtime;
  const VulkanDeviceWorkload workload;
  const bool uniform_activation, selected_output;
};

// Validate logical GEMM ranges, ownership and arithmetic geometry only.
// Descriptor lowering belongs to native command preparation, not BDA replay.
ValidatedFloat32GemmOperands
validate_float32_operands(const SingleGpuFloat32GemmSpec &spec) {
  const auto rows = to_u32(spec.packed_rows, "invalid M19.1 GEMM rows");
  const auto k = to_u32(spec.k, "invalid M19.1 GEMM K");
  const auto n = to_u32(spec.n, "invalid M19.1 GEMM N");
  if (spec.n_begin >= spec.n_end || spec.n_end > spec.n)
    throw std::invalid_argument("invalid M19.1 GEMM N range");
  const auto n_begin = static_cast<std::uint32_t>(spec.n_begin);
  const auto n_end = static_cast<std::uint32_t>(spec.n_end);
  const auto input_bytes = checked_multiply(
      checked_multiply(spec.packed_rows, spec.k, "GEMM input overflow"),
      spec.activation.input_element_bytes, "GEMM input byte overflow");
  const bool bf16 =
      spec.weight_format == PhysicalGemmWeightFormat::RetainedBf16;
  if (!bf16 && spec.weight_format != PhysicalGemmWeightFormat::Float32)
    throw std::invalid_argument("unsupported single-GPU GEMM weight format");
  const auto weight_bytes = checked_multiply(
      checked_multiply(spec.n, spec.k, "GEMM weight overflow"),
      bf16 ? std::size_t{2} : sizeof(float), "GEMM weight byte overflow");
  const auto output_bytes = checked_multiply(
      checked_multiply(spec.packed_rows, spec.n, "GEMM output overflow"),
      spec.activation.output_element_bytes, "GEMM output byte overflow");
  auto runtime = common_runtime(spec.input, spec.output);
  validate_vulkan_operand_slice(spec.input, runtime->place(), input_bytes,
                                spec.activation.input_element_bytes,
                                "invalid GEMM input");
  if (bf16) {
    if (!spec.weight.buffer.is_valid() ||
        spec.weight.place != runtime->place() ||
        spec.weight.buffer.place() != runtime->place() ||
        !(spec.weight.buffer.usage() &
          vk::BufferUsageFlagBits::eStorageBuffer) ||
        spec.weight.offset_bytes % 2 != 0 ||
        spec.weight.size_bytes != weight_bytes ||
        spec.weight.offset_bytes > spec.weight.buffer.size() ||
        weight_bytes > spec.weight.buffer.size() - spec.weight.offset_bytes)
      throw std::invalid_argument("invalid BF16 GEMM weight");
  } else {
    validate_slice(spec.weight, runtime->place(), weight_bytes,
                   "invalid GEMM weight");
  }
  validate_vulkan_operand_slice(spec.output, runtime->place(), output_bytes,
                                spec.activation.output_element_bytes,
                                "invalid GEMM output");
  if (spec.weight.buffer.runtime() != runtime ||
      overlaps(spec.input, input_bytes, spec.output, output_bytes) ||
      overlaps(spec.weight, weight_bytes, spec.output, output_bytes))
    throw std::invalid_argument("invalid M19.1 GEMM ownership or alias");
  const auto useful_n = spec.n_end - spec.n_begin;
  const auto useful_arithmetic = checked_multiply(
      checked_multiply(checked_multiply(spec.packed_rows, spec.k,
                                        "GEMM useful work overflows"),
                       useful_n, "GEMM useful work overflows"),
      std::size_t{2}, "GEMM useful work overflows");
  const auto logical_weight_bytes = checked_multiply(
      checked_multiply(useful_n, spec.k, "GEMM logical weight overflows"),
      bf16 ? std::size_t{2} : sizeof(float),
      "GEMM logical weight bytes overflow");
  const auto logical_bias_bytes =
      spec.bias ? checked_multiply(useful_n, sizeof(float),
                                   "GEMM logical bias bytes overflow")
                : 0;
  const auto logical_output_bytes =
      checked_multiply(checked_multiply(spec.packed_rows, useful_n,
                                        "GEMM logical output overflows"),
                       spec.activation.output_element_bytes,
                       "GEMM logical output bytes overflow");
  const VulkanDeviceWorkload workload{
      spec.packed_rows,
      spec.k,
      useful_n,
      input_bytes,
      checked_add(logical_weight_bytes, logical_bias_bytes,
                  "GEMM logical read bytes overflow"),
      logical_output_bytes,
      useful_arithmetic};
  const auto uniform_activation =
      spec.activation.input == spec.activation.output;
  const auto selected_output =
      spec.activation.input == VulkanActivationStorageImplementation::Float32 &&
      spec.activation.output != VulkanActivationStorageImplementation::Float32;
  if (!uniform_activation && !selected_output &&
      spec.activation.output != VulkanActivationStorageImplementation::Float32)
    throw std::invalid_argument("GEMM activation output transition is invalid");
  if (spec.bias) {
    const auto bias_bytes =
        checked_multiply(spec.n, sizeof(float), "GEMM bias overflow");
    validate_slice(*spec.bias, runtime->place(), bias_bytes,
                   "invalid GEMM bias");
    if (spec.bias->buffer.runtime() != runtime ||
        overlaps(*spec.bias, bias_bytes, spec.output, output_bytes))
      throw std::invalid_argument("invalid M19.1 GEMM bias ownership");
  }
  return {rows,
          k,
          n,
          n_begin,
          n_end,
          bf16,
          input_bytes,
          weight_bytes,
          output_bytes,
          std::move(runtime),
          workload,
          uniform_activation,
          selected_output};
}

} // namespace

// Resolve the exact strided envelopes once for view construction and physical
// validation. No generic operand-bound contract is weakened to accept tails.
std::array<std::size_t, 2> SingleGpuFloat32UnarySpec::operand_bytes() const {
  if (!element_count ||
      (!row_width && (input_row_stride_elements || output_row_stride_elements)) ||
      (row_width && (element_count % row_width || !members.empty())))
    throw std::invalid_argument("invalid unary row layout");
  const auto width = row_width ? row_width : element_count;
  const auto rows = element_count / width;
  const auto bytes = [&](std::size_t stride, std::size_t element_bytes) {
    if (!stride) stride = width;
    if (stride < width)
      throw std::invalid_argument("invalid unary row stride");
    const auto elements = checked_add(
        checked_multiply(rows - 1, stride, "unary row extent overflows"), width,
        "unary row extent overflows");
    (void)to_u32_offset(elements - 1, "unary row index exceeds shader range");
    return checked_multiply(elements, element_bytes,
                             "unary operand byte size overflows");
  };
  return {bytes(input_row_stride_elements, activation.input_element_bytes),
          bytes(output_row_stride_elements, activation.output_element_bytes)};
}

namespace {

class ValidatedUnaryOperands final {
public:
  const std::uint32_t count, row_width, input_stride, output_stride;
  const bool uniform, to_float32, from_float32;
  const std::size_t input_bytes, output_bytes;
  const std::shared_ptr<VulkanRuntime> runtime;
};

ValidatedUnaryOperands
validate_float32_operands(const SingleGpuFloat32UnarySpec &spec) {
  if ((spec.kind != SingleGpuFloat32UnaryKind::Scale &&
       spec.kind != SingleGpuFloat32UnaryKind::Softcap &&
       spec.kind != SingleGpuFloat32UnaryKind::Silu &&
       spec.kind != SingleGpuFloat32UnaryKind::GeluPytorchTanh) ||
      !std::isfinite(spec.parameter) ||
      (spec.kind == SingleGpuFloat32UnaryKind::Softcap &&
       spec.parameter <= 0.0f))
    throw std::invalid_argument("invalid API4.1 unary parameter");
  const auto count =
      to_u32(spec.element_count, "invalid API4.1 unary element count");
  const auto uniform = spec.activation.input == spec.activation.output;
  const auto to_float32 =
      spec.activation.output == VulkanActivationStorageImplementation::Float32;
  const auto from_float32 =
      spec.activation.input == VulkanActivationStorageImplementation::Float32;
  if ((uniform && spec.activation.input_element_bytes !=
                      spec.activation.output_element_bytes) ||
      (!uniform && to_float32 == from_float32))
    throw std::invalid_argument(
        "unary activation storage conversion is invalid");
  const auto width = spec.row_width ? spec.row_width : spec.element_count;
  const auto input_stride =
      spec.input_row_stride_elements ? spec.input_row_stride_elements : width;
  const auto output_stride =
      spec.output_row_stride_elements ? spec.output_row_stride_elements : width;
  const auto [input_bytes, output_bytes] = spec.operand_bytes();
  const auto rows = spec.element_count / width;
  const auto runtime = common_runtime(spec.input, spec.output);
  validate_vulkan_operand_slice(spec.input, runtime->place(), input_bytes,
                                spec.activation.input_element_bytes,
                                "invalid unary input");
  validate_vulkan_operand_slice(spec.output, runtime->place(), output_bytes,
                                spec.activation.output_element_bytes,
                                "invalid unary output");
  const auto exact_alias = spec.input.buffer.storage_identity() ==
                               spec.output.buffer.storage_identity() &&
                           spec.input.offset_bytes == spec.output.offset_bytes;
  if (overlaps(spec.input, input_bytes, spec.output, output_bytes) &&
      (!uniform || !exact_alias || (rows > 1 && input_stride != output_stride))) {
    if (spec.correlation.evaluation_owned_fence)
      emit_diagnostic_printf(
          "VULKAN_UNARY_ALIAS severity=error request=%llu job=%llu operation=%llu "
          "layer=%lld kind=%d width=%zu rows=%zu input_offset=%zu input_bytes=%zu "
          "input_stride=%zu output_offset=%zu output_bytes=%zu output_stride=%zu\n",
          static_cast<unsigned long long>(spec.correlation.request_identity),
          static_cast<unsigned long long>(spec.correlation.job_identity),
          static_cast<unsigned long long>(spec.correlation.operation_identity),
          static_cast<long long>(spec.correlation.layer), static_cast<int>(spec.kind),
          width, rows, spec.input.offset_bytes, input_bytes, input_stride,
          spec.output.offset_bytes, output_bytes, output_stride);
    throw std::invalid_argument("partial API4.1 unary output alias is invalid");
  }
  return {count,
          to_u32_offset(spec.row_width, "unary row width exceeds shader range"),
          to_u32(input_stride, "unary input stride exceeds shader range"),
          to_u32(output_stride, "unary output stride exceeds shader range"),
          uniform,
          to_float32,
          from_float32,
          input_bytes,
          output_bytes,
          std::move(runtime)};
}


} // namespace

// Preserve both ordinary logical outputs while binding all current ranges.
// The norm shader reloads residual storage exactly as in the native command.
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_residual_rmsnorm(
    const SingleGpuFloat32ResidualRmsNormSpec &spec,
    const VulkanBufferSlice *invocation_arguments,
    std::span<const VulkanBufferSlice> lhs_windows,
    std::span<const VulkanBufferSlice> residual_windows,
    std::span<const VulkanBufferSlice> rhs_windows,
    std::span<const VulkanBufferSlice> norm_windows) {
  const auto validated = validate_float32_operands(spec);
  const auto &[rows, width, bytes, weight_bytes, runtime, lhs_binding,
               rhs_binding, weight_binding, residual_binding, norm_binding,
               workload] = validated;
  if (!invocation_arguments &&
      (!lhs_windows.empty() || !residual_windows.empty() ||
       !rhs_windows.empty() || !norm_windows.empty()))
    throw std::invalid_argument(
        "invocation descriptor windows require an argument bank");
  if (invocation_arguments) {
    // All activation and weight addresses belong to this invocation frame.
    // Native descriptor windows must not constrain reuse of the fused body.
    validate_invocation_argument_bank(*invocation_arguments, runtime, 6);
    const std::array operands{spec.lhs, spec.residual_output, spec.rhs,
                              spec.norm_output};
    for (const auto &operand : operands)
      if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                   operand, bytes))
        throw std::invalid_argument(
            "fused residual/RMSNorm argument bank aliases an operand");
    if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.weight, weight_bytes))
      throw std::invalid_argument(
          "fused residual/RMSNorm argument bank aliases weight");
  }
  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("fused residual/RMSNorm root requires a fixed invocation frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    const auto &root = *spec.invocation_root;
    if (overlaps(root, sizeof(vk::DeviceAddress), *invocation_arguments,
                 invocation_arguments->size_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.lhs, bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.rhs, bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.weight, weight_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.residual_output, bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.norm_output, bytes))
      throw std::invalid_argument("fused residual/RMSNorm root aliases an operand or frame");
  }
  const auto *recorded_root = spec.invocation_root
                                 ? &*spec.invocation_root : invocation_arguments;
  ResidualRmsNormPushConstants push{
      rows, width, invocation_arguments ? 0.0f : spec.epsilon,
      !invocation_arguments && spec.weight_kind == RmsNormWeightKind::OnePlusWeight,
      0, 0, 0, 0, 0, 0, {}};
  const std::array operands{spec.lhs, spec.rhs, spec.weight,
                            spec.residual_output, spec.norm_output};
  for (std::size_t index = 0; index < operands.size(); ++index)
    push.fixed_addresses[index] = operands[index].buffer.device_address() +
                                  operands[index].offset_bytes;
  if (invocation_arguments) {
    // All five data pointers come from the current invocation frame.
    push.fixed_addresses.fill(0);
    push.fixed_addresses[0] = recorded_root->buffer.device_address() +
                              recorded_root->offset_bytes;
  }
  const std::array infos{lhs_binding.info(), rhs_binding.info(),
                         weight_binding.info(), residual_binding.info(),
                         norm_binding.info()};
  const auto active_infos = std::span<const vk::DescriptorBufferInfo>(infos);
  std::vector<VulkanDeviceBuffer> retained{
      spec.lhs.buffer, spec.rhs.buffer, spec.weight.buffer,
      spec.residual_output.buffer, spec.norm_output.buffer};
  if (invocation_arguments)
    retained.push_back(invocation_arguments->buffer);
  const auto shader = std::span<const std::uint32_t>(
      kM19ResidualRmsnormFixedFp32Spv);
  // Direct calls and retained frames use the same BDA arithmetic module.
  // Neither path needs a descriptor set; only the current-root mode differs.
  const auto variant =
      VulkanComputePipelineVariant::InvocationActivationBegin;
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.width;
  const std::array fixed_specialization{
      VulkanComputeSpecializationConstant{
          11, static_cast<std::uint32_t>(invocation_arguments != nullptr)},
      VulkanComputeSpecializationConstant{12, spec.invocation_root ? 1u : 0u}};
  auto prepared = make_dispatch(
      runtime, shader, std::move(retained), active_infos,
      std::as_bytes(std::span(&push, 1)),
      VulkanKernelId::Float32ResidualRmsNorm, {rows, 1, 1}, correlation, {}, {},
      workload, variant, false, false, invocation_arguments != nullptr, fixed_specialization);
  prepared.impl_->invocation_root = spec.invocation_root;
  if (invocation_arguments) {
    const std::array operands{spec.lhs, spec.residual_output, spec.rhs,
                              spec.norm_output, spec.weight};
    write_invocation_device_addresses(*invocation_arguments, operands);
    publish_norm_scalars(*invocation_arguments, operands.size(), spec.epsilon,
                         spec.weight_kind);
    prepared.impl_->install_fixed_invocation(*invocation_arguments);

  }
  prepared.impl_->observation = {
      VulkanKernelId::Float32ResidualRmsNorm,
      {spec.lhs, spec.rhs, spec.weight},
      {spec.residual_output, spec.norm_output},
      0,
      0,
      0,
      0,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

// Bind paired gate/up rows without flattening their strides or retaining an
// invocation range in the reusable command. Arithmetic selection stays fixed.
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_grouped_gate_activation(
    const SingleGpuFloat32GroupedGateActivationSpec &spec,
    const VulkanBufferSlice *invocation_arguments,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows) {
  const auto validated = validate_float32_operands(spec);
  const auto &[count, input_bytes, output_bytes, operation, runtime,
               input_binding, output_binding] = validated;
  VulkanInvocationDescriptorLayout::validate_request(
      invocation_arguments, input_windows, output_windows);
  if (invocation_arguments) {
    // Current operand addresses are published in the BDA frame; descriptor
    // windows no longer constrain which valid buffer can be replayed.
    validate_invocation_argument_bank(*invocation_arguments, runtime, 3);
    if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.combined, input_bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.output, output_bytes))
      throw std::invalid_argument(
          "grouped gate argument bank aliases an operand");
  }
  const bool reads_bank = invocation_arguments != nullptr;
  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("grouped gate root requires a fixed invocation frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    const auto &root = *spec.invocation_root;
    if (overlaps(root, sizeof(vk::DeviceAddress), *invocation_arguments,
                 invocation_arguments->size_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.combined, input_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.output, output_bytes))
      throw std::invalid_argument("grouped gate root aliases an operand or frame");
  }
  const auto *recorded_root = spec.invocation_root
                                 ? &*spec.invocation_root : invocation_arguments;
  const auto argument_address =
      recorded_root
          ? recorded_root->buffer.device_address() + recorded_root->offset_bytes
          : vk::DeviceAddress{0};
  const GroupedGateActivationPushConstants push{
      to_u32(spec.rows, "grouped gate activation rows overflow"),
      to_u32(spec.width, "grouped gate activation width overflow"),
      to_u32(spec.combined_row_stride_elements,
             "grouped gate activation input stride overflow"),
      to_u32(spec.output_row_stride_elements,
             "grouped gate activation output stride overflow"),
      0u,
      0u,
      operation,
      reads_bank ? 0.0f : spec.clipped_swiglu_limit,
      spec.interleaved ? 1U : 0U,
      0,
      argument_address,
      {reads_bank ? 0 : spec.combined.buffer.device_address() + spec.combined.offset_bytes,
       reads_bank ? 0 : spec.output.buffer.device_address() + spec.output.offset_bytes}};
  const std::array infos{input_binding.info(), output_binding.info()};
  const auto active_infos = std::span<const vk::DescriptorBufferInfo>(infos);
  std::vector<VulkanDeviceBuffer> retained{spec.combined.buffer, spec.output.buffer};
  if (invocation_arguments)
    retained.push_back(invocation_arguments->buffer);
  const auto &family = reads_bank ? kDtype4GroupedGateActivationFixed
                                  : kDtype4GroupedGateActivationFixedDirect;
  const auto variant = static_cast<VulkanComputePipelineVariant>(
      static_cast<std::uint32_t>(activation_pipeline_variant(spec.activation)) +
      (reads_bank ? 0x200 : 0x100));
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.width;
  const std::array specialization{
      VulkanComputeSpecializationConstant{12, spec.invocation_root ? 1u : 0u}};
  auto prepared = make_dispatch(
      runtime,
      activation_shader(family, spec.activation, true),
      std::move(retained), active_infos, std::as_bytes(std::span(&push, 1)),
      VulkanKernelId::Float32GroupedGateActivation,
      {to_u32(checked_add(count / 256,
                          static_cast<std::size_t>(count % 256 != 0),
                          "grouped gate activation workgroups overflow"),
              "grouped gate activation workgroups overflow"),
       1, 1},
      correlation, {}, {}, {}, variant, false, false,
      invocation_arguments != nullptr, specialization);
  prepared.impl_->invocation_root = spec.invocation_root;
  if (invocation_arguments) {
    const std::array operands{spec.combined, spec.output};
    write_invocation_device_addresses(*invocation_arguments, operands);
    publish_float_scalar(*invocation_arguments, operands.size(),
                         spec.clipped_swiglu_limit);
    prepared.impl_->install_fixed_invocation(*invocation_arguments);

  }
  prepared.impl_->observation = {
      VulkanKernelId::Float32GroupedGateActivation,
      {spec.combined},
      {spec.output},
      0,
      0,
      0,
      0,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

// Bind current element rows and their exact strided gate range through the
// common layout; never materialize a broadcast tensor or new workspace.
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_row_sigmoid_multiply(
    const SingleGpuFloat32RowSigmoidMultiplySpec &spec,
    const VulkanBufferSlice *invocation_arguments,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows,
    std::span<const VulkanBufferSlice> gate_windows) {
  const auto validated = validate_float32_operands(spec);
  const auto &[count, bytes, gate_bytes, runtime, input, gate, output] =
      validated;
  if (!invocation_arguments &&
      (!input_windows.empty() || !output_windows.empty() ||
       !gate_windows.empty()))
    throw std::invalid_argument(
        "invocation descriptor windows require an argument bank");
  if (invocation_arguments) {
    // Current operand addresses are published in the BDA frame; descriptor
    // windows no longer constrain which valid buffer can be replayed.
    validate_invocation_argument_bank(*invocation_arguments, runtime, 3);
    if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.input, bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.output, bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.gates, gate_bytes))
      throw std::invalid_argument(
          "row sigmoid argument bank aliases an operand");
  }
  const bool reads_bank = invocation_arguments != nullptr;
  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("row sigmoid root requires a fixed invocation frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    const auto &root = *spec.invocation_root;
    if (overlaps(root, sizeof(vk::DeviceAddress), *invocation_arguments,
                 invocation_arguments->size_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.input, bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.output, bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.gates, gate_bytes))
      throw std::invalid_argument("row sigmoid root aliases an operand or frame");
  }
  const auto *recorded_root = spec.invocation_root
                                 ? &*spec.invocation_root : invocation_arguments;
  const auto argument_address =
      recorded_root
          ? recorded_root->buffer.device_address() + recorded_root->offset_bytes
          : vk::DeviceAddress{0};
  const std::array direct_addresses{
      !invocation_arguments
          ? spec.input.buffer.device_address() + spec.input.offset_bytes
          : vk::DeviceAddress{0},
      !invocation_arguments
          ? spec.output.buffer.device_address() + spec.output.offset_bytes
          : vk::DeviceAddress{0},
      !invocation_arguments
          ? spec.gates.buffer.device_address() + spec.gates.offset_bytes
          : vk::DeviceAddress{0}};
  const RowSigmoidPushConstants push{
      count,
      to_u32(spec.width, "row sigmoid width overflows"),
      to_u32_offset(spec.gate_row_stride_elements,
                     "row sigmoid gate row stride overflows"),
      to_u32_offset(spec.gate_column_stride_elements,
                     "row sigmoid gate column stride overflows"),
      0, 0, 0,
      0,
      argument_address,
      direct_addresses};
  const std::array infos{input.info(), gate.info(), output.info()};
  const auto active_infos = std::span<const vk::DescriptorBufferInfo>(infos);
  std::vector<VulkanDeviceBuffer> retained{spec.input.buffer, spec.gates.buffer, spec.output.buffer};
  if (invocation_arguments)
    retained.push_back(invocation_arguments->buffer);
  auto variant = activation_pipeline_variant(spec.activation);
  if (reads_bank)
    variant = static_cast<VulkanComputePipelineVariant>(
        static_cast<std::uint32_t>(variant) + 0x100);
  variant = static_cast<VulkanComputePipelineVariant>(
        static_cast<std::uint32_t>(variant) + 0x100);
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.width;
  const std::array specialization{
      VulkanComputeSpecializationConstant{12, spec.invocation_root ? 1u : 0u}};
  auto prepared = make_dispatch(
      runtime,
      activation_shader(invocation_arguments
                            ? kDtype4RowSigmoidMultiplyFixed
                            : kDtype4RowSigmoidMultiplyFixedDirect,
                        spec.activation, true),
      std::move(retained), active_infos, std::as_bytes(std::span(&push, 1)),
      VulkanKernelId::Float32RowSigmoidMultiply,
      {count / 256 + static_cast<std::uint32_t>(count % 256 != 0), 1, 1},
      correlation, {}, {}, {}, variant, false, false,
      invocation_arguments != nullptr, specialization);
  // Native push words are count,width,input,gates,output; only locations move.
  prepared.impl_->invocation_root = spec.invocation_root;
  if (invocation_arguments) {
    const std::array operands{spec.input, spec.output, spec.gates};
    write_invocation_device_addresses(*invocation_arguments, operands);
    prepared.impl_->install_fixed_invocation(*invocation_arguments);

  }
  prepared.impl_->observation = {
      VulkanKernelId::Float32RowSigmoidMultiply,
      {spec.input, spec.gates},
      {spec.output},
      0,
      0,
      0,
      0,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

// Canonical gate/up preparation shares ordinary validation and packing policy;
// arithmetic stays in its selected shader, and ordinary settlement owns all
// current invocation readers.
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_gated_activation(
    const SingleGpuFloat32SiluMultiplySpec &spec,
    SingleGpuFloat32GatedActivationKind kind, float limit,
    const VulkanBufferSlice *invocation_arguments,
    std::span<const VulkanBufferSlice> gate_windows,
    std::span<const VulkanBufferSlice> output_windows,
    std::span<const VulkanBufferSlice> up_windows) {
  const auto validated = validate_gated_activation_operands(spec, kind, limit);
  const auto &[count, bytes, runtime, gate_binding, up_binding,
               output_binding] = validated;
  if (!invocation_arguments &&
      (!gate_windows.empty() || !output_windows.empty() || !up_windows.empty()))
    throw std::invalid_argument(
        "invocation descriptor windows require an argument bank");
  const bool clipped = kind == SingleGpuFloat32GatedActivationKind::ClippedSwiGlu;
  if (invocation_arguments) {
    // Gate, output and up are byte-address operands in the current frame.
    // Native descriptor window membership does not constrain their replay.
    validate_invocation_argument_bank(*invocation_arguments, runtime, clipped ? 4 : 3);
    if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.gate, bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.output, bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.up, bytes))
      throw std::invalid_argument("gated argument bank aliases an operand");
  }
  auto packing = prepare_binary_elementwise_packing(
      runtime, spec.gate, spec.up, spec.output, spec.element_count,
      spec.members, true, true, true, spec.activation.input_element_bytes);
  const bool reads_bank = invocation_arguments != nullptr;
  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("gated root requires a fixed invocation frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    const auto &root = *spec.invocation_root;
    if (overlaps(root, sizeof(vk::DeviceAddress), *invocation_arguments,
                 invocation_arguments->size_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.gate, bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.output, bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.up, bytes))
      throw std::invalid_argument("gated root aliases an operand or frame");
  }
  const auto *recorded_root = spec.invocation_root
                                 ? &*spec.invocation_root : invocation_arguments;
  const auto argument_address =
      recorded_root
          ? recorded_root->buffer.device_address() + recorded_root->offset_bytes
          : vk::DeviceAddress{0};
  const std::array direct_addresses{
      !invocation_arguments
          ? spec.gate.buffer.device_address() + spec.gate.offset_bytes
          : vk::DeviceAddress{0},
      !invocation_arguments
          ? spec.output.buffer.device_address() + spec.output.offset_bytes
          : vk::DeviceAddress{0},
      !invocation_arguments
          ? spec.up.buffer.device_address() + spec.up.offset_bytes
          : vk::DeviceAddress{0}};
  const SiluMultiplyPushConstants regular_push{
      count, 0, 0, 0, argument_address,
      direct_addresses};
  const ClippedSwiGluPushConstants clipped_push{
      regular_push.count, regular_push.gate_offset, regular_push.up_offset,
      regular_push.output_offset, reads_bank ? 0.0f : limit, 0, argument_address,
      direct_addresses};
  const auto push = clipped ? std::as_bytes(std::span(&clipped_push, 1))
                            : std::as_bytes(std::span(&regular_push, 1));
  const std::array infos{gate_binding.info(), up_binding.info(),
                         output_binding.info()};
  const auto active_infos = std::span<const vk::DescriptorBufferInfo>(infos);
  if (invocation_arguments) {
    const auto frame_bytes = clipped
        ? RetainedSingleGpuFloat32Program::gemm_argument_bytes
        : RetainedSingleGpuFloat32Program::binary_argument_bytes;
    validate_invocation_copy_separation(*invocation_arguments, frame_bytes,
                                        packing.pre_copies);
    validate_invocation_copy_separation(*invocation_arguments, frame_bytes,
                                        packing.post_copies);
    packing.retained.push_back(invocation_arguments->buffer);
  }
  const std::array kernels{VulkanKernelId::Float32SiluMultiply,
                           VulkanKernelId::Float32GeluMultiply,
                           VulkanKernelId::Float32GptOssSwiGlu};
  const auto selected = gated_activation_index(kind);
  const auto kernel = kernels[selected];
  auto variant = activation_pipeline_variant(spec.activation);
  if (reads_bank)
    variant = static_cast<VulkanComputePipelineVariant>(
        static_cast<std::uint32_t>(variant) + 0x100);
  variant = static_cast<VulkanComputePipelineVariant>(
        static_cast<std::uint32_t>(variant) + 0x100);
  auto correlation = spec.correlation;
  correlation.logical_range_end = spec.element_count;
  // Preserve existing ordinary defer/packing policy; invocation bodies defer
  // until their first current operand bind through the same command owner.
  const bool defer =
      invocation_arguments ||
      (kind == SingleGpuFloat32GatedActivationKind::GeluMultiply &&
       spec.defer_initial_command_recording);
  const std::array fixed_families{&kDtype4SiluMultiplyFixed,
                                  &kDtype4GeluMultiplyFixed,
                                  &kDtype4ClippedSwiGluFixed};
  const std::array direct_families{&kDtype4SiluMultiplyFixedDirect,
                                   &kDtype4GeluMultiplyFixedDirect,
                                   &kDtype4ClippedSwiGluFixedDirect};
  const std::array specialization{
      VulkanComputeSpecializationConstant{12, spec.invocation_root ? 1u : 0u}};
  auto prepared = make_dispatch(
      runtime,
      activation_shader(invocation_arguments ? *fixed_families[selected]
                                             : *direct_families[selected],
                        spec.activation, true),
      std::move(packing.retained), active_infos, push, kernel,
      {(count + 255) / 256, 1, 1}, correlation, packing.pre_copies,
      packing.post_copies, {}, variant, spec.members.size() > 1,
      spec.members.size() == 1, defer, specialization);
  static_assert(offsetof(SiluMultiplyPushConstants, gate_offset) ==
                offsetof(ClippedSwiGluPushConstants, gate_offset));
  static_assert(offsetof(SiluMultiplyPushConstants, up_offset) ==
                offsetof(ClippedSwiGluPushConstants, up_offset));
  static_assert(offsetof(SiluMultiplyPushConstants, output_offset) ==
                offsetof(ClippedSwiGluPushConstants, output_offset));
  prepared.impl_->invocation_root = spec.invocation_root;
  if (invocation_arguments) {
    const std::array operands{spec.gate, spec.output, spec.up};
    write_invocation_device_addresses(*invocation_arguments, operands);
    if (clipped)
      publish_float_scalar(*invocation_arguments, operands.size(), limit);
    prepared.impl_->install_fixed_invocation(*invocation_arguments);

  }
  const bool silu = kind == SingleGpuFloat32GatedActivationKind::SiluMultiply;
  if (silu)
    prepared.impl_->binary_elementwise_buffers.emplace(
        PreparedSingleGpuFloat32Dispatch::Impl::BinaryElementwiseBuffers{
            spec.gate, spec.up, spec.output, spec.members, spec.element_count,
            0,
            PreparedSingleGpuFloat32Dispatch::Impl::BinaryElementwiseKind::
                SiluMultiply,
            true, spec.activation, false});
  const auto logical_gate =
      silu && !spec.members.empty() ? spec.members.front().left : spec.gate;
  const auto logical_up =
      silu && !spec.members.empty() ? spec.members.front().right : spec.up;
  const auto logical_output =
      silu && !spec.members.empty() ? spec.members.front().output : spec.output;
  prepared.impl_->observation = {
      kernel,
      {logical_gate, logical_up},
      {logical_output},
      0,
      0,
      0,
      spec.members.size(),
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_silu_multiply(
    const SingleGpuFloat32SiluMultiplySpec &spec,
    const VulkanBufferSlice *arguments,
    std::span<const VulkanBufferSlice> gate_windows,
    std::span<const VulkanBufferSlice> output_windows,
    std::span<const VulkanBufferSlice> up_windows) {
  return prepare_single_gpu_float32_gated_activation(
      spec, SingleGpuFloat32GatedActivationKind::SiluMultiply, 0.0f, arguments,
      gate_windows, output_windows, up_windows);
}

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_gelu_multiply(
    const SingleGpuFloat32GeluMultiplySpec &spec,
    const VulkanBufferSlice *arguments,
    std::span<const VulkanBufferSlice> gate_windows,
    std::span<const VulkanBufferSlice> output_windows,
    std::span<const VulkanBufferSlice> up_windows) {
  return prepare_single_gpu_float32_gated_activation(
      spec, SingleGpuFloat32GatedActivationKind::GeluMultiply, 0.0f, arguments,
      gate_windows, output_windows, up_windows);
}

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_clipped_swiglu(
    const SingleGpuFloat32ClippedSwiGluSpec &spec,
    const VulkanBufferSlice *arguments,
    std::span<const VulkanBufferSlice> gate_windows,
    std::span<const VulkanBufferSlice> output_windows,
    std::span<const VulkanBufferSlice> up_windows) {
  return prepare_single_gpu_float32_gated_activation(
      gated_activation_spec(spec),
      SingleGpuFloat32GatedActivationKind::ClippedSwiGlu, spec.limit, arguments,
      gate_windows, output_windows, up_windows);
}

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_residual_add(
    const SingleGpuFloat32ResidualAddSpec &spec,
    const VulkanBufferSlice *invocation_arguments,
    std::span<const VulkanBufferSlice> lhs_windows,
    std::span<const VulkanBufferSlice> output_windows,
    std::span<const VulkanBufferSlice> rhs_windows) {
  const auto validated = validate_float32_operands(spec);
  const auto &[elements, count, bytes, rhs_bytes, rhs_element_bytes,
               shader_binding, runtime, lhs_binding, rhs_binding,
               output_binding] = validated;
  if (!invocation_arguments &&
      (!lhs_windows.empty() || !output_windows.empty() || !rhs_windows.empty()))
    throw std::invalid_argument(
        "invocation descriptor windows require an argument bank");
  if (invocation_arguments) {
    // The frame owns all three byte addresses; native descriptor windows do
    // not constrain replay. Preserve bank bounds and operand separation.
    validate_invocation_argument_bank(*invocation_arguments, runtime, 3);
    if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.lhs, bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.output, bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.rhs, rhs_bytes))
      throw std::invalid_argument("residual argument bank aliases an operand");
  }
  auto packing = prepare_binary_elementwise_packing(
      runtime, spec.lhs, spec.rhs, spec.output, elements, spec.members,
      spec.gather_members, spec.scatter_members, spec.gather_left_members,
      spec.activation.input_element_bytes, rhs_element_bytes);
  const bool reads_bank = invocation_arguments != nullptr;
  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("residual root requires a fixed invocation frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    const auto &root = *spec.invocation_root;
    if (overlaps(root, sizeof(vk::DeviceAddress), *invocation_arguments,
                 invocation_arguments->size_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.lhs, bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.output, bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.rhs, rhs_bytes))
      throw std::invalid_argument("residual root aliases an operand or frame");
  }
  const auto *recorded_root = spec.invocation_root
                                 ? &*spec.invocation_root : invocation_arguments;
  const auto residual_argument_address =
      recorded_root
          ? recorded_root->buffer.device_address() + recorded_root->offset_bytes
          : vk::DeviceAddress{0};
  const std::array direct_addresses{
      !invocation_arguments
          ? spec.lhs.buffer.device_address() + spec.lhs.offset_bytes
          : vk::DeviceAddress{0},
      !invocation_arguments
          ? spec.output.buffer.device_address() + spec.output.offset_bytes
          : vk::DeviceAddress{0},
      !invocation_arguments
          ? spec.rhs.buffer.device_address() + spec.rhs.offset_bytes
          : vk::DeviceAddress{0}};
  ResidualPushConstants push{
      count, 0u, 0u, 0u, residual_argument_address, direct_addresses};
  const std::array infos{lhs_binding.info(), rhs_binding.info(),
                         output_binding.info()};
  const auto active_infos = std::span<const vk::DescriptorBufferInfo>(infos);
  if (invocation_arguments) {
    validate_invocation_copy_separation(
        *invocation_arguments,
        RetainedSingleGpuFloat32Program::binary_argument_bytes,
        packing.pre_copies);
    validate_invocation_copy_separation(
        *invocation_arguments,
        RetainedSingleGpuFloat32Program::binary_argument_bytes,
        packing.post_copies);
    packing.retained.push_back(invocation_arguments->buffer);
  }
  const auto &family = invocation_arguments
      ? (spec.rhs_float32 ? kDtype4ResidualAddFixed_rhs_f32 : kDtype4ResidualAddFixed)
      : (spec.rhs_float32 ? kDtype4ResidualAddFixedDirect_rhs_f32 : kDtype4ResidualAddFixedDirect);
  auto variant = static_cast<VulkanComputePipelineVariant>(
      static_cast<std::uint32_t>(activation_pipeline_variant(shader_binding)) +
      (reads_bank ? 0x200 : 0x100));
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.packed_rows;
  correlation.logical_range_end = spec.width;
  static_assert(infos.size() ==
                SingleGpuFloat32ResidualAddSpec::descriptor_count);
  const std::array specialization{
      VulkanComputeSpecializationConstant{12, spec.invocation_root ? 1u : 0u}};
  auto prepared = make_dispatch(
      runtime,
      activation_shader(family, shader_binding, !spec.rhs_float32,
                        spec.rhs_float32),
      std::move(packing.retained), active_infos,
      std::as_bytes(std::span(&push, 1)), VulkanKernelId::Float32ResidualAdd,
      {(count + 255) / 256, 1, 1}, correlation, packing.pre_copies,
      packing.post_copies, {}, variant, spec.members.size() > 1,
      spec.members.size() == 1, invocation_arguments != nullptr, specialization);
  prepared.impl_->invocation_root = spec.invocation_root;
  if (invocation_arguments) {
    const std::array operands{spec.lhs, spec.output, spec.rhs};
    write_invocation_device_addresses(*invocation_arguments, operands);
    prepared.impl_->install_fixed_invocation(*invocation_arguments);

  }
  prepared.impl_->binary_elementwise_buffers.emplace(
      PreparedSingleGpuFloat32Dispatch::Impl::BinaryElementwiseBuffers{
          spec.lhs, spec.rhs, spec.output, spec.members, elements, spec.width,
          PreparedSingleGpuFloat32Dispatch::Impl::BinaryElementwiseKind::
              ResidualAdd,
          spec.gather_left_members, spec.activation, spec.rhs_float32});
  const auto logical_left =
      spec.members.empty() ? spec.lhs : spec.members.front().left;
  const auto logical_right =
      spec.members.empty() ? spec.rhs : spec.members.front().right;
  const auto logical_output =
      spec.members.empty() ? spec.output : spec.members.front().output;
  prepared.impl_->observation = {
      VulkanKernelId::Float32ResidualAdd,
      {logical_left, logical_right},
      {logical_output},
      0,
      0,
      0,
      spec.members.empty() ? 0 : spec.members.size(),
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_rmsnorm(
    const SingleGpuFloat32RmsNormSpec &spec,
    const VulkanBufferSlice *invocation_arguments,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows) {
  const auto validated = validate_float32_operands(spec);
  const auto &[rows, width, input_stride, input_bytes, bytes, weight_bytes,
               runtime, input_binding, weight_binding, output_binding,
               workload] = validated;
  VulkanInvocationDescriptorLayout::validate_request(
      invocation_arguments, input_windows, output_windows);
  if (invocation_arguments) {
    // Input, output and model weight are invocation addresses, independent of
    // the native descriptor windows used before BDA argument transport.
    validate_invocation_argument_bank(*invocation_arguments, runtime, 4);
    if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.input, input_bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.output, bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.weight, weight_bytes))
      throw std::invalid_argument("RMSNorm argument bank aliases an operand");
  }
  std::vector<VulkanDeviceBuffer> retained{
      spec.input.buffer, spec.weight.buffer, spec.output.buffer};
  std::vector<PendingBufferCopy> pre_copies;
  std::vector<PendingBufferCopy> post_copies;
  if (!spec.members.empty()) {
    retained.reserve(3 + spec.members.size() * 2);
    pre_copies.reserve(input_stride == spec.width ? spec.members.size()
                                                  : spec.packed_rows);
    post_copies.reserve(spec.members.size());
    std::size_t expected_row = 0;
    for (std::size_t member_index = 0; member_index < spec.members.size();
         ++member_index) {
      const auto &member = spec.members[member_index];
      if (member.packed_row_begin != expected_row ||
          member.packed_row_end <= member.packed_row_begin ||
          member.packed_row_end > spec.packed_rows)
        throw std::invalid_argument("invalid packed RMSNorm member rows");
      const auto member_rows = member.packed_row_end - member.packed_row_begin;
      if (member_rows % spec.weight_rows)
        throw std::invalid_argument("packed RMSNorm member splits a weight row group");
      const auto member_bytes = checked_multiply(
          checked_multiply(member_rows, spec.width,
                           "packed RMSNorm member size overflow"),
          spec.activation.input_element_bytes,
          "packed RMSNorm member bytes overflow");
      const auto member_output_bytes = checked_multiply(
          member_rows * spec.width, spec.activation.output_element_bytes,
          "packed RMSNorm output bytes overflow");
      validate_vulkan_operand_slice(member.input, runtime->place(),
                                    member_bytes,
                                    spec.activation.input_element_bytes,
                                    "invalid packed RMSNorm member input");
      validate_vulkan_operand_slice(member.output, runtime->place(),
                                    member_output_bytes,
                                    spec.activation.output_element_bytes,
                                    "invalid packed RMSNorm member output");
      if (member.input.buffer.runtime() != runtime ||
          member.output.buffer.runtime() != runtime ||
          (overlaps(member.input, member_bytes, member.output,
                    member_output_bytes) &&
           !exact_slice(member.input, member_bytes, member.output,
                        member_output_bytes)))
        throw std::invalid_argument("invalid packed RMSNorm member ownership");
      for (std::size_t prior_index = 0; prior_index < member_index;
           ++prior_index) {
        const auto &prior = spec.members[prior_index];
        const auto prior_bytes = checked_multiply(
            checked_multiply(prior.packed_row_end - prior.packed_row_begin,
                             spec.width,
                             "packed RMSNorm prior member size overflow"),
            spec.activation.input_element_bytes,
            "packed RMSNorm prior member bytes overflow");
        const auto prior_output_bytes = checked_multiply(
            (prior.packed_row_end - prior.packed_row_begin) * spec.width,
            spec.activation.output_element_bytes,
            "packed RMSNorm prior output bytes overflow");
        if (overlaps(member.output, member_output_bytes, prior.output,
                     prior_output_bytes) ||
            overlaps(member.output, member_output_bytes, prior.input,
                     prior_bytes) ||
            overlaps(prior.output, prior_output_bytes, member.input,
                     member_bytes))
          throw std::invalid_argument("packed RMSNorm member access overlaps");
      }
      const auto packed_offset = checked_multiply(
          checked_multiply(member.packed_row_begin, spec.width,
                           "packed RMSNorm row offset overflow"),
          spec.activation.output_element_bytes,
          "packed RMSNorm byte offset overflow");
      const auto packed_input_offset = checked_add(
          spec.input.offset_bytes,
          checked_multiply(
              checked_multiply(member.packed_row_begin, input_stride,
                               "RMSNorm input row offset overflows"),
              spec.activation.input_element_bytes,
              "RMSNorm input byte offset overflows"),
          "packed RMSNorm input offset overflow");
      const auto packed_output_offset =
          checked_add(spec.output.offset_bytes, packed_offset,
                      "packed RMSNorm output offset overflow");
      if (spec.gather_members && input_stride == spec.width)
        pre_copies.push_back(
            {member.input.buffer.buffer(),
             spec.input.buffer.buffer(),
             {member.input.offset_bytes, packed_input_offset, member_bytes},
             member.input.buffer.storage_identity(),
             spec.input.buffer.storage_identity()});
      else if (spec.gather_members) {
        // Logical member rows are compact. Populate only selected source-bank
        // columns, leaving projection padding untouched; output scatter stays
        // compact. These copies belong to the existing cold packing owner.
        const auto row_bytes =
            checked_multiply(spec.width, spec.activation.input_element_bytes,
                             "RMSNorm member row bytes overflow");
        const auto stride_bytes =
            checked_multiply(input_stride, spec.activation.input_element_bytes,
                             "RMSNorm member stride bytes overflow");
        for (std::size_t row = 0; row < member_rows; ++row)
          pre_copies.push_back(
              {member.input.buffer.buffer(),
               spec.input.buffer.buffer(),
               {member.input.offset_bytes + row * row_bytes,
                packed_input_offset + row * stride_bytes, row_bytes},
               member.input.buffer.storage_identity(),
               spec.input.buffer.storage_identity()});
      }
      if (spec.scatter_members)
        post_copies.push_back(
            {spec.output.buffer.buffer(),
             member.output.buffer.buffer(),
             {packed_output_offset, member.output.offset_bytes,
              member_output_bytes},
             spec.output.buffer.storage_identity(),
             member.output.buffer.storage_identity()});
      retained.push_back(member.input.buffer);
      retained.push_back(member.output.buffer);
      expected_row = member.packed_row_end;
    }
    if (expected_row != spec.packed_rows)
      throw std::invalid_argument("packed RMSNorm members do not cover rows");
  }
  const bool reads_bank = invocation_arguments != nullptr;
  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("RMSNorm root requires a fixed invocation frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    const auto &root = *spec.invocation_root;
    if (overlaps(root, sizeof(vk::DeviceAddress), *invocation_arguments,
                 invocation_arguments->size_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.input, input_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.output, bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.weight, weight_bytes))
      throw std::invalid_argument("RMSNorm root aliases an operand or frame");
  }
  const auto *recorded_root = spec.invocation_root
                                 ? &*spec.invocation_root : invocation_arguments;
  const auto norm_argument_address =
      recorded_root
          ? recorded_root->buffer.device_address() + recorded_root->offset_bytes
          : vk::DeviceAddress{0};
  const auto norm_weight_address =
      !invocation_arguments
          ? spec.weight.buffer.device_address() + spec.weight.offset_bytes
                    : vk::DeviceAddress{0};
  const std::array direct_addresses{
      !invocation_arguments
          ? spec.input.buffer.device_address() + spec.input.offset_bytes
          : vk::DeviceAddress{0},
      !invocation_arguments
          ? spec.output.buffer.device_address() + spec.output.offset_bytes
          : vk::DeviceAddress{0}};
  RmsNormPushConstants push{
      rows,
      width,
      reads_bank ? 0.0f : spec.epsilon,
      !reads_bank && spec.weight_kind == RmsNormWeightKind::OnePlusWeight,
      0, 0, 0,
      to_u32(input_stride, "RMSNorm input stride exceeds shader range"),
      norm_argument_address, norm_weight_address, direct_addresses};
  const std::array infos{input_binding.info(), weight_binding.info(),
                         output_binding.info()};
  const auto active_infos = std::span<const vk::DescriptorBufferInfo>(infos);
  if (invocation_arguments) {
    validate_invocation_copy_separation(
        *invocation_arguments, SingleGpuFloat32RmsNormSpec::argument_bytes,
        pre_copies);
    validate_invocation_copy_separation(
        *invocation_arguments, SingleGpuFloat32RmsNormSpec::argument_bytes,
        post_copies);
    retained.push_back(invocation_arguments->buffer);
  }
  const bool uniform = spec.activation.input == spec.activation.output;
  const auto &family = invocation_arguments
      ? (uniform ? kDtype4RmsnormFixed : kDtype4RmsnormFixed_from_f32)
      : (uniform ? kDtype4RmsnormFixedDirect : kDtype4RmsnormFixedDirect_from_f32);
  auto variant = activation_pipeline_variant(spec.activation);
  if (reads_bank)
    variant = static_cast<VulkanComputePipelineVariant>(
        static_cast<std::uint32_t>(variant) + 0x100);
  variant = static_cast<VulkanComputePipelineVariant>(
        static_cast<std::uint32_t>(variant) + 0x100);
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.packed_rows;
  correlation.logical_range_end = spec.width;
  static_assert(infos.size() == SingleGpuFloat32RmsNormSpec::descriptor_count);
  const std::array specialization{
      VulkanComputeSpecializationConstant{12, spec.invocation_root ? 1u : 0u},
      VulkanComputeSpecializationConstant{
          13, to_u32(spec.weight_rows, "RMSNorm weight row count exceeds shader range")}};
  auto prepared = make_dispatch(
      runtime,
      activation_shader(family, spec.activation, uniform, !uniform),
      std::move(retained), active_infos, std::as_bytes(std::span(&push, 1)),
      VulkanKernelId::Float32RmsNorm, {rows, 1, 1}, correlation, pre_copies,
      post_copies, workload, variant, spec.members.size() > 1,
      spec.members.size() == 1, invocation_arguments != nullptr, specialization);
  if (invocation_arguments) {
    const std::array operands{spec.input, spec.output, spec.weight};
    write_invocation_device_addresses(*invocation_arguments, operands);
    publish_norm_scalars(*invocation_arguments, operands.size(), spec.epsilon,
                         spec.weight_kind);
    prepared.impl_->install_fixed_invocation(*invocation_arguments);

  }
  prepared.impl_->invocation_root = spec.invocation_root;
  prepared.impl_->rmsnorm_buffers.emplace(
      PreparedSingleGpuFloat32Dispatch::Impl::RmsNormBuffers{
          spec.input, spec.weight, spec.output, spec.members, spec.packed_rows,
          spec.width, spec.epsilon, spec.weight_kind, spec.gather_members,
          spec.scatter_members, spec.activation, input_stride, spec.weight_rows});
  const auto logical_input =
      spec.members.empty() ? spec.input : spec.members.front().input;
  const auto logical_output =
      spec.members.empty() ? spec.output : spec.members.front().output;
  prepared.impl_->observation = {
      VulkanKernelId::Float32RmsNorm,
      {logical_input, spec.weight},
      {logical_output},
      0,
      0,
      0,
      spec.members.empty() ? 0 : spec.members.size(),
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

namespace {

bool unary_has_parameter(SingleGpuFloat32UnaryKind kind) noexcept {
  return kind == SingleGpuFloat32UnaryKind::Scale ||
         kind == SingleGpuFloat32UnaryKind::Softcap;
}

} // namespace

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_unary(
    const SingleGpuFloat32UnarySpec &spec,
    const VulkanBufferSlice *invocation_arguments,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows) {
  const auto validated = validate_float32_operands(spec);
  const auto &[count, row_width, input_stride, output_stride, uniform,
               to_float32, from_float32, input_bytes, output_bytes, runtime] =
      validated;
  VulkanInvocationDescriptorLayout::validate_request(
      invocation_arguments, input_windows, output_windows);
  const bool frame_parameter = invocation_arguments && unary_has_parameter(spec.kind);
  if (invocation_arguments) {
    validate_invocation_argument_bank(*invocation_arguments, runtime,
                                      frame_parameter ? 3 : 2);
    if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.input, input_bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.output, output_bytes))
      throw std::invalid_argument("Float32 argument bank aliases activation");
  }
  std::vector<VulkanDeviceBuffer> retained{spec.input.buffer,
                                           spec.output.buffer};
  std::vector<PendingBufferCopy> pre_copies;
  std::vector<PendingBufferCopy> post_copies;
  if (!spec.members.empty()) {
    retained.reserve(2 + spec.members.size() * 2);
    pre_copies.reserve(spec.members.size());
    post_copies.reserve(spec.members.size());
    std::size_t expected = 0;
    for (const auto &member : spec.members) {
      if (member.element_begin != expected ||
          member.element_end <= member.element_begin ||
          member.element_end > spec.element_count)
        throw std::invalid_argument("invalid packed unary member range");
      const auto member_input_bytes =
          checked_multiply(member.element_end - member.element_begin,
                           spec.activation.input_element_bytes,
                           "packed unary member bytes overflow");
      const auto member_output_bytes =
          checked_multiply(member.element_end - member.element_begin,
                           spec.activation.output_element_bytes,
                           "packed unary output bytes overflow");
      validate_vulkan_operand_slice(
          member.input, runtime->place(), member_input_bytes,
          spec.activation.input_element_bytes, "invalid packed unary input");
      validate_vulkan_operand_slice(
          member.output, runtime->place(), member_output_bytes,
          spec.activation.output_element_bytes, "invalid packed unary output");
      if (member.input.buffer.runtime() != runtime ||
          member.output.buffer.runtime() != runtime)
        throw std::invalid_argument("packed unary members use another runtime");
      const auto packed_input_offset = checked_multiply(
          member.element_begin, spec.activation.input_element_bytes,
          "packed unary member offset overflows");
      const auto packed_output_offset = checked_multiply(
          member.element_begin, spec.activation.output_element_bytes,
          "packed unary output offset overflows");
      if (spec.gather_members)
        pre_copies.push_back(
            {member.input.buffer.buffer(),
             spec.input.buffer.buffer(),
             {member.input.offset_bytes,
              checked_add(spec.input.offset_bytes, packed_input_offset,
                          "packed unary input offset overflows"),
              member_input_bytes},
             member.input.buffer.storage_identity(),
             spec.input.buffer.storage_identity()});
      if (spec.scatter_members)
        post_copies.push_back(
            {spec.output.buffer.buffer(),
             member.output.buffer.buffer(),
             {checked_add(spec.output.offset_bytes, packed_output_offset,
                          "packed unary output offset overflows"),
              member.output.offset_bytes, member_output_bytes},
             spec.output.buffer.storage_identity(),
             member.output.buffer.storage_identity()});
      retained.push_back(member.input.buffer);
      retained.push_back(member.output.buffer);
      expected = member.element_end;
    }
    if (expected != spec.element_count)
      throw std::invalid_argument("incomplete packed unary member range");
  }
  const auto input_binding = vulkan_operand_descriptor_binding(
      spec.input, input_bytes, spec.activation.input_element_bytes, *runtime);
  const auto output_binding = vulkan_operand_descriptor_binding(
      spec.output, output_bytes, spec.activation.output_element_bytes,
      *runtime);
  const bool reads_bank = invocation_arguments != nullptr;
  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("unary root requires a fixed invocation frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    const auto &root = *spec.invocation_root;
    if (overlaps(root, sizeof(vk::DeviceAddress), *invocation_arguments,
                 invocation_arguments->size_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.input, input_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.output, output_bytes))
      throw std::invalid_argument("unary root aliases an operand or frame");
  }
  const auto *recorded_root = spec.invocation_root
                                 ? &*spec.invocation_root : invocation_arguments;
  const auto unary_argument_address =
      recorded_root
          ? recorded_root->buffer.device_address() + recorded_root->offset_bytes
          : vk::DeviceAddress{0};
  const std::array direct_addresses{
      !invocation_arguments
          ? spec.input.buffer.device_address() + spec.input.offset_bytes
          : vk::DeviceAddress{0},
      !invocation_arguments
          ? spec.output.buffer.device_address() + spec.output.offset_bytes
          : vk::DeviceAddress{0}};
  UnaryPushConstants push{count,
                          input_stride,
                          output_stride,
                          static_cast<std::uint32_t>(spec.kind),
                          frame_parameter ? 0.0f : spec.parameter,
                          row_width,
                          unary_argument_address,
                          direct_addresses};
  static_assert(sizeof(UnaryPushConstants) == 48);
  const std::array infos{input_binding.info(), output_binding.info()};
  const auto active_infos = std::span<const vk::DescriptorBufferInfo>(infos);
  if (invocation_arguments) {
    const auto frame_bytes = frame_parameter
        ? VulkanInvocationFrameLayout::unary_bytes
        : VulkanInvocationFrameLayout::unary_operands * sizeof(vk::DeviceAddress);
    validate_invocation_copy_separation(*invocation_arguments, frame_bytes,
                                        pre_copies);
    validate_invocation_copy_separation(*invocation_arguments, frame_bytes,
                                        post_copies);
    retained.push_back(invocation_arguments->buffer);
  }
  auto correlation = spec.correlation;
  correlation.logical_range_end = spec.element_count;
  auto variant = activation_pipeline_variant(spec.activation);
  if (reads_bank)
    variant = static_cast<VulkanComputePipelineVariant>(
        static_cast<std::uint32_t>(variant) + 0x100);
  variant = static_cast<VulkanComputePipelineVariant>(
        static_cast<std::uint32_t>(variant) + 0x100);
  const auto &family = invocation_arguments
      ? (uniform ? kDtype4UnaryFixed
                 : to_float32 ? kDtype4UnaryFixed_to_f32
                              : kDtype4UnaryFixed_from_f32)
      : (uniform ? kDtype4UnaryFixedDirect
                 : to_float32 ? kDtype4UnaryFixedDirect_to_f32
                              : kDtype4UnaryFixedDirect_from_f32);
  const std::array specialization{
      VulkanComputeSpecializationConstant{12, spec.invocation_root ? 1u : 0u}};
  auto prepared = make_dispatch(
      runtime,
      activation_shader(family, spec.activation, uniform, from_float32),
      std::move(retained), active_infos, std::as_bytes(std::span(&push, 1)),
      VulkanKernelId::Float32UnaryTransform, {(count + 255) / 256, 1, 1},
      correlation, pre_copies, post_copies, {}, variant, !spec.members.empty(),
      spec.members.size() == 1,
      spec.defer_initial_command_recording || invocation_arguments, specialization);
  prepared.impl_->invocation_root = spec.invocation_root;
  if (invocation_arguments) {
    const std::array operands{spec.input, spec.output};
    write_invocation_device_addresses(*invocation_arguments, operands);
    if (frame_parameter)
      publish_float_scalar(*invocation_arguments, operands.size(), spec.parameter);
    prepared.impl_->install_fixed_invocation(*invocation_arguments);

  }
  std::vector<VulkanBufferSlice> observed_inputs;
  std::vector<VulkanBufferSlice> observed_outputs;
  if (spec.members.empty()) {
    observed_inputs.push_back(spec.input);
    observed_outputs.push_back(spec.output);
  } else {
    observed_inputs.reserve(spec.members.size());
    observed_outputs.reserve(spec.members.size());
    for (const auto &member : spec.members) {
      observed_inputs.push_back(member.input);
      observed_outputs.push_back(member.output);
    }
  }
  prepared.impl_->observation = {
      VulkanKernelId::Float32UnaryTransform,
      std::move(observed_inputs),
      std::move(observed_outputs),
      0,
      0,
      0,
      spec.members.size(),
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

RetainedSingleGpuFloat32Program RetainedSingleGpuFloat32Program::prepare(
    const SingleGpuFloat32UnarySpec &spec,
    const VulkanBufferSlice &argument_bank,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows) {
  if (!spec.members.empty())
    throw std::invalid_argument(
        "unary invocation arguments require direct operands");
  auto deferred = spec;
  deferred.defer_initial_command_recording = true;
  auto prepared = prepare_single_gpu_float32_unary(
      deferred, &argument_bank, input_windows, output_windows);
  auto program = from_prepared(std::move(prepared), argument_bank);
  auto frozen = spec;
  frozen.input = {};
  frozen.output = {};
  frozen.correlation = {};
  program.state_->geometry = std::move(frozen);
  return program;
}

RetainedSingleGpuFloat32Program RetainedSingleGpuFloat32Program::from_prepared(
    PreparedSingleGpuFloat32Dispatch prepared,
    const VulkanBufferSlice &argument_bank,
    std::shared_ptr<const VulkanInvocationOperation> operation) {
  auto state = std::make_shared<State>(
      prepared.record(), operation ? operation->required_bytes().front()
                                   : prepared.observation().inputs.front().size_bytes);
  if (operation)
    state->geometry = std::move(operation);
  state->arguments = argument_bank;
  state->arguments.retained_storage.reset();
  // Keep the validated physical resources, not the constructor's one-shot
  // semantic/timestamp claim or the original source's pool lease.
  prepared.impl_->dispatch.cancel_before_submission();
  prepared.impl_->dispatch = {};
  prepared.impl_->observation.inputs.clear();
  prepared.impl_->observation.outputs.clear();
  prepared.impl_->invocation_arguments->retained_storage.reset();
  prepared.impl_->reusable_command = true;
  prepared.impl_->gemm_buffers.reset();
  prepared.impl_->rmsnorm_buffers.reset();
  prepared.impl_->binary_elementwise_buffers.reset();
  state->idle = std::move(prepared.impl_);
  return RetainedSingleGpuFloat32Program(std::move(state));
}

RetainedSingleGpuFloat32Program RetainedSingleGpuFloat32Program::retain(
    PreparedSingleGpuFloat32Dispatch prepared,
    const VulkanBufferSlice &argument_bank,
    std::shared_ptr<const VulkanInvocationOperation> operation) {
  if (!prepared.impl_ || !operation || !prepared.impl_->invocation_arguments ||
      operation->runtime() != prepared.impl_->runtime ||
      argument_bank.buffer.storage_identity() !=
          prepared.impl_->invocation_arguments->buffer.storage_identity() ||
      argument_bank.offset_bytes !=
          prepared.impl_->invocation_arguments->offset_bytes ||
      argument_bank.size_bytes !=
          prepared.impl_->invocation_arguments->size_bytes)
    throw std::logic_error(
        "retained Vulkan operation differs from its prepared body");
  return from_prepared(std::move(prepared), argument_bank,
                       std::move(operation));
}

RetainedSingleGpuFloat32Program RetainedSingleGpuFloat32Program::prepare(
    const SingleGpuFloat32GemmSpec &spec,
    const VulkanBufferSlice &argument_bank,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows) {
  if (!spec.members.empty())
    throw std::invalid_argument(
        "GEMM invocation arguments require direct operands");
  auto prepared = prepare_single_gpu_float32_gemm(
      spec, &argument_bank, input_windows, output_windows);
  auto program = from_prepared(std::move(prepared), argument_bank);
  auto frozen = spec;
  frozen.input = {};
  frozen.output = {};
  frozen.correlation = {};
  program.state_->geometry = std::move(frozen);
  return program;
}

RetainedSingleGpuFloat32Program RetainedSingleGpuFloat32Program::prepare(
    const SingleGpuFloat32RmsNormSpec &spec,
    const VulkanBufferSlice &argument_bank,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows) {
  if (!spec.members.empty())
    throw std::invalid_argument(
        "RMSNorm invocation arguments require direct operands");
  auto prepared = prepare_single_gpu_float32_rmsnorm(
      spec, &argument_bank, input_windows, output_windows);
  auto program = from_prepared(std::move(prepared), argument_bank);
  auto frozen = spec;
  frozen.input = {};
  frozen.output = {};
  frozen.correlation = {};
  program.state_->geometry = std::move(frozen);
  return program;
}

RetainedSingleGpuFloat32Program RetainedSingleGpuFloat32Program::prepare(
    const SingleGpuFloat32ResidualAddSpec &spec,
    const VulkanBufferSlice &argument_bank,
    std::span<const VulkanBufferSlice> lhs_windows,
    std::span<const VulkanBufferSlice> output_windows,
    std::span<const VulkanBufferSlice> rhs_windows) {
  if (!spec.members.empty())
    throw std::invalid_argument(
        "residual invocation arguments require direct operands");
  auto prepared = prepare_single_gpu_float32_residual_add(
      spec, &argument_bank, lhs_windows, output_windows, rhs_windows);
  auto program = from_prepared(std::move(prepared), argument_bank);
  auto frozen = spec;
  frozen.lhs = {};
  frozen.rhs = {};
  frozen.output = {};
  frozen.correlation = {};
  program.state_->geometry = std::move(frozen);
  return program;
}

RetainedSingleGpuFloat32Program RetainedSingleGpuFloat32Program::prepare(
    const SingleGpuFloat32SiluMultiplySpec &spec,
    SingleGpuFloat32GatedActivationKind kind,
    const VulkanBufferSlice &argument_bank,
    std::span<const VulkanBufferSlice> gate_windows,
    std::span<const VulkanBufferSlice> output_windows,
    std::span<const VulkanBufferSlice> up_windows) {
  if (kind != SingleGpuFloat32GatedActivationKind::SiluMultiply &&
      kind != SingleGpuFloat32GatedActivationKind::GeluMultiply)
    throw std::invalid_argument(
        "gated invocation requires SiLU or GELU geometry");
  if (!spec.members.empty())
    throw std::invalid_argument(
        "gated invocation arguments require direct operands");
  auto prepared = prepare_single_gpu_float32_gated_activation(
      spec, kind, 0.0f, &argument_bank, gate_windows, output_windows,
      up_windows);
  auto program = from_prepared(std::move(prepared), argument_bank);
  auto frozen = spec;
  frozen.gate = {};
  frozen.up = {};
  frozen.output = {};
  frozen.correlation = {};
  program.state_->geometry = std::move(frozen);
  return program;
}

RetainedSingleGpuFloat32Program RetainedSingleGpuFloat32Program::prepare(
    const SingleGpuFloat32ClippedSwiGluSpec &spec,
    const VulkanBufferSlice &argument_bank,
    std::span<const VulkanBufferSlice> gate_windows,
    std::span<const VulkanBufferSlice> output_windows,
    std::span<const VulkanBufferSlice> up_windows) {
  auto prepared = prepare_single_gpu_float32_clipped_swiglu(
      spec, &argument_bank, gate_windows, output_windows, up_windows);
  auto program = from_prepared(std::move(prepared), argument_bank);
  auto frozen = spec;
  frozen.gate = {};
  frozen.up = {};
  frozen.output = {};
  frozen.correlation = {};
  program.state_->geometry = std::move(frozen);
  return program;
}

// Row geometry and arithmetic remain immutable; only the current ranges are
// supplied at invocation. Physical reuse is settled by the common owner.
RetainedSingleGpuFloat32Program RetainedSingleGpuFloat32Program::prepare(
    const SingleGpuFloat32GroupedGateActivationSpec &spec,
    const VulkanBufferSlice &argument_bank,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows) {
  auto prepared = prepare_single_gpu_float32_grouped_gate_activation(
      spec, &argument_bank, input_windows, output_windows);
  auto program = from_prepared(std::move(prepared), argument_bank);
  auto frozen = spec;
  frozen.combined = {};
  frozen.output = {};
  frozen.correlation = {};
  program.state_->geometry = std::move(frozen);
  return program;
}

RetainedSingleGpuFloat32Program RetainedSingleGpuFloat32Program::prepare(
    const SingleGpuFloat32RowSigmoidMultiplySpec &spec,
    const VulkanBufferSlice &argument_bank,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows,
    std::span<const VulkanBufferSlice> gate_windows) {
  auto prepared = prepare_single_gpu_float32_row_sigmoid_multiply(
      spec, &argument_bank, input_windows, output_windows, gate_windows);
  auto program = from_prepared(std::move(prepared), argument_bank);
  auto frozen = spec;
  frozen.input = {};
  frozen.gates = {};
  frozen.output = {};
  frozen.correlation = {};
  program.state_->geometry = std::move(frozen);
  return program;
}

// Freeze the model weight and computation, not a prior invocation's inputs or
// either output. Both outputs use the same pending owner as all other ports.
RetainedSingleGpuFloat32Program RetainedSingleGpuFloat32Program::prepare(
    const SingleGpuFloat32ResidualRmsNormSpec &spec,
    const VulkanBufferSlice &argument_bank,
    std::span<const VulkanBufferSlice> lhs_windows,
    std::span<const VulkanBufferSlice> residual_windows,
    std::span<const VulkanBufferSlice> rhs_windows,
    std::span<const VulkanBufferSlice> norm_windows) {
  auto prepared = prepare_single_gpu_float32_residual_rmsnorm(
      spec, &argument_bank, lhs_windows, residual_windows, rhs_windows,
      norm_windows);
  auto program = from_prepared(std::move(prepared), argument_bank);
  auto frozen = spec;
  frozen.lhs = {};
  frozen.rhs = {};
  frozen.residual_output = {};
  frozen.norm_output = {};
  frozen.correlation = {};
  program.state_->geometry = std::move(frozen);
  return program;
}

VulkanBufferSlice RetainedSingleGpuFloat32Program::operand_window(
    const VulkanBufferSlice &operand, std::size_t element_bytes) {
  const auto runtime = operand.buffer.runtime();
  if (!runtime)
    throw std::invalid_argument("invocation operand window has no runtime");
  validate_vulkan_operand_slice(operand, runtime->place(), operand.size_bytes,
                                element_bytes,
                                "invalid invocation operand window");
  const auto binding = invocation_operand_window(operand, operand.size_bytes,
                                                 element_bytes, *runtime);
  return {runtime->place(), operand.buffer,
          static_cast<std::size_t>(binding.info().offset),
          static_cast<std::size_t>(binding.info().range)};
}

bool RetainedSingleGpuFloat32Program::covers_input(
    const VulkanBufferSlice &input) const noexcept {
  if (!state_ || input.place != state_->arguments.place ||
      input.buffer.runtime() != state_->arguments.buffer.runtime())
    return false;
  const auto bytes = std::visit(
      [](const auto &geometry) {
        if constexpr (std::is_same_v<
                          std::decay_t<decltype(geometry)>,
                          std::shared_ptr<const VulkanInvocationOperation>>)
          return geometry->element_bytes().front();
        else
          return geometry.activation.input_element_bytes;
      },
      state_->geometry);
  const auto required = state_->input_bytes;
  if (!bytes || input.offset_bytes % bytes || input.size_bytes < required)
    return false;
  std::lock_guard lock(state_->mutex);
  if (!state_->idle)
    return false;
  return input.buffer.is_valid() &&
         (input.buffer.usage() & vk::BufferUsageFlagBits::eStorageBuffer) &&
         input.offset_bytes <= input.buffer.size() &&
         required <= input.buffer.size() - input.offset_bytes;
}

std::vector<VulkanBufferSlice> RetainedSingleGpuFloat32Program::operand_windows(
    std::span<const VulkanBufferSlice> operands, std::size_t element_bytes) {
  if (operands.empty())
    return {};
  std::vector<VulkanBufferSlice> windows;
  windows.reserve(operands.size());
  for (const auto &operand : operands)
    windows.push_back(operand_window(operand, element_bytes));
  return normalize_invocation_windows(windows, element_bytes,
                                      operands.front().buffer.runtime());
}

PreparedSingleGpuFloat32Dispatch
RetainedSingleGpuFloat32Program::bind_invocation(
    const VulkanBufferSlice &input, const VulkanBufferSlice &output,
    const VulkanBufferSlice &argument_bank,
    VulkanDispatchCorrelation correlation) {
  return bind_invocation(std::array{input, output}, argument_bank, correlation);
}

PreparedSingleGpuFloat32Dispatch
RetainedSingleGpuFloat32Program::bind_invocation(
    std::span<const VulkanBufferSlice> operands,
    const VulkanBufferSlice &argument_bank,
    VulkanDispatchCorrelation correlation) {
  if (!state_)
    throw std::logic_error(
        "retained Float32 program has no physical resources");
  // The ordinary operation validator owns bounds/alias policy. Recorded
  // geometry remains immutable; this inventory contains current addresses.
  constexpr std::array<std::size_t, 1> primary_output{1};
  constexpr std::array<std::size_t, 2> fused_outputs{1, 3};
  const auto validated = std::visit(
      [&](auto current) {
        using Spec = std::decay_t<decltype(current)>;
        if constexpr (std::is_same_v<Spec, std::shared_ptr<const VulkanInvocationOperation>>) {
          current->validate(operands);
          return std::tuple(
              std::vector<std::size_t>(current->required_bytes().begin(), current->required_bytes().end()),
              std::vector<std::size_t>(current->element_bytes().begin(), current->element_bytes().end()),
              current->runtime(), current->output_ports());
        } else if constexpr (std::is_same_v<Spec, SingleGpuFloat32ResidualAddSpec>) {
          if (operands.size() != 3)
            throw std::invalid_argument(
                "Float32 invocation operand count differs from operation");
          current.lhs = operands[0];
          current.output = operands[1];
          current.rhs = operands[2];
          const auto value = validate_float32_operands(current);
          return std::tuple(
              std::vector{value.bytes, value.bytes, value.rhs_bytes},
              std::vector{current.activation.input_element_bytes,
                          current.activation.output_element_bytes,
                          value.rhs_element_bytes},
              value.runtime, std::span<const std::size_t>(primary_output));
        } else if constexpr (std::is_same_v<Spec,
                                            SingleGpuFloat32SiluMultiplySpec> ||
                             std::is_same_v<
                                 Spec, SingleGpuFloat32ClippedSwiGluSpec>) {
          if (operands.size() != 3)
            throw std::invalid_argument(
                "Float32 invocation operand count differs from operation");
          current.gate = operands[0];
          current.output = operands[1];
          current.up = operands[2];
          const auto value = [&] {
            if constexpr (std::is_same_v<Spec,
                                         SingleGpuFloat32ClippedSwiGluSpec>)
              return validate_float32_operands(current);
            else
              return validate_float32_operands(
                  current, gated_activation_kind(state_->kernel.id()));
          }();
          return std::tuple(std::vector{value.bytes, value.bytes, value.bytes},
                            std::vector{current.activation.input_element_bytes,
                                        current.activation.output_element_bytes,
                                        current.activation.input_element_bytes},
                            value.runtime,
                            std::span<const std::size_t>(primary_output));
        } else if constexpr (std::is_same_v<
                                 Spec,
                                 SingleGpuFloat32GroupedGateActivationSpec>) {
          if (operands.size() != 2)
            throw std::invalid_argument(
                "Float32 invocation operand count differs from operation");
          current.combined = operands[0];
          current.output = operands[1];
          const auto value = validate_float32_operands(current);
          return std::tuple(
              std::vector{value.input_bytes, value.output_bytes},
              std::vector{current.activation.input_element_bytes,
                          current.activation.output_element_bytes},
              value.runtime, std::span<const std::size_t>(primary_output));
        } else if constexpr (std::is_same_v<
                                 Spec,
                                 SingleGpuFloat32RowSigmoidMultiplySpec>) {
          if (operands.size() != 3)
            throw std::invalid_argument(
                "Float32 invocation operand count differs from operation");
          current.input = operands[0];
          current.output = operands[1];
          current.gates = operands[2];
          const auto value = validate_float32_operands(current);
          return std::tuple(
              std::vector{value.bytes, value.bytes, value.gate_bytes},
              std::vector{current.activation.input_element_bytes,
                          current.activation.output_element_bytes,
                          current.activation.input_element_bytes},
              value.runtime, std::span<const std::size_t>(primary_output));
        } else if constexpr (std::is_same_v<
                                 Spec, SingleGpuFloat32ResidualRmsNormSpec>) {
          if (operands.size() != 4)
            throw std::invalid_argument(
                "Float32 invocation operand count differs from operation");
          current.lhs = operands[0];
          current.residual_output = operands[1];
          current.rhs = operands[2];
          current.norm_output = operands[3];
          const auto value = validate_float32_operands(current);
          return std::tuple(std::vector<std::size_t>(4, value.bytes),
                            std::vector<std::size_t>(4, sizeof(float)),
                            value.runtime,
                            std::span<const std::size_t>(fused_outputs));
        } else {
          if (operands.size() != 2)
            throw std::invalid_argument(
                "Float32 invocation operand count differs from operation");
          current.input = operands[0];
          current.output = operands[1];
          current.correlation = correlation;
          const auto value = validate_float32_operands(current);
          return std::tuple(
              std::vector{value.input_bytes, value.output_bytes},
              std::vector{current.activation.input_element_bytes,
                          current.activation.output_element_bytes},
              value.runtime, std::span<const std::size_t>(primary_output));
        }
      },
      state_->geometry);
  const auto &[required_bytes, element_bytes, runtime, output_ports] =
      validated;
  if (runtime != state_->arguments.buffer.runtime() ||
      correlation.evaluation_owned_fence !=
          state_->geometry_correlation.evaluation_owned_fence)
    throw std::invalid_argument(
        "Float32 invocation changes runtime or fence owner");
  const auto *unary = std::get_if<SingleGpuFloat32UnarySpec>(&state_->geometry);
  const auto *clipped =
      std::get_if<SingleGpuFloat32ClippedSwiGluSpec>(&state_->geometry);
  const auto *grouped =
      std::get_if<SingleGpuFloat32GroupedGateActivationSpec>(&state_->geometry);
  const bool unary_parameter = unary && unary_has_parameter(unary->kind);
  validate_invocation_argument_bank(argument_bank, runtime,
      operands.size() + static_cast<std::size_t>(unary_parameter || clipped || grouped));
  if (argument_bank.buffer.storage_identity() !=
          state_->arguments.buffer.storage_identity() ||
      argument_bank.offset_bytes != state_->arguments.offset_bytes ||
      argument_bank.size_bytes != state_->arguments.size_bytes)
    throw std::invalid_argument(
        "Float32 argument bank differs from recorded window");
  for (std::size_t i = 0; i < operands.size(); ++i) {
    if (overlaps(state_->arguments, state_->arguments.size_bytes, operands[i],
                 required_bytes[i]))
      throw std::invalid_argument("Float32 argument bank aliases activation");
  }
  // Current observations retain semantic range readers, not cached metadata.
  std::vector<VulkanBufferSlice> inputs, outputs;
  inputs.reserve(operands.size() - output_ports.size() + 2);
  outputs.reserve(output_ports.size());
  for (std::size_t i = 0; i < operands.size(); ++i) {
    const bool output = std::find(output_ports.begin(), output_ports.end(),
                                  i) != output_ports.end();
    (output ? outputs : inputs).push_back(operands[i]);
  }
  if (const auto *gemm =
          std::get_if<SingleGpuFloat32GemmSpec>(&state_->geometry)) {
    inputs.push_back(gemm->weight);
    if (gemm->bias)
      inputs.push_back(*gemm->bias);
  }
  if (const auto *norm =
          std::get_if<SingleGpuFloat32RmsNormSpec>(&state_->geometry))
    inputs.push_back(norm->weight);
  if (const auto *fused =
          std::get_if<SingleGpuFloat32ResidualRmsNormSpec>(&state_->geometry))
    inputs.push_back(fused->weight);
  if (const auto *operation =
          std::get_if<std::shared_ptr<const VulkanInvocationOperation>>(
              &state_->geometry)) {
    const auto statics = (*operation)->static_inputs();
    inputs.insert(inputs.end(), statics.begin(), statics.end());
  }
  std::lock_guard lock(state_->mutex);
  if (!state_->idle)
    throw std::logic_error(
        "retained Float32 program still has an invocation reader");
  auto &physical = *state_->idle;
  if (std::holds_alternative<SingleGpuFloat32GemmSpec>(state_->geometry))
    validate_invocation_argument_bank(argument_bank, runtime, 4);
  PreparedVulkanDispatch logical;
  if (!correlation.command_generation)
    correlation.command_generation =
        physical.runtime->next_command_generation();
  correlation.packed_rows = state_->geometry_correlation.packed_rows;
  correlation.logical_range_begin =
      state_->geometry_correlation.logical_range_begin;
  correlation.logical_range_end =
      state_->geometry_correlation.logical_range_end;
  prepare_dispatch_invocation(physical, state_->kernel, state_->groups,
                              correlation, logical, state_->workload);
  // Only the invocation frame changes. Geometry and encoded BDA roots remain
  // fixed, so neither descriptor replacement nor command reset is required.
  physical.invocation_arguments = argument_bank;
  write_invocation_device_addresses(state_->arguments, operands);
  if (unary_parameter)
    publish_float_scalar(state_->arguments, operands.size(), unary->parameter);
  else if (clipped)
    publish_float_scalar(state_->arguments, operands.size(), clipped->limit);
  else if (grouped)
    publish_float_scalar(state_->arguments, operands.size(),
                         grouped->clipped_swiglu_limit);
  {
    if (const auto *gemm =
            std::get_if<SingleGpuFloat32GemmSpec>(&state_->geometry)) {
      // Coefficients are invocation data even when one model keeps them stable.
      publish_norm_weight_argument(state_->arguments, gemm->weight, 2);
      publish_norm_weight_argument(state_->arguments,
                                   gemm->bias.value_or(gemm->weight), 3);
    } else if (const auto *norm =
            std::get_if<SingleGpuFloat32RmsNormSpec>(&state_->geometry)) {
      // A different prepared operation may have used this bank since the last
      // replay. Republish the weight along with the changing input/output.
      publish_norm_weight_argument(state_->arguments, norm->weight, 2);
      publish_norm_scalars(state_->arguments, 3, norm->epsilon, norm->weight_kind);
    } else if (const auto *fused =
                   std::get_if<SingleGpuFloat32ResidualRmsNormSpec>(&state_->geometry)) {
      publish_norm_weight_argument(state_->arguments, fused->weight, 4);
      publish_norm_scalars(state_->arguments, 5, fused->epsilon, fused->weight_kind);
    } else if (const auto *operation =
                   std::get_if<std::shared_ptr<const VulkanInvocationOperation>>(
                       &state_->geometry)) {
      (*operation)->publish_model_arguments(state_->arguments);
    }
  }
  physical.observation.inputs = std::move(inputs);
  physical.observation.outputs = std::move(outputs);
  physical.observation.execution_authority_active = true;
  physical.dispatch = std::move(logical);
  if (physical.command_encoded)
    physical.dispatch.adopt_retained_encoding();
  physical.observation.timestamp_query_reserved =
      physical.dispatch.record().timestamp_query_slot.has_value();
  physical.retained_program = state_;
  return PreparedSingleGpuFloat32Dispatch(std::move(state_->idle));
}

namespace {

// Resolve the coordinate pairing independently of the number of rotated
// pairs. A legacy odd full head has one copied tail; an explicit prefix is even.
std::uint32_t split_half_pairing_span(std::size_t head, std::size_t rotary,
                                     std::size_t prefix, bool split_half) {
  const auto span = prefix ? prefix : head - head % 2;
  if ((prefix && (!split_half || prefix % 2 || prefix > head)) ||
      rotary > span)
    throw std::invalid_argument("invalid RoPE split-half pairing span");
  return to_u32_offset(span, "RoPE pairing span exceeds shader range");
}

PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_rope(const SingleGpuFloat32SplitHalfRopeSpec &spec,
                                VulkanKernelId kernel) {
  const auto rows = to_u32(spec.rows, "invalid M19.3 RoPE rows");
  const auto query_heads =
      to_u32(spec.query_heads, "invalid M19.3 RoPE query heads");
  const auto validated_kv_heads =
      to_u32(spec.kv_heads, "invalid M19.3 RoPE KV heads");
  const auto dispatched_kv_heads =
      spec.process_key ? validated_kv_heads : std::uint32_t{0};
  const auto head_dimension =
      to_u32(spec.head_dimension, "invalid M19.3 RoPE head dimension");
  const auto rotary_dimension =
      to_u32(spec.rotary_dimension, "invalid M19.3 RoPE rotary dimension");
  const auto position_rows_value =
      spec.position_rows == 0 ? spec.rows : spec.position_rows;
  const auto position_rows =
      to_u32(position_rows_value, "invalid M19.3 RoPE position rows");
  const auto position_end =
      checked::try_add(spec.position_begin, position_rows_value);
  if (spec.rotary_dimension > spec.head_dimension ||
      spec.rotary_dimension % 2 != 0 || !position_rows_value ||
      position_rows_value > spec.rows || spec.rows % position_rows_value != 0 ||
      !position_end)
    throw std::invalid_argument("invalid M19.3 split-half RoPE geometry");
  const auto query_elements = checked_multiply(
      checked_multiply(spec.rows, spec.query_heads, "RoPE query row overflow"),
      spec.head_dimension, "RoPE query size overflow");
  const auto key_elements =
      spec.process_key
          ? checked_multiply(checked_multiply(spec.rows, spec.kv_heads,
                                              "RoPE key row overflow"),
                             spec.head_dimension, "RoPE key size overflow")
          : std::size_t{1};
  const auto pair_elements =
      checked_multiply(position_rows_value, spec.rotary_dimension / 2,
                       "RoPE pair size overflow");
  if (spec.activation.input != spec.activation.output ||
      spec.activation.input_element_bytes !=
          spec.activation.output_element_bytes)
    throw std::invalid_argument("RoPE activation storage is not uniform");
  const auto query_bytes =
      checked_multiply(query_elements, spec.activation.input_element_bytes,
                       "RoPE query byte overflow");
  const auto key_bytes =
      checked_multiply(key_elements, spec.activation.input_element_bytes,
                       "RoPE key byte overflow");
  const auto pair_bytes =
      checked_multiply(pair_elements, sizeof(float), "RoPE pair byte overflow");
  auto runtime = common_runtime(spec.query, spec.query_output);
  validate_vulkan_operand_slice(spec.query, runtime->place(), query_bytes,
                                spec.activation.input_element_bytes,
                                "invalid RoPE query input");
  validate_vulkan_operand_slice(spec.key, runtime->place(), key_bytes,
                                spec.activation.input_element_bytes,
                                "invalid RoPE key input");
  validate_slice(spec.cosine, runtime->place(), pair_bytes,
                 "invalid RoPE cosine input");
  validate_slice(spec.sine, runtime->place(), pair_bytes,
                 "invalid RoPE sine input");
  validate_vulkan_operand_slice(
      spec.query_output, runtime->place(), query_bytes,
      spec.activation.output_element_bytes, "invalid RoPE query output");
  validate_vulkan_operand_slice(spec.key_output, runtime->place(), key_bytes,
                                spec.activation.output_element_bytes,
                                "invalid RoPE key output");
  if (spec.key.buffer.runtime() != runtime ||
      spec.cosine.buffer.runtime() != runtime ||
      spec.sine.buffer.runtime() != runtime ||
      spec.key_output.buffer.runtime() != runtime)
    throw std::invalid_argument("M19.3 RoPE buffers use different runtimes");
  for (const auto &[output, output_bytes, allowed_input, allowed_bytes] :
       {std::tuple{spec.query_output, query_bytes, spec.query, query_bytes},
        std::tuple{spec.key_output, key_bytes, spec.key, key_bytes}})
    for (const auto &input :
         {std::pair{spec.query, query_bytes}, std::pair{spec.key, key_bytes},
          std::pair{spec.cosine, pair_bytes}, std::pair{spec.sine, pair_bytes}})
      if (overlaps(output, output_bytes, input.first, input.second) &&
          !(exact_slice(output, output_bytes, allowed_input, allowed_bytes) &&
            exact_slice(input.first, input.second, allowed_input,
                        allowed_bytes)))
        throw std::invalid_argument("M19.3 RoPE output aliases an input");
  if (overlaps(spec.query_output, query_bytes, spec.key_output, key_bytes))
    throw std::invalid_argument("M19.3 RoPE outputs overlap");
  const auto pairing_span = split_half_pairing_span(
      spec.head_dimension, spec.rotary_dimension, spec.split_half_pairing_span,
      kernel == VulkanKernelId::Float32SplitHalfRope);
  const SplitHalfRopePushConstants fixed_base{
      rows, position_rows, query_heads, dispatched_kv_heads,
      head_dimension, rotary_dimension,
      kernel == VulkanKernelId::Float32SplitHalfRope ? pairing_span : 0u,
      0, 0, 0, 0, 0};
  const std::array operands{spec.query, spec.key, spec.cosine, spec.sine,
                            spec.query_output, spec.key_output};
  if (spec.invocation_root) {
    if (!spec.invocation_arguments)
      throw std::invalid_argument("RoPE root requires a fixed invocation frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    if (overlaps(*spec.invocation_root, sizeof(vk::DeviceAddress),
                 *spec.invocation_arguments, spec.invocation_arguments->size_bytes))
      throw std::invalid_argument("RoPE root aliases its frame");
    for (const auto &operand : operands)
      if (overlaps(*spec.invocation_root, sizeof(vk::DeviceAddress),
                   operand, operand.size_bytes))
        throw std::invalid_argument("RoPE root aliases an operand");
  }
  SplitHalfRopeFixedPushConstants fixed_push{fixed_base, {}};
  for (std::size_t port = 0; port < operands.size(); ++port)
    fixed_push.pointers[port] = operands[port].buffer.device_address() +
                                operands[port].offset_bytes;
  std::vector<VulkanDeviceBuffer> retained{
      spec.query.buffer, spec.key.buffer, spec.cosine.buffer, spec.sine.buffer,
      spec.query_output.buffer, spec.key_output.buffer};
  if (spec.invocation_arguments) {
    const auto &bank = *spec.invocation_arguments;
    validate_invocation_argument_bank(bank, runtime, 6);
    for (const auto &operand : {spec.query, spec.key, spec.cosine, spec.sine,
                               spec.query_output, spec.key_output})
      if (overlaps(bank, bank.size_bytes, operand, operand.size_bytes))
        throw std::invalid_argument("RoPE argument bank aliases an operand");
    // Populate the current frame; an indirect root is published by the primary.
    write_invocation_device_addresses(bank, operands);
    fixed_push.pointers.fill(0);
    const auto &root = spec.invocation_root ? *spec.invocation_root : bank;
    fixed_push.pointers[0] = root.buffer.device_address() + root.offset_bytes;
    retained.push_back(bank.buffer);
  }
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_begin = spec.position_begin;
  correlation.logical_range_end = spec.position_begin + position_rows_value;
  const auto combined_heads =
      to_u32(checked_add(spec.query_heads,
                         static_cast<std::size_t>(dispatched_kv_heads),
                         "M19.3 RoPE combined-head overflow"),
             "invalid M19.3 RoPE combined heads");
  const auto &family = kernel == VulkanKernelId::Float32SplitHalfRope
                           ? kDtype4SplitHalfRopeFixed
                           : kDtype4InterleavedRopeFixed;
  const auto variant = static_cast<VulkanComputePipelineVariant>(
      static_cast<std::uint32_t>(activation_pipeline_variant(spec.activation)) +
      0x300);
  const std::array fixed_specialization{
      VulkanComputeSpecializationConstant(
          11, static_cast<std::uint32_t>(spec.invocation_arguments.has_value())),
      VulkanComputeSpecializationConstant(12, spec.invocation_root ? 1u : 0u)};
  auto prepared = make_dispatch(
      runtime, activation_shader(family, spec.activation, true),
      std::move(retained), {}, std::as_bytes(std::span(&fixed_push, 1)),
      kernel, {((head_dimension + 1) / 2 + 63) / 64, combined_heads, rows},
      correlation, {}, {}, {}, variant, false, false,
      spec.invocation_arguments.has_value(), fixed_specialization);
  return prepared;
}

} // namespace

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_split_half_rope(
    const SingleGpuFloat32SplitHalfRopeSpec &spec) {
  auto prepared = prepare_single_gpu_float32_rope(
      spec, VulkanKernelId::Float32SplitHalfRope);
  prepared.impl_->invocation_root = spec.invocation_root;
  if (spec.invocation_arguments)
    prepared.impl_->install_fixed_invocation(*spec.invocation_arguments);
  prepared.impl_->rope_buffers.emplace(
      PreparedSingleGpuFloat32Dispatch::Impl::RopeBuffers{spec, true});
  prepared.impl_->observation = {
      VulkanKernelId::Float32SplitHalfRope,
      spec.process_key
          ? std::vector<VulkanBufferSlice>{spec.query, spec.key, spec.cosine,
                                           spec.sine}
          : std::vector<VulkanBufferSlice>{spec.query, spec.cosine, spec.sine},
      spec.process_key
          ? std::vector<VulkanBufferSlice>{spec.query_output, spec.key_output}
          : std::vector<VulkanBufferSlice>{spec.query_output},
      0,
      0,
      0,
      spec.packed_members,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_interleaved_rope(
    const SingleGpuFloat32InterleavedRopeSpec &spec) {
  auto prepared = prepare_single_gpu_float32_rope(
      spec, VulkanKernelId::Float32InterleavedRope);
  prepared.impl_->invocation_root = spec.invocation_root;
  if (spec.invocation_arguments)
    prepared.impl_->install_fixed_invocation(*spec.invocation_arguments);
  prepared.impl_->rope_buffers.emplace(
      PreparedSingleGpuFloat32Dispatch::Impl::RopeBuffers{spec, false});
  prepared.impl_->observation = {
      VulkanKernelId::Float32InterleavedRope,
      spec.process_key
          ? std::vector<VulkanBufferSlice>{spec.query, spec.key, spec.cosine,
                                           spec.sine}
          : std::vector<VulkanBufferSlice>{spec.query, spec.cosine, spec.sine},
      spec.process_key
          ? std::vector<VulkanBufferSlice>{spec.query_output, spec.key_output}
          : std::vector<VulkanBufferSlice>{spec.query_output},
      0,
      0,
      0,
      spec.packed_members,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

// Preserve rotary geometry and source-head layout. Invocation frames publish
// all operand/table addresses; position parameters select the current rows.
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_compiled_rope(
    const SingleGpuFloat32CompiledRopeSpec &spec, bool split_half,
    const VulkanBufferSlice *invocation_arguments) {
  if (spec.use_inverse_frequencies &&
      (!split_half || spec.process_key || spec.sequence_ends))
    throw std::invalid_argument("inverse frequency RoPE requires a split-half query only");
  (void)split_half_pairing_span(spec.head_dimension, spec.rotary_dimension,
                                spec.split_half_pairing_span, split_half);
  const auto rows = to_u32(spec.rows, "invalid compiled RoPE rows");
  const auto query_heads =
      to_u32(spec.query_heads, "invalid compiled RoPE query heads");
  const auto kv_heads = to_u32(spec.kv_heads, "invalid compiled RoPE KV heads");
  const auto head_dimension =
      to_u32(spec.head_dimension, "invalid compiled RoPE head dimension");
  const auto rotary_dimension =
      to_u32(spec.rotary_dimension, "invalid compiled RoPE rotary dimension");
  const auto position_capacity =
      to_u32(spec.position_capacity, "invalid compiled RoPE position capacity");
  const auto parameter_stride =
      to_u32(spec.parameter_stride, "invalid compiled RoPE parameter stride");
  const auto position_word =
      to_u32(spec.position_word, "invalid compiled RoPE position word");
  const auto rows_per_request =
      to_u32(spec.rows_per_request, "invalid compiled RoPE rows per request");
  if (spec.rows % spec.rows_per_request != 0 ||
      spec.rows_per_request > spec.position_capacity)
    throw std::invalid_argument("invalid compiled RoPE row grouping");
  const auto query_input_stride = spec.query_input_head_stride_elements
                                      ? spec.query_input_head_stride_elements
                                      : spec.head_dimension;
  const auto key_input_stride = spec.key_input_head_stride_elements
                                    ? spec.key_input_head_stride_elements
                                    : spec.head_dimension;
  if (spec.rotary_dimension > spec.head_dimension ||
      spec.rotary_dimension % 2 != 0 || spec.parameter_stride < 3 ||
      spec.position_word >= spec.parameter_stride ||
      query_input_stride < spec.head_dimension ||
      key_input_stride < spec.head_dimension)
    throw std::invalid_argument("invalid compiled RoPE geometry");
  if (spec.activation.input != spec.activation.output ||
      spec.activation.input_element_bytes !=
          spec.activation.output_element_bytes)
    throw std::invalid_argument(
        "compiled RoPE activation storage is not uniform");
  const auto element_bytes = spec.activation.input_element_bytes;
  // Only the selected columns are read. The last head has no required trailing
  // padding, and compact outputs do not inherit the source projection stride.
  const auto input_bytes = [&](std::size_t heads, std::size_t stride) {
    const auto head_rows = checked_multiply(
        spec.rows, heads, "compiled RoPE input head rows overflow");
    const auto elements = checked_add(
        checked_multiply(head_rows - 1, stride,
                         "compiled RoPE strided input extent overflows"),
        spec.head_dimension, "compiled RoPE strided input extent overflows");
    (void)to_u32(elements, "compiled RoPE input exceeds shader index range");
    return checked_multiply(elements, element_bytes,
                            "compiled RoPE input bytes overflow");
  };
  const auto query_input_bytes =
      input_bytes(spec.query_heads, query_input_stride);
  const auto key_input_bytes = input_bytes(spec.kv_heads, key_input_stride);
  const auto query_elements = checked_multiply(
      checked_multiply(spec.rows, spec.query_heads,
                       "compiled RoPE query row overflow"),
      spec.head_dimension, "compiled RoPE query size overflow");
  const auto key_elements =
      checked_multiply(checked_multiply(spec.rows, spec.kv_heads,
                                        "compiled RoPE key row overflow"),
                       spec.head_dimension, "compiled RoPE key size overflow");
  const auto pair_elements =
      checked_multiply(spec.use_inverse_frequencies ? 1 : spec.position_capacity,
                       spec.rotary_dimension / 2,
                       "compiled RoPE table size overflow");
  const auto parameter_elements =
      checked_multiply(spec.rows / spec.rows_per_request, spec.parameter_stride,
                       "compiled RoPE parameter overflow");
  const auto query_bytes = checked_multiply(
      query_elements, element_bytes, "compiled RoPE query byte overflow");
  const auto key_bytes = checked_multiply(key_elements, element_bytes,
                                          "compiled RoPE key byte overflow");
  if (spec.sequence_ends.has_value() != (spec.original_context_length != 0))
    throw std::invalid_argument(
        "compiled RoPE sequence selection is incomplete");
  const auto table_elements = checked_multiply(
      pair_elements, spec.sequence_ends ? std::size_t{2} : std::size_t{1},
      "compiled RoPE selected table extent overflows");
  (void)to_u32_offset(table_elements - 1,
                      "compiled RoPE table exceeds shader index range");
  const auto pair_bytes = checked_multiply(table_elements, sizeof(float),
                                           "compiled RoPE table byte overflow");
  const auto sequence_end_bytes = checked_multiply(
      spec.rows, sizeof(std::uint32_t), "compiled RoPE sequence ends overflow");
  const auto parameter_bytes =
      checked_multiply(parameter_elements, sizeof(std::uint32_t),
                       "compiled RoPE parameter byte overflow");
  auto runtime = common_runtime(spec.query, spec.query_output);
  validate_vulkan_operand_slice(spec.query, runtime->place(), query_input_bytes,
                                element_bytes,
                                "invalid compiled RoPE query input");
  validate_vulkan_operand_slice(spec.key, runtime->place(), key_input_bytes,
                                element_bytes,
                                "invalid compiled RoPE key input");
  validate_slice(spec.cosine, runtime->place(), pair_bytes,
                 "invalid compiled RoPE cosine input");
  validate_slice(spec.sine, runtime->place(), pair_bytes,
                 "invalid compiled RoPE sine input");
  validate_slice(spec.parameters, runtime->place(), parameter_bytes,
                 "invalid compiled RoPE parameter input");
  if (spec.sequence_ends)
    validate_slice(*spec.sequence_ends, runtime->place(), sequence_end_bytes,
                   "invalid compiled RoPE sequence ends");
  validate_vulkan_operand_slice(spec.query_output, runtime->place(),
                                query_bytes, element_bytes,
                                "invalid compiled RoPE query output");
  validate_vulkan_operand_slice(spec.key_output, runtime->place(), key_bytes,
                                element_bytes,
                                "invalid compiled RoPE key output");
  if (spec.key.buffer.runtime() != runtime ||
      spec.cosine.buffer.runtime() != runtime ||
      spec.sine.buffer.runtime() != runtime ||
      spec.parameters.buffer.runtime() != runtime ||
      spec.key_output.buffer.runtime() != runtime ||
      (spec.sequence_ends && spec.sequence_ends->buffer.runtime() != runtime))
    throw std::invalid_argument("compiled RoPE buffers use different runtimes");
  // Exact compact in-place pairs are independent. Compacting a strided input
  // in place could overwrite a different head before that head reads it.
  const auto output_aliases_input =
      [&](const VulkanBufferSlice &output, std::size_t bytes,
          const VulkanBufferSlice &own_input, std::size_t own_bytes) {
        if (overlaps(output, bytes, own_input, own_bytes) &&
            !exact_slice(output, bytes, own_input, own_bytes))
          return true;
        for (const auto &table : {spec.cosine, spec.sine, spec.parameters,
                                  spec.sequence_ends.value_or(spec.parameters)})
          if (overlaps(output, bytes, table, table.size_bytes))
            return true;
        return false;
      };
  if (output_aliases_input(spec.query_output, query_bytes, spec.query,
                           query_input_bytes) ||
      (spec.process_key &&
       (overlaps(spec.query_output, query_bytes, spec.key, key_input_bytes) ||
        overlaps(spec.key_output, key_bytes, spec.query, query_input_bytes) ||
        overlaps(spec.query_output, query_bytes, spec.key_output, key_bytes) ||
        output_aliases_input(spec.key_output, key_bytes, spec.key,
                             key_input_bytes))))
    throw std::invalid_argument("compiled RoPE output aliases an input");
  const std::array operands{
      spec.query,      spec.key,
      spec.parameters, spec.query_output,
      spec.key_output, spec.cosine,
      spec.sine,       spec.sequence_ends.value_or(spec.parameters)};
  if (invocation_arguments) {
    validate_invocation_argument_bank(
        *invocation_arguments, runtime,
        SingleGpuFloat32CompiledRopeSpec::descriptor_count);
    for (const auto &operand : operands)
      if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                   operand, operand.size_bytes))
        throw std::invalid_argument(
            "compiled RoPE argument bank aliases an operand");
  }
  // Query-only shared-KV execution keeps the stable eight-pointer layout so
  // one retained command topology serves both semantic layer kinds. A zero
  // pushed KV-head count makes the shader's Y range omit K entirely; the
  // validated K slices remain inert pointer placeholders.
  const auto dispatched_kv_heads = spec.process_key ? kv_heads : 0;
  const CompiledRopePushConstants push{
      rows,
      query_heads,
      dispatched_kv_heads,
      head_dimension,
      rotary_dimension,
      position_capacity,
      parameter_stride,
      split_half
          ? split_half_pairing_span(spec.head_dimension, spec.rotary_dimension,
                                    spec.split_half_pairing_span, true)
          : 0u,
      0u,
      0u,
      to_u32(query_input_stride,
             "compiled RoPE query stride exceeds shader range"),
      to_u32(key_input_stride, "compiled RoPE key stride exceeds shader range"),
      rows_per_request,
      position_word,
      to_u32_offset(spec.original_context_length,
                    "compiled RoPE original context exceeds shader range"),
      spec.sequence_ends
          ? to_u32(pair_elements, "compiled RoPE long table offset overflows")
          : 0u};
  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("compiled RoPE root requires a fixed frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    if (overlaps(*spec.invocation_root, sizeof(vk::DeviceAddress),
                 *invocation_arguments, invocation_arguments->size_bytes))
      throw std::invalid_argument("compiled RoPE root aliases its frame");
    for (const auto &operand : operands)
      if (overlaps(*spec.invocation_root, sizeof(vk::DeviceAddress),
                   operand, operand.size_bytes))
        throw std::invalid_argument("compiled RoPE root aliases an operand");
  }
  const auto *recorded_root = spec.invocation_root
      ? &*spec.invocation_root : invocation_arguments;
  CompiledRopeFixedPushConstants fixed_push{push, {}};
  if (recorded_root)
    fixed_push.pointers[0] = recorded_root->buffer.device_address() +
                              recorded_root->offset_bytes;
  else
    for (std::size_t port = 0; port < operands.size(); ++port)
      fixed_push.pointers[port] = operands[port].buffer.device_address() +
                                  operands[port].offset_bytes;
  const auto kernel = split_half
                          ? VulkanKernelId::Float32CompiledSplitHalfRope
                          : VulkanKernelId::Float32CompiledInterleavedRope;
  const auto variant = static_cast<VulkanComputePipelineVariant>(
      static_cast<std::uint32_t>(activation_pipeline_variant(spec.activation)) +
      (spec.use_inverse_frequencies ? 0x400 : 0x200));
  const auto &shader_family = split_half ? kDtype4CompiledSplitHalfRopeFixed
                                        : kDtype4CompiledInterleavedRopeFixed;
  std::vector specialization{
      VulkanComputeSpecializationConstant(11, invocation_arguments ? 1u : 0u),
      VulkanComputeSpecializationConstant(12, spec.invocation_root ? 1u : 0u)};
  if (split_half)
    specialization.emplace_back(13, spec.use_inverse_frequencies ? 1u : 0u);
  std::vector<VulkanDeviceBuffer> retained{
      spec.query.buffer, spec.key.buffer, spec.cosine.buffer, spec.sine.buffer,
      spec.parameters.buffer, spec.query_output.buffer, spec.key_output.buffer};
  if (spec.sequence_ends)
    retained.push_back(spec.sequence_ends->buffer);
  if (invocation_arguments)
    retained.push_back(invocation_arguments->buffer);
  auto prepared = make_dispatch(
      runtime, activation_shader(shader_family, spec.activation, true),
      std::move(retained), {}, std::as_bytes(std::span(&fixed_push, 1)), kernel,
      {((head_dimension + 1) / 2 + 63) / 64, query_heads + dispatched_kv_heads, rows},
      spec.correlation, {}, {}, {}, variant, false, false,
      invocation_arguments != nullptr, specialization);
  prepared.impl_->invocation_root = spec.invocation_root;
  if (invocation_arguments) {
    write_invocation_device_addresses(*invocation_arguments, operands);
    prepared.impl_->install_fixed_invocation(*invocation_arguments);

  }
  prepared.impl_->observation = {
      kernel,
      spec.process_key
          ? std::vector<VulkanBufferSlice>{spec.query, spec.key, spec.cosine,
                                           spec.sine, spec.parameters}
          : std::vector<VulkanBufferSlice>{spec.query, spec.cosine, spec.sine,
                                           spec.parameters},
      spec.process_key
          ? std::vector<VulkanBufferSlice>{spec.query_output, spec.key_output}
          : std::vector<VulkanBufferSlice>{spec.query_output},
      0,
      0,
      0,
      spec.rows,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  if (spec.sequence_ends)
    prepared.impl_->observation.inputs.push_back(*spec.sequence_ends);
  return prepared;
}

// Checks whether logical request members occupy one contiguous activation
// range and share the same position rows. That is the exact case where one
// z-dimensional RoPE dispatch can replace otherwise identical commands.
bool can_prepare_single_gpu_float32_rope_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches) {
  if (dispatches.size() < 2)
    return false;
  const auto *first_impl =
      dispatches.front() ? dispatches.front()->impl_.get() : nullptr;
  if (!first_impl || !first_impl->rope_buffers ||
      first_impl->rope_buffers->spec.packed_members != 0)
    return false;
  const auto &first = *first_impl->rope_buffers;
  const auto exact_slice = [](const VulkanBufferSlice &left,
                              const VulkanBufferSlice &right) {
    return left.buffer.storage_identity() == right.buffer.storage_identity() &&
           left.offset_bytes == right.offset_bytes &&
           left.size_bytes == right.size_bytes;
  };
  std::size_t query_offset = first.spec.query.offset_bytes;
  std::size_t query_output_offset = first.spec.query_output.offset_bytes;
  std::size_t key_offset = first.spec.key.offset_bytes;
  std::size_t key_output_offset = first.spec.key_output.offset_bytes;
  for (const auto *dispatch : dispatches) {
    const auto *impl = dispatch ? dispatch->impl_.get() : nullptr;
    if (!impl || !impl->rope_buffers ||
        impl->rope_buffers->spec.packed_members != 0)
      return false;
    const auto &member = *impl->rope_buffers;
    const auto &spec = member.spec;
    if (member.split_half != first.split_half || spec.rows != first.spec.rows ||
        spec.query_heads != first.spec.query_heads ||
        spec.kv_heads != first.spec.kv_heads ||
        spec.head_dimension != first.spec.head_dimension ||
        spec.rotary_dimension != first.spec.rotary_dimension ||
        split_half_pairing_span(spec.head_dimension, spec.rotary_dimension,
                                spec.split_half_pairing_span, member.split_half) !=
            split_half_pairing_span(first.spec.head_dimension,
                                    first.spec.rotary_dimension,
                                    first.spec.split_half_pairing_span,
                                    first.split_half) ||
        spec.position_begin != first.spec.position_begin ||
        spec.process_key != first.spec.process_key ||
        spec.activation != first.spec.activation ||
        !exact_slice(spec.cosine, first.spec.cosine) ||
        !exact_slice(spec.sine, first.spec.sine) ||
        spec.query.buffer.storage_identity() !=
            first.spec.query.buffer.storage_identity() ||
        spec.query.offset_bytes != query_offset ||
        spec.query_output.buffer.storage_identity() !=
            first.spec.query_output.buffer.storage_identity() ||
        spec.query_output.offset_bytes != query_output_offset)
      return false;
    if (spec.process_key &&
        (spec.key.buffer.storage_identity() !=
             first.spec.key.buffer.storage_identity() ||
         spec.key.offset_bytes != key_offset ||
         spec.key_output.buffer.storage_identity() !=
             first.spec.key_output.buffer.storage_identity() ||
         spec.key_output.offset_bytes != key_output_offset))
      return false;
    const auto next_query =
        checked::try_add(query_offset, spec.query.size_bytes);
    const auto next_query_output =
        checked::try_add(query_output_offset, spec.query_output.size_bytes);
    if (!next_query || !next_query_output)
      return false;
    query_offset = next_query.value();
    query_output_offset = next_query_output.value();
    if (spec.process_key) {
      const auto next_key = checked::try_add(key_offset, spec.key.size_bytes);
      const auto next_key_output =
          checked::try_add(key_output_offset, spec.key_output.size_bytes);
      if (!next_key || !next_key_output)
        return false;
      key_offset = next_key.value();
      key_output_offset = next_key_output.value();
    }
  }
  return true;
}

PreparedSingleGpuFloat32Dispatch try_prepare_single_gpu_float32_rope_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches) {
  if (!can_prepare_single_gpu_float32_rope_batch(dispatches))
    return {};
  const auto &first = *dispatches.front()->impl_->rope_buffers;
  auto spec = first.spec;
  spec.rows = checked_multiply(first.spec.rows, dispatches.size(),
                               "RoPE batch row count overflows");
  spec.position_rows = first.spec.rows;
  spec.packed_members = dispatches.size();
  const auto resize = [&](VulkanBufferSlice &slice, std::size_t member_bytes) {
    slice.size_bytes = checked_multiply(member_bytes, dispatches.size(),
                                        "RoPE batch range overflows");
  };
  resize(spec.query, first.spec.query.size_bytes);
  resize(spec.query_output, first.spec.query_output.size_bytes);
  if (spec.process_key) {
    resize(spec.key, first.spec.key.size_bytes);
    resize(spec.key_output, first.spec.key_output.size_bytes);
  }
  auto combined = first.split_half
                      ? prepare_single_gpu_float32_split_half_rope(spec)
                      : prepare_single_gpu_float32_interleaved_rope(spec);
  for (auto *dispatch : dispatches)
    dispatch->cancel_before_submission();
  return combined;
}

// Records one device-only compact-query extraction and rotation. The caller
// retains model-derived cosine/sine rows and all buffers through exact-fence
// settlement; no projected query or candidate KV crosses the CPU bridge.
// Prepare rotary-tail extraction with caller-owned BDA arguments; operand
// buffers and the argument frame stay pinned through the existing dispatch owner.
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_compact_mla_query_rope(
    const SingleGpuCompactMlaQueryRopeSpec &spec) {
  const auto rows = to_u32(spec.rows, "invalid compact MLA RoPE rows");
  const auto heads = to_u32(spec.heads, "invalid compact MLA RoPE heads");
  // Candidate rotary keys contain no nonrotary prefix; zero is a valid
  // device-only extraction width while projected queries retain one.
  const auto nope_width =
      checked::try_narrow<std::uint32_t>(spec.nonrotary_width);
  if (!nope_width)
    throw std::invalid_argument("invalid compact MLA nonrotary width");
  const auto nope = nope_width.value();
  const auto rope =
      to_u32(spec.rotary_width, "invalid compact MLA rotary width");
  if (rope % 2 != 0 ||
      (spec.layout != SingleGpuCompactMlaQueryRopeLayout::Interleaved &&
       spec.layout != SingleGpuCompactMlaQueryRopeLayout::SplitHalf))
    throw std::invalid_argument("invalid compact MLA query RoPE geometry");
  const auto head_width = checked_add(spec.nonrotary_width, spec.rotary_width,
                                      "compact MLA query head width overflows");
  const auto query_count =
      checked_multiply(checked_multiply(spec.rows, spec.heads,
                                        "compact MLA query rows overflow"),
                       head_width, "compact MLA query size overflows");
  const auto output_count =
      checked_multiply(checked_multiply(spec.rows, spec.heads,
                                        "compact MLA rotary rows overflow"),
                       spec.rotary_width, "compact MLA rotary size overflows");
  const auto table_count =
      checked_multiply(spec.rows, spec.rotary_width / 2,
                       "compact MLA RoPE table size overflows");
  if (head_width > std::numeric_limits<std::uint32_t>::max() ||
      query_count > std::numeric_limits<std::uint32_t>::max() ||
      output_count > std::numeric_limits<std::uint32_t>::max() ||
      table_count > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument(
        "compact MLA RoPE indexing exceeds shader representation");
  const auto query_bytes = checked_multiply(query_count, sizeof(float),
                                            "compact MLA query bytes overflow");
  const auto output_bytes = checked_multiply(
      output_count, sizeof(float), "compact MLA output bytes overflow");
  const auto table_bytes = checked_multiply(table_count, sizeof(float),
                                            "compact MLA table bytes overflow");
  auto runtime = common_runtime(spec.query, spec.output);
  validate_slice(spec.query, runtime->place(), query_bytes,
                 "invalid compact MLA query input");
  validate_slice(spec.cosine, runtime->place(), table_bytes,
                 "invalid compact MLA cosine input");
  validate_slice(spec.sine, runtime->place(), table_bytes,
                 "invalid compact MLA sine input");
  validate_slice(spec.output, runtime->place(), output_bytes,
                 "invalid compact MLA rotary output");
  if (spec.cosine.buffer.runtime() != runtime ||
      spec.sine.buffer.runtime() != runtime)
    throw std::invalid_argument("compact MLA RoPE inputs use another device");
  if (overlaps(spec.output, output_bytes, spec.query, query_bytes) ||
      overlaps(spec.output, output_bytes, spec.cosine, table_bytes) ||
      overlaps(spec.output, output_bytes, spec.sine, table_bytes))
    throw std::invalid_argument("compact MLA query RoPE output aliases input");
  validate_invocation_argument_bank(spec.invocation_arguments, runtime, 4);
  const std::array operands{spec.query, spec.cosine, spec.sine, spec.output};
  for (const auto &operand : operands)
    if (overlaps(spec.invocation_arguments, spec.invocation_arguments.size_bytes,
                 operand, operand.size_bytes))
      throw std::invalid_argument("compact MLA RoPE argument bank aliases operand");
  if (spec.invocation_root) {
    const auto &root = *spec.invocation_root;
    validate_invocation_argument_root(root, runtime);
    if (overlaps(root, sizeof(vk::DeviceAddress), spec.invocation_arguments,
                 spec.invocation_arguments.size_bytes))
      throw std::invalid_argument("compact MLA RoPE root aliases its frame");
    for (const auto &operand : operands)
      if (overlaps(root, sizeof(vk::DeviceAddress), operand, operand.size_bytes))
        throw std::invalid_argument("compact MLA RoPE root aliases an operand");
  }
  const auto &root = spec.invocation_root ? *spec.invocation_root
                                          : spec.invocation_arguments;
  write_invocation_device_addresses(spec.invocation_arguments, operands);
  const CompactMlaQueryRopePushConstants push{
      rows, heads, nope, rope,
      root.buffer.device_address() + root.offset_bytes,
      spec.layout == SingleGpuCompactMlaQueryRopeLayout::SplitHalf ? 1u : 0u};
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_begin = spec.position_begin;
  correlation.logical_range_end = checked_add(
      spec.position_begin, spec.rows, "compact MLA RoPE position overflows");
  const std::array specialization{
      VulkanComputeSpecializationConstant{12, spec.invocation_root ? 1u : 0u}};
  auto prepared = make_dispatch(
      runtime, kCompactMlaQueryRopeFp32Spv,
      {spec.query.buffer, spec.cosine.buffer, spec.sine.buffer,
       spec.output.buffer, spec.invocation_arguments.buffer},
      {}, std::as_bytes(std::span(&push, 1)),
      VulkanKernelId::CompactMlaQueryRopeFloat32,
      {static_cast<std::uint32_t>((rope / 2 + 63) / 64), heads, rows},
      correlation, {}, {}, {}, VulkanComputePipelineVariant::Canonical,
      false, false, true, specialization);
  prepared.impl_->invocation_root = spec.invocation_root;
  prepared.impl_->install_fixed_invocation(spec.invocation_arguments);

  prepared.impl_->observation = {
      VulkanKernelId::CompactMlaQueryRopeFloat32,
      {spec.query, spec.cosine, spec.sine},
      {spec.output},
      0,
      0,
      0,
      0,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_token_embedding_gather(
    const SingleGpuFloat32TokenEmbeddingGatherSpec &spec,
    const VulkanBufferSlice *invocation_arguments) {
  const auto rows = to_u32(spec.rows, "invalid M19.4 embedding rows");
  const auto vocabulary =
      to_u32(spec.vocabulary_size, "invalid M19.4 embedding vocabulary");
  const auto width = to_u32(spec.hidden_width, "invalid M19.4 embedding width");
  if (!rows || !vocabulary || !width)
    throw std::invalid_argument("invalid M19.4 embedding geometry");
  const auto output_group_width =
      spec.output_group_width ? spec.output_group_width : spec.hidden_width;
  if (!output_group_width || spec.hidden_width % output_group_width != 0 ||
      !std::isfinite(spec.output_scale) || spec.output_scale <= 0.0f)
    throw std::invalid_argument("invalid M19.4 embedding output policy");
  const auto embedding_row_stride =
      spec.embedding_row_stride ? spec.embedding_row_stride : spec.hidden_width;
  if (embedding_row_stride < spec.hidden_width ||
      spec.embedding_column_offset > embedding_row_stride - spec.hidden_width)
    throw std::invalid_argument("invalid M19.4 embedding slice geometry");
  if ((spec.device_selected_tokens ? !spec.authenticated_token_ids.empty()
                                  : spec.authenticated_token_ids.size() != spec.rows) ||
      std::any_of(spec.authenticated_token_ids.begin(),
                  spec.authenticated_token_ids.end(),
                  [&](std::uint32_t token) { return token >= vocabulary; }))
    throw std::invalid_argument("invalid M19.4 embedding token authority");
  const auto token_bytes = checked_multiply(spec.rows, sizeof(std::uint32_t),
                                            "M19.4 token byte overflow");
  const auto embedding_elements = checked_add(
      checked_multiply(spec.vocabulary_size - 1, embedding_row_stride,
                       "M19.4 embedding element overflow"),
      checked_add(spec.embedding_column_offset, spec.hidden_width,
                  "M19.4 embedding element overflow"),
      "M19.4 embedding element overflow");
  const bool bf16 =
      spec.embedding_format == PhysicalGemmWeightFormat::RetainedBf16;
  if (!bf16 && spec.embedding_format != PhysicalGemmWeightFormat::Float32)
    throw std::invalid_argument("unsupported embedding weight format");
  const auto embedding_bytes = checked_multiply(
      embedding_elements, bf16 ? std::size_t{2} : sizeof(float),
      "M19.4 embedding byte overflow");
  const auto output_bytes =
      checked_multiply(checked_multiply(spec.rows, spec.hidden_width,
                                        "M19.4 embedding output overflow"),
                       spec.activation.output_element_bytes,
                       "M19.4 embedding output byte overflow");
  auto runtime = common_runtime(spec.token_ids, spec.output);
  validate_slice(spec.token_ids, runtime->place(), token_bytes,
                 "invalid M19.4 token buffer");
  if (embedding_bytes > spec.embedding.size_bytes)
    throw std::invalid_argument("invalid M19.4 embedding buffer");
  auto embedding_slice = spec.embedding;
  embedding_slice.size_bytes = embedding_bytes;
  if (bf16) {
    if (!embedding_slice.buffer.is_valid() ||
        embedding_slice.place != runtime->place() ||
        embedding_slice.buffer.place() != runtime->place() ||
        !(embedding_slice.buffer.usage() &
          vk::BufferUsageFlagBits::eStorageBuffer) ||
        embedding_slice.offset_bytes % 2 != 0 ||
        embedding_slice.offset_bytes > embedding_slice.buffer.size() ||
        embedding_bytes >
            embedding_slice.buffer.size() - embedding_slice.offset_bytes)
      throw std::invalid_argument("invalid M19.4 BF16 embedding buffer");
  } else {
    validate_slice(embedding_slice, runtime->place(), embedding_bytes,
                   "invalid M19.4 embedding buffer");
  }
  validate_vulkan_operand_slice(spec.output, runtime->place(), output_bytes,
                                spec.activation.output_element_bytes,
                                "invalid M19.4 embedding output");
  if (spec.embedding.buffer.runtime() != runtime ||
      overlaps(spec.output, output_bytes, spec.token_ids, token_bytes) ||
      overlaps(spec.output, output_bytes, embedding_slice, embedding_bytes))
    throw std::invalid_argument("invalid M19.4 embedding ownership or alias");
  const auto token_binding =
      descriptor_binding(spec.token_ids, token_bytes, *runtime);
  const auto embedding_binding =
      bf16 ? bf16_descriptor_binding(embedding_slice, embedding_bytes, *runtime)
           : descriptor_binding(embedding_slice, embedding_bytes, *runtime);
  const auto output_binding = vulkan_operand_descriptor_binding(
      spec.output, output_bytes, spec.activation.output_element_bytes,
      *runtime);
  TokenEmbeddingGatherPushConstants push{
      rows,
      vocabulary,
      width,
      token_binding.element_offset(),
      embedding_binding.element_offset(),
      output_binding.element_offset(),
      to_u32(embedding_row_stride, "M19.4 embedding stride overflow"),
      to_u32_offset(spec.embedding_column_offset,
                    "M19.4 embedding column overflow"),
      to_u32(output_group_width, "M19.4 embedding group width overflow"),
      spec.output_scale};
  const std::array infos{token_binding.info(), embedding_binding.info(),
                         output_binding.info()};
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.hidden_width;
  const auto count = checked_multiply(spec.rows, spec.hidden_width,
                                      "M19.4 embedding dispatch overflow");
  const auto kernel = bf16 ? VulkanKernelId::Bf16TokenEmbeddingGather
                           : VulkanKernelId::Float32TokenEmbeddingGather;
  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("embedding root requires an invocation frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    if (overlaps(*spec.invocation_root, sizeof(vk::DeviceAddress),
                 *invocation_arguments, invocation_arguments->size_bytes))
      throw std::invalid_argument("embedding root aliases its frame");
    for (const auto &operand : {spec.token_ids, embedding_slice, spec.output})
      if (overlaps(*spec.invocation_root, sizeof(vk::DeviceAddress),
                   operand, operand.size_bytes))
        throw std::invalid_argument("embedding root aliases an operand");
  }
  const auto *recorded_root = spec.invocation_root
      ? &*spec.invocation_root : invocation_arguments;
  {
    auto fixed_base = push;
    if (invocation_arguments)
      fixed_base.output_scale = 0.0f;
    fixed_base.token_offset = fixed_base.embedding_offset =
        fixed_base.output_offset = 0;
    const auto embedding_address = embedding_slice.buffer.device_address() +
                                   embedding_slice.offset_bytes;
    if (invocation_arguments) {
      validate_invocation_argument_bank(*invocation_arguments, runtime, 4);
      if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                   spec.token_ids, token_bytes) ||
          overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                   embedding_slice, embedding_bytes) ||
          overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                   spec.output, output_bytes))
        throw std::invalid_argument(
            "token embedding argument bank aliases an operand");
    }
    const TokenEmbeddingFixedPushConstants fixed_push{
        fixed_base, invocation_arguments ? vk::DeviceAddress{0} : embedding_address,
        invocation_arguments
            ? recorded_root->buffer.device_address() +
                  recorded_root->offset_bytes
            : vk::DeviceAddress{0}};
    const TokenEmbeddingFixedDirectPushConstants direct_push{
        fixed_push,
        invocation_arguments ? vk::DeviceAddress{0}
                             : spec.token_ids.buffer.device_address() +
                                   spec.token_ids.offset_bytes,
        invocation_arguments ? vk::DeviceAddress{0}
                             : spec.output.buffer.device_address() +
                                   spec.output.offset_bytes};
    const bool correctness =
        spec.activation.computation_mode == ComputationMode::Correctness;
    const auto output_storage = spec.activation.output;
    const auto fixed_shader = [&]() -> std::span<const std::uint32_t> {
      if (output_storage != VulkanActivationStorageImplementation::Float32) {
        const bool f16 = output_storage ==
                         VulkanActivationStorageImplementation::Float16Storage;
        if (bf16)
          return invocation_arguments
                     ? (f16 ? std::span<const std::uint32_t>(
                                  kTokenEmbeddingBf16FixedBankF16Spv)
                            : std::span<const std::uint32_t>(
                                  kTokenEmbeddingBf16FixedBankBf16Spv))
                     : (f16 ? std::span<const std::uint32_t>(
                                  kTokenEmbeddingBf16FixedDirectF16Spv)
                            : std::span<const std::uint32_t>(
                                  kTokenEmbeddingBf16FixedDirectBf16Spv));
        return invocation_arguments
                   ? (f16 ? std::span<const std::uint32_t>(
                                kTokenEmbeddingFp32FixedBankF16Spv)
                          : std::span<const std::uint32_t>(
                                kTokenEmbeddingFp32FixedBankBf16Spv))
                   : (f16 ? std::span<const std::uint32_t>(
                                kTokenEmbeddingFp32FixedDirectF16Spv)
                          : std::span<const std::uint32_t>(
                                kTokenEmbeddingFp32FixedDirectBf16Spv));
      }
      if (bf16)
        return invocation_arguments
                   ? (correctness
                          ? std::span<const std::uint32_t>(
                                kTokenEmbeddingBf16FixedBankCorrectnessFp32Spv)
                          : std::span<const std::uint32_t>(
                                kTokenEmbeddingBf16FixedBankFp32Spv))
                   : (correctness
                          ? std::span<const std::uint32_t>(
                                kTokenEmbeddingBf16FixedDirectCorrectnessFp32Spv)
                          : std::span<const std::uint32_t>(
                                kTokenEmbeddingBf16FixedDirectFp32Spv));
      return invocation_arguments
                 ? (correctness
                        ? std::span<const std::uint32_t>(
                              kTokenEmbeddingFp32FixedBankCorrectnessFp32Spv)
                        : std::span<const std::uint32_t>(
                              kTokenEmbeddingFp32FixedBankFp32Spv))
                 : (correctness
                        ? std::span<const std::uint32_t>(
                              kTokenEmbeddingFp32FixedDirectCorrectnessFp32Spv)
                        : std::span<const std::uint32_t>(
                              kTokenEmbeddingFp32FixedDirectFp32Spv));
    }();
    const auto variant = static_cast<VulkanComputePipelineVariant>(
        static_cast<std::uint32_t>(
            activation_pipeline_variant(spec.activation)) +
        (invocation_arguments ? 0x200 : 0x300));
    const std::array specialization{
        VulkanComputeSpecializationConstant(12, spec.invocation_root ? 1u : 0u)};
    std::vector<VulkanDeviceBuffer> retained{
        spec.token_ids.buffer, embedding_slice.buffer, spec.output.buffer};
    if (invocation_arguments)
      retained.push_back(invocation_arguments->buffer);
    auto prepared = make_dispatch(
        runtime, fixed_shader, std::move(retained), infos,
        invocation_arguments
            ? std::as_bytes(std::span(&fixed_push, 1))
            : std::as_bytes(std::span(&direct_push, 1)),
        kernel,
        {to_u32((count + 255) / 256, "M19.4 embedding workgroup overflow"),
         1, 1},
        correlation, {}, {}, {}, variant, false, false,
        invocation_arguments != nullptr, specialization);
    prepared.impl_->invocation_root = spec.invocation_root;
    if (invocation_arguments) {
      const std::array operands{spec.token_ids, spec.output, embedding_slice};
      write_invocation_device_addresses(*invocation_arguments, operands);
      publish_float_scalar(*invocation_arguments, operands.size(), spec.output_scale);
      prepared.impl_->install_fixed_invocation(*invocation_arguments);

    }
    prepared.impl_->observation = {
        kernel, {spec.token_ids, embedding_slice}, {spec.output}, 0, 0, 0, 0,
        prepared.record().timestamp_query_slot.has_value(), true};
    return prepared;
  }
}

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_expert_routes(
    const SingleGpuFloat32ExpertRouteSelectSpec &spec,
    const VulkanBufferSlice *invocation_arguments) {
  const bool precomputed =
      spec.logit_source == SingleGpuFloat32RouterLogitSource::PreparedLogits;
  if (!precomputed &&
      spec.logit_source != SingleGpuFloat32RouterLogitSource::ProjectInput)
    throw std::invalid_argument("invalid router logit source");
  if (!spec.rows || !spec.hidden_width || !spec.expert_count ||
      !spec.active_expert_count || spec.active_expert_count > spec.expert_count)
    throw std::invalid_argument("invalid A4.2 route selection geometry");
  if (!std::isfinite(spec.router_normalization_epsilon) ||
      spec.router_normalization_epsilon < 0.0f ||
      !std::isfinite(spec.router_input_multiplier) ||
      !std::isfinite(spec.routed_scaling_factor) ||
      spec.routed_scaling_factor <= 0.0f)
    throw std::invalid_argument("invalid A4.2 router transform");
  const auto input_elements = checked_multiply(spec.rows, spec.hidden_width,
                                               "A4.2 router input overflows");
  const auto router_elements = checked_multiply(
      spec.expert_count, spec.hidden_width, "A4.2 router weight overflows");
  const auto selected_elements = checked_multiply(
      spec.rows, spec.active_expert_count, "A4.2 route count overflows");
  const auto logit_elements = checked_multiply(
      spec.rows, spec.expert_count, "A4.2 router logit scratch overflows");
  if (spec.activation.output !=
          VulkanActivationStorageImplementation::Float32 ||
      spec.activation.output_element_bytes != sizeof(float))
    throw std::invalid_argument("route selection outputs must remain Float32");
  const auto input_bytes =
      checked_multiply(input_elements, spec.activation.input_element_bytes,
                       "A4.2 router input bytes overflow");
  const auto router_bytes = checked_multiply(router_elements, sizeof(float),
                                             "A4.2 router bytes overflow");
  const auto router_scale_bytes = checked_multiply(
      spec.hidden_width, sizeof(float), "A4.2 router scale bytes overflow");
  const auto expert_scale_bytes = checked_multiply(
      spec.expert_count, sizeof(float), "A4.2 expert scale bytes overflow");
  const auto route_bytes = checked_multiply(
      selected_elements, sizeof(std::uint32_t), "A4.2 route bytes overflow");
  const auto logit_bytes = checked_multiply(logit_elements, sizeof(float),
                                            "A4.2 router logit bytes overflow");
  auto runtime = common_runtime(spec.router_input, spec.selected_weights);
  validate_vulkan_operand_slice(
      spec.router_input, runtime->place(), input_bytes,
      spec.activation.input_element_bytes, "invalid A4.2 router input");
  validate_slice(spec.router, runtime->place(), router_bytes,
                 "invalid A4.2 router weight");
  validate_slice(spec.router_scale, runtime->place(), router_scale_bytes,
                 "invalid A4.2 router scale");
  validate_slice(spec.expert_scale, runtime->place(), expert_scale_bytes,
                 "invalid A4.2 expert scale");
  validate_slice(spec.router_bias, runtime->place(), expert_scale_bytes,
                 "invalid A4.2 router bias");
  validate_slice(spec.selected_experts, runtime->place(), route_bytes,
                 "invalid A4.2 selected expert output");
  validate_slice(spec.selected_weights, runtime->place(), route_bytes,
                 "invalid A4.2 selected weight output");
  validate_slice(spec.router_logits, runtime->place(), logit_bytes,
                 "invalid A4.2 router logit scratch");
  if (spec.router.buffer.runtime() != runtime ||
      spec.router_scale.buffer.runtime() != runtime ||
      spec.expert_scale.buffer.runtime() != runtime ||
      spec.router_bias.buffer.runtime() != runtime ||
      spec.selected_experts.buffer.runtime() != runtime ||
      spec.router_logits.buffer.runtime() != runtime ||
      overlaps(spec.selected_experts, route_bytes, spec.selected_weights,
               route_bytes) ||
      overlaps(spec.selected_experts, route_bytes, spec.router_input,
               input_bytes) ||
      overlaps(spec.selected_weights, route_bytes, spec.router_input,
               input_bytes) ||
      overlaps(spec.selected_experts, route_bytes, spec.router, router_bytes) ||
      overlaps(spec.selected_weights, route_bytes, spec.router, router_bytes) ||
      overlaps(spec.router_logits, logit_bytes, spec.router_input,
               input_bytes) ||
      overlaps(spec.router_logits, logit_bytes, spec.router, router_bytes) ||
      overlaps(spec.router_logits, logit_bytes, spec.selected_experts,
               route_bytes) ||
      overlaps(spec.router_logits, logit_bytes, spec.selected_weights,
               route_bytes))
    throw std::invalid_argument("invalid A4.2 route ownership or alias");

  const std::array physical_operands{
      spec.router_input, spec.router, spec.router_scale, spec.expert_scale,
      spec.router_bias, spec.selected_experts, spec.selected_weights,
      spec.router_logits};
  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("route root requires a fixed invocation frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    if (overlaps(*spec.invocation_root, sizeof(vk::DeviceAddress),
                 *invocation_arguments, invocation_arguments->size_bytes))
      throw std::invalid_argument("route root aliases its frame");
    for (const auto &operand : physical_operands)
      if (overlaps(*spec.invocation_root, sizeof(vk::DeviceAddress),
                   operand, operand.size_bytes))
        throw std::invalid_argument("route root aliases an operand");
  }
  static_assert(physical_operands.size() ==
                VulkanInvocationFrameLayout::routed_select_operands);
  std::array<VulkanBufferInvocationAddress,
             VulkanInvocationFrameLayout::routed_select_operands> fixed_addresses{
      {{0, 0}, {0, 0}, {0, 0}, {0, 0},
       {0, 0}, {0, 0}, {0, 0}, {0, 0}}};
  for (std::size_t index = 0; index < physical_operands.size(); ++index) {
    const auto &operand = physical_operands[index];
    const auto address = operand.buffer.device_address() + operand.offset_bytes;
    fixed_addresses[index] = {static_cast<std::uint32_t>(address),
                              static_cast<std::uint32_t>(address >> 32)};
  }
  if (invocation_arguments) {
    validate_invocation_argument_bank(*invocation_arguments, runtime,
                                      physical_operands.size() + 2);
    for (const auto &operand : physical_operands)
      if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                   operand, operand.size_bytes))
        throw std::invalid_argument("route argument bank aliases an operand");
    write_invocation_device_addresses(*invocation_arguments, physical_operands);
    const std::array router_parameters{
        std::bit_cast<std::uint32_t>(spec.router_normalization_epsilon),
        std::bit_cast<std::uint32_t>(spec.router_input_multiplier),
        std::bit_cast<std::uint32_t>(spec.routed_scaling_factor)};
    write_invocation_scalar_words(*invocation_arguments, physical_operands.size(),
                                  router_parameters);
    const auto &root = spec.invocation_root ? *spec.invocation_root
                                            : *invocation_arguments;
    const auto address = root.buffer.device_address() + root.offset_bytes;
    fixed_addresses.fill({0, 0});
    fixed_addresses[0] = {static_cast<std::uint32_t>(address),
                          static_cast<std::uint32_t>(address >> 32)};
  }
  const ExpertRouteSelectFixedPushConstants fixed_push{
      to_u32(spec.rows, "A4.2 route rows overflow"),
      to_u32(spec.hidden_width, "A4.2 route hidden width overflow"),
      to_u32(spec.expert_count, "A4.2 expert count overflow"),
      to_u32(spec.active_expert_count, "A4.2 active expert count overflow"),
      spec.normalize_selected ? 1u : 0u,
      spec.normalize_router_input ? 1u : 0u,
      spec.apply_router_scale ? 1u : 0u,
      spec.apply_expert_scale ? 1u : 0u,
      spec.apply_bias ? 1u : 0u,
      invocation_arguments ? 0.0f : spec.router_normalization_epsilon,
      invocation_arguments ? 0.0f : spec.router_input_multiplier,
      precomputed ? 1u : 0u,
      invocation_arguments ? 0.0f : spec.routed_scaling_factor,
      0,
      fixed_addresses};
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.active_expert_count;
  auto retained = std::vector<VulkanDeviceBuffer>{
                spec.router_input.buffer,     spec.router.buffer,
                spec.router_scale.buffer,     spec.expert_scale.buffer,
                spec.router_bias.buffer,      spec.selected_experts.buffer,
                spec.selected_weights.buffer, spec.router_logits.buffer};
  if (invocation_arguments)
    retained.push_back(invocation_arguments->buffer);
  const auto variant = static_cast<VulkanComputePipelineVariant>(
      static_cast<std::uint32_t>(activation_pipeline_variant(spec.activation)) +
      (invocation_arguments ? 0x200 : 0x300));
  const std::array specialization{VulkanComputeSpecializationConstant{
      12, spec.invocation_root ? 1u : 0u}};
  auto prepared = make_dispatch(
      runtime,
      activation_shader(invocation_arguments ? kDtype4RouteSelectFixedBank
                                             : kDtype4RouteSelectFixedDirect,
                        spec.activation, false),
      std::move(retained), {},
      std::as_bytes(std::span(&fixed_push, 1)),
      VulkanKernelId::Float32ExpertRouteSelect,
      {to_u32(spec.rows, "A4.2 route workgroup count overflow"), 1, 1},
      correlation, {}, {}, {}, variant, false, false,
      invocation_arguments != nullptr, specialization);
  prepared.impl_->invocation_root = spec.invocation_root;
  if (invocation_arguments)
    prepared.impl_->install_fixed_invocation(*invocation_arguments);
  auto &observation = prepared.impl_->observation;
  observation = {
      VulkanKernelId::Float32ExpertRouteSelect,
      {},
      {spec.selected_experts, spec.selected_weights, spec.router_logits},
      0, 0,
      0,
      0,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  if (precomputed) {
    observation.inputs.push_back(spec.router_logits);
    prepared.impl_->observation.outputs.pop_back();
  } else {
    observation.inputs.push_back(spec.router_input);
    observation.inputs.push_back(spec.router);
    if (spec.apply_router_scale)
      observation.inputs.push_back(spec.router_scale);
    if (spec.apply_bias)
      observation.inputs.push_back(spec.router_bias);
  }
  if (spec.apply_expert_scale)
    observation.inputs.push_back(spec.expert_scale);
  return prepared;
}

// Builds stable expert-major activation ranges from the selector's row-major
// identities. Device counts deliberately remain outputs: the later packed
// GEMM must consume them without turning this preparation into a host planner.
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_expert_route_compaction(
    const SingleGpuFloat32ExpertRouteCompactSpec &spec) {
  if (!spec.rows || !spec.hidden_width || !spec.expert_count ||
      !spec.active_expert_count || spec.active_expert_count > spec.expert_count)
    throw std::invalid_argument("invalid expert route compaction geometry");
  if (spec.activation.input != spec.activation.output)
    throw std::invalid_argument("expert route compaction storage must match");

  const auto input_elements = checked_multiply(
      spec.rows, spec.hidden_width, "expert route input extent overflows");
  const auto choices = checked_multiply(spec.rows, spec.active_expert_count,
                                        "expert route choice count overflows");
  const auto compact_rows = checked_multiply(
      spec.expert_count, choices, "expert route compact rows overflow");
  const auto compact_elements =
      checked_multiply(compact_rows, spec.hidden_width,
                       "expert route compact input extent overflows");
  const auto input_bytes =
      checked_multiply(input_elements, spec.activation.input_element_bytes,
                       "expert route input bytes overflow");
  const auto selected_bytes = checked_multiply(
      choices, sizeof(std::uint32_t), "expert route identity bytes overflow");
  const auto compact_bytes =
      checked_multiply(compact_elements, spec.activation.output_element_bytes,
                       "expert route compact input bytes overflow");
  const auto compact_choice_bytes =
      checked_multiply(compact_rows, sizeof(std::uint32_t),
                       "expert route compact choice bytes overflow");
  const auto count_bytes =
      checked_multiply(spec.expert_count, sizeof(std::uint32_t),
                       "expert route count bytes overflow");

  auto runtime = common_runtime(spec.input, spec.compact_input);
  validate_vulkan_operand_slice(spec.input, runtime->place(), input_bytes,
                                spec.activation.input_element_bytes,
                                "invalid expert route compaction input");
  validate_slice(spec.selected_experts, runtime->place(), selected_bytes,
                 "invalid expert route identities");
  validate_vulkan_operand_slice(spec.compact_input, runtime->place(),
                                compact_bytes,
                                spec.activation.output_element_bytes,
                                "invalid expert route compact input output");
  validate_slice(spec.compact_choice_rows, runtime->place(),
                 compact_choice_bytes,
                 "invalid expert route compact choice output");
  validate_slice(spec.expert_row_counts, runtime->place(), count_bytes,
                 "invalid expert route count output");
  if (spec.selected_experts.buffer.runtime() != runtime ||
      spec.compact_choice_rows.buffer.runtime() != runtime ||
      spec.expert_row_counts.buffer.runtime() != runtime ||
      overlaps(spec.compact_input, compact_bytes, spec.input, input_bytes) ||
      overlaps(spec.compact_input, compact_bytes, spec.selected_experts,
               selected_bytes) ||
      overlaps(spec.compact_input, compact_bytes, spec.compact_choice_rows,
               compact_choice_bytes) ||
      overlaps(spec.compact_input, compact_bytes, spec.expert_row_counts,
               count_bytes) ||
      overlaps(spec.compact_choice_rows, compact_choice_bytes, spec.input,
               input_bytes) ||
      overlaps(spec.compact_choice_rows, compact_choice_bytes,
               spec.selected_experts, selected_bytes) ||
      overlaps(spec.compact_choice_rows, compact_choice_bytes,
               spec.expert_row_counts, count_bytes) ||
      overlaps(spec.expert_row_counts, count_bytes, spec.input, input_bytes) ||
      overlaps(spec.expert_row_counts, count_bytes, spec.selected_experts,
               selected_bytes))
    throw std::invalid_argument(
        "invalid expert route compaction ownership or alias");

  const ExpertRouteCompactPushConstants push{
      to_u32(spec.rows, "expert route compact rows overflow"),
      to_u32(spec.hidden_width, "expert route compact hidden width overflow"),
      to_u32(spec.expert_count, "expert route compact expert count overflow"),
      to_u32(spec.active_expert_count,
             "expert route compact active expert count overflow"),
      0, 0, 0, 0, 0,
      {spec.input.buffer.device_address() + spec.input.offset_bytes,
       spec.selected_experts.buffer.device_address() + spec.selected_experts.offset_bytes,
       spec.compact_input.buffer.device_address() + spec.compact_input.offset_bytes,
       spec.compact_choice_rows.buffer.device_address() + spec.compact_choice_rows.offset_bytes,
       spec.expert_row_counts.buffer.device_address() + spec.expert_row_counts.offset_bytes}};
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.expert_count;
  auto prepared = make_dispatch(
      runtime,
      activation_shader(kDtype4ExpertRouteCompact, spec.activation, true),
      {spec.input.buffer, spec.selected_experts.buffer,
       spec.compact_input.buffer, spec.compact_choice_rows.buffer,
       spec.expert_row_counts.buffer},
      {}, std::as_bytes(std::span(&push, 1)),
      VulkanKernelId::Float32ExpertRouteCompact,
      {to_u32(spec.expert_count,
              "expert route compact workgroup count overflow"),
       1, 1},
      correlation, {}, {}, {}, activation_pipeline_variant(spec.activation),
      false, false, false);
  prepared.impl_->observation = {
      VulkanKernelId::Float32ExpertRouteCompact,
      {spec.input, spec.selected_experts},
      {spec.compact_input, spec.compact_choice_rows, spec.expert_row_counts},
      0,
      0,
      0,
      0,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

// Restores a compact expert prefix to its stable logical-choice slots. The
// count and row map are immutable outputs of the covering compaction command;
// this operation neither chooses experts nor applies route weights.
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_expert_route_scatter(
    const SingleGpuFloat32ExpertRouteScatterSpec &spec) {
  if (!spec.row_capacity || !spec.hidden_width ||
      spec.activation.input != spec.activation.output)
    throw std::invalid_argument("invalid expert route scatter geometry");
  const auto elements =
      checked_multiply(spec.row_capacity, spec.hidden_width,
                       "expert route scatter element count overflows");
  const auto activation_bytes =
      checked_multiply(elements, spec.activation.input_element_bytes,
                       "expert route scatter activation bytes overflow");
  const auto choice_bytes =
      checked_multiply(spec.row_capacity, sizeof(std::uint32_t),
                       "expert route scatter choice bytes overflow");
  const auto count_bytes = spec.expert_row_counts.size_bytes;
  if (!count_bytes || count_bytes % sizeof(std::uint32_t) != 0 ||
      spec.count_index >= count_bytes / sizeof(std::uint32_t))
    throw std::invalid_argument("invalid expert route scatter counts");

  auto runtime = common_runtime(spec.compact_output, spec.contributions);
  validate_vulkan_operand_slice(spec.compact_output, runtime->place(),
                                activation_bytes,
                                spec.activation.input_element_bytes,
                                "invalid expert route scatter input");
  validate_slice(spec.compact_choice_rows, runtime->place(), choice_bytes,
                 "invalid expert route scatter choices");
  validate_slice(spec.expert_row_counts, runtime->place(), count_bytes,
                 "invalid expert route scatter counts");
  validate_vulkan_operand_slice(spec.contributions, runtime->place(),
                                activation_bytes,
                                spec.activation.output_element_bytes,
                                "invalid expert route scatter output");
  if (spec.compact_choice_rows.buffer.runtime() != runtime ||
      spec.expert_row_counts.buffer.runtime() != runtime ||
      overlaps(spec.contributions, activation_bytes, spec.compact_output,
               activation_bytes) ||
      overlaps(spec.contributions, activation_bytes, spec.compact_choice_rows,
               choice_bytes) ||
      overlaps(spec.contributions, activation_bytes, spec.expert_row_counts,
               count_bytes))
    throw std::invalid_argument(
        "invalid expert route scatter ownership or alias");

  const ExpertRouteScatterPushConstants push{
      to_u32(spec.row_capacity, "expert route scatter capacity overflow"),
      to_u32(spec.hidden_width, "expert route scatter width overflow"),
      0, 0, to_u32_offset(spec.count_index,
                         "expert route scatter count offset exceeds shader"), 0,
      {spec.compact_output.buffer.device_address() + spec.compact_output.offset_bytes,
       spec.compact_choice_rows.buffer.device_address() + spec.compact_choice_rows.offset_bytes,
       spec.expert_row_counts.buffer.device_address() + spec.expert_row_counts.offset_bytes,
       spec.contributions.buffer.device_address() + spec.contributions.offset_bytes}};
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.row_capacity;
  correlation.logical_range_end = spec.hidden_width;
  auto prepared = make_dispatch(
      runtime,
      activation_shader(kDtype4ExpertRouteScatter, spec.activation, true),
      {spec.compact_output.buffer, spec.compact_choice_rows.buffer,
       spec.expert_row_counts.buffer, spec.contributions.buffer},
      {}, std::as_bytes(std::span(&push, 1)),
      VulkanKernelId::Float32ExpertRouteScatter,
      {to_u32(checked_add(elements / 128,
                          static_cast<std::size_t>(elements % 128 != 0),
                          "expert route scatter workgroups overflow"),
              "expert route scatter workgroup count overflow"),
       1, 1},
      correlation, {}, {}, {}, activation_pipeline_variant(spec.activation),
      false, false, false);
  prepared.impl_->observation = {
      VulkanKernelId::Float32ExpertRouteScatter,
      {spec.compact_output, spec.compact_choice_rows, spec.expert_row_counts},
      {spec.contributions},
      0,
      0,
      0,
      0,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

// Prepares the sole device-resident ordered merge used after packed routed
// expert projections. Route policy remains with the architecture owner; this
// operation consumes only its resolved selected-slot layout and weights.
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_expert_contribution_merge(
    const SingleGpuFloat32ExpertContributionMergeSpec &spec,
    const VulkanBufferSlice *invocation_arguments) {
  if (spec.activation.output != VulkanActivationStorageImplementation::Float32)
    throw std::invalid_argument("expert merge requires Float32 output");
  if (!spec.rows || !spec.hidden_width || !spec.active_expert_count)
    throw std::invalid_argument("invalid expert contribution merge geometry");
  const auto choices =
      checked_multiply(spec.rows, spec.active_expert_count,
                       "expert contribution merge choice count overflows");
  const auto contribution_elements =
      checked_multiply(choices, spec.hidden_width,
                       "expert contribution merge input extent overflows");
  const auto output_elements =
      checked_multiply(spec.rows, spec.hidden_width,
                       "expert contribution merge output extent overflows");
  const auto contribution_bytes = checked_multiply(
      contribution_elements, spec.activation.input_element_bytes,
      "expert contribution merge input bytes overflow");
  const auto weight_bytes =
      checked_multiply(choices, sizeof(float),
                       "expert contribution merge weight bytes overflow");
  const auto output_bytes =
      checked_multiply(output_elements, spec.activation.output_element_bytes,
                       "expert contribution merge output bytes overflow");
  auto runtime = common_runtime(spec.contributions, spec.output);
  validate_vulkan_operand_slice(spec.contributions, runtime->place(),
                                contribution_bytes,
                                spec.activation.input_element_bytes,
                                "invalid expert contribution merge input");
  validate_slice(spec.selected_weights, runtime->place(), weight_bytes,
                 "invalid expert contribution merge weights");
  validate_vulkan_operand_slice(spec.output, runtime->place(), output_bytes,
                                spec.activation.output_element_bytes,
                                "invalid expert contribution merge output");
  if (spec.selected_weights.buffer.runtime() != runtime ||
      overlaps(spec.output, output_bytes, spec.contributions,
               contribution_bytes) ||
      overlaps(spec.output, output_bytes, spec.selected_weights, weight_bytes))
    throw std::invalid_argument(
        "invalid expert contribution merge ownership or alias");

  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("merge root requires a fixed invocation frame");
    const auto &root = *spec.invocation_root;
    validate_invocation_argument_root(root, runtime);
    if (overlaps(root, sizeof(vk::DeviceAddress), *invocation_arguments,
                 invocation_arguments->size_bytes))
      throw std::invalid_argument("merge root aliases its frame");
    for (const auto &operand :
         {spec.contributions, spec.selected_weights, spec.output})
      if (overlaps(root, sizeof(vk::DeviceAddress), operand, operand.size_bytes))
        throw std::invalid_argument("merge root aliases an operand");
  }
  ExpertContributionMergePushConstants push{
      to_u32(spec.rows, "expert contribution merge rows overflow"),
      to_u32(spec.hidden_width,
             "expert contribution merge hidden width overflow"),
      to_u32(spec.active_expert_count,
             "expert contribution merge active expert count overflow"),
      0, 0, 0};
  {
    push.contribution_offset = push.weight_offset = push.output_offset = 0;
    const std::array operands{spec.contributions, spec.selected_weights,
                              spec.output};
    std::array<vk::DeviceAddress, 3> addresses{};
    for (std::size_t index = 0; index < operands.size(); ++index)
      addresses[index] = operands[index].buffer.device_address() +
                         operands[index].offset_bytes;
    if (invocation_arguments) {
      validate_invocation_argument_bank(*invocation_arguments, runtime,
                                        operands.size());
      for (const auto &operand : operands)
        if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                     operand, operand.size_bytes))
          throw std::invalid_argument("merge argument bank aliases an operand");
      const auto &root = spec.invocation_root ? *spec.invocation_root
                                              : *invocation_arguments;
      write_invocation_device_addresses(*invocation_arguments, operands);
      push.fixed_addresses[0] = root.buffer.device_address() + root.offset_bytes;
    } else {
      push.fixed_addresses = addresses;
    }
  }
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.active_expert_count;
  auto retained = std::vector<VulkanDeviceBuffer>{spec.contributions.buffer,
                                                   spec.selected_weights.buffer,
                                                   spec.output.buffer};
  if (invocation_arguments)
    retained.push_back(invocation_arguments->buffer);
  const auto variant = static_cast<VulkanComputePipelineVariant>(
      static_cast<std::uint32_t>(activation_pipeline_variant(spec.activation)) +
      (invocation_arguments ? 0x200 : 0x300));
  const std::array specialization{VulkanComputeSpecializationConstant{
      12, spec.invocation_root ? 1u : 0u}};
  auto prepared = make_dispatch(
      runtime,
      activation_shader(invocation_arguments ? kDtype4ExpertMergeFixedBank
                                             : kDtype4ExpertMergeFixedDirect,
                        spec.activation, false),
      std::move(retained), {},
      std::as_bytes(std::span(&push, 1)),
      VulkanKernelId::Float32ExpertContributionMerge,
      {to_u32((spec.hidden_width + 63) / 64,
              "expert contribution merge workgroup count overflow"),
       to_u32(spec.rows, "expert contribution merge row count overflow"), 1},
      correlation, {}, {}, {}, variant, false, false,
      invocation_arguments != nullptr, specialization);

  if (invocation_arguments) {
    prepared.impl_->invocation_root = spec.invocation_root;
    prepared.impl_->install_fixed_invocation(*invocation_arguments);

  }
  prepared.impl_->observation = {
      VulkanKernelId::Float32ExpertContributionMerge,
      {spec.contributions, spec.selected_weights},
      {spec.output},
      0, 0,
      0,
      0,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

// Reuses established transform/projection owners; the selection shader alone
// owns expert tie order and probability normalization for both route paths.
std::vector<PreparedSingleGpuFloat32Dispatch>
prepare_single_gpu_float32_expert_route_pipeline(
    const SingleGpuFloat32ExpertRouteSelectSpec &spec,
    const VulkanBufferSlice &transformed_input,
    std::span<const VulkanBufferSlice> invocation_arguments) {
  if (spec.activation.input != VulkanActivationStorageImplementation::Float32 ||
      spec.activation.output !=
          VulkanActivationStorageImplementation::Float32 ||
      spec.activation.computation_mode != ComputationMode::Performance ||
      spec.logit_source != SingleGpuFloat32RouterLogitSource::ProjectInput ||
      spec.normalize_router_input != spec.apply_router_scale)
    throw std::invalid_argument("invalid Performance FP32 router pipeline");

  if (spec.invocation_root && invocation_arguments.empty())
    throw std::invalid_argument("router root requires invocation frames");

  auto selection_spec = spec;
  selection_spec.logit_source =
      SingleGpuFloat32RouterLogitSource::PreparedLogits;
  const auto phase_count =
      2 + static_cast<std::size_t>(spec.normalize_router_input) +
      static_cast<std::size_t>(spec.router_input_multiplier != 1.0f);
  if (!invocation_arguments.empty() && invocation_arguments.size() != phase_count)
    throw std::invalid_argument("router phase argument count differs");
  const auto argument = [&](std::size_t index) -> const VulkanBufferSlice * {
    return invocation_arguments.empty() ? nullptr : &invocation_arguments[index];
  };
  std::size_t phase_index = 0;
  std::vector<PreparedSingleGpuFloat32Dispatch> phases;
  phases.reserve(
      2 + static_cast<std::size_t>(spec.normalize_router_input) +
      static_cast<std::size_t>(spec.router_input_multiplier != 1.0f));
  // Selection validates original sources/destinations before transform setup;
  // later preparation failures cancel every unsubmitted exact owner before
  // propagating. Prepared dispatches require explicit completion or
  // cancellation.
  auto selection = prepare_single_gpu_float32_expert_routes(
      selection_spec, argument(phase_count - 1));
  try {
    const auto elements = checked_multiply(
        spec.rows, spec.hidden_width, "router transformed input overflows");
    if (spec.normalize_router_input || spec.router_input_multiplier != 1.0f) {
      const auto scratch_bytes = checked_multiply(
          elements, sizeof(float), "router transformed bytes overflow");
      validate_slice(transformed_input, spec.router_input.place, scratch_bytes,
                     "invalid router transformed input");
      // Transform writes precede projection and selection. Read/read sharing in
      // an individual GEMM cannot protect these later-read inputs from scratch.
      if (overlaps(transformed_input, scratch_bytes, spec.router,
                   spec.router.size_bytes) ||
          (spec.apply_expert_scale &&
           overlaps(transformed_input, scratch_bytes, spec.expert_scale,
                    spec.expert_scale.size_bytes)) ||
          (spec.apply_bias &&
           overlaps(transformed_input, scratch_bytes, spec.router_bias,
                    spec.router_bias.size_bytes)))
        throw std::invalid_argument("router transform aliases later input");
    }
    auto input = spec.router_input;
    if (spec.normalize_router_input) {
      SingleGpuFloat32RmsNormSpec norm{input,
                                       spec.router_scale,
                                       transformed_input,
                                       spec.rows,
                                       spec.hidden_width,
                                       spec.router_normalization_epsilon,
                                       RmsNormWeightKind::Direct,
                                       spec.correlation,
                                       {},
                                       true,
                                       true,
                                       spec.activation};


      norm.invocation_root = spec.invocation_root;
      phases.push_back(prepare_single_gpu_float32_rmsnorm(norm,
                                                         argument(phase_index++)));
      input = transformed_input;
    }
    if (spec.router_input_multiplier != 1.0f) {
      SingleGpuFloat32UnarySpec scale{input,
                                      transformed_input,
                                      elements,
                                      SingleGpuFloat32UnaryKind::Scale,
                                      spec.router_input_multiplier,
                                      spec.correlation,
                                      false,
                                      spec.activation};


      scale.invocation_root = spec.invocation_root;
      phases.push_back(prepare_single_gpu_float32_unary(scale,
                                                       argument(phase_index++)));
      input = transformed_input;
    }
    SingleGpuFloat32GemmSpec projection{
        input,
        spec.router,
        spec.apply_bias ? std::optional{spec.router_bias} : std::nullopt,
        spec.router_logits,
        spec.rows,
        spec.hidden_width,
        spec.expert_count,
        0,
        spec.expert_count,
        {},
        spec.correlation,
        PhysicalGemmWeightFormat::Float32,
        spec.activation};
    projection.invocation_root = spec.invocation_root;
    phases.push_back(prepare_single_gpu_float32_gemm(projection,
                                                    argument(phase_index++)));
    phases.push_back(std::move(selection));
  } catch (...) {
    for (auto &phase : phases)
      phase.cancel_before_submission();
    if (selection)
      selection.cancel_before_submission();
    throw;
  }
  return phases;
}

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_routed_moe(
    const SingleGpuFloat32RoutedMoeSpec &spec) {
  if (!spec.rows || !spec.hidden_width || !spec.intermediate_width ||
      !spec.expert_count || !spec.active_expert_count ||
      spec.active_expert_count > spec.expert_count)
    throw std::invalid_argument("invalid common Vulkan routed MoE geometry");
  if (!std::isfinite(spec.routed_scaling_factor) ||
      spec.routed_scaling_factor <= 0.0f)
    throw std::invalid_argument("invalid routed MoE scaling factor");
  const auto input_elements = checked_multiply(spec.rows, spec.hidden_width,
                                               "routed MoE input overflows");
  const auto router_elements = checked_multiply(
      spec.expert_count, spec.hidden_width, "routed MoE router overflows");
  const auto expert_input_elements = checked_multiply(
      checked_multiply(spec.expert_count, spec.intermediate_width,
                       "routed MoE expert weights overflow"),
      spec.hidden_width, "routed MoE expert weights overflow");
  const auto expert_down_elements = checked_multiply(
      checked_multiply(spec.expert_count, spec.hidden_width,
                       "routed MoE down weights overflow"),
      spec.intermediate_width, "routed MoE down weights overflow");
  if (spec.activation.input != spec.activation.output ||
      spec.activation.input_element_bytes !=
          spec.activation.output_element_bytes)
    throw std::invalid_argument("routed MoE activation storage is not uniform");
  const auto input_bytes =
      checked_multiply(input_elements, spec.activation.input_element_bytes,
                       "routed MoE input bytes overflow");
  const auto router_bytes = checked_multiply(
      router_elements, sizeof(float), "routed MoE router bytes overflow");
  const auto expert_input_bytes =
      checked_multiply(expert_input_elements, sizeof(float),
                       "routed MoE expert weight bytes overflow");
  const auto expert_down_bytes =
      checked_multiply(expert_down_elements, sizeof(float),
                       "routed MoE down weight bytes overflow");
  const auto router_bias_bytes = checked_multiply(
      spec.expert_count, sizeof(float), "routed MoE router bias overflow");
  const auto expert_bias_elements =
      checked_multiply(spec.expert_count, spec.intermediate_width,
                       "routed MoE expert bias overflow");
  const auto expert_bias_bytes = checked_multiply(
      expert_bias_elements, sizeof(float), "routed MoE expert bias overflow");
  const auto down_bias_elements = checked_multiply(
      spec.expert_count, spec.hidden_width, "routed MoE down bias overflow");
  const auto down_bias_bytes = checked_multiply(
      down_bias_elements, sizeof(float), "routed MoE down bias overflow");
  const auto router_scale_bytes = checked_multiply(
      spec.hidden_width, sizeof(float), "routed MoE router scale overflow");
  const auto expert_scale_bytes = checked_multiply(
      spec.expert_count, sizeof(float), "routed MoE expert scale overflow");
  auto runtime = common_runtime(spec.router_input, spec.output);
  validate_vulkan_operand_slice(
      spec.router_input, runtime->place(), input_bytes,
      spec.activation.input_element_bytes, "invalid routed MoE router input");
  validate_vulkan_operand_slice(
      spec.expert_input, runtime->place(), input_bytes,
      spec.activation.input_element_bytes, "invalid routed MoE expert input");
  validate_slice(spec.router, runtime->place(), router_bytes,
                 "invalid routed MoE router");
  validate_slice(spec.router_scale, runtime->place(), router_scale_bytes,
                 "invalid routed MoE router scale");
  validate_slice(spec.expert_scale, runtime->place(), expert_scale_bytes,
                 "invalid routed MoE expert scale");
  validate_slice(spec.gate, runtime->place(), expert_input_bytes,
                 "invalid routed MoE gate weights");
  validate_slice(spec.up, runtime->place(), expert_input_bytes,
                 "invalid routed MoE up weights");
  validate_slice(spec.down, runtime->place(), expert_down_bytes,
                 "invalid routed MoE down weights");
  validate_slice(spec.router_bias, runtime->place(), router_bias_bytes,
                 "invalid routed MoE router bias");
  validate_slice(spec.gate_bias, runtime->place(), expert_bias_bytes,
                 "invalid routed MoE gate bias");
  validate_slice(spec.up_bias, runtime->place(), expert_bias_bytes,
                 "invalid routed MoE up bias");
  validate_slice(spec.down_bias, runtime->place(), down_bias_bytes,
                 "invalid routed MoE down bias");
  validate_vulkan_operand_slice(spec.output, runtime->place(), input_bytes,
                                spec.activation.output_element_bytes,
                                "invalid routed MoE output");
  if (spec.expert_input.buffer.runtime() != runtime ||
      spec.router.buffer.runtime() != runtime ||
      spec.router_scale.buffer.runtime() != runtime ||
      spec.expert_scale.buffer.runtime() != runtime ||
      spec.gate.buffer.runtime() != runtime ||
      spec.up.buffer.runtime() != runtime ||
      spec.down.buffer.runtime() != runtime ||
      spec.router_bias.buffer.runtime() != runtime ||
      spec.gate_bias.buffer.runtime() != runtime ||
      spec.up_bias.buffer.runtime() != runtime ||
      spec.down_bias.buffer.runtime() != runtime ||
      overlaps(spec.output, input_bytes, spec.router_input, input_bytes) ||
      overlaps(spec.output, input_bytes, spec.expert_input, input_bytes) ||
      overlaps(spec.output, input_bytes, spec.router, router_bytes) ||
      overlaps(spec.output, input_bytes, spec.gate, expert_input_bytes) ||
      overlaps(spec.output, input_bytes, spec.up, expert_input_bytes) ||
      overlaps(spec.output, input_bytes, spec.down, expert_down_bytes) ||
      overlaps(spec.output, input_bytes, spec.router_bias, router_bias_bytes) ||
      overlaps(spec.output, input_bytes, spec.gate_bias, expert_bias_bytes) ||
      overlaps(spec.output, input_bytes, spec.up_bias, expert_bias_bytes) ||
      overlaps(spec.output, input_bytes, spec.down_bias, down_bias_bytes))
    throw std::invalid_argument("invalid routed MoE ownership or alias");
  if (!std::isfinite(spec.router_normalization_epsilon) ||
      spec.router_normalization_epsilon < 0.0f ||
      !std::isfinite(spec.router_input_multiplier))
    throw std::invalid_argument("invalid routed MoE router transform");
  if (spec.swiglu_activation &&
      (!std::isfinite(spec.swiglu_limit) || spec.swiglu_limit <= 0.0f))
    throw std::invalid_argument("invalid routed MoE SwiGLU limit");
  if (!spec.invocation_arguments.buffer.is_valid())
    throw std::invalid_argument("routed MoE requires a current argument frame");
  vk::DeviceAddress argument_address = 0;
  {
    validate_invocation_argument_bank(
        spec.invocation_arguments, runtime,
        VulkanInvocationFrameLayout::routed_float32_bytes / sizeof(vk::DeviceAddress));
    const std::array operands{
        spec.router_input, spec.expert_input, spec.router,    spec.router_scale,
        spec.expert_scale, spec.gate,         spec.up,        spec.down,
        spec.output,       spec.router_bias,  spec.gate_bias, spec.up_bias,
        spec.down_bias};
    const std::array extents{
        input_bytes,        input_bytes,        router_bytes,
        router_scale_bytes, expert_scale_bytes, expert_input_bytes,
        expert_input_bytes, expert_down_bytes,  input_bytes,
        router_bias_bytes,  expert_bias_bytes,  expert_bias_bytes,
        down_bias_bytes};
    for (std::size_t index = 0; index < operands.size(); ++index) {
      if (overlaps(spec.invocation_arguments,
                   spec.invocation_arguments.size_bytes, operands[index],
                   extents[index]))
        throw std::invalid_argument(
            "routed MoE argument frame aliases operand");
    }
    if (spec.invocation_root) {
      const auto &root = *spec.invocation_root;
      validate_invocation_argument_root(root, runtime);
      if (overlaps(root, sizeof(vk::DeviceAddress), spec.invocation_arguments,
                   spec.invocation_arguments.size_bytes))
        throw std::invalid_argument("routed MoE root aliases its frame");
      for (std::size_t index = 0; index < operands.size(); ++index)
        if (overlaps(root, sizeof(vk::DeviceAddress), operands[index], extents[index]))
          throw std::invalid_argument("routed MoE root aliases an operand");
    }
    const auto &root = spec.invocation_root ? *spec.invocation_root
                                            : spec.invocation_arguments;
    argument_address = root.buffer.device_address() + root.offset_bytes;
    write_invocation_device_addresses(spec.invocation_arguments, operands);
    const std::array router_parameters{
        std::bit_cast<std::uint32_t>(spec.router_normalization_epsilon),
        std::bit_cast<std::uint32_t>(spec.router_input_multiplier),
        std::bit_cast<std::uint32_t>(spec.routed_scaling_factor),
        std::bit_cast<std::uint32_t>(spec.swiglu_limit)};
    write_invocation_scalar_words(spec.invocation_arguments, operands.size(),
                                  router_parameters);
  }
  const RoutedMoePushConstants push{
      to_u32(spec.rows, "routed MoE rows overflow"),
      to_u32(spec.hidden_width, "routed MoE hidden width overflow"),
      to_u32(spec.intermediate_width, "routed MoE intermediate width overflow"),
      to_u32(spec.expert_count, "routed MoE expert count overflow"),
      to_u32(spec.active_expert_count,
             "routed MoE active expert count overflow"),
      spec.normalize_selected ? 1u : 0u,
      spec.normalize_router_input ? 1u : 0u,
      spec.apply_router_scale ? 1u : 0u,
      spec.apply_expert_scale ? 1u : 0u,
      spec.gelu_activation ? 1u : 0u,
      spec.swiglu_activation ? 1u : 0u,
      spec.apply_bias ? 1u : 0u,
      0.0f,
      0.0f,
      0.0f,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0.0f,
      0,
      argument_address};
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.hidden_width;
  auto prepared = make_dispatch(
      runtime,
      activation_shader(kDtype4RoutedMoeFixed,
                        spec.activation, true),
      {spec.router_input.buffer, spec.expert_input.buffer, spec.router.buffer,
       spec.router_scale.buffer, spec.expert_scale.buffer, spec.gate.buffer,
       spec.up.buffer, spec.down.buffer, spec.output.buffer,
       spec.router_bias.buffer, spec.gate_bias.buffer, spec.up_bias.buffer,
       spec.down_bias.buffer},
      {},
      std::as_bytes(std::span(&push, 1)), VulkanKernelId::Float32RoutedMoe,
      {to_u32((input_elements + 63) / 64,
              "routed MoE workgroup count overflow"),
       1, 1},
      correlation, {}, {}, {},
      static_cast<VulkanComputePipelineVariant>(
          static_cast<std::uint32_t>(activation_pipeline_variant(spec.activation)) + 0x100),
      false, false, true,
      std::vector<VulkanComputeSpecializationConstant>{
          {12, spec.invocation_root ? 1u : 0u}});
  prepared.impl_->invocation_root = spec.invocation_root;
  prepared.impl_->install_fixed_invocation(spec.invocation_arguments);

  // Disabled scales and biases are not semantic inputs. Keep them out of the
  // dependency observation so retained graphs do not invent model roots for
  // data that the shader cannot read under the selected push constants.
  std::vector<VulkanBufferSlice> observed_inputs{
      spec.router_input, spec.expert_input, spec.router};
  if (spec.normalize_router_input || spec.apply_router_scale)
    observed_inputs.push_back(spec.router_scale);
  if (spec.apply_expert_scale)
    observed_inputs.push_back(spec.expert_scale);
  observed_inputs.push_back(spec.gate);
  observed_inputs.push_back(spec.up);
  observed_inputs.push_back(spec.down);
  if (spec.apply_bias) {
    observed_inputs.push_back(spec.router_bias);
    observed_inputs.push_back(spec.gate_bias);
    observed_inputs.push_back(spec.up_bias);
    observed_inputs.push_back(spec.down_bias);
  }
  prepared.impl_->observation = {
      VulkanKernelId::Float32RoutedMoe,
      std::move(observed_inputs),
      {spec.output},
      0, 0,
      0,
      0,
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

namespace {
struct CompletedTokenUpload {
  std::shared_ptr<VulkanRuntime> runtime;
  std::shared_ptr<const TensorStorage> source;
  std::shared_ptr<const TensorStorage> destination_storage;
  VulkanBufferSlice destination;
  std::vector<std::uint32_t> token_ids;
  std::uint64_t semantic = 0;
  std::uint64_t operation = 0;
};

CompletedTokenUpload validate_token_upload(
    const PreparedVulkanTransfer &transfer, std::shared_ptr<VulkanRuntime> runtime,
    VulkanBufferSlice destination, std::vector<std::uint32_t> token_ids,
    std::uint64_t semantic, std::uint64_t operation) {
  const auto bytes = checked_multiply(token_ids.size(), sizeof(std::uint32_t),
                                      "token upload bytes overflow");
  if (!transfer || !runtime || token_ids.empty() || !semantic || !operation)
    throw std::invalid_argument("invalid token upload authority");
  const auto source = transfer.source_storage();
  const auto destination_storage = transfer.destination_storage();
  const auto &bridge = transfer.bridge();
  if (!source || !destination_storage || !source->is_host_storage() ||
      !destination_storage->is_vulkan_storage() ||
      transfer.state() != PreparedVulkanTransferState::Unsubmitted ||
      bridge.contract.kind != PhysicalBridgeKind::HostToDevice ||
      transfer.runtime_identity() != runtime->runtime_identity() ||
      transfer.device() != runtime->place() ||
      transfer.semantic_identity() != semantic ||
      transfer.operation_identity() != operation ||
      bridge.source.storage_identity != source->storage_identity() ||
      bridge.source.size_bytes != bytes ||
      bridge.destination.storage_identity !=
          destination_storage->storage_identity() ||
      transfer.device_buffer_identity() !=
          destination.buffer.storage_identity() ||
      bridge.destination.offset_bytes != destination.offset_bytes ||
      bridge.destination.size_bytes != destination.size_bytes ||
      destination.size_bytes != bytes ||
      destination.place != runtime->place() ||
      destination.buffer.runtime() != runtime)
    throw std::invalid_argument("invalid token upload binding");
  const auto *source_bytes =
      static_cast<const TensorStorage &>(*source).host_ptr() +
      bridge.source.offset_bytes;
  if (std::memcmp(source_bytes, token_ids.data(), bytes) != 0)
    throw std::invalid_argument("token upload payload mismatch");
  return {std::move(runtime),
          std::move(source),
          std::move(destination_storage),
          std::move(destination),
          std::move(token_ids),
          semantic,
          operation};
}

void acknowledge_token_upload(PreparedVulkanTransfer &transfer,
                              std::uint64_t semantic,
                              std::uint64_t operation,
                              std::size_t bytes) noexcept {
  auto completion = transfer.take_completion();
  if (!completion || completion.semantic_identity() != semantic ||
      completion.operation_identity() != operation ||
      completion.size_bytes() != bytes)
    execution_invariant_fault();
  completion.acknowledge();
}

CompletedTokenUpload complete_token_upload(
    PreparedVulkanTransfer transfer, std::shared_ptr<VulkanRuntime> runtime,
    VulkanBufferSlice destination, std::vector<std::uint32_t> token_ids,
    std::uint64_t semantic, std::uint64_t operation) {
  auto result = validate_token_upload(transfer, std::move(runtime),
                                      std::move(destination),
                                      std::move(token_ids), semantic, operation);
  if (transfer.execute() != PreparedVulkanTransferOutcome::Success)
    execution_invariant_fault();
  acknowledge_token_upload(transfer, semantic, operation,
                           result.token_ids.size() * sizeof(std::uint32_t));
  return result;
}
} // namespace

SingleGpuTokenUploadAuthority::operator bool() const noexcept {
  return runtime_ && source_storage_ && destination_storage_ &&
         destination_.buffer.is_valid() && !token_ids_.empty() &&
         consumer_correlation_.request_identity != 0 &&
         consumer_correlation_.operation_identity != 0 &&
         consumer_correlation_.request_epoch != 0 &&
         transfer_semantic_identity_ != 0 && transfer_operation_identity_ != 0;
}

SingleGpuTokenUploadAuthority execute_single_gpu_token_upload_and_seal(
    PreparedVulkanTransfer transfer, std::shared_ptr<VulkanRuntime> runtime,
    VulkanBufferSlice destination, std::vector<std::uint32_t> token_ids,
    VulkanDispatchCorrelation consumer_correlation,
    std::uint64_t transfer_semantic_identity,
    std::uint64_t transfer_operation_identity) {
  if (!consumer_correlation.request_identity ||
      !consumer_correlation.operation_identity ||
      !consumer_correlation.request_epoch)
    throw std::invalid_argument("invalid Q4.4 token upload authority");
  auto completed = complete_token_upload(
      std::move(transfer), std::move(runtime), std::move(destination),
      std::move(token_ids), transfer_semantic_identity,
      transfer_operation_identity);
  SingleGpuTokenUploadAuthority result;
  result.runtime_ = std::move(completed.runtime);
  result.source_storage_ = std::move(completed.source);
  result.destination_storage_ = std::move(completed.destination_storage);
  result.destination_ = std::move(completed.destination);
  result.token_ids_ = std::move(completed.token_ids);
  result.consumer_correlation_ = std::move(consumer_correlation);
  result.transfer_semantic_identity_ = completed.semantic;
  result.transfer_operation_identity_ = completed.operation;
  return result;
}

// Multiple embedding tables consume the same settled token range. Each reader
// retains the original transfer provenance and its own operation association;
// no second upload or fabricated mapped-token provenance is introduced.
SingleGpuTokenUploadAuthority SingleGpuTokenUploadAuthority::for_consumer(
    VulkanDispatchCorrelation correlation) const {
  if (!*this ||
      correlation.request_identity != consumer_correlation_.request_identity ||
      correlation.unit != consumer_correlation_.unit ||
      correlation.request_epoch != consumer_correlation_.request_epoch ||
      !correlation.operation_identity)
    throw std::invalid_argument(
        "token upload reader belongs to another request/unit");
  SingleGpuTokenUploadAuthority result;
  result.runtime_ = runtime_;
  result.source_storage_ = source_storage_;
  result.destination_storage_ = destination_storage_;
  result.destination_ = destination_;
  result.token_ids_ = token_ids_;
  result.consumer_correlation_ = std::move(correlation);
  result.transfer_semantic_identity_ = transfer_semantic_identity_;
  result.transfer_operation_identity_ = transfer_operation_identity_;
  return result;
}

PreparedSingleGpuFutureTokenUpload::~PreparedSingleGpuFutureTokenUpload() {
  settle_pending();
}

PreparedSingleGpuFutureTokenUpload::PreparedSingleGpuFutureTokenUpload(
    PreparedSingleGpuFutureTokenUpload &&other) noexcept {
  *this = std::move(other);
}

PreparedSingleGpuFutureTokenUpload &
PreparedSingleGpuFutureTokenUpload::operator=(
    PreparedSingleGpuFutureTokenUpload &&other) noexcept {
  if (this != &other) {
    settle_pending();
    pending_transfer_ = std::move(other.pending_transfer_);
    other.pending_transfer_.reset();
    command_scratch_ = std::move(other.command_scratch_);
    runtime_ = std::move(other.runtime_);
    source_storage_ = std::move(other.source_storage_);
    destination_storage_ = std::move(other.destination_storage_);
    destination_ = std::move(other.destination_);
    token_ids_ = std::move(other.token_ids_);
    request_identity_ = other.request_identity_;
    request_epoch_ = other.request_epoch_;
    transfer_semantic_identity_ = other.transfer_semantic_identity_;
    transfer_operation_identity_ = other.transfer_operation_identity_;
  }
  return *this;
}

void PreparedSingleGpuFutureTokenUpload::settle_pending() noexcept {
  if (!pending_transfer_)
    return;
  if (pending_transfer_->state() == PreparedVulkanTransferState::Unsubmitted) {
    pending_transfer_.reset();
    return;
  }
  auto *pending = &*pending_transfer_;
  if (PreparedVulkanTransfer::complete_submitted_batch(
          std::span<PreparedVulkanTransfer *>(&pending, 1)) !=
      PreparedVulkanTransferOutcome::Success)
    execution_invariant_fault();
  acknowledge_token_upload(*pending, transfer_semantic_identity_,
                           transfer_operation_identity_,
                           token_ids_.size() * sizeof(std::uint32_t));
  pending_transfer_.reset();
}

void PreparedSingleGpuFutureTokenUpload::submit_prepared() noexcept {
  if (!pending_transfer_)
    return;
  if (pending_transfer_->state() != PreparedVulkanTransferState::Unsubmitted)
    return;
  auto *pending = &*pending_transfer_;
  if (PreparedVulkanTransfer::submit_batch(
          std::span<PreparedVulkanTransfer *>(&pending, 1), command_scratch_) !=
      PreparedVulkanTransferOutcome::Success)
    execution_invariant_fault();
}

PreparedSingleGpuFutureTokenUpload::operator bool() const noexcept {
  return runtime_ && source_storage_ && destination_storage_ &&
         destination_.buffer.is_valid() && !token_ids_.empty() &&
         request_identity_ && request_epoch_ && transfer_semantic_identity_ &&
         transfer_operation_identity_;
}

SingleGpuTokenUploadAuthority PreparedSingleGpuFutureTokenUpload::bind_consumer(
    VulkanDispatchCorrelation correlation) && {
  if (!*this || correlation.request_identity != request_identity_ ||
      correlation.request_epoch != request_epoch_ ||
      correlation.unit.request_id.raw_id() != request_identity_ ||
      correlation.unit.unit_index != 0 || !correlation.operation_identity)
    throw std::invalid_argument("future token upload consumer mismatch");
  submit_prepared();
  settle_pending();
  SingleGpuTokenUploadAuthority result;
  result.runtime_ = std::move(runtime_);
  result.source_storage_ = std::move(source_storage_);
  result.destination_storage_ = std::move(destination_storage_);
  result.destination_ = std::move(destination_);
  result.token_ids_ = std::move(token_ids_);
  result.consumer_correlation_ = std::move(correlation);
  result.transfer_semantic_identity_ = transfer_semantic_identity_;
  result.transfer_operation_identity_ = transfer_operation_identity_;
  return result;
}

PreparedSingleGpuFutureTokenUpload
prepare_single_gpu_future_token_upload_and_retain(
    PreparedVulkanTransfer transfer, std::shared_ptr<VulkanRuntime> runtime,
    VulkanBufferSlice destination, std::vector<std::uint32_t> token_ids,
    std::uint64_t request_identity, std::uint64_t request_epoch,
    std::uint64_t transfer_semantic_identity,
    std::uint64_t transfer_operation_identity) {
  if (!request_identity || !request_epoch)
    throw std::invalid_argument("invalid future token upload");
  auto validated = validate_token_upload(
      transfer, std::move(runtime), std::move(destination),
      std::move(token_ids), transfer_semantic_identity,
      transfer_operation_identity);
  PreparedSingleGpuFutureTokenUpload result;
  result.runtime_ = std::move(validated.runtime);
  result.source_storage_ = std::move(validated.source);
  result.destination_storage_ = std::move(validated.destination_storage);
  result.destination_ = std::move(validated.destination);
  result.token_ids_ = std::move(validated.token_ids);
  result.request_identity_ = request_identity;
  result.request_epoch_ = request_epoch;
  result.transfer_semantic_identity_ = validated.semantic;
  result.transfer_operation_identity_ = validated.operation;
  result.command_scratch_.reserve(1);
  result.pending_transfer_.emplace(std::move(transfer));
  return result;
}

PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_quantized_token_embedding_gather(
    SingleGpuQuantizedTokenEmbeddingGatherSpec spec,
    const VulkanBufferSlice *invocation_arguments) {
  const auto output_group_width =
      spec.output_group_width ? spec.output_group_width : spec.hidden_width;
  const auto uploaded_tokens = static_cast<bool>(spec.token_upload);
  const auto direct_tokens = spec.direct_token_ids.has_value();
  const auto &token_ids = uploaded_tokens ? spec.token_upload.token_ids_
                                          : spec.authenticated_token_ids;
  if (!spec.runtime || !spec.source || !spec.resident || !spec.rows ||
      !spec.vocabulary_size || !spec.hidden_width ||
      uploaded_tokens == direct_tokens || !output_group_width ||
      spec.hidden_width % output_group_width != 0 ||
      (uploaded_tokens &&
       (spec.token_upload.runtime_ != spec.runtime ||
        spec.token_upload.consumer_correlation_.request_identity !=
            spec.correlation.request_identity ||
        spec.token_upload.consumer_correlation_.unit != spec.correlation.unit ||
        spec.token_upload.consumer_correlation_.operation_identity !=
            spec.correlation.operation_identity ||
        spec.token_upload.consumer_correlation_.request_epoch !=
            spec.correlation.request_epoch)) ||
      (spec.device_selected_tokens ? uploaded_tokens || !token_ids.empty()
                                   : token_ids.size() != spec.rows) ||
      !std::isfinite(spec.output_scale) ||
      spec.output_scale <= 0.0f || spec.source.payload_count() != 1 ||
      spec.source.logical_n() != spec.vocabulary_size ||
      spec.source.logical_k() != spec.hidden_width ||
      !spec.resident.authenticates(spec.source,
                                   spec.resident.pipeline_semantic_revision(),
                                   *spec.runtime))
    throw std::invalid_argument("invalid Q4.4 packed embedding authority");
  if (std::any_of(token_ids.begin(), token_ids.end(), [&](std::uint32_t token) {
        return token >= spec.vocabulary_size;
      }))
    throw std::invalid_argument("invalid Q4.4 packed embedding token");
  const auto format = spec.source.format(0);
  const auto palette_layout = spec.source.four_bit_palette_layout();
  VulkanKernelId kernel;
  if (spec.activation.input != VulkanActivationStorageImplementation::Float32)
    throw std::invalid_argument("Vulkan activation shader I/O is invalid");
  const std::array<std::span<const std::uint32_t>, 4> *fixed_family = nullptr;
  const auto choose_fixed_family = [&](const auto &f32, const auto &f16,
                                       const auto &bf16) {
    switch (spec.activation.output) {
    case VulkanActivationStorageImplementation::Float32:
      fixed_family = &f32;
      break;
    case VulkanActivationStorageImplementation::Float16Storage:
      fixed_family = &f16;
      break;
    default:
      fixed_family = &bf16;
      break;
    }
  };
  switch (format) {
  case QuantizedVulkanPhysicalFormat::GgufF16:
    kernel = VulkanKernelId::QuantizedF16EmbeddingGather;
    choose_fixed_family(kDmcPackedEmbeddingF16, kDmcPackedEmbeddingF16F16, kDmcPackedEmbeddingF16Bf16);
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ4_0:
    kernel = VulkanKernelId::QuantizedQ4_0EmbeddingGather;
    choose_fixed_family(kDmcPackedEmbeddingQ4_0, kDmcPackedEmbeddingQ4_0F16, kDmcPackedEmbeddingQ4_0Bf16);
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ5_0:
    choose_fixed_family(kDmcPackedEmbeddingQ5_0, kDmcPackedEmbeddingQ5_0F16, kDmcPackedEmbeddingQ5_0Bf16);
    kernel = VulkanKernelId::QuantizedQ5_0EmbeddingGather;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ5_1:
    choose_fixed_family(kDmcPackedEmbeddingQ5_1, kDmcPackedEmbeddingQ5_1F16, kDmcPackedEmbeddingQ5_1Bf16);
    kernel = VulkanKernelId::QuantizedQ5_1EmbeddingGather;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ8_0:
    choose_fixed_family(kDmcPackedEmbeddingQ8_0, kDmcPackedEmbeddingQ8_0F16, kDmcPackedEmbeddingQ8_0Bf16);
    kernel = VulkanKernelId::QuantizedQ8_0EmbeddingGather;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ4_K:
    choose_fixed_family(kDmcPackedEmbeddingQ4_K, kDmcPackedEmbeddingQ4_KF16, kDmcPackedEmbeddingQ4_KBf16);
    kernel = VulkanKernelId::QuantizedQ4_KEmbeddingGather;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ3_K:
    choose_fixed_family(kDmcPackedEmbeddingQ3_K, kDmcPackedEmbeddingQ3_KF16, kDmcPackedEmbeddingQ3_KBf16);
    kernel = VulkanKernelId::QuantizedQ3_KEmbeddingGather;
    break;
  case QuantizedVulkanPhysicalFormat::GgufIQ4_NL:
    choose_fixed_family(kDmcPackedEmbeddingIQ4_NL, kDmcPackedEmbeddingIQ4_NLF16, kDmcPackedEmbeddingIQ4_NLBf16);
    kernel = VulkanKernelId::QuantizedIQ4_NLEmbeddingGather;
    break;
  case QuantizedVulkanPhysicalFormat::GgufIQ4_XS:
    choose_fixed_family(kDmcPackedEmbeddingIQ4_XS, kDmcPackedEmbeddingIQ4_XSF16, kDmcPackedEmbeddingIQ4_XSBf16);
    kernel = VulkanKernelId::QuantizedIQ4_XSEmbeddingGather;
    break;
  case QuantizedVulkanPhysicalFormat::InternalFourBitPalette:
    choose_fixed_family(kDmcPackedEmbeddingPALETTE, kDmcPackedEmbeddingPALETTEF16, kDmcPackedEmbeddingPALETTEBf16);
    if (!palette_layout ||
        spec.activation.input != VulkanActivationStorageImplementation::Float32 ||
        spec.activation.output != VulkanActivationStorageImplementation::Float32)
      throw std::invalid_argument(
          "common palette embedding requires Float32 activation storage");
    kernel = VulkanKernelId::CommonFourBitPaletteEmbeddingGather;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ5_K:
    choose_fixed_family(kDmcPackedEmbeddingQ5_K, kDmcPackedEmbeddingQ5_KF16, kDmcPackedEmbeddingQ5_KBf16);
    kernel = VulkanKernelId::QuantizedQ5_KEmbeddingGather;
    break;
  case QuantizedVulkanPhysicalFormat::GgufQ6_K:
    choose_fixed_family(kDmcPackedEmbeddingQ6_K, kDmcPackedEmbeddingQ6_KF16, kDmcPackedEmbeddingQ6_KBf16);
    kernel = VulkanKernelId::QuantizedQ6_KEmbeddingGather;
    break;
  case QuantizedVulkanPhysicalFormat::Mxfp4E2m1Blocks:
  case QuantizedVulkanPhysicalFormat::Mxfp4E8m0Scales:
    throw std::invalid_argument("unsupported Q4.4 packed embedding format");
  default:
    throw std::invalid_argument("invalid Q4.4 packed embedding format");
  }
  const auto fixed_words =
      (*fixed_family)[(invocation_arguments ? 0u : 2u) +
                      (spec.activation.computation_mode == ComputationMode::Correctness)];
  const auto token_bytes = checked_multiply(spec.rows, sizeof(std::uint32_t),
                                            "Q4.4 token bytes overflow");
  const auto output_elements = checked_multiply(
      spec.rows, spec.hidden_width, "Q4.4 embedding elements overflow");
  const auto output_bytes =
      checked_multiply(output_elements, spec.activation.output_element_bytes,
                       "Q4.4 embedding bytes overflow");
  const auto token_input =
      uploaded_tokens ? spec.token_upload.destination_ : *spec.direct_token_ids;
  validate_slice(token_input, spec.runtime->place(), token_bytes,
                 "invalid Q4.4 packed token buffer");
  validate_vulkan_operand_slice(spec.output, spec.runtime->place(),
                                output_bytes,
                                spec.activation.output_element_bytes,
                                "invalid Q4.4 packed embedding output");
  if (token_input.buffer.runtime() != spec.runtime ||
      spec.output.buffer.runtime() != spec.runtime)
    throw std::invalid_argument("foreign Q4.4 packed embedding runtime");
  if (direct_tokens && !spec.device_selected_tokens) {
    constexpr auto required_properties =
        vk::MemoryPropertyFlagBits::eHostVisible |
        vk::MemoryPropertyFlagBits::eHostCoherent;
    if (!token_input.buffer.persistently_mapped() ||
        (token_input.buffer.memory_properties() & required_properties) !=
            required_properties)
      throw std::invalid_argument(
          "direct Q4.4 packed tokens are not coherently mapped");
  }
  const auto &weight = spec.resident.device_buffer(0);
  const auto weight_offset = spec.resident.destination_offset(0);
  const auto weight_bytes = spec.resident.physical_payload_bytes(0);
  const auto logical_bytes = spec.resident.logical_payload_bytes(0);
  if (weight.runtime() != spec.runtime ||
      weight.place() != spec.runtime->place() ||
      weight_offset > static_cast<std::size_t>(weight.size()) ||
      weight_bytes > static_cast<std::size_t>(weight.size()) - weight_offset ||
      (!palette_layout && logical_bytes % spec.vocabulary_size != 0))
    throw std::invalid_argument("invalid Q4.4 packed embedding resident range");
  const auto token_binding =
      descriptor_binding(token_input, token_bytes, *spec.runtime);
  const auto output_binding = vulkan_operand_descriptor_binding(
      spec.output, output_bytes, spec.activation.output_element_bytes,
      *spec.runtime);
  struct Push {
    std::uint32_t rows;
    std::uint32_t vocabulary;
    std::uint32_t width;
    std::uint32_t total_elements;
    std::uint32_t weight_row_stride_bytes;
    std::uint32_t logical_weight_bytes;
    std::uint32_t token_offset;
    std::uint32_t output_offset;
    std::uint32_t output_group_width;
    std::uint32_t output_scale_bits;
    std::uint32_t group_width;
    std::uint32_t metadata_offset_bytes;
    std::uint32_t palette_offset_bytes;
    std::uint32_t first_weight_row;
  } push{
      to_u32(spec.rows, "Q4.4 embedding rows overflow"),
      to_u32(spec.vocabulary_size, "Q4.4 embedding vocabulary overflow"),
      to_u32(spec.hidden_width, "Q4.4 embedding width overflow"),
      to_u32(output_elements, "Q4.4 embedding elements overflow"),
      to_u32(palette_layout ? palette_layout->index_row_stride_bytes
                            : logical_bytes / spec.vocabulary_size,
             "Q4.4 embedding row bytes overflow"),
      to_u32(logical_bytes, "Q4.4 embedding weight bytes overflow"),
      token_binding.element_offset(),
      output_binding.element_offset(),
      to_u32(output_group_width, "Q4.4 embedding output group width overflow"),
      std::bit_cast<std::uint32_t>(spec.output_scale),
      palette_layout ? to_u32(palette_layout->group_width,
                              "common palette group width overflow")
                     : 0u,
      palette_layout ? to_u32_offset(palette_layout->metadata_offset_bytes,
                                     "common palette metadata offset overflow")
                     : 0u,
      palette_layout ? to_u32_offset(palette_layout->palette_offset_bytes,
                                     "common palette palette offset overflow")
                     : 0u,
      palette_layout ? to_u32_offset(palette_layout->first_row,
                                     "common palette first row overflow")
                     : 0u};
  const std::array infos{
      vk::DescriptorBufferInfo(weight.buffer(), weight_offset, weight_bytes),
      token_binding.info(), output_binding.info()};
  auto correlation = spec.correlation;
  correlation.packed_rows = spec.rows;
  correlation.logical_range_end = spec.hidden_width;
  const VulkanDispatchWorkgroups groups{
      to_u32((output_elements + 127) / 128,
             "Q4.4 embedding workgroup overflow"),
      1, 1};
  const VulkanBufferSlice weight_range{spec.runtime->place(), weight,
                                       weight_offset, weight_bytes};
  SingleGpuFloat32DispatchObservation observation{
      kernel, {weight_range, token_input}, {spec.output}, 0, 0, 0, 0, false,
      true};
  PreparedSingleGpuFloat32Dispatch prepared;
  {
    struct FixedOrdinaryPush {
      std::array<std::uint32_t, 10> base;
      std::array<vk::DeviceAddress, 4> addresses;
    };
    struct FixedPalettePush {
      Push base;
      std::array<vk::DeviceAddress, 4> addresses;
    };
    static_assert(sizeof(FixedOrdinaryPush) == 72);
    static_assert(sizeof(FixedPalettePush) == 88);
    auto fixed_base = push;
    fixed_base.token_offset = fixed_base.output_offset = 0;
    if (invocation_arguments)
      fixed_base.output_scale_bits = 0;
    const auto weight_address = weight_range.buffer.device_address() +
                                weight_range.offset_bytes;
    if (invocation_arguments) {
      validate_invocation_argument_bank(*invocation_arguments, spec.runtime, 4);
      if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                   token_input, token_bytes) ||
          overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                   weight_range, weight_bytes) ||
          overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                   spec.output, output_bytes))
        throw std::invalid_argument(
            "packed embedding argument bank aliases an operand");
    }
    if (spec.invocation_root) {
      if (!invocation_arguments)
        throw std::invalid_argument("packed embedding root requires a frame");
      validate_invocation_argument_root(*spec.invocation_root, spec.runtime);
      if (overlaps(*spec.invocation_root, sizeof(vk::DeviceAddress),
                   *invocation_arguments, invocation_arguments->size_bytes))
        throw std::invalid_argument("packed embedding root aliases its frame");
      for (const auto &operand : {token_input, weight_range, spec.output})
        if (overlaps(*spec.invocation_root, sizeof(vk::DeviceAddress),
                     operand, operand.size_bytes))
          throw std::invalid_argument("packed embedding root aliases an operand");
    }
    const auto *recorded_root = spec.invocation_root
        ? &*spec.invocation_root : invocation_arguments;
    const std::array addresses{
        invocation_arguments ? vk::DeviceAddress{0} : weight_address,
        invocation_arguments
            ? recorded_root->buffer.device_address() +
                  recorded_root->offset_bytes
            : vk::DeviceAddress{0},
        invocation_arguments ? vk::DeviceAddress{0}
                             : token_input.buffer.device_address() +
                                   token_input.offset_bytes,
        invocation_arguments ? vk::DeviceAddress{0}
                             : spec.output.buffer.device_address() +
                                   spec.output.offset_bytes};
    FixedOrdinaryPush ordinary_push{{}, addresses};
    std::memcpy(ordinary_push.base.data(), &fixed_base,
                ordinary_push.base.size() * sizeof(std::uint32_t));
    const FixedPalettePush palette_push{fixed_base, addresses};
    const auto fixed_push_bytes = palette_layout
        ? std::as_bytes(std::span(&palette_push, 1))
        : std::as_bytes(std::span(&ordinary_push, 1));
    const auto variant = static_cast<VulkanComputePipelineVariant>(
        static_cast<std::uint32_t>(
            activation_pipeline_variant(spec.activation)) +
        (invocation_arguments ? 0x200 : 0x300));
    const std::array specialization{
        VulkanComputeSpecializationConstant(12, spec.invocation_root ? 1u : 0u)};
    std::vector<VulkanDeviceBuffer> retained{
        weight, token_input.buffer, spec.output.buffer};
    if (invocation_arguments)
      retained.push_back(invocation_arguments->buffer);
    prepared = make_dispatch(
        spec.runtime, fixed_words, std::move(retained), infos,
        fixed_push_bytes, kernel, groups, correlation, {}, {}, {}, variant,
        false, false, invocation_arguments != nullptr, specialization);
    prepared.impl_->invocation_root = spec.invocation_root;
    if (invocation_arguments) {
      const std::array operands{token_input, spec.output, weight_range};
      write_invocation_device_addresses(*invocation_arguments, operands);
      publish_float_scalar(*invocation_arguments, operands.size(), spec.output_scale);
      prepared.impl_->install_fixed_invocation(*invocation_arguments);

    }
    prepared.impl_->observation = std::move(observation);
    prepared.impl_->observation.timestamp_query_reserved =
        prepared.record().timestamp_query_slot.has_value();
  }
  // Both forms keep the completed upload authority until its actual gather
  // reader settles; direct coherent token banks retain their ordinary owner.
  if (uploaded_tokens)
    prepared.impl_->token_upload_authority = std::move(spec.token_upload);
  return prepared;
}

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_gemm(
    const SingleGpuFloat32GemmSpec &spec,
    const VulkanBufferSlice *invocation_arguments,
    std::span<const VulkanBufferSlice> input_windows,
    std::span<const VulkanBufferSlice> output_windows) {
  const bool frame_weights = invocation_arguments != nullptr;
  const auto validated = validate_float32_operands(spec);
  const auto &[rows, k, n, n_begin, n_end, bf16, input_bytes, weight_bytes,
               output_bytes, runtime, workload, uniform_activation,
               selected_output] = validated;
  if (frame_weights)
    validate_invocation_argument_bank(*invocation_arguments, runtime, 4);

  VulkanInvocationDescriptorLayout::validate_request(
      invocation_arguments, input_windows, output_windows);
  if (invocation_arguments) {
    if (overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.input, input_bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.output, output_bytes) ||
        overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                 spec.weight, weight_bytes) ||
        (spec.bias &&
         overlaps(*invocation_arguments, invocation_arguments->size_bytes,
                  *spec.bias, spec.n * sizeof(float))))
      throw std::invalid_argument("GEMM argument bank aliases an operand");
  }
  std::vector<PendingBufferCopy> pre_copies;
  std::vector<PendingBufferCopy> post_copies;
  std::vector<VulkanDeviceBuffer> retained{spec.weight.buffer};
  const auto packed_bias_bytes =
      spec.bias ? checked_multiply(spec.n, sizeof(float), "GEMM bias overflow")
                : 0;
  if (!spec.members.empty()) {
    if (!(spec.input.buffer.usage() & vk::BufferUsageFlagBits::eTransferDst) ||
        !(spec.output.buffer.usage() & vk::BufferUsageFlagBits::eTransferSrc))
      throw std::invalid_argument(
          "M19.1 packed GEMM workspace lacks transfer usage");
    pre_copies.reserve(spec.members.size());
    post_copies.reserve(spec.packed_rows);
    retained.reserve(checked_multiply(spec.members.size(), 2,
                                      "M19.1 retained member overflow") +
                     3 + (spec.bias ? 1 : 0));
    std::size_t expected_begin = 0;
    for (std::size_t member_index = 0; member_index < spec.members.size();
         ++member_index) {
      const auto &member = spec.members[member_index];
      if (member.packed_row_begin != expected_begin ||
          member.packed_row_end <= member.packed_row_begin ||
          member.packed_row_end > spec.packed_rows)
        throw std::invalid_argument("invalid M19.1 packed GEMM member rows");
      const auto member_rows = member.packed_row_end - member.packed_row_begin;
      const auto member_input_bytes = checked_multiply(
          checked_multiply(member_rows, spec.k, "member input overflow"),
          spec.activation.input_element_bytes, "member input byte overflow");
      const auto member_output_bytes = checked_multiply(
          checked_multiply(member_rows, spec.n, "member output overflow"),
          spec.activation.output_element_bytes, "member output byte overflow");
      validate_vulkan_operand_slice(member.input, runtime->place(),
                                    member_input_bytes,
                                    spec.activation.input_element_bytes,
                                    "invalid packed GEMM member input");
      validate_vulkan_operand_slice(member.output, runtime->place(),
                                    member_output_bytes,
                                    spec.activation.output_element_bytes,
                                    "invalid packed GEMM member output");
      if (member.input.buffer.runtime() != runtime ||
          member.output.buffer.runtime() != runtime ||
          !(member.input.buffer.usage() &
            vk::BufferUsageFlagBits::eTransferSrc) ||
          !(member.output.buffer.usage() &
            vk::BufferUsageFlagBits::eTransferDst))
        throw std::invalid_argument(
            "invalid M19.1 packed GEMM member runtime or usage");
      if (overlaps(member.input, member_input_bytes, spec.input, input_bytes) ||
          overlaps(member.output, member_output_bytes, spec.output,
                   output_bytes))
        throw std::invalid_argument(
            "M19.1 packed GEMM copy aliases its workspace");
      if (overlaps(member.output, member_output_bytes, member.input,
                   member_input_bytes) ||
          overlaps(member.output, member_output_bytes, spec.weight,
                   weight_bytes) ||
          (spec.bias && overlaps(member.output, member_output_bytes, *spec.bias,
                                 packed_bias_bytes)))
        throw std::invalid_argument(
            "M19.1 packed GEMM output aliases immutable input");
      for (std::size_t prior_index = 0; prior_index < member_index;
           ++prior_index) {
        const auto &prior = spec.members[prior_index];
        const auto prior_rows = prior.packed_row_end - prior.packed_row_begin;
        const auto prior_input_bytes = checked_multiply(
            checked_multiply(prior_rows, spec.k, "prior member input overflow"),
            spec.activation.input_element_bytes,
            "prior member input byte overflow");
        const auto prior_output_bytes =
            checked_multiply(checked_multiply(prior_rows, spec.n,
                                              "prior member output overflow"),
                             spec.activation.output_element_bytes,
                             "prior member output byte overflow");
        if (overlaps(member.input, member_input_bytes, prior.input,
                     prior_input_bytes) ||
            overlaps(member.output, member_output_bytes, prior.output,
                     prior_output_bytes))
          throw std::invalid_argument(
              "M19.1 packed GEMM member ranges overlap");
        if (overlaps(member.output, member_output_bytes, prior.input,
                     prior_input_bytes) ||
            overlaps(member.input, member_input_bytes, prior.output,
                     prior_output_bytes))
          throw std::invalid_argument(
              "M19.1 packed GEMM output aliases immutable input");
      }
      pre_copies.push_back(
          {member.input.buffer.buffer(), spec.input.buffer.buffer(),
           vk::BufferCopy(member.input.offset_bytes,
                          spec.input.offset_bytes +
                              member.packed_row_begin * spec.k *
                                  spec.activation.input_element_bytes,
                          member_input_bytes),
           member.input.buffer.storage_identity(),
           spec.input.buffer.storage_identity()});
      const auto shard_bytes =
          (spec.n_end - spec.n_begin) * spec.activation.output_element_bytes;
      for (std::size_t row = 0; row < member_rows; ++row)
        post_copies.push_back(
            {spec.output.buffer.buffer(), member.output.buffer.buffer(),
             vk::BufferCopy(
                 spec.output.offset_bytes +
                     ((member.packed_row_begin + row) * spec.n + spec.n_begin) *
                         spec.activation.output_element_bytes,
                 member.output.offset_bytes +
                     (row * spec.n + spec.n_begin) *
                         spec.activation.output_element_bytes,
                 shard_bytes),
             spec.output.buffer.storage_identity(),
             member.output.buffer.storage_identity()});
      retained.push_back(member.input.buffer);
      retained.push_back(member.output.buffer);
      expected_begin = member.packed_row_end;
    }
    if (expected_begin != spec.packed_rows)
      throw std::invalid_argument("M19.1 packed GEMM members omit rows");
  }
  retained.push_back(spec.input.buffer);
  retained.push_back(spec.output.buffer);

  auto correlation = spec.correlation;
  correlation.packed_rows = spec.packed_rows;
  correlation.logical_range_begin = spec.n_begin;
  correlation.logical_range_end = spec.n_end;
  const auto selected_columns = n_end - n_begin;
  const auto row_tile = spec.bf16_rows_per_group;
  const bool wide_bf16 = row_tile != 2;
  if (wide_bf16 && (!bf16 || spec.bias || !invocation_arguments ||
                    spec.activation != VulkanActivationKernelBinding{} ||
                    (row_tile != 4 && row_tile != 8)))
    throw std::invalid_argument("unsupported wide BF16 GEMM operands");
  const auto groups = VulkanDispatchWorkgroups{
      selected_columns / 2 + selected_columns % 2,
      rows / row_tile + (rows % row_tile != 0), 1};
  const GemmNoBiasPushConstants no_bias_push{k, n, rows, n_begin, n_end, 0, 0, 0};
  const GemmBiasPushConstants bias_push{k, n, rows, n_begin, n_end, 0, 0, 0, 0};
  const auto weight_address = spec.weight.buffer.device_address() + spec.weight.offset_bytes;
  const auto bias_address = spec.bias
      ? spec.bias->buffer.device_address() + spec.bias->offset_bytes : vk::DeviceAddress{0};
  if (spec.invocation_root) {
    if (!invocation_arguments)
      throw std::invalid_argument("GEMM root requires a fixed invocation frame");
    validate_invocation_argument_root(*spec.invocation_root, runtime);
    const auto &root = *spec.invocation_root;
    if (overlaps(root, sizeof(vk::DeviceAddress), *invocation_arguments,
                 invocation_arguments->size_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.input, input_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.output, output_bytes) ||
        overlaps(root, sizeof(vk::DeviceAddress), spec.weight, weight_bytes) ||
        (spec.bias && overlaps(root, sizeof(vk::DeviceAddress), *spec.bias,
                               spec.n * sizeof(float))))
      throw std::invalid_argument("GEMM root aliases an operand or frame");
  }
  const auto *recorded_root = spec.invocation_root
                                 ? &*spec.invocation_root : invocation_arguments;
  const auto bank_address = invocation_arguments
      ? recorded_root->buffer.device_address() + recorded_root->offset_bytes
      : vk::DeviceAddress{0};
  auto fixed_no_bias_base = no_bias_push;
  fixed_no_bias_base.input_offset = fixed_no_bias_base.output_offset = 0;
  fixed_no_bias_base.weight_offset = 0;
  auto fixed_bias_base = bias_push;
  fixed_bias_base.input_offset = fixed_bias_base.output_offset = 0;
  fixed_bias_base.weight_offset = fixed_no_bias_base.weight_offset;
  fixed_bias_base.bias_offset = 0;
  const auto recorded_weight_address = frame_weights
      ? vk::DeviceAddress{0} : weight_address;
  const auto recorded_bias_address = frame_weights
      ? vk::DeviceAddress{0} : bias_address;
  const GemmNoBiasFixedPushConstants fixed_no_bias_push{
      fixed_no_bias_base, recorded_weight_address, bank_address};
  const GemmBiasFixedPushConstants fixed_bias_push{
      fixed_bias_base, 0, recorded_weight_address, recorded_bias_address,
      bank_address};
  const GemmNoBiasFixedDirectPushConstants fixed_no_bias_direct_push{
      fixed_no_bias_push,
      !invocation_arguments
          ? spec.input.buffer.device_address() + spec.input.offset_bytes
          : vk::DeviceAddress{0},
      !invocation_arguments
          ? spec.output.buffer.device_address() + spec.output.offset_bytes
          : vk::DeviceAddress{0}};
  const GemmBiasFixedDirectPushConstants fixed_bias_direct_push{
      fixed_bias_push, fixed_no_bias_direct_push.input_address,
      fixed_no_bias_direct_push.output_address};
  const auto push = !invocation_arguments
      ? (spec.bias ? std::as_bytes(std::span(&fixed_bias_direct_push, 1))
                   : std::as_bytes(std::span(&fixed_no_bias_direct_push, 1)))
      : (spec.bias ? std::as_bytes(std::span(&fixed_bias_push, 1))
                   : std::as_bytes(std::span(&fixed_no_bias_push, 1)));
  if (invocation_arguments) {
    validate_invocation_copy_separation(
        *invocation_arguments, RetainedSingleGpuFloat32Program::gemm_argument_bytes,
        pre_copies);
    validate_invocation_copy_separation(
        *invocation_arguments, RetainedSingleGpuFloat32Program::gemm_argument_bytes,
        post_copies);
    retained.push_back(invocation_arguments->buffer);
  }
  if (spec.bias)
    retained.push_back(spec.bias->buffer);
  const auto kernel = bf16 ? VulkanKernelId::Bf16WeightFloat32Gemm
                           : VulkanKernelId::PreparedFloat32Gemm;
  // Address transport does not change tile geometry or arithmetic.
  const auto shape = (bf16 ? 2 : 0) + (spec.bias ? 1 : 0);
  const auto direction = uniform_activation ? 0 : selected_output ? 2 : 1;
  const std::array bank_families{
      std::array{&kDtype4Gemm_fp32_no_bias_Bank_uniform, &kDtype4Gemm_fp32_no_bias_Bank_to_f32, &kDtype4Gemm_fp32_no_bias_Bank_from_f32},
      std::array{&kDtype4Gemm_fp32_bias_Bank_uniform, &kDtype4Gemm_fp32_bias_Bank_to_f32, &kDtype4Gemm_fp32_bias_Bank_from_f32},
      std::array{&kDtype4Gemm_bf16_weight_no_bias_Bank_uniform, &kDtype4Gemm_bf16_weight_no_bias_Bank_to_f32, &kDtype4Gemm_bf16_weight_no_bias_Bank_from_f32},
      std::array{&kDtype4Gemm_bf16_weight_bias_Bank_uniform, &kDtype4Gemm_bf16_weight_bias_Bank_to_f32, &kDtype4Gemm_bf16_weight_bias_Bank_from_f32}};
  const std::array direct_families{
      std::array{&kDtype4Gemm_fp32_no_bias_Direct_uniform, &kDtype4Gemm_fp32_no_bias_Direct_to_f32, &kDtype4Gemm_fp32_no_bias_Direct_from_f32},
      std::array{&kDtype4Gemm_fp32_bias_Direct_uniform, &kDtype4Gemm_fp32_bias_Direct_to_f32, &kDtype4Gemm_fp32_bias_Direct_from_f32},
      std::array{&kDtype4Gemm_bf16_weight_no_bias_Direct_uniform, &kDtype4Gemm_bf16_weight_no_bias_Direct_to_f32, &kDtype4Gemm_bf16_weight_no_bias_Direct_from_f32},
      std::array{&kDtype4Gemm_bf16_weight_bias_Direct_uniform, &kDtype4Gemm_bf16_weight_bias_Direct_to_f32, &kDtype4Gemm_bf16_weight_bias_Direct_from_f32}};
  const auto &family = *(invocation_arguments ? bank_families : direct_families)[shape][direction];
  const auto variant = static_cast<VulkanComputePipelineVariant>(
      static_cast<std::uint32_t>(activation_pipeline_variant(spec.activation)) +
      (invocation_arguments ? 0x200 : 0x300));
  std::vector<VulkanComputeSpecializationConstant> specialization;
  if (invocation_arguments) {
    specialization.emplace_back(11, 1u);
    specialization.emplace_back(12, spec.invocation_root ? 1u : 0u);
  }
  if (wide_bf16)
    specialization.emplace_back(13, row_tile);
  const std::array device_operands{spec.input, spec.output, spec.weight,
                                    spec.bias.value_or(spec.weight)};
  const auto shader = wide_bf16
      ? std::span<const std::uint32_t>(kBf16WideRowsGemmSpv)
      : activation_shader(family, spec.activation, uniform_activation, selected_output);
  auto prepared = make_dispatch(
      runtime, shader,
      std::move(retained), {}, push, kernel, groups, correlation,
      pre_copies, post_copies, workload, variant, spec.members.size() > 1,
      false, invocation_arguments != nullptr, specialization);
  prepared.impl_->invocation_root = spec.invocation_root;
  if (invocation_arguments) {
    write_invocation_device_addresses(*invocation_arguments, device_operands);
    prepared.impl_->install_fixed_invocation(*invocation_arguments);

  }
  prepared.impl_->gemm_buffers.emplace(
      PreparedSingleGpuFloat32Dispatch::Impl::GemmBuffers{
          spec.input, spec.weight, spec.bias, spec.output, spec.members, spec.k,
          spec.n, spec.n_begin, spec.n_end, spec.packed_rows,
          spec.weight_format, spec.activation, frame_weights});
  const auto logical_input =
      spec.members.empty() ? spec.input : spec.members.front().input;
  const auto logical_output =
      spec.members.empty() ? spec.output : spec.members.front().output;
  std::vector<VulkanBufferSlice> observed_inputs{logical_input, spec.weight};
  if (spec.bias)
    observed_inputs.push_back(*spec.bias);
  prepared.impl_->observation = {
      kernel,
      std::move(observed_inputs),
      {logical_output},
      0, 0,
      1,
      spec.members.empty() ? 1 : spec.members.size(),
      prepared.record().timestamp_query_slot.has_value(),
      true};
  return prepared;
}

bool can_prepare_single_gpu_float32_gemm_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches) {
  if (dispatches.size() < 2)
    return false;
  const auto *first_impl =
      dispatches.front() ? dispatches.front()->impl_.get() : nullptr;
  if (!first_impl || !first_impl->gemm_buffers ||
      first_impl->gemm_buffers->members.size() != 1)
    return false;
  const auto &first = *first_impl->gemm_buffers;
  for (const auto *dispatch : dispatches) {
    const auto *impl = dispatch ? dispatch->impl_.get() : nullptr;
    if (!impl || !impl->gemm_buffers || impl->gemm_buffers->members.size() != 1)
      return false;
    const auto &gemm = *impl->gemm_buffers;
    if (gemm.k != first.k || gemm.n != first.n ||
        gemm.weight_format != first.weight_format ||
        gemm.activation != first.activation || gemm.n_begin != first.n_begin ||
        gemm.n_end != first.n_end ||
        gemm.uses_argument_frame != first.uses_argument_frame ||
        gemm.input.buffer.storage_identity() !=
            first.input.buffer.storage_identity() ||
        gemm.input.offset_bytes != first.input.offset_bytes ||
        gemm.output.buffer.storage_identity() !=
            first.output.buffer.storage_identity() ||
        gemm.output.offset_bytes != first.output.offset_bytes ||
        gemm.weight.buffer.storage_identity() !=
            first.weight.buffer.storage_identity() ||
        gemm.weight.offset_bytes != first.weight.offset_bytes ||
        gemm.weight.size_bytes != first.weight.size_bytes ||
        static_cast<bool>(gemm.bias) != static_cast<bool>(first.bias) ||
        (gemm.bias && (gemm.bias->buffer.storage_identity() !=
                           first.bias->buffer.storage_identity() ||
                       gemm.bias->offset_bytes != first.bias->offset_bytes ||
                       gemm.bias->size_bytes != first.bias->size_bytes)))
      return false;
  }
  return true;
}

PreparedSingleGpuFloat32Dispatch try_prepare_single_gpu_float32_gemm_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches) {
  if (!can_prepare_single_gpu_float32_gemm_batch(dispatches))
    return {};
  const auto &first = *dispatches.front()->impl_->gemm_buffers;

  std::size_t packed_rows = 0;
  std::vector<SingleGpuFloat32GemmSpec::Member> members;
  members.reserve(dispatches.size());
  for (const auto *dispatch : dispatches) {
    const auto &gemm = *dispatch->impl_->gemm_buffers;
    const auto begin = packed_rows;
    packed_rows = checked_add(begin, gemm.packed_rows,
                              "diagnostic GEMM row count overflows");
    auto member = gemm.members.front();
    member.packed_row_begin = begin;
    member.packed_row_end = packed_rows;
    members.push_back(std::move(member));
  }
  auto packed_input = first.input;
  auto packed_output = first.output;
  packed_input.size_bytes =
      checked_multiply(checked_multiply(packed_rows, first.k,
                                        "diagnostic GEMM input size overflows"),
                       first.activation.input_element_bytes,
                       "diagnostic GEMM input bytes overflow");
  packed_output.size_bytes = checked_multiply(
      checked_multiply(packed_rows, first.n,
                       "diagnostic GEMM output size overflows"),
      first.activation.output_element_bytes,
      "diagnostic GEMM output bytes overflow");
  const auto *invocation_arguments =
      dispatches.front()->impl_->invocation_arguments
          ? &*dispatches.front()->impl_->invocation_arguments
          : nullptr;
  auto combined = prepare_single_gpu_float32_gemm(
      {packed_input, first.weight, first.bias, packed_output, packed_rows,
       first.k, first.n, first.n_begin, first.n_end, std::move(members),
       dispatches.front()->record().correlation, first.weight_format,
       first.activation, dispatches.front()->impl_->invocation_root},
      invocation_arguments);
  for (auto *dispatch : dispatches)
    dispatch->cancel_before_submission();
  return combined;
}

SingleGpuExecutionAuthority::SingleGpuExecutionAuthority(
    SchedulerVisibleVulkanTransferAuthority &dependencies,
    std::size_t maximum_member_claims)
    : dependencies_(dependencies) {
  if (maximum_member_claims == 0)
    throw std::invalid_argument("single-GPU member capacity is zero");
  claims_.reserve(maximum_member_claims);
  settling_claims_.reserve(maximum_member_claims);
}

void SingleGpuExecutionAuthority::prepare(
    SchedulerVulkanComputeClaim claim,
    PreparedSingleGpuFloat32Dispatch dispatch) noexcept {
  std::lock_guard lock(mutex_);
  if (!claims_.empty() || settling_ || completion_waited_ || selector_ ||
      dispatch_ || !claim || !dispatch || !claim.issued_by(dependencies_) ||
      claims_.capacity() < 1)
    execution_invariant_fault();
  const auto identity = claim.identity();
  const auto &operation = claim.operation();
  const auto &binding = claim.binding();
  const auto *gemm =
      dispatch.impl_->gemm_buffers ? &*dispatch.impl_->gemm_buffers : nullptr;
  const auto &correlation = dispatch.record().correlation;
  if (correlation.request_identity != identity.request.value ||
      correlation.job_identity != identity.job.value ||
      correlation.unit != identity.unit ||
      correlation.operation_identity != identity.operation.value ||
      correlation.request_epoch != identity.request_epoch ||
      correlation.physical_claim_identity != identity.operation.value ||
      dispatch.record().runtime_identity != claim.runtime_identity() ||
      dispatch.record().device != operation.compatibility.place ||
      dispatch.record().kernel !=
          vulkan_gemm_kernel_identity(
              operation.compatibility.kernel_family,
              operation.compatibility.kernel_revision) ||
      !gemm ||
      binding.runtime->runtime_identity() != claim.runtime_identity() ||
      gemm->k != operation.compatibility.k ||
      gemm->n != operation.compatibility.n || gemm->n_begin >= gemm->n_end ||
      gemm->n_end > operation.compatibility.n ||
      gemm->packed_rows != operation.rows || !gemm->members.empty() ||
      !same_buffer(gemm->input, binding.input_storage, operation.input) ||
      !same_buffer(gemm->weight, binding.weight_storage,
                   operation.compatibility.weight) ||
      !same_buffer(gemm->output, binding.output_storage, operation.output) ||
      static_cast<bool>(gemm->bias) !=
          static_cast<bool>(binding.bias_storage) ||
      (gemm->bias && !same_buffer(*gemm->bias, *binding.bias_storage,
                                  *operation.compatibility.bias)) ||
      dispatch.record().correlation.packed_rows != operation.rows)
    execution_invariant_fault();
  claims_.push_back(std::move(claim));
  dispatch_ = std::move(dispatch);
  snapshot_.prepared = true;
  snapshot_.submitted = false;
}

void SingleGpuExecutionAuthority::prepare_selected(
    SingleGpuGemmSelector &selector, PhysicalGemmClaim selected,
    std::span<SchedulerVulkanComputeClaim> claims,
    PreparedSingleGpuFloat32Dispatch dispatch) noexcept {
  std::lock_guard lock(mutex_);
  if (!claims_.empty() || settling_ || completion_waited_ || selector_ ||
      dispatch_ || !selected || !dispatch || claims.empty() ||
      claims.size() > claims_.capacity())
    execution_invariant_fault();
  const auto selected_members = selected.members();
  const auto *gemm =
      dispatch.impl_->gemm_buffers ? &*dispatch.impl_->gemm_buffers : nullptr;
  if (!gemm || gemm->members.size() != selected_members.size() ||
      claims.size() != selected_members.size() ||
      gemm->packed_rows != selected.total_packed_rows() ||
      gemm->k != selected.compatibility().k ||
      gemm->n != selected.compatibility().n || gemm->n_begin >= gemm->n_end ||
      gemm->n_end > selected.compatibility().n)
    execution_invariant_fault();
  const auto runtime_identity = dispatch.record().runtime_identity;
  for (std::size_t index = 0; index < claims.size(); ++index) {
    const auto &member = selected_members[index];
    const auto &claim = claims[index];
    if (!claim || !claim.issued_by(dependencies_) ||
        !same_operation_authority(member.operation, claim.operation()))
      execution_invariant_fault();
    const auto &operation = claim.operation();
    const auto &binding = claim.binding();
    const auto &dispatch_member = gemm->members[index];
    if (operation.compatibility != selected.compatibility() ||
        claim.runtime_identity() != runtime_identity || !binding.runtime ||
        binding.runtime->runtime_identity() != runtime_identity ||
        dispatch.record().device != operation.compatibility.place ||
        dispatch.record().kernel !=
            vulkan_gemm_kernel_identity(
                operation.compatibility.kernel_family,
                operation.compatibility.kernel_revision) ||
        dispatch_member.packed_row_begin != member.packed_row_begin ||
        dispatch_member.packed_row_end != member.packed_row_end ||
        member.packed_row_end - member.packed_row_begin != operation.rows ||
        !same_buffer(dispatch_member.input, binding.input_storage,
                     operation.input) ||
        !same_buffer(dispatch_member.output, binding.output_storage,
                     operation.output) ||
        !same_buffer(gemm->weight, binding.weight_storage,
                     operation.compatibility.weight) ||
        static_cast<bool>(gemm->bias) !=
            static_cast<bool>(binding.bias_storage) ||
        (gemm->bias && !same_buffer(*gemm->bias, *binding.bias_storage,
                                    *operation.compatibility.bias)))
      execution_invariant_fault();
  }
  const auto &first = selected_members.front().operation;
  const auto &correlation = dispatch.record().correlation;
  if (correlation.request_identity != first.request.value ||
      correlation.job_identity != first.job.value ||
      correlation.unit != first.unit ||
      correlation.operation_identity != first.operation.value ||
      correlation.request_epoch != first.request_epoch ||
      correlation.physical_claim_identity != first.operation.value ||
      correlation.packed_rows != selected.total_packed_rows())
    execution_invariant_fault();
  selected.relinquish_to_single_gpu_execution();
  for (auto &claim : claims)
    claims_.push_back(std::move(claim));
  selector_ = &selector;
  dispatch_ = std::move(dispatch);
  snapshot_.prepared = true;
  snapshot_.submitted = false;
}

void SingleGpuExecutionAuthority::submit() noexcept {
  std::lock_guard lock(mutex_);
  if (claims_.empty() || !dispatch_ || !snapshot_.prepared ||
      snapshot_.submitted || completion_waited_)
    execution_invariant_fault();
  dispatch_.submit();
  snapshot_.submitted = true;
}

void SingleGpuExecutionAuthority::complete() noexcept {
  wait_for_completion();
  settle_completed();
}

void SingleGpuExecutionAuthority::wait_for_completion() noexcept {
  std::lock_guard lock(mutex_);
  if (claims_.empty() || !dispatch_ || !snapshot_.prepared ||
      !snapshot_.submitted || completion_waited_)
    execution_invariant_fault();
  dispatch_.complete();
  completion_waited_ = true;
}

void SingleGpuExecutionAuthority::settle_completed() noexcept {
  SingleGpuGemmSelector *selector = nullptr;
  {
    std::lock_guard lock(mutex_);
    if (claims_.empty() || dispatch_ || !snapshot_.prepared ||
        !snapshot_.submitted || !completion_waited_)
      execution_invariant_fault();
    settling_claims_.clear();
    claims_.swap(settling_claims_);
    settling_ = true;
    selector = selector_;
    selector_ = nullptr;
    completion_waited_ = false;
    snapshot_.prepared = false;
    snapshot_.submitted = false;
    if (snapshot_.completed == std::numeric_limits<std::uint64_t>::max())
      execution_invariant_fault();
    ++snapshot_.completed;
  }
  for (auto &claim : settling_claims_)
    dependencies_.accept_compute(claim.complete());
  if (selector)
    selector->accept_completion();
  {
    std::lock_guard lock(mutex_);
    settling_claims_.clear();
    settling_ = false;
  }
}

PreparedSingleGpuFloat32Dispatch *
SingleGpuExecutionAuthority::prepared_dispatch_for_batch() noexcept {
  std::lock_guard lock(mutex_);
  if (claims_.empty() || !dispatch_ || !snapshot_.prepared ||
      snapshot_.submitted)
    execution_invariant_fault();
  snapshot_.submitted = true;
  return &dispatch_;
}

void SingleGpuExecutionAuthority::
    complete_precompleted_batch_dispatch() noexcept {
  {
    std::lock_guard lock(mutex_);
    if (claims_.empty() || dispatch_ || !snapshot_.prepared ||
        !snapshot_.submitted || completion_waited_)
      execution_invariant_fault();
    completion_waited_ = true;
  }
  settle_completed();
}

void SingleGpuExecutionAuthority::cancel_before_submission() noexcept {
  SingleGpuGemmSelector *selector = nullptr;
  {
    std::lock_guard lock(mutex_);
    if (claims_.empty() || !dispatch_ || !snapshot_.prepared ||
        snapshot_.submitted || completion_waited_)
      execution_invariant_fault();
    dispatch_.cancel_before_submission();
    settling_claims_.clear();
    claims_.swap(settling_claims_);
    settling_ = true;
    selector = selector_;
    selector_ = nullptr;
    snapshot_.prepared = false;
    if (snapshot_.cancelled_before_submission ==
        std::numeric_limits<std::uint64_t>::max())
      execution_invariant_fault();
    ++snapshot_.cancelled_before_submission;
  }
  for (std::size_t index = 0; index < settling_claims_.size(); ++index) {
    const auto identity = settling_claims_[index].identity();
    bool first_for_request = true;
    for (std::size_t prior = 0; prior < index; ++prior) {
      const auto prior_identity = settling_claims_[prior].identity();
      if (prior_identity.request == identity.request &&
          prior_identity.request_epoch == identity.request_epoch) {
        first_for_request = false;
        break;
      }
    }
    if (first_for_request &&
        !dependencies_.cancel(identity.request, identity.request_epoch))
      execution_invariant_fault();
  }
  for (auto &claim : settling_claims_)
    dependencies_.accept_compute(claim.complete());
  if (selector)
    selector->discard_for_shutdown();
  {
    std::lock_guard lock(mutex_);
    settling_claims_.clear();
    settling_ = false;
  }
}

SingleGpuExecutionAuthoritySnapshot
SingleGpuExecutionAuthority::snapshot() const noexcept {
  std::lock_guard lock(mutex_);
  return snapshot_;
}

} // namespace vulformer

#endif
