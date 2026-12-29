#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/physical_operation/vulkan_invocation_layout.hpp"

#include "execution/vulkan_provider/quantized_vulkan_device_representation.hpp"
#include "execution/vulkan_provider/scheduler_visible_vulkan_transfer.hpp"
#include "execution/vulkan_provider/single_gpu_gemm_selector.hpp"
#include "execution/vulkan_provider/vulkan_activation_storage.hpp"
#include "execution/vulkan_provider/vulkan_invocation_operands.hpp"
#include "gemm_backend.hpp"
#include "model.hpp"
#include "vulkan_dispatch.hpp"
#include "vulkan_runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

namespace vulformer {

namespace relocation {
// Split a validated disjoint copy into regions of the same command.
void append_copy_regions(vk::BufferCopy copy, bool intel, std::vector<vk::BufferCopy> &regions);
} // namespace relocation

struct SingleGpuFloat32RmsNormSpec {
  // Input, output and weight are invocation operands, including layer-constant
  // weights. The aligned frame stride is owned by the existing workspace plan.
  static constexpr std::size_t argument_bytes =
      VulkanInvocationFrameLayout::normalization_bytes;
  static constexpr std::size_t descriptor_count =
      VulkanInvocationFrameLayout::normalization_operands;
  struct Member {
    VulkanBufferSlice input;
    VulkanBufferSlice output;
    std::size_t packed_row_begin = 0;
    std::size_t packed_row_end = 0;
  };

  VulkanBufferSlice input;
  VulkanBufferSlice weight;
  VulkanBufferSlice output;
  std::size_t packed_rows = 0;
  std::size_t width = 0;
  float epsilon = 0.0f;
  RmsNormWeightKind weight_kind = RmsNormWeightKind::Direct;
  VulkanDispatchCorrelation correlation;
  std::vector<Member> members;
  bool gather_members = true;
  bool scatter_members = true;
  VulkanActivationKernelBinding activation;
  // A selected prefix of a wider projection retains its source row stride.
  // Zero selects compact input rows; normalized output is always compact.
  std::size_t input_row_stride_elements = 0;
  // The primary publishes the current frame here before the norm secondary.
  std::optional<VulkanBufferSlice> invocation_root;
  // Consecutive norm rows may form a group with one weight row per stream.
  // Packed member boundaries must retain complete groups.
  std::size_t weight_rows = 1;
};

// Selects one lowest-index maximum from each contiguous Float32 row and writes
// only its token index. This is the common device-side greedy-selection owner;
// service policy decides whether complete logits must still reach the host.
struct SingleGpuFloat32ArgmaxSpec {
  VulkanBufferSlice input;
  VulkanBufferSlice output;
  std::size_t rows = 0;
  std::size_t width = 0;
  VulkanDispatchCorrelation correlation;
  std::optional<VulkanBufferSlice> invocation_root;
  // Optional GSP mask ABI. Both operands are present together; ordinary
  // two-port greedy calls preserve their unmasked specialization.
  std::optional<VulkanBufferSlice> sampling_parameters;
  std::optional<VulkanBufferSlice> suppression_masks;
  // Rank only this prefix and return the invalid index on a nonfinite score.
  // Some callers must also validate logits after the eligible prefix.
  std::size_t finite_prefix_columns = 0;
  bool validate_full_row = false;
  // Optional target verification inputs. Bit 31 of each result marks
  // equality with the next input token. The last row has no comparison.
  std::optional<VulkanBufferSlice> verification_tokens;
  // Device feedback for the next draft contains the token without match bits.
  std::optional<VulkanBufferSlice> verification_feedback;
  std::optional<VulkanBufferSlice> finite_suppression_mask;
};

// Exact integer selection from prepared candidate masses and CPU raw64 draws.
// Each row has width entries (zero mass is filtered), ordered candidate IDs,
// one draw, and a two-U32 result [token,status]. Status0 means total in1..2^63;
// invalid mass rows yield status1 and UINT32_MAX, for diagnosed host rejection.
// All storage belongs to the caller's initialized argument/workspace owners.
struct SingleGpuIntegerSamplingCdfSpec {
  VulkanBufferSlice masses;
  VulkanBufferSlice candidates;
  VulkanBufferSlice draws;
  VulkanBufferSlice output;
  std::size_t rows = 0;
  std::size_t width = 0;
  VulkanDispatchCorrelation correlation;
  std::optional<VulkanBufferSlice> invocation_root;
};

// Prepare FP32 stable weights as integer masses and identity candidate IDs.
// Per-row parameters follow the eight-word GSP ABI; peaks come from canonical
// argmax, without a host read. All outputs are caller-owned initialized space.
inline constexpr std::size_t kVulkanSamplingParameterWords = 8;

struct SingleGpuSamplingMassSpec {
  VulkanBufferSlice logits;
  VulkanBufferSlice peaks;
  VulkanBufferSlice parameters;
  VulkanBufferSlice masses;
  VulkanBufferSlice candidates;
  std::size_t rows = 0;
  std::size_t width = 0;
  VulkanDispatchCorrelation correlation;
  std::optional<VulkanBufferSlice> invocation_root;
  std::optional<VulkanBufferSlice> suppression_masks;
  // The prior stable-ordering phase already populated candidate IDs.
  bool ordered_candidates = false;
};

enum class SingleGpuSamplingRadixPhase { Histogram, Prefix, Scatter };

// Immutable physical layout for one sampling row in an initialized arena.
// Radix owns A/histogram/B first; mass preparation may then overwrite A and
// histogram together, while B remains the candidate-ID input to the CDF.
class SingleGpuSamplingScratchLayout final {
public:
  enum class Role { IndexA, Histogram, IndexB, Masses };
  explicit SingleGpuSamplingScratchLayout(std::size_t vocabulary_size);
  std::size_t byte_size() const noexcept { return byte_size_; }
  VulkanBufferSlice view(const VulkanBufferSlice &backing, Role role) const;

private:
  const std::size_t width_;
  const std::size_t histogram_words_;
  const std::size_t byte_size_;
};

// Immutable operation recipe, borrowing caller-initialized scratch. Four byte
// passes use A/B alternately and leave the final permutation in index_b.
// Histogram capacity is rows*ceil(width/256)*256 U32 counters, reused per byte.
struct SingleGpuSamplingRadixSpec {
  VulkanBufferSlice logits;
  VulkanBufferSlice parameters;
  VulkanBufferSlice index_a;
  VulkanBufferSlice index_b;
  VulkanBufferSlice histogram;
  std::size_t rows = 0;
  std::size_t width = 0;
  VulkanDispatchCorrelation correlation;
  std::optional<VulkanBufferSlice> invocation_root;
  std::optional<VulkanBufferSlice> suppression_masks;
};

// In-place integer nucleus mask over already ordered masses. This neither
// generates a draw nor accepts a token; the following CDF owns selection.
struct SingleGpuSamplingNucleusSpec {
  VulkanBufferSlice masses;
  VulkanBufferSlice parameters;
  std::size_t rows = 0;
  std::size_t width = 0;
  VulkanDispatchCorrelation correlation;
  std::optional<VulkanBufferSlice> invocation_root;
};

// Describes one logical binary-elementwise member inside a packed physical
// dispatch; preparation owns the exact pack and unpack ranges.
struct SingleGpuFloat32BinaryMember {
  VulkanBufferSlice left;
  VulkanBufferSlice right;
  VulkanBufferSlice output;
  std::size_t element_begin = 0;
  std::size_t element_end = 0;
};

// One exact device-local transfer, mirrored exchange or in-place rotation.
// Source and destination have the same nonzero byte extent. A rotation uses
// exact aliasing and the caller's disjoint, precharged boundary scratch.
struct SingleGpuFloat32DeviceCopy {
  VulkanBufferSlice source;
  VulkanBufferSlice destination;
  bool reverse_exchange = false;
  std::size_t rotation_left_bytes = 0;
};

struct SingleGpuFloat32ResidualAddSpec {
  static constexpr std::size_t descriptor_count = 3;
  VulkanBufferSlice lhs;
  VulkanBufferSlice rhs;
  VulkanBufferSlice output;
  std::size_t packed_rows = 0;
  std::size_t width = 0;
  VulkanDispatchCorrelation correlation;
  std::vector<SingleGpuFloat32BinaryMember> members;
  bool gather_members = true;
  bool scatter_members = true;
  bool gather_left_members = true;
  VulkanActivationKernelBinding activation;
  // Expert sums retain F32 until this residual consumes them.
  bool rhs_float32 = false;
  std::optional<VulkanBufferSlice> invocation_root;
};

// Describes one structurally adjacent residual add and RMSNorm. The physical
// operation retains both logical outputs so downstream graph ownership stays
// identical to the two-dispatch form.
struct SingleGpuFloat32ResidualRmsNormSpec {
  static constexpr std::size_t argument_bytes = 6 * sizeof(vk::DeviceAddress);
  VulkanBufferSlice lhs;
  VulkanBufferSlice rhs;
  VulkanBufferSlice weight;
  VulkanBufferSlice residual_output;
  VulkanBufferSlice norm_output;
  std::size_t rows = 0;
  std::size_t width = 0;
  float epsilon = 0.0f;
  RmsNormWeightKind weight_kind = RmsNormWeightKind::Direct;
  VulkanDispatchCorrelation correlation;
  VulkanActivationKernelBinding activation;
  std::optional<VulkanBufferSlice> invocation_root;
};

struct SingleGpuFloat32SiluMultiplySpec {
  static constexpr std::size_t descriptor_count = 3;
  VulkanBufferSlice gate;
  VulkanBufferSlice up;
  VulkanBufferSlice output;
  std::size_t element_count = 0;
  VulkanDispatchCorrelation correlation;
  std::vector<SingleGpuFloat32BinaryMember> members;
  // Leaves the retained primary unencoded until the selected execution path
  // records this immutable body; resource acquisition remains eager.
  bool defer_initial_command_recording = false;
  VulkanActivationKernelBinding activation;
  std::optional<VulkanBufferSlice> invocation_root;
};

struct SingleGpuFloat32ClippedSwiGluSpec {
  VulkanBufferSlice gate;
  VulkanBufferSlice up;
  VulkanBufferSlice output;
  std::size_t element_count = 0;
  float limit = 0.0f;
  VulkanDispatchCorrelation correlation;
  VulkanActivationKernelBinding activation;
  std::optional<VulkanBufferSlice> invocation_root;
};

using SingleGpuFloat32GeluMultiplySpec = SingleGpuFloat32SiluMultiplySpec;

enum class SingleGpuFloat32GatedActivationKind {
  SiluMultiply,
  GeluMultiply,
  ClippedSwiGlu,
};

// Consumes choice-major gate/up projection rows, interleaved or split into
// halves, without gathering separate arrays. Row strides compose with
// grouped packed GEMM output and later grouped down projection storage.
struct SingleGpuFloat32GroupedGateActivationSpec {
  VulkanBufferSlice combined;
  VulkanBufferSlice output;
  std::size_t rows = 0;
  std::size_t width = 0;
  std::size_t combined_row_stride_elements = 0;
  std::size_t output_row_stride_elements = 0;
  SingleGpuFloat32GatedActivationKind kind =
      SingleGpuFloat32GatedActivationKind::SiluMultiply;
  float clipped_swiglu_limit = 0.0f;
  VulkanDispatchCorrelation correlation;
  VulkanActivationKernelBinding activation;
  // True selects [gate0, up0, gate1, up1, ...] within each row; false
  // selects adjacent complete gate and up halves. Row padding is unchanged.
  bool interleaved = false;
  std::optional<VulkanBufferSlice> invocation_root;
};

// Describes one logical unary member packed into a cohort-major physical
// range. The unary owner performs both copies in the same retained command.
struct SingleGpuFloat32UnaryMember {
  VulkanBufferSlice input;
  VulkanBufferSlice output;
  std::size_t element_begin = 0;
  std::size_t element_end = 0;
};

// Multiplies contiguous activation rows by sigmoid of strided projected
// gates. No expanded gate tensor is materialized; exact input/output aliasing
// is valid, while gates remain immutable through all row consumers.
struct SingleGpuFloat32RowSigmoidMultiplySpec {
  VulkanBufferSlice input;
  VulkanBufferSlice gates;
  VulkanBufferSlice output;
  std::size_t rows = 0;
  std::size_t width = 0;
  VulkanDispatchCorrelation correlation;
  VulkanActivationKernelBinding activation;
  std::optional<VulkanBufferSlice> invocation_root;
  // Defaults broadcast one scalar per row. Fused Q/gate projections use
  // row stride 2*head_dimension and column stride 1, without a gate copy.
  std::size_t gate_row_stride_elements = 1;
  std::size_t gate_column_stride_elements = 0;
};

// These values are the common unary shader operation ABI.
enum class SingleGpuFloat32UnaryKind {
  Scale = 0, Softcap = 1, Silu = 2, GeluPytorchTanh = 3
};

struct SingleGpuFloat32UnarySpec {
  static constexpr std::size_t descriptor_count = 2;
  // Exact touched input/output envelopes, including stride gaps, resolved by
  // the same owner that validates and prepares the operation. No storage or
  // invocation frame is accessed by this geometry-only query.
  std::array<std::size_t, 2> operand_bytes() const;
  VulkanBufferSlice input;
  VulkanBufferSlice output;
  std::size_t element_count = 0;
  SingleGpuFloat32UnaryKind kind = SingleGpuFloat32UnaryKind::Scale;
  float parameter = 0.0f;
  VulkanDispatchCorrelation correlation;
  // Leaves the retained primary unencoded until the selected execution path
  // records this immutable body; resource acquisition remains eager.
  bool defer_initial_command_recording = false;
  VulkanActivationKernelBinding activation;
  std::vector<SingleGpuFloat32UnaryMember> members;
  bool gather_members = true;
  bool scatter_members = true;
  std::optional<VulkanBufferSlice> invocation_root;
  // Zero keeps contiguous unary indexing. Otherwise element_count contains
  // complete rows of row_width elements; zero strides mean row_width.
  // Strided copies use Scale(1) through this same parameterized operation.
  std::size_t row_width = 0;
  std::size_t input_row_stride_elements = 0;
  std::size_t output_row_stride_elements = 0;
};

struct SingleGpuFloat32SplitHalfRopeSpec {
  static constexpr std::size_t descriptor_count = 6;
  static constexpr std::size_t argument_bytes = 6 * 2 * sizeof(std::uint32_t);
  VulkanBufferSlice query;
  VulkanBufferSlice key;
  VulkanBufferSlice cosine;
  VulkanBufferSlice sine;
  VulkanBufferSlice query_output;
  VulkanBufferSlice key_output;
  std::size_t rows = 0;
  std::size_t query_heads = 0;
  std::size_t kv_heads = 0;
  std::size_t head_dimension = 0;
  std::size_t rotary_dimension = 0;
  std::size_t position_begin = 0;
  VulkanDispatchCorrelation correlation;
  // Shared-KV layers rotate only Q; their K/V already resides in the mapped
  // physical page and must not be recomputed for the semantic layer.
  bool process_key = true;
  VulkanActivationKernelBinding activation;
  // A physical request cohort concatenates activation rows while reusing one
  // identical position range. Zero retains the ordinary one-range behavior.
  std::size_t position_rows = 0;
  std::size_t packed_members = 0;
  // Current operand roots use the existing exclusive coherent invocation bank.
  std::optional<VulkanBufferSlice> invocation_arguments;
  // Shared publication cell; the primary selects this invocation frame.
  std::optional<VulkanBufferSlice> invocation_root;
  // Zero retains full-head half pairing. An explicit even prefix pairs
  // within that prefix and leaves every suffix coordinate unchanged.
  std::size_t split_half_pairing_span = 0;
};

using SingleGpuFloat32InterleavedRopeSpec = SingleGpuFloat32SplitHalfRopeSpec;

// The constrained decode program binds the complete RoPE table once and
// reads each request's current position from its coherent parameter row.
struct SingleGpuFloat32CompiledRopeSpec {
  static constexpr std::size_t descriptor_count =
      VulkanInvocationFrameLayout::compiled_rope_operands;
  static constexpr std::size_t argument_bytes =
      VulkanInvocationFrameLayout::compiled_rope_bytes;
  VulkanBufferSlice query;
  VulkanBufferSlice key;
  VulkanBufferSlice cosine;
  VulkanBufferSlice sine;
  VulkanBufferSlice parameters;
  VulkanBufferSlice query_output;
  VulkanBufferSlice key_output;
  std::size_t rows = 0;
  std::size_t query_heads = 0;
  std::size_t kv_heads = 0;
  std::size_t head_dimension = 0;
  std::size_t rotary_dimension = 0;
  std::size_t position_capacity = 0;
  std::size_t parameter_stride = 4;
  VulkanDispatchCorrelation correlation;
  // Shared-KV layers rotate only Q. Their mapped physical owner has already
  // produced and rotated K, so the compiled command must not read or write the
  // semantic layer's otherwise absent K range.
  bool process_key = true;
  // Input slices may begin at a head's selected column range. Zero strides
  // preserve ordinary compact heads; outputs always contain compact heads.
  // This lets retained projection tails use the same rotary arithmetic without
  // gathering raw Q or fused K/V projections on each generation.
  std::size_t query_input_head_stride_elements = 0;
  std::size_t key_input_head_stride_elements = 0;
  // One mapped position record per request; consecutive rows use start + row.
  std::size_t rows_per_request = 1;
  VulkanActivationKernelBinding activation;
  // Word within each parameter record containing the start position. The
  // ordinary compiled program uses word 2; retained banks use their row map.
  std::size_t position_word = 2;
  // Shared publication cell; the primary selects this invocation frame.
  std::optional<VulkanBufferSlice> invocation_root;
  std::size_t split_half_pairing_span = 0;
  // Optional exact step end for every physical query row. Short and long
  // cosine/sine segments each contain position_capacity * rotary_dimension/2
  // values. The source threshold is strict: end > original context selects
  // long.
  std::optional<VulkanBufferSlice> sequence_ends;
  std::size_t original_context_length = 0;
  // Query-only split-half callers supply one inverse frequency per pair
  // through the cosine and sine operands instead of any position table.
  bool use_inverse_frequencies = false;
};

enum class SingleGpuCompactMlaQueryRopeLayout {
  Interleaved,
  SplitHalf,
};

// Extracts and rotates the projected query's rotary tail entirely on the
// selected device. V2 and V3 share the same input pairs but require distinct
// output layouts; cosine/sine values are supplied by their model semantics.
struct SingleGpuCompactMlaQueryRopeSpec {
  VulkanBufferSlice query;
  VulkanBufferSlice cosine;
  VulkanBufferSlice sine;
  VulkanBufferSlice output;
  std::size_t rows = 0;
  std::size_t heads = 0;
  std::size_t nonrotary_width = 0;
  std::size_t rotary_width = 0;
  std::size_t position_begin = 0;
  SingleGpuCompactMlaQueryRopeLayout layout =
      SingleGpuCompactMlaQueryRopeLayout::Interleaved;
  VulkanDispatchCorrelation correlation;
  // Caller owns this frame through submission and completion, as for ordinary RoPE.
  static constexpr std::size_t argument_bytes = 32;
  VulkanBufferSlice invocation_arguments;
  std::optional<VulkanBufferSlice> invocation_root;
};

struct SingleGpuFloat32TokenEmbeddingGatherSpec {
  static constexpr std::size_t argument_bytes =
      VulkanInvocationFrameLayout::embedding_bytes;
  VulkanBufferSlice token_ids;
  VulkanBufferSlice embedding;
  VulkanBufferSlice output;
  std::size_t rows = 0;
  std::size_t vocabulary_size = 0;
  std::size_t hidden_width = 0;
  std::span<const std::uint32_t> authenticated_token_ids;
  VulkanDispatchCorrelation correlation;
  // Zero selects the ordinary contiguous table layout.  A nonzero row stride
  // and column offset expose a checked column slice without copying the
  // immutable embedding table.
  std::size_t embedding_row_stride = 0;
  std::size_t embedding_column_offset = 0;
  PhysicalGemmWeightFormat embedding_format = PhysicalGemmWeightFormat::Float32;
  VulkanActivationKernelBinding activation;
  // The same group-major layout and scale used by retained packed gathers.
  // Zero keeps ordinary row-major output.
  std::size_t output_group_width = 0;
  float output_scale = 1.0f;
  // Primary publication selects the current frame for the retained body.
  std::optional<VulkanBufferSlice> invocation_root;
  // The caller orders a bounded GPU selector before this gather and consumes
  // its validity result before publishing any token.
  bool device_selected_tokens = false;
};

struct SingleGpuFloat32RoutedMoeSpec {
  VulkanBufferSlice router_input;
  VulkanBufferSlice expert_input;
  VulkanBufferSlice router;
  VulkanBufferSlice router_scale;
  VulkanBufferSlice expert_scale;
  VulkanBufferSlice gate;
  VulkanBufferSlice up;
  VulkanBufferSlice down;
  VulkanBufferSlice router_bias;
  VulkanBufferSlice gate_bias;
  VulkanBufferSlice up_bias;
  VulkanBufferSlice down_bias;
  VulkanBufferSlice output;
  std::size_t rows = 0;
  std::size_t hidden_width = 0;
  std::size_t intermediate_width = 0;
  std::size_t expert_count = 0;
  std::size_t active_expert_count = 0;
  bool normalize_selected = true;
  bool normalize_router_input = false;
  bool apply_router_scale = false;
  bool apply_expert_scale = false;
  bool gelu_activation = false;
  bool swiglu_activation = false;
  bool apply_bias = false;
  float router_normalization_epsilon = 0.0f;
  float router_input_multiplier = 1.0f;
  float swiglu_limit = 0.0f;
  VulkanDispatchCorrelation correlation;
  VulkanActivationKernelBinding activation;
  // Mirrors selection's post-normalization scalar before weighted merge.
  float routed_scaling_factor = 1.0f;
  // The caller owns this coherent frame through the covering GPU completion.
  // The sealed table is shared by the device and is never rewritten here.
  VulkanBufferSlice invocation_arguments;
  std::optional<VulkanBufferSlice> invocation_root;
};

// A4.2 retains route selection on the selected Vulkan runtime while exposing
// only the compact selected identities and weights to the architecture-owned
// expert grouping continuation.
enum class SingleGpuFloat32RouterLogitSource { ProjectInput, PreparedLogits };

struct SingleGpuFloat32ExpertRouteSelectSpec {
  VulkanBufferSlice router_input;
  VulkanBufferSlice router;
  VulkanBufferSlice router_scale;
  VulkanBufferSlice expert_scale;
  VulkanBufferSlice router_bias;
  VulkanBufferSlice selected_experts;
  VulkanBufferSlice selected_weights;
  VulkanBufferSlice router_logits;
  std::size_t rows = 0;
  std::size_t hidden_width = 0;
  std::size_t expert_count = 0;
  std::size_t active_expert_count = 0;
  bool normalize_selected = true;
  bool normalize_router_input = false;
  bool apply_router_scale = false;
  bool apply_expert_scale = false;
  bool apply_bias = false;
  float router_normalization_epsilon = 0.0f;
  float router_input_multiplier = 1.0f;
  VulkanDispatchCorrelation correlation;
  VulkanActivationKernelBinding activation;
  // PreparedLogits borrows the producer's retained Float32 logit range; queue
  // dependencies must make its writes visible before this selection executes.
  SingleGpuFloat32RouterLogitSource logit_source =
      SingleGpuFloat32RouterLogitSource::ProjectInput;
  // Applied once after normalization and any per-expert scale, without
  // changing selected IDs or the logits consumed by later diagnostics.
  float routed_scaling_factor = 1.0f;
  std::optional<VulkanBufferSlice> invocation_root;
};

// Reorders selected activation rows into stable expert-major ranges without
// exposing route identities to the host. Each expert receives the exact
// rows*active capacity; expert_row_counts limits later device-side consumers,
// while compact_choice_rows preserves the architecture-visible scatter slot.
struct SingleGpuFloat32ExpertRouteCompactSpec {
  VulkanBufferSlice input;
  VulkanBufferSlice selected_experts;
  VulkanBufferSlice compact_input;
  VulkanBufferSlice compact_choice_rows;
  VulkanBufferSlice expert_row_counts;
  std::size_t rows = 0;
  std::size_t hidden_width = 0;
  std::size_t expert_count = 0;
  std::size_t active_expert_count = 0;
  VulkanDispatchCorrelation correlation;
  VulkanActivationKernelBinding activation;
};

// Restores one expert's compact down-projection prefix to the selector's
// original logical-choice slots. The device count limits the written prefix;
// inactive contribution slots remain owned by other expert scatters.
struct SingleGpuFloat32ExpertRouteScatterSpec {
  VulkanBufferSlice compact_output;
  VulkanBufferSlice compact_choice_rows;
  VulkanBufferSlice expert_row_counts;
  VulkanBufferSlice contributions;
  std::size_t row_capacity = 0;
  std::size_t hidden_width = 0;
  std::size_t count_index = 0;
  VulkanDispatchCorrelation correlation;
  VulkanActivationKernelBinding activation;
};

// Merges already routed expert contributions without returning hidden-width
// rows to the host. Each output element accumulates selected slots in the
// architecture-visible order retained by the route selector.
struct SingleGpuFloat32ExpertContributionMergeSpec {
  VulkanBufferSlice contributions;
  VulkanBufferSlice selected_weights;
  VulkanBufferSlice output;
  std::size_t rows = 0;
  std::size_t hidden_width = 0;
  std::size_t active_expert_count = 0;
  VulkanDispatchCorrelation correlation;
  VulkanActivationKernelBinding activation;
  std::optional<VulkanBufferSlice> invocation_root;
};

class PreparedSingleGpuFloat32Dispatch;
class PreparedSingleGpuTransformerGemm;
class PreparedVulkanKvCandidateWrite;
class PreparedSingleGpuFutureTokenUpload;
struct SingleGpuQuantizedTokenEmbeddingGatherSpec;

class SingleGpuTokenUploadAuthority {
public:
  SingleGpuTokenUploadAuthority() noexcept = default;
  SingleGpuTokenUploadAuthority(const SingleGpuTokenUploadAuthority &) = delete;
  SingleGpuTokenUploadAuthority &
  operator=(const SingleGpuTokenUploadAuthority &) = delete;
  SingleGpuTokenUploadAuthority(SingleGpuTokenUploadAuthority &&) noexcept =
      default;
  SingleGpuTokenUploadAuthority &
  operator=(SingleGpuTokenUploadAuthority &&) noexcept = default;
  // Bind another read of the same completed upload within this request/unit.
  // The caller keeps the token destination immutable until all readers settle.
  SingleGpuTokenUploadAuthority
  for_consumer(VulkanDispatchCorrelation correlation) const;
  explicit operator bool() const noexcept;

private:
  std::shared_ptr<VulkanRuntime> runtime_;
  std::shared_ptr<const TensorStorage> source_storage_;
  std::shared_ptr<const TensorStorage> destination_storage_;
  VulkanBufferSlice destination_;
  std::vector<std::uint32_t> token_ids_;
  VulkanDispatchCorrelation consumer_correlation_;
  std::uint64_t transfer_semantic_identity_ = 0;
  std::uint64_t transfer_operation_identity_ = 0;

  friend SingleGpuTokenUploadAuthority execute_single_gpu_token_upload_and_seal(
      PreparedVulkanTransfer, std::shared_ptr<VulkanRuntime>, VulkanBufferSlice,
      std::vector<std::uint32_t>, VulkanDispatchCorrelation, std::uint64_t,
      std::uint64_t);
  friend class PreparedSingleGpuFutureTokenUpload;
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_quantized_token_embedding_gather(
      SingleGpuQuantizedTokenEmbeddingGatherSpec, const VulkanBufferSlice *);
};

SingleGpuTokenUploadAuthority execute_single_gpu_token_upload_and_seal(
    PreparedVulkanTransfer transfer, std::shared_ptr<VulkanRuntime> runtime,
    VulkanBufferSlice destination, std::vector<std::uint32_t> token_ids,
    VulkanDispatchCorrelation consumer_correlation,
    std::uint64_t transfer_semantic_identity,
    std::uint64_t transfer_operation_identity);

// A prepared copy to a disjoint request-owned token bank. It knows the
// request/epoch and exact payload, but has no authority for the next unit
// until the scheduler supplies that unit's real operation identity. Submission
// may follow the predecessor command; an unused submitted copy is settled by
// this owner before its staging or destination can retire.
class PreparedSingleGpuFutureTokenUpload final {
public:
  PreparedSingleGpuFutureTokenUpload() = default;
  ~PreparedSingleGpuFutureTokenUpload();
  PreparedSingleGpuFutureTokenUpload(
      const PreparedSingleGpuFutureTokenUpload &) = delete;
  PreparedSingleGpuFutureTokenUpload &
  operator=(const PreparedSingleGpuFutureTokenUpload &) = delete;
  PreparedSingleGpuFutureTokenUpload(
      PreparedSingleGpuFutureTokenUpload &&) noexcept;
  PreparedSingleGpuFutureTokenUpload &
  operator=(PreparedSingleGpuFutureTokenUpload &&) noexcept;
  explicit operator bool() const noexcept;
  std::span<const std::uint32_t> token_ids() const noexcept {
    return token_ids_;
  }
  void submit_prepared() noexcept;
  SingleGpuTokenUploadAuthority
  bind_consumer(VulkanDispatchCorrelation correlation) &&;

private:
  void settle_pending() noexcept;
  std::optional<PreparedVulkanTransfer> pending_transfer_;
  std::vector<vk::CommandBuffer> command_scratch_;
  std::shared_ptr<VulkanRuntime> runtime_;
  std::shared_ptr<const TensorStorage> source_storage_;
  std::shared_ptr<const TensorStorage> destination_storage_;
  VulkanBufferSlice destination_;
  std::vector<std::uint32_t> token_ids_;
  std::uint64_t request_identity_ = 0;
  std::uint64_t request_epoch_ = 0;
  std::uint64_t transfer_semantic_identity_ = 0;
  std::uint64_t transfer_operation_identity_ = 0;

  friend PreparedSingleGpuFutureTokenUpload
  prepare_single_gpu_future_token_upload_and_retain(
      PreparedVulkanTransfer, std::shared_ptr<VulkanRuntime>, VulkanBufferSlice,
      std::vector<std::uint32_t>, std::uint64_t, std::uint64_t, std::uint64_t,
      std::uint64_t);
};

PreparedSingleGpuFutureTokenUpload
prepare_single_gpu_future_token_upload_and_retain(
    PreparedVulkanTransfer transfer, std::shared_ptr<VulkanRuntime> runtime,
    VulkanBufferSlice destination, std::vector<std::uint32_t> token_ids,
    std::uint64_t request_identity, std::uint64_t request_epoch,
    std::uint64_t transfer_semantic_identity,
    std::uint64_t transfer_operation_identity);

struct SingleGpuQuantizedTokenEmbeddingGatherSpec {
  static constexpr std::size_t argument_bytes =
      VulkanInvocationFrameLayout::embedding_bytes;
  std::shared_ptr<VulkanRuntime> runtime;
  QuantizedVulkanSourceAuthority source;
  QuantizedVulkanResidentAuthority resident;
  SingleGpuTokenUploadAuthority token_upload;
  VulkanBufferSlice output;
  std::size_t rows = 0;
  std::size_t vocabulary_size = 0;
  std::size_t hidden_width = 0;
  VulkanDispatchCorrelation correlation;
  // Zero preserves ordinary row-major output.  A proper divisor groups the
  // source columns and writes [group][row][column] without an extra copy.
  std::size_t output_group_width = 0;
  VulkanActivationKernelBinding activation;
  // Applies architecture-owned embedding scaling before the Float32 result
  // is stored. The completed decode graph thereby retains one producer
  // dispatch for Gemma without adding a family-specific shader or copy.
  float output_scale = 1.0f;
  // A persistently mapped coherent parameter buffer may replace the completed
  // upload authority for retained decode programs. The caller owns host-write
  // visibility before submission and supplies the exact validated token IDs.
  std::optional<VulkanBufferSlice> direct_token_ids;
  std::vector<std::uint32_t> authenticated_token_ids;
  // Primary publication selects the current frame for the retained body.
  std::optional<VulkanBufferSlice> invocation_root;
  // Mutually exclusive with uploaded or host-authenticated token IDs.
  bool device_selected_tokens = false;
};

struct SingleGpuFloat32GemmSpec {
  static constexpr std::size_t descriptor_count(bool with_bias = false) {
    return with_bias ? 4 : 3;
  }
  struct Member {
    VulkanBufferSlice input;
    VulkanBufferSlice output;
    std::size_t packed_row_begin = 0;
    std::size_t packed_row_end = 0;
  };

  VulkanBufferSlice input;
  VulkanBufferSlice weight;
  std::optional<VulkanBufferSlice> bias;
  VulkanBufferSlice output;
  std::size_t packed_rows = 0;
  std::size_t k = 0;
  std::size_t n = 0;
  std::size_t n_begin = 0;
  std::size_t n_end = 0;
  std::vector<Member> members;
  VulkanDispatchCorrelation correlation;
  PhysicalGemmWeightFormat weight_format = PhysicalGemmWeightFormat::Float32;
  VulkanActivationKernelBinding activation;
  std::optional<VulkanBufferSlice> invocation_root;
  // Device assistant GEMMs share each BF16 load across a wider ready row tile.
  std::uint32_t bf16_rows_per_group = 2;
};

struct SingleGpuFloat32DispatchObservation {
  VulkanKernelId kernel = VulkanKernelId::Float32RmsNorm;
  std::vector<VulkanBufferSlice> inputs;
  std::vector<VulkanBufferSlice> outputs;
  std::size_t descriptor_sets = 0;
  std::size_t descriptors = 0;
  std::size_t physical_claims = 0;
  std::size_t packed_members = 0;
  bool timestamp_query_reserved = false;
  bool execution_authority_active = false;
  // The physical packed stage derives its converted input directly from two
  // SiLU operands.  Sequence validation uses this semantic fact separately
  // from the list of materialized Float32 outputs.
  bool fused_silu_int16_input = false;
  std::size_t additional_timestamp_query_pairs = 0;
  bool shared_fixed_descriptor_table = false;
};

class PreparedSingleGpuFloat32Dispatch;

namespace detail {

// Backend operation owners retain BDA operand storage and a shader body in
// the common Float32 dispatch lifecycle. Arithmetic and operand roles remain
// with the caller; this mechanism prepares commands without descriptor sets.
struct SingleGpuFloat32InternalShaderDispatchSpec {
  std::shared_ptr<VulkanRuntime> runtime;
  std::span<const std::uint32_t> shader_words;
  std::vector<VulkanBufferSlice> operands;
  std::span<const std::byte> push_constants;
  VulkanKernelId kernel = VulkanKernelId::PreparedFloat32Gemm;
  VulkanDispatchWorkgroups groups;
  VulkanDispatchCorrelation correlation;
  VulkanDeviceWorkload workload;
  VulkanComputePipelineVariant pipeline_variant =
      VulkanComputePipelineVariant::Canonical;
  SingleGpuFloat32DispatchObservation observation;
};

// Borrowed BDA frame metadata; spans live through preparation only. The
// prepared dispatch retains current operands and the caller-owned frame.
class SingleGpuFloat32InternalShaderInvocation final {
public:
  const VulkanBufferSlice bank;
  const std::span<const VulkanInvocationOperand> operands;
  const VulkanComputePipelineVariant pipeline_variant;
  const std::span<const std::uint32_t> shader_words;
  const std::size_t argument_push_offset;
  const std::optional<VulkanBufferSlice> invocation_root = {};
};

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_internal_shader(
    const SingleGpuFloat32InternalShaderDispatchSpec &spec,
    const SingleGpuFloat32InternalShaderInvocation *invocation = nullptr);

} // namespace detail

class RetainedSingleGpuFloat32Program;
class SingleGpuTransformerRetainedDecodeCommands;

struct VulkanCommandRecordingCohort {
  std::uint32_t rows;
  // Compiled RoPE uses per-request positions for uniform members and
  // per-row positions for mixed widths.
  std::uint32_t rows_per_request;
  bool operator==(const VulkanCommandRecordingCohort &) const = default;
};

class PreparedSingleGpuFloat32Dispatch {
public:
  class Impl;
  explicit PreparedSingleGpuFloat32Dispatch(std::unique_ptr<Impl>) noexcept;
  PreparedSingleGpuFloat32Dispatch() noexcept;
  PreparedSingleGpuFloat32Dispatch(const PreparedSingleGpuFloat32Dispatch &) =
      delete;
  PreparedSingleGpuFloat32Dispatch &
  operator=(const PreparedSingleGpuFloat32Dispatch &) = delete;
  PreparedSingleGpuFloat32Dispatch(
      PreparedSingleGpuFloat32Dispatch &&) noexcept;
  PreparedSingleGpuFloat32Dispatch &
  operator=(PreparedSingleGpuFloat32Dispatch &&) noexcept;
  ~PreparedSingleGpuFloat32Dispatch();

  explicit operator bool() const noexcept;
  const VulkanRecordedDispatch &record() const noexcept;
  const SingleGpuFloat32DispatchObservation &observation() const noexcept;
  bool uses_fixed_storage_table() const noexcept;
  bool retains_storage(std::uint64_t storage_identity) const noexcept;
  // Reports the selected shader ABI, not merely retention of a frame for
  // native descriptor-limit compatibility. Does not grant execution authority.
  bool uses_invocation_argument_bank() const noexcept;
  void suspend_execution_authority() noexcept;
  void resume_execution_authority() noexcept;
  // Restores deferred publication without encoding the unused local primary;
  // the immutable physical body will be recorded directly into a secondary.
  void resume_execution_authority_for_secondary_recording() noexcept;
  void submit() noexcept;
  void complete() noexcept;
  void cancel_before_submission() noexcept;
  // Adds diagnostic phase attribution before submission without changing the
  // prepared operation's semantic or execution identity.
  void set_transformer_stage(VulkanTransformerStage stage) noexcept;

  static VulkanQueueSubmissionIdentity
  submit_batch(std::span<PreparedSingleGpuFloat32Dispatch *> dispatches,
               std::vector<vk::CommandBuffer> &command_scratch) noexcept;
  // A batch issued with submit_batch can settle preceding queue work using
  // the same wait. Only request a proof when there is such a consumer.
  static VulkanQueueCompletionAuthority complete_batch(
      std::span<PreparedSingleGpuFloat32Dispatch *> dispatches,
      bool return_queue_completion = false) noexcept;
  static void complete_batch_covered(
      std::span<PreparedSingleGpuFloat32Dispatch *> dispatches,
      const VulkanQueueCompletionAuthority &completion) noexcept;

private:
  // The common phase owner may borrow command/fence state only while this
  // dispatch remains prepared; completion still consumes this exact owner.
  bool ready_for_composed_batch(
      const std::shared_ptr<VulkanRuntime> &runtime) const noexcept;
  std::shared_ptr<VulkanRuntime> runtime_for_composed_batch() const noexcept;
  // May encode a selected singleton; the caller must not hold the lane lock.
  vk::CommandBuffer command_for_composed_batch() const noexcept;
  VulkanRecordedCommandInventory
  command_inventory_for_composed_batch() const noexcept;
  void replay_into_composed_command(vk::CommandBuffer command) noexcept;
  void
  record_into_retained_composed_command(vk::CommandBuffer command) noexcept;
  // The retained owner supplies one executable compute secondary; its primary
  // keeps the invocation's current copies and external dependencies.
  void record_retained_compute(vk::CommandBuffer command) noexcept;
  void record_retained_compute_call(vk::CommandBuffer primary,
                                    vk::CommandBuffer secondary) noexcept;
  void adopt_retained_compute() noexcept;
  void adopt_retained_composed_command() noexcept;
  std::optional<SingleGpuRetainedFloat32CommandBinding>
  capture_retained_command_binding(bool compute_only = false) const;
  // Only the model-lifetime root is embedded in a prerecorded body.
  // Invocation frames, uploads, copies and query ranges stay in the primary.
  struct RootedComputeBody {
    std::shared_ptr<const VulkanComputePipelineResources> pipeline;
    SingleGpuRetainedFloat32CommandBinding binding;
    void set_cohort(VulkanCommandRecordingCohort cohort);
    void encode(vk::CommandBuffer command) const;
  };
  std::optional<RootedComputeBody> rooted_compute_body() const;
  bool matches_retained_compute_binding(
      const SingleGpuRetainedFloat32CommandBinding &binding) const noexcept;
  bool matches_retained_command_binding(
      const SingleGpuRetainedFloat32CommandBinding &binding) const noexcept;
  bool retained_composed_command_compatible() const noexcept;
  bool retained_composed_command_matches() const noexcept;
  bool has_invocation_arguments() const noexcept;
  vk::Fence fence_for_composed_batch() const noexcept;
  void reset_fence_for_composed_batch() noexcept;
  // Closes host access before the common owner acquires the queue authority.
  void mark_composed_batch_command_pending() noexcept;
  void mark_composed_batch_submitted(
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  // Transfers dispatch publication to a covering phase primary without
  // claiming that this operation's unused local primary was submitted.
  void mark_secondary_composed_batch_submitted(
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  void complete_composed_batch_without_wait() noexcept;
  void complete_secondary_composed_batch_without_wait() noexcept;
  void release_settled_resources() noexcept;
  std::unique_ptr<Impl> impl_;

  friend class RetainedSingleGpuFloat32Program;
  friend class SingleGpuTransformerRetainedDecodeCommands;
  friend class SingleGpuTransformerEvaluationCommandScratch;
  friend struct VulkanDispatchTestPeer;
  friend PreparedSingleGpuFloat32Dispatch
  detail::prepare_single_gpu_float32_internal_shader(
      const detail::SingleGpuFloat32InternalShaderDispatchSpec &,
      const detail::SingleGpuFloat32InternalShaderInvocation *);
  friend class SingleGpuResidentRootAuthority;
  friend class SingleGpuExecutionAuthority;
  friend class PreparedSingleGpuTransformerGemm;
  friend class SingleGpuRetainedCommandCache;
  friend class PreparedVulkanKvCandidateWrite;
  friend class PreparedSingleGpuPredecessorCohort;

  friend PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_rmsnorm(
      const SingleGpuFloat32RmsNormSpec &, const VulkanBufferSlice *,
      std::span<const VulkanBufferSlice>, std::span<const VulkanBufferSlice>);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_argmax(const SingleGpuFloat32ArgmaxSpec &,
                                    const VulkanBufferSlice *);
  friend bool can_prepare_single_gpu_float32_rmsnorm_batch(
      std::span<PreparedSingleGpuFloat32Dispatch *>);
  friend PreparedSingleGpuFloat32Dispatch
  try_prepare_single_gpu_float32_rmsnorm_batch(
      std::span<PreparedSingleGpuFloat32Dispatch *>,
      std::optional<VulkanBufferSlice>, bool, std::optional<VulkanBufferSlice>);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_residual_add(
      const SingleGpuFloat32ResidualAddSpec &, const VulkanBufferSlice *,
      std::span<const VulkanBufferSlice>, std::span<const VulkanBufferSlice>,
      std::span<const VulkanBufferSlice>);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_residual_rmsnorm(
      const SingleGpuFloat32ResidualRmsNormSpec &, const VulkanBufferSlice *,
      std::span<const VulkanBufferSlice>, std::span<const VulkanBufferSlice>,
      std::span<const VulkanBufferSlice>, std::span<const VulkanBufferSlice>);
  friend bool can_prepare_single_gpu_float32_binary_batch(
      std::span<PreparedSingleGpuFloat32Dispatch *>);
  friend PreparedSingleGpuFloat32Dispatch
  try_prepare_single_gpu_float32_binary_batch(
      std::span<PreparedSingleGpuFloat32Dispatch *>,
      std::optional<VulkanBufferSlice>, bool, std::optional<VulkanBufferSlice>,
      std::optional<VulkanBufferSlice>, bool);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_gated_activation(
      const SingleGpuFloat32SiluMultiplySpec &,
      SingleGpuFloat32GatedActivationKind, float, const VulkanBufferSlice *,
      std::span<const VulkanBufferSlice>, std::span<const VulkanBufferSlice>,
      std::span<const VulkanBufferSlice>);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_grouped_gate_activation(
      const SingleGpuFloat32GroupedGateActivationSpec &,
      const VulkanBufferSlice *, std::span<const VulkanBufferSlice>,
      std::span<const VulkanBufferSlice>);
  friend PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_unary(
      const SingleGpuFloat32UnarySpec &, const VulkanBufferSlice *,
      std::span<const VulkanBufferSlice>, std::span<const VulkanBufferSlice>);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_row_sigmoid_multiply(
      const SingleGpuFloat32RowSigmoidMultiplySpec &, const VulkanBufferSlice *,
      std::span<const VulkanBufferSlice>, std::span<const VulkanBufferSlice>,
      std::span<const VulkanBufferSlice>);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_split_half_rope(
      const SingleGpuFloat32SplitHalfRopeSpec &);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_interleaved_rope(
      const SingleGpuFloat32InterleavedRopeSpec &);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_compiled_rope(
      const SingleGpuFloat32CompiledRopeSpec &, bool,
      const VulkanBufferSlice *);
  friend bool can_prepare_single_gpu_float32_rope_batch(
      std::span<PreparedSingleGpuFloat32Dispatch *>);
  friend PreparedSingleGpuFloat32Dispatch
      try_prepare_single_gpu_float32_rope_batch(
          std::span<PreparedSingleGpuFloat32Dispatch *>);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_compact_mla_query_rope(
      const SingleGpuCompactMlaQueryRopeSpec &);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_token_embedding_gather(
      const SingleGpuFloat32TokenEmbeddingGatherSpec &,
      const VulkanBufferSlice *);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_routed_moe(const SingleGpuFloat32RoutedMoeSpec &);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_expert_routes(
      const SingleGpuFloat32ExpertRouteSelectSpec &,
      const VulkanBufferSlice *);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_expert_route_compaction(
      const SingleGpuFloat32ExpertRouteCompactSpec &);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_expert_route_scatter(
      const SingleGpuFloat32ExpertRouteScatterSpec &);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_expert_contribution_merge(
      const SingleGpuFloat32ExpertContributionMergeSpec &,
      const VulkanBufferSlice *);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_quantized_token_embedding_gather(
      SingleGpuQuantizedTokenEmbeddingGatherSpec, const VulkanBufferSlice *);
  friend PreparedSingleGpuFloat32Dispatch
  prepare_single_gpu_float32_gemm(
      const SingleGpuFloat32GemmSpec &, const VulkanBufferSlice *,
      std::span<const VulkanBufferSlice>, std::span<const VulkanBufferSlice>);
  friend PreparedSingleGpuFloat32Dispatch
      try_prepare_single_gpu_float32_gemm_batch(
          std::span<PreparedSingleGpuFloat32Dispatch *>);
  friend bool can_prepare_single_gpu_float32_gemm_batch(
      std::span<PreparedSingleGpuFloat32Dispatch *>);
};

// Owns a pre-recorded device-local copy batch until an incompatible packed
// continuation executes the fallback or a compatible consumer discards it.
enum class VulkanDeviceCopyOrdering { Independent, Sequential };
enum class VulkanCopyRegionLayout { Native, IntelMesaSurface };

// Reuses a Float32 provider operation's physical resources and command while
// each logical invocation still has the ordinary one-shot dispatch lifetime.
// The caller supplies an exclusively owned, coherent mapped argument bank;
// this owner neither allocates workspace nor changes bank selection policy.
class RetainedSingleGpuFloat32Program final {
public:
  class State;
  static RetainedSingleGpuFloat32Program
  prepare(const SingleGpuFloat32UnarySpec &spec,
          const VulkanBufferSlice &argument_bank,
          std::span<const VulkanBufferSlice> input_windows = {},
          std::span<const VulkanBufferSlice> output_windows = {});
  static RetainedSingleGpuFloat32Program
  prepare(const SingleGpuFloat32GemmSpec &spec,
          const VulkanBufferSlice &argument_bank,
          std::span<const VulkanBufferSlice> input_windows = {},
          std::span<const VulkanBufferSlice> output_windows = {});
  static RetainedSingleGpuFloat32Program
  prepare(const SingleGpuFloat32RmsNormSpec &spec,
          const VulkanBufferSlice &argument_bank,
          std::span<const VulkanBufferSlice> input_windows = {},
          std::span<const VulkanBufferSlice> output_windows = {});
  static RetainedSingleGpuFloat32Program
  prepare(const SingleGpuFloat32ResidualAddSpec &spec,
          const VulkanBufferSlice &argument_bank,
          std::span<const VulkanBufferSlice> lhs_windows = {},
          std::span<const VulkanBufferSlice> output_windows = {},
          std::span<const VulkanBufferSlice> rhs_windows = {});
  static RetainedSingleGpuFloat32Program
  prepare(const SingleGpuFloat32SiluMultiplySpec &spec,
          SingleGpuFloat32GatedActivationKind kind,
          const VulkanBufferSlice &argument_bank,
          std::span<const VulkanBufferSlice> gate_windows = {},
          std::span<const VulkanBufferSlice> output_windows = {},
          std::span<const VulkanBufferSlice> up_windows = {});
  static RetainedSingleGpuFloat32Program
  prepare(const SingleGpuFloat32ClippedSwiGluSpec &spec,
          const VulkanBufferSlice &argument_bank,
          std::span<const VulkanBufferSlice> gate_windows = {},
          std::span<const VulkanBufferSlice> output_windows = {},
          std::span<const VulkanBufferSlice> up_windows = {});
  static RetainedSingleGpuFloat32Program
  prepare(const SingleGpuFloat32GroupedGateActivationSpec &spec,
          const VulkanBufferSlice &argument_bank,
          std::span<const VulkanBufferSlice> input_windows = {},
          std::span<const VulkanBufferSlice> output_windows = {});
  static RetainedSingleGpuFloat32Program
  prepare(const SingleGpuFloat32RowSigmoidMultiplySpec &spec,
          const VulkanBufferSlice &argument_bank,
          std::span<const VulkanBufferSlice> input_windows = {},
          std::span<const VulkanBufferSlice> output_windows = {},
          std::span<const VulkanBufferSlice> gate_windows = {});
  static RetainedSingleGpuFloat32Program
  prepare(const SingleGpuFloat32ResidualRmsNormSpec &spec,
          const VulkanBufferSlice &argument_bank,
          std::span<const VulkanBufferSlice> lhs_windows = {},
          std::span<const VulkanBufferSlice> residual_windows = {},
          std::span<const VulkanBufferSlice> rhs_windows = {},
          std::span<const VulkanBufferSlice> norm_windows = {});
  // Typed provider factories supply an already prepared argument-bearing body
  // and immutable ordinary validation, reusing this same physical lifecycle.
  static RetainedSingleGpuFloat32Program
  retain(PreparedSingleGpuFloat32Dispatch prepared,
         const VulkanBufferSlice &argument_bank,
         std::shared_ptr<const VulkanInvocationOperation> operation);
  RetainedSingleGpuFloat32Program(
      RetainedSingleGpuFloat32Program &&) noexcept = default;
  RetainedSingleGpuFloat32Program &
  operator=(RetainedSingleGpuFloat32Program &&) noexcept = default;
  RetainedSingleGpuFloat32Program(
      const RetainedSingleGpuFloat32Program &) = delete;
  RetainedSingleGpuFloat32Program &
  operator=(const RetainedSingleGpuFloat32Program &) = delete;

  PreparedSingleGpuFloat32Dispatch
  bind_invocation(const VulkanBufferSlice &input,
                  const VulkanBufferSlice &output,
                  const VulkanBufferSlice &argument_bank,
                  VulkanDispatchCorrelation correlation = {});
  // Ordered ports: first input, first output, then operation-specific ports.
  // Fused residual/RMSNorm adds rhs, then the independent norm output.
  PreparedSingleGpuFloat32Dispatch
  bind_invocation(std::span<const VulkanBufferSlice> operands,
                  const VulkanBufferSlice &argument_bank,
                  VulkanDispatchCorrelation correlation = {});
  // Table coverage is physical lookup only, never request/epoch authority.
  // The caller must still supply and validate the current source owner.
  bool covers_input(const VulkanBufferSlice &input) const noexcept;
  static VulkanBufferSlice operand_window(const VulkanBufferSlice &operand,
                                         std::size_t element_bytes);
  // Derive and deduplicate legal descriptor windows from reachable operands.
  // Returned metadata owns physical buffers, never invocation range leases.
  static std::vector<VulkanBufferSlice>
  operand_windows(std::span<const VulkanBufferSlice> operands,
                  std::size_t element_bytes);
  static constexpr std::size_t operand_argument_bytes =
      VulkanInvocationFrameLayout::operand_bytes;
  static constexpr std::size_t argument_bytes =
      VulkanInvocationFrameLayout::unary_bytes;
  static constexpr std::size_t binary_argument_bytes =
      VulkanInvocationFrameLayout::binary_bytes;
  static constexpr std::size_t gemm_argument_bytes =
      VulkanInvocationFrameLayout::gemm_bytes;

private:
  static RetainedSingleGpuFloat32Program
  from_prepared(PreparedSingleGpuFloat32Dispatch prepared,
                const VulkanBufferSlice &argument_bank,
                std::shared_ptr<const VulkanInvocationOperation> operation = {});
  explicit RetainedSingleGpuFloat32Program(
      std::shared_ptr<State> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<State> state_;
};

struct CompressedRelocation;
struct CompressedRelocationPartition;

class PreparedSingleGpuFloat32CopyBatch {
public:
  PreparedSingleGpuFloat32CopyBatch() noexcept;
  PreparedSingleGpuFloat32CopyBatch(const PreparedSingleGpuFloat32CopyBatch &) =
      delete;
  PreparedSingleGpuFloat32CopyBatch &
  operator=(const PreparedSingleGpuFloat32CopyBatch &) = delete;
  PreparedSingleGpuFloat32CopyBatch(
      PreparedSingleGpuFloat32CopyBatch &&) noexcept;
  PreparedSingleGpuFloat32CopyBatch &
  operator=(PreparedSingleGpuFloat32CopyBatch &&) noexcept;
  ~PreparedSingleGpuFloat32CopyBatch();
  explicit operator bool() const noexcept;
  std::size_t copy_count() const noexcept;
  std::size_t copy_bytes() const noexcept;
  std::size_t barrier_count() const noexcept;
  std::size_t additional_copy_regions() const noexcept;
  std::size_t band_dispatches() const noexcept;
  // One record per vectorized band, push chain, Move or direct cycle group.
  std::size_t vector_records() const noexcept;
  std::size_t chain_dispatches() const noexcept;
  std::size_t chained_regions() const noexcept;
  // Submission retains source and destination allocations until completion.
  // The caller must settle the fence through a declared wait, outside any
  // service or backend monitor, before allowing the destination to publish.
  void submit() noexcept;
  void complete() noexcept;
  // Settles this earlier ordered-queue copy without waiting its own fence when
  // a typed later completion proves that the queue already passed it.
  void complete_covered(
      const VulkanQueueCompletionAuthority &covering_completion) noexcept;
  void execute() noexcept;
  void discard() noexcept;

private:
  struct Impl;
  static void encode_body(Impl &impl, vk::CommandBuffer command);
  explicit PreparedSingleGpuFloat32CopyBatch(std::unique_ptr<Impl>) noexcept;
  // The KV/attention compositor may submit this immutable copy command under
  // the attention fence. Publication remains with the candidate writer.
  bool ready_for_composed_batch(
      const std::shared_ptr<VulkanRuntime> &runtime) const noexcept;
  vk::CommandBuffer command_for_composed_batch() const noexcept;
  // Replays this immutable copy body into a coarser command whose owner keeps
  // the destination command alive through the covering queue completion.
  void replay_into_composed_command(vk::CommandBuffer command) noexcept;
  void mark_composed_batch_command_pending() noexcept;
  void mark_composed_batch_submitted(
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  void mark_replayed_composed_batch_submitted(
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  void complete_replayed_covered(
      const VulkanQueueCompletionAuthority &covering_completion) noexcept;
  std::unique_ptr<Impl> impl_;
  friend PreparedSingleGpuFloat32CopyBatch prepare_compressed_relocation(
      const CompressedRelocation &, const CompressedRelocationPartition &,
      std::span<const VulkanBufferSlice>, const VulkanBufferSlice &, std::size_t *,
      vk::QueryPool);
  friend class PreparedVulkanKvCandidateWrite;
  friend PreparedSingleGpuFloat32CopyBatch
  prepare_single_gpu_float32_copy_batch(
      std::span<const SingleGpuFloat32DeviceCopy>, bool,
      VulkanDeviceCopyOrdering, const VulkanBufferSlice *, VulkanCopyRegionLayout, bool);
};

// Prepare the complete read-before-write program and retain all buffer owners.
// The optional byte count reports only plan metadata, outside payload writes.
PreparedSingleGpuFloat32CopyBatch prepare_compressed_relocation(
    const CompressedRelocation &plan, const CompressedRelocationPartition &p,
    std::span<const VulkanBufferSlice> backings, const VulkanBufferSlice &scratch,
    std::size_t *metadata_bytes = nullptr, vk::QueryPool measurement = {});

struct VulkanDispatchTestPeer {
  static void record_layer_span_for_test(
      SingleGpuTransformerRetainedDecodeCommands &commands,
      std::span<PreparedSingleGpuFloat32Dispatch *const> prefix,
      const std::function<void(vk::CommandBuffer)> &encode_body);
  // Tester-only lower descriptor limit, never larger than the physical limit.
  static std::uint64_t set_storage_buffer_range_for_test(VulkanRuntime &runtime,
                                                        std::uint64_t bytes);
  static std::array<std::uint32_t, 2> set_storage_buffer_limits_for_test(
      VulkanRuntime &runtime, std::uint32_t per_stage, std::uint32_t per_set);
  static bool set_storage_buffer_array_indexing_for_test(VulkanRuntime &runtime,
                                                         bool enabled);
  static std::optional<SingleGpuRetainedFloat32CommandBinding>
  capture_retained_binding_for_test(const PreparedSingleGpuFloat32Dispatch &);
  static bool matches_retained_binding_for_test(
      const PreparedSingleGpuFloat32Dispatch &,
      const SingleGpuRetainedFloat32CommandBinding &, bool compute_only = false);
  // Implemented only by the direct tester; production has no such entry point.
  static std::size_t
  device_copy_count(const PreparedSingleGpuFloat32Dispatch &prepared) noexcept;
  static void execute_first_composed_for_test(
      PreparedSingleGpuFloat32Dispatch &prepared,
      const std::shared_ptr<VulkanRuntime> &runtime);
  // Installs deterministic before/inside interlocks around this dispatch's
  // shared command-pool access without changing production scheduling.
  static void
  set_command_pool_access_control(PreparedSingleGpuFloat32Dispatch &prepared,
                                  void (*before_access)(void *) noexcept,
                                  void (*during_access)(void *) noexcept,
                                  void *context) noexcept;
  static void replace_kernel(PreparedSingleGpuFloat32Dispatch &prepared,
                             VulkanKernelId id) noexcept;
  static void
  replace_query_generation(PreparedSingleGpuFloat32Dispatch &prepared,
                           std::uint64_t generation) noexcept;
  static void replace_query_slot(PreparedSingleGpuFloat32Dispatch &prepared,
                                 std::size_t slot) noexcept;
  static void
  swap_query_slots(PreparedSingleGpuFloat32Dispatch &left,
                   PreparedSingleGpuFloat32Dispatch &right) noexcept;
};

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_rmsnorm(
    const SingleGpuFloat32RmsNormSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::span<const VulkanBufferSlice> input_windows = {},
    std::span<const VulkanBufferSlice> output_windows = {});
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_argmax(
    const SingleGpuFloat32ArgmaxSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_integer_sampling_cdf(
    const SingleGpuIntegerSamplingCdfSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_sampling_mass(
    const SingleGpuSamplingMassSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_sampling_radix(
    const SingleGpuSamplingRadixSpec &spec, SingleGpuSamplingRadixPhase phase,
    unsigned pass_byte, const VulkanBufferSlice *invocation_arguments = nullptr);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_sampling_nucleus(
    const SingleGpuSamplingNucleusSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr);
// Rotation scratch must not contain a staged payload still needed by a later
// copy. The range planner consumes each saved ordinary cycle before rotations.
// Preparation borrows the slice only temporarily and retains its buffer.
PreparedSingleGpuFloat32CopyBatch prepare_single_gpu_float32_copy_batch(
    std::span<const SingleGpuFloat32DeviceCopy> copies,
    bool evaluation_owned_fence = false,
    VulkanDeviceCopyOrdering ordering = VulkanDeviceCopyOrdering::Independent,
    const VulkanBufferSlice *rotation_scratch = nullptr,
    VulkanCopyRegionLayout region_layout = VulkanCopyRegionLayout::Native,
    bool batch_disjoint_regions = false);
bool can_prepare_single_gpu_float32_rmsnorm_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches);
PreparedSingleGpuFloat32Dispatch try_prepare_single_gpu_float32_rmsnorm_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches,
    std::optional<VulkanBufferSlice> packed_input_override = std::nullopt,
    bool gather_members = true,
    std::optional<VulkanBufferSlice> packed_output_override = std::nullopt);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_residual_add(
    const SingleGpuFloat32ResidualAddSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::span<const VulkanBufferSlice> lhs_windows = {},
    std::span<const VulkanBufferSlice> output_windows = {},
    std::span<const VulkanBufferSlice> rhs_windows = {});
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_residual_rmsnorm(
    const SingleGpuFloat32ResidualRmsNormSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::span<const VulkanBufferSlice> lhs_windows = {},
    std::span<const VulkanBufferSlice> residual_windows = {},
    std::span<const VulkanBufferSlice> rhs_windows = {},
    std::span<const VulkanBufferSlice> norm_windows = {});
bool can_prepare_single_gpu_float32_binary_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches);
PreparedSingleGpuFloat32Dispatch try_prepare_single_gpu_float32_binary_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches,
    std::optional<VulkanBufferSlice> packed_output_override = std::nullopt,
    bool scatter_members = true,
    std::optional<VulkanBufferSlice> packed_left_override = std::nullopt,
    std::optional<VulkanBufferSlice> packed_right_override = std::nullopt,
    bool gather_overridden_left = false);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_silu_multiply(
    const SingleGpuFloat32SiluMultiplySpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::span<const VulkanBufferSlice> gate_windows = {},
    std::span<const VulkanBufferSlice> output_windows = {},
    std::span<const VulkanBufferSlice> up_windows = {});
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_clipped_swiglu(
    const SingleGpuFloat32ClippedSwiGluSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::span<const VulkanBufferSlice> gate_windows = {},
    std::span<const VulkanBufferSlice> output_windows = {},
    std::span<const VulkanBufferSlice> up_windows = {});
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_gelu_multiply(
    const SingleGpuFloat32GeluMultiplySpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::span<const VulkanBufferSlice> gate_windows = {},
    std::span<const VulkanBufferSlice> output_windows = {},
    std::span<const VulkanBufferSlice> up_windows = {});
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_grouped_gate_activation(
    const SingleGpuFloat32GroupedGateActivationSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::span<const VulkanBufferSlice> input_windows = {},
    std::span<const VulkanBufferSlice> output_windows = {});
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_unary(
    const SingleGpuFloat32UnarySpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::span<const VulkanBufferSlice> input_windows = {},
    std::span<const VulkanBufferSlice> output_windows = {});
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_row_sigmoid_multiply(
    const SingleGpuFloat32RowSigmoidMultiplySpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::span<const VulkanBufferSlice> input_windows = {},
    std::span<const VulkanBufferSlice> output_windows = {},
    std::span<const VulkanBufferSlice> gate_windows = {});
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_split_half_rope(
    const SingleGpuFloat32SplitHalfRopeSpec &spec);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_interleaved_rope(
    const SingleGpuFloat32InterleavedRopeSpec &spec);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_compiled_rope(
    const SingleGpuFloat32CompiledRopeSpec &spec, bool split_half,
    const VulkanBufferSlice *invocation_arguments = nullptr);
bool can_prepare_single_gpu_float32_rope_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches);
PreparedSingleGpuFloat32Dispatch try_prepare_single_gpu_float32_rope_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_compact_mla_query_rope(
    const SingleGpuCompactMlaQueryRopeSpec &spec);
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_token_embedding_gather(
    const SingleGpuFloat32TokenEmbeddingGatherSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_routed_moe(
    const SingleGpuFloat32RoutedMoeSpec &spec);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_expert_routes(
    const SingleGpuFloat32ExpertRouteSelectSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr);
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_expert_route_compaction(
    const SingleGpuFloat32ExpertRouteCompactSpec &spec);
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_expert_route_scatter(
    const SingleGpuFloat32ExpertRouteScatterSpec &spec);
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_expert_contribution_merge(
    const SingleGpuFloat32ExpertContributionMergeSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr);
// Prepares the complete Performance FP32 route sequence without submission:
// transform once, project through the canonical GEMM, then select from logits.
// Scratch is borrowed until all phases settle and may then serve expert input.
// Writing transforms exclude later-read weight/enabled-scale/bias ranges;
// preparation failure cancels every prepared owner without submitting work.
std::vector<PreparedSingleGpuFloat32Dispatch>
prepare_single_gpu_float32_expert_route_pipeline(
    const SingleGpuFloat32ExpertRouteSelectSpec &spec,
    const VulkanBufferSlice &transformed_input,
    std::span<const VulkanBufferSlice> invocation_arguments = {});
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_quantized_token_embedding_gather(
    SingleGpuQuantizedTokenEmbeddingGatherSpec spec,
    const VulkanBufferSlice *invocation_arguments = nullptr);
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_gemm(
    const SingleGpuFloat32GemmSpec &spec,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::span<const VulkanBufferSlice> input_windows = {},
    std::span<const VulkanBufferSlice> output_windows = {});
bool can_prepare_single_gpu_float32_gemm_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches);
PreparedSingleGpuFloat32Dispatch try_prepare_single_gpu_float32_gemm_batch(
    std::span<PreparedSingleGpuFloat32Dispatch *> dispatches);

struct SingleGpuExecutionAuthoritySnapshot {
  bool prepared = false;
  bool submitted = false;
  std::uint64_t completed = 0;
  std::uint64_t cancelled_before_submission = 0;
};

class SingleGpuExecutionAuthority {
public:
  explicit SingleGpuExecutionAuthority(
      SchedulerVisibleVulkanTransferAuthority &dependencies,
      std::size_t maximum_member_claims = 1);
  void prepare(SchedulerVulkanComputeClaim claim,
               PreparedSingleGpuFloat32Dispatch dispatch) noexcept;
  void prepare_selected(SingleGpuGemmSelector &selector,
                        PhysicalGemmClaim selected,
                        std::span<SchedulerVulkanComputeClaim> claims,
                        PreparedSingleGpuFloat32Dispatch dispatch) noexcept;
  void submit() noexcept;
  void wait_for_completion() noexcept;
  void settle_completed() noexcept;
  void complete() noexcept;
  PreparedSingleGpuFloat32Dispatch *prepared_dispatch_for_batch() noexcept;
  void complete_precompleted_batch_dispatch() noexcept;
  void cancel_before_submission() noexcept;
  SingleGpuExecutionAuthoritySnapshot snapshot() const noexcept;

private:
  SchedulerVisibleVulkanTransferAuthority &dependencies_;
  mutable std::mutex mutex_;
  std::vector<SchedulerVulkanComputeClaim> claims_;
  std::vector<SchedulerVulkanComputeClaim> settling_claims_;
  bool settling_ = false;
  bool completion_waited_ = false;
  SingleGpuGemmSelector *selector_ = nullptr;
  PreparedSingleGpuFloat32Dispatch dispatch_;
  SingleGpuExecutionAuthoritySnapshot snapshot_;
};

} // namespace vulformer

#endif
