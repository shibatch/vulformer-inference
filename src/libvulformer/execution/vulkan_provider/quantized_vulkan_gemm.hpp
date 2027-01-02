#pragma once

#include "quantized_vulkan_input_layout.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/physical_operation/vulkan_invocation_layout.hpp"

#include "execution/vulkan_provider/prepared_vulkan_transfer.hpp"
#include "execution/vulkan_provider/quantized_vulkan_device_representation.hpp"
#include "execution/vulkan_provider/vulkan_activation_storage.hpp"
#include "vulkan_dispatch.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace vulformer {

inline constexpr std::uint32_t kQ42QuantizedVulkanSemanticRevision = 1;

// Owns the optional private buffers of one physical packed GEMM. Shared graph
// and bridge ranges are omitted by passing zero for their corresponding role.
// Cold capacity planning and actual preparation use the same role usages.
class QuantizedVulkanTransientDevicePlan {
public:
  enum class Role : std::size_t { Input, ConvertedInput, Bias, Output, Count };
  QuantizedVulkanTransientDevicePlan(std::size_t input_bytes,
                                     std::size_t converted_bytes,
                                     std::size_t bias_bytes,
                                     std::size_t output_bytes) noexcept;
  static QuantizedVulkanTransientDevicePlan
  host_bridge(std::size_t rows, std::size_t k, std::size_t n,
              VulkanActivationKernelBinding activation, bool bias,
              std::size_t converted_bytes = 0);
  std::size_t bytes(Role role) const noexcept;
  std::size_t payload_bytes() const;
  std::size_t selected_device_heap_bytes(const VulkanRuntime &runtime) const;
  std::shared_ptr<TensorStorage>
  allocate(const std::shared_ptr<VulkanRuntime> &runtime, Role role,
           VulkanInitializedBufferPool *initialized = nullptr) const;

private:
  struct Entry {
    std::size_t bytes = 0;
    vk::BufferUsageFlags usage;
  };
  std::array<Entry, static_cast<std::size_t>(Role::Count)> entries_;
};

// Host transfers keep their logical endpoints while the transfer owner owns
// any private coherent staging. These roles supply both admission and actual
// preparation; borrowed staging and direct mapped endpoints charge no private
// buffer. Output initialization remains distinct from final publication.
class QuantizedVulkanHostTransferPlan {
public:
  enum class Role : std::size_t {
    Input,
    Bias,
    OutputInitialization,
    Output,
    Count
  };
  QuantizedVulkanHostTransferPlan(
      std::size_t input_bytes = 0, std::size_t bias_bytes = 0,
      std::size_t output_bytes = 0, bool initialize_output = false,
      TensorMemoryKind input_kind = TensorMemoryKind::GpuDeviceLocal,
      bool supplied_input_staging = false,
      TensorMemoryKind output_kind = TensorMemoryKind::GpuDeviceLocal,
      bool supplied_output_staging = false) noexcept;
  std::size_t transfer_count() const noexcept;
  std::size_t bytes(Role role) const noexcept;
  std::size_t private_staging_payload_bytes() const;
  std::size_t
  selected_device_heap_staging_bytes(const VulkanRuntime &runtime) const;
  PreparedVulkanTransfer prepare(Role role, const TensorHandle &source,
                                 const TensorHandle &destination,
                                 std::uint64_t operation_identity,
                                 const TensorHandle *staging = nullptr) const;

private:
  struct Entry {
    std::size_t bytes;
    bool private_staging;
  };
  std::array<Entry, static_cast<std::size_t>(Role::Count)> entries_;
};

// Spreads exact-M tuning across small and large compiled row counts.
inline constexpr std::array<std::uint8_t, 31> kPackedGemmTuningRowOrder = [] {
  std::array<std::uint8_t, 31> rows{};
  for (std::uint8_t index = 0; index < rows.size(); ++index) {
    std::uint8_t reversed = 0;
    for (std::uint8_t bit = 0; bit < 5; ++bit)
      reversed =
          static_cast<std::uint8_t>((reversed << 1) | ((index >> bit) & 1));
    rows[index] = static_cast<std::uint8_t>(reversed + 2);
  }
  return rows;
}();

// Bounds offline packed GEMM calibration to the requested c24 cohort forms.
// Other bounded row counts use the deterministic selector.
constexpr bool packed_gemm_offline_tuning_row(std::size_t rows) noexcept {
  return rows > 0 && rows <= 24 && 24 % rows == 0;
}

enum class QuantizedVulkanGemmOutcome { Published, Cancelled };

enum class QuantizedVulkanDeferredBatchRole {
  None,
  AttentionQuery,
  AttentionKey,
  AttentionValue,
  AttentionOutput,
  FfnGate,
  FfnUp,
  FfnDown,
};

// Carries the caller-owned structural compatibility class through suspended
// Q4.2 preparation without making the lower Vulkan provider own scheduler
// policy.
struct QuantizedVulkanDeferredBatchCompatibilityIdentity {
  std::uint64_t value = 0;

  explicit operator bool() const noexcept { return value != 0; }
  bool operator==(const QuantizedVulkanDeferredBatchCompatibilityIdentity &)
      const = default;
};

class QuantizedVulkanGemmCompletionRoute {
public:
  virtual ~QuantizedVulkanGemmCompletionRoute() = default;
  virtual void complete(std::uint64_t operation_identity,
                        QuantizedVulkanGemmOutcome outcome) noexcept = 0;
};

struct QuantizedVulkanGemmTestControl {
  // Injects a preparation failure after the first dispatch owns its query,
  // before the enclosing prepared GEMM has been returned to its caller.
  void (*after_main_dispatch_prepared)(void *) = nullptr;
  void (*before_command_pool_access)(void *) noexcept = nullptr;
  void (*during_command_pool_access)(void *) noexcept = nullptr;
  void (*after_submit)(void *) noexcept = nullptr;
  void *context = nullptr;
  // Optional caller-owned buffers receive the exact input bytes, converted
  // scratch, and canonical shader integer block dots after the covering fence.
  // They are test evidence only and must outlive the prepared operation.
  // Device readback may allocate internal transfer resources and wait idle.
  std::span<std::byte> original_input_readback;
  std::span<std::byte> converted_input_readback;
  std::span<std::byte> consumer_integer_partials_readback;
};

enum class QuantizedVulkanGemmMemberOutput {
  Copy,
  DirectAffine,
};

enum class QuantizedVulkanGemmMemberInput {
  Copy,
  DirectAffine,
};

// Identifies one immutable physical packed-input population across dependent
// GEMMs; zero denotes the legacy independently packed path.
struct QuantizedVulkanPackedInputGeneration {
  std::uint64_t value = 0;

  explicit operator bool() const noexcept { return value != 0; }
  friend bool
  operator==(const QuantizedVulkanPackedInputGeneration &,
             const QuantizedVulkanPackedInputGeneration &) = default;
};

// Binds one logical input/output row range to a contiguous physical batch.
struct QuantizedVulkanGemmBatchMember {
  TensorHandle input;
  TensorHandle output;
  std::size_t packed_row_begin = 0;
  std::size_t packed_row_end = 0;
  // Selects whether the canonical GEMM copies this row range or publishes it
  // through an exact affine view of the physical output.
  QuantizedVulkanGemmMemberOutput output_mode =
      QuantizedVulkanGemmMemberOutput::Copy;
  // Direct input members must be exact affine read views of the physical
  // input and retain its immutable generation.
  QuantizedVulkanGemmMemberInput input_mode =
      QuantizedVulkanGemmMemberInput::Copy;
  QuantizedVulkanPackedInputGeneration input_generation;
};

// Borrows caller-planned device and optional host-visible transfer ranges
// without changing logical host input/output ownership. Each range remains
// pinned until the existing exact completion/publication boundary.
struct QuantizedVulkanHostBridgeScratch {
  TensorHandle input;
  TensorHandle output;
  TensorHandle input_staging;
  TensorHandle output_staging;
};

// Supplies the two Float32 producers for a private fused SiLU and block-32
// INT16 conversion. The canonical quantized GEMM owner still owns the product,
// converted scratch, barrier, consumer dispatch, and completion lifetime.
struct QuantizedVulkanSiluInt16InputFusion {
  TensorHandle gate;
  TensorHandle up;
};

// Borrows one device-produced row count for a fixed-capacity packed GEMM.
// Logical row tiling derives disjoint prefixes from the same count; the count
// buffer remains immutable until the covering command completes.
struct QuantizedVulkanDeviceActiveRows {
  VulkanBufferSlice counts;
  std::size_t count_index = 0;
};

// Retains a homogeneous set of expert matrices and optional same-order bias
// rows as descriptor-addressable ranges. Entry offsets preserve logical expert
// order, so a grouped shader can select both without rebinding descriptors or
// interpreting architecture policy.
// Owns the immutable offset table's exact resource geometry. Both cold
// capacity and atlas construction consume this descriptor; a caller may lend
// a model-arena range instead of creating another allocation.
class QuantizedVulkanGroupedExpertAtlasOffsetPlan {
public:
  QuantizedVulkanGroupedExpertAtlasOffsetPlan() = default;
  QuantizedVulkanGroupedExpertAtlasOffsetPlan(std::size_t payloads,
                                              std::size_t sources, bool bias);
  std::size_t entries() const noexcept { return entries_; }
  const TensorDesc &descriptor() const noexcept { return descriptor_; }
  std::size_t bytes() const noexcept { return descriptor_.byte_size; }

private:
  std::size_t entries_ = 0;
  TensorDesc descriptor_;
};

class QuantizedVulkanGroupedExpertAtlas {
public:
  explicit operator bool() const noexcept { return !sources_.empty(); }
  std::span<const QuantizedVulkanSourceAuthority> sources() const noexcept {
    return sources_;
  }
  std::span<const QuantizedVulkanResidentAuthority> residents() const noexcept {
    return residents_;
  }
  std::size_t payload_count() const noexcept { return payload_count_; }
  std::size_t logical_k() const noexcept { return logical_k_; }
  std::size_t logical_n() const noexcept { return logical_n_; }
  std::size_t column_parts() const noexcept { return column_parts_; }
  std::size_t expert_count() const noexcept {
    return sources_.size() / column_parts_;
  }
  const VulkanBufferSlice &payload_range(std::size_t payload) const {
    return payload_ranges_.at(payload);
  }
  std::span<const std::size_t> payload_offsets(std::size_t payload) const {
    return payload_offsets_.at(payload);
  }
  bool has_bias() const noexcept { return !bias_offsets_.empty(); }
  const VulkanBufferSlice &bias_range() const {
    if (!has_bias())
      throw std::logic_error("grouped expert atlas bias is absent");
    return bias_range_;
  }
  std::span<const std::size_t> bias_offsets() const noexcept {
    return bias_offsets_;
  }
  const VulkanBufferSlice &device_offset_table() const noexcept {
    return device_offset_table_;
  }
  // The same canonical shader-width metadata supplies cold upload and reload.
  std::vector<std::uint32_t> offset_table_words() const;
  std::size_t device_offset_index(std::size_t payload) const {
    if (payload >= payload_count_)
      throw std::out_of_range("grouped expert atlas payload is out of range");
    return payload * sources_.size();
  }
  std::size_t device_bias_offset_index() const {
    if (!has_bias())
      throw std::logic_error("grouped expert atlas bias is absent");
    return payload_count_ * sources_.size();
  }

private:
  std::vector<QuantizedVulkanSourceAuthority> sources_;
  std::vector<QuantizedVulkanResidentAuthority> residents_;
  std::array<VulkanBufferSlice, 2> payload_ranges_;
  std::array<std::vector<std::size_t>, 2> payload_offsets_;
  VulkanBufferSlice bias_range_;
  std::vector<std::size_t> bias_offsets_;
  // This one-time device upload is immutable after atlas construction. The
  // grouped decode command can therefore select expert payloads without a
  // host-built metadata transfer in its execution path.
  VulkanBufferSlice device_offset_table_;
  std::size_t payload_count_ = 0;
  std::size_t logical_k_ = 0;
  std::size_t logical_n_ = 0;
  // Equal-width source matrices form one logical output row without copying
  // packed payloads. Source order is expert-major, then column-part-major.
  std::size_t column_parts_ = 1;

  friend QuantizedVulkanGroupedExpertAtlas
  make_quantized_vulkan_grouped_expert_atlas(
      const std::shared_ptr<VulkanRuntime> &runtime,
      std::span<const QuantizedVulkanSourceAuthority> sources,
      std::span<const QuantizedVulkanResidentAuthority> residents,
      std::span<const VulkanBufferSlice> biases, std::size_t column_parts,
      std::optional<VulkanBufferSlice> offset_destination);
};

// Freezes exact same-runtime resident ranges for one grouped expert
// projection. Equal-width column parts are ordered expert-major, then
// part-major; optional biases supply one Float32 row per source part. Mixed
// format/geometry remains a separate grouped operation; it is rejected here
// rather than being silently decoded through the first entry.
// Valid residents that cannot share one descriptor or exceed the device's
// descriptor range return an empty atlas, preserving dynamic execution. Aliased
// read-only rows are valid and retain distinct logical expert indices.
bool quantized_vulkan_grouped_expert_sources_compatible(
    std::span<const QuantizedVulkanSourceAuthority> sources);
QuantizedVulkanGroupedExpertAtlas make_quantized_vulkan_grouped_expert_atlas(
    const std::shared_ptr<VulkanRuntime> &runtime,
    std::span<const QuantizedVulkanSourceAuthority> sources,
    std::span<const QuantizedVulkanResidentAuthority> residents,
    std::span<const VulkanBufferSlice> biases = {},
    std::size_t column_parts = 1,
    std::optional<VulkanBufferSlice> offset_destination = {});

class PreparedSingleGpuFloat32Dispatch;
class RetainedSingleGpuFloat32Program;

// Prepares the canonical block-32 converter into caller-owned ordered scratch.
// The graph must retain both views until its last consumer completes; this
// operation uses the existing prepared dispatch lifecycle and creates no bank.
PreparedSingleGpuFloat32Dispatch
prepare_quantized_vulkan_int16_input_conversion(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const VulkanBufferSlice &input, const VulkanBufferSlice &converted,
    std::size_t rows, std::size_t k, std::size_t input_row_stride_elements,
    VulkanDispatchCorrelation correlation,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::optional<VulkanBufferSlice> invocation_root = {});

RetainedSingleGpuFloat32Program
prepare_retained_quantized_vulkan_int16_input_conversion(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const VulkanBufferSlice &input, const VulkanBufferSlice &converted,
    std::size_t rows, std::size_t k, std::size_t input_row_stride_elements,
    const VulkanBufferSlice &argument_bank,
    VulkanDispatchCorrelation correlation = {});

// Resolves the common grouped consumer from representation and device facts.
// Model architecture and expert identity never select a computation schedule.
// Optional exact-tree instruction selection; it does not narrow admission.
bool supports_quantized_vulkan_grouped_subgroup_reduction(
    const VulkanComputeCapabilitySnapshot &capability) noexcept;

bool supports_quantized_vulkan_grouped_int16(
    const VulkanRuntime &runtime, const QuantizedVulkanGroupedExpertAtlas &atlas,
    ComputationMode mode);

// Describes the constrained one-dispatch projection used by a grouped decode
// route. Route IDs and all activations remain device resident; the immutable
// atlas owns the expert-relative packed payload offsets.
// One possible tile anchor per selected choice. Inactive anchors have zero
// rows; active records retain stable original choices for input/output mapping.
PreparedSingleGpuFloat32Dispatch prepare_quantized_vulkan_expert_row_map(
    const std::shared_ptr<VulkanRuntime> &runtime,
    VulkanBufferSlice selected_experts, VulkanBufferSlice row_map,
    std::size_t choices, std::size_t experts,
    VulkanDispatchCorrelation correlation,
    const VulkanBufferSlice *invocation_arguments = nullptr,
    std::optional<VulkanBufferSlice> invocation_root = {});

struct QuantizedVulkanGroupedExpertGemmSpec {
  // Bias retains one binding even when unused; its dummy aliases static
  // metadata.
  static constexpr std::size_t descriptor_count(std::size_t payloads,
                                                bool row_map = false) {
    return 5 + payloads + static_cast<std::size_t>(row_map);
  }
  std::shared_ptr<VulkanRuntime> runtime;
  const QuantizedVulkanGroupedExpertAtlas *atlas = nullptr;
  VulkanBufferSlice input;
  VulkanBufferSlice selected_experts;
  VulkanBufferSlice output;
  std::size_t rows = 0;
  std::size_t active_expert_count = 0;
  std::size_t input_row_stride_elements = 0;
  std::size_t output_row_stride_elements = 0;
  VulkanDispatchCorrelation correlation;
  VulkanActivationKernelBinding activation;
  // When present, the preceding canonical converter owns this exact layout.
  // Geometry remains explicit; the GEMM reads this bank, not the original
  // input.
  std::optional<VulkanBufferSlice> converted_input;
  // Optional preceding device map; gate/up and down share original choices.
  std::optional<VulkanBufferSlice> expert_row_map;
  // Logical column start inside each retained choice row. The BDA operand
  // names the row base; the shader applies this possibly odd column offset.
  std::size_t output_column_offset_elements = 0;
  std::optional<VulkanBufferSlice> invocation_root;
};

// Keeps immutable mapping geometry in the existing retained physical owner;
// current route/output readers are supplied separately for each invocation.
RetainedSingleGpuFloat32Program prepare_retained_quantized_vulkan_expert_row_map(
    const std::shared_ptr<VulkanRuntime> &runtime,
    VulkanBufferSlice selected_experts, VulkanBufferSlice row_map,
    std::size_t choices, std::size_t experts,
    const VulkanBufferSlice &argument_bank,
    VulkanDispatchCorrelation correlation = {});

// Prepares one X-by-selected-choice packed projection and, when present, adds
// the selected expert's immutable bias row from the same atlas. The caller
// supplies its existing eight-pointer frame for every preparation.
PreparedSingleGpuFloat32Dispatch prepare_quantized_vulkan_grouped_expert_gemm(
    const QuantizedVulkanGroupedExpertGemmSpec &spec,
    const VulkanBufferSlice *invocation_arguments);

// Retains model atlas/geometry by value; current ports are actual input,
// output, selected experts and optional row map, in that order.
RetainedSingleGpuFloat32Program
prepare_retained_quantized_vulkan_grouped_expert_gemm(
    const QuantizedVulkanGroupedExpertGemmSpec &spec,
    const VulkanBufferSlice &argument_bank);

// A partial last tile can use a different pipeline (in particular M=1).
// Bind that choice before taking exclusive ownership of tuning scratch.
struct QuantizedVulkanProbeTail {
  VulkanKernelId kernel;
  VulkanActivationKernelBinding activation;
};

struct QuantizedVulkanProbeInterval;

struct QuantizedVulkanGemmSpec {
  std::shared_ptr<VulkanRuntime> runtime;
  QuantizedVulkanSourceAuthority source;
  QuantizedVulkanResidentAuthority resident_weight;
  QuantizedVulkanCompleteMVariantAuthority variant;
  TensorHandle input;
  std::optional<TensorHandle> bias;
  TensorHandle output;
  std::size_t input_row_stride_elements = 0;
  std::size_t output_row_stride_elements = 0;
  std::size_t n_begin = 0;
  std::size_t n_end = 0;
  std::uint64_t operation_identity = 0;
  VulkanDispatchCorrelation correlation;
  std::shared_ptr<QuantizedVulkanGemmCompletionRoute> completion_route;
  QuantizedVulkanGemmTestControl *test_control = nullptr;
  std::vector<QuantizedVulkanGemmBatchMember> members;
  // Reserves the two copy-timing claims and variant pipelines needed to form
  // this suspended logical operation into a post-attention complete-M batch.
  QuantizedVulkanDeferredBatchRole deferred_batch_role =
      QuantizedVulkanDeferredBatchRole::None;
  QuantizedVulkanDeferredBatchCompatibilityIdentity
      deferred_batch_compatibility_identity;
  // Diagnostic attribution is observation-only and never participates in
  // source validation, compatibility, admission, or physical execution.
  std::uint64_t diagnostic_weight_identity = 0;
  std::uint32_t diagnostic_semantic_role = 0;
  QuantizedVulkanPackedInputGeneration packed_input_generation;
  // Leaves the retained primary unencoded until a selected phase owner records
  // this immutable physical body; all fallible resources remain eager.
  bool defer_initial_command_recording = false;
  // Deferred physical batching uses different packed input/output descriptor
  // views; their allocator-backed alignment guarantees are retained here.
  std::optional<QuantizedVulkanOperationSelection>
      deferred_batch_operation_selection;
  VulkanActivationKernelBinding activation;
  // A probe owns a distinct pair in the timing round's query pool.
  std::shared_ptr<const QuantizedVulkanProbeInterval> probe_interval;
  // Distinguishes tuner probes from selected production work in diagnostics.
  bool tuning_probe = false;
  // A deferred physical owner opts into the accepted converted-input policy
  // only when its retained operation capacity includes that generation.
  QuantizedVulkanConvertedInputPolicy converted_input_policy =
      QuantizedVulkanConvertedInputPolicy::FloatingOnly;
  // Physical row authority is fixed by the caller's planned selector limit.
  std::size_t maximum_deferred_rows = 32;
  std::optional<QuantizedVulkanHostBridgeScratch> host_bridge_scratch;
  std::optional<QuantizedVulkanSiluInt16InputFusion> silu_int16_input_fusion;
  // Zero denotes the exact compiled variant M. A larger logical M retains
  // one operation while the common provider prepares legal physical row tiles.
  std::size_t logical_rows = 0;
  // Keeps a routed expert's active prefix on device. This initial contract is
  // Float32-only; converted-input kernels acquire the same authority later.
  std::optional<QuantizedVulkanDeviceActiveRows> device_active_rows;
  // A nonzero identity permits physical-range reuse only among commands that
  // the caller will append, in dependency order, to one queue submission.
  // The optional scratch slot applies the same ordered reuse to Q8 conversion.
  std::uint64_t ordered_composition_identity = 0;
  std::optional<std::size_t> ordered_composition_scratch_slot;
  // A graph owner supplies the sole queue fence; this operation is never
  // independently submitted while the prepared graph remains live.
  bool evaluation_owned_fence = false;
  // Diagnostic-only shared-core selection for an overlap failure.
  std::uint32_t diagnostic_core_bank = 0;
  // Optional stable pointer to the current argument bank. The caller owns
  // this coherent root exclusively through covering completion, exactly like
  // the bank itself; preparation must not overwrite an in-flight reader.
  // It replaces the recorded bank pointer, without enlarging push constants.
  // Logical row tiles use one packed pointer cell per physical tile.
  std::optional<VulkanBufferSlice> invocation_argument_root;
  // A retained complete-token primary publishes this root in GPU queue order.
  // Preparation still owns the bank but must not host-write the shared root.
  bool invocation_root_published_in_primary = false;
  // A retained graph supplies its precharged conversion range. The slot still
  // identifies ordered reuse; dynamic graph growth never indexes bootstrap
  // scratch storage through that identity.
  TensorHandle ordered_composition_scratch;
  // The ordered owner supplies a range shared by consecutive conversions.
  // Its next write must follow the last compute read of the preceding input.
  bool serial_converted_input = false;
  // A tiled projection may borrow one disjoint aligned slice per converter.
  std::size_t conversion_tile_stride = 0;
  std::optional<QuantizedVulkanProbeTail> probe_tail;
};

// Largest selected frame: five activation/conversion roots and three current
// expert weight/bias/scale roots. Palette formats use the scale-root words for
// their current palette origin and selected first row instead.
// Resource plans use this ABI bound; it is not an invocation/row capacity.
inline constexpr std::size_t kQuantizedVulkanGemmMaximumArgumentFrameBytes =
    VulkanInvocationFrameLayout::quantized_projection_bytes;

// This is the shader's argument-load specialization. Both paths use the
// same bank layout. Indirect dispatches load its address from a root cell.
enum class QuantizedVulkanArgumentAccess { Direct, Indirect };

// Each candidate retains one argument frame per physical command until
// the covering fence. At most one candidate is a sequence of bounded tiles.
// The candidate count is also the serialized diagnostic field's bound.
inline constexpr std::size_t kMaximumQuantizedVulkanTuningCandidates =
    std::numeric_limits<std::uint8_t>::max();
struct QuantizedVulkanProbeRequirements {
  std::size_t frames = 0;
  std::size_t frame_stride = 0;
  // Total mapped lease, including the optional packed root array at its end.
  std::size_t argument_bytes = 0;
  std::size_t root_bytes = 0;
  // Per-dispatch diagnostic pairs are independent of the tuner's private
  // scoring pair for each complete projection.
  std::size_t diagnostic_timestamp_pairs = 0;
};
QuantizedVulkanProbeRequirements quantized_vulkan_probe_requirements(
    std::size_t rows, std::size_t candidates, std::size_t alignment,
    QuantizedVulkanArgumentAccess access = QuantizedVulkanArgumentAccess::Direct);

// Current argument ABI always reserves the full eight-slot frame, including
// model pointers. Conversion/fusion selects its activation roots within that
// frame; logical tiling uses the same extent for every child representation.
std::size_t quantized_vulkan_gemm_argument_frame_bytes(
    const QuantizedVulkanGemmSpec &spec);

// Resolves per-binding descriptor-alignment guarantees from exact live views.
// Host tensors use offset-zero private buffers unless a retained bridge pair
// supplies the actual descriptor offsets used by preparation.
QuantizedVulkanOperationSelection make_quantized_vulkan_operation_selection(
    const QuantizedVulkanSourceAuthority &source,
    const QuantizedVulkanResidentAuthority &resident_weight,
    const TensorHandle &input, const std::optional<TensorHandle> &bias,
    const TensorHandle &output, std::size_t input_row_stride_elements,
    std::size_t output_row_stride_elements, std::size_t n_begin,
    std::size_t n_end,
    const QuantizedVulkanHostBridgeScratch *host_bridge_scratch = nullptr);

// Selects the compiled module used by production for one retained quantized
// variant and activation binding.
std::span<const std::uint32_t> select_quantized_vulkan_shader_module(
    const QuantizedVulkanCompleteMVariantIdentity &variant,
    const VulkanActivationKernelBinding &activation);

struct QuantizedVulkanGemmLimits {
  std::size_t operations = 0;
  std::size_t descriptors = 0;
  std::size_t transfers = 0;
  std::size_t transient_device_bytes = 0;
};

// An explicit offline file has one index and one recording transaction per
// service, including when separate runtimes calibrate distinct devices.
struct QuantizedVulkanTuningTable;
std::shared_ptr<QuantizedVulkanTuningTable>
open_quantized_vulkan_tuning_table(const std::string &save_path,
                                   const std::string &load_path);

// Bounds runtime-local scratch tuning independently of production admission.
// The candidate vocabulary remains the compiled requirement registry.
struct QuantizedVulkanGemmTuningParameters {
  std::size_t cached_shape_classes = 64;
  std::size_t samples_per_candidate = 4;
  std::size_t warmup_samples = 1;
  // A service may benchmark its planned full physical cohort and M=1 while
  // preparing all other legal exact-M variants without scratch probes.
  std::optional<std::size_t> benchmark_batch_rows;
  // Exact small M values that can be selected by the verification scheduler.
  std::size_t benchmark_verification_rows = 0;
  // Per shape, across candidates. Charge warm-up and scored GPU intervals
  // and check the budget between complete rounds.
  std::chrono::nanoseconds per_shape_budget = std::chrono::milliseconds(100);
  bool verbose = false;
  std::string save_path;
  std::string load_path;
  std::shared_ptr<QuantizedVulkanTuningTable> shared_table;
  // An all-candidate holdout needs a timing for every alternative, as does
  // an explicit profile export. Ordinary selection needs only the winner.
  bool require_all_medians = false;
  QuantizedVulkanArgumentAccess argument_access =
      QuantizedVulkanArgumentAccess::Direct;
};

// Spreads each compiled candidate across early and late positions in paired
// forward/reverse timing rounds, independent of the candidate's identity.
std::size_t quantized_vulkan_tuning_round_candidate(std::size_t candidate_count,
                                                    std::size_t round,
                                                    std::size_t position);

// Identifies a caller-supplied tuning table failure separately from device
// capacity while preserving the direct owner's invalid-argument contract.
class QuantizedVulkanTuningProfileError : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

struct QuantizedVulkanGemmSnapshot {
  bool accepting = false;
  std::size_t operations = 0;
  std::size_t descriptors = 0;
  std::size_t transfers = 0;
  std::size_t transient_device_bytes = 0;
  std::uint64_t published = 0;
  // Counts settled conversion-plus-GEMM operations, not eligible candidates.
  std::uint64_t int8_input_published = 0;
  std::uint64_t cancelled = 0;
  std::uint64_t acknowledged = 0;
};

// Carries the one measured GEMM-local implementation with its independently
// validated complete-M kernel authority; BF16 bytes remain graph-compatible.
enum class QuantizedVulkanGemmTuningDecision : std::uint8_t {
  NotTuned,
  Measured,
  DeterministicCandidate,
  TimingUnavailable,
  BudgetExhausted,
  MeasurementFailed,
  Replayed,
  ReplayRejected,
  EligibleOnly,
  MeasuredPrefix,
};

struct QuantizedVulkanTunedVariant {
  QuantizedVulkanCompleteMVariantAuthority variant;
  VulkanActivationKernelBinding activation;
  QuantizedVulkanGemmTuningDecision decision =
      QuantizedVulkanGemmTuningDecision::NotTuned;
  std::uint8_t candidate_count = 0;
};

// A complete-M register tile owns the full conversion extent. Matrix
// products need none. Sliced winners use the bounded owner's existing grant.
struct QuantizedVulkanPrefillProjection {
  QuantizedVulkanTunedVariant tuned;
  std::size_t conversion_bytes;
};

struct QuantizedVulkanGemmTuningSample {
  VulkanKernelId kernel = VulkanKernelId::QuantizedQ5_0OutputTile4BlockKLocal64;
  VulkanActivationKernelBinding activation;
  std::uint64_t median_device_ticks = 0;
};

// Readback describes one runtime-local shape-class choice; it cannot select a
// candidate or mutate a production operation after preparation.
struct QuantizedVulkanGemmTuningObservation {
  std::uint64_t runtime_identity = 0;
  std::array<std::uint8_t, VK_UUID_SIZE> device_uuid{};
  std::uint32_t driver_version = 0;
  std::uint32_t kernel_semantic_revision = 0;
  std::uint32_t candidate_set_revision = 0;
  VulkanKernelSelectionRequest request;
  VulkanActivationKernelBinding requested_activation;
  VulkanKernelId selected_kernel =
      VulkanKernelId::QuantizedQ5_0OutputTile4BlockKLocal64;
  VulkanActivationKernelBinding selected_activation;
  std::vector<QuantizedVulkanGemmTuningSample> samples;
  bool measured = false;
  QuantizedVulkanGemmTuningDecision decision =
      QuantizedVulkanGemmTuningDecision::NotTuned;
  // Replay status is independent of the original measurement outcome and
  // whether the editable selected pair differs from its recorded
  // recommendation.
  QuantizedVulkanGemmTuningDecision recorded_decision =
      QuantizedVulkanGemmTuningDecision::NotTuned;
  bool selected_override = false;
  std::uint8_t candidate_count = 0;
  // Local probes only. A replay does not perform the recorded work again.
  std::size_t completed_rounds = 0;
  std::size_t skipped_samples = 0;
  std::size_t warmup_rejections = 0;
};

struct QuantizedVulkanGemmObservation {
  VulkanKernelId kernel = VulkanKernelId::QuantizedQ5_0Private4;
  QuantizedVulkanCompleteMVariantIdentity variant;
  QuantizedVulkanDispatchGeometry geometry;
  std::size_t descriptors = 0;
  std::size_t transfers = 0;
  std::size_t transient_device_bytes = 0;
  std::uint64_t weight_storage_identity = 0;
  std::uint64_t weight_generation = 0;
  std::uint64_t scale_storage_identity = 0;
  std::uint64_t scale_generation = 0;
  std::uint64_t input_storage_identity = 0;
  std::uint64_t bias_storage_identity = 0;
  std::uint64_t output_storage_identity = 0;
  bool timestamp_query_reserved = false;
  bool owns_command_buffer = false;
  bool producer_to_gather_barrier = false;
  bool producer_to_compute_barrier = false;
  bool compute_to_transfer_barrier = false;
  std::size_t packed_input_copy_commands = 0;
  std::size_t packed_output_copy_commands = 0;
  std::size_t direct_input_members = 0;
  std::size_t direct_output_members = 0;
  QuantizedVulkanPackedInputGeneration packed_input_generation;
  std::size_t deferred_batch_timestamp_query_pairs = 0;
  QuantizedVulkanDeferredBatchRole deferred_batch_role =
      QuantizedVulkanDeferredBatchRole::None;
  bool q8act1_converted_input = false;
  // The enclosing ordered graph produced this exact converted-input bank in
  // an earlier compatible projection, so this consumer records no duplicate
  // conversion dispatch or conversion-to-GEMM barrier.
  bool q8act1_reused_converted_input = false;
  bool fused_silu_int16_input = false;
  std::size_t q8act1_scratch_bytes = 0;
  std::uint64_t q8act1_original_input_storage_identity = 0;
  // Existing caller-owned bytes, not newly allocated transient-device demand.
  std::size_t borrowed_host_bridge_bytes = 0;
  // One logical operation may retain several independently admitted physical
  // row tiles under one command/fence and one parent completion route.
  std::size_t physical_row_tiles = 1;
  // Actual physical consumers using the current argument ABI; native
  // descriptor-limit fallback contributes zero, not an attempted binding.
  std::size_t invocation_argument_frames = 0;
  std::size_t additional_row_tile_timestamp_query_pairs = 0;
};

class QuantizedVulkanGemmCancellation {
public:
  struct Control;
  QuantizedVulkanGemmCancellation() noexcept = default;
  explicit operator bool() const noexcept;
  void request_cancel() noexcept;

private:
  explicit QuantizedVulkanGemmCancellation(
      std::shared_ptr<Control> control) noexcept;
  std::shared_ptr<Control> control_;
  friend class PreparedQuantizedVulkanGemm;
};

class QuantizedVulkanGemmAuthority;
class PreparedSingleGpuTransformerGemm;

// Common conversion ABI: M, K, source/converted row strides, then current
// input and converted-output element/word bases. Ordinary producers use zero bases.
using QuantizedVulkanConversionPushConstants = std::array<std::uint32_t, 6>;

// One recorded quantized GEMM body. Conversion, GEMM and member copies keep
// their ordinary owner; exact copy handles/ranges remain recording metadata.
struct QuantizedVulkanRetainedCommandBinding {
  struct Conversion {
    vk::Pipeline pipeline;
    VulkanKernelId kernel = VulkanKernelId::QuantizedQ5_0Private4;
    std::uint32_t kernel_revision = 0;
    VulkanDispatchWorkgroups workgroups;
    QuantizedVulkanConversionPushConstants push_constants{};
    vk::Buffer original_input;
    vk::DeviceSize original_offset = 0;
    vk::DeviceSize original_bytes = 0;
    // Actual encoded conversion-to-GEMM range; empty for a global dependency.
    vk::Buffer scratch;
    vk::DeviceSize scratch_offset = 0;
    vk::DeviceSize scratch_bytes = 0;
    // Immutable exact dependency ranges supplement descriptor windows. Their
    // handles/ranges, not semantic request grants, belong to recorded commands.
    std::optional<std::array<vk::DescriptorBufferInfo, 2>> fused_sources;
    std::optional<vk::DeviceAddress> fixed_argument_address;
    bool global_compute_dependency = false;
    bool serial_reuse = false;

    auto compute_key() const & noexcept {
      return std::tie(pipeline, kernel, kernel_revision,
                      workgroups.x, workgroups.y, workgroups.z,
                      push_constants, fixed_argument_address,
                      global_compute_dependency, serial_reuse, scratch, scratch_offset,
                      scratch_bytes);
    }
    auto compute_key() const && = delete;
  };
  struct Tile {
    vk::Pipeline pipeline;
    VulkanKernelId kernel = VulkanKernelId::QuantizedQ5_0Private4;
    std::uint32_t kernel_revision = 0;
    VulkanDispatchWorkgroups workgroups;
    std::vector<std::byte> push_constants;
    std::optional<Conversion> conversion;
    bool reused_converted_input = false;
    bool evaluation_owned_fence = false;
    std::vector<VulkanRetainedBufferCopyBinding> pre_copies;
    std::vector<VulkanRetainedBufferCopyBinding> post_copies;
    std::optional<vk::DescriptorBufferInfo> argument_dependency;
    std::optional<vk::DescriptorBufferInfo> input_dependency;
    std::optional<std::array<std::uint32_t, 4>> device_active_push;
    std::optional<std::array<std::uint32_t, 2>> palette_push;
    std::optional<vk::DescriptorBufferInfo> count_dependency;
    // Encoded by the primary's root update, never part of secondary identity.
    std::optional<vk::DeviceAddress> primary_invocation_frame;

    // The optional conversion and its internal dependency are compared by
    // the enclosing physical key, separately from this GEMM dispatch.
    auto dispatch_key() const & noexcept {
      return std::tie(pipeline, kernel, kernel_revision,
                      workgroups.x, workgroups.y, workgroups.z,
                      push_constants, reused_converted_input,
                      device_active_push, palette_push);
    }
    auto dispatch_key() const && = delete;
  };
  std::vector<Tile> tiles;
  std::size_t command_count() const noexcept {
    std::size_t count = tiles.size();
    for (const auto &tile : tiles)
      count += tile.conversion.has_value();
    return count;
  }

  // Compare value snapshots of ordered physical compute, without pinning
  // invocation workspace or considering primary copies/publication.
  bool same_compute_key(const QuantizedVulkanRetainedCommandBinding &) const
      noexcept;
};

class PreparedQuantizedVulkanGemm {
public:
  PreparedQuantizedVulkanGemm() noexcept;
  PreparedQuantizedVulkanGemm(const PreparedQuantizedVulkanGemm &) = delete;
  PreparedQuantizedVulkanGemm &
  operator=(const PreparedQuantizedVulkanGemm &) = delete;
  PreparedQuantizedVulkanGemm(PreparedQuantizedVulkanGemm &&) noexcept;
  PreparedQuantizedVulkanGemm &
  operator=(PreparedQuantizedVulkanGemm &&) noexcept;
  ~PreparedQuantizedVulkanGemm();

  explicit operator bool() const noexcept;
  const VulkanRecordedDispatch &record() const noexcept;
  const QuantizedVulkanGemmObservation &observation() const noexcept;
  QuantizedVulkanGemmCancellation cancellation_authority() const noexcept;
  void request_cancel() noexcept;
  bool retains_storage(std::uint64_t storage_identity) const noexcept;
  void suspend_execution_authority() noexcept;
  void resume_execution_authority() noexcept;
  // Restores deferred publication without encoding the unused local primary;
  // the immutable physical body will be recorded directly into a secondary.
  void resume_execution_authority_for_secondary_recording() noexcept;
  void cancel_before_submission() noexcept;
  void set_transformer_stage(VulkanTransformerStage stage) noexcept;
  void submit() noexcept;
  QuantizedVulkanGemmOutcome complete() noexcept;
  QuantizedVulkanGemmOutcome execute() noexcept;
  // A settled opt-in operation retains physical command/descriptor resources,
  // never current TensorStorage leases or logical publication authority.
  bool has_reusable_resources() const noexcept;
  // Submit ready GEMM commands under one fence. Commands are independent
  // unless their ordered owner encodes explicit cross-command barriers.
  static bool
  try_submit_batch(std::span<PreparedQuantizedVulkanGemm *> dispatches,
                   std::vector<vk::CommandBuffer> &command_scratch) noexcept;
  static bool
  complete_batch(std::span<PreparedQuantizedVulkanGemm *> dispatches) noexcept;
  // Forms one physical complete-M gather/compute/scatter operation from
  // already admitted, compatible suspended members. A mismatch or Vulkan
  // failure is fatal; cache-owned pipeline/command construction may precede
  // the mutation of logical members.
  static void
  form_deferred_batch(std::span<PreparedQuantizedVulkanGemm *> members,
                      const TensorHandle &packed_input,
                      const TensorHandle &packed_output,
                      PreparedQuantizedVulkanGemm &physical) noexcept;

  // Transfers an ordinary host bridge's already prepared copies to the
  // enclosing routed batch. Their destination banks remain unchanged; only
  // the compute body can then enter a retained command. Call before submit.
  void separate_host_bridge_transfers(
      std::vector<PreparedVulkanTransfer> &uploads,
      std::vector<PreparedVulkanTransfer> &downloads);
  bool host_bridge_transfers_use_staging() const noexcept;

private:
  // Converts a later graph-ordered consumer into a read-only user of the
  // producer's exact converted-input bank after validating both bindings.
  static bool
  try_reuse_converted_input(PreparedQuantizedVulkanGemm &producer,
                            PreparedQuantizedVulkanGemm &consumer) noexcept;
  // These helpers expose only the command/fence lifecycle needed by the
  // common phase owner; publication and cancellation remain local here.
  bool ready_for_composed_batch(
      const std::shared_ptr<VulkanRuntime> &runtime) const noexcept;
  std::shared_ptr<VulkanRuntime> runtime_for_composed_batch() const noexcept;
  vk::CommandBuffer command_for_composed_batch() const noexcept;
  void replay_into_composed_command(vk::CommandBuffer command) noexcept;
  void
  record_into_retained_composed_command(vk::CommandBuffer command) noexcept;
  // Logical tiles retain their binding partition; each actual kernel has its
  // own query-free secondary. The primary owns copies and their dependencies.
  std::size_t retained_compute_command_count() const noexcept;
  void record_retained_compute_command(std::size_t index,
                                       vk::CommandBuffer command) noexcept;
  void record_retained_compute_calls(
      vk::CommandBuffer primary,
      std::span<const vk::CommandBuffer> secondaries) noexcept;
  void adopt_retained_composed_command(bool compute_only = false) noexcept;
  bool retained_composed_command_compatible() const noexcept;
  bool retained_composed_command_matches() const noexcept;
  std::optional<QuantizedVulkanRetainedCommandBinding>
  capture_retained_command_binding(bool compute_only = false) const;
  bool matches_retained_command_binding(
      const QuantizedVulkanRetainedCommandBinding &binding,
      bool compute_only = false) const noexcept;
  vk::Fence fence_for_composed_batch() const noexcept;
  void reset_fence_for_composed_batch() noexcept;
  // Closes host access before the common owner acquires the queue authority.
  void mark_composed_batch_command_pending() noexcept;
  void mark_composed_batch_submitted(
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  void mark_secondary_composed_batch_submitted(
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  bool complete_composed_batch_without_wait() noexcept;
  bool complete_secondary_composed_batch_without_wait() noexcept;
  void release_settled_resources() noexcept;
  struct Impl;
  explicit PreparedQuantizedVulkanGemm(std::unique_ptr<Impl>) noexcept;
  std::unique_ptr<Impl> impl_;
  friend class QuantizedVulkanGemmAuthority;
  friend class PreparedSingleGpuTransformerGemm;
  friend class SingleGpuRetainedCommandCache;
  friend struct QuantizedVulkanGemmTestPeer;
};

class QuantizedVulkanGemmAuthority {
public:
  struct State;
  QuantizedVulkanGemmAuthority(
      QuantizedVulkanGemmLimits limits,
      QuantizedVulkanGemmTuningParameters tuning = {},
      TensorHandle shared_converted_input_scratch = {},
      std::size_t shared_converted_input_scratch_slot_bytes = 0,
      std::shared_ptr<VulkanInitializedBufferPool> initialized_transient = {},
      std::shared_ptr<VulkanInitializedBufferPool> initialized_tuning = {},
      bool serial_shared_conversion = false);
  QuantizedVulkanGemmAuthority(const QuantizedVulkanGemmAuthority &) = delete;
  QuantizedVulkanGemmAuthority &
  operator=(const QuantizedVulkanGemmAuthority &) = delete;
  ~QuantizedVulkanGemmAuthority();

  // Physical consumers read complete BDA addresses from a required caller-owned
  // coherent bank. Descriptor-set execution is not available;
  // conversion producers and deferred reformation keep their current owners.
  // Separate conversion uses a third original-source root in this same frame;
  // query the canonical frame-size owner when planning caller-owned storage.
  // Logical row tiles use separately aligned maximum-child frames in this
  // range. An optional idle source reuses the same physical owner after
  // ordinary current-input validation/reservation. An empty source opts into
  // retention. Live sources are rejected. Unqualified compositions use ordinary
  // resources without consuming a previously idle source or narrowing model
  // admission.
  PreparedQuantizedVulkanGemm
  prepare(QuantizedVulkanGemmSpec spec,
          const VulkanBufferSlice *invocation_arguments,
          PreparedQuantizedVulkanGemm *reusable = nullptr);
  // Startup and ordered execution compare complete schedules. No eligible
  // wide family leaves the existing small-M owner in charge.
  std::optional<QuantizedVulkanPrefillProjection> select_prefill_projection(
      const std::shared_ptr<VulkanRuntime> &runtime,
      const QuantizedVulkanSourceAuthority &source,
      const QuantizedVulkanResidentAuthority &resident, std::size_t rows,
      const QuantizedVulkanOperationSelection &operation,
      VulkanActivationKernelBinding activation,
      QuantizedVulkanConvertedInputPolicy policy, std::size_t conversion_capacity,
      bool preflight = false);

  // Resolves a compiled GEMM-local candidate before production admission;
  // all measurements use isolated output and the selected runtime's device.
  QuantizedVulkanTunedVariant select_tuned_variant(
      const std::shared_ptr<VulkanRuntime> &runtime,
      const QuantizedVulkanSourceAuthority &source,
      const QuantizedVulkanResidentAuthority &resident, ComputationMode mode,
      std::size_t rows, const QuantizedVulkanOperationSelection &operation,
      VulkanActivationKernelBinding activation, bool preflight = false,
      bool eligibility_only = false,
      QuantizedVulkanConvertedInputPolicy converted_input_policy =
          QuantizedVulkanConvertedInputPolicy::QualityQualifiedInt16);
  // Retains every model-derived shape choice without request-time cache churn.
  // Returns bounded completed choices for diagnostics and direct tests only.
  std::vector<QuantizedVulkanGemmTuningObservation> tuning_observations() const;
  // Drain preparation, tuning and retained recordings before exchange.
  // A live GEMM reservation still causes refusal. The caller recovers the
  // old backing and admission limits in this object on success. Tuning
  // results and their initialized scratch pool stay with the authority.
  struct WorkspaceBacking {
    TensorHandle converted_input;
    std::size_t converted_input_slot_bytes = 0;
    std::shared_ptr<VulkanInitializedBufferPool> transient;
    bool serial_conversion = false;
    QuantizedVulkanGemmLimits limits;
  };
  bool try_exchange_workspace(WorkspaceBacking &backing);
  // Enlarge host-side claim metadata before publishing new service slots.
  // Existing operations keep their indices and device storage.
  void ensure_operation_capacity(const QuantizedVulkanGemmLimits &required);
  QuantizedVulkanGemmSnapshot snapshot() const noexcept;
  void shutdown() noexcept;

private:
  enum class TuningScope { PhysicalGemm, OrderedProjection };
  QuantizedVulkanTunedVariant tune(
      TuningScope scope, const std::shared_ptr<VulkanRuntime> &runtime,
      const QuantizedVulkanSourceAuthority &source,
      const QuantizedVulkanResidentAuthority &resident, ComputationMode mode,
      std::size_t rows, const QuantizedVulkanOperationSelection &operation,
      VulkanActivationKernelBinding activation, bool preflight,
      bool eligibility_only,
      QuantizedVulkanConvertedInputPolicy converted_input_policy);
  PreparedQuantizedVulkanGemm
  prepare_physical(QuantizedVulkanGemmSpec spec, bool row_tile_child,
                   std::size_t device_row_begin,
                   std::size_t device_row_capacity,
                   const VulkanBufferSlice *arguments,
                   PreparedQuantizedVulkanGemm *reusable = nullptr);
  PreparedQuantizedVulkanGemm
  prepare_row_tiles(QuantizedVulkanGemmSpec spec,
                    const VulkanBufferSlice *arguments);
  std::shared_ptr<State> state_;
};

struct QuantizedVulkanGemmTestPeer {
  // Observe the existing private snapshot contract without making it a public
  // invocation or lifetime authority.
  static auto capture_binding(const PreparedQuantizedVulkanGemm &prepared) {
    return prepared.capture_retained_command_binding();
  }
  static bool matches_binding(
      const PreparedQuantizedVulkanGemm &prepared,
      const QuantizedVulkanRetainedCommandBinding &binding,
      bool compute_only = false) noexcept {
    return prepared.matches_retained_command_binding(binding, compute_only);
  }
  static void replace_kernel(PreparedQuantizedVulkanGemm &prepared,
                             VulkanKernelId kernel) noexcept;
  static void replace_query_generation(PreparedQuantizedVulkanGemm &prepared,
                                       std::uint64_t generation) noexcept;
};

} // namespace vulformer

#endif
