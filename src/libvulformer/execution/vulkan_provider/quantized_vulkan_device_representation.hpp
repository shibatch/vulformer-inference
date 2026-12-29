#pragma once

#include "quantized_vulkan_physical_layout.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/model_instance/mxfp4_weight_binding.hpp"
#include "execution/model_instance/packed_gguf_weight_binding.hpp"
#include "execution/model_instance/transformer_weight_parameter.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/vulkan_provider/prepared_vulkan_transfer.hpp"
#include "execution/vulkan_provider/vulkan_kernel_requirements.hpp"
#include "tensor_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vulformer {

enum class QuantizedVulkanPhysicalFormat {
  GgufF16,
  GgufQ4_0,
  GgufQ5_0,
  GgufQ5_1,
  GgufQ8_0,
  GgufQ4_K,
  GgufQ5_K,
  GgufQ6_K,
  Mxfp4E2m1Blocks,
  Mxfp4E8m0Scales,
  GgufQ3_K,
  GgufIQ4_NL,
  GgufIQ4_XS,
  InternalFourBitPalette,
  RetainedFloat32,
  RetainedBf16,
};

enum class QuantizedVulkanPayloadRole {
  PackedWeight,
  Mxfp4Blocks,
  Mxfp4Scales
};

struct QuantizedVulkanDispatchGeometry {
  std::uint32_t local_size_x = 128;
  std::uint32_t local_size_y = 1;
  std::uint32_t local_size_z = 1;
  std::uint32_t group_count_x = 0;
  std::uint32_t group_count_y = 0;
  std::uint32_t group_count_z = 1;

  bool operator==(const QuantizedVulkanDispatchGeometry &) const = default;
};

struct QuantizedVulkanPaddedExtent {
  std::size_t logical_bytes = 0;
  std::size_t padding_bytes = 0;
  std::size_t physical_bytes = 0;

  bool operator==(const QuantizedVulkanPaddedExtent &) const = default;
};

QuantizedVulkanPaddedExtent
derive_quantized_vulkan_padded_extent(std::size_t logical_bytes);
void validate_quantized_vulkan_padding(std::span<const std::byte> physical,
                                       std::size_t logical_bytes);

struct QuantizedVulkanSelectedDeviceSnapshot {
  VulkanComputeCapabilitySnapshot capability;
  Place place = Place::local_gpu(0);
  std::uint64_t runtime_identity = 0;
  std::uint64_t physical_device_identity = 0;
  std::uint64_t logical_device_identity = 0;
  std::uint32_t queue_family_index = 0;

  bool
  operator==(const QuantizedVulkanSelectedDeviceSnapshot &) const = default;
};

QuantizedVulkanSelectedDeviceSnapshot
selected_quantized_vulkan_device(const VulkanRuntime &runtime);

class QuantizedVulkanSourceAuthority;
class QuantizedVulkanDeviceRequirements;
class QuantizedVulkanResidentAuthority;

// Returns the ordinary physical-M=1 specialization for a packed format.
// The separate local-64 experiment is available only for Q4_K/Q6_K.
std::optional<VulkanKernelId> quantized_vulkan_int16_row1_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept;
std::optional<VulkanKernelId> quantized_vulkan_int16_row1_local64_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept;
std::optional<VulkanKernelId> quantized_vulkan_int16_row1_local128_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept;

enum class QuantizedVulkanAccumulatorStorageKind {
  FunctionPrivateFloat32,
  WorkgroupReducedFloat32,
  QuantizedInputFloat32,
  QuantizedInputInt16Float32,
  WorkgroupQuantizedInputInt16Float32,
  CooperativeMatrixFloat32,
};

// Selects whether one operation may enumerate the quality-qualified converted
// input representation. The policy is part of tuning/profile identity; it is
// not a model-family flag and cannot make an ineligible device eligible.
enum class QuantizedVulkanConvertedInputPolicy : std::uint8_t {
  FloatingOnly,
  QualityQualifiedInt16,
  // An ordered cohort will reuse this conversion in a later consumer, so an
  // otherwise eligible direct-Float32 candidate cannot represent group cost.
  QualityQualifiedReusableInt16,
  // Explicit performance experiment. Ordinary selection never reaches the
  // lower-level INT8 representation because it did not meet the accepted
  // activation-quality boundary.
  ExperimentalInt8,
};

// Canonical policy fact shared by ordinary and grouped consumers. Device,
// representation and mode eligibility are resolved by their existing owners.
constexpr bool allows_quantized_vulkan_quality_int16(
    QuantizedVulkanConvertedInputPolicy policy) noexcept {
  return policy == QuantizedVulkanConvertedInputPolicy::QualityQualifiedInt16 ||
         policy ==
             QuantizedVulkanConvertedInputPolicy::QualityQualifiedReusableInt16;
}

enum class QuantizedVulkanWorkgroupGeometry {
  PrivateOutputLane128,
  BlockKOutputTile4Local64,
  BlockKRowTile1OutputTile4Local64,
  BlockKScalarRowTile6Local32,
  BlockKScalarRowTile8Local32,
  BlockKScalarRowTile8Local64,
  Q8ActBlockKRowTile8Column2Local32,
  Q8ActBlockKRowTile8Column2Local64,
  Q8ActBlockKRowTile8Column1Local32,
  Q8ActBlockKRowTile8Column1Local64,
  Q8ActBlockKRowTile4Column2Local32,
  Q8ActBlockKRowTile4Column2Local64,
  Q8ActBlockKRowTile4Column1Local32,
  Q8ActBlockKRowTile4Column1Local64,
  Int16CooperativeRowTile8Column16Local64,
  Int16CooperativeRowTile8Column64Local256,
  Int16CooperativeRowTile24Column64Local256,
  Q8ActBlockKRowTile1Column2Local32,
  Q8ActBlockKRowTile1Column1Local32,
  Q8ActBlockKRowTile1Column2Local64,
  Q8ActBlockKRowTile1Column2Local128,
  Int16BlockKRowTile16Column2Local32,
  Int16CooperativeMatrixRowTile16Column64Local32,
  Int16CooperativeMatrixRowTile16Column64Local64,
  Int16RegisterTile32x64,
  Int16RegisterTile64x64,
  PackedPrefillMatrix128x128,
  PackedPrefillMatrix128x64,
  PackedPrefillMatrix256x128,
};

inline constexpr std::uint32_t kQuantizedVulkanCompleteMSemanticRevision = 6;

struct QuantizedVulkanCompleteMVariantIdentity {
  QuantizedVulkanKernelPhysicalFormat physical_format =
      QuantizedVulkanKernelPhysicalFormat::GgufQ5_0;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
  ActivationStorageMode output_activation_storage =
      ActivationStorageMode::Float32;
  ComputationMode computation_mode =
      ComputationMode::Performance;
  std::uint32_t complete_m_semantic_revision = 0;
  QuantizedVulkanAccumulatorStorageKind accumulator_storage =
      QuantizedVulkanAccumulatorStorageKind::FunctionPrivateFloat32;
  QuantizedVulkanWorkgroupGeometry workgroup_geometry =
      QuantizedVulkanWorkgroupGeometry::PrivateOutputLane128;
  std::uint32_t row_capacity = 0;
  std::uint32_t required_shared_bytes = 0;
  // Upper-power-of-two compiled capacity for floating row loops; fixed
  // scalar tiles instead carry their compiled row tile. active_rows() owns
  // exact logical M, including partial converted-input tiles.
  std::uint32_t compiled_active_rows = 0;

  bool
  operator==(const QuantizedVulkanCompleteMVariantIdentity &) const = default;
};

// Freezes the operation facts that can affect kernel eligibility before a
// complete-M variant is selected and any pipeline is retained.
struct QuantizedVulkanOperationSelection {
  std::size_t input_row_stride_elements = 0;
  std::size_t output_row_stride_elements = 0;
  std::size_t n_begin = 0;
  std::size_t n_end = 0;
  std::size_t weight_descriptor_alignment_bytes = 0;
  std::size_t scale_descriptor_alignment_bytes = 0;
  std::size_t input_descriptor_alignment_bytes = 0;
  std::size_t bias_descriptor_alignment_bytes = 0;
  std::size_t output_descriptor_alignment_bytes = 0;
  bool has_bias = false;

  bool operator==(const QuantizedVulkanOperationSelection &) const = default;
};

// Returns the strongest power-of-two alignment guaranteed by one exact
// descriptor-relative offset. Zero is aligned for every representable power
// of two and therefore returns the largest representable power of two.
std::size_t
quantized_vulkan_descriptor_offset_alignment(std::size_t offset_bytes) noexcept;

// Normalizes source geometry and exact operation facts for the kernel
// requirement registry and later retained-authority validation.
VulkanKernelSelectionRequest make_quantized_vulkan_kernel_selection_request(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, ActivationStorageMode input_storage,
    ActivationStorageMode output_storage, std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation);

VulkanKernelSelectionRequest make_quantized_vulkan_kernel_selection_request(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation);

class QuantizedVulkanCompleteMVariantAuthority {
public:
  QuantizedVulkanCompleteMVariantAuthority() noexcept = default;
  explicit operator bool() const noexcept;
  std::size_t active_rows() const noexcept;
  const QuantizedVulkanCompleteMVariantIdentity &identity() const noexcept;
  bool authenticates(
      const QuantizedVulkanCompleteMVariantIdentity &candidate) const noexcept;
  bool authenticates_device(
      const QuantizedVulkanSelectedDeviceSnapshot &candidate) const noexcept;
  bool authenticates_source(
      const QuantizedVulkanSourceAuthority &candidate) const noexcept;
  bool authenticates_operation(
      const QuantizedVulkanOperationSelection &candidate) const noexcept;
  const VulkanKernelSelectionAuthority *kernel_selection() const noexcept;

private:
  QuantizedVulkanCompleteMVariantAuthority(
      std::size_t active_rows, QuantizedVulkanCompleteMVariantIdentity identity,
      QuantizedVulkanSelectedDeviceSnapshot device,
      std::shared_ptr<const void> source_authority,
      QuantizedVulkanOperationSelection operation,
      VulkanKernelSelectionAuthority kernel_selection = {}) noexcept;
  std::size_t active_rows_ = 0;
  QuantizedVulkanCompleteMVariantIdentity identity_;
  QuantizedVulkanSelectedDeviceSnapshot device_;
  std::shared_ptr<const void> source_authority_;
  QuantizedVulkanOperationSelection operation_;
  VulkanKernelSelectionAuthority kernel_selection_;
  friend QuantizedVulkanCompleteMVariantAuthority
  select_quantized_vulkan_complete_m_variant(
      const QuantizedVulkanSourceAuthority &, ComputationMode,
      ActivationStorageMode, ActivationStorageMode, std::size_t,
      const QuantizedVulkanOperationSelection &,
      const VulkanRuntime &, std::optional<VulkanKernelId>);
  friend class QuantizedVulkanDeviceRequirements;
  friend QuantizedVulkanDeviceRequirements
  make_quantized_vulkan_device_requirements(
      const VulkanRuntime &, QuantizedVulkanCompleteMVariantAuthority,
      std::size_t, std::size_t, std::size_t, std::size_t, std::size_t,
      std::size_t);
  friend QuantizedVulkanDispatchGeometry
  validate_quantized_vulkan_minimum_profile(
      const VulkanRuntime &, const QuantizedVulkanDeviceRequirements &);
};

// Resolves retained payload layout without selecting an arithmetic kernel.
QuantizedVulkanKernelPhysicalFormat
quantized_vulkan_kernel_physical_format(
    const QuantizedVulkanSourceAuthority &source);

QuantizedVulkanCompleteMVariantIdentity
classify_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, ActivationStorageMode input_storage,
    ActivationStorageMode output_storage, std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation,
    const VulkanComputeCapabilitySnapshot &capability);

QuantizedVulkanCompleteMVariantIdentity
classify_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation,
    const VulkanComputeCapabilitySnapshot &capability);

// Classifies only the exact contiguous, full-N, biasless operation shape with
// the strongest representable alignment guarantee from offset-zero bindings.
QuantizedVulkanCompleteMVariantIdentity
classify_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, std::size_t active_rows,
    const VulkanComputeCapabilitySnapshot &capability);

QuantizedVulkanCompleteMVariantAuthority
select_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, ActivationStorageMode input_storage,
    ActivationStorageMode output_storage, std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation,
    const VulkanRuntime &runtime,
    std::optional<VulkanKernelId> preferred = std::nullopt);

QuantizedVulkanCompleteMVariantAuthority
select_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, std::size_t active_rows,
    const QuantizedVulkanOperationSelection &operation,
    const VulkanRuntime &runtime);

// Selects only the exact contiguous, full-N, biasless operation shape with
// the strongest representable alignment guarantee from offset-zero bindings.
// The retained authority rejects a later prepared operation with a weaker
// alignment guarantee or any different non-alignment operation fact.
QuantizedVulkanCompleteMVariantAuthority
select_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanSourceAuthority &source,
    ComputationMode computation_mode, std::size_t active_rows,
    const VulkanRuntime &runtime);

void authenticate_quantized_vulkan_complete_m_variant(
    const QuantizedVulkanCompleteMVariantAuthority &authority,
    const QuantizedVulkanCompleteMVariantIdentity &candidate);

class QuantizedVulkanDeviceRequirements {
public:
  QuantizedVulkanDeviceRequirements(const QuantizedVulkanDeviceRequirements &) =
      default;
  QuantizedVulkanDeviceRequirements &
  operator=(const QuantizedVulkanDeviceRequirements &) = delete;
  QuantizedVulkanDeviceRequirements(QuantizedVulkanDeviceRequirements &&) =
      default;
  QuantizedVulkanDeviceRequirements &
  operator=(QuantizedVulkanDeviceRequirements &&) = delete;
  const QuantizedVulkanCompleteMVariantAuthority &variant() const noexcept;

private:
  QuantizedVulkanDeviceRequirements(
      QuantizedVulkanCompleteMVariantAuthority variant, std::size_t n_begin,
      std::size_t n_end, std::size_t storage_buffer_descriptors,
      std::size_t largest_storage_range_bytes,
      std::size_t requested_device_local_bytes,
      std::size_t storage_buffer_offset) noexcept;
  QuantizedVulkanCompleteMVariantAuthority variant_;
  std::size_t n_begin_ = 0;
  std::size_t n_end_ = 0;
  std::size_t storage_buffer_descriptors_ = 0;
  std::size_t largest_storage_range_bytes_ = 0;
  std::size_t requested_device_local_bytes_ = 0;
  std::size_t storage_buffer_offset_ = 0;
  friend QuantizedVulkanDeviceRequirements
  make_quantized_vulkan_device_requirements(
      const VulkanRuntime &, QuantizedVulkanCompleteMVariantAuthority,
      std::size_t, std::size_t, std::size_t, std::size_t, std::size_t,
      std::size_t);
  friend QuantizedVulkanDispatchGeometry
  validate_quantized_vulkan_minimum_profile(
      const VulkanRuntime &, const QuantizedVulkanDeviceRequirements &);
};

QuantizedVulkanDeviceRequirements make_quantized_vulkan_device_requirements(
    const VulkanRuntime &runtime,
    QuantizedVulkanCompleteMVariantAuthority variant, std::size_t n_begin,
    std::size_t n_end, std::size_t storage_buffer_descriptors,
    std::size_t largest_storage_range_bytes,
    std::size_t requested_device_local_bytes,
    std::size_t storage_buffer_offset);

QuantizedVulkanDispatchGeometry validate_quantized_vulkan_minimum_profile(
    const VulkanRuntime &runtime,
    const QuantizedVulkanDeviceRequirements &requirements);

struct QuantizedVulkanCacheLimits;

struct QuantizedVulkanFourBitPaletteLayout {
  std::size_t group_width = 0;
  std::size_t groups_per_row = 0;
  std::size_t index_row_stride_bytes = 0;
  std::size_t metadata_offset_bytes = 0;
  std::size_t palette_offset_bytes = 0;
  std::size_t first_row = 0;
  std::size_t owner_rows = 0;

  bool operator==(const QuantizedVulkanFourBitPaletteLayout &) const = default;
};

// Factories resolve exact retained matrix storage rather than accepting
// caller-invented payload geometry. Scalar sources retain the same validated
// weight owner consumed by CPU preparation; names describe roles, not
// admission.
class QuantizedVulkanSourceAuthority {
public:
  struct State;
  QuantizedVulkanSourceAuthority() noexcept = default;
  explicit operator bool() const noexcept;
  std::size_t payload_count() const noexcept;
  QuantizedVulkanPhysicalFormat format(std::size_t payload) const;
  QuantizedVulkanPayloadRole role(std::size_t payload) const;
  std::size_t logical_n() const noexcept;
  std::size_t logical_k() const noexcept;
  // Reports the validated packed-block extent of one source row.
  std::size_t blocks_per_row(std::size_t payload) const;
  std::optional<QuantizedVulkanFourBitPaletteLayout>
  four_bit_palette_layout() const;
  std::size_t logical_payload_bytes(std::size_t payload) const;
  const std::byte *payload_data(std::size_t payload) const;
  const std::string &package_identity() const noexcept;
  const std::string &tensor_identity(std::size_t payload) const;
  const std::string &pair_identity() const noexcept;
  bool same_identity(const QuantizedVulkanSourceAuthority &) const noexcept;

private:
  explicit QuantizedVulkanSourceAuthority(
      std::shared_ptr<const State>) noexcept;
  std::shared_ptr<const State> state_;
  friend QuantizedVulkanSourceAuthority
  make_quantized_vulkan_source_authority(const PackedGgufWeightBinding &);
  friend QuantizedVulkanSourceAuthority
  make_quantized_vulkan_source_authority(const Mxfp4WeightBinding &);
  friend QuantizedVulkanSourceAuthority
  make_quantized_vulkan_scalar_source_authority(
      const TransformerWeightParameter &, std::string_view, std::string_view);
  friend class QuantizedVulkanImmutableCache;
  friend class QuantizedVulkanResidentAuthority;
  friend class QuantizedVulkanCompleteMVariantAuthority;
  friend QuantizedVulkanCompleteMVariantAuthority
  select_quantized_vulkan_complete_m_variant(
      const QuantizedVulkanSourceAuthority &, ComputationMode,
      std::size_t, const QuantizedVulkanOperationSelection &,
      const VulkanRuntime &);
  friend QuantizedVulkanCompleteMVariantAuthority
  select_quantized_vulkan_complete_m_variant(
      const QuantizedVulkanSourceAuthority &, ComputationMode,
      ActivationStorageMode, ActivationStorageMode, std::size_t,
      const QuantizedVulkanOperationSelection &, const VulkanRuntime &,
      std::optional<VulkanKernelId>);
  friend QuantizedVulkanCacheLimits
  quantized_vulkan_cache_demand(const QuantizedVulkanSourceAuthority &);
};

QuantizedVulkanSourceAuthority
make_quantized_vulkan_source_authority(const PackedGgufWeightBinding &binding);

// An imported palette uploads the entire immutable owner. Its logical row
// views share those bytes while retaining their own projection identities.
bool same_quantized_vulkan_resident_payloads(
    const QuantizedVulkanSourceAuthority &left,
    const QuantizedVulkanSourceAuthority &right) noexcept;
QuantizedVulkanSourceAuthority make_quantized_vulkan_source_authority(
    const Mxfp4WeightBinding &binding);
// F32/BF16 retain their physical scalar bytes. Packed weights use the canonical
// packed factory; scalar construction neither dequantizes nor copies a matrix.
QuantizedVulkanSourceAuthority make_quantized_vulkan_scalar_source_authority(
    const TransformerWeightParameter &binding, std::string_view tensor_name,
    std::string_view tensor_role);

struct QuantizedVulkanCacheLimits {
  std::size_t slots = 0;
  std::size_t payloads = 0;
  std::size_t descriptors = 0;
  std::size_t transfers = 0;
  std::size_t retained_source_bytes = 0;
  std::size_t resident_device_bytes = 0;
  std::size_t preparing_host_upload_bytes = 0;
  std::size_t preparing_device_staging_bytes = 0;
};

// Returns the exact demand of one preparation. It includes the device-local
// M18.2 staging allocation separately from the final resident device range.
QuantizedVulkanCacheLimits
quantized_vulkan_cache_demand(const QuantizedVulkanSourceAuthority &source);

// One physical payload inventory supplies both capacity and arena realization.
// The cache still owns upload/publication and the final asynchronous lifetime.
class QuantizedVulkanResidencyPlan {
public:
  explicit QuantizedVulkanResidencyPlan(QuantizedVulkanSourceAuthority source);
  const QuantizedVulkanSourceAuthority &source() const noexcept;
  const QuantizedVulkanCacheLimits &requirements() const noexcept;
  std::span<const TensorDesc> payload_descriptors() const noexcept;
  std::vector<TensorHandle> allocate(
      TensorArena &arena,
      std::size_t alignment = kQuantizedVulkanResidentArenaAlignment) const;

private:
  QuantizedVulkanSourceAuthority source_;
  QuantizedVulkanCacheLimits requirements_;
  std::vector<TensorDesc> payloads_;
};

struct QuantizedVulkanCacheSnapshot {
  bool accepting = false;
  std::size_t reserved_slots = 0;
  std::size_t published_slots = 0;
  std::size_t payloads = 0;
  std::size_t descriptors = 0;
  std::size_t transfers = 0;
  std::size_t retained_source_bytes = 0;
  std::size_t resident_device_bytes = 0;
  std::size_t preparing_host_upload_bytes = 0;
  std::size_t preparing_device_staging_bytes = 0;

  bool operator==(const QuantizedVulkanCacheSnapshot &) const = default;
};

struct QuantizedVulkanLiveOwnership {
  std::size_t prepared_uploads = 0;
  std::size_t resident_entries = 0;

  bool operator==(const QuantizedVulkanLiveOwnership &) const = default;
};

class QuantizedVulkanResidentAuthority {
public:
  struct Entry;
  QuantizedVulkanResidentAuthority() noexcept = default;
  explicit operator bool() const noexcept;
  std::size_t payload_count() const noexcept;
  const std::string &package_identity() const noexcept;
  const std::string &pair_identity() const noexcept;
  const VulkanDeviceBuffer &device_buffer(std::size_t payload) const;
  std::size_t destination_offset(std::size_t payload) const;
  std::size_t logical_payload_bytes(std::size_t payload) const;
  std::size_t physical_payload_bytes(std::size_t payload) const;
  std::uint64_t destination_generation(std::size_t payload) const;
  std::uint32_t pipeline_semantic_revision() const noexcept;
  bool authenticates(const QuantizedVulkanSourceAuthority &source,
                     std::uint32_t pipeline_semantic_revision,
                     const VulkanRuntime &runtime) const noexcept;

private:
  explicit QuantizedVulkanResidentAuthority(
      std::shared_ptr<const Entry>) noexcept;
  std::shared_ptr<const Entry> entry_;
  friend class QuantizedVulkanImmutableCache;
  friend class PreparedQuantizedVulkanRepresentation;
};

enum class QuantizedVulkanUploadOutcome { Published, Cancelled, Stopped };

class PreparedQuantizedVulkanRepresentation {
public:
  PreparedQuantizedVulkanRepresentation() noexcept;
  PreparedQuantizedVulkanRepresentation(
      const PreparedQuantizedVulkanRepresentation &) = delete;
  PreparedQuantizedVulkanRepresentation &
  operator=(const PreparedQuantizedVulkanRepresentation &) = delete;
  PreparedQuantizedVulkanRepresentation(
      PreparedQuantizedVulkanRepresentation &&) noexcept;
  PreparedQuantizedVulkanRepresentation &
  operator=(PreparedQuantizedVulkanRepresentation &&) noexcept;
  ~PreparedQuantizedVulkanRepresentation();
  explicit operator bool() const noexcept;
  void request_cancel() noexcept;
  std::size_t transfer_count() const noexcept;
  void append_unsubmitted_transfers(
      std::vector<PreparedVulkanTransfer *> &transfers) noexcept;
  QuantizedVulkanUploadOutcome
  publish_completed(QuantizedVulkanResidentAuthority &result) noexcept;
  QuantizedVulkanUploadOutcome
  execute_and_publish(QuantizedVulkanResidentAuthority &result) noexcept;

private:
  struct Impl;
  explicit PreparedQuantizedVulkanRepresentation(
      std::unique_ptr<Impl>) noexcept;
  std::unique_ptr<Impl> impl_;
  friend class QuantizedVulkanImmutableCache;
};

class QuantizedVulkanImmutableCache {
public:
  QuantizedVulkanImmutableCache(std::shared_ptr<VulkanRuntime> runtime,
                                QuantizedVulkanCacheLimits limits);
  QuantizedVulkanImmutableCache(const QuantizedVulkanImmutableCache &) = delete;
  QuantizedVulkanImmutableCache &
  operator=(const QuantizedVulkanImmutableCache &) = delete;
  ~QuantizedVulkanImmutableCache();

  // On an exact published hit, cache_hit is populated and the returned
  // preparation is empty. An exact key already being prepared rejects rather
  // than creating a second destination/upload.
  PreparedQuantizedVulkanRepresentation
  prepare_or_lookup(QuantizedVulkanSourceAuthority source,
                    std::uint32_t pipeline_semantic_revision,
                    QuantizedVulkanResidentAuthority &cache_hit,
                    std::span<const TensorHandle> planned_destinations = {});
  std::optional<QuantizedVulkanResidentAuthority>
  lookup(const QuantizedVulkanSourceAuthority &source,
         std::uint32_t pipeline_semantic_revision) const;
  QuantizedVulkanCacheSnapshot snapshot() const noexcept;
  void shutdown() noexcept;

private:
  struct State;
  std::shared_ptr<State> state_;
  friend class PreparedQuantizedVulkanRepresentation;
};

QuantizedVulkanLiveOwnership quantized_vulkan_live_ownership() noexcept;

} // namespace vulformer

#endif
