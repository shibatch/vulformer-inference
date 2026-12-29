#pragma once

#include "execution/physical_operation/vulkan_compute_profile.hpp"
#include "execution/protocol/model_execution_task_identity.hpp"
#include "gemm_backend.hpp"
#include "scheduler/serving_scheduler_core.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

class SingleGpuExecutionAuthority;

enum class PhysicalGemmSemantic {
  Embedding,
  AttentionProjection,
  FfnProjection,
  FinalProjection,
};

enum class PhysicalGemmDType { Float32, Float16, BFloat16, PackedBytes };
enum class PhysicalGemmDenseLayout { RowMajor, PackedRows, Vector };
enum class PhysicalStorageKind { Host, Device };
enum class PhysicalMemoryKind {
  HostPageable,
  HostPinned,
  DeviceLocal,
  DeviceHostVisible,
  DeviceStaging,
};

enum class PhysicalGemmKernelFamily {
  CpuFloat32,
  CpuBf16,
  CpuGgufQuantized,
  CpuMxfp4,
  VulkanFloat32,
  VulkanBf16,
};

enum class PhysicalBridgeKind {
  Resident,
  HostToDevice,
  DeviceToHost,
  HostStaged,
  Unsupported,
};

// Returns the retained byte width represented by one physical GEMM scalar.
std::size_t physical_gemm_dtype_size(PhysicalGemmDType dtype);

// Maps a supported activation tensor dtype into the physical GEMM identity.
PhysicalGemmDType physical_gemm_activation_dtype(TensorDType dtype);

enum class PhysicalGemmWeightFormat {
  Float32,
  RetainedBf16,
  GgufF16,
  GgufQ4_0,
  GgufQ5_0,
  GgufQ5_1,
  GgufQ8_0,
  GgufQ4_K,
  GgufQ6_K,
  Mxfp4E2m1E8m0,
  GgufQ5_K,
  GgufQ3_K,
  GgufIQ4_NL,
  GgufIQ4_XS,
  InternalFourBitPalette,
};

struct PhysicalStorageRange {
  std::shared_ptr<void> owner;
  std::byte *host_data = nullptr;
  std::size_t offset_bytes = 0;
  std::size_t size_bytes = 0;
  std::uint64_t storage_identity = 0;
  PhysicalStorageKind kind = PhysicalStorageKind::Host;
  Place place = Place::local_cpu();
  PhysicalMemoryKind memory_kind = PhysicalMemoryKind::HostPageable;

  void validate(std::size_t required_bytes) const;
  bool operator==(const PhysicalStorageRange &other) const noexcept;
  bool operator<(const PhysicalStorageRange &other) const noexcept;
};

bool physical_storage_ranges_overlap(const PhysicalStorageRange &,
                                     const PhysicalStorageRange &) noexcept;

struct PhysicalBridgeContract {
  PhysicalBridgeKind kind = PhysicalBridgeKind::Resident;
  ServingExecutionDomain source_domain = ServingExecutionDomain::Cpu;
  Place source_place = Place::local_cpu();
  PhysicalMemoryKind source_memory = PhysicalMemoryKind::HostPageable;
  ServingExecutionDomain destination_domain = ServingExecutionDomain::Cpu;
  Place destination_place = Place::local_cpu();
  PhysicalMemoryKind destination_memory = PhysicalMemoryKind::HostPageable;

  void validate(ServingExecutionDomain operation_domain,
                const Place &operation_place, bool is_input) const;
  bool operator==(const PhysicalBridgeContract &other) const noexcept;
  bool operator<(const PhysicalBridgeContract &other) const noexcept;
};

struct PhysicalBridgeTransfer {
  PhysicalBridgeContract contract;
  PhysicalStorageRange source;
  PhysicalStorageRange destination;

  void validate(std::size_t required_bytes,
                ServingExecutionDomain operation_domain,
                const Place &operation_place, bool is_input) const;
};

struct PhysicalGemmCompatibilityKey {
  std::uint64_t model_package_identity = 0;
  std::uint64_t model_package_storage_identity = 0;
  std::uint64_t execution_unit = 0;
  PhysicalGemmSemantic semantic = PhysicalGemmSemantic::FfnProjection;
  ServingExecutionDomain domain = ServingExecutionDomain::Cpu;
  Place place = Place::local_cpu();
  GemmBackendKind backend = GemmBackendKind::Cpu;
  PhysicalGemmKernelFamily kernel_family = PhysicalGemmKernelFamily::CpuFloat32;
  std::uint64_t kernel_revision = 1;
  PhysicalGemmDType input_dtype = PhysicalGemmDType::Float32;
  PhysicalGemmDType output_dtype = PhysicalGemmDType::Float32;
  PhysicalGemmDType weight_dtype = PhysicalGemmDType::Float32;
  PhysicalGemmDType auxiliary_weight_dtype = PhysicalGemmDType::PackedBytes;
  PhysicalGemmDType bias_dtype = PhysicalGemmDType::Float32;
  PhysicalGemmDenseLayout input_layout = PhysicalGemmDenseLayout::RowMajor;
  PhysicalGemmDenseLayout output_layout = PhysicalGemmDenseLayout::RowMajor;
  PhysicalGemmDenseLayout weight_layout = PhysicalGemmDenseLayout::RowMajor;
  PhysicalGemmDenseLayout auxiliary_weight_layout =
      PhysicalGemmDenseLayout::Vector;
  PhysicalGemmDenseLayout bias_layout = PhysicalGemmDenseLayout::Vector;
  PhysicalBridgeContract input_bridge;
  PhysicalBridgeContract output_bridge;
  std::optional<VulkanComputeCapabilitySnapshot> vulkan_capability;
  std::optional<VulkanOperationResourceRequirements> vulkan_resources;
  std::size_t k = 0;
  std::size_t n = 0;
  PhysicalGemmWeightFormat weight_format = PhysicalGemmWeightFormat::Float32;
  std::uint64_t weight_representation_revision = 0;
  std::size_t weight_layer = 0;
  std::uint64_t weight_projection_identity = 0;
  std::size_t weight_expert = 0;
  std::uint64_t weight_tensor_identity = 0;
  PhysicalStorageRange weight;
  std::uint64_t auxiliary_weight_tensor_identity = 0;
  std::optional<PhysicalStorageRange> auxiliary_weight;
  std::optional<PhysicalStorageRange> bias;
  std::size_t n_split_alignment = 1;
  std::size_t target_n_job_width = 1;
  std::size_t max_n_jobs = 1;
  // The CPU physical owner applies this transform to Float32 staging before
  // the sole typed output scatter; it is part of cross-member compatibility.
  float output_scale = 1.0f;
  bool cpu_block32_int16_input = false;
  std::uint64_t prepared_semantic_identity = 0;

  void validate() const;
  bool operator==(const PhysicalGemmCompatibilityKey &other) const noexcept;
  bool operator<(const PhysicalGemmCompatibilityKey &other) const noexcept;
};

struct PhysicalGemmCompletion {
  RequestId request;
  ServingJobId job;
  ModelExecutionUnitIdentity unit;
  ServingOperationId operation;
  std::uint64_t request_epoch = 0;
};

class PhysicalGemmCompletionRoute {
public:
  virtual ~PhysicalGemmCompletionRoute() = default;
  virtual void deliver(const PhysicalGemmCompletion &completion) noexcept = 0;
};

class ExactPhysicalGemmCompletionRoute final
    : public PhysicalGemmCompletionRoute {
public:
  explicit ExactPhysicalGemmCompletionRoute(ServingOperation expected);
  void deliver(const PhysicalGemmCompletion &completion) noexcept override;

private:
  ServingOperation expected_;
  bool delivered_ = false;
};

class PhysicalGemmBackendBinding {
public:
  virtual ~PhysicalGemmBackendBinding() = default;
  virtual ServingExecutionDomain domain() const noexcept = 0;
  virtual const Place &place() const noexcept = 0;
  virtual GemmBackendKind backend() const noexcept = 0;
  std::uint64_t semantic_identity() const noexcept;

protected:
  explicit PhysicalGemmBackendBinding(std::uint64_t semantic_identity);

private:
  const std::uint64_t semantic_identity_;
};

class CpuPhysicalGemmBinding final : public PhysicalGemmBackendBinding {
public:
  CpuPhysicalGemmBinding(PreparedGemm prepared_gemm,
                         std::uint64_t semantic_identity);
  ServingExecutionDomain domain() const noexcept override;
  const Place &place() const noexcept override;
  GemmBackendKind backend() const noexcept override;
  const PreparedGemm &prepared_gemm() const noexcept;

private:
  PreparedGemm prepared_gemm_;
};

class VulkanPhysicalGemmBinding final : public PhysicalGemmBackendBinding {
public:
  VulkanPhysicalGemmBinding(Place place, std::uint64_t semantic_identity);
  ServingExecutionDomain domain() const noexcept override;
  const Place &place() const noexcept override;
  GemmBackendKind backend() const noexcept override;

private:
  Place place_;
};

struct PhysicalGemmOperation {
  RequestId request;
  ServingJobId job;
  ModelExecutionUnitIdentity unit;
  ServingOperationId operation;
  std::uint64_t request_epoch = 0;
  PhysicalGemmCompatibilityKey compatibility;
  std::size_t rows = 0;
  PhysicalStorageRange input;
  PhysicalStorageRange output;
  std::shared_ptr<const PhysicalGemmBackendBinding> backend_binding;
  std::shared_ptr<PhysicalGemmCompletionRoute> completion_route;
  std::optional<PhysicalBridgeTransfer> input_transfer;
  std::optional<PhysicalBridgeTransfer> output_transfer;

  void validate() const;
};

struct PhysicalGemmCandidateLimits {
  std::size_t max_members = 0;
  std::size_t max_packed_rows = 0;
};

class PhysicalGemmReadyCandidate {
public:
  const PhysicalGemmCompatibilityKey &compatibility() const noexcept;
  std::uint64_t oldest_ready_sequence() const noexcept;
  std::uint64_t revision() const noexcept;
  std::size_t eligible_members() const noexcept;
  std::size_t useful_members() const noexcept;
  std::size_t useful_packed_rows() const noexcept;

private:
  friend class PhysicalGemmReadyBuckets;
  PhysicalGemmCompatibilityKey compatibility_;
  PhysicalGemmCandidateLimits limits_;
  std::uint64_t oldest_ready_sequence_ = 0;
  std::size_t eligible_members_ = 0;
  std::size_t useful_members_ = 0;
  std::size_t useful_packed_rows_ = 0;
  std::uint64_t revision_ = 0;
  std::vector<ServingOperationId> snapshot_members_;
  std::shared_ptr<const std::byte> bucket_set_identity_;
};

struct PhysicalGemmClaimMember {
  PhysicalGemmOperation operation;
  std::size_t packed_row_begin = 0;
  std::size_t packed_row_end = 0;
};

class PhysicalGemmClaim {
public:
  PhysicalGemmClaim() = default;
  PhysicalGemmClaim(const PhysicalGemmClaim &) = delete;
  PhysicalGemmClaim &operator=(const PhysicalGemmClaim &) = delete;
  PhysicalGemmClaim(PhysicalGemmClaim &&) noexcept;
  PhysicalGemmClaim &operator=(PhysicalGemmClaim &&) noexcept;
  ~PhysicalGemmClaim();

  explicit operator bool() const noexcept;
  const PhysicalGemmCompatibilityKey &compatibility() const;
  std::span<const PhysicalGemmClaimMember> members() const noexcept;
  std::size_t total_packed_rows() const noexcept;
  void complete() noexcept;
  void discard_for_shutdown() noexcept;

private:
  friend class PhysicalGemmReadyBuckets;
  friend class SingleGpuExecutionAuthority;
  void relinquish_to_single_gpu_execution() noexcept;
  PhysicalGemmClaim(PhysicalGemmCompatibilityKey &&compatibility,
                    std::vector<PhysicalGemmClaimMember> &&members,
                    std::size_t total_packed_rows,
                    std::shared_ptr<std::atomic_size_t> outstanding) noexcept;
  PhysicalGemmCompatibilityKey compatibility_;
  std::vector<PhysicalGemmClaimMember> members_;
  std::size_t total_packed_rows_ = 0;
  bool delivered_ = false;
  std::shared_ptr<std::atomic_size_t> outstanding_;
};

class PhysicalGemmDirectClaimPreparation {
public:
  PhysicalGemmDirectClaimPreparation() = default;
  PhysicalGemmDirectClaimPreparation(
      const PhysicalGemmDirectClaimPreparation &) = delete;
  PhysicalGemmDirectClaimPreparation &
  operator=(const PhysicalGemmDirectClaimPreparation &) = delete;
  PhysicalGemmDirectClaimPreparation(
      PhysicalGemmDirectClaimPreparation &&) noexcept = default;
  PhysicalGemmDirectClaimPreparation &
  operator=(PhysicalGemmDirectClaimPreparation &&) noexcept = default;

  explicit operator bool() const noexcept;

private:
  friend class PhysicalGemmReadyBuckets;
  PhysicalGemmCompatibilityKey compatibility_;
  // Retain the allocation authority when a later cohort changes effective
  // limits without growing this prepared owner.
  PhysicalGemmCandidateLimits reserved_limits_;
  PhysicalGemmCandidateLimits limits_;
  std::vector<PhysicalGemmClaimMember> members_;
  std::shared_ptr<const std::byte> bucket_set_identity_;
  bool consumed_ = false;
};

class PhysicalGemmReadyBuckets {
public:
  void publish(PhysicalGemmOperation operation);
  void publish_batch(std::vector<PhysicalGemmOperation> operations);
  PhysicalGemmDirectClaimPreparation
  prepare_direct_claim(PhysicalGemmCompatibilityKey compatibility,
                       PhysicalGemmCandidateLimits limits);
  // Narrow one prepared claim to the exact cohort without growing storage.
  void bind_direct_claim_limits(PhysicalGemmDirectClaimPreparation &,
                                PhysicalGemmCandidateLimits) const;
  PhysicalGemmClaim
  publish_prepared_and_claim(PhysicalGemmDirectClaimPreparation preparation,
                             PhysicalGemmOperation operation);
  PhysicalGemmClaim
  publish_prepared_and_claim(PhysicalGemmDirectClaimPreparation preparation,
                             std::vector<PhysicalGemmOperation> operations);
  PhysicalGemmClaim
  publish_prepared_and_claim(PhysicalGemmDirectClaimPreparation preparation,
                             std::span<PhysicalGemmOperation> operations);
  PhysicalGemmClaim
  publish_batch_and_claim(std::vector<PhysicalGemmOperation> operations,
                          PhysicalGemmCandidateLimits limits);
  std::vector<PhysicalGemmReadyCandidate>
  candidates(PhysicalGemmCandidateLimits limits) const;
  std::vector<PhysicalGemmReadyCandidate>
  device_candidates(const Place &exact_device,
                    PhysicalGemmCandidateLimits limits) const;
  std::optional<PhysicalGemmClaim>
  claim_exact(const PhysicalGemmReadyCandidate &candidate);
  std::size_t ready_count() const noexcept;
  std::size_t outstanding_claims() const noexcept;

private:
  friend struct PhysicalGemmReadyBucketsTestPeer;
  struct ReadyMember {
    PhysicalGemmOperation operation;
    std::uint64_t ready_sequence = 0;
  };
  struct Bucket {
    std::uint64_t revision = 1;
    std::vector<ReadyMember> members;
  };
  mutable std::mutex mutex_;
  std::map<PhysicalGemmCompatibilityKey, Bucket> buckets_;
  std::uint64_t next_ready_sequence_ = 1;
  std::atomic_size_t ready_members_{0};
  std::shared_ptr<const std::byte> bucket_set_identity_ =
      std::make_shared<const std::byte>();
  std::shared_ptr<std::atomic_size_t> outstanding_claims_ =
      std::make_shared<std::atomic_size_t>(0);
};

} // namespace vulformer
