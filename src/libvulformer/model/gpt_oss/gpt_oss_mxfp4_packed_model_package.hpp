#pragma once

#include "format/safetensors/safetensors.hpp"
#include "representation/mxfp4/mxfp4.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace vulformer {

namespace file_io {
class ReadOnlyMappedFile;
}
struct GptOssMxfp4InternalProfile;
class PackedGgufModelPackage;

enum class GptOssSafetensorsPhysicalClass { Mxfp4Blocks, Mxfp4Scales, Bf16 };

struct GptOssSafetensorsTensorDescriptor
    : public safetensors::TensorDescriptor {
  std::string logical_dtype;
  std::string physical_format;
  GptOssSafetensorsPhysicalClass classification =
      GptOssSafetensorsPhysicalClass::Bf16;
};

struct GptOssMxfp4ExpertWeightDescriptor {
  std::string name;
  std::size_t layer = 0;
  std::string projection;
  std::size_t expert_count = 0;
  std::size_t output_dimension = 0;
  mxfp4::Geometry physical;
  std::string physical_format;
  const GptOssSafetensorsTensorDescriptor *blocks = nullptr;
  const GptOssSafetensorsTensorDescriptor *scales = nullptr;
};

struct GptOssMxfp4CapabilitySnapshot {
  std::string capability_id;
  std::string repository;
  std::string source_revision;
  std::string source_file;
  // Bounded header/inventory association; tensor bytes are retained rather
  // than re-read or hashed by ordinary production loading.
  std::string source_identity;
  std::string header_sha256;
  std::string logical_dtype_identity_sha256;
  std::string canonical_inventory_sha256;
  std::uint64_t source_file_bytes = 0;
  std::size_t tensor_count = 0;
  std::size_t mxfp4_block_tensor_count = 0;
  std::size_t mxfp4_scale_tensor_count = 0;
  std::size_t mxfp4_pair_count = 0;
  std::size_t retained_bf16_tensor_count = 0;
  std::uint64_t mxfp4_block_bytes = 0;
  std::uint64_t mxfp4_scale_bytes = 0;
  std::uint64_t mxfp4_physical_bytes = 0;
  std::uint64_t retained_bf16_bytes = 0;
  std::uint64_t data_payload_bytes = 0;
  bool cpu_packed_execution_ready = false;
  bool vulkan_packed_execution_ready = false;
};

class GptOssMxfp4PackedModelPackage final {
public:
  GptOssMxfp4PackedModelPackage(const GptOssMxfp4PackedModelPackage &) = delete;
  GptOssMxfp4PackedModelPackage &
  operator=(const GptOssMxfp4PackedModelPackage &) = delete;
  const GptOssMxfp4CapabilitySnapshot &capability() const noexcept;
  const std::vector<GptOssSafetensorsTensorDescriptor> &
  tensors() const noexcept;
  const std::vector<const GptOssSafetensorsTensorDescriptor *> &
  bf16_tensors() const noexcept;
  const std::vector<GptOssMxfp4ExpertWeightDescriptor> &
  expert_weights() const noexcept;
  const GptOssSafetensorsTensorDescriptor &tensor(const std::string &) const;
  safetensors::ImmutableByteView
  bytes(const GptOssSafetensorsTensorDescriptor &) const;
  mxfp4::PhysicalView
  physical_view(const GptOssMxfp4ExpertWeightDescriptor &) const;
  const void *storage_identity() const noexcept;

private:
  GptOssMxfp4PackedModelPackage() = default;
  friend std::shared_ptr<const GptOssMxfp4PackedModelPackage>
  load_q1_3_gpt_oss_mxfp4_packed_model_package(const std::filesystem::path &);
  friend std::shared_ptr<const GptOssMxfp4PackedModelPackage>
  load_q1_3_gpt_oss_mxfp4_packed_model_package_for_testing(
      const std::filesystem::path &, const struct GptOssMxfp4TestProfile &);
  friend std::shared_ptr<const GptOssMxfp4PackedModelPackage>
  load_q1_3_gpt_oss_mxfp4_packed_model_package_impl(
      const std::filesystem::path &, const GptOssMxfp4InternalProfile &);
  friend std::shared_ptr<const GptOssMxfp4PackedModelPackage>
  make_gpt_oss_mxfp4_layout_from_gguf(
      const std::shared_ptr<const PackedGgufModelPackage> &);
  GptOssMxfp4CapabilitySnapshot capability_;
  std::vector<GptOssSafetensorsTensorDescriptor> tensors_;
  std::vector<const GptOssSafetensorsTensorDescriptor *> bf16_tensors_;
  std::vector<GptOssMxfp4ExpertWeightDescriptor> expert_weights_;
  std::map<std::string, std::size_t> tensor_indices_;
  bytes::ImmutableByteView storage_;
};

// Normalizes separate GGUF gate/up and inline-scale blocks to the existing
// retained MXFP4 expert layout, without dequantizing any expert weight.
std::shared_ptr<const GptOssMxfp4PackedModelPackage>
make_gpt_oss_mxfp4_layout_from_gguf(
    const std::shared_ptr<const PackedGgufModelPackage> &);

std::shared_ptr<const GptOssMxfp4PackedModelPackage>
load_q1_3_gpt_oss_mxfp4_packed_model_package(const std::filesystem::path &);

// Verifies that the checked-in lightweight profile still describes the exact
// production Q1.3 capability without opening the production-scale checkpoint.
void verify_q1_3_gpt_oss_frozen_profile(const std::filesystem::path &);

// Internal test-only profile. It exercises the same bounded parser and profile
// validator without pretending that a compact fixture is the official model.
struct GptOssMxfp4TestProfile {
  std::uint64_t file_size = 0;
  std::size_t layers = 0;
  std::size_t experts = 0;
  std::size_t blocks_per_row = 0;
  std::size_t values_per_block = 0;
  std::size_t block_bytes = 0;
  std::size_t mlp1_output = 0;
  std::size_t mlp2_output = 0;
  std::vector<GptOssSafetensorsTensorDescriptor> expected_bf16;
};

std::shared_ptr<const GptOssMxfp4PackedModelPackage>
load_q1_3_gpt_oss_mxfp4_packed_model_package_for_testing(
    const std::filesystem::path &, const GptOssMxfp4TestProfile &);

} // namespace vulformer
