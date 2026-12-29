#pragma once

#include "model/gpt_oss/gpt_oss_mxfp4_packed_model_package.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace vulformer {

// Cold source snapshot, validated against the retained package before binding.
// Geometry and identities describe encoded bytes, not a physical provider.
struct Mxfp4WeightBindingRequest {
  std::shared_ptr<const GptOssMxfp4PackedModelPackage> package;
  const GptOssMxfp4ExpertWeightDescriptor *weight = nullptr;
  std::size_t layer = 0;
  std::string projection;
  std::size_t expert = 0;
  std::string inventory_sha256;
  std::string weight_name;
  std::string blocks_name;
  std::string scales_name;
  std::string physical_format;
  std::size_t expert_count = 0;
  std::size_t logical_n = 0;
  std::size_t logical_k = 0;
  std::size_t blocks_per_row = 0;
  std::size_t values_per_block = 0;
  std::size_t block_bytes = 0;
  std::size_t block_row_stride = 0;
  std::size_t scale_row_stride = 0;
  const void *package_identity = nullptr;
  const void *storage_identity = nullptr;
  const void *expert_blocks_identity = nullptr;
  const void *expert_scales_identity = nullptr;
};

Mxfp4WeightBindingRequest make_mxfp4_weight_binding_request(
    std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
    const GptOssMxfp4ExpertWeightDescriptor &weight, std::size_t expert);

// Recurring-test authority for the exact pinned Q2.3 package only. It does
// not accept arbitrary compact Q1.3 parser profiles.
Mxfp4WeightBindingRequest
make_q2_3_mxfp4_weight_binding_request_for_test(
    std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
    const GptOssMxfp4ExpertWeightDescriptor &weight, std::size_t expert);

// Immutable selected-expert view retaining the original package and tensor pair.
// Copies share source lifetime; provider preparation and execution live elsewhere.
class Mxfp4WeightBinding final {
public:
  Mxfp4WeightBinding(const Mxfp4WeightBinding &) = default;
  Mxfp4WeightBinding &operator=(const Mxfp4WeightBinding &) = default;
  Mxfp4WeightBinding(Mxfp4WeightBinding &&) noexcept = default;
  Mxfp4WeightBinding &operator=(Mxfp4WeightBinding &&) noexcept = default;

  bool is_valid() const noexcept;
  std::size_t layer() const noexcept;
  std::string_view projection() const noexcept;
  std::size_t expert() const noexcept;
  std::size_t logical_n() const noexcept;
  std::size_t logical_k() const noexcept;
  std::size_t blocks_per_row() const noexcept;
  const void *package_identity() const noexcept;
  const void *storage_identity() const noexcept;
  const void *expert_blocks_identity() const noexcept;
  const void *expert_scales_identity() const noexcept;
  const void *blocks_tensor_identity() const noexcept;
  const void *scales_tensor_identity() const noexcept;
  const std::uint8_t *expert_blocks_data() const noexcept;
  const std::uint8_t *expert_scales_data() const noexcept;
  std::size_t expert_blocks_bytes() const noexcept;
  std::size_t expert_scales_bytes() const noexcept;
  // Full original tensor ranges, including unselected experts. Provider alias
  // validation must protect these bytes too; spans borrow this binding's owner.
  std::span<const std::uint8_t> block_container_bytes() const noexcept;
  std::span<const std::uint8_t> scale_container_bytes() const noexcept;
  const std::shared_ptr<const GptOssMxfp4PackedModelPackage> &
  package() const noexcept;

private:
  struct State;
  explicit Mxfp4WeightBinding(std::shared_ptr<const State>) noexcept;
  friend Mxfp4WeightBinding
  bind_mxfp4_weight(const Mxfp4WeightBindingRequest &);
  friend Mxfp4WeightBinding
  make_mxfp4_logical_tail_binding_for_test(
      const Mxfp4WeightBinding &, std::size_t);
  std::shared_ptr<const State> state_;
};

Mxfp4WeightBinding
bind_mxfp4_weight(const Mxfp4WeightBindingRequest &request);

Mxfp4WeightBinding make_mxfp4_logical_tail_binding_for_test(
    const Mxfp4WeightBinding &binding, std::size_t logical_k);

} // namespace vulformer
