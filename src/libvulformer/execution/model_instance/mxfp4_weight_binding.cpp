#include "execution/model_instance/mxfp4_weight_binding.hpp"
#include "core/checked/checked.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

constexpr std::string_view kBindingMismatch =
    "direct MXFP4 CPU binding identity or metadata mismatch";
constexpr std::string_view kOfficialCapability =
    "safetensors-gpt-oss-20b-mxfp4-v1";
[[noreturn]] void mismatch() {
  throw std::invalid_argument(std::string(kBindingMismatch));
}

std::size_t checked_mul(std::size_t a, std::size_t b) {
  const auto result = checked::try_multiply(a, b);
  if (!result)
    mismatch();
  return result.value();
}

// Descriptor address, not copied metadata, binds the original retained pair.
bool is_exact_pair(const GptOssMxfp4PackedModelPackage &package,
                   const GptOssMxfp4ExpertWeightDescriptor *weight) {
  return weight &&
         std::any_of(
             package.expert_weights().begin(), package.expert_weights().end(),
             [weight](const auto &candidate) { return &candidate == weight; });
}

// Preserve the existing package source policy; provider choice is separate.
bool production_authority(const GptOssMxfp4CapabilitySnapshot &cap) {
  return cap.capability_id == kOfficialCapability ||
         cap.capability_id == "safetensors-gpt-oss-mxfp4-v1" ||
         cap.capability_id == "gguf-gpt-oss-mxfp4-layout-v1";
}

// The recurring fixture entry stays bounded to its existing parser profile.
bool q23_authority(const GptOssMxfp4CapabilitySnapshot &cap) {
  return cap.capability_id == "q1.3-compact-parser-test-only" &&
         cap.repository == "test fixture" && cap.source_revision == "test" &&
         cap.source_file_bytes == 2334056 && cap.tensor_count == 93 &&
         cap.mxfp4_pair_count == 12 && cap.mxfp4_block_tensor_count == 12 &&
         cap.mxfp4_scale_tensor_count == 12 &&
         cap.retained_bf16_tensor_count == 69;
}

// Capture canonical source facts only after package/pair/expert validation.
Mxfp4WeightBindingRequest
make_request(std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
             const GptOssMxfp4ExpertWeightDescriptor &weight,
             std::size_t expert, bool test_authority) {
  if (!package || !is_exact_pair(*package, &weight) || !weight.blocks ||
      !weight.scales || expert >= weight.expert_count ||
      !(test_authority ? q23_authority(package->capability())
                       : production_authority(package->capability())))
    mismatch();
  const auto physical_view = package->physical_view(weight);
  const auto block_view = physical_view.blocks().bytes();
  const auto scale_view = physical_view.scales().bytes();
  const auto &physical = weight.physical;
  const auto expert_block_offset = checked_mul(
      expert, checked_mul(weight.output_dimension, physical.block_row_stride));
  const auto expert_scale_offset = checked_mul(
      expert, checked_mul(weight.output_dimension, physical.scale_row_stride));
  return {package,
          &weight,
          weight.layer,
          weight.projection,
          expert,
          package->capability().canonical_inventory_sha256,
          weight.name,
          weight.blocks->name,
          weight.scales->name,
          weight.physical_format,
          weight.expert_count,
          weight.output_dimension,
          physical.logical_k,
          physical.blocks_per_row,
          physical.logical_values_per_block,
          physical.block_bytes,
          physical.block_row_stride,
          physical.scale_row_stride,
          package.get(),
          package->storage_identity(),
          block_view.data() + expert_block_offset,
          scale_view.data() + expert_scale_offset};
}

} // namespace

// Package and paired immutable views keep every borrowed source range live.
// Expert offsets select consumers without narrowing the container alias boundary.
struct Mxfp4WeightBinding::State {
  std::shared_ptr<const GptOssMxfp4PackedModelPackage> package;
  const GptOssMxfp4ExpertWeightDescriptor *weight = nullptr;
  bytes::ImmutableByteView blocks;
  bytes::ImmutableByteView scales;
  std::size_t expert = 0;
  std::size_t logical_k = 0;
  std::size_t block_expert_offset = 0;
  std::size_t scale_expert_offset = 0;
};

Mxfp4WeightBindingRequest make_mxfp4_weight_binding_request(
    std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
    const GptOssMxfp4ExpertWeightDescriptor &weight, std::size_t expert) {
  return make_request(std::move(package), weight, expert, false);
}

Mxfp4WeightBindingRequest
make_q2_3_mxfp4_weight_binding_request_for_test(
    std::shared_ptr<const GptOssMxfp4PackedModelPackage> package,
    const GptOssMxfp4ExpertWeightDescriptor &weight, std::size_t expert) {
  return make_request(std::move(package), weight, expert, true);
}

Mxfp4WeightBinding::Mxfp4WeightBinding(
    std::shared_ptr<const State> state) noexcept
    : state_(std::move(state)) {}
bool Mxfp4WeightBinding::is_valid() const noexcept { return !!state_; }
std::size_t Mxfp4WeightBinding::layer() const noexcept {
  return state_ ? state_->weight->layer : 0;
}
std::string_view Mxfp4WeightBinding::projection() const noexcept {
  return state_ ? state_->weight->projection : std::string_view{};
}
std::size_t Mxfp4WeightBinding::expert() const noexcept {
  return state_ ? state_->expert : 0;
}
std::size_t Mxfp4WeightBinding::logical_n() const noexcept {
  return state_ ? state_->weight->output_dimension : 0;
}
std::size_t Mxfp4WeightBinding::logical_k() const noexcept {
  return state_ ? state_->logical_k : 0;
}
std::size_t Mxfp4WeightBinding::blocks_per_row() const noexcept {
  return state_ ? state_->weight->physical.blocks_per_row : 0;
}
const void *Mxfp4WeightBinding::package_identity() const noexcept {
  return state_ ? state_->package.get() : nullptr;
}
const void *Mxfp4WeightBinding::storage_identity() const noexcept {
  return state_ ? state_->blocks.storage_identity() : nullptr;
}
const void *
Mxfp4WeightBinding::expert_blocks_identity() const noexcept {
  return state_ ? state_->blocks.bytes().data() + state_->block_expert_offset
                : nullptr;
}
const void *
Mxfp4WeightBinding::expert_scales_identity() const noexcept {
  return state_ ? state_->scales.bytes().data() + state_->scale_expert_offset
                : nullptr;
}
const void *
Mxfp4WeightBinding::blocks_tensor_identity() const noexcept {
  return state_ ? state_->weight->blocks : nullptr;
}
const void *
Mxfp4WeightBinding::scales_tensor_identity() const noexcept {
  return state_ ? state_->weight->scales : nullptr;
}
const std::uint8_t *
Mxfp4WeightBinding::expert_blocks_data() const noexcept {
  return state_ ? state_->blocks.bytes().data() + state_->block_expert_offset
                : nullptr;
}
const std::uint8_t *
Mxfp4WeightBinding::expert_scales_data() const noexcept {
  return state_ ? state_->scales.bytes().data() + state_->scale_expert_offset
                : nullptr;
}
std::size_t Mxfp4WeightBinding::expert_blocks_bytes() const noexcept {
  return state_ ? state_->weight->output_dimension *
                      state_->weight->physical.block_row_stride
                : 0;
}
std::size_t Mxfp4WeightBinding::expert_scales_bytes() const noexcept {
  return state_ ? state_->weight->output_dimension *
                      state_->weight->physical.scale_row_stride
                : 0;
}
std::span<const std::uint8_t>
Mxfp4WeightBinding::block_container_bytes() const noexcept {
  return state_ ? state_->blocks.bytes() : std::span<const std::uint8_t>{};
}
std::span<const std::uint8_t>
Mxfp4WeightBinding::scale_container_bytes() const noexcept {
  return state_ ? state_->scales.bytes() : std::span<const std::uint8_t>{};
}
const std::shared_ptr<const GptOssMxfp4PackedModelPackage> &
Mxfp4WeightBinding::package() const noexcept {
  if (!state_)
    std::abort();
  return state_->package;
}

// Validate all caller-supplied source facts before publishing immutable State.
// Retain historical admission and diagnostics; moving ownership widens no policy.
Mxfp4WeightBinding
bind_mxfp4_weight(const Mxfp4WeightBindingRequest &r) {
  if (!r.package || !r.weight || !is_exact_pair(*r.package, r.weight) ||
      !r.weight->blocks || !r.weight->scales ||
      !(production_authority(r.package->capability()) ||
        q23_authority(r.package->capability())))
    mismatch();
  const auto &w = *r.weight;
  const auto &physical = w.physical;
  if (r.layer != w.layer || r.projection != w.projection ||
      r.expert >= w.expert_count ||
      r.inventory_sha256 !=
          r.package->capability().canonical_inventory_sha256 ||
      r.weight_name != w.name || r.blocks_name != w.blocks->name ||
      r.scales_name != w.scales->name ||
      r.physical_format != w.physical_format ||
      r.expert_count != w.expert_count || r.logical_n != w.output_dimension ||
      r.logical_k != physical.logical_k ||
      r.blocks_per_row != physical.blocks_per_row ||
      r.values_per_block != 32 ||
      r.values_per_block != physical.logical_values_per_block ||
      r.block_bytes != 16 || r.block_bytes != physical.block_bytes ||
      r.block_row_stride != physical.block_row_stride ||
      r.scale_row_stride != physical.scale_row_stride ||
      r.package_identity != r.package.get() ||
      r.storage_identity != r.package->storage_identity() ||
      physical.logical_k != checked_mul(physical.blocks_per_row, 32) ||
      physical.block_row_stride !=
          checked_mul(physical.blocks_per_row, 16) ||
      physical.scale_row_stride != physical.blocks_per_row)
    mismatch();
  const auto physical_view = r.package->physical_view(w);
  const auto block_view = physical_view.blocks();
  const auto scale_view = physical_view.scales();
  const auto rows = checked_mul(w.expert_count, w.output_dimension);
  if (block_view.bytes().size() !=
          checked_mul(rows, physical.block_row_stride) ||
      scale_view.bytes().size() !=
          checked_mul(rows, physical.scale_row_stride) ||
      block_view.storage_identity() != r.storage_identity ||
      scale_view.storage_identity() != r.storage_identity)
    mismatch();
  const auto scale_expert_offset = checked_mul(
      r.expert, checked_mul(w.output_dimension, physical.scale_row_stride));
  const auto selected_scale_bytes =
      checked_mul(w.output_dimension, physical.scale_row_stride);
  const auto block_expert_offset = checked_mul(
      r.expert, checked_mul(w.output_dimension, physical.block_row_stride));
  if (r.expert_blocks_identity !=
          block_view.bytes().data() + block_expert_offset ||
      r.expert_scales_identity !=
          scale_view.bytes().data() + scale_expert_offset)
    mismatch();
  if (std::find(scale_view.bytes().begin() + scale_expert_offset,
                scale_view.bytes().begin() + scale_expert_offset +
                    selected_scale_bytes,
                std::uint8_t{0xff}) !=
      scale_view.bytes().begin() + scale_expert_offset + selected_scale_bytes)
    throw std::invalid_argument("direct MXFP4 CPU selected scale is invalid");
  auto state = std::make_shared<Mxfp4WeightBinding::State>(
      Mxfp4WeightBinding::State{
          r.package, r.weight, block_view, scale_view, r.expert,
          physical.logical_k,
          block_expert_offset, scale_expert_offset});
  return Mxfp4WeightBinding(std::move(state));
}

// Test-only logical tail retains the complete validated final physical block.
Mxfp4WeightBinding make_mxfp4_logical_tail_binding_for_test(
    const Mxfp4WeightBinding &binding, std::size_t logical_k) {
  if (!binding.state_ || logical_k == 0 ||
      logical_k >= binding.state_->logical_k ||
      (logical_k + 31) / 32 !=
          binding.state_->weight->physical.blocks_per_row ||
      logical_k % 32 == 0)
    throw std::invalid_argument("direct MXFP4 CPU logical tail is invalid");
  auto state =
      std::make_shared<Mxfp4WeightBinding::State>(*binding.state_);
  state->logical_k = logical_k;
  return Mxfp4WeightBinding(std::move(state));
}

} // namespace vulformer
