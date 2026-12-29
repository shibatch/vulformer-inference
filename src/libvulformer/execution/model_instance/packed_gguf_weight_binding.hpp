#pragma once

#include "execution/model_instance/packed_gguf_model_package.hpp"
#include "format/gguf/gguf_document.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace vulformer::four_bit_import { class Owner; }

namespace vulformer {

// Immutable packed source facts belong below providers. The encoding names
// neither select a backend nor grant execution or a resident allocation.
enum class PackedGgufWeightFormat {
  F16,
  Q4_0,
  Q5_0,
  Q5_1,
  Q8_0,
  Q4_K,
  Q5_K,
  Q6_K,
  Q3_K,
  IQ4_NL,
  IQ4_XS,
  InternalFourBitPalette
};

// Map the retained representation to the container-owned block geometry once.
// Numerical providers reuse this mapping without owning another format table.
constexpr std::optional<gguf::TensorTypeGeometry>
direct_packed_weight_geometry(PackedGgufWeightFormat format) noexcept {
  switch (format) {
  case PackedGgufWeightFormat::F16:
    return gguf::Document::tensor_type_geometry(1);
  case PackedGgufWeightFormat::Q4_0:
    return gguf::Document::tensor_type_geometry(2);
  case PackedGgufWeightFormat::Q5_0:
    return gguf::Document::tensor_type_geometry(6);
  case PackedGgufWeightFormat::Q5_1:
    return gguf::Document::tensor_type_geometry(7);
  case PackedGgufWeightFormat::Q8_0:
    return gguf::Document::tensor_type_geometry(8);
  case PackedGgufWeightFormat::Q4_K:
    return gguf::Document::tensor_type_geometry(12);
  case PackedGgufWeightFormat::Q5_K:
    return gguf::Document::tensor_type_geometry(13);
  case PackedGgufWeightFormat::Q6_K:
    return gguf::Document::tensor_type_geometry(14);
  case PackedGgufWeightFormat::Q3_K:
    return gguf::Document::tensor_type_geometry(11);
  case PackedGgufWeightFormat::IQ4_NL:
    return gguf::Document::tensor_type_geometry(20);
  case PackedGgufWeightFormat::IQ4_XS:
    return gguf::Document::tensor_type_geometry(23);
  case PackedGgufWeightFormat::InternalFourBitPalette:
    return std::nullopt; // A complete palette tensor has no GGUF block stride.
  }
  return std::nullopt;
}

// Preserve the existing unsupported-format diagnostic for runtime inputs.
PackedGgufWeightFormat direct_packed_weight_format(std::string_view id);
gguf::TensorTypeGeometry
require_direct_packed_weight_geometry(PackedGgufWeightFormat format);

// A request repeats caller-supplied facts only for validation against the
// retained package; it never becomes an independent range or lifetime owner.
struct PackedGgufWeightBindingRequest {
  std::shared_ptr<const PackedGgufModelPackage> package;
  const PackedGgufTensorDescriptor *tensor = nullptr;
  PackedGgufTensorRole expected_role =
      PackedGgufTensorRole::RetainedFloatingOperation;
  std::string capability_id;
  std::string tensor_name;
  std::string physical_format;
  std::size_t logical_n = 0;
  std::size_t logical_k = 0;
  std::size_t block_values = 0;
  std::size_t encoded_block_bytes = 0;
  std::size_t blocks_per_row = 0;
  std::size_t physical_row_bytes = 0;
  std::size_t payload_offset = 0;
  std::size_t payload_bytes = 0;
  std::size_t required_alignment = 0;
  std::size_t container_expert_index = 0;
  std::size_t container_expert_count = 1;
  const void *model_package_identity = nullptr;
  const void *storage_identity = nullptr;
};

PackedGgufWeightBindingRequest make_packed_gguf_binding_request(
    std::shared_ptr<const PackedGgufModelPackage> package,
    const PackedGgufTensorDescriptor &tensor,
    PackedGgufTensorRole expected_role);

// Resolves one contiguous expert matrix from a validated [K, N, E] GGUF
// tensor without copying or decoding its retained packed payload.
PackedGgufWeightBindingRequest make_packed_gguf_expert_binding_request(
    std::shared_ptr<const PackedGgufModelPackage> package,
    const PackedGgufTensorDescriptor &tensor,
    PackedGgufTensorRole expected_role, std::size_t expert_index);

// Retains one validated encoded matrix/expert slice and its original package.
// CPU and Vulkan preparation consume the same immutable source authority.
class PackedGgufWeightBinding final {
public:
  PackedGgufWeightBinding(const PackedGgufWeightBinding &) = default;
  PackedGgufWeightBinding &operator=(const PackedGgufWeightBinding &) = default;
  PackedGgufWeightBinding(PackedGgufWeightBinding &&) noexcept = default;
  PackedGgufWeightBinding &
  operator=(PackedGgufWeightBinding &&) noexcept = default;

  bool is_valid() const noexcept;
  PackedGgufWeightFormat format() const noexcept;
  std::string_view physical_format() const noexcept;
  std::string_view tensor_name() const noexcept;
  PackedGgufTensorRole role() const noexcept;
  std::size_t logical_n() const noexcept;
  std::size_t logical_k() const noexcept;
  std::size_t block_values() const noexcept;
  std::size_t encoded_block_bytes() const noexcept;
  std::size_t blocks_per_row() const noexcept;
  std::size_t physical_row_bytes() const noexcept;
  std::size_t payload_bytes() const noexcept;
  const std::uint8_t *payload_data() const noexcept;
  std::size_t storage_offset() const noexcept;
  std::size_t container_expert_index() const noexcept;
  std::size_t container_expert_count() const noexcept;
  const void *tensor_identity() const noexcept;
  const void *model_package_identity() const noexcept;
  const void *storage_identity() const noexcept;
  const std::shared_ptr<const PackedGgufModelPackage> &package() const noexcept;
  std::shared_ptr<const four_bit_import::Owner>
  four_bit_import_owner() const noexcept;
  std::size_t four_bit_first_row() const noexcept;

private:
  friend class TransformerWeightParameter;
  // The neutral matrix owner has already validated the logical rows and
  // resolved their byte span. Preserve the original package/expert identity.
  PackedGgufWeightBinding retained_row_subrange(std::size_t count,
                                                std::size_t relative_bytes,
                                                std::size_t bytes) const;
  struct State;
  explicit PackedGgufWeightBinding(std::shared_ptr<const State>) noexcept;
  friend PackedGgufWeightBinding
  bind_packed_gguf_weight(const PackedGgufWeightBindingRequest &);
  friend PackedGgufWeightBinding make_packed_gguf_logical_tail_binding_for_test(
      const PackedGgufWeightBinding &, std::size_t);
  std::shared_ptr<const State> state_;
};

PackedGgufWeightBinding
bind_packed_gguf_weight(const PackedGgufWeightBindingRequest &request);

// Internal no-production-caller descriptor for a complete final physical
// block with a shorter logical K. It cannot change package, storage, tensor,
// or row identity.
PackedGgufWeightBinding make_packed_gguf_logical_tail_binding_for_test(
    const PackedGgufWeightBinding &binding, std::size_t logical_k);

} // namespace vulformer
