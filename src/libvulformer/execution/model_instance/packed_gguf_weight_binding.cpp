#include "execution/model_instance/packed_gguf_weight_binding.hpp"
#include "core/checked/checked.hpp"
#include "representation/four_bit_import/four_bit_import.hpp"

#include <array>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *diagnostic) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::invalid_argument(diagnostic);
  return result.value();
}

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *diagnostic) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::invalid_argument(diagnostic);
  return result.value();
}

} // namespace

PackedGgufWeightFormat direct_packed_weight_format(std::string_view id) {
  if (id == "internal-four-bit-palette-v1")
    return PackedGgufWeightFormat::InternalFourBitPalette;
  constexpr std::array formats{
      PackedGgufWeightFormat::F16,   PackedGgufWeightFormat::Q4_0,
      PackedGgufWeightFormat::Q5_0,  PackedGgufWeightFormat::Q5_1,
      PackedGgufWeightFormat::Q8_0,  PackedGgufWeightFormat::Q4_K,
      PackedGgufWeightFormat::Q5_K,  PackedGgufWeightFormat::Q6_K,
      PackedGgufWeightFormat::Q3_K,  PackedGgufWeightFormat::IQ4_NL,
      PackedGgufWeightFormat::IQ4_XS};
  for (const auto format : formats)
    if (direct_packed_weight_geometry(format)->physical_format == id)
      return format;
  throw std::invalid_argument(
      "direct packed CPU physical format is unsupported");
}

gguf::TensorTypeGeometry
require_direct_packed_weight_geometry(PackedGgufWeightFormat format) {
  const auto geometry = direct_packed_weight_geometry(format);
  if (!geometry)
    throw std::invalid_argument(
        "direct packed CPU physical format is unsupported");
  return *geometry;
}

// The package owns the mapping. Each validated matrix retains its exact slice
// and descriptor so providers cannot detach bytes from source
// identity/lifetime.
struct PackedGgufWeightBinding::State {
  std::shared_ptr<const PackedGgufModelPackage> package;
  const PackedGgufTensorDescriptor *tensor = nullptr;
  PackedGgufWeightFormat format = PackedGgufWeightFormat::Q5_0;
  std::string physical_format;
  std::string tensor_name;
  PackedGgufTensorRole role = PackedGgufTensorRole::RetainedFloatingOperation;
  std::size_t logical_n = 0;
  std::size_t logical_k = 0;
  std::size_t block_values = 0;
  std::size_t encoded_block_bytes = 0;
  std::size_t blocks_per_row = 0;
  std::size_t physical_row_bytes = 0;
  std::size_t payload_bytes = 0;
  std::size_t storage_offset = 0;
  std::size_t container_expert_index = 0;
  std::size_t container_expert_count = 1;
  const std::uint8_t *payload = nullptr;
  const void *model_package_identity = nullptr;
  const void *storage_identity = nullptr;
  std::shared_ptr<const four_bit_import::Owner> four_bit_owner;
  std::size_t four_bit_first_row = 0;
};

PackedGgufWeightBindingRequest make_packed_gguf_binding_request(
    std::shared_ptr<const PackedGgufModelPackage> package,
    const PackedGgufTensorDescriptor &tensor,
    PackedGgufTensorRole expected_role) {
  PackedGgufWeightBindingRequest request;
  request.package = std::move(package);
  request.tensor = &tensor;
  request.expected_role = expected_role;
  if (!request.package)
    return request;
  request.capability_id = request.package->capability().capability_id;
  request.tensor_name = tensor.name;
  request.physical_format = tensor.physical_format;
  if (tensor.logical_shape.size() >= 2 &&
      tensor.logical_shape[0] <= std::numeric_limits<std::size_t>::max() &&
      tensor.logical_shape[1] <= std::numeric_limits<std::size_t>::max()) {
    request.logical_k = static_cast<std::size_t>(tensor.logical_shape[0]);
    request.logical_n = static_cast<std::size_t>(tensor.logical_shape[1]);
  }
  request.block_values = tensor.block_values;
  request.encoded_block_bytes = tensor.encoded_block_bytes;
  request.blocks_per_row = tensor.blocks_per_row;
  request.physical_row_bytes = tensor.physical_row_bytes;
  request.payload_offset = tensor.storage_offset;
  request.payload_bytes = tensor.byte_size;
  request.required_alignment = tensor.required_alignment;
  request.model_package_identity = request.package.get();
  if (const auto palette = request.package->four_bit_import_owner(tensor))
    request.storage_identity = palette.get();
  else
    request.storage_identity = request.package->bytes(tensor).storage_identity();
  return request;
}

PackedGgufWeightBindingRequest make_packed_gguf_expert_binding_request(
    std::shared_ptr<const PackedGgufModelPackage> package,
    const PackedGgufTensorDescriptor &tensor,
    PackedGgufTensorRole expected_role, std::size_t expert_index) {
  auto request = make_packed_gguf_binding_request(std::move(package), tensor,
                                                  expected_role);
  if (tensor.logical_shape.size() != 3 ||
      tensor.logical_shape[2] > std::numeric_limits<std::size_t>::max())
    return request;
  const auto expert_count = static_cast<std::size_t>(tensor.logical_shape[2]);
  request.container_expert_index = expert_index;
  request.container_expert_count = expert_count;
  if (!expert_count || expert_index >= expert_count ||
      tensor.byte_size % expert_count != 0)
    return request;
  if (request.package &&
      request.package->four_bit_import_owner(tensor))
    return request; // Palette metadata and values are shared across experts.
  request.payload_bytes = tensor.byte_size / expert_count;
  const auto expert_offset =
      checked_multiply(expert_index, request.payload_bytes,
                       "direct packed CPU expert offset overflows");
  request.payload_offset =
      checked_add(tensor.storage_offset, expert_offset,
                  "direct packed CPU expert source offset overflows");
  return request;
}

PackedGgufWeightBinding::PackedGgufWeightBinding(
    std::shared_ptr<const State> state) noexcept
    : state_(std::move(state)) {}

PackedGgufWeightBinding
bind_packed_gguf_weight(const PackedGgufWeightBindingRequest &request) {
  if (!request.package)
    throw std::invalid_argument("direct packed CPU package owner is null");
  if (!request.tensor)
    throw std::invalid_argument("direct packed CPU tensor descriptor is null");
  const auto palette = request.package->four_bit_import_owner(*request.tensor);
  if (palette) {
    const auto &tensor = *request.tensor;
    const auto &layout = palette->plan().layout;
    const bool matrix = tensor.logical_shape.size() == 2 &&
                        request.container_expert_count == 1 &&
                        request.container_expert_index == 0;
    const bool expert_matrix = tensor.logical_shape.size() == 3 &&
        tensor.logical_shape[2] == request.container_expert_count &&
        request.container_expert_count > 0 &&
        request.container_expert_index < request.container_expert_count;
    if ((!matrix && !expert_matrix) ||
        tensor.classification != PackedGgufTensorClass::Packed ||
        tensor.role != request.expected_role ||
        tensor.physical_format != "internal-four-bit-palette-v1" ||
        tensor.logical_shape[0] != layout.logical_k ||
        tensor.logical_shape[1] == 0 ||
        tensor.logical_shape[1] > std::numeric_limits<std::size_t>::max() ||
        tensor.logical_shape[0] > std::numeric_limits<std::size_t>::max())
      throw std::invalid_argument("common palette binding geometry is invalid");
    const auto logical_n = static_cast<std::size_t>(tensor.logical_shape[1]);
    const auto total_rows = checked_multiply(
        logical_n, request.container_expert_count,
        "common palette row count overflows");
    const auto row_bytes = checked_multiply(
        layout.groups_per_row, layout.group_width / 2,
        "common palette row bytes overflow");
    if (layout.rows != total_rows ||
        tensor.byte_size != palette->plan().resident_bytes ||
        tensor.block_values != layout.group_width ||
        tensor.encoded_block_bytes != layout.group_width / 2 ||
        tensor.blocks_per_row != layout.groups_per_row ||
        tensor.physical_row_bytes != row_bytes ||
        request.capability_id != request.package->capability().capability_id ||
        request.tensor_name != tensor.name ||
        request.physical_format != tensor.physical_format ||
        request.logical_n != logical_n ||
        request.logical_k != layout.logical_k ||
        request.block_values != tensor.block_values ||
        request.encoded_block_bytes != tensor.encoded_block_bytes ||
        request.blocks_per_row != tensor.blocks_per_row ||
        request.physical_row_bytes != tensor.physical_row_bytes ||
        request.payload_offset != tensor.storage_offset ||
        request.payload_bytes != tensor.byte_size ||
        request.required_alignment != tensor.required_alignment ||
        request.model_package_identity != request.package.get() ||
        request.storage_identity != palette.get())
      throw std::invalid_argument("common palette binding identity is invalid");
    const auto first_row = checked_multiply(
        request.container_expert_index, logical_n,
        "common palette expert row offset overflows");
    const auto index_offset = checked_multiply(
        first_row, row_bytes, "common palette index offset overflows");
    auto state = std::make_shared<PackedGgufWeightBinding::State>();
    state->package = request.package;
    state->tensor = request.tensor;
    state->format = PackedGgufWeightFormat::InternalFourBitPalette;
    state->physical_format = tensor.physical_format;
    state->tensor_name = tensor.name;
    state->role = tensor.role;
    state->logical_n = logical_n;
    state->logical_k = layout.logical_k;
    state->block_values = layout.group_width;
    state->encoded_block_bytes = layout.group_width / 2;
    state->blocks_per_row = layout.groups_per_row;
    state->physical_row_bytes = row_bytes;
    state->payload_bytes = checked_multiply(
        logical_n, row_bytes, "common palette index extent overflows");
    state->storage_offset = checked_add(
        tensor.storage_offset, index_offset,
        "common palette storage offset overflows");
    state->container_expert_index = request.container_expert_index;
    state->container_expert_count = request.container_expert_count;
    state->payload = palette->indices().data() + index_offset;
    state->model_package_identity = request.package.get();
    state->storage_identity = palette.get();
    state->four_bit_owner = std::move(palette);
    state->four_bit_first_row = first_row;
    return PackedGgufWeightBinding(std::move(state));
  }
  const auto view = request.package->bytes(*request.tensor);
  const auto &tensor = *request.tensor;
  if (tensor.classification != PackedGgufTensorClass::Packed)
    throw std::invalid_argument("direct packed CPU tensor is not packed");
  if (tensor.role != request.expected_role)
    throw std::invalid_argument("direct packed CPU tensor role mismatch");
  const bool matrix = tensor.logical_shape.size() == 2 &&
                      request.container_expert_count == 1 &&
                      request.container_expert_index == 0;
  const bool expert_matrix =
      tensor.logical_shape.size() == 3 &&
      tensor.logical_shape[2] == request.container_expert_count &&
      request.container_expert_count > 0 &&
      request.container_expert_index < request.container_expert_count;
  if ((!matrix && !expert_matrix) || tensor.logical_shape[0] == 0 ||
      tensor.logical_shape[1] == 0 ||
      tensor.logical_shape[0] > std::numeric_limits<std::size_t>::max() ||
      tensor.logical_shape[1] > std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("direct packed CPU tensor shape is invalid");
  const auto logical_k = static_cast<std::size_t>(tensor.logical_shape[0]);
  const auto logical_n = static_cast<std::size_t>(tensor.logical_shape[1]);
  const auto format = direct_packed_weight_format(tensor.physical_format);
  const auto format_geometry = require_direct_packed_weight_geometry(format);
  const auto blocks = checked_add(logical_k, format_geometry.block_values - 1,
                                  "direct packed CPU block count overflows") /
                      format_geometry.block_values;
  const auto row_bytes =
      checked_multiply(blocks, format_geometry.block_bytes,
                       "direct packed CPU row byte size overflows");
  const auto payload_bytes = checked_multiply(
      logical_n, row_bytes, "direct packed CPU payload size overflows");
  const auto payload_end =
      checked_add(request.payload_offset, payload_bytes,
                  "direct packed CPU payload range overflows");
  if (format_geometry.block_values != tensor.block_values ||
      format_geometry.block_bytes != tensor.encoded_block_bytes ||
      blocks != tensor.blocks_per_row || row_bytes != tensor.physical_row_bytes)
    throw std::invalid_argument("direct packed CPU block geometry mismatch");
  const auto expected_tensor_bytes =
      checked_multiply(payload_bytes, request.container_expert_count,
                       "direct packed CPU container extent overflows");
  const auto expected_payload_offset = checked_add(
      tensor.storage_offset,
      checked_multiply(request.container_expert_index, payload_bytes,
                       "direct packed CPU expert offset overflows"),
      "direct packed CPU expert source offset overflows");
  if (request.capability_id != request.package->capability().capability_id ||
      request.tensor_name != tensor.name ||
      request.physical_format != tensor.physical_format ||
      request.logical_n != logical_n || request.logical_k != logical_k ||
      request.block_values != tensor.block_values ||
      request.encoded_block_bytes != tensor.encoded_block_bytes ||
      request.blocks_per_row != tensor.blocks_per_row ||
      request.physical_row_bytes != tensor.physical_row_bytes ||
      request.payload_offset != expected_payload_offset ||
      request.payload_bytes != payload_bytes ||
      request.required_alignment != tensor.required_alignment ||
      request.model_package_identity != request.package.get() ||
      request.storage_identity != view.storage_identity())
    throw std::invalid_argument(
        "direct packed CPU binding identity or metadata mismatch");
  if (expected_tensor_bytes != tensor.byte_size ||
      view.bytes().size() != tensor.byte_size)
    throw std::invalid_argument("direct packed CPU payload extent mismatch");
  if (payload_end < tensor.storage_offset ||
      payload_end - tensor.storage_offset > view.bytes().size())
    throw std::invalid_argument(
        "direct packed CPU payload escapes retained storage");
  if (tensor.required_alignment == 0 ||
      (tensor.required_alignment & (tensor.required_alignment - 1)) != 0 ||
      request.payload_offset % tensor.required_alignment != 0)
    throw std::invalid_argument("direct packed CPU payload alignment mismatch");

  auto state = std::make_shared<PackedGgufWeightBinding::State>();
  state->package = request.package;
  state->tensor = request.tensor;
  state->format = format;
  state->physical_format = tensor.physical_format;
  state->tensor_name = tensor.name;
  state->role = tensor.role;
  state->logical_n = logical_n;
  state->logical_k = logical_k;
  state->block_values = format_geometry.block_values;
  state->encoded_block_bytes = format_geometry.block_bytes;
  state->blocks_per_row = blocks;
  state->physical_row_bytes = row_bytes;
  state->payload_bytes = payload_bytes;
  state->storage_offset = request.payload_offset;
  state->container_expert_index = request.container_expert_index;
  state->container_expert_count = request.container_expert_count;
  state->payload =
      view.bytes().data() + (request.payload_offset - tensor.storage_offset);
  state->model_package_identity = request.package.get();
  state->storage_identity = view.storage_identity();
  return PackedGgufWeightBinding(std::move(state));
}

PackedGgufWeightBinding PackedGgufWeightBinding::retained_row_subrange(
    std::size_t count, std::size_t relative_bytes, std::size_t bytes) const {
  const auto offset = checked_add(state_->storage_offset, relative_bytes,
                                  "retained Transformer row range overflows");
  auto state = std::make_shared<State>(*state_);
  state->logical_n = count;
  state->storage_offset = offset;
  state->payload = state_->payload + relative_bytes;
  state->payload_bytes = bytes;
  if (state->four_bit_owner) {
    if (relative_bytes % state->physical_row_bytes)
      throw std::invalid_argument("common palette row view is misaligned");
    state->four_bit_first_row = checked_add(
        state->four_bit_first_row, relative_bytes / state->physical_row_bytes,
        "common palette row view overflows");
  }
  return PackedGgufWeightBinding(std::move(state));
}

PackedGgufWeightBinding make_packed_gguf_logical_tail_binding_for_test(
    const PackedGgufWeightBinding &binding, std::size_t logical_k) {
  if (!binding.is_valid())
    throw std::invalid_argument("direct packed CPU tail binding is invalid");
  const auto &current = *binding.state_;
  if (current.four_bit_owner)
    throw std::invalid_argument("common palette tail needs a new import plan");
  if (logical_k == 0 || logical_k >= current.logical_k ||
      logical_k % current.block_values == 0 ||
      (logical_k + current.block_values - 1) / current.block_values !=
          current.blocks_per_row)
    throw std::invalid_argument("direct packed CPU tail logical K is invalid");
  auto state = std::make_shared<PackedGgufWeightBinding::State>(current);
  state->logical_k = logical_k;
  return PackedGgufWeightBinding(std::move(state));
}

bool PackedGgufWeightBinding::is_valid() const noexcept {
  return state_ && state_->package && state_->tensor && state_->payload;
}

PackedGgufWeightFormat PackedGgufWeightBinding::format() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->format;
}

std::string_view PackedGgufWeightBinding::physical_format() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->physical_format;
}

std::string_view PackedGgufWeightBinding::tensor_name() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->tensor_name;
}

PackedGgufTensorRole PackedGgufWeightBinding::role() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->role;
}

std::size_t PackedGgufWeightBinding::logical_n() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->logical_n;
}

std::size_t PackedGgufWeightBinding::logical_k() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->logical_k;
}

std::size_t PackedGgufWeightBinding::block_values() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->block_values;
}

std::size_t PackedGgufWeightBinding::encoded_block_bytes() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->encoded_block_bytes;
}

std::size_t PackedGgufWeightBinding::blocks_per_row() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->blocks_per_row;
}

std::size_t PackedGgufWeightBinding::physical_row_bytes() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->physical_row_bytes;
}

std::size_t PackedGgufWeightBinding::payload_bytes() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->payload_bytes;
}

const std::uint8_t *PackedGgufWeightBinding::payload_data() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->payload;
}

std::size_t PackedGgufWeightBinding::storage_offset() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->storage_offset;
}

std::size_t PackedGgufWeightBinding::container_expert_index() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->container_expert_index;
}

std::size_t PackedGgufWeightBinding::container_expert_count() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->container_expert_count;
}

const void *PackedGgufWeightBinding::tensor_identity() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->tensor;
}

const void *PackedGgufWeightBinding::model_package_identity() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->model_package_identity;
}

const void *PackedGgufWeightBinding::storage_identity() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->storage_identity;
}

const std::shared_ptr<const PackedGgufModelPackage> &
PackedGgufWeightBinding::package() const noexcept {
  if (!is_valid())
    std::abort();
  return state_->package;
}

std::shared_ptr<const four_bit_import::Owner>
PackedGgufWeightBinding::four_bit_import_owner() const noexcept {
  return state_ ? state_->four_bit_owner : nullptr;
}

std::size_t PackedGgufWeightBinding::four_bit_first_row() const noexcept {
  return state_ ? state_->four_bit_first_row : 0;
}

} // namespace vulformer
