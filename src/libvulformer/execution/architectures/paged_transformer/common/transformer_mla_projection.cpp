#include "transformer_mla_projection.hpp"

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "tensor_arena.hpp"

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace vulformer {
namespace {

TensorDesc plane_desc(std::initializer_list<std::size_t> dimensions) {
  std::vector<std::int64_t> shape;
  for (const auto dimension : dimensions) {
    const auto extent = checked::try_narrow<std::int64_t>(dimension);
    if (!extent || !dimension)
      throw std::invalid_argument(
          "MLA projection dimension is not representable");
    shape.push_back(extent.value());
  }
  return TensorDesc::f32(std::move(shape));
}

// All views are derived from already validated plane extents. Their independent
// matrix identities retain the whole host plane without allocating head copies.
TransformerWeightParameter head_view(const TensorHandle &plane,
                                     std::size_t head, std::size_t n,
                                     std::size_t k,
                                     std::string_view source_name) {
  const auto desc = plane_desc({n, k});
  return ModelExecutionTensorBinding::parameter(TensorHandle(
      desc, plane.storage(), head * desc.byte_size, desc.byte_size),
      std::string(source_name));
}

} // namespace

TransformerMlaProjectionPlan::TransformerMlaProjectionPlan(
    TransformerMlaProjectionGeometry geometry, TransformerWeightParameter kv_b)
    : geometry_(geometry), source_(std::move(kv_b)) {
  const auto expanded =
      checked::try_add(geometry.nonrotary_width, geometry.value_width);
  const auto rows =
      expanded ? checked::try_multiply(geometry.heads, expanded.value())
               : checked::Result<std::size_t>::failure();
  if (!rows || source_.logical_n() != rows.value() ||
      source_.logical_k() != geometry.latent_width)
    throw std::invalid_argument("MLA projection source geometry is invalid");
  descriptors_ = {
      plane_desc(
          {geometry.heads, geometry.latent_width, geometry.nonrotary_width}),
      plane_desc({geometry.heads, geometry.value_width, geometry.latent_width}),
      plane_desc({geometry.latent_width})};
  TensorArenaLayout retained;
  retained.append(descriptors_[0], alignof(float));
  retained.append(descriptors_[1], alignof(float));
  retained_bytes_ = retained.bytes();
  retained.append(descriptors_[2], alignof(float));
  preparation_bytes_ = retained.bytes();
}

TransformerMlaProjectionWeights
TransformerMlaProjectionPlan::materialize() const {
  // Each descriptor owns separate storage so the temporary row cannot remain
  // pinned indirectly by the returned immutable matrices.
  std::array<TensorHandle, 3> tensors;
  for (std::size_t index = 0; index < tensors.size(); ++index) {
    const auto &desc = descriptors_[index];
    tensors[index] =
        TensorHandle(desc, TensorStorage::make_host(
                               Place::local_cpu(),
                               TensorMemoryKind::HostPageable, desc.byte_size));
  }
  auto *key = reinterpret_cast<float *>(tensors[0].storage()->host_ptr());
  auto *value = reinterpret_cast<float *>(tensors[1].storage()->host_ptr());
  const auto row =
      std::span(reinterpret_cast<float *>(tensors[2].storage()->host_ptr()),
                geometry_.latent_width);
  const auto expanded = geometry_.nonrotary_width + geometry_.value_width;
  for (std::size_t head = 0; head < geometry_.heads; ++head) {
    for (std::size_t column = 0; column < expanded; ++column) {
      copy_transformer_cpu_weight_row(source_, head * expanded + column, row);
      if (column < geometry_.nonrotary_width) {
        for (std::size_t latent = 0; latent < row.size(); ++latent)
          key[(head * geometry_.latent_width + latent) *
                  geometry_.nonrotary_width +
              column] = row[latent];
      } else {
        std::copy(row.begin(), row.end(),
                  value + (head * geometry_.value_width + column -
                           geometry_.nonrotary_width) *
                              geometry_.latent_width);
      }
    }
  }
  TransformerMlaProjectionWeights weights;
  weights.key_transpose.reserve(geometry_.heads);
  weights.value.reserve(geometry_.heads);
  for (std::size_t head = 0; head < geometry_.heads; ++head) {
    weights.key_transpose.push_back(head_view(
        tensors[0], head, geometry_.latent_width, geometry_.nonrotary_width,
        source_.source_name()));
    weights.value.push_back(head_view(tensors[1], head, geometry_.value_width,
                                      geometry_.latent_width,
                                      source_.source_name()));
  }
  return weights;
}

} // namespace vulformer
