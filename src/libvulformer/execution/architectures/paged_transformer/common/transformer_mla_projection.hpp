#pragma once

#include "transformer_mla_geometry.hpp"

#include <array>
#include <span>

namespace vulformer {

// Owns the selected cold expansion inventory. KV-B remains in its original
// source representation; only KB^T[H,L,D] and VB[H,V,L] survive construction.
// The third descriptor is one bounded source-row scratch, released on return.
class TransformerMlaProjectionPlan {
public:
  TransformerMlaProjectionPlan(TransformerMlaProjectionGeometry geometry,
                               TransformerWeightParameter kv_b);
  const TransformerMlaProjectionGeometry &geometry() const noexcept {
    return geometry_;
  }
  std::span<const TensorDesc> resource_descriptors() const noexcept {
    return descriptors_;
  }
  std::size_t retained_host_bytes() const noexcept { return retained_bytes_; }
  std::size_t preparation_host_bytes() const noexcept {
    return preparation_bytes_;
  }
  TransformerMlaProjectionWeights materialize() const;

private:
  TransformerMlaProjectionGeometry geometry_;
  TransformerWeightParameter source_;
  std::array<TensorDesc, 3> descriptors_;
  std::size_t retained_bytes_ = 0;
  std::size_t preparation_bytes_ = 0;
};

} // namespace vulformer
