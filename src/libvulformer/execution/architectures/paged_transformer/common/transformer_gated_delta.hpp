#pragma once

#include "execution/model_instance/transformer_weight_parameter.hpp"
#include "execution/protocol/gated_delta_head_order.hpp"
#include "model_utils.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace vulformer {

enum class GatedDeltaOutputGate { Silu, Sigmoid };

// Source-resolved dimensions for fused or separate gated-delta projections. This is
// numerical geometry, not a model-family identity or a paged-KV layout.
class TransformerGatedDeltaGeometry {
public:
  TransformerGatedDeltaGeometry(std::size_t key_heads, std::size_t value_heads,
                               std::size_t key_dim, std::size_t value_dim,
                               std::size_t convolution_kernel,
                               GatedDeltaHeadOrder head_order =
                                   GatedDeltaHeadOrder::GroupedByKey,
                               GatedDeltaOutputGate output_gate =
                                   GatedDeltaOutputGate::Silu)
      : key_heads_(key_heads), value_heads_(value_heads), key_dim_(key_dim),
        value_dim_(value_dim), kernel_(convolution_kernel),
        head_order_(head_order), output_gate_(output_gate) {
    if (!key_heads_ || !value_heads_ || value_heads_ % key_heads_ ||
        !key_dim_ || !value_dim_ || !kernel_)
      throw std::invalid_argument(
          "invalid gated delta head/convolution geometry");
    // Resolve every extent through the canonical checked descriptor owner.
    (void)state_desc();
    (void)history_desc();
    (void)to_int64_checked(qkvz_width());
    (void)to_int64_checked(beta_decay_width());
  }
  GatedDeltaHeadOrder head_order() const noexcept { return head_order_; }
  GatedDeltaOutputGate output_gate() const noexcept { return output_gate_; }
  std::size_t key_heads() const noexcept { return key_heads_; }
  std::size_t value_heads() const noexcept { return value_heads_; }
  std::size_t key_dim() const noexcept { return key_dim_; }
  std::size_t value_dim() const noexcept { return value_dim_; }
  std::size_t convolution_kernel() const noexcept { return kernel_; }
  std::size_t key_width() const { return checked_mul(key_heads_, key_dim_); }
  std::size_t value_width() const {
    return checked_mul(value_heads_, value_dim_);
  }
  std::size_t convolution_width() const {
    return checked_add(checked_mul(kQueryAndKeyPlanes, key_width()),
                       value_width());
  }
  std::size_t qkvz_width() const {
    return checked_add(convolution_width(), value_width());
  }
  std::size_t beta_decay_width() const {
    return checked_mul(kBetaAndDecayPlanes, value_heads_);
  }
  TensorDesc state_desc() const {
    return TensorDesc::f32({to_int64_checked(value_heads_),
                            to_int64_checked(key_dim_),
                            to_int64_checked(value_dim_)});
  }
  TensorDesc history_desc() const {
    return TensorDesc::f32(
        {to_int64_checked(convolution_width()), to_int64_checked(kernel_)});
  }

private:
  static constexpr std::size_t kQueryAndKeyPlanes = 2;
  static constexpr std::size_t kBetaAndDecayPlanes = 2;
  std::size_t key_heads_, value_heads_, key_dim_, value_dim_, kernel_;
  GatedDeltaHeadOrder head_order_;
  GatedDeltaOutputGate output_gate_;
};

// The projection sources remain intact. Unpacking into semantic Q/K/V/Z and
// beta/decay planes belongs to common lowering, never to a payload rewrite.
struct TransformerGatedDeltaLayerParameters {
  TransformerWeightParameter input_projection_weight;
  TransformerWeightParameter gate_projection_weight;
  ModelExecutionTensorBinding convolution_weight;
  ModelExecutionTensorBinding decay_log_weight;
  ModelExecutionTensorBinding time_bias;
  ModelExecutionTensorBinding gated_norm_weight;
  // Absent: grouped fused Q/K/V/Z input. Present: planar Q/K/V input plus
  // a separate Z matrix. Retain either actual source without payload joining.
  std::optional<TransformerWeightParameter> z_projection_weight;
  // Absent: grouped fused B/A. Present: gate_projection_weight is the actual B
  // source and this is the independent A source; neither payload is joined.
  std::optional<TransformerWeightParameter> decay_projection_weight;

  // Canonical source inventory for capacity, residency and feature selection.
  // Null optional sources neither consume storage nor participate in tuning.
  auto projections() const noexcept {
    using Entry = std::pair<std::string_view, const TransformerWeightParameter *>;
    return std::array<Entry, 4>{{
        {"input", &input_projection_weight}, {"gates", &gate_projection_weight},
        {"z", z_projection_weight ? &*z_projection_weight : nullptr},
        {"alpha", decay_projection_weight ? &*decay_projection_weight : nullptr}}};
  }
};

enum class TransformerAttentionKind { PagedSoftmax, GatedDelta };

} // namespace vulformer
