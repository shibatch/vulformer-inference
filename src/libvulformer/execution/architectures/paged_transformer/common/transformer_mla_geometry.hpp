#pragma once

#include "core/checked/checked.hpp"
#include "execution/model_instance/transformer_weight_parameter.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace vulformer {

struct TransformerMlaProjectionGeometry {
  std::size_t heads = 0;
  std::size_t nonrotary_width = 0;
  std::size_t latent_width = 0;
  std::size_t value_width = 0;
};

// Resolves the distinct raw projection, compact page and attention-output
// widths before a profile plans resources. Latent and rotary widths are
// independent; a rotary page need not be narrower than the latent page.
class TransformerMlaAttentionGeometry {
public:
  TransformerMlaAttentionGeometry(TransformerMlaProjectionGeometry projection,
                                  std::size_t rotary_width,
                                  std::size_t query_low_rank_width = 0)
      : projection_(projection), rotary_width_(rotary_width),
        query_low_rank_width_(query_low_rank_width) {
    if (!projection.heads || !projection.nonrotary_width ||
        !projection.latent_width || !projection.value_width || !rotary_width ||
        rotary_width % 2)
      throw std::invalid_argument("invalid MLA attention geometry");
    const auto add = [](std::size_t left, std::size_t right) {
      const auto result = checked::try_add(left, right);
      if (!result)
        throw std::overflow_error("MLA attention width overflows");
      return result.value();
    };
    const auto per_head = [&](std::size_t width) {
      const auto result = checked::try_multiply(projection.heads, width);
      if (!result)
        throw std::overflow_error("MLA attention width overflows");
      return result.value();
    };
    raw_query_head_width_ = add(projection.nonrotary_width, rotary_width);
    raw_query_width_ = per_head(raw_query_head_width_);
    raw_key_width_ = add(projection.latent_width, rotary_width);
    latent_query_width_ = per_head(projection.latent_width);
    rotary_query_width_ = per_head(rotary_width);
    output_width_ = per_head(projection.value_width);
  }

  const TransformerMlaProjectionGeometry &projection() const noexcept {
    return projection_;
  }
  std::size_t rotary_width() const noexcept { return rotary_width_; }
  std::size_t query_low_rank_width() const noexcept {
    return query_low_rank_width_;
  }
  std::size_t raw_query_head_width() const noexcept {
    return raw_query_head_width_;
  }
  std::size_t raw_query_width() const noexcept { return raw_query_width_; }
  std::size_t raw_key_width() const noexcept { return raw_key_width_; }
  std::size_t latent_query_width() const noexcept {
    return latent_query_width_;
  }
  std::size_t rotary_query_width() const noexcept {
    return rotary_query_width_;
  }
  std::size_t output_width() const noexcept { return output_width_; }

private:
  TransformerMlaProjectionGeometry projection_;
  std::size_t rotary_width_;
  std::size_t query_low_rank_width_;
  std::size_t raw_query_head_width_ = 0;
  std::size_t raw_query_width_ = 0;
  std::size_t raw_key_width_ = 0;
  std::size_t latent_query_width_ = 0;
  std::size_t rotary_query_width_ = 0;
  std::size_t output_width_ = 0;
};

// Immutable per-head matrix views share two owned planes. The common grouped
// matrix provider can select heads with constant IDs exactly as it selects any
// other matrix bank; no head-specific arithmetic or warm preparation is needed.
struct TransformerMlaProjectionWeights {
  std::vector<TransformerWeightParameter> key_transpose;
  std::vector<TransformerWeightParameter> value;
};

} // namespace vulformer
