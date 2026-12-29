#include "representation/four_bit_import/gguf_import_plan.hpp"

#include <stdexcept>
#include <utility>

namespace vulformer::four_bit_import {

PlannedGgufFourBitImport::PlannedGgufFourBitImport(
    bytes::ImmutableByteView source, GgufSourceFormat format, std::size_t rows,
    std::size_t logical_k)
    : source_(std::move(source)), format_(format), rows_(rows),
      logical_k_(logical_k) {
  if (!source_.owner() || !source_.storage_identity())
    throw std::invalid_argument("GGUF four-bit import source has no owner");
  plan_ = plan_exact_source_matrix(make_gguf_four_bit_source_matrix_view(
      format_, source_.bytes(), rows_, logical_k_));
}

Owner PlannedGgufFourBitImport::build() && {
  if (!source_.owner())
    throw std::logic_error("GGUF four-bit import plan was already consumed");
  auto result = build_exact_source_matrix(
      make_gguf_four_bit_source_matrix_view(format_, source_.bytes(), rows_,
                                            logical_k_),
      plan_);
  source_ = {};
  plan_ = {};
  return result;
}

} // namespace vulformer::four_bit_import
