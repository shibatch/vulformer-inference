#pragma once

#include "core/bytes/byte_range.hpp"
#include "representation/four_bit_import/gguf_source_format.hpp"

#include <cstddef>

namespace vulformer::four_bit_import {

// A container-owned import transaction. The retained source and its exact
// expanded allocation plan travel together until the package admits the
// resident bytes and consumes the plan. No architecture selects an allocation
// size independently of the operation that will allocate it.
class PlannedGgufFourBitImport final {
public:
  PlannedGgufFourBitImport(bytes::ImmutableByteView source,
                           GgufSourceFormat format, std::size_t rows,
                           std::size_t logical_k);
  PlannedGgufFourBitImport(const PlannedGgufFourBitImport &) = delete;
  PlannedGgufFourBitImport &
  operator=(const PlannedGgufFourBitImport &) = delete;
  PlannedGgufFourBitImport(PlannedGgufFourBitImport &&) noexcept = default;
  PlannedGgufFourBitImport &
  operator=(PlannedGgufFourBitImport &&) noexcept = default;
  const Plan &plan() const noexcept { return plan_; }
  std::size_t source_bytes() const noexcept { return source_.bytes().size(); }
  std::size_t resident_bytes() const noexcept { return plan_.resident_bytes; }
  std::size_t decode_staging_bytes() const noexcept {
    return plan_.layout.decode_staging_bytes;
  }
  const void *source_storage_identity() const noexcept {
    return source_.storage_identity();
  }
  Owner build() &&;

private:
  bytes::ImmutableByteView source_;
  GgufSourceFormat format_;
  std::size_t rows_ = 0;
  std::size_t logical_k_ = 0;
  Plan plan_;
};

} // namespace vulformer::four_bit_import
