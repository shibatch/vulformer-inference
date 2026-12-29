#pragma once

#include "core/bytes/byte_range.hpp"
#include "representation/four_bit_import/gguf_source_format.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vulformer::four_bit_import {

struct Q4ZeroImportPlan {
  std::size_t source_bytes = 0;
  std::size_t resident_bytes = 0;
  std::size_t decode_staging_bytes = 0;
  std::size_t rows = 0;
  std::size_t logical_k = 0;
};

// Q1_0, Q2_0 and ternary GGUF blocks use a binary16 scale and small integer
// codes. Their exact Float32 values fit Q4_0 without a new numerical format.
// The retained source, representability proof and allocation plan remain one
// owner until the caller admits the resident bytes and consumes build().
class PlannedGgufQ4ZeroImport final {
public:
  PlannedGgufQ4ZeroImport(bytes::ImmutableByteView source,
                          GgufSourceFormat format, std::size_t rows,
                          std::size_t logical_k);
  PlannedGgufQ4ZeroImport(const PlannedGgufQ4ZeroImport &) = delete;
  PlannedGgufQ4ZeroImport &
  operator=(const PlannedGgufQ4ZeroImport &) = delete;
  PlannedGgufQ4ZeroImport(PlannedGgufQ4ZeroImport &&) noexcept = default;
  PlannedGgufQ4ZeroImport &
  operator=(PlannedGgufQ4ZeroImport &&) noexcept = default;

  const Q4ZeroImportPlan &plan() const noexcept { return plan_; }
  const void *source_storage_identity() const noexcept {
    return source_.storage_identity();
  }
  std::vector<std::uint8_t> build() &&;

private:
  bytes::ImmutableByteView source_;
  GgufSourceFormat format_;
  Q4ZeroImportPlan plan_;
  bool consumed_ = false;
};

} // namespace vulformer::four_bit_import
