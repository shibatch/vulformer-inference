#pragma once

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "tensor_handle.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace vulformer {

// Identifies one internally dense semantic block in the physical cohort bank.
enum class PhysicalAttentionBridgeSemantic { Query, Key, Value, Context };

// Describes one aligned, row-dense semantic range within pooled storage.
struct PhysicalAttentionBridgeSlice {
  std::size_t offset_bytes = 0;
  std::size_t size_bytes = 0;
  std::size_t row_width = 0;
  TensorDType dtype = TensorDType::Float32;
};

// Freezes the four semantic slices owned by one cohort generation.
struct PhysicalAttentionBridgeLayout {
  std::size_t rows = 0;
  PhysicalAttentionBridgeSlice query;
  PhysicalAttentionBridgeSlice key;
  PhysicalAttentionBridgeSlice value;
  PhysicalAttentionBridgeSlice context;
  std::size_t total_bytes = 0;
};

// The four consumers need not have the same head geometry. In particular MLA
// stores latent keys and rotary keys separately from its expanded context.
struct PhysicalAttentionBridgeWidths {
  std::size_t query = 0;
  std::size_t key = 0;
  std::size_t value = 0;
  std::size_t context = 0;
};

// Carries only service- and model-derived maxima into capacity planning.
struct PhysicalAttentionBridgePoolGeometry {
  std::size_t maximum_live_cohorts = 0;
  std::size_t maximum_members_per_cohort = 0;
  std::size_t maximum_rows_per_cohort = 0;
  std::size_t maximum_query_width = 0;
  std::size_t maximum_kv_width = 0;
  std::size_t semantic_alignment_bytes = 0;
  // GCD of every possible Context row stride in this exact model profile.
  std::size_t row_stride_alignment_bytes = 1;
  // Q/K/V retain the selected activation representation; Context remains
  // Float32 because the CPU attention owner produces Float32 output.
  TensorDType activation_dtype = TensorDType::Float32;
  std::size_t maximum_value_width = 0;
  std::size_t maximum_context_width = 0;
  // Context may overwrite only the same member's already published query
  // rows. Every layer admitted by this geometry must have matching strides.
  bool share_query_context_staging_rows = false;

  PhysicalAttentionBridgeWidths maximum_widths() const noexcept {
    return {maximum_query_width, maximum_kv_width,
            maximum_value_width ? maximum_value_width : maximum_kv_width,
            maximum_context_width ? maximum_context_width
                                  : maximum_query_width};
  }
};

// Separates every independently one-short pool construction resource.
struct PhysicalAttentionBridgePoolLimits {
  std::size_t banks = 0;
  std::size_t member_entries = 0;
  std::size_t row_entries = 0;
  std::size_t device_bytes = 0;
  std::size_t staging_bytes = 0;
};

// A CPU return consumes one member's Context. The layout still requires
// nonempty Q/K/V semantics; one guard element retains that same invariant.
inline PhysicalAttentionBridgeWidths
physical_attention_bridge_context_widths(std::size_t context) {
  constexpr std::size_t unused_input_guard_width = 1;
  return {unused_input_guard_width, unused_input_guard_width,
          unused_input_guard_width, context};
}
inline PhysicalAttentionBridgePoolGeometry
physical_attention_bridge_context_geometry(
    PhysicalAttentionBridgePoolGeometry geometry) {
  const auto widths = physical_attention_bridge_context_widths(
      geometry.maximum_widths().context);
  geometry.maximum_members_per_cohort = 1;
  geometry.maximum_query_width = widths.query;
  geometry.maximum_kv_width = widths.key;
  geometry.maximum_value_width = widths.value;
  geometry.maximum_context_width = widths.context;
  geometry.share_query_context_staging_rows = false;
  return geometry;
}

// Computes aligned semantic-major ranges with no fixture-specific geometry.
inline PhysicalAttentionBridgeLayout plan_physical_attention_bridge_layout(
    std::size_t rows, PhysicalAttentionBridgeWidths widths,
    std::size_t semantic_alignment_bytes,
    TensorDType activation_dtype = TensorDType::Float32);
inline PhysicalAttentionBridgeLayout plan_physical_attention_bridge_layout(
    std::size_t rows, std::size_t query_width, std::size_t kv_width,
    std::size_t semantic_alignment_bytes,
    TensorDType activation_dtype = TensorDType::Float32);

// Derives exact construction limits from service capacity and model widths.
inline PhysicalAttentionBridgePoolLimits plan_physical_attention_bridge_pool(
    const PhysicalAttentionBridgePoolGeometry &geometry);

class PhysicalAttentionBridgeHostBank;

// The selected CPU bridge owns pageable semantic-major operands separately
// from coherent device staging. Planning and allocation use the same layout;
// GPU-only programs need not construct this resource.
class PhysicalAttentionBridgeHostPlan {
public:
  PhysicalAttentionBridgeHostPlan(std::size_t rows,
                                  PhysicalAttentionBridgeWidths widths,
                                  TensorDType activation_dtype);
  std::size_t bytes() const noexcept { return layout_.total_bytes; }
  PhysicalAttentionBridgeHostBank allocate() const;

private:
  PhysicalAttentionBridgeLayout layout_;
};

class PhysicalAttentionBridgeHostBank {
public:
  PhysicalAttentionBridgeHostBank(PhysicalAttentionBridgeHostBank &&) noexcept =
      default;
  PhysicalAttentionBridgeHostBank &
  operator=(PhysicalAttentionBridgeHostBank &&) noexcept = default;
  PhysicalAttentionBridgeHostBank(const PhysicalAttentionBridgeHostBank &) =
      delete;
  PhysicalAttentionBridgeHostBank &
  operator=(const PhysicalAttentionBridgeHostBank &) = delete;
  std::size_t bytes() const noexcept {
    return storage_ ? layout_.total_bytes : 0;
  }
  TensorHandle slice(PhysicalAttentionBridgeSemantic semantic,
                     std::size_t row_width, std::size_t row_begin,
                     std::size_t row_count) const;

private:
  friend class PhysicalAttentionBridgeHostPlan;
  explicit PhysicalAttentionBridgeHostBank(
      PhysicalAttentionBridgeLayout layout);
  PhysicalAttentionBridgeLayout layout_;
  std::shared_ptr<TensorStorage> storage_;
};

namespace physical_attention_bridge_detail {
[[noreturn]] inline void bridge_invariant_fault() noexcept {
  process_fatal_invariant("physical attention bridge cohort authority");
}

inline std::size_t checked_add(std::size_t left, std::size_t right,
                               const char *message) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::length_error(message);
  return result.value();
}

inline std::size_t checked_multiply(std::size_t left, std::size_t right,
                                    const char *message) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::length_error(message);
  return result.value();
}

inline std::size_t align_up(std::size_t value, std::size_t alignment) {
  const auto result = checked::try_align_up(value, alignment);
  if (!result)
    throw std::length_error("attention bridge alignment overflows");
  return result.value();
}

inline const PhysicalAttentionBridgeSlice &
semantic_slice(const PhysicalAttentionBridgeLayout &layout,
               PhysicalAttentionBridgeSemantic semantic) noexcept {
  switch (semantic) {
  case PhysicalAttentionBridgeSemantic::Query:
    return layout.query;
  case PhysicalAttentionBridgeSemantic::Key:
    return layout.key;
  case PhysicalAttentionBridgeSemantic::Value:
    return layout.value;
  case PhysicalAttentionBridgeSemantic::Context:
    return layout.context;
  }
  bridge_invariant_fault();
}

inline TensorHandle
bank_compact_slice(const PhysicalAttentionBridgeLayout &layout,
                   const std::shared_ptr<TensorStorage> &storage,
                   PhysicalAttentionBridgeSemantic semantic,
                   std::size_t row_width, std::size_t row_begin,
                   std::size_t row_count) {
  const auto &allocated = semantic_slice(layout, semantic);
  if (!row_width || row_width > allocated.row_width || !row_count ||
      row_begin > layout.rows || row_count > layout.rows - row_begin)
    throw std::invalid_argument(
        "invalid compact physical attention bridge row slice");
  const auto element_bytes = tensor_dtype_size(allocated.dtype);
  const auto row_bytes =
      checked_multiply(row_width, element_bytes,
                       "compact physical attention bridge row bytes overflow");
  const auto offset = checked_add(
      allocated.offset_bytes,
      checked_multiply(row_begin, row_bytes,
                       "compact physical attention bridge offset overflows"),
      "compact physical attention bridge offset overflows");
  const auto bytes = checked_multiply(
      row_count, row_bytes, "compact physical attention bridge size overflows");
  if (bytes > allocated.size_bytes ||
      offset - allocated.offset_bytes > allocated.size_bytes - bytes)
    throw std::invalid_argument(
        "compact physical attention bridge slice exceeds allocation");
  return TensorHandle(
      TensorDesc(allocated.dtype, {static_cast<std::int64_t>(row_count),
                                   static_cast<std::int64_t>(row_width)}),
      storage, offset, bytes);
}

inline PhysicalAttentionBridgeLayout plan_staging_layout(
    PhysicalAttentionBridgeLayout layout, bool share_query_context_rows) {
  if (share_query_context_rows) {
    if (layout.query.size_bytes != layout.context.size_bytes)
      throw std::invalid_argument("attention staging row strides differ");
    layout.total_bytes = layout.context.offset_bytes;
    layout.context.offset_bytes = layout.query.offset_bytes;
  }
  return layout;
}

} // namespace physical_attention_bridge_detail

inline PhysicalAttentionBridgeLayout plan_physical_attention_bridge_layout(
    std::size_t rows, std::size_t query_width, std::size_t kv_width,
    std::size_t semantic_alignment_bytes, TensorDType activation_dtype) {
  return plan_physical_attention_bridge_layout(
      rows, {query_width, kv_width, kv_width, query_width},
      semantic_alignment_bytes, activation_dtype);
}

inline PhysicalAttentionBridgeLayout plan_physical_attention_bridge_layout(
    std::size_t rows, PhysicalAttentionBridgeWidths widths,
    std::size_t semantic_alignment_bytes, TensorDType activation_dtype) {
  const auto activation_bytes = tensor_dtype_size(activation_dtype);
  if (!rows || !widths.query || !widths.key || !widths.value ||
      !widths.context || !semantic_alignment_bytes ||
      (activation_dtype != TensorDType::Float32 &&
       activation_dtype != TensorDType::Float16 &&
       activation_dtype != TensorDType::BFloat16) ||
      (semantic_alignment_bytes % sizeof(float)) != 0 ||
      (semantic_alignment_bytes % activation_bytes) != 0)
    throw std::invalid_argument("invalid physical attention bridge geometry");
  const auto tensor_dimension_limit =
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
  if (rows > tensor_dimension_limit || widths.query > tensor_dimension_limit ||
      widths.key > tensor_dimension_limit ||
      widths.value > tensor_dimension_limit ||
      widths.context > tensor_dimension_limit)
    throw std::length_error("physical attention bridge dimension overflows");
  constexpr auto message = "physical attention bridge layout overflows";
  PhysicalAttentionBridgeLayout result;
  result.rows = rows;
  std::size_t cursor = 0;
  auto append = [&](std::size_t width, TensorDType dtype,
                    PhysicalAttentionBridgeSlice &slice) {
    cursor = physical_attention_bridge_detail::align_up(
        cursor, semantic_alignment_bytes);
    slice.offset_bytes = cursor;
    slice.row_width = width;
    slice.dtype = dtype;
    slice.size_bytes = physical_attention_bridge_detail::checked_multiply(
        physical_attention_bridge_detail::checked_multiply(rows, width,
                                                           message),
        tensor_dtype_size(dtype), message);
    cursor = physical_attention_bridge_detail::checked_add(
        cursor, slice.size_bytes, message);
  };
  append(widths.query, activation_dtype, result.query);
  append(widths.key, activation_dtype, result.key);
  append(widths.value, activation_dtype, result.value);
  append(widths.context, TensorDType::Float32, result.context);
  result.total_bytes = cursor;
  return result;
}

inline PhysicalAttentionBridgePoolLimits plan_physical_attention_bridge_pool(
    const PhysicalAttentionBridgePoolGeometry &geometry) {
  if (!geometry.maximum_live_cohorts || !geometry.maximum_members_per_cohort ||
      !geometry.maximum_rows_per_cohort || !geometry.maximum_query_width ||
      !geometry.maximum_kv_width || !geometry.semantic_alignment_bytes)
    throw std::invalid_argument("invalid physical attention bridge capacity");
  const auto bank_layout = plan_physical_attention_bridge_layout(
      geometry.maximum_rows_per_cohort, geometry.maximum_widths(),
      geometry.semantic_alignment_bytes, geometry.activation_dtype);
  constexpr auto message = "physical attention bridge capacity overflows";
  const auto bank_stride = physical_attention_bridge_detail::align_up(
      bank_layout.total_bytes, geometry.semantic_alignment_bytes);
  const auto staging_layout =
      physical_attention_bridge_detail::plan_staging_layout(
          bank_layout, geometry.share_query_context_staging_rows);
  const auto staging_stride = physical_attention_bridge_detail::align_up(
      staging_layout.total_bytes, geometry.semantic_alignment_bytes);
  const auto rows = physical_attention_bridge_detail::checked_multiply(
      geometry.maximum_live_cohorts, geometry.maximum_rows_per_cohort, message);
  const auto bytes = physical_attention_bridge_detail::checked_multiply(
      geometry.maximum_live_cohorts, bank_stride, message);
  return {geometry.maximum_live_cohorts,
          physical_attention_bridge_detail::checked_multiply(
              geometry.maximum_live_cohorts,
              geometry.maximum_members_per_cohort, message),
          rows, bytes,
          physical_attention_bridge_detail::checked_multiply(
              geometry.maximum_live_cohorts, staging_stride, message)};
}

inline PhysicalAttentionBridgeHostPlan::PhysicalAttentionBridgeHostPlan(
    std::size_t rows, PhysicalAttentionBridgeWidths widths,
    TensorDType activation_dtype)
    : layout_(plan_physical_attention_bridge_layout(
          rows, widths, alignof(float), activation_dtype)) {}
inline PhysicalAttentionBridgeHostBank
PhysicalAttentionBridgeHostPlan::allocate() const {
  return PhysicalAttentionBridgeHostBank(layout_);
}
inline PhysicalAttentionBridgeHostBank::PhysicalAttentionBridgeHostBank(
    PhysicalAttentionBridgeLayout layout)
    : layout_(std::move(layout)),
      storage_(TensorStorage::make_host(Place::local_cpu(),
                                        TensorMemoryKind::HostPageable,
                                        layout_.total_bytes)) {}
inline TensorHandle PhysicalAttentionBridgeHostBank::slice(
    PhysicalAttentionBridgeSemantic semantic, std::size_t row_width,
    std::size_t row_begin, std::size_t row_count) const {
  if (!storage_)
    throw std::logic_error("physical attention host bank is empty");
  return physical_attention_bridge_detail::bank_compact_slice(
      layout_, storage_, semantic, row_width, row_begin, row_count);
}

} // namespace vulformer
