#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#include "core/checked/checked.hpp"
#include "core/cpu_isa_capabilities.hpp"
#include "core/process_fatal.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_block32_int16.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#if (defined(__i386__) || defined(__x86_64__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VULFORMER_CPU_ATTENTION_AVX512 1
#endif

namespace vulformer {
namespace {
// One online-summary update across independent value channels. Do not fuse
// the two products with the add: the existing FP32 rounding order is retained.
void update_value_block32(float *sum, const float *values,
                          float old_scale, float weight) noexcept {
  for (std::size_t lane = 0; lane < 32; ++lane)
    sum[lane] = sum[lane] * old_scale + weight * values[lane];
}
#ifdef VULFORMER_CPU_ATTENTION_AVX512
// Both operands are signed16; a32-channel Q10 block is bounded by
// 32*32639*511=533712928, so the exact integer sum fits INT32.
__attribute__((target("avx512f,avx512bw,avx512vnni")))
std::int32_t integer_qk_block32(const std::int16_t *query,
                               const std::int16_t *key) noexcept {
  return _mm512_reduce_add_epi32(_mm512_dpwssd_epi32(
      _mm512_setzero_si512(), _mm512_loadu_si512(query),
      _mm512_loadu_si512(key)));
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
std::array<std::int32_t, 2> integer_qk_q4_groups(const std::int16_t *query,
                                                 const std::int16_t *key) noexcept {
  const auto pairs = _mm512_dpwssd_epi32(_mm512_setzero_si512(),
      _mm512_loadu_si512(query), _mm512_loadu_si512(key));
  constexpr __mmask16 first_group = 0x00ff;
  constexpr __mmask16 second_group = 0xff00;
  return {_mm512_mask_reduce_add_epi32(first_group, pairs),
          _mm512_mask_reduce_add_epi32(second_group, pairs)};
}

__attribute__((target("avx512f")))
void update_value_block32_avx512(float *sum, const float *values,
                                 float old_scale, float weight) noexcept {
  const auto previous = _mm512_set1_ps(old_scale);
  const auto current = _mm512_set1_ps(weight);
  const auto first = _mm512_add_ps(
      _mm512_mul_ps(_mm512_loadu_ps(sum), previous),
      _mm512_mul_ps(_mm512_loadu_ps(values), current));
  const auto second = _mm512_add_ps(
      _mm512_mul_ps(_mm512_loadu_ps(sum + 16), previous),
      _mm512_mul_ps(_mm512_loadu_ps(values + 16), current));
  _mm512_storeu_ps(sum, first);
  _mm512_storeu_ps(sum + 16, second);
}
#endif

const float *read(const ModelExecutionTensorBinding &b) noexcept {
  return reinterpret_cast<const float *>(b.tensor().storage()->host_ptr() +
                                         b.tensor().offset_bytes());
}
float *write(const ModelExecutionTensorBinding &b) noexcept {
  return reinterpret_cast<float *>(b.tensor().storage()->host_ptr() +
                                   b.tensor().offset_bytes());
}
void require_float32(const ModelExecutionTensorBinding &b,
                     ModelExecutionTensorBindingRole role,
                     std::vector<int64_t> shape, const char *name) {
  b.validate();
  if (!is_local_host_pageable_float32_binding(
          b, role, TensorDesc::f32(std::move(shape))))
    throw std::runtime_error(std::string("invalid paged cached attention ") +
                             name);
}
// Summary buffers may retain the horizon's full capacity while only the
// current visibility's task prefix is executed.
void require_summary(const ModelExecutionTensorBinding &binding,
                     std::size_t tasks, std::optional<std::int64_t> width,
                     const char *name) {
  const auto &shape = binding.tensor().desc().shape;
  if (shape.size() != (width ? 2U : 1U) || shape[0] < 0 ||
      static_cast<std::size_t>(shape[0]) < tasks ||
      (width && shape[1] != *width))
    throw std::runtime_error(
        std::string("invalid paged attention summary capacity: ") + name);
  require_float32(binding, ModelExecutionTensorBindingRole::Output, shape,
                  name);
}
void require_activation(const ModelExecutionTensorBinding &binding,
                        ModelExecutionTensorBindingRole role,
                        ActivationStorageMode mode,
                        std::vector<std::int64_t> shape, const char *name) {
  try {
    validate_cpu_activation_binding(binding, role, mode, shape, name);
  } catch (const std::runtime_error &) {
    throw std::runtime_error(std::string("invalid paged cached attention ") +
                             name);
  }
}
size_t checked_mul(size_t left, size_t right, const char *name) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::runtime_error(std::string("paged cached attention ") + name +
                             " overflows");
  return result.value();
}
size_t admitted_index_mul(size_t left, size_t right) noexcept {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
  return result.value();
}
size_t admitted_index_add(size_t left, size_t right) noexcept {
  const auto result = checked::try_add(left, right);
  if (!result)
    ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
  return result.value();
}
bool overlap(const TensorHandle &a, const TensorHandle &b) noexcept {
  if (a.storage() != b.storage())
    return false;
  return a.offset_bytes() < b.offset_bytes() + b.desc().byte_size &&
         b.offset_bytes() < a.offset_bytes() + a.desc().byte_size;
}
bool pointer_overlap(const TensorHandle &a, const float *p, size_t count) {
  const size_t bytes = checked_mul(count, sizeof(float), "page byte range");
  const auto begin = reinterpret_cast<std::uintptr_t>(a.storage()->host_ptr() +
                                                      a.offset_bytes());
  const auto other = reinterpret_cast<std::uintptr_t>(p);
  const auto tensor_bytes =
      checked::try_narrow<std::uintptr_t>(a.desc().byte_size);
  const auto page_bytes = checked::try_narrow<std::uintptr_t>(bytes);
  const auto end = tensor_bytes ? checked::try_add(begin, tensor_bytes.value())
                                : checked::Result<std::uintptr_t>::failure();
  const auto other_end = page_bytes
                             ? checked::try_add(other, page_bytes.value())
                             : checked::Result<std::uintptr_t>::failure();
  if (!end || !other_end)
    throw std::runtime_error("paged cached attention address range overflows");
  return begin < other_end.value() && other < end.value();
}
bool pointer_overlap(const TensorHandle &a, const std::byte *p, size_t bytes) {
  const auto begin = reinterpret_cast<std::uintptr_t>(a.storage()->host_ptr() +
                                                      a.offset_bytes());
  const auto other = reinterpret_cast<std::uintptr_t>(p);
  const auto end = checked::try_add(begin, a.desc().byte_size);
  const auto other_end = checked::try_add(other, bytes);
  if (!end || !other_end)
    throw std::runtime_error("paged cached attention byte range overflows");
  return begin < other_end.value() && other < end.value();
}
float transform(float score, AttentionScoreTransform kind,
                float parameter) noexcept {
  return kind == AttentionScoreTransform::Softcap
             ? std::tanh(score / parameter) * parameter
             : score;
}

// Bound overflowed Float16 operands at this Float32 attention boundary while
// leaving the canonical Float16 RNE conversion and Float32 inputs unchanged.
float attention_operand(float value, bool float16_input) noexcept {
  if (float16_input && std::isinf(value))
    return std::copysign(65504.0f, value);
  return value;
}
} // namespace

// Resolve the physical query width before descriptor or scratch acquisition.
int CpuFloat32PagedCachedAttentionConfig::query_head_dimension() const {
  if (!compact_rotary_head_dim)
    return key_head_dim;
  if (*compact_rotary_head_dim <= 0 || key_head_dim <= 0 ||
      value_head_dim != key_head_dim)
    throw std::invalid_argument("compact CPU attention geometry is invalid");
  const auto width = checked::try_add(key_head_dim, *compact_rotary_head_dim);
  if (!width)
    throw std::overflow_error("compact CPU attention query width overflows");
  return width.value();
}

namespace {

struct PagedAttentionVisibleRange {
  int begin;
  int end;
};

PagedAttentionVisibleRange visible_key_range(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::span<const int> positions, std::size_t row, int image_block_end,
    int image_block_begin) {
  const auto position = positions[row];
  if (position < 0 || position == std::numeric_limits<int>::max())
    throw std::runtime_error("paged cached attention task position is invalid");
  if (config.bidirectional_canvas) {
    const auto first = positions.front();
    const auto begin = config.visibility == PagedCachedAttentionVisibility::SlidingCausal
        ? std::max(0, first - (config.sliding_window - 1))
        : 0;
    return {begin, positions.back() + 1};
  }
  const auto causal_end = position + 1;
  if (config.selected_groups)
    return {0, static_cast<int>(config.selected_groups->token_count(causal_end))};
  if (image_block_end != 0 && image_block_end < causal_end)
    throw std::invalid_argument("image block ends before its attention row");
  if (config.visibility == PagedCachedAttentionVisibility::FullCausal)
    return {0, config.full_attention_image_blocks
                   ? std::max(causal_end, image_block_end) : causal_end};
  const auto causal_begin = std::max(0, causal_end - config.sliding_window);
  const auto begin = config.full_attention_image_blocks && image_block_end
                         ? std::min(causal_begin, image_block_begin)
                         : causal_begin;
  return {begin, std::max(causal_end, image_block_end)};
}

} // namespace

std::size_t paged_cached_attention_task_count(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::span<const int> cache_positions, int tokens_per_page,
    std::span<const int> image_block_ends) {
  if (config.query_rows <= 0 || config.query_head_count <= 0 ||
      config.tile_tokens <= 0 || tokens_per_page < 0 ||
      cache_positions.size() != static_cast<size_t>(config.query_rows))
    throw std::runtime_error("paged cached attention task geometry is invalid");
  if (!image_block_ends.empty() && image_block_ends.size() != cache_positions.size())
    throw std::invalid_argument("image block ends do not cover the query rows");
  if (config.selected_groups &&
      (tokens_per_page != 0 || !image_block_ends.empty() ||
       config.visibility != PagedCachedAttentionVisibility::FullCausal ||
       config.bidirectional_canvas || config.full_attention_image_blocks))
    throw std::invalid_argument("Grouped attention selection requires causal CPU tasks");
  if ((config.visibility == PagedCachedAttentionVisibility::SlidingCausal &&
       config.sliding_window <= 0) ||
      (config.visibility == PagedCachedAttentionVisibility::FullCausal &&
       config.sliding_window != 0) ||
      (config.visibility != PagedCachedAttentionVisibility::SlidingCausal &&
       config.visibility != PagedCachedAttentionVisibility::FullCausal))
    throw std::runtime_error(
        "paged cached attention task visibility is invalid");
  if (config.bidirectional_canvas &&
      (!image_block_ends.empty() || cache_positions.front() < 0 ||
       static_cast<std::int64_t>(cache_positions.front()) + config.query_rows !=
           static_cast<std::int64_t>(cache_positions.back()) + 1 ||
       cache_positions.back() == std::numeric_limits<int>::max()))
    throw std::invalid_argument("bidirectional attention canvas range is invalid");
  const auto tile_size = static_cast<std::size_t>(config.tile_tokens);
  const auto count_tiles = [tile_size](std::size_t tokens) noexcept {
    return 1 + (tokens - 1) / tile_size;
  };
  const auto count_page_tiles = [&](int first, int last) {
    const auto tokens = static_cast<std::size_t>(last - first);
    if (tokens_per_page == 0)
      return count_tiles(tokens);
    const auto page_size = static_cast<std::size_t>(tokens_per_page);
    const auto first_page = static_cast<std::size_t>(first) / page_size;
    const auto last_page = static_cast<std::size_t>(last - 1) / page_size;
    if (first_page == last_page)
      return count_tiles(tokens);
    // Count edges and complete pages without walking the prefix.
    const auto first_tiles = count_tiles(
        page_size - static_cast<std::size_t>(first) % page_size);
    const auto last_tiles =
        count_tiles(static_cast<std::size_t>(last - 1) % page_size + 1);
    const auto interior_tiles = checked_mul(
        last_page - first_page - 1, count_tiles(page_size), "task count");
    const auto total_tiles = checked::try_add(first_tiles + last_tiles,
                                             interior_tiles);
    if (!total_tiles)
      throw std::runtime_error("paged cached attention task count overflows");
    return total_tiles.value();
  };
  const auto prefix = cache_positions.front();
  size_t count = 0;
  int block_begin = 0;
  int previous_block_end = 0;
  for (int row = 0; row < config.query_rows; ++row) {
    const auto index = static_cast<std::size_t>(row);
    const auto block_end = image_block_ends.empty() ? 0 : image_block_ends[index];
    if (block_end != previous_block_end) {
      block_begin = cache_positions[index];
      previous_block_end = block_end;
    }
    const auto [begin, end] = visible_key_range(
        config, cache_positions, index, block_end, block_begin);
    if (begin >= end)
      throw std::runtime_error("paged cached attention task range is empty");
    // Candidate storage is contiguous and independent of the last prefix
    // page. Split there even when the committed page has unused rows.
    const auto tiles = config.bidirectional_canvas && tokens_per_page
        ? (begin < prefix ? count_page_tiles(begin, prefix) : 0) +
              count_tiles(static_cast<std::size_t>(end - prefix))
        : count_page_tiles(begin, end);
    const size_t row_tasks = checked_mul(
        static_cast<size_t>(config.query_head_count), tiles, "task count");
    const auto next_count = checked::try_add(count, row_tasks);
    if (!next_count)
      throw std::runtime_error("paged cached attention task count overflows");
    count = next_count.value();
  }
  return count;
}

// The initialized GPU envelope and recorded reader use the same page-local
// partition. Every row/head gets all capacity tiles, including identity tiles.
namespace {
std::size_t attention_summary_bytes(std::size_t tasks, std::size_t value_dim) {
  constexpr std::size_t softmax_statistics = 2;
  const auto stride = checked::try_add(value_dim, softmax_statistics);
  if (!stride)
    throw std::overflow_error("attention summary stride overflows");
  return checked_mul(checked_mul(tasks, stride.value(), "summary elements"),
                     sizeof(float), "summary bytes");
}
} // namespace

std::size_t ResidentAttentionSummaryLayout::workspace_for_tasks(
    std::span<const PagedCachedAttentionTask> tasks, std::size_t value_dim) {
  // Tasks are ordered by query row. Locate block ends without scanning every
  // head and KV tile again. The final block may have a different row count.
  std::size_t peak = 0;
  while (!tasks.empty()) {
    const auto end_row = block_begin(tasks.front().query_row) + query_block_rows;
    const auto end = std::ranges::lower_bound(
        tasks, end_row, std::ranges::less{}, &PagedCachedAttentionTask::query_row);
    const auto count = static_cast<std::size_t>(end - tasks.begin());
    peak = std::max(peak, count);
    tasks = tasks.subspan(count);
  }
  return attention_summary_bytes(peak, value_dim);
}

ResidentAttentionSummaryLayout resident_attention_summary_layout(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::size_t tiles_per_head) {
  if (config.query_rows <= 0 || config.query_head_count <= 0 ||
      config.value_head_dim <= 0 || !tiles_per_head)
    throw std::invalid_argument("attention summary grid geometry is invalid");
  const auto tiles_per_row = checked_mul(
      config.query_head_count, tiles_per_head, "summary grid tiles per row");
  const auto rows = static_cast<std::size_t>(config.query_rows);
  return {
      checked_mul(rows, tiles_per_row, "summary grid tiles"),
      attention_summary_bytes(
          checked_mul(std::min(rows, ResidentAttentionSummaryLayout::query_block_rows),
                      tiles_per_row, "live summary grid tiles"),
          config.value_head_dim)};
}

ResidentAttentionSummaryLayout paged_cached_attention_summary_grid(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::size_t capacity_pages, int tokens_per_page) {
  if (config.tile_tokens <= 0 || tokens_per_page <= 0 || !capacity_pages)
    throw std::invalid_argument("attention summary grid geometry is invalid");
  const auto tiles = 1 + (static_cast<std::size_t>(tokens_per_page) - 1) /
                             static_cast<std::size_t>(config.tile_tokens);
  return resident_attention_summary_layout(
      config, checked_mul(capacity_pages, tiles, "summary grid tiles per head"));
}

// A shared grid begins at the oldest row's first visible page. Its capacity
// covers every row window and an unaligned leading edge, never extra KV data.
ResidentAttentionSummaryLayout paged_cached_attention_summary_grid_envelope(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::size_t token_end, std::size_t maximum_tokens, int tokens_per_page,
    std::size_t granularity_pages) {
  if (config.query_rows <= 0 || tokens_per_page <= 0 || !granularity_pages ||
      token_end < static_cast<std::size_t>(config.query_rows) ||
      token_end > maximum_tokens)
    throw std::invalid_argument("attention summary envelope geometry is invalid");
  const auto page_tokens = static_cast<std::size_t>(tokens_per_page);
  auto pages = 1 + (token_end - 1) / page_tokens;
  if (config.visibility == PagedCachedAttentionVisibility::SlidingCausal) {
    if (config.sliding_window <= 0)
      throw std::invalid_argument("attention summary window is invalid");
    const auto span = checked::try_add(
        static_cast<std::size_t>(config.sliding_window),
        static_cast<std::size_t>(config.query_rows - 1));
    if (!span)
      throw std::overflow_error("summary grid visible span overflows");
    const auto edge_pages = 1 + (span.value() - 1) / page_tokens +
                            ((span.value() - 1) % page_tokens != 0);
    pages = std::min(pages, edge_pages);
  } else if (config.visibility != PagedCachedAttentionVisibility::FullCausal ||
             config.sliding_window != 0) {
    throw std::invalid_argument("attention summary visibility is invalid");
  }
  const auto rounded = checked::try_align_up(pages, granularity_pages);
  const auto maximum_pages = 1 + (maximum_tokens - 1) / page_tokens;
  pages = rounded ? std::min(rounded.value(), maximum_pages) : maximum_pages;
  return paged_cached_attention_summary_grid(config, pages, tokens_per_page);
}

// An unsaturated sliding prefix grows monotonically. Once every query row is
// saturated, its page-split task shape repeats after one physical-page cycle;
// only the intervening row-width transition and one reachable cycle need
// inspection. This preserves an exact admission peak without scanning an
// arbitrarily long context.
std::size_t paged_cached_attention_peak_task_count(
    const CpuFloat32PagedCachedAttentionConfig &config, int first_position,
    int last_position, int position_stride, int tokens_per_page) {
  if (config.query_rows <= 0 || first_position < 0 ||
      last_position < first_position || position_stride <= 0 ||
      (last_position - first_position) % position_stride != 0 ||
      tokens_per_page < 0 ||
      static_cast<std::int64_t>(last_position) + config.query_rows >
          std::numeric_limits<int>::max())
    throw std::invalid_argument("paged attention peak position is invalid");
  const auto step_count =
      static_cast<std::int64_t>(last_position - first_position) /
          position_stride +
      1;
  std::vector<int> positions(static_cast<std::size_t>(config.query_rows));
  std::size_t peak = 0;
  const auto observe = [&](std::int64_t step) {
    const auto begin = static_cast<std::int64_t>(first_position) +
                       step * position_stride;
    std::iota(positions.begin(), positions.end(), static_cast<int>(begin));
    peak = std::max(peak, paged_cached_attention_task_count(
                              config, positions, tokens_per_page));
  };
  if (config.visibility == PagedCachedAttentionVisibility::FullCausal) {
    if (config.selected_groups &&
        static_cast<std::size_t>(last_position) + config.query_rows >
            config.selected_groups->capacity()) {
      // After the complete-group budget saturates, finishing a partial
      // group can reduce the selected row length. For each reachable
      // group phase, its last occurrence dominates all earlier ones.
      const auto group = config.selected_groups->group_tokens();
      const auto period = group / std::gcd(group, static_cast<std::size_t>(position_stride));
      const auto samples = std::min(static_cast<std::size_t>(step_count), period);
      for (auto step = step_count - static_cast<std::int64_t>(samples);
           step < step_count; ++step)
        observe(step);
    } else {
      observe(step_count - 1);
    }
    return peak;
  }
  if (config.visibility != PagedCachedAttentionVisibility::SlidingCausal ||
      config.sliding_window <= 0)
    throw std::invalid_argument("paged attention peak visibility is invalid");
  const auto first_step_at = [&](std::int64_t position) {
    if (position <= first_position)
      return std::int64_t{0};
    return (position - first_position + position_stride - 1) /
           position_stride;
  };
  const auto transition_begin = std::min(
      step_count, first_step_at(static_cast<std::int64_t>(config.sliding_window) -
                                config.query_rows));
  const auto saturated_begin = std::min(
      step_count, first_step_at(static_cast<std::int64_t>(config.sliding_window) -
                                1));
  if (transition_begin)
    observe(transition_begin - 1);
  for (auto step = transition_begin; step < saturated_begin; ++step)
    observe(step);
  const auto period = tokens_per_page > 0
                          ? tokens_per_page /
                                std::gcd(tokens_per_page, position_stride)
                          : 1;
  const auto saturated_end = std::min(
      step_count, saturated_begin + static_cast<std::int64_t>(period));
  for (auto step = saturated_begin; step < saturated_end; ++step)
    observe(step);
  return peak;
}

// Preserves row/head/token order while optionally splitting every tile at a
// physical page boundary, allowing either provider to use the same reducer.
namespace {
void fill_paged_cached_attention_tasks(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::span<const int> cache_positions, int tokens_per_page,
    std::vector<PagedCachedAttentionTask> &tasks,
    std::span<const int> image_block_ends = {}) {
  const auto count = paged_cached_attention_task_count(
      config, cache_positions, tokens_per_page, image_block_ends);
  if (tasks.capacity() < count)
    throw std::length_error(
        "retained paged attention task capacity is too small");
  tasks.clear();
  int block_begin = 0;
  int previous_block_end = 0;
  for (int row = 0; row < config.query_rows; ++row) {
    const auto index = static_cast<std::size_t>(row);
    const auto block_end = image_block_ends.empty() ? 0 : image_block_ends[index];
    if (block_end != previous_block_end) {
      block_begin = cache_positions[index];
      previous_block_end = block_end;
    }
    const auto [begin, end] = visible_key_range(
        config, cache_positions, index, block_end, block_begin);
    for (int head = 0; head < config.query_head_count; ++head)
      for (int tile_begin = begin; tile_begin < end;) {
        int tile_end = static_cast<int>(std::min<std::int64_t>(
            end, static_cast<std::int64_t>(tile_begin) + config.tile_tokens));
        const int prefix = cache_positions.front();
        if (tokens_per_page > 0 &&
            (!config.bidirectional_canvas || tile_begin < prefix)) {
          const auto page_end =
              (static_cast<std::int64_t>(tile_begin) / tokens_per_page + 1) *
              tokens_per_page;
          tile_end =
              static_cast<int>(std::min<std::int64_t>(tile_end, page_end));
          if (config.bidirectional_canvas)
            tile_end = std::min(prefix, tile_end);
        }
        tasks.push_back({row, head, tile_begin, tile_end});
        tile_begin = tile_end;
      }
  }
}
} // namespace

std::vector<PagedCachedAttentionTask> plan_paged_cached_attention_tasks(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::span<const int> cache_positions, int tokens_per_page,
    std::span<const int> image_block_ends) {
  if (tokens_per_page < 0)
    throw std::invalid_argument("paged attention page size is negative");
  const auto count = paged_cached_attention_task_count(
      config, cache_positions, tokens_per_page, image_block_ends);
  std::vector<PagedCachedAttentionTask> tasks;
  tasks.reserve(count);
  fill_paged_cached_attention_tasks(config, cache_positions, tokens_per_page,
                                    tasks, image_block_ends);
  return tasks;
}

ResidentPagedAttentionTaskPlan::ResidentPagedAttentionTaskPlan(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::span<const int> positions, int tokens_per_page, bool deferred_dispatch,
    std::span<const int> image_block_ends)
    : config_(config), positions_(positions.begin(), positions.end()),
      image_block_ends_(image_block_ends.begin(), image_block_ends.end()),
      page_tokens_(tokens_per_page), deferred_(deferred_dispatch) {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::VulkanResidentTaskPlanning);
  if (tokens_per_page < 0 || (deferred_dispatch && tokens_per_page == 0))
    throw std::invalid_argument("resident attention allocation unit is invalid");
  if (!deferred_dispatch) {
    tasks_ =
        plan_paged_cached_attention_tasks(config, positions, tokens_per_page,
                                           image_block_ends);
    canonical_count_ = tasks_.size();
    return;
  }
  if (!image_block_ends.empty() || config.bidirectional_canvas)
    throw std::invalid_argument("noncausal attention needs explicit per-row tiles");
  canonical_count_ =
      paged_cached_attention_task_count(config, positions, tokens_per_page);
  // The compiled causal reader binds the union of visible tokens once.
  // Preserve the canonical per-row/head count for the capacity envelope.
  for (std::size_t row = 1; row < positions.size(); ++row)
    if (static_cast<std::int64_t>(positions[row]) !=
        static_cast<std::int64_t>(positions.front()) +
            static_cast<std::int64_t>(row))
      throw std::invalid_argument(
          "compiled resident positions are not contiguous");
  const auto first_end = positions.front() + 1;
  const auto begin =
      config.visibility == PagedCachedAttentionVisibility::SlidingCausal
          ? std::max(0, first_end - config.sliding_window)
          : 0;
  const auto end = positions.back() + 1;
  tasks_.push_back({0, 0, begin, end});
}

bool ResidentPagedAttentionTaskPlan::matches(
    const CpuFloat32PagedCachedAttentionConfig &config,
    std::span<const int> positions, int tokens_per_page,
    bool deferred_dispatch, std::span<const int> image_block_ends) const noexcept {
  // Only fields used by the canonical logical task planner distinguish work.
  return config.query_rows == config_.query_rows &&
         config.query_head_count == config_.query_head_count &&
         config.tile_tokens == config_.tile_tokens &&
         config.visibility == config_.visibility &&
         config.sliding_window == config_.sliding_window &&
         config.bidirectional_canvas == config_.bidirectional_canvas &&
         (image_block_ends.empty() ||
          config.full_attention_image_blocks == config_.full_attention_image_blocks) &&
         tokens_per_page == page_tokens_ && deferred_dispatch == deferred_ &&
         positions.size() == positions_.size() &&
         std::equal(positions.begin(), positions.end(), positions_.begin()) &&
         std::equal(image_block_ends.begin(), image_block_ends.end(),
                    image_block_ends_.begin(), image_block_ends_.end());
}

class PreparedCpuFloat32PagedCachedAttention::Impl {
public:
  Impl(RequestPagedKvLayerAuthorization authorization,
       CpuFloat32PagedCachedAttentionConfig config,
       std::span<const int> positions, ModelExecutionTensorBinding queries,
       ModelExecutionTensorBinding new_keys,
       ModelExecutionTensorBinding new_values,
       CpuFloat32PagedCachedAttentionWorkspace workspace,
       ModelExecutionTensorBinding output,
       std::optional<ModelExecutionTensorBinding> attention_sinks,
       std::span<const int> image_block_ends,
       CpuPagedCachedAttentionSelection selected_tokens)
      : authorization(std::move(authorization)), config(config),
        positions(positions.begin(), positions.end()),
        queries(std::move(queries)), new_keys(std::move(new_keys)),
        new_values(std::move(new_values)), workspace(std::move(workspace)),
        output(std::move(output)), attention_sinks(std::move(attention_sinks)),
        selected_tokens(std::move(selected_tokens)) {
    if (config.bidirectional_canvas != this->authorization.reads_prefix_only())
      throw std::invalid_argument("attention and KV canvas modes differ");
    reads_published_candidate =
        !image_block_ends.empty() && this->authorization.candidate_published();
    if (!reads_published_candidate &&
        !this->authorization.live_for_preparation())
      throw std::runtime_error(
          "paged cached attention transaction is neither prepared nor active");
    const auto &c = this->authorization.layer_config();
    query_head_dim = config.query_head_dimension();
    stored_value_head_dim = config.stored_value_head_dimension();
    if (!valid_computation_mode(config.computation_mode) ||
        config.query_rows <= 0 || config.query_head_count <= 0 ||
        config.kv_head_count <= 0 || config.key_head_dim <= 0 ||
        config.value_head_dim <= 0 || config.tile_tokens <= 0 ||
        config.kv_head_count != c.kv_head_count ||
        config.key_head_dim != c.key_head_dim ||
        stored_value_head_dim != c.value_head_dim ||
        config.query_head_count % config.kv_head_count != 0)
      throw std::runtime_error("paged cached attention geometry mismatch");
    if (!std::isfinite(config.score_scale) ||
        (config.score_transform == AttentionScoreTransform::Softcap &&
         (!std::isfinite(config.score_transform_param) ||
          config.score_transform_param <= 0.0f)) ||
        (config.score_transform != AttentionScoreTransform::None &&
         config.score_transform != AttentionScoreTransform::Softcap))
      throw std::runtime_error(
          "paged cached attention score configuration is invalid");
    if ((config.visibility == PagedCachedAttentionVisibility::SlidingCausal &&
         config.sliding_window <= 0) ||
        (config.visibility == PagedCachedAttentionVisibility::FullCausal &&
         config.sliding_window != 0))
      throw std::runtime_error("paged cached attention visibility is invalid");
    if (this->positions.size() != static_cast<size_t>(config.query_rows))
      throw std::runtime_error(
          "paged cached attention position count mismatch");
    const auto candidate_begin = this->authorization.candidate_begin();
    const auto candidate_end = this->authorization.candidate_end();
    const auto query_begin = this->positions.front();
    const auto query_end =
        static_cast<std::int64_t>(query_begin) + config.query_rows;
    const bool query_slice =
        query_begin != candidate_begin || query_end != candidate_end;
    if (image_block_ends.empty() && query_slice)
      throw std::runtime_error("paged cached attention geometry mismatch");
    if (query_begin < candidate_begin || query_end > candidate_end ||
        (query_slice && !reads_published_candidate))
      throw std::invalid_argument(
          "paged cached attention query slice needs published candidate KV");
    for (int row = 0; row < config.query_rows; ++row)
      if (this->positions[static_cast<size_t>(row)] != query_begin + row)
        throw std::runtime_error(
            "paged cached attention cache positions mismatch");
    if (std::any_of(image_block_ends.begin(), image_block_ends.end(),
                    [&](int end) {
                      return end > candidate_end;
                    }))
      throw std::invalid_argument("image attention extends beyond candidate KV");
    const size_t task_count =
        paged_cached_attention_task_count(config, this->positions, 0,
                                           image_block_ends);
    if (config.selected_groups) {
      const auto stride = config.selected_groups->capacity();
      const auto elements = checked_mul(this->positions.size(), stride, "selected attention rows");
      if (const auto *tokens = std::get_if<TensorHandle>(&this->selected_tokens)) {
        const auto desc = TensorDesc::u32({config.query_rows, checked::try_narrow<std::int64_t>(stride).value()});
        if (!tokens->is_valid() || !tokens->storage()->is_host_storage() ||
            tokens->desc() != desc || tokens->offset_bytes() % alignof(std::uint32_t))
          throw std::invalid_argument("Grouped attention needs a host index tensor matching its rows");
      } else {
        const auto *indices = std::get_if<std::vector<std::size_t>>(&this->selected_tokens);
        if (!indices || indices->size() != elements)
          throw std::invalid_argument("Grouped attention selection does not cover query rows");
        if (!valid_selection(std::span(*indices)))
          throw std::invalid_argument("Grouped attention selected invalid or unordered cache tokens");
      }
    } else if (!std::holds_alternative<std::monostate>(this->selected_tokens)) {
      throw std::invalid_argument("Grouped attention tokens require selection geometry");
    }
    if (!checked::try_narrow<int64_t>(task_count))
      throw std::runtime_error(
          "paged cached attention task count exceeds tensor limits");
    const int64_t r = config.query_rows, qh = config.query_head_count,
                  kh = config.kv_head_count, kd = config.key_head_dim,
                  vd = config.value_head_dim;
    const auto activation_mode =
        activation_storage_mode_from_dtype(this->queries.tensor().desc().dtype);
    require_activation(this->queries, ModelExecutionTensorBindingRole::Input,
                       activation_mode, {r, qh, query_head_dim}, "queries");
    require_activation(this->new_keys, ModelExecutionTensorBindingRole::Input,
                       activation_mode, {r, kh, kd}, "new keys");
    require_activation(this->new_values, ModelExecutionTensorBindingRole::Input,
                       activation_mode, {r, kh, stored_value_head_dim},
                       "new values");
    require_summary(this->workspace.weighted_values, task_count, vd,
                    "weighted-value workspace");
    require_summary(this->workspace.maxima, task_count, std::nullopt,
                    "maxima workspace");
    require_summary(this->workspace.denominators, task_count, std::nullopt,
                    "denominator workspace");
    if (this->workspace.reduced_maxima.has_value() !=
        this->workspace.reduced_denominators.has_value())
      throw std::runtime_error(
          "paged cached attention reduced summaries are incomplete");
    if (this->workspace.reduced_maxima) {
      require_float32(*this->workspace.reduced_maxima,
                      ModelExecutionTensorBindingRole::Output, {r, qh},
                      "reduced maxima workspace");
      require_float32(*this->workspace.reduced_denominators,
                      ModelExecutionTensorBindingRole::Output, {r, qh},
                      "reduced denominator workspace");
    }
    const bool reduced = activation_mode != ActivationStorageMode::Float32;
    if (this->workspace.candidate_keys_float32.has_value() != reduced ||
        this->workspace.candidate_values_float32.has_value() != reduced)
      throw std::runtime_error(
          "paged cached attention conversion scratch is incomplete");
    if (reduced) {
      require_float32(*this->workspace.candidate_keys_float32,
                      ModelExecutionTensorBindingRole::Output, {r, kh, kd},
                      "candidate-key conversion workspace");
      require_float32(*this->workspace.candidate_values_float32,
                      ModelExecutionTensorBindingRole::Output,
                      {r, kh, stored_value_head_dim},
                      "candidate-value conversion workspace");
    }
    require_float32(this->output, ModelExecutionTensorBindingRole::Output,
                    {r, qh, vd}, "output");
    if (this->attention_sinks) {
      require_float32(*this->attention_sinks,
                      ModelExecutionTensorBindingRole::Parameter, {qh},
                      "attention sinks");
      const float *values = read(*this->attention_sinks);
      for (int head = 0; head < config.query_head_count; ++head)
        if (!std::isfinite(values[head]))
          throw std::runtime_error("paged cached attention sink is not finite");
    }
    all = {&this->queries.tensor(),
           &this->new_keys.tensor(),
           &this->new_values.tensor(),
           &this->workspace.weighted_values.tensor(),
           &this->workspace.maxima.tensor(),
           &this->workspace.denominators.tensor(),
           &this->output.tensor()};
    if (const auto *indices = std::get_if<TensorHandle>(&this->selected_tokens))
      all.push_back(indices);
    if (this->workspace.reduced_maxima) {
      all.push_back(&this->workspace.reduced_maxima->tensor());
      all.push_back(&this->workspace.reduced_denominators->tensor());
    }
    if (this->workspace.candidate_keys_float32) {
      all.push_back(&this->workspace.candidate_keys_float32->tensor());
      all.push_back(&this->workspace.candidate_values_float32->tensor());
    }
    for (size_t i = 0; i < all.size(); ++i)
      for (size_t j = i + 1; j < all.size(); ++j)
        if (overlap(*all[i], *all[j]))
          throw std::runtime_error(
              "paged cached attention tensor views overlap");
    if (this->attention_sinks)
      for (const auto *tensor : all)
        if (overlap(*tensor, this->attention_sinks->tensor()))
          throw std::runtime_error(
              "paged cached attention sink aliases writable or input storage");
    key_row_elements =
        checked_mul(static_cast<size_t>(c.kv_head_count),
                    static_cast<size_t>(c.key_head_dim), "key row");
    value_row_elements =
        checked_mul(static_cast<size_t>(c.kv_head_count),
                    static_cast<size_t>(c.value_head_dim), "value row");
    new_key_elements = checked_mul(static_cast<size_t>(config.query_rows),
                                   key_row_elements, "new-key element count");
    new_value_elements =
        checked_mul(static_cast<size_t>(config.query_rows), value_row_elements,
                    "new-value element count");
    const auto output_elements = checked_mul(
        checked_mul(static_cast<size_t>(config.query_rows),
                    static_cast<size_t>(config.query_head_count),
                    "output rows"),
        static_cast<size_t>(config.value_head_dim), "output element count");
    (void)checked_mul(output_elements, sizeof(float), "output bytes");
    validate_host_ranges(this->authorization);
    tasks =
        plan_paged_cached_attention_tasks(config, this->positions, 0,
                                          image_block_ends);
  }
  bool live_for_compute() const noexcept {
    return reads_published_candidate ? authorization.candidate_published()
                                     : authorization.active();
  }

  void validate_host_ranges(const RequestPagedKvLayerAuthorization &candidate) const {
    std::optional<KvBlockFormat> expected_key_format;
    std::optional<KvBlockFormat> expected_value_format;
    bool first_page = true;
    for (const auto &page : candidate.host_token_ranges()) {
      page.key_layout.validate();
      page.value_layout.validate();
      if (!first_page &&
          (page.key_layout.block_format != expected_key_format ||
           page.value_layout.block_format != expected_value_format))
        throw std::runtime_error("paged cached attention page format changes");
      if (first_page) {
        expected_key_format = page.key_layout.block_format;
        expected_value_format = page.value_layout.block_format;
        first_page = false;
      }
      if (page.key_layout.block_format || page.value_layout.block_format) {
        const bool compact = config.compact_rotary_head_dim.has_value();
        if (!page.key_layout.block_format ||
            (compact ? (page.value_layout.block_format || !page.values ||
                        page.value_layout.element_type != KvElementType::F32 ||
                        page.value_layout.quantization != KvQuantizationKind::None ||
                        static_cast<size_t>(page.value_layout.entry_dim) !=
                            value_row_elements ||
                        page.value_row_stride <= 0 ||
                        static_cast<size_t>(page.value_row_stride) <
                            value_row_elements)
                     : page.key_layout.block_format !=
                           page.value_layout.block_format) ||
            page.key_layout.head_count != config.kv_head_count ||
            (!compact && page.value_layout.head_count != config.kv_head_count) ||
            page.key_layout.head_dim != config.key_head_dim ||
            (!compact && page.value_layout.head_dim != config.value_head_dim) ||
            page.key_layout.rotary_dim != 0 ||
            page.value_layout.rotary_dim != 0 ||
            !page.key_bytes || !page.value_bytes || page.token_count <= 0 ||
            page.key_entry_stride_bytes != page.key_layout.entry_stride_bytes ||
            page.value_entry_stride_bytes != page.value_layout.entry_stride_bytes)
          throw std::runtime_error("encoded paged cached attention page view is invalid");
        const auto key_bytes = checked_mul(static_cast<size_t>(page.token_count),
                                           page.key_entry_stride_bytes,
                                           "encoded key page bytes");
        const auto value_bytes = checked_mul(static_cast<size_t>(page.token_count),
                                             page.value_entry_stride_bytes,
                                             "encoded value page bytes");
        for (const auto *tensor : all)
          if (pointer_overlap(*tensor, page.key_bytes, key_bytes) ||
              pointer_overlap(*tensor, page.value_bytes, value_bytes))
            throw std::runtime_error("encoded attention tensor aliases page storage");
        if (attention_sinks &&
            (pointer_overlap(attention_sinks->tensor(), page.key_bytes, key_bytes) ||
             pointer_overlap(attention_sinks->tensor(), page.value_bytes, value_bytes)))
          throw std::runtime_error("encoded attention sink aliases page storage");
        continue;
      }
      if (!page.keys || !page.values || page.token_count <= 0 ||
          page.key_row_stride <= 0 || page.value_row_stride <= 0 ||
          static_cast<size_t>(page.key_row_stride) < key_row_elements ||
          static_cast<size_t>(page.value_row_stride) < value_row_elements)
        throw std::runtime_error("paged cached attention page view is invalid");
      for (const auto *tensor : all)
        if (pointer_overlap(
                *tensor, page.keys,
                checked_mul(static_cast<size_t>(page.token_count),
                            static_cast<size_t>(page.key_row_stride),
                            "page key elements")) ||
            pointer_overlap(
                *tensor, page.values,
                checked_mul(static_cast<size_t>(page.token_count),
                            static_cast<size_t>(page.value_row_stride),
                            "page value elements")))
          throw std::runtime_error(
              "paged cached attention tensor aliases page storage");
      if (this->attention_sinks &&
          (pointer_overlap(this->attention_sinks->tensor(), page.keys,
                           checked_mul(static_cast<size_t>(page.token_count),
                                       static_cast<size_t>(page.key_row_stride),
                                       "page key elements")) ||
           pointer_overlap(
               this->attention_sinks->tensor(), page.values,
               checked_mul(static_cast<size_t>(page.token_count),
                           static_cast<size_t>(page.value_row_stride),
                           "page value elements"))))
        throw std::runtime_error(
            "paged cached attention sink aliases page storage");
    }
  }
  template <typename Token>
  bool valid_selection(std::span<const Token> indices) const noexcept {
    const auto stride = config.selected_groups->capacity();
    for (std::size_t row = 0; row < positions.size(); ++row) {
      const auto visible = static_cast<std::size_t>(positions[row]) + 1;
      const auto selection = indices.subspan(row * stride, config.selected_groups->token_count(visible));
      if (selection.back() >= visible ||
          std::adjacent_find(selection.begin(), selection.end(), std::greater_equal<Token>{}) !=
              selection.end())
        return false;
    }
    return true;
  }

  std::vector<const TensorHandle *> all;
  // Present only for retained programs; queued immutable views retain pages
  // even if the program object is destroyed after submission.
  std::shared_ptr<void> retained_request_owner;
  // Idle recordings need config identity, not a live transaction reader.
  // Keep its reservation stable while the invocation's Core pin retires.
  std::shared_ptr<const RequestPagedKvReservationAuthority> retained_reservation;
  RequestPagedKvLayerAuthorization authorization;
  CpuFloat32PagedCachedAttentionConfig config;
  bool reads_published_candidate = false;
  std::vector<int> positions;
  ModelExecutionTensorBinding queries, new_keys, new_values;
  CpuFloat32PagedCachedAttentionWorkspace workspace;
  ModelExecutionTensorBinding output;
  std::optional<ModelExecutionTensorBinding> attention_sinks;
  CpuPagedCachedAttentionSelection selected_tokens;
  std::vector<PagedCachedAttentionTask> tasks;
  size_t key_row_elements = 0, value_row_elements = 0;
  size_t new_key_elements = 0, new_value_elements = 0;
  int query_head_dim = 0, stored_value_head_dim = 0;
};

CpuPagedCachedAttentionProgramPlan::CpuPagedCachedAttentionProgramPlan(
    CpuFloat32PagedCachedAttentionConfig config, int maximum_first_position,
    TensorDType activation_dtype)
    : config_(config), maximum_first_position_(maximum_first_position),
      task_capacity_(paged_cached_attention_peak_task_count(
          config, 0, maximum_first_position, 1, 0)) {
  if (config.kv_head_count <= 0 || config.key_head_dim <= 0 ||
      config.value_head_dim <= 0)
    throw std::invalid_argument(
        "retained attention head dimensions are invalid");
  if (config.selected_groups)
    throw std::invalid_argument("Retained CPU attention requires a fixed visibility plan");
  (void)config.query_head_dimension();
  const auto tasks = checked::try_narrow<std::int64_t>(task_capacity_);
  if (!tasks)
    throw std::overflow_error("retained attention task capacity overflows");
  weighted_values_ = TensorDesc::f32({tasks.value(), config.value_head_dim});
  maxima_ = TensorDesc::f32({tasks.value()});
  denominators_ = maxima_;
  const auto mode = activation_storage_mode_from_dtype(activation_dtype);
  if (mode != ActivationStorageMode::Float32) {
    candidate_keys_ = TensorDesc::f32(
        {config.query_rows, config.kv_head_count, config.key_head_dim});
    candidate_values_ = TensorDesc::f32(
        {config.query_rows, config.kv_head_count,
         config.stored_value_head_dimension()});
  }
  const auto count = [&](const TensorDesc &desc) {
    const auto total = checked::try_add(workspace_bytes_, desc.byte_size);
    if (!total)
      throw std::overflow_error("retained attention workspace overflows");
    workspace_bytes_ = total.value();
  };
  for (const auto &desc : workspace_descriptors())
    if (desc)
      count(*desc);
}

std::array<std::optional<TensorDesc>, 5>
CpuPagedCachedAttentionProgramPlan::workspace_descriptors() const {
  return {weighted_values_, maxima_, denominators_, candidate_keys_,
          candidate_values_};
}

CpuFloat32PagedCachedAttentionWorkspace
CpuPagedCachedAttentionProgramPlan::bind_workspace(
    const std::array<std::shared_ptr<TensorStorage>, 5> &storage) const {
  const auto descriptors = workspace_descriptors();
  std::array<std::optional<ModelExecutionTensorBinding>, 5> bindings;
  for (std::size_t index = 0; index < descriptors.size(); ++index) {
    if (!descriptors[index])
      continue;
    const auto &desc = *descriptors[index];
    if (!storage[index] || storage[index]->capacity_bytes() < desc.byte_size)
      throw std::invalid_argument(
          "retained CPU attention workspace bank is too small");
    bindings[index].emplace(ModelExecutionTensorBinding::output(
        TensorHandle(desc, storage[index], 0, desc.byte_size)));
  }
  return {*bindings[0],          *bindings[1], *bindings[2],
          std::nullopt,          std::nullopt, std::move(bindings[3]),
          std::move(bindings[4])};
}

CpuFloat32PagedCachedAttentionWorkspace
CpuPagedCachedAttentionProgramPlan::allocate_workspace() const {
  return CpuPagedCachedAttentionWorkspaceBankPlan({this, 1})
      .allocate()
      .workspace(*this);
}

CpuPagedCachedAttentionWorkspaceBankPlan::
    CpuPagedCachedAttentionWorkspaceBankPlan(
        std::span<const CpuPagedCachedAttentionProgramPlan> layers) {
  if (layers.empty())
    throw std::invalid_argument("retained CPU attention bank has no layers");
  for (const auto &layer : layers) {
    const auto descriptors = layer.workspace_descriptors();
    for (std::size_t index = 0; index < descriptors.size(); ++index)
      if (descriptors[index])
        bytes_[index] = std::max(bytes_[index], descriptors[index]->byte_size);
  }
  for (const auto bytes : bytes_) {
    const auto total = checked::try_add(total_bytes_, bytes);
    if (!total)
      throw std::overflow_error("retained CPU attention bank size overflows");
    total_bytes_ = total.value();
  }
}

CpuPagedCachedAttentionWorkspaceBank
CpuPagedCachedAttentionWorkspaceBankPlan::allocate() const {
  return CpuPagedCachedAttentionWorkspaceBank(bytes_, total_bytes_);
}

CpuPagedCachedAttentionWorkspaceBank::CpuPagedCachedAttentionWorkspaceBank(
    const std::array<std::size_t, 5> &bytes, std::size_t total_bytes)
    : bytes_(total_bytes) {
  for (std::size_t index = 0; index < bytes.size(); ++index)
    if (bytes[index])
      storage_[index] = TensorStorage::make_host(
          Place::local_cpu(), TensorMemoryKind::HostPageable, bytes[index]);
}

CpuFloat32PagedCachedAttentionWorkspace
CpuPagedCachedAttentionWorkspaceBank::workspace(
    const CpuPagedCachedAttentionProgramPlan &layer) const {
  return layer.bind_workspace(storage_);
}

CpuPagedCachedAttentionProgram::CpuPagedCachedAttentionProgram(
    CpuPagedCachedAttentionProgramPlan plan,
    RequestPagedKvLayerAuthorization authorization,
    std::span<const int> positions, ModelExecutionTensorBinding queries,
    ModelExecutionTensorBinding new_keys,
    ModelExecutionTensorBinding new_values,
    CpuFloat32PagedCachedAttentionWorkspace workspace,
    ModelExecutionTensorBinding output,
    std::optional<ModelExecutionTensorBinding> attention_sinks)
    : plan_(std::move(plan)) {
  if (positions.empty() || positions.front() > plan_.maximum_first_position())
    throw std::invalid_argument("retained attention position exceeds its plan");
  require_summary(workspace.weighted_values, plan_.task_capacity(),
                  plan_.config().value_head_dim, "retained weighted values");
  require_summary(workspace.maxima, plan_.task_capacity(), std::nullopt,
                  "retained maxima");
  require_summary(workspace.denominators, plan_.task_capacity(), std::nullopt,
                  "retained denominators");
  prepared_ = std::make_shared<PreparedCpuFloat32PagedCachedAttention>(
      std::move(authorization), plan_.config(), positions, std::move(queries),
      std::move(new_keys), std::move(new_values), std::move(workspace),
      std::move(output), std::move(attention_sinks));
  auto &state = *prepared_->impl_;
  request_config_ = &state.authorization.config();
  layer_ = state.authorization.layer();
  state.tasks.reserve(plan_.task_capacity());
  state.retained_request_owner =
      PagedCachedAttentionAuthorityAccess::view(*prepared_).host_range_owner;
  state.retained_reservation = state.authorization.reservation_authority();
}

RequestPagedKvLayerAuthorization
PreparedCpuFloat32PagedCachedAttention::borrow_authorization() const {
  if (!impl_ || !impl_->authorization.live_for_preparation())
    throw std::logic_error("CPU attention source invocation is retired");
  return RequestPagedKvLayerAuthorization(impl_->authorization.core_);
}

CpuPagedCachedAttentionProgram CpuPagedCachedAttentionProgram::from_prepared(
    const PreparedCpuFloat32PagedCachedAttention &source,
    CpuPagedCachedAttentionProgramPlan plan,
    ModelExecutionTensorBinding queries, ModelExecutionTensorBinding new_keys,
    ModelExecutionTensorBinding new_values,
    CpuFloat32PagedCachedAttentionWorkspace workspace,
    ModelExecutionTensorBinding output) {
  const auto view = PagedCachedAttentionAuthorityAccess::view(source);
  if (plan.config() != *view.config ||
      queries.tensor().desc().dtype != view.queries->tensor().desc().dtype)
    throw std::invalid_argument("retained CPU attention changes source policy");
  return CpuPagedCachedAttentionProgram(
      std::move(plan), source.borrow_authorization(), view.positions,
      std::move(queries), std::move(new_keys), std::move(new_values),
      std::move(workspace), std::move(output), *view.attention_sinks);
}

std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
CpuPagedCachedAttentionProgram::rebind(
    const PreparedCpuFloat32PagedCachedAttention &source) {
  const auto view = PagedCachedAttentionAuthorityAccess::view(source);
  if (!prepared_ || plan_.config() != *view.config ||
      prepared_->impl_->queries.tensor().desc().dtype !=
          view.queries->tensor().desc().dtype ||
      prepared_->impl_->attention_sinks.has_value() !=
          view.attention_sinks->has_value() ||
      (prepared_->impl_->attention_sinks &&
       !same_model_execution_tensor_view(
           prepared_->impl_->attention_sinks->tensor(),
           view.attention_sinks->value().tensor())))
    throw std::invalid_argument("retained CPU attention changes source policy");
  return rebind(source.borrow_authorization(), view.positions);
}

std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
CpuPagedCachedAttentionProgram::prepared() const {
  if (!prepared_ || !prepared_->impl_->authorization.request().value)
    throw std::logic_error("retained attention invocation is unbound");
  return prepared_;
}

std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
CpuPagedCachedAttentionProgram::rebind(
    RequestPagedKvLayerAuthorization authorization,
    std::span<const int> positions) {
  if (!prepared_ || prepared_.use_count() != 1)
    throw std::logic_error("retained attention still has invocation borrowers");
  auto &state = *prepared_->impl_;
  if (state.authorization.live_for_preparation())
    throw std::logic_error(
        "retained attention prior transaction is not retired");
  if (!authorization.live_for_preparation())
    throw std::invalid_argument("retained attention invocation has no live grant");
  if (&authorization.config() != request_config_ ||
      authorization.layer() != layer_)
    throw std::invalid_argument(
        "retained attention invocation has a different owner or layer");
  if (authorization.candidate_end() - authorization.candidate_begin() !=
          state.config.query_rows ||
      positions.size() != state.positions.size() || positions.empty())
    throw std::invalid_argument(
        "retained attention invocation has different row geometry");
  if (positions.front() > plan_.maximum_first_position())
    throw std::invalid_argument(
        "retained attention invocation starts at token " +
        std::to_string(positions.front()) + ", recorded maximum first position " +
        std::to_string(plan_.maximum_first_position()));
  for (std::size_t row = 0; row < positions.size(); ++row)
    if (positions[row] !=
        authorization.candidate_begin() + static_cast<int>(row))
      throw std::invalid_argument(
          "retained attention positions differ from candidate");
  const auto count = paged_cached_attention_task_count(state.config, positions);
  if (count > plan_.task_capacity())
    throw std::length_error("retained attention task capacity exceeded");
  state.validate_host_ranges(authorization);
  // All fallible validation precedes mutation. Capacity was allocated cold;
  // neither tasks nor stable tensor bindings acquire storage on a warm step.
  fill_paged_cached_attention_tasks(state.config, positions, 0, state.tasks);
  std::copy(positions.begin(), positions.end(), state.positions.begin());
  state.authorization = std::move(authorization);
  state.retained_request_owner =
      PagedCachedAttentionAuthorityAccess::view(*prepared_).host_range_owner;
  return prepared_;
}

void CpuPagedCachedAttentionProgram::retire_invocation() {
  if (!prepared_ || prepared_.use_count() != 1)
    throw std::logic_error("retained attention still has invocation borrowers");
  auto &authorization = prepared_->impl_->authorization;
  if (authorization.live_for_preparation())
    throw std::logic_error("retained attention invocation is not published");
  authorization = {};
  // No queued borrower remains and the candidate is already published. A
  // cached Core pin here would prevent the next adaptive placement borrow.
  // Rebind reacquires it before exposing the next immutable invocation.
  prepared_->impl_->retained_request_owner.reset();
}

PreparedCpuFloat32PagedCachedAttention::PreparedCpuFloat32PagedCachedAttention(
    RequestPagedKvLayerAuthorization a, CpuFloat32PagedCachedAttentionConfig c,
    std::span<const int> p, ModelExecutionTensorBinding q,
    ModelExecutionTensorBinding k, ModelExecutionTensorBinding v,
    CpuFloat32PagedCachedAttentionWorkspace w, ModelExecutionTensorBinding o,
    std::optional<ModelExecutionTensorBinding> sinks,
    std::span<const int> image_block_ends, CpuPagedCachedAttentionSelection selected_tokens)
    : impl_(std::make_unique<Impl>(std::move(a), c, p, std::move(q),
                                   std::move(k), std::move(v), std::move(w),
                                   std::move(o), std::move(sinks),
                                   image_block_ends, std::move(selected_tokens))) {}
PreparedCpuFloat32PagedCachedAttention::
    ~PreparedCpuFloat32PagedCachedAttention() = default;
PreparedCpuFloat32PagedCachedAttention::PreparedCpuFloat32PagedCachedAttention(
    PreparedCpuFloat32PagedCachedAttention &&) noexcept = default;
PreparedCpuFloat32PagedCachedAttention &
PreparedCpuFloat32PagedCachedAttention::operator=(
    PreparedCpuFloat32PagedCachedAttention &&) noexcept = default;
const ModelExecutionTensorBinding &
PreparedCpuFloat32PagedCachedAttention::output() const noexcept {
  return impl_->output;
}
const TensorHandle *PreparedCpuFloat32PagedCachedAttention::transferred_selection() const noexcept {
  return std::get_if<TensorHandle>(&impl_->selected_tokens);
}

void PreparedCpuFloat32PagedCachedAttention::verify_transferred_selection() const noexcept {
  if (const auto *indices = transferred_selection()) {
    const auto *data = reinterpret_cast<const std::uint32_t *>(
        indices->storage()->host_ptr() + indices->offset_bytes());
    if (!impl_->valid_selection(std::span(data, indices->desc().element_count)))
      process_fatal_invariant("GPU selector published invalid or unordered attention tokens");
  }
}

std::span<const PagedCachedAttentionTask>
PreparedCpuFloat32PagedCachedAttention::tasks() const noexcept {
  return impl_->tasks;
}
RequestId PreparedCpuFloat32PagedCachedAttention::request() const noexcept {
  return impl_->authorization.request();
}
std::uint64_t
PreparedCpuFloat32PagedCachedAttention::transaction() const noexcept {
  return impl_->authorization.transaction();
}
int PreparedCpuFloat32PagedCachedAttention::layer() const noexcept {
  return impl_->authorization.layer();
}

PagedCachedAttentionAuthorityView PagedCachedAttentionAuthorityAccess::view(
    const PreparedCpuFloat32PagedCachedAttention &prepared) {
  if (!prepared.impl_)
    throw std::runtime_error("paged cached attention authority is empty");
  const auto &state = *prepared.impl_;
  return {state.authorization.request(),
          state.authorization.transaction(),
          state.authorization.layer(),
          state.authorization.candidate_begin(),
          state.authorization.candidate_end(),
          state.reads_published_candidate ||
              state.authorization.candidate_is_page_resident(),
          &state.config,
          state.positions,
          &state.queries,
          &state.new_keys,
          &state.new_values,
          &state.workspace,
          &state.output,
          &state.attention_sinks,
          state.tasks,
          state.authorization.host_token_ranges(),
          state.authorization.retained_owner(),
          state.authorization.config().residency_for_layer(
              state.authorization.layer()),
          state.authorization.config().backing_for_layer(
              state.authorization.layer()),
          state.authorization.reservation_authority(),
          state.authorization.execution_request()};
}

void PagedCachedAttentionAuthorityAccess::publish_candidate(
    const PreparedCpuFloat32PagedCachedAttention &prepared) noexcept {
  CpuFloat32PagedCachedAttentionExecutor{}.publish(prepared);
}

void CpuFloat32PagedCachedAttentionExecutor::compute(
    const PreparedCpuFloat32PagedCachedAttention &prepared) const noexcept {
  if (!prepared.impl_ || !prepared.impl_->live_for_compute())
    ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
  {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::CpuPagedAttentionCompute);
    for (std::size_t index = 0; index < prepared.impl_->tasks.size(); ++index)
      compute_tile(prepared, index);
  }
  reduce(prepared);
}

void CpuFloat32PagedCachedAttentionExecutor::compute_tile(
    const PreparedCpuFloat32PagedCachedAttention &prepared,
    std::size_t task_index) const noexcept {
  if (!prepared.impl_ || !prepared.impl_->live_for_compute() ||
      task_index >= prepared.impl_->tasks.size())
    ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
  const auto &s = *prepared.impl_;
  const auto &task = s.tasks[task_index];
  float *weighted = write(s.workspace.weighted_values);
  float *maxima = write(s.workspace.maxima);
  float *denominators = write(s.workspace.denominators);
  const int qh = s.config.query_head_count, kh = s.config.kv_head_count;
  const int kd = s.config.key_head_dim, vd = s.config.value_head_dim;
  const int qd = s.query_head_dim, stored_vd = s.stored_value_head_dim;
  const bool compact = s.config.compact_rotary_head_dim.has_value();
  const int group = qh / kh;
  const int kvh = task.query_head / group;
  const size_t unit =
      admitted_index_add(admitted_index_mul(static_cast<size_t>(task.query_row),
                                            static_cast<size_t>(qh)),
                         static_cast<size_t>(task.query_head));
  float maximum = -std::numeric_limits<float>::infinity(), denominator = 0.0f;
  float *sum =
      weighted + admitted_index_mul(task_index, static_cast<size_t>(vd));
  std::fill_n(sum, vd, 0.0f);
  const auto query_begin = admitted_index_mul(unit, static_cast<size_t>(qd));
  const auto host_ranges = s.authorization.host_token_ranges();
  // Coordinates are immutable throughout this invocation's tile; querying
  // the retained grant for every visible token adds no new information.
  const auto candidate_begin = s.authorization.candidate_begin();
  const bool candidate_page_resident =
      s.reads_published_candidate || s.authorization.candidate_is_page_resident();
  const auto encoded_format = host_ranges.empty()
                                  ? std::optional<KvBlockFormat>{}
                                  : host_ranges.front().key_layout.block_format;
  const auto activation_dtype = s.queries.tensor().desc().dtype;
  const bool float16_input = activation_dtype == TensorDType::Float16;
  // Preparation validates matching activation dtypes and pins these host
  // bindings throughout the synchronous tile. Resolve F32 addresses once:
  // per-coordinate binding/storage calls dominate long-context CPU attention
  // in shared-library builds. Reduced storage keeps its canonical conversion.
  const bool float32_input = activation_dtype == TensorDType::Float32;
  auto update_block = update_value_block32;
#ifdef VULFORMER_CPU_ATTENTION_AVX512
  if (CpuIsaCapabilities::execution().avx512f())
    update_block = update_value_block32_avx512;
#endif
  const auto *query_f32 = float32_input ? read(s.queries) : nullptr;
  const auto *key_f32 = float32_input ? read(s.new_keys) : nullptr;
  const auto *value_f32 = float32_input ? read(s.new_values) : nullptr;
  const auto candidate_operand = [&](bool key, std::size_t index) noexcept {
    return float32_input
               ? (key ? key_f32 : value_f32)[index]
               : load_cpu_activation(key ? s.new_keys : s.new_values, index);
  };
  // A rare upstream scratch corruption must retain its exact request and
  // physical view coordinates. These stack-only values make the next fatal
  // occurrence actionable without adding ordinary-path logging or ownership.
  const auto nonfinite_fatal = [&](const char *reason, int token, int dimension,
                                   float observed) noexcept -> void {
    const auto reload =
        dimension >= 0 && dimension < qd
            ? attention_operand(
                  load_cpu_activation(
                      s.queries,
                      query_begin + static_cast<std::size_t>(dimension)),
                  float16_input)
            : observed;
    // This path is already process-fatal. Scan the immutable query binding
    // once so a rare upstream GPU corruption distinguishes a single damaged
    // coordinate from an incorrectly produced whole request range without
    // adding work, allocation, or logging to successful attention.
    std::uint64_t nonfinite_count = 0;
    std::uint64_t first_nonfinite = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t last_nonfinite = std::numeric_limits<std::uint64_t>::max();
    std::uint32_t first_nonfinite_bits = 0;
    std::uint32_t last_nonfinite_bits = 0;
    const auto query_elements = s.queries.tensor().desc().element_count;
    for (std::size_t index = 0; index < query_elements; ++index) {
      const auto value = attention_operand(
          load_cpu_activation(s.queries, index), float16_input);
      if (std::isfinite(value))
        continue;
      if (!nonfinite_count) {
        first_nonfinite = index;
        first_nonfinite_bits = std::bit_cast<std::uint32_t>(value);
      }
      ++nonfinite_count;
      last_nonfinite = index;
      last_nonfinite_bits = std::bit_cast<std::uint32_t>(value);
    }
    const auto count_nonfinite = [&](const ModelExecutionTensorBinding &binding) {
      std::uint64_t count = 0;
      for (std::size_t index = 0;
           index < binding.tensor().desc().element_count; ++index) {
        const auto value = attention_operand(
            load_cpu_activation(binding, index), float16_input);
        if (!std::isfinite(value))
          ++count;
      }
      return count;
    };
    const auto key_elements = s.new_keys.tensor().desc().element_count;
    const auto value_elements = s.new_values.tensor().desc().element_count;
    const auto key_nonfinite = count_nonfinite(s.new_keys);
    const auto value_nonfinite = count_nonfinite(s.new_values);
    const std::array context{
        ProcessFatalContextValue{"request", s.authorization.request().value},
        ProcessFatalContextValue{"transaction", s.authorization.transaction()},
        ProcessFatalContextValue{
            "layer", static_cast<std::uint64_t>(s.authorization.layer())},
        ProcessFatalContextValue{"task", task_index},
        ProcessFatalContextValue{
            "row", static_cast<std::uint64_t>(task.query_row)},
        ProcessFatalContextValue{
            "head", static_cast<std::uint64_t>(task.query_head)},
        ProcessFatalContextValue{"token", static_cast<std::uint64_t>(token)},
        ProcessFatalContextValue{
            "dimension", static_cast<std::uint64_t>(dimension)},
        ProcessFatalContextValue{
            "query_storage",
            s.queries.tensor().storage()->storage_identity()},
        ProcessFatalContextValue{"query_offset",
                                 s.queries.tensor().offset_bytes()},
        ProcessFatalContextValue{
            "observed_bits", std::bit_cast<std::uint32_t>(observed)},
        ProcessFatalContextValue{"reload_bits",
                                 std::bit_cast<std::uint32_t>(reload)},
        ProcessFatalContextValue{"query_elements", query_elements},
        ProcessFatalContextValue{"query_nonfinite", nonfinite_count},
        ProcessFatalContextValue{"first_nonfinite", first_nonfinite},
        ProcessFatalContextValue{"first_nonfinite_bits",
                                 first_nonfinite_bits},
        ProcessFatalContextValue{"last_nonfinite", last_nonfinite},
        ProcessFatalContextValue{"last_nonfinite_bits",
                                 last_nonfinite_bits},
        ProcessFatalContextValue{"key_elements", key_elements},
        ProcessFatalContextValue{"key_nonfinite", key_nonfinite},
        ProcessFatalContextValue{"value_elements", value_elements},
        ProcessFatalContextValue{"value_nonfinite", value_nonfinite}};
    process_fatal_invariant_with_context(reason, context);
  };
  // Bounded stack blocks share the existing GEMM/GPU-equivalent converter.
  // Convert once per tile, including partial heads, rather than once per key.
  std::array<CpuBlock32Int16, 16> integer_query;
  std::array<std::array<std::int32_t, 2>, 16> integer_query_sums;
  const bool affine_keys = encoded_format == KvBlockFormat::Q4_16_F16;
  bool integer_qk = s.config.computation_mode == ComputationMode::Performance &&
      float32_input && !compact && encoded_format && qd <= 512 &&
      cpu_vnni_capabilities().supports_block32_int16();
  double query_bound = 0.0;
  if (integer_qk) {
    for (int begin = 0; begin < qd; begin += 32) {
      auto &block = integer_query[begin / 32];
      const auto count = std::min(32, qd - begin);
      block = convert_cpu_block32_int16({query_f32 + query_begin + begin,
                                         static_cast<std::size_t>(count)});
      if (affine_keys) {
        const auto middle = block.values.begin() + kKvQ4GroupChannels;
        integer_query_sums[begin / 32] = {
            std::accumulate(block.values.begin(), middle, std::int32_t{0}),
            std::accumulate(middle, block.values.end(), std::int32_t{0})};
      }
      integer_qk &= std::isfinite(block.scale) &&
          (block.scale == 0 || block.scale > std::numeric_limits<float>::min());
      query_bound = std::max(query_bound, double(block.scale) * 32768.0);
      // Preserve the strict extreme/subnormal path: flushing a tiny query
      // before a very large key could otherwise remove a finite product.
      for (int lane = 0; lane < count; ++lane) {
        const auto bits = std::bit_cast<std::uint32_t>(
            query_f32[query_begin + begin + lane]) & 0x7fffffffU;
        integer_qk &= bits == 0 || bits >= 0x00800000U;
      }
    }
  }
  const std::size_t *host_selection = nullptr;
  const std::uint32_t *device_selection = nullptr;
  if (s.config.selected_groups) {
    const auto offset = static_cast<std::size_t>(task.query_row) *
                        s.config.selected_groups->capacity();
    if (const auto *indices = prepared.transferred_selection())
      device_selection = reinterpret_cast<const std::uint32_t *>(
          indices->storage()->host_ptr() + indices->offset_bytes()) + offset;
    else
      host_selection = std::get<std::vector<std::size_t>>(s.selected_tokens).data() + offset;
  }
  const auto selected_token = [&](int rank) {
    if (device_selection)
      return static_cast<int>(device_selection[rank]);
    return host_selection ? static_cast<int>(host_selection[rank]) : rank;
  };
  std::size_t page_index = 0;
  if (s.config.selected_groups) {
    const auto first = selected_token(task.logical_begin);
    page_index = static_cast<std::size_t>(std::lower_bound(
        host_ranges.begin(), host_ranges.end(), first,
        [](const auto &page, int token) {
          return page.logical_token_begin + page.token_count <= token;
        }) - host_ranges.begin());
  }
  for (int rank = task.logical_begin; rank < task.logical_end; ++rank) {
    const int token = selected_token(rank);
    const float *resident_key = nullptr;
    const float *resident_value = nullptr;
    const std::byte *encoded_key_entry = nullptr;
    const std::byte *encoded_value_entry = nullptr;
    std::size_t candidate_key_begin = 0;
    std::size_t candidate_value_begin = 0;
    bool candidate = false;
    if (token >= candidate_begin && !candidate_page_resident) {
      const size_t row =
          static_cast<size_t>(token - candidate_begin);
      candidate_key_begin =
          row * s.key_row_elements + static_cast<size_t>(kvh) * kd;
      candidate_value_begin =
          row * s.value_row_elements + static_cast<size_t>(kvh) * stored_vd;
      candidate = true;
    } else {
      // Tasks visit logical tokens in order, so each resident page is found
      // once and supplies both the key and value instead of two linear scans.
      while (page_index < host_ranges.size() &&
             token >= host_ranges[page_index].logical_token_begin +
                          host_ranges[page_index].token_count)
        ++page_index;
      if (page_index < host_ranges.size()) {
        const auto &page = host_ranges[page_index];
        if (token >= page.logical_token_begin) {
          const size_t row =
              static_cast<size_t>(token - page.logical_token_begin);
          if (encoded_format) {
            encoded_key_entry = page.key_bytes +
                                row * page.key_entry_stride_bytes;
            if (compact)
              resident_value = static_cast<const float *>(page.values) +
                               row * static_cast<size_t>(page.value_row_stride) +
                               static_cast<size_t>(kvh) * stored_vd;
            else
              encoded_value_entry = page.value_bytes +
                                    row * page.value_entry_stride_bytes;
          } else {
            resident_key = static_cast<const float *>(page.keys) +
                           row * static_cast<size_t>(page.key_row_stride) +
                           static_cast<size_t>(kvh) * kd;
            resident_value = static_cast<const float *>(page.values) +
                             row * static_cast<size_t>(page.value_row_stride) +
                             static_cast<size_t>(kvh) * stored_vd;
          }
        }
      }
    }
    if (!candidate && (encoded_format
                           ? (!encoded_key_entry ||
                              (compact ? !resident_value : !encoded_value_entry))
                           : (!resident_key || !resident_value)))
      ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
    std::array<float, 32> decoded_key{}, decoded_value{};
    int decoded_key_group = -1, decoded_value_group = -1;
    const auto encoded_block = [&](bool key, int requested_group,
                                   std::array<std::uint8_t, 44> &temporary) {
      const int width = key ? kd : stored_vd;
      const auto logical = static_cast<size_t>(
          std::min(32, width - requested_group * 32));
      const auto block_bytes = kv_block_payload_bytes(*encoded_format);
      if (candidate) {
        std::array<float, 32> source{};
        const auto source_begin =
            (key ? candidate_key_begin : candidate_value_begin) +
            static_cast<size_t>(requested_group) * 32;
        for (size_t lane = 0; lane < logical; ++lane)
          source[lane] = attention_operand(
              candidate_operand(key, source_begin + lane), float16_input);
        encode_kv_block(*encoded_format,
                        std::span<const float>(source).first(logical),
                        std::span<std::uint8_t>(temporary).first(block_bytes));
        return std::span<const std::uint8_t>(temporary).first(block_bytes);
      }
      const auto groups_per_head = (static_cast<size_t>(width) + 31) / 32;
      const auto block_offset =
          (static_cast<size_t>(kvh) * groups_per_head + requested_group) * block_bytes;
      const auto *entry = key ? encoded_key_entry : encoded_value_entry;
      return std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t *>(entry + block_offset), block_bytes);
    };
    const auto encoded_operand = [&](bool key, int dimension) noexcept {
      auto &decoded = key ? decoded_key : decoded_value;
      auto &cached_group = key ? decoded_key_group : decoded_value_group;
      const int width = key ? kd : stored_vd;
      const int requested_group = dimension / 32;
      if (cached_group != requested_group) {
        const auto logical = static_cast<size_t>(
            std::min(32, width - requested_group * 32));
        try {
          std::array<std::uint8_t, 44> temporary;
          decode_kv_block(*encoded_format,
                          encoded_block(key, requested_group, temporary),
                          std::span<float>(decoded).first(logical));
        } catch (...) {
          process_fatal_invariant("encoded CPU KV attention block");
        }
        cached_group = requested_group;
      }
      return decoded[static_cast<size_t>(dimension % 32)];
    };
    // Ordinary keys occupy K; compact keys append the rotary coordinates
    // from V. Both layouts feed the same online summary and reduction.
    const auto key_operand = [&](int d) noexcept {
      const bool rotary = d >= kd;
      if (encoded_format && !rotary)
        return encoded_operand(true, d);
      const auto offset = static_cast<std::size_t>(rotary ? d - kd : d);
      return attention_operand(
          candidate ? candidate_operand(
                          !rotary, (rotary ? candidate_value_begin
                                           : candidate_key_begin) + offset)
                    : (rotary ? resident_value : resident_key)[offset],
          float16_input);
    };
    float dot = 0.0f;
    bool integer_score = false;
#ifdef VULFORMER_CPU_ATTENTION_AVX512
    if (integer_qk) {
      integer_score = true;
      try {
        for (int begin = 0; begin < qd; begin += 32) {
          std::array<std::uint8_t, 44> temporary;
          std::array<std::int16_t, 32> codes{};
          const auto count = static_cast<std::size_t>(std::min(32, qd - begin));
          const auto parameters = decode_kv_block_codes(*encoded_format,
              encoded_block(true, begin / 32, temporary),
              std::span<std::int16_t>(codes).first(count));
          constexpr int q4_maximum_code = 15;
          const auto limit = affine_keys ? q4_maximum_code :
              *encoded_format == KvBlockFormat::Q8_32_F32 ? 127 : 511;
          const auto group_count = affine_keys ? parameters.size() : 1;
          // Integer scaling must not replace the codec's subnormal rounding,
          // finite saturation or an overflowing strict dot/softcap boundary.
          constexpr float minimum_normal = std::numeric_limits<float>::min();
          for (std::size_t group = 0; group != group_count; ++group) {
            const auto [scale, minimum] = parameters[group];
            const double key_bound = affine_keys
                ? std::max(std::abs(double(minimum)),
                           std::abs(double(scale) * limit + minimum))
                : double(scale) * limit;
            integer_score &= (scale == 0.0f || scale >= minimum_normal) &&
                (minimum == 0.0f || std::abs(minimum) >= minimum_normal) &&
                key_bound <= std::numeric_limits<float>::max() &&
                query_bound * key_bound * qd <= std::numeric_limits<float>::max();
          }
          if (!integer_score) {
            dot = 0.0f;
            break;
          }
          const auto &query = integer_query[begin / 32];
          if (affine_keys) {
            const auto partial = integer_qk_q4_groups(query.values.data(), codes.data());
            const auto &query_sums = integer_query_sums[begin / 32];
            double unscaled_dot = 0.0;
            for (std::size_t group = 0; group != group_count; ++group) {
              const auto [scale, minimum] = parameters[group];
              unscaled_dot += double(partial[group]) * scale +
                              double(query_sums[group]) * minimum;
            }
            dot += static_cast<float>(double(query.scale) * unscaled_dot);
          } else {
            const auto partial = integer_qk_block32(query.values.data(), codes.data());
            dot += static_cast<float>(double(partial) * query.scale * parameters[0].scale);
          }
        }
      } catch (...) {
        process_fatal_invariant("encoded CPU KV attention block");
      }
    }
#endif
    if (!integer_score && float32_input && !compact) {
      const auto *query = query_f32 + query_begin;
      const auto *key = candidate ? key_f32 + candidate_key_begin : resident_key;
      if (encoded_format) {
        // Decode once per channel block, rather than test its cached group
        // and select an operand for every scalar coordinate.
        for (int begin = 0; begin < qd; begin += 32) {
          (void)encoded_operand(true, begin);
          const auto count = std::min(32, qd - begin);
          for (int lane = 0; lane < count; ++lane)
            dot += query[begin + lane] * decoded_key[lane];
        }
      } else {
        for (int d = 0; d < qd; ++d)
          dot += query[d] * key[d];
      }
    } else if (!integer_score) {
      for (int d = 0; d < qd; ++d) {
        const auto offset = static_cast<std::size_t>(d);
        const float query = attention_operand(
            float32_input ? query_f32[query_begin + offset]
                          : load_cpu_activation(s.queries, query_begin + offset),
            float16_input);
        dot += query * key_operand(d);
      }
    }
    const float score =
        transform(dot * s.config.score_scale, s.config.score_transform,
                  s.config.score_transform_param);
    // Softcap can turn an infinite intermediate dot into a finite score.
    // Classify raw operands only if the transformed score is still invalid;
    // otherwise preserve the existing visible-KV numerical path.
    if (!std::isfinite(score)) {
      if (!std::isfinite(dot)) {
        for (int d = 0; d < qd; ++d) {
          const auto offset = static_cast<std::size_t>(d);
          const float query = attention_operand(
              load_cpu_activation(s.queries, query_begin + offset),
              float16_input);
          if (!std::isfinite(query))
            nonfinite_fatal("CPU paged cached attention query nonfinite", token,
                            d, query);
          const float key = key_operand(d);
          if (!std::isfinite(key))
            nonfinite_fatal(
                candidate
                    ? "CPU paged cached attention candidate key nonfinite"
                    : "CPU paged cached attention resident key nonfinite",
                token, d, key);
        }
        nonfinite_fatal("CPU paged cached attention dot arithmetic nonfinite",
                        token, qd, dot);
      }
      nonfinite_fatal("CPU paged cached attention score nonfinite", token, qd,
                      score);
    }
    const float next_max = std::max(maximum, score);
    const float old_scale = std::exp(maximum - next_max);
    const float weight = std::exp(score - next_max);
    denominator = denominator * old_scale + weight;
    if (float32_input) {
      const float *value = candidate
          ? (compact ? key_f32 + candidate_key_begin
                     : value_f32 + candidate_value_begin)
          : (compact ? resident_key : resident_value);
      for (int begin = 0; begin < vd; begin += 32) {
        const auto count = std::min(32, vd - begin);
        const float *block;
        if (encoded_format) {
          (void)encoded_operand(compact, begin);
          block = compact ? decoded_key.data() : decoded_value.data();
        } else
          block = value + begin;
        if (count == 32)
          update_block(sum + begin, block, old_scale, weight);
        else
          for (int lane = 0; lane < count; ++lane)
            sum[begin + lane] = sum[begin + lane] * old_scale +
                                weight * block[lane];
      }
    } else {
      for (int d = 0; d < vd; ++d) {
        const float value = encoded_format
                                ? encoded_operand(compact, d)
                                : attention_operand(
                                      candidate ? candidate_operand(
                                                      compact,
                                                      (compact ? candidate_key_begin
                                                               : candidate_value_begin) +
                                                          static_cast<std::size_t>(d))
                                                : (compact ? resident_key
                                                           : resident_value)[d],
                                      float16_input);
        sum[d] = sum[d] * old_scale + weight * value;
      }
    }
    maximum = next_max;
  }
  if (!std::isfinite(maximum) || !std::isfinite(denominator) ||
      denominator <= 0.0f)
    process_fatal_invariant("CPU paged cached attention nonfinite summary");
  maxima[task_index] = maximum;
  denominators[task_index] = denominator;
}

void CpuFloat32PagedCachedAttentionExecutor::compute_task_range(
    const PreparedCpuFloat32PagedCachedAttention &prepared, std::size_t begin,
    std::size_t end) const noexcept {
  if (!prepared.impl_ || begin >= end || end > prepared.impl_->tasks.size())
    ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::CpuPagedAttentionCompute);
  for (std::size_t index = begin; index < end; ++index)
    compute_tile(prepared, index);
}

void CpuFloat32PagedCachedAttentionExecutor::reduce(
    const PreparedCpuFloat32PagedCachedAttention &prepared) const noexcept {
  if (!prepared.impl_ || !prepared.impl_->live_for_compute())
    ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::CpuPagedAttentionReduction);
  const auto &s = *prepared.impl_;
  const float *weighted = read(s.workspace.weighted_values);
  const float *maxima = read(s.workspace.maxima);
  const float *denominators = read(s.workspace.denominators);
  float *output = write(s.output);
  float *reduced_maxima =
      s.workspace.reduced_maxima ? write(*s.workspace.reduced_maxima) : nullptr;
  float *reduced_denominators = s.workspace.reduced_denominators
                                    ? write(*s.workspace.reduced_denominators)
                                    : nullptr;
  const float *sinks = s.attention_sinks ? read(*s.attention_sinks) : nullptr;
  const int qh = s.config.query_head_count, vd = s.config.value_head_dim;
  size_t task_index = 0;
  for (int row = 0; row < s.config.query_rows; ++row)
    for (int head = 0; head < qh; ++head) {
      const size_t unit = static_cast<size_t>(row) * qh + head;
      float maximum =
          sinks ? sinks[head] : -std::numeric_limits<float>::infinity();
      float denominator = sinks ? 1.0f : 0.0f;
      float *sum = output + unit * vd;
      std::fill_n(sum, vd, 0.0f);
      while (task_index < s.tasks.size() &&
             s.tasks[task_index].query_row == row &&
             s.tasks[task_index].query_head == head) {
        const float next_max = std::max(maximum, maxima[task_index]);
        const float old_scale = std::exp(maximum - next_max);
        const float tile_scale = std::exp(maxima[task_index] - next_max);
        denominator =
            denominator * old_scale + denominators[task_index] * tile_scale;
        const float *tile_sum = weighted + task_index * vd;
        for (int d = 0; d < vd; ++d)
          sum[d] = sum[d] * old_scale + tile_sum[d] * tile_scale;
        maximum = next_max;
        ++task_index;
      }
      if (!std::isfinite(denominator) || denominator <= 0.0f)
        ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
      if (reduced_maxima) {
        reduced_maxima[unit] = maximum;
        reduced_denominators[unit] = denominator;
      }
      for (int d = 0; d < vd; ++d) {
        sum[d] /= denominator;
        if (!std::isfinite(sum[d]))
          ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
      }
    }
  if (task_index != s.tasks.size())
    ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
}

void CpuFloat32PagedCachedAttentionExecutor::publish(
    const PreparedCpuFloat32PagedCachedAttention &prepared) const noexcept {
  if (!prepared.impl_ || !prepared.impl_->live_for_compute())
    ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
  const auto &s = *prepared.impl_;
  if (s.reads_published_candidate || s.config.bidirectional_canvas)
    return;
  if (s.new_keys.tensor().desc().dtype == TensorDType::Float32) {
    s.authorization.publish_prevalidated(
        {read(s.new_keys), s.new_key_elements},
        {read(s.new_values), s.new_value_elements});
    return;
  }
  if (!s.workspace.candidate_keys_float32 ||
      !s.workspace.candidate_values_float32)
    ::vulformer::process_fatal_invariant("cpu float32 paged cached attention invariant");
  auto *keys = write(*s.workspace.candidate_keys_float32);
  auto *values = write(*s.workspace.candidate_values_float32);
  load_cpu_activation_range(s.new_keys, 0, {keys, s.new_key_elements});
  load_cpu_activation_range(s.new_values, 0, {values, s.new_value_elements});
  if (s.new_keys.tensor().desc().dtype == TensorDType::Float16) {
    // Committed pages are Float32: publish the same bounded operands that the
    // current attention step consumed, not overflowed Float16 infinities.
    for (std::size_t index = 0; index < s.new_key_elements; ++index)
      keys[index] = attention_operand(keys[index], true);
    for (std::size_t index = 0; index < s.new_value_elements; ++index)
      values[index] = attention_operand(values[index], true);
  }
  s.authorization.publish_prevalidated({keys, s.new_key_elements},
                                       {values, s.new_value_elements});
}

void CpuFloat32PagedCachedAttentionExecutor::execute(
    const PreparedCpuFloat32PagedCachedAttention &prepared) const noexcept {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::CpuAttentionContinuation);
  compute(prepared);
  publish(prepared);
}

} // namespace vulformer
