#pragma once

#include "tensor_handle.hpp"
#include "core/process_fatal.hpp"

#include <cmath>
#include <cstdint>
#include <exception>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>

namespace vulformer {

// The same lowest-index-tie reduction serves checked and legacy unchecked
// host-logit owners. Their different input validation stays at each caller.
template <class Eligible>
inline std::optional<std::int64_t>
select_greedy_candidates(std::span<const float> row,
                         Eligible &&eligible) noexcept {
  std::optional<std::size_t> selected;
  for (std::size_t token = 0; token < row.size(); ++token) {
    if (!eligible(token))
      continue;
    if (!selected || row[token] > row[*selected])
      selected = token;
  }
  if (!selected)
    return std::nullopt;
  return static_cast<std::int64_t>(*selected);
}

inline std::optional<std::int64_t> select_greedy_row(
    std::span<const float> row,
    const std::set<std::int64_t> &suppressed_token_ids = {}) noexcept {
  if (row.empty() && suppressed_token_ids.empty())
    return std::int64_t{0}; // Preserve the legacy unchecked empty-row result.
  return select_greedy_candidates(row, [&](std::size_t token) {
    return !suppressed_token_ids.count(static_cast<std::int64_t>(token));
  });
}

inline std::int64_t select_unchecked_greedy_token(
    const float *logits, std::size_t element_count,
    std::size_t vocabulary_size) noexcept {
  if (!logits || element_count < vocabulary_size)
    ::vulformer::process_fatal_invariant("generation selection invariant");
  return *select_greedy_row(std::span(logits + element_count - vocabulary_size,
                                      vocabulary_size));
}

// Select from the authoritative last vocabulary row. Validate every logit,
// including suppressed/padded coordinates, and retain lowest-index ties.
inline std::int64_t
select_greedy_token(const TensorHandle &logits,
                    std::size_t expected_vocabulary_size,
                    const std::set<std::int64_t> &suppressed_token_ids = {},
                    std::size_t decodable_vocabulary_size = 0) {
  if (!logits.is_valid() || logits.desc().dtype != TensorDType::Float32 ||
      logits.desc().shape.size() != 2 || logits.desc().shape[0] <= 0 ||
      logits.desc().shape[1] <= 0 ||
      static_cast<std::size_t>(logits.desc().shape[1]) !=
          expected_vocabulary_size ||
      logits.place() != Place::local_cpu() ||
      !logits.storage()->is_host_visible() ||
      logits.accessible_size_bytes() < logits.desc().byte_size)
    throw std::runtime_error("malformed greedy logits tensor");
  const auto *values = reinterpret_cast<const float *>(
      logits.storage()->host_ptr() + logits.offset_bytes());
  const std::size_t row = static_cast<std::size_t>(logits.desc().shape[0] - 1);
  const float *last = values + row * expected_vocabulary_size;
  const auto selection_width = decodable_vocabulary_size
                                   ? decodable_vocabulary_size
                                   : expected_vocabulary_size;
  if (selection_width > expected_vocabulary_size)
    throw std::runtime_error("invalid decodable vocabulary size");
  for (std::size_t token = 0; token < expected_vocabulary_size; ++token) {
    if (!std::isfinite(last[token]))
      throw std::runtime_error("non-finite greedy logit");
  }
  const auto selected = select_greedy_row(
      std::span(last, selection_width), suppressed_token_ids);
  if (!selected)
    throw std::runtime_error("greedy generation suppresses every token");
  return *selected;
}

} // namespace vulformer
