#pragma once

#include "quantized_vulkan_gemm.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include <algorithm>
#include <cmath>
#include <limits>

namespace vulformer {

// Only candidates surviving warm-up screening and strict median pruning
// contribute medians. Never promote a warm-up value to a scored sample.
struct QuantizedVulkanTuningSweep {
  QuantizedVulkanGemmTuningDecision decision =
      QuantizedVulkanGemmTuningDecision::Measured;
  std::vector<std::optional<std::uint64_t>> medians;
  // Includes warm-ups, even for candidates that are then eliminated.
  long double charged_device_ns = 0;
  std::size_t completed_rounds = 0;
  std::size_t skipped_samples = 0;
  std::size_t warmup_rejections = 0;
  // Optional local diagnostic. Only the first warm-up covers every initial
  // candidate. This vector never enters the profile or the resident cache.
  std::vector<std::uint64_t> first_warmup_ticks;
  std::vector<bool> rejected_in_warmup;
  std::optional<std::size_t> fastest_warmup;
};

// Each callback submits one complete round. A bad timestamp invalidates the
// measurement. Expiry between rounds preserves the common prefix.
template <class MeasureRound>
QuantizedVulkanTuningSweep measure_quantized_vulkan_candidates(
    std::size_t count, const QuantizedVulkanGemmTuningParameters &options,
    float timestamp_period_ns, MeasureRound measure_round) {
  using Decision = QuantizedVulkanGemmTuningDecision;
  const auto rounds = options.samples_per_candidate;
  if (!count || !rounds)
    throw std::invalid_argument("empty packed GEMM timing sweep");
  if (!(timestamp_period_ns > 0) || !std::isfinite(timestamp_period_ns))
    throw std::invalid_argument("invalid packed GEMM timestamp period");
  const bool prune = !options.require_all_medians && options.save_path.empty();
  QuantizedVulkanTuningSweep result;
  result.medians.resize(count);
  result.rejected_in_warmup.resize(count);
  std::vector<std::vector<std::uint64_t>> timings(count);
  for (auto &values : timings)
    values.reserve(rounds);

  // The upper median has zero-based rank r = floor(rounds / 2). Once any
  // candidate has r+1 observations, its current value at r is an upper bound
  // on its final median. Another candidate with rounds-r values strictly
  // above that bound cannot reach it with the remaining observations. This
  // also proves a loss at every intermediate completed round. Equal times
  // stay in the comparison for the normal kernel-ID tie break.
  const auto rank = rounds / 2;
  const auto losses = rounds - rank;
  auto ceiling = std::numeric_limits<std::uint64_t>::max();
  std::vector<std::size_t> order;
  order.reserve(count);
  std::vector<std::uint64_t> ticks(count);
  // Accumulate in device ticks without per-candidate rounding or unsigned
  // wrap. Pipeline creation, recording, submission and CPU waits have no
  // timestamp pair and cannot exhaust this shape's budget.
  long double total_ticks = 0;
  const auto run_round = [&](std::size_t round, bool timed) {
    if (result.charged_device_ns >= options.per_shape_budget.count()) {
      result.decision = result.completed_rounds ? Decision::MeasuredPrefix
                                                : Decision::BudgetExhausted;
      return false;
    }
    order.clear();
    for (std::size_t position = 0; position < count; ++position) {
      const auto index =
          quantized_vulkan_tuning_round_candidate(count, round, position);
      const auto &values = timings[index];
      if (result.rejected_in_warmup[index] ||
          (prune && values.size() >= losses &&
           values[values.size() - losses] > ceiling)) {
        if (timed)
          ++result.skipped_samples;
      } else {
        order.push_back(index);
      }
    }
    auto elapsed = std::span{ticks}.first(order.size());
    std::ranges::fill(elapsed, 0);
    if (!measure_round(std::span<const std::size_t>{order}, elapsed) ||
        std::ranges::find(elapsed, 0) != elapsed.end()) {
      result.decision = Decision::MeasurementFailed;
      return false;
    }
    for (const auto delta : elapsed)
      total_ticks += delta;
    result.charged_device_ns = total_ticks * timestamp_period_ns;
    if (!timed && round == 0 && options.verbose) {
      result.first_warmup_ticks.resize(count);
      for (std::size_t i = 0; i < order.size(); ++i)
        result.first_warmup_ticks[order[i]] = elapsed[i];
    }
    if (!timed && prune) {
      // This is a speed heuristic separate from the proven loss above.
      // First-use host preparation is outside the device intervals. Keep
      // exact 4x ties and compare without overflowing a timestamp product.
      constexpr std::uint64_t factor = 4;
      const auto fastest = std::ranges::min_element(elapsed);
      result.fastest_warmup = order[fastest - elapsed.begin()];
      for (std::size_t i = 0; i < order.size(); ++i) {
        if ((elapsed[i] - 1) / factor >= *fastest) {
          result.rejected_in_warmup[order[i]] = true;
          ++result.warmup_rejections;
        }
      }
    } else if (timed) {
      for (std::size_t i = 0; i < order.size(); ++i) {
        auto &values = timings[order[i]];
        const auto ticks_used = elapsed[i];
        values.insert(std::upper_bound(values.begin(), values.end(), ticks_used),
                      ticks_used);
        if (values.size() > rank)
          ceiling = std::min(ceiling, values[rank]);
      }
    }
    return true;
  };

  // Paired rotation keeps clock position independent of candidate identity.
  // Warm-ups can screen clear outliers but never enter the medians.
  for (std::size_t i = 0; i < options.warmup_samples; ++i)
    if (!run_round(i, false))
      return result;
  for (std::size_t i = 0; i < rounds; ++i) {
    if (!run_round(i, true))
      return result;
    ++result.completed_rounds;
    for (std::size_t j = 0; j < count; ++j) {
      const auto &values = timings[j];
      if (values.size() == result.completed_rounds)
        result.medians[j] = values[result.completed_rounds / 2];
      else
        result.medians[j].reset();
    }
  }
  return result;
}

} // namespace vulformer

#endif
