#include "execution/cpu_provider/cpu_expert_routes.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace vulformer {

void prepare_cpu_normalized_router_input(
    const ModelExecutionTensorBinding &residual,
    const ModelExecutionTensorBinding &scales,
    const ModelExecutionTensorBinding &normalized,
    const ModelExecutionTensorBinding &output, float epsilon) {
  const auto &shape = residual.tensor().desc().shape;
  if (shape.size() != 2 || shape[1] <= 0 ||
      normalized.tensor().desc().shape != shape ||
      output.tensor().desc().shape != shape ||
      scales.tensor().desc().element_count !=
          static_cast<std::size_t>(shape[1]))
    throw std::invalid_argument("CPU normalized router geometry mismatch");
  const auto mode =
      activation_storage_mode_from_dtype(normalized.tensor().desc().dtype);
  validate_cpu_activation_binding(output,
                                  ModelExecutionTensorBindingRole::Output, mode,
                                  shape, "CPU normalized router output");
  validate_cpu_activation_binding(
      scales, ModelExecutionTensorBindingRole::Parameter,
      ActivationStorageMode::Float32, std::array<std::int64_t, 1>{shape[1]},
      "CPU normalized router scales");
  CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32RmsNorm(
      ModelExecutionTensorBinding::input(residual.tensor()), normalized,
      epsilon));
  const auto hidden = static_cast<std::size_t>(shape[1]);
  const auto divisor = std::sqrt(static_cast<float>(hidden));
  for (std::size_t index = 0; index < residual.tensor().desc().element_count;
       ++index)
    store_cpu_activation(output, index,
                         load_cpu_activation(normalized, index) *
                             load_cpu_activation(scales, index % hidden) /
                             divisor);
}

CpuSoftmaxExpertSelection::CpuSoftmaxExpertSelection(std::size_t expert_count)
    : probabilities_(expert_count), order_(expert_count) {
  if (!expert_count)
    throw std::invalid_argument("CPU softmax expert count is zero");
}

void CpuSoftmaxExpertSelection::select(std::span<const float> logits,
                                       std::span<std::size_t> ids,
                                       std::span<float> weights,
                                       bool normalize_selected,
                                       float scaling_factor) {
  if (logits.size() != probabilities_.size() ||
      !std::isfinite(scaling_factor) || scaling_factor <= 0.0f)
    throw std::invalid_argument("invalid CPU softmax router row");
  std::copy(logits.begin(), logits.end(), probabilities_.begin());
  select_cpu_softmax_experts(probabilities_, order_, ids, weights,
                             normalize_selected, scaling_factor);
}

void select_cpu_softmax_experts(std::span<float> probabilities,
                                std::span<std::size_t> order,
                                std::span<std::size_t> ids,
                                std::span<float> weights,
                                bool normalize_selected, float scaling_factor) {
  if (probabilities.empty() || order.size() != probabilities.size() ||
      ids.empty() || ids.size() > probabilities.size() ||
      weights.size() != ids.size() || !std::isfinite(scaling_factor) ||
      scaling_factor <= 0.0f)
    throw std::invalid_argument("invalid CPU softmax expert selection ranges");

  // Keep the full row's ascending-expert reductions and Float32 stores. The
  // selected order is descending probability with lower expert ID on ties.
  const float maximum =
      *std::max_element(probabilities.begin(), probabilities.end());
  float sum = 0.0f;
  for (auto &value : probabilities)
    sum += value = std::exp(value - maximum);
  for (auto &value : probabilities)
    value /= sum;
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::sort(order.begin(), order.end(), [&](auto left, auto right) {
    if (probabilities[left] != probabilities[right])
      return probabilities[left] > probabilities[right];
    return left < right;
  });
  float selected_sum = 0.0f;
  for (std::size_t slot = 0; slot < ids.size(); ++slot)
    selected_sum += probabilities[order[slot]];
  for (std::size_t slot = 0; slot < ids.size(); ++slot) {
    ids[slot] = order[slot];
    weights[slot] = normalize_selected
                        ? probabilities[order[slot]] / selected_sum
                        : probabilities[order[slot]];
    weights[slot] *= scaling_factor;
  }
}

namespace {
template <class Index>
void select_topk_logit_softmax(std::span<const float> logits, std::size_t rows,
                               std::size_t experts, std::size_t selected,
                               std::span<Index> ids,
                               std::span<float> weights) noexcept {
  const auto row_experts = checked::try_multiply(rows, experts);
  const auto row_selected = checked::try_multiply(rows, selected);
  if (!rows || !experts || !selected || selected > experts || !row_experts ||
      !row_selected || logits.size() != row_experts.value() ||
      ids.size() != row_selected.value() ||
      weights.size() != row_selected.value())
    ::vulformer::process_fatal_invariant("cpu expert routes invariant");
  for (std::size_t row = 0; row < rows; ++row) {
    const auto row_e = row * experts;
    const auto row_k = row * selected;
    for (std::size_t expert = 0; expert < experts; ++expert)
      if (!std::isfinite(logits[row_e + expert]))
        ::vulformer::process_fatal_invariant("cpu expert routes invariant");
    for (std::size_t choice = 0; choice < selected; ++choice) {
      std::size_t best = experts;
      for (std::size_t expert = 0; expert < experts; ++expert) {
        bool used = false;
        for (std::size_t prior = 0; prior < choice; ++prior)
          used |= ids[row_k + prior] == static_cast<Index>(expert);
        if (!used && (best == experts ||
                      logits[row_e + expert] >
                          logits[row_e + static_cast<std::size_t>(best)]))
          best = static_cast<Index>(expert);
      }
      ids[row_k + choice] = best;
    }
    float maximum = logits[row_e + static_cast<std::size_t>(ids[row_k])];
    float denominator = 0.0f;
    for (std::size_t choice = 1; choice < selected; ++choice)
      maximum = std::max(
          maximum,
          logits[row_e + static_cast<std::size_t>(ids[row_k + choice])]);
    for (std::size_t choice = 0; choice < selected; ++choice)
      denominator += std::exp(
          logits[row_e + static_cast<std::size_t>(ids[row_k + choice])] -
          maximum);
    if (!std::isfinite(denominator) || denominator <= 0.0f)
      ::vulformer::process_fatal_invariant("cpu expert routes invariant");
    for (std::size_t choice = 0; choice < selected; ++choice) {
      weights[row_k + choice] =
          std::exp(
              logits[row_e + static_cast<std::size_t>(ids[row_k + choice])] -
              maximum) /
          denominator;
      if (!std::isfinite(weights[row_k + choice]))
        ::vulformer::process_fatal_invariant("cpu expert routes invariant");
    }
  }
}

} // namespace

void select_cpu_topk_logit_softmax(std::span<const float> logits,
                                   std::size_t rows, std::size_t experts,
                                   std::size_t selected,
                                   std::span<std::int32_t> ids,
                                   std::span<float> weights) noexcept {
  select_topk_logit_softmax(logits, rows, experts, selected, ids, weights);
}

void select_cpu_topk_logit_softmax(std::span<const float> logits,
                                   std::size_t rows, std::size_t experts,
                                   std::size_t selected,
                                   std::span<std::size_t> ids,
                                   std::span<float> weights) noexcept {
  select_topk_logit_softmax(logits, rows, experts, selected, ids, weights);
}

} // namespace vulformer
