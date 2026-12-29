#include "execution/architectures/paged_transformer/common/local_routed_expert_exchange.hpp"

#include "core/checked/checked.hpp"

#include <algorithm>
#include <stdexcept>

namespace vulformer {

namespace {

std::size_t checked_choices(std::size_t rows, std::size_t selected) {
  const auto choices = checked::try_multiply(rows, selected);
  if (!rows || !selected || !choices)
    throw std::invalid_argument("local routed choice shape is invalid");
  return choices.value();
}

std::size_t checked_values(std::size_t choices, std::size_t hidden) {
  const auto values = checked::try_multiply(choices, hidden);
  if (!hidden || !values)
    throw std::invalid_argument("local routed value shape is invalid");
  return values.value();
}

bool same_choice(const VulkanExpertBatchRowMap &a,
                 const VulkanExpertBatchRowMap &b) noexcept {
  return a.request == b.request && a.request_epoch == b.request_epoch &&
         a.unit == b.unit && a.operation == b.operation &&
         a.packed_row == b.packed_row && a.logical_row == b.logical_row &&
         a.selected_slot == b.selected_slot &&
         a.logical_expert == b.logical_expert &&
         a.physical_expert == b.physical_expert && a.output_row == b.output_row;
}

} // namespace

void plan_local_routed_expert_deliveries(
    const LocalFixedWeightAssignment &assignment, std::size_t layer,
    std::span<const VulkanExpertBatchRowMap> rows,
    std::span<LocalRoutedExpertDelivery> output) {
  if (layer >= assignment.dense_layer_places().size() || rows.empty() ||
      output.size() != rows.size())
    throw std::invalid_argument("local routed layer has no rows");
  const auto experts = assignment.expert_places(layer);
  if (experts.empty())
    throw std::invalid_argument("local routed layer has no expert placement");
  for (const auto &row : rows) {
    if (!row.request.raw_id() || !row.request_epoch || !row.operation.value ||
        row.unit.request_id != row.request ||
        row.unit.unit_index != layer + 1 ||
        row.logical_expert >= experts.size())
      throw std::invalid_argument("local routed row identity is invalid");
  }
  for (std::size_t index = 0; index < rows.size(); ++index) {
    const auto &row = rows[index];
    output[index] = {row, assignment.dense_layer_places()[layer],
                     experts[row.logical_expert]};
  }
}

void publish_local_routed_contribution(
    const LocalRoutedExpertDelivery &expected,
    const VulkanExpertBatchRowMap &completed,
    LocalDeviceHandle completed_device, std::span<const float> values,
    std::span<float> contribution_bank, std::span<std::uint8_t> arrived,
    std::size_t rows, std::size_t selected_per_row, std::size_t hidden_width) {
  const auto choices = checked_choices(rows, selected_per_row);
  const auto total_values = checked_values(choices, hidden_width);
  if (arrived.size() != choices || contribution_bank.size() != total_values ||
      values.size() != hidden_width ||
      completed_device != expected.destination ||
      !same_choice(expected.row, completed) || completed.logical_row >= rows ||
      completed.selected_slot >= selected_per_row)
    throw std::invalid_argument("local routed contribution differs from plan");
  const auto choice =
      completed.logical_row * selected_per_row + completed.selected_slot;
  if (arrived[choice])
    throw std::invalid_argument("local routed contribution is duplicated");
  std::copy(values.begin(), values.end(),
            contribution_bank.begin() + choice * hidden_width);
  arrived[choice] = 1;
}

void require_complete_local_routed_contributions(
    std::span<const std::uint8_t> arrived) {
  if (arrived.empty() || std::any_of(arrived.begin(), arrived.end(),
                                     [](auto value) { return value != 1; }))
    throw std::invalid_argument("local routed contributions are incomplete");
}

void merge_ordered_float32_expert_contributions(
    std::size_t rows, std::size_t selected_per_row, std::size_t hidden_width,
    std::span<const float> weights, std::span<const float> contributions,
    std::span<float> merged) {
  const auto choices = checked_choices(rows, selected_per_row);
  const auto total_values = checked_values(choices, hidden_width);
  const auto output_values = checked_values(rows, hidden_width);
  if (weights.size() != choices || contributions.size() != total_values ||
      merged.size() != output_values)
    throw std::invalid_argument("local routed merge bank shape differs");
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t selected = 0; selected < selected_per_row; ++selected) {
      const auto choice = row * selected_per_row + selected;
      const auto weight = weights[choice];
      for (std::size_t hidden = 0; hidden < hidden_width; ++hidden)
        merged[row * hidden_width + hidden] +=
            weight * contributions[choice * hidden_width + hidden];
    }
}

} // namespace vulformer
