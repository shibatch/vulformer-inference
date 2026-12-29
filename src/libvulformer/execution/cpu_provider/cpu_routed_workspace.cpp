#include "execution/cpu_provider/cpu_routed_workspace.hpp"
#include "core/checked/checked.hpp"

#include <stdexcept>

namespace vulformer {

// Resolve typed banks once before composing their canonical arena extent.
// The shared scalar is an alias of the dead router, not another allocation.
CpuRoutedWorkspacePlan::CpuRoutedWorkspacePlan(CpuRoutedWorkspaceShape shape)
    : shape_(shape) {
  if (!shape.rows || !shape.hidden || !shape.intermediate || !shape.experts ||
      !shape.selected || shape.selected > shape.experts ||
      (shape.contribution_order != CpuExpertContributionOrder::ExpertId &&
       shape.contribution_order != CpuExpertContributionOrder::SelectedSlot))
    throw std::invalid_argument("invalid CPU routed workspace shape");
  const auto activation_dtype =
      activation_tensor_dtype(shape.activation_storage);
  // Declare each typed bank once and retain its existing capacity charge.
  const auto add = [&](CpuRoutedRegion region, std::size_t rows,
                       std::size_t width, bool activation) {
    const auto r = checked::try_narrow<std::int64_t>(rows);
    const auto w = checked::try_narrow<std::int64_t>(width);
    if (!r || !w)
      throw std::overflow_error("CPU routed workspace shape overflows");
    auto desc = TensorDesc(activation ? activation_dtype : TensorDType::Float32,
                           {r.value(), w.value()});
    auto &elements = activation ? activation_elements_ : float32_elements_;
    const auto total = checked::try_add(elements, desc.element_count);
    if (!total)
      throw std::overflow_error("CPU routed workspace element count overflows");
    elements = total.value();
    entries_.push_back({region,
                        {std::move(desc), TensorMemoryKind::HostPageable,
                         alignof(float), ""}});
  };
  add(CpuRoutedRegion::Router, shape.rows, shape.experts, true);
  add(CpuRoutedRegion::Input, shape.rows, shape.hidden, true);
  const auto gate_up_width =
      checked::try_multiply(shape.intermediate, std::size_t{2});
  if (!gate_up_width)
    throw std::overflow_error("CPU routed gate/up width overflows");
  add(CpuRoutedRegion::GateUp, shape.rows, gate_up_width.value(), true);
  add(CpuRoutedRegion::Product, shape.rows, shape.intermediate, true);
  add(CpuRoutedRegion::ExpertOutput, shape.rows, shape.hidden, true);
  // Only slot-ordered consumers must keep completed outputs across experts.
  // Their route weights and sum are F32; the outputs keep selected storage.
  const auto choices = checked::try_multiply(shape.rows, shape.selected);
  if (!choices)
    throw std::overflow_error("CPU routed choice count overflows");
  selection_capacity_ = choices.value();
  if (shape.contribution_order == CpuExpertContributionOrder::SelectedSlot)
    add(CpuRoutedRegion::SelectedContributions, choices.value(), shape.hidden,
        true);
  add(CpuRoutedRegion::Merged, shape.rows, shape.hidden, false);
  add(CpuRoutedRegion::Probabilities, 1, shape.experts, false);
  add(CpuRoutedRegion::Weights, shape.rows, shape.selected, false);
  TensorArenaLayout layout;
  append_arena_layout(TensorMemoryKind::HostPageable, layout);
  bytes_ = layout.bytes();
}

std::size_t CpuRoutedWorkspacePlan::tensor_requirement_count() const noexcept {
  return entries_.size();
}
const CompiledProgramTensorRequirement &
CpuRoutedWorkspacePlan::tensor_requirement(std::size_t index) const {
  return entries_.at(index).requirement;
}

// Acquire exactly the declared CPU ranges. Prepared bindings retain their
// arena storage after this plan and the local cursor have been released.
CpuRoutedWorkspace CpuRoutedWorkspacePlan::allocate() const {
  CpuRoutedWorkspace result;
  TensorArena arena(TensorStorage::make_host(
      Place::local_cpu(), tensor_requirement(0).memory, bytes_));
  for (const auto &entry : entries_) {
    const auto &declaration = entry.requirement;
    result.bindings_[static_cast<std::size_t>(entry.region)].emplace(
        ModelExecutionTensorBinding::output(
            arena.allocate(declaration.allocation, declaration.alignment_bytes,
                           declaration.label)));
  }
  // Split projections consume disjoint contiguous halves; a fused interleaved
  // projection consumes the whole bank. These views are mutually exclusive
  // per expert, with no extra activation allocation or stale-row exposure.
  const auto &gate_up = result.binding(CpuRoutedRegion::GateUp).tensor();
  const auto plane = TensorDesc(
      gate_up.desc().dtype, {static_cast<std::int64_t>(shape_.rows),
                             static_cast<std::int64_t>(shape_.intermediate)});
  for (const auto region : {CpuRoutedRegion::Gate, CpuRoutedRegion::Up}) {
    const auto offset = gate_up.offset_bytes() +
                        (region == CpuRoutedRegion::Up ? plane.byte_size : 0);
    result.bindings_[static_cast<std::size_t>(region)].emplace(
        ModelExecutionTensorBinding::output(
            TensorHandle(plane, gate_up.storage(), offset, plane.byte_size)));
  }
  // Route selection and expert scatter finish before the shared scalar is
  // projected. Reuse the dead router prefix instead of allocating another bank.
  if (shape_.shared_gate) {
    const auto &router = result.binding(CpuRoutedRegion::Router).tensor();
    const auto desc = TensorDesc(router.desc().dtype,
                                 {static_cast<std::int64_t>(shape_.rows), 1});
    result.bindings_[static_cast<std::size_t>(CpuRoutedRegion::SharedGate)]
        .emplace(ModelExecutionTensorBinding::output(TensorHandle(
            desc, router.storage(), router.offset_bytes(), desc.byte_size)));
  }
  result.selected_ids.resize(selection_capacity_);
  result.expert_order.resize(shape_.experts);
  result.selected_rows.reserve(shape_.rows);
  result.selected_slots.reserve(shape_.rows);
  return result;
}

const ModelExecutionTensorBinding &
CpuRoutedWorkspace::binding(CpuRoutedRegion region) const {
  const auto &result = bindings_.at(static_cast<std::size_t>(region));
  if (!result)
    throw std::invalid_argument("CPU routed region was not planned");
  result->validate();
  return *result;
}

ModelExecutionTensorBinding CpuRoutedWorkspace::prefix(CpuRoutedRegion region,
                                                       std::size_t rows,
                                                       bool input) const {
  const auto &source = binding(region).tensor();
  if (!rows || rows > static_cast<std::size_t>(source.desc().shape[0]))
    throw std::invalid_argument("CPU routed prefix exceeds its planned rows");
  auto desc = TensorDesc(source.desc().dtype, {static_cast<std::int64_t>(rows),
                                               source.desc().shape[1]});
  const auto bytes = desc.byte_size;
  TensorHandle view(std::move(desc), source.storage(), source.offset_bytes(),
                    bytes);
  return input ? ModelExecutionTensorBinding::input(std::move(view))
               : ModelExecutionTensorBinding::output(std::move(view));
}

} // namespace vulformer
