#include "transformer_gated_delta_workspace.hpp"

#include <stdexcept>
#include <utility>

namespace vulformer {

TransformerGatedDeltaWorkspacePlan::TransformerGatedDeltaWorkspacePlan(
    std::size_t rows, const TransformerGatedDeltaGeometry &geometry,
    TensorMemoryKind memory, std::size_t alignment_bytes,
    bool grouped_input, bool grouped_gates) : memory_(memory) {
  if (!rows)
    throw std::invalid_argument("gated delta workspace requires positive rows");
  if (memory != TensorMemoryKind::HostPageable &&
      memory != TensorMemoryKind::GpuDeviceLocal)
    throw std::invalid_argument("unsupported gated delta workspace memory kind");
  const auto r = to_int64_checked(rows);
  using R = TransformerGatedDeltaRegion;
  const auto add = [&](R region, std::vector<std::int64_t> shape, const char *label) {
    regions_.push_back(region);
    entries_.push_back({TensorDesc::f32(std::move(shape)),
                        memory, alignment_bytes, label});
  };
  // Inactive fused source planes do not acquire memory. Semantic planes keep
  // explicit region identities when either optional source is absent.
  if (grouped_input)
    add(R::Qkvz, {r, to_int64_checked(geometry.qkvz_width())}, "gated delta fused QKVZ");
  if (grouped_gates)
    add(R::BetaDecay, {r, to_int64_checked(geometry.beta_decay_width())}, "gated delta fused BA");
  add(R::ConvolutionInput, {r, to_int64_checked(geometry.convolution_width())}, "gated delta convolution input");
  add(R::ConvolutionOutput, {r, to_int64_checked(geometry.convolution_width())}, "gated delta convolution output");
  for (const auto &[region, label] : {std::pair{R::Query, "gated delta query"},
                                     std::pair{R::Key, "gated delta key"}})
    add(region, {r, to_int64_checked(geometry.key_heads()),
                 to_int64_checked(geometry.key_dim())}, label);
  for (const auto &[region, label] : {std::pair{R::Value, "gated delta value"},
                                     std::pair{R::Z, "gated delta Z"}})
    add(region, {r, to_int64_checked(geometry.value_heads()),
                 to_int64_checked(geometry.value_dim())}, label);
  for (const auto &[region, label] : {std::pair{R::A, "gated delta A"},
                                     std::pair{R::B, "gated delta B"},
                                     std::pair{R::LogDecay, "gated delta log decay"},
                                     std::pair{R::Beta, "gated delta beta"}})
    add(region, {r, to_int64_checked(geometry.value_heads())}, label);
  for (const auto &[region, label] : {std::pair{R::Core, "gated delta core"},
                                     std::pair{R::NormalizedCore, "gated delta normalized core"},
                                     std::pair{R::GatedOutput, "gated delta gated output"}})
    add(region, {r, to_int64_checked(geometry.value_heads()),
                 to_int64_checked(geometry.value_dim())}, label);
  TensorArenaLayout layout;
  append_arena_layout(memory, layout);
  bytes_ = layout.bytes();
}

std::size_t TransformerGatedDeltaWorkspacePlan::tensor_requirement_count()
    const noexcept {
  return entries_.size();
}

const CompiledProgramTensorRequirement &
TransformerGatedDeltaWorkspacePlan::tensor_requirement(
    std::size_t index) const {
  return entries_.at(index);
}

TransformerGatedDeltaWorkspace
TransformerGatedDeltaWorkspacePlan::allocate() const {
  if (memory_ != TensorMemoryKind::HostPageable)
    throw std::invalid_argument("device gated delta workspace needs selected storage");
  return bind(TensorStorage::make_host(
      Place::local_cpu(), memory_, bytes_));
}

// The same declaration order and alignment drive the planning cursor and
// every binding. Tensor aliases retain their caller's existing arena lease.
TransformerGatedDeltaWorkspace TransformerGatedDeltaWorkspacePlan::bind(
    std::shared_ptr<TensorStorage> storage) const {
  if (!storage || storage->memory_kind() != memory_ || storage->capacity_bytes() < bytes_)
    throw std::invalid_argument("gated delta workspace storage is too small or has a different memory kind");
  return bind(TensorHandle(TensorDesc::u32({to_int64_checked(bytes_ / sizeof(std::uint32_t))}),
                           std::move(storage), 0, bytes_));
}

TransformerGatedDeltaWorkspace TransformerGatedDeltaWorkspacePlan::bind(
    const TensorHandle &backing) const {
  if (!backing.is_valid() || backing.memory_kind() != memory_ ||
      backing.desc().byte_size < bytes_)
    throw std::invalid_argument("gated delta workspace subrange is too small or has a different memory kind");
  TransformerGatedDeltaWorkspace result;
  TensorArenaLayout layout;
  for (std::size_t index = 0; index < entries_.size(); ++index) {
    const auto &entry = entries_[index];
    const auto relative = layout.append(entry.allocation, entry.alignment_bytes);
    const auto offset = checked_add(backing.offset_bytes(), relative);
    if (entry.alignment_bytes && offset % entry.alignment_bytes)
      throw std::invalid_argument("gated delta workspace subrange is not aligned");
    result.bindings_[static_cast<std::size_t>(regions_[index])].emplace(ModelExecutionTensorBinding::output(
        TensorHandle(entry.allocation, backing.storage(), offset,
                     entry.allocation.byte_size)));
  }
  return result;
}

const ModelExecutionTensorBinding &TransformerGatedDeltaWorkspace::binding(
    TransformerGatedDeltaRegion region) const {
  return bindings_.at(static_cast<std::size_t>(region)).value();
}

} // namespace vulformer
