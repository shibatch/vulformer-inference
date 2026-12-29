#include "transformer_mla_cpu_workspace.hpp"

#include <algorithm>
#include <stdexcept>

namespace vulformer {

TransformerMlaCpuWorkspacePlan::TransformerMlaCpuWorkspacePlan(
    std::size_t rows, const TransformerMlaAttentionGeometry &geometry,
    bool retain_absorbed_query)
    : rows_(rows) {
  const auto r = checked::try_narrow<std::int64_t>(rows);
  if (!rows || !r)
    throw std::invalid_argument("invalid CPU MLA workspace rows");
  const auto add = [&](TransformerMlaCpuRegion region, std::size_t width,
                       const char *label) {
    const auto w = checked::try_narrow<std::int64_t>(width);
    if (!width || !w)
      throw std::invalid_argument("invalid CPU MLA workspace width");
    entries_.push_back(
        {region,
         {TensorDesc::f32({r.value(), w.value()}),
          TensorMemoryKind::HostPageable, alignof(float), label}});
  };
  using R = TransformerMlaCpuRegion;
  const auto &p = geometry.projection();
  add(R::RawQuery, geometry.raw_query_width(), "MLA raw query");
  add(R::RawKv, geometry.raw_key_width(), "MLA raw KV");
  if (geometry.query_low_rank_width())
    add(R::QueryIngress, geometry.query_low_rank_width(), "MLA query ingress");
  add(R::RotaryQuery, geometry.rotary_query_width(), "MLA rotary query");
  if (retain_absorbed_query)
    add(R::LatentQuery, geometry.latent_query_width(), "MLA absorbed query");
  add(R::HeadInput, std::max(p.nonrotary_width, p.latent_width),
      "MLA head input");
  add(R::HeadOutput, std::max(p.latent_width, p.value_width),
      "MLA head output");
  TensorArenaLayout layout;
  append_arena_layout(TensorMemoryKind::HostPageable, layout);
  bytes_ = layout.bytes();
}

std::size_t
TransformerMlaCpuWorkspacePlan::tensor_requirement_count() const noexcept {
  return entries_.size();
}

const CompiledProgramTensorRequirement &
TransformerMlaCpuWorkspacePlan::tensor_requirement(std::size_t index) const {
  return entries_.at(index).requirement;
}

// Declared descriptor ranges retain the arena storage after the allocation
// cursor is gone. No raw projection bank is duplicated per model layer.
TransformerMlaCpuWorkspace TransformerMlaCpuWorkspacePlan::allocate() const {
  TransformerMlaCpuWorkspace result;
  result.rows_ = rows_;
  TensorArena arena(TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, bytes_));
  for (const auto &entry : entries_)
    result.bindings_[static_cast<std::size_t>(entry.region)].emplace(
        ModelExecutionTensorBinding::output(arena.allocate(
            entry.requirement.allocation, entry.requirement.alignment_bytes,
            entry.requirement.label)));
  return result;
}

const ModelExecutionTensorBinding &
TransformerMlaCpuWorkspace::binding(TransformerMlaCpuRegion region) const {
  const auto &value = bindings_.at(static_cast<std::size_t>(region));
  if (!value)
    throw std::invalid_argument("CPU MLA workspace region is absent");
  return *value;
}

ModelExecutionTensorBinding
TransformerMlaCpuWorkspace::head_view(TransformerMlaCpuRegion region,
                                      std::size_t width) const {
  const auto &source = binding(region).tensor();
  if (!width || width > static_cast<std::size_t>(source.desc().shape[1]))
    throw std::invalid_argument("CPU MLA head view exceeds its bank");
  auto desc = TensorDesc::f32(
      {static_cast<std::int64_t>(rows_), static_cast<std::int64_t>(width)});
  const auto bytes = desc.byte_size;
  return ModelExecutionTensorBinding::output(TensorHandle(
      std::move(desc), source.storage(), source.offset_bytes(), bytes));
}

ModelExecutionTensorBinding
TransformerMlaCpuWorkspace::head_input(std::size_t width) const {
  return head_view(TransformerMlaCpuRegion::HeadInput, width);
}
ModelExecutionTensorBinding
TransformerMlaCpuWorkspace::head_output(std::size_t width) const {
  return head_view(TransformerMlaCpuRegion::HeadOutput, width);
}

} // namespace vulformer
