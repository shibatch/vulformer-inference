#include "cpu_ple_workspace.hpp"

#include "core/checked/checked.hpp"
#include "tensor_arena.hpp"

#include <stdexcept>

namespace vulformer {

// Preserve each primitive's selected-storage materialization boundaries. The
// retained conditioning spans the step; all remaining tail banks span one
// layer.
CpuPleWorkspacePlan::CpuPleWorkspacePlan(std::size_t rows, std::size_t layers,
                                         std::size_t hidden, std::size_t ple,
                                         ActivationStorageMode storage,
                                         bool final_store_only) {
  const auto r = checked::try_narrow<std::int64_t>(rows);
  const auto l = checked::try_narrow<std::int64_t>(layers);
  const auto h = checked::try_narrow<std::int64_t>(hidden);
  const auto p = checked::try_narrow<std::int64_t>(ple);
  const auto packed = checked::try_multiply(layers, ple);
  if (!rows || !layers || !hidden || !ple || !r || !l || !h || !p || !packed ||
      !checked::try_narrow<std::int64_t>(packed.value()))
    throw std::invalid_argument("invalid CPU PLE workspace shape");
  const auto dtype = activation_tensor_dtype(storage);
  const auto add = [&](CpuPleRegion region, std::vector<std::int64_t> shape,
                       const char *label, bool float32 = false) {
    auto desc =
        TensorDesc(float32 ? TensorDType::Float32 : dtype, std::move(shape));
    auto &elements = float32 ? float32_elements_ : elements_;
    const auto total = checked::try_add(elements, desc.element_count);
    if (!total)
      throw std::overflow_error("CPU PLE workspace elements overflow");
    elements = total.value();
    entries_.push_back({region,
                        {std::move(desc), TensorMemoryKind::HostPageable,
                         alignof(float), label}});
  };
  const std::vector<std::int64_t> conditioning{r.value(), l.value(), p.value()};
  const std::vector<std::int64_t> projection{
      r.value(), static_cast<std::int64_t>(packed.value())};
  const std::vector<std::int64_t> tail{r.value(), p.value()};
  const std::vector<std::int64_t> residual{r.value(), h.value()};
  if (final_store_only) {
    // Conditioning visits one row/layer at a time. No selected-storage token,
    // raw/scaled/normalized full-step mirrors are consumed by this policy.
    if (storage != ActivationStorageMode::Float32) {
      add(CpuPleRegion::UnroundedEmbeddingRow, {1, h.value()},
          "PLE unrounded embedding row", true);
      add(CpuPleRegion::UnroundedProjectionRow, {1, p.value()},
          "PLE unrounded projection row", true);
    }
  } else {
    add(CpuPleRegion::TokenEmbedding, conditioning, "PLE token rows");
    add(CpuPleRegion::ProjectionRaw, projection, "PLE raw projection");
    add(CpuPleRegion::ProjectionScaled, projection, "PLE scaled projection");
    add(CpuPleRegion::ProjectionNormalized, conditioning,
        "PLE normalized projection");
  }
  add(CpuPleRegion::Conditioning, conditioning, "PLE conditioning");
  add(CpuPleRegion::BeforeTail, residual, "PLE input residual");
  add(CpuPleRegion::Gate, tail, "PLE gate");
  add(CpuPleRegion::ActivatedGate, tail, "PLE activated gate");
  add(CpuPleRegion::GatedInput, tail, "PLE gated input");
  add(CpuPleRegion::Projected, residual, "PLE projected tail");
  add(CpuPleRegion::PostNorm, residual, "PLE normalized tail");
  add(CpuPleRegion::ResidualSum, residual, "PLE residual sum");
  TensorArenaLayout layout;
  append_arena_layout(TensorMemoryKind::HostPageable, layout);
  bytes_ = layout.bytes();
}

std::size_t CpuPleWorkspacePlan::tensor_requirement_count() const noexcept {
  return entries_.size();
}

const CompiledProgramTensorRequirement &
CpuPleWorkspacePlan::tensor_requirement(std::size_t index) const {
  return entries_.at(index).requirement;
}

// Bind exactly the declared ranges into one CPU arena. Bindings retain storage
// independently of the temporary allocation cursor and immutable plan.
CpuPleWorkspace CpuPleWorkspacePlan::allocate() const {
  CpuPleWorkspace result;
  TensorArena arena(TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, bytes_));
  for (const auto &entry : entries_) {
    const auto &requirement = entry.requirement;
    result.bindings_[static_cast<std::size_t>(entry.region)].emplace(
        ModelExecutionTensorBinding::output(
            arena.allocate(requirement.allocation, requirement.alignment_bytes,
                           requirement.label)));
  }
  return result;
}

const ModelExecutionTensorBinding &
CpuPleWorkspace::binding(CpuPleRegion region) const {
  const auto &result = bindings_.at(static_cast<std::size_t>(region));
  if (!result)
    throw std::invalid_argument("CPU PLE workspace region is absent");
  return *result;
}

} // namespace vulformer
