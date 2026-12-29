#pragma once

#include "compiled_program_completion.hpp"
#include "tensor_arena.hpp"
#include <cstddef>

namespace vulformer {

// One selected allocation declaration. Its physical owner supplies the exact
// descriptor and alignment consumed by both planning and acquisition.
struct CompiledProgramTensorRequirement {
  TensorDesc allocation;
  TensorMemoryKind memory = TensorMemoryKind::HostPageable;
  std::size_t alignment_bytes = 0;
  const char *label = "";
};

// Borrows a program owner's resolved tensor inventory. Queries neither allocate
// storage nor choose a provider; the owner must outlive every query. Command
// and completion-resource inventories remain with their physical owners.
class CompiledProgramResourceRequirements {
public:
  virtual std::size_t tensor_requirement_count() const noexcept = 0;
  virtual const CompiledProgramTensorRequirement &
  tensor_requirement(std::size_t index) const = 0;
  void append_arena_layout(TensorMemoryKind memory,
                           TensorArenaLayout &layout) const;
  // Sums declared payloads; arena alignment and driver allocation are separate.
  std::size_t tensor_payload_bytes(TensorMemoryKind memory) const;

protected:
  ~CompiledProgramResourceRequirements() = default;
};

} // namespace vulformer
