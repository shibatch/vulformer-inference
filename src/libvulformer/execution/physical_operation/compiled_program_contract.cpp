#include "compiled_program_contract.hpp"
#include "core/checked/checked.hpp"
#include <stdexcept>

namespace vulformer {

// Compose the owner's exact selected declarations using the canonical cursor.
void CompiledProgramResourceRequirements::append_arena_layout(
    TensorMemoryKind memory, TensorArenaLayout &layout) const {
  for (std::size_t i = 0; i < tensor_requirement_count(); ++i) {
    const auto &requirement = tensor_requirement(i);
    if (requirement.memory == memory)
      layout.append(requirement.allocation, requirement.alignment_bytes);
  }
}

std::size_t CompiledProgramResourceRequirements::tensor_payload_bytes(
    TensorMemoryKind memory) const {
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < tensor_requirement_count(); ++i) {
    const auto &requirement = tensor_requirement(i);
    if (requirement.memory != memory)
      continue;
    const auto next = checked::try_add(bytes, requirement.allocation.byte_size);
    if (!next)
      throw std::overflow_error("compiled program tensor payload overflows");
    bytes = next.value();
  }
  return bytes;
}

} // namespace vulformer
