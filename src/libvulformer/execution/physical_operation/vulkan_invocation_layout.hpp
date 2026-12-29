#pragma once

#include <cstddef>
#include <cstdint>

namespace vulformer {
// Two shader-facing address words. The selected operation ABI interprets them
// as a descriptor index/element offset or as BDA low/high words. This value is
// not a semantic grant: the operation owner validates and pins current storage.
class VulkanBufferInvocationAddress final {
public:
  constexpr VulkanBufferInvocationAddress(std::uint32_t first_word,
                                          std::uint32_t second_word) noexcept
      : first_word_(first_word), second_word_(second_word) {}
  constexpr std::uint32_t first_word() const noexcept { return first_word_; }
  constexpr std::uint32_t second_word() const noexcept { return second_word_; }
  constexpr bool
  operator==(const VulkanBufferInvocationAddress &) const noexcept = default;

private:
  std::uint32_t first_word_;
  std::uint32_t second_word_;
};

// Fixed current-invocation frame ABI shared by native publication and cold
// resource layout. These counts own no operands or submission authority.
struct VulkanInvocationFrameLayout {
  static constexpr std::size_t operand_words = 2;
  static constexpr std::size_t operand_bytes =
      operand_words * sizeof(std::uint32_t);
  static constexpr std::size_t normalization_operands = 3;
  static constexpr std::size_t compiled_rope_operands = 8;
  static constexpr std::size_t unary_operands = 2;
  static constexpr std::size_t binary_operands = 3;
  static constexpr std::size_t gemm_operands = 4;
  static constexpr std::size_t quantized_projection_operands = 8;
  static constexpr std::size_t routed_select_operands = 8;
  static constexpr std::size_t grouped_projection_operands = 8;
  static constexpr std::size_t routed_float32_operands = 13;
  static constexpr std::size_t embedding_operands = 3;
  static constexpr std::size_t normalization_bytes =
      (normalization_operands + 1) * operand_bytes;
  static constexpr std::size_t compiled_rope_bytes =
      compiled_rope_operands * operand_bytes;
  static constexpr std::size_t unary_bytes = (unary_operands + 1) * operand_bytes;
  static constexpr std::size_t binary_bytes = binary_operands * operand_bytes;
  static constexpr std::size_t gemm_bytes = gemm_operands * operand_bytes;
  static constexpr std::size_t quantized_projection_bytes =
      quantized_projection_operands * operand_bytes;
  static constexpr std::size_t routed_select_bytes =
      (routed_select_operands + 2) * operand_bytes;
  static constexpr std::size_t grouped_projection_bytes =
      grouped_projection_operands * operand_bytes;
  static constexpr std::size_t routed_float32_bytes =
      (routed_float32_operands + 2) * operand_bytes;
  static constexpr std::size_t embedding_bytes =
      (embedding_operands + 1) * operand_bytes;
};
static_assert(sizeof(VulkanBufferInvocationAddress) ==
              VulkanInvocationFrameLayout::operand_bytes);
} // namespace vulformer
