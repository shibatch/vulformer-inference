#include "quantized_vulkan_input_layout.hpp"
#include "core/checked/checked.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace vulformer {
namespace {
constexpr std::size_t entries_per_block = 32;
constexpr std::size_t packed_entries_per_word = sizeof(std::uint32_t);
constexpr std::size_t digit_words_per_component =
    entries_per_block / packed_entries_per_word;
constexpr std::size_t scale_words_per_block = 1;
constexpr std::size_t int16_digit_components = 2;
constexpr std::size_t row_alignment_words = 4;
constexpr std::size_t maximum_int8_rows = 32;

QuantizedVulkanInputScratchLayout scratch_layout(std::size_t rows,
                                                 std::size_t k,
                                                 std::size_t words_per_block,
                                                 const char *format) {
  const auto extent = [&](checked::Result<std::size_t> value,
                          const char *reason) {
    if (!value)
      throw std::overflow_error(std::string(format) + reason);
    return value.value();
  };
  const auto blocks = extent(checked::try_ceil_div(k, entries_per_block),
                             " block count overflows");
  const auto words = extent(checked::try_multiply(blocks, words_per_block),
                            " row words overflow");
  const auto padded = extent(checked::try_align_up(words, row_alignment_words),
                             " row padding overflows");
  const auto total =
      extent(checked::try_multiply(rows, padded), " scratch extent overflows");
  return {blocks, padded,
          extent(checked::try_multiply(total, sizeof(std::uint32_t)),
                 " scratch byte extent overflows")};
}
} // namespace

QuantizedVulkanInputScratchLayout
quantized_vulkan_int8_input_scratch_layout(std::size_t rows, std::size_t k) {
  if (!rows || rows > maximum_int8_rows || !k)
    throw std::invalid_argument("Q8ACT1 scratch geometry is invalid");
  return scratch_layout(
      rows, k, scale_words_per_block + digit_words_per_component, "Q8ACT1");
}

QuantizedVulkanInputScratchLayout
quantized_vulkan_int16_input_scratch_layout(std::size_t rows, std::size_t k) {
  if (!rows || !k)
    throw std::invalid_argument("KVR1.3 scratch geometry is invalid");
  return scratch_layout(rows, k,
                        scale_words_per_block +
                            int16_digit_components * digit_words_per_component,
                        "KVR1.3");
}
} // namespace vulformer
