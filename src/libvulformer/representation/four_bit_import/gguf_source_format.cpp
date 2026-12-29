#include "representation/four_bit_import/gguf_source_format.hpp"

#include "format/gguf/gguf_document.hpp"
#include "representation/four_bit_import/gguf_iq1_source.hpp"
#include "representation/four_bit_import/gguf_iq2_source.hpp"
#include "representation/four_bit_import/gguf_iq3_source.hpp"
#include "representation/four_bit_import/gguf_q2_k_source.hpp"
#include "representation/four_bit_import/gguf_tq_source.hpp"
#include "representation/four_bit_import/gguf_extended_lowbit_source.hpp"

#include <stdexcept>

namespace vulformer::four_bit_import {

std::optional<GgufSourceFormat>
find_gguf_four_bit_source_format(std::uint32_t ggml_type) {
  DecodeSourceBlock decode = nullptr;
  std::string_view name;
  switch (ggml_type) {
  case 18:
    name = "IQ3_XXS";
    decode = decode_gguf_iq3_xxs_block;
    break;
  case 21:
    name = "IQ3_S";
    decode = decode_gguf_iq3_s_block;
    break;
  case 16:
    name = "IQ2_XXS";
    decode = decode_gguf_iq2_xxs_block;
    break;
  case 17:
    name = "IQ2_XS";
    decode = decode_gguf_iq2_xs_block;
    break;
  case 22:
    name = "IQ2_S";
    decode = decode_gguf_iq2_s_block;
    break;
  case 19:
    name = "IQ1_S";
    decode = decode_gguf_iq1_s_block;
    break;
  case 29:
    name = "IQ1_M";
    decode = decode_gguf_iq1_m_block;
    break;
  case 10:
    name = "Q2_K";
    decode = decode_gguf_q2_k_block;
    break;
  case 34:
    name = "TQ1_0";
    decode = decode_gguf_tq1_0_block;
    break;
  case 35:
    name = "TQ2_0";
    decode = decode_gguf_tq2_0_block;
    break;
  case 40:
    name = "NVFP4";
    decode = decode_gguf_nvfp4_block;
    break;
  case 41:
    name = "Q1_0";
    decode = decode_gguf_q1_0_block;
    break;
  case 42:
    name = "Q2_0";
    decode = decode_gguf_q2_0_block;
    break;
  default:
    return std::nullopt;
  }
  const auto geometry = gguf::Document::tensor_type_geometry(ggml_type);
  if (!geometry)
    throw std::logic_error("registered GGUF source format lacks geometry");
  return GgufSourceFormat{ggml_type,
                          name,
                          geometry->physical_format,
                          geometry->block_values,
                          geometry->block_bytes,
                          decode};
}

SourceMatrixView
make_gguf_four_bit_source_matrix_view(GgufSourceFormat format,
                                      std::span<const std::uint8_t> encoded,
                                      std::size_t rows, std::size_t logical_k) {
  const auto canonical = find_gguf_four_bit_source_format(format.ggml_type);
  if (!canonical || format.name != canonical->name ||
      format.physical_format != canonical->physical_format ||
      format.block_values != canonical->block_values ||
      format.block_bytes != canonical->block_bytes ||
      format.decode_block != canonical->decode_block)
    throw std::invalid_argument("GGUF four-bit source format is not canonical");
  return {encoded,
          canonical->physical_format,
          rows,
          logical_k,
          canonical->block_values,
          canonical->block_bytes,
          canonical->decode_block};
}

} // namespace vulformer::four_bit_import
