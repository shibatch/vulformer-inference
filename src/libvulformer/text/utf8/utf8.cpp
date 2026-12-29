#include "text/utf8/utf8.hpp"

#include <algorithm>

namespace vulformer::text::utf8 {

// Keep protocol-specific UTF16 accounting on the same scalar representation
// as UTF8 decoding, without another decoder or text-normalization policy.
std::array<char16_t, 2> encode_utf16_scalar(std::uint32_t value) noexcept {
  if (value <= 0xffff) return {static_cast<char16_t>(value), 0};
  const auto rest = value - 0x10000;
  return {static_cast<char16_t>(0xd800 + (rest >> 10)),
          static_cast<char16_t>(0xdc00 + (rest & 1023))};
}

// Keep UTF16 pair interpretation with the scalar codec. Callers choose
// whether an incomplete/invalid unit is rejected, retained or replaced.
DecodeResult decode_utf16_scalar(std::u16string_view input) noexcept {
  if (input.empty()) return {DecodeStatus::Incomplete, {}};
  const std::uint32_t first = input[0];
  if (first < 0xd800 || first > 0xdfff)
    return {DecodeStatus::Scalar, {first, 1}};
  if (first >= 0xdc00) return {DecodeStatus::Invalid, {}};
  if (input.size() == 1) return {DecodeStatus::Incomplete, {}};
  const std::uint32_t second = input[1];
  if (second < 0xdc00 || second > 0xdfff) return {DecodeStatus::Invalid, {}};
  return {DecodeStatus::Scalar,
      {0x10000 + ((first - 0xd800) << 10) + second - 0xdc00, 2}};
}

namespace {
using RangeBytes = std::array<unsigned char, 4>;

// Within a fixed UTF-8 width, scalar order equals byte lexicographic order.
// Split the interval at the first unequal byte. Interior branches have full
// continuation ranges; only its two edge branches need further splitting.
void visit_encoded_interval(const RangeBytes &first, const RangeBytes &last,
                            std::size_t width, std::size_t depth,
                            RangeBytes &lower, RangeBytes &upper,
                            void *context, ScalarRangeVisitor visitor) {
  bool full_suffix = true;
  for (auto i = depth + 1; i < width; ++i)
    full_suffix = full_suffix && first[i] == 0x80 && last[i] == 0xbf;
  if (depth + 1 == width || full_suffix) {
    for (auto i = depth; i < width; ++i) {
      lower[i] = first[i];
      upper[i] = last[i];
    }
    visitor(context, EncodedScalarRange{lower, upper, width});
    return;
  }
  lower[depth] = upper[depth] = first[depth];
  if (first[depth] == last[depth]) {
    visit_encoded_interval(first, last, width, depth + 1, lower, upper,
                           context, visitor);
    return;
  }
  auto left_end = first;
  for (auto i = depth + 1; i < width; ++i) left_end[i] = 0xbf;
  visit_encoded_interval(first, left_end, width, depth + 1, lower, upper,
                         context, visitor);
  if (static_cast<unsigned>(first[depth]) + 1 < last[depth]) {
    lower[depth] = first[depth] + 1;
    upper[depth] = last[depth] - 1;
    for (auto i = depth + 1; i < width; ++i) {
      lower[i] = 0x80;
      upper[i] = 0xbf;
    }
    visitor(context, EncodedScalarRange{lower, upper, width});
  }
  lower[depth] = upper[depth] = last[depth];
  auto right_begin = last;
  for (auto i = depth + 1; i < width; ++i) right_begin[i] = 0x80;
  visit_encoded_interval(right_begin, last, width, depth + 1, lower, upper,
                         context, visitor);
}
} // namespace

bool visit_scalar_range(std::uint32_t first, std::uint32_t last,
                        void *context, ScalarRangeVisitor visitor) {
  if (first > last || last > 0x10ffff || !visitor) return false;
  // Width boundaries plus the surrogate hole make each interval a monotone
  // encoding range. Encoding itself remains owned by encode_scalar below.
  constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 5> spans{{
      {0, 0x7f}, {0x80, 0x7ff}, {0x800, 0xd7ff},
      {0xe000, 0xffff}, {0x10000, 0x10ffff}}};
  for (const auto &[begin, end] : spans) {
    const auto low = first > begin ? first : begin;
    const auto high = last < end ? last : end;
    if (low > high) continue;
    const auto a = encode_scalar(low), b = encode_scalar(high);
    RangeBytes first_bytes{}, last_bytes{}, lower{}, upper{};
    for (std::size_t i = 0; i < a.size; ++i) {
      first_bytes[i] = static_cast<unsigned char>(a.bytes[i]);
      last_bytes[i] = static_cast<unsigned char>(b.bytes[i]);
    }
    visit_encoded_interval(first_bytes, last_bytes, a.size, 0, lower, upper,
                           context, visitor);
  }
  return true;
}
namespace {

constexpr char kReplacementCharacter[] = "\xef\xbf\xbd";

bool continuation(unsigned char byte) noexcept {
  return (byte & 0xc0U) == 0x80U;
}

void emit_replacement(void *context, EmissionSink sink) {
  sink(context, Emission{});
}

} // namespace

std::size_t structural_sequence_width(unsigned char first) noexcept {
  if (first < 0x80U)
    return 1;
  if ((first & 0xe0U) == 0xc0U)
    return 2;
  if ((first & 0xf0U) == 0xe0U)
    return 3;
  if ((first & 0xf8U) == 0xf0U)
    return 4;
  return 0;
}

std::size_t strict_sequence_width(unsigned char first) noexcept {
  if (first <= 0x7fU)
    return 1;
  if (first >= 0xc2U && first <= 0xdfU)
    return 2;
  if (first >= 0xe0U && first <= 0xefU)
    return 3;
  if (first >= 0xf0U && first <= 0xf4U)
    return 4;
  return 0;
}

DecodeResult decode_scalar(std::string_view bytes) noexcept {
  if (bytes.empty())
    return {DecodeStatus::Incomplete, {}};
  const auto first = static_cast<unsigned char>(bytes.front());
  const auto width = strict_sequence_width(first);
  if (width == 0)
    return {DecodeStatus::Invalid, {}};
  const auto available = std::min(bytes.size(), width);
  for (std::size_t offset = 1; offset < available; ++offset)
    if (!continuation(static_cast<unsigned char>(bytes[offset])))
      return {DecodeStatus::Invalid, {}};
  if (available < width)
    return {DecodeStatus::Incomplete, {}};

  std::uint32_t value = 0;
  if (width == 1) {
    value = first;
  } else if (width == 2) {
    value = first & 0x1fU;
  } else if (width == 3) {
    value = first & 0x0fU;
  } else {
    value = first & 0x07U;
  }
  for (std::size_t offset = 1; offset < width; ++offset) {
    const auto byte = static_cast<unsigned char>(bytes[offset]);
    if (!continuation(byte))
      return {DecodeStatus::Invalid, {}};
    value = (value << 6U) | (byte & 0x3fU);
  }

  const bool overlong = (width == 2 && value < 0x80U) ||
                        (width == 3 && value < 0x800U) ||
                        (width == 4 && value < 0x10000U);
  if (overlong || value > 0x10ffffU || (value >= 0xd800U && value <= 0xdfffU))
    return {DecodeStatus::Invalid, {}};
  return {DecodeStatus::Scalar, {value, width}};
}

bool validate(std::string_view bytes) noexcept {
  for (std::size_t offset = 0; offset < bytes.size();) {
    const auto decoded = decode_scalar(bytes.substr(offset));
    if (decoded.status != DecodeStatus::Scalar)
      return false;
    offset += decoded.scalar.width;
  }
  return true;
}

TraversalResult visit_scalars(std::string_view bytes, void *context,
                              ScalarVisitor visitor) {
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    const auto decoded = decode_scalar(bytes.substr(offset));
    if (decoded.status != DecodeStatus::Scalar)
      return {false, offset};
    visitor(context, decoded.scalar);
    offset += decoded.scalar.width;
  }
  return {true, offset};
}

EncodedScalar encode_scalar(std::uint32_t value) noexcept {
  EncodedScalar result;
  if (value > 0x10ffffU || (value >= 0xd800U && value <= 0xdfffU))
    return result;
  if (value <= 0x7fU) {
    result.bytes[0] = static_cast<char>(value);
    result.size = 1;
  } else if (value <= 0x7ffU) {
    result.bytes[0] = static_cast<char>(0xc0U | (value >> 6U));
    result.bytes[1] = static_cast<char>(0x80U | (value & 0x3fU));
    result.size = 2;
  } else if (value <= 0xffffU) {
    result.bytes[0] = static_cast<char>(0xe0U | (value >> 12U));
    result.bytes[1] = static_cast<char>(0x80U | ((value >> 6U) & 0x3fU));
    result.bytes[2] = static_cast<char>(0x80U | (value & 0x3fU));
    result.size = 3;
  } else {
    result.bytes[0] = static_cast<char>(0xf0U | (value >> 18U));
    result.bytes[1] = static_cast<char>(0x80U | ((value >> 12U) & 0x3fU));
    result.bytes[2] = static_cast<char>(0x80U | ((value >> 6U) & 0x3fU));
    result.bytes[3] = static_cast<char>(0x80U | (value & 0x3fU));
    result.size = 4;
  }
  return result;
}

bool append_scalar(std::string &output, std::uint32_t value) {
  const auto encoded = encode_scalar(value);
  if (encoded.size == 0)
    return false;
  output.append(encoded.bytes.data(), encoded.size);
  return true;
}

bool is_scalar_boundary(std::string_view bytes, std::size_t offset) noexcept {
  if (offset > bytes.size())
    return false;
  return offset == 0 || offset == bytes.size() ||
         !continuation(static_cast<unsigned char>(bytes[offset]));
}

std::string_view replacement_character() noexcept {
  return {kReplacementCharacter, sizeof(kReplacementCharacter) - 1};
}

void append_replacement(std::string &output) {
  output.append(kReplacementCharacter, sizeof(kReplacementCharacter) - 1);
}

void append_lossy_complete(std::string_view bytes, std::string &output) {
  for (std::size_t offset = 0; offset < bytes.size();) {
    const auto width =
        strict_sequence_width(static_cast<unsigned char>(bytes[offset]));
    if (width == 1) {
      output.push_back(bytes[offset++]);
      continue;
    }
    if (width == 0) {
      append_replacement(output);
      ++offset;
      continue;
    }
    if (width > bytes.size() - offset) {
      const bool valid_prefix = std::all_of(
          bytes.begin() + static_cast<std::ptrdiff_t>(offset + 1), bytes.end(),
          [](unsigned char byte) { return continuation(byte); });
      append_replacement(output);
      if (valid_prefix)
        break;
      ++offset;
      continue;
    }
    const auto decoded = decode_scalar(bytes.substr(offset, width));
    if (decoded.status != DecodeStatus::Scalar) {
      append_replacement(output);
      ++offset;
      continue;
    }
    output.append(bytes.data() + offset, width);
    offset += width;
  }
}

std::size_t stable_prefix_size(std::string_view bytes) noexcept {
  for (std::size_t offset = 0; offset < bytes.size();) {
    const auto width =
        strict_sequence_width(static_cast<unsigned char>(bytes[offset]));
    if (width <= 1) {
      ++offset;
      continue;
    }
    // A malformed lead may precede a different incomplete scalar. Continue
    // scanning after that lead; publishing the entire suffix would expose a
    // replacement that retracts when the later scalar receives its next byte.
    if (width > bytes.size() - offset &&
        decode_scalar(bytes.substr(offset)).status == DecodeStatus::Incomplete)
      return offset;
    if (decode_scalar(bytes.substr(offset, width)).status !=
        DecodeStatus::Scalar) {
      ++offset;
      continue;
    }
    offset += width;
  }
  return bytes.size();
}

void append_stable_prefix(std::string_view bytes, std::string &output) {
  append_lossy_complete(bytes.substr(0, stable_prefix_size(bytes)), output);
}

void IncrementalDecoder::append(std::string_view bytes, void *context,
                                EmissionSink sink) {
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    const auto byte = static_cast<unsigned char>(bytes[offset]);
    if (pending_size_ == 0) {
      if (byte <= 0x7fU) {
        sink(context,
             {EmissionKind::Scalar, {byte, 1}, bytes.substr(offset, 1)});
        ++offset;
        continue;
      }
      expected_size_ = structural_sequence_width(byte);
      if (expected_size_ == 0) {
        emit_replacement(context, sink);
        ++offset;
        continue;
      }
      pending_[0] = bytes[offset++];
      pending_size_ = 1;
      continue;
    }

    if (!continuation(byte)) {
      emit_replacement(context, sink);
      reset();
      continue;
    }
    pending_[pending_size_++] = bytes[offset++];
    if (pending_size_ != expected_size_)
      continue;

    const std::string_view candidate(pending_.data(), pending_size_);
    const auto decoded = decode_scalar(candidate);
    if (decoded.status == DecodeStatus::Scalar)
      sink(context, {EmissionKind::Scalar, decoded.scalar, candidate});
    else
      emit_replacement(context, sink);
    reset();
  }
}

void IncrementalDecoder::finish(void *context, EmissionSink sink) {
  if (pending_size_ != 0)
    emit_replacement(context, sink);
  reset();
}

void IncrementalDecoder::reset() noexcept {
  pending_size_ = 0;
  expected_size_ = 0;
}

} // namespace vulformer::text::utf8
