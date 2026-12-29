#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace vulformer::text::utf8 {

enum class DecodeStatus { Scalar, Invalid, Incomplete };

struct DecodedScalar {
  std::uint32_t value = 0;
  std::size_t width = 0;
};

struct DecodeResult {
  DecodeStatus status = DecodeStatus::Invalid;
  DecodedScalar scalar{};
};

struct EncodedScalar {
  std::array<char, 4> bytes{};
  std::size_t size = 0;

  [[nodiscard]] std::string_view view() const noexcept {
    return {bytes.data(), size};
  }
};

struct TraversalResult {
  bool valid = false;
  std::size_t consumed = 0;
};

using ScalarVisitor = void (*)(void *, DecodedScalar);

// This structural width intentionally classifies C0/C1 and F5-F7 as
// multi-byte leads. Tokenizer segmentation and incremental malformed-input
// consumption use that historical boundary without treating it as validity.
[[nodiscard]] std::size_t
structural_sequence_width(unsigned char first) noexcept;

[[nodiscard]] std::size_t strict_sequence_width(unsigned char first) noexcept;

[[nodiscard]] DecodeResult decode_scalar(std::string_view bytes) noexcept;
[[nodiscard]] bool validate(std::string_view bytes) noexcept;

[[nodiscard]] TraversalResult
visit_scalars(std::string_view bytes, void *context, ScalarVisitor visitor);

template <class Visitor>
[[nodiscard]] TraversalResult visit_scalars(std::string_view bytes,
                                            Visitor &&visitor) {
  using VisitorType = std::remove_reference_t<Visitor>;
  auto adapter = [](void *context, DecodedScalar scalar) {
    (*static_cast<VisitorType *>(context))(scalar);
  };
  return visit_scalars(bytes, &visitor, adapter);
}

[[nodiscard]] EncodedScalar encode_scalar(std::uint32_t value) noexcept;
// Encode a validated Unicode scalar as one BMP unit (second=0) or a surrogate
// pair. Validation remains with the scalar decoder/caller, not this conversion.
[[nodiscard]] std::array<char16_t, 2>
encode_utf16_scalar(std::uint32_t value) noexcept;
// Decode one UTF16 scalar; scalar.width counts code units for this operation.
// Empty/high-only input is Incomplete; a lone low or bad pair is Invalid.
// Neither status consumes input or replaces an unpaired code unit.
[[nodiscard]] DecodeResult decode_utf16_scalar(std::u16string_view input) noexcept;
bool append_scalar(std::string &output, std::uint32_t value);

// An immutable Cartesian product of inclusive byte ranges describing complete
// UTF-8 scalars of one width. Unused array elements are zero. A visitor may
// copy this value; it never borrows mutable traversal state.
struct EncodedScalarRange {
  const std::array<unsigned char, 4> lower, upper;
  const std::size_t size;
};
using ScalarRangeVisitor = void (*)(void *, const EncodedScalarRange &);

// Visit exactly the valid scalars in [lower, upper], in increasing scalar
// order, as disjoint byte-range products. Surrogates contribute no values.
// Invalid bounds return false without calling the visitor. Fixed recursion
// depth <=4; no allocation, regex syntax, decoder or tokenizer policy.
[[nodiscard]] bool visit_scalar_range(std::uint32_t lower, std::uint32_t upper,
                                     void *context, ScalarRangeVisitor visitor);
// The input must already be valid UTF-8 when this operation is used to
// identify scalar boundaries. Out-of-range offsets are rejected independently.
[[nodiscard]] bool is_scalar_boundary(std::string_view bytes,
                                      std::size_t offset) noexcept;

[[nodiscard]] std::string_view replacement_character() noexcept;
void append_replacement(std::string &output);
void append_lossy_complete(std::string_view bytes, std::string &output);

// Returns the longest prefix whose only omitted suffix is one structurally
// valid but incomplete scalar. Malformed complete bytes remain in the prefix.
[[nodiscard]] std::size_t stable_prefix_size(std::string_view bytes) noexcept;
void append_stable_prefix(std::string_view bytes, std::string &output);

enum class EmissionKind { Scalar, Replacement };

struct Emission {
  EmissionKind kind = EmissionKind::Replacement;
  DecodedScalar scalar{};
  std::string_view bytes;
};

using EmissionSink = void (*)(void *, const Emission &);

class IncrementalDecoder {
public:
  void append(std::string_view bytes, void *context, EmissionSink sink);
  void finish(void *context, EmissionSink sink);
  void reset() noexcept;

  [[nodiscard]] std::size_t pending_size() const noexcept {
    return pending_size_;
  }
  [[nodiscard]] std::string_view pending_bytes() const noexcept {
    return {pending_.data(), pending_size_};
  }

private:
  std::array<char, 4> pending_{};
  std::size_t pending_size_ = 0;
  std::size_t expected_size_ = 0;
};

} // namespace vulformer::text::utf8
