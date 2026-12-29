#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <span>
#include <string>
#include <string_view>
#include <nlohmann/json_fwd.hpp>

namespace vulformer::json {

enum class ReadFailure { Malformed, DuplicateKey, ByteLimit, NestingLimit, EntryLimit };

// A parser failure describes JSON mechanics only. Callers retain format,
// parameter-schema and public-status policy.
class ReadError final : public std::invalid_argument {
public:
  ReadError(ReadFailure failure, const char *reason)
      : std::invalid_argument(reason), failure_(failure) {}
  ReadFailure failure() const noexcept { return failure_; }
private:
  ReadFailure failure_;
};

// Immutable caller-owned bounds. Nesting counts open arrays/objects (root=1);
// entries count every object member and array element across the document.
// Defaults preserve the existing unbounded format-reader behavior.
class ReadLimits final {
public:
  explicit ReadLimits(
      std::size_t bytes = std::numeric_limits<std::size_t>::max(),
      std::size_t nesting = std::numeric_limits<std::size_t>::max(),
      std::size_t entries = std::numeric_limits<std::size_t>::max()) noexcept
      : bytes_(bytes), nesting_(nesting), entries_(entries) {}
  std::size_t bytes() const noexcept { return bytes_; }
  std::size_t nesting() const noexcept { return nesting_; }
  std::size_t entries() const noexcept { return entries_; }
private:
  std::size_t bytes_, nesting_, entries_;
};

// Parse one complete JSON value. Duplicate policy and resource bounds are
// independent; top-level object/schema requirements remain caller policy.
// Bounds are checked during parsing, before publishing a completed document.
nlohmann::json read(std::string_view input, bool reject_duplicate_keys,
                    const ReadLimits &limits = ReadLimits{});
// The same strict reader/bounds with insertion-ordered objects for consumers
// whose protocol observes member order, notably template-visible CHAT data.
nlohmann::ordered_json read_ordered(std::string_view input, bool reject_duplicate_keys,
                                    const ReadLimits &limits = ReadLimits{});

enum class StringEscaping { Standard, EscapeLessThan };
// Serialize JSON values, optionally shielding markup openers inside strings.
// Decoded values and ordinary JSON syntax are unchanged by that transport rule.
std::string write(const nlohmann::json &value,
                  StringEscaping escaping = StringEscaping::Standard);

// Incremental frame location over one growing borrowed input. It owns only
// lexical position/quote/depth state; advance() never allocates or validates a
// document. Complete syntax, duplicate and value checks remain with read().
class ObjectPrefixFrame final {
public:
  explicit ObjectPrefixFrame(const ReadLimits &limits) noexcept : limits_(limits) {}
  void advance(std::string_view input);
  void reset() noexcept;
  bool complete() const noexcept { return complete_; }
  std::size_t consumed() const noexcept { return position_; }
private:
  const ReadLimits limits_;
  std::size_t position_ = 0, depth_ = 0;
  bool started_ = false, quoted_ = false, escaped_ = false, complete_ = false;
};

// Read one object from a larger wire message. consumed includes leading JSON
// whitespace and the closing brace, but no following protocol bytes. The
// ordinary reader owns syntax, UTF8, duplicate and entry validation. On failure
// consumed remains zero; byte/nesting limits apply to this prefix only.
nlohmann::json read_object_prefix(
    std::string_view input, std::size_t &consumed, bool reject_duplicate_keys,
    const ReadLimits &limits = ReadLimits{});

// Write the content of a JSON string without its surrounding quotes. Input
// must already be valid UTF8; callers retain scalar/chunk boundaries. The
// caller owns output storage (at most six bytes per input byte). No allocation
// or document parsing; insufficient output throws ReadError(ByteLimit).
std::size_t write_string_content(std::string_view input, std::span<char> output);

// Write one UTF16 code unit as a lowercase JSON \uXXXX escape. A fixed span
// carries its complete capacity; no allocation or decoding. This writes JSON
// text and does not broaden the reader's Unicode-scalar value contract.
void write_utf16_escape(char16_t unit, std::span<char, 6> output) noexcept;

// Write outbound JSON string content from UTF16 units. Whole scalars retain
// UTF8, while unpaired units retain their JSON escapes. This never constructs
// a native JSON value or broadens scalar-only reading. Capacity is at most six
// bytes per input unit; insufficient output throws ReadError(ByteLimit).
std::size_t write_utf16_string_content(std::u16string_view input, std::span<char> output);

// Convert a syntax-approved JSON number to finite binary64, or serialize that
// value into caller-owned storage using its shortest round-trip spelling.
// No allocation or document parsing. Conversion returns nullopt when no finite
// value is representable; serialization reports JSON/capacity errors. Callers
// retain protocol-specific zero policy and the final document failure boundary.
// Scientific requests shortest significand digits with an explicit exponent;
// callers such as a harness display policy can then place the decimal point.
std::optional<double> read_finite_number(std::string_view input) noexcept;
enum class NumberNotation { Shortest, Scientific };
std::size_t write_number(double value, std::span<char> output,
                         NumberNotation notation = NumberNotation::Shortest);

} // namespace vulformer::json
