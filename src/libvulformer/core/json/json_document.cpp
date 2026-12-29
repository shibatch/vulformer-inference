#include "core/json/json_document.hpp"
#include "text/utf8/utf8.hpp"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <set>
#include <string>
#include <vector>

namespace vulformer::json {

namespace {
// from_chars reports both overflow and rounding to zero as out_of_range.
// For an already approved decimal literal, compare its decimal magnitude to
// one to distinguish them. Saturating the explicit exponent at the input size
// is exact for this comparison: it then dominates every mantissa position.
bool number_magnitude_below_one(std::string_view input) {
  if (input.starts_with('-')) input.remove_prefix(1);
  const auto exponent_at = input.find_first_of("eE");
  const auto mantissa = input.substr(0, exponent_at);
  const auto point = mantissa.find('.');
  const auto integers = point == mantissa.npos ? mantissa.size() : point;
  std::size_t digit = 0, first = mantissa.size();
  for (const char c : mantissa) {
    if (c == '.') continue;
    if (c != '0' && first == mantissa.size()) first = digit;
    ++digit;
  }
  if (first == mantissa.size()) return true;
  const bool below = first >= integers;
  const auto distance = below ? first - integers + 1 : integers - first - 1;
  bool negative = false;
  std::size_t exponent = 0;
  if (exponent_at != input.npos) {
    auto text = input.substr(exponent_at + 1);
    negative = text.starts_with('-');
    if (negative || text.starts_with('+')) text.remove_prefix(1);
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), exponent);
    if (parsed.ec == std::errc::result_out_of_range || exponent > input.size())
      exponent = input.size();
  }
  return negative ? below || exponent > distance : below && exponent < distance;
}
} // namespace

// Numeric spelling conversion is shared JSON mechanics. The caller already
// approved the JSON grammar; this boundary checks complete finite conversion.
std::optional<double> read_finite_number(std::string_view input) noexcept {
  double value = 0;
  const auto converted = std::from_chars(input.data(), input.data() + input.size(), value);
  if (converted.ec == std::errc::result_out_of_range &&
      converted.ptr == input.data() + input.size() && number_magnitude_below_one(input))
    return input.starts_with('-') ? -0.0 : 0.0;
  if (converted.ec != std::errc{} || converted.ptr != input.data() + input.size() ||
      !std::isfinite(value))
    return std::nullopt;
  return value;
}

// Shortest conversion preserves the binary64 value without allocating a JSON
// document. Its output capacity is supplied by the representation owner.
std::size_t write_number(double value, std::span<char> output, NumberNotation notation) {
  if (!std::isfinite(value))
    throw ReadError(ReadFailure::Malformed, "JSON number must be finite");
  const auto converted = notation == NumberNotation::Scientific
      ? std::to_chars(output.data(), output.data() + output.size(), value,
                      std::chars_format::scientific)
      : std::to_chars(output.data(), output.data() + output.size(), value);
  if (converted.ec != std::errc{})
    throw ReadError(ReadFailure::ByteLimit, "JSON number output capacity exceeded");
  return static_cast<std::size_t>(converted.ptr - output.data());
}

std::string write(const nlohmann::json &value, StringEscaping escaping) {
  auto encoded = value.dump();
  if (escaping == StringEscaping::Standard)
    return encoded;
  // A less-than sign in serialized JSON occurs only in string data, including
  // object names. Escape it without reparsing or changing any numeric spelling.
  std::string result;
  for (const char byte : encoded) {
    if (byte == '<') result += "\\u003c";
    else result += byte;
  }
  return result;
}

// Emit JSON escape syntax for one unit, including a transport-preserved lone
// surrogate. This does not construct or admit a native Unicode-scalar value.
void write_utf16_escape(char16_t unit, std::span<char, 6> output) noexcept {
  constexpr char hex[] = "0123456789abcdef";
  output[0] = '\\';
  output[1] = 'u';
  for (unsigned digit = 0; digit < 4; ++digit)
    output[2 + digit] = hex[(unit >> ((3 - digit) * 4)) & 15];
}

// Escape already valid UTF8 into the caller's bounded prepared storage. JSON
// control-byte representation belongs here, independently of protocol framing.
std::size_t write_string_content(std::string_view input, std::span<char> output) {
  std::size_t written = 0;
  const auto emit = [&](std::string_view bytes) {
    if (bytes.size() > output.size() - written)
      throw ReadError(ReadFailure::ByteLimit, "JSON string output capacity exceeded");
    std::copy(bytes.begin(), bytes.end(), output.begin() + written);
    written += bytes.size();
  };
  for (const unsigned char c : input) {
    switch (c) {
    case '"': emit("\\\""); break;
    case '\\': emit("\\\\"); break;
    case '\b': emit("\\b"); break;
    case '\f': emit("\\f"); break;
    case '\n': emit("\\n"); break;
    case '\r': emit("\\r"); break;
    case '\t': emit("\\t"); break;
    default:
      if (c < 0x20) {
        char escaped[6];
        write_utf16_escape(static_cast<char16_t>(c), escaped);
        emit({escaped, sizeof(escaped)});
      } else {
        const char byte = static_cast<char>(c);
        emit({&byte, 1});
      }
    }
  }
  return written;
}

// The Unicode owner interprets pairs; this owner alone supplies JSON escaping
// and bounded output. Preserve a lone unit as syntax instead of inventing a
// replacement scalar or accepting it into native parsed values.
std::size_t write_utf16_string_content(std::u16string_view input, std::span<char> output) {
  std::size_t written = 0;
  while (!input.empty()) {
    const auto decoded = text::utf8::decode_utf16_scalar(input);
    if (decoded.status == text::utf8::DecodeStatus::Scalar) {
      const auto encoded = text::utf8::encode_scalar(decoded.scalar.value);
      written += write_string_content(encoded.view(), output.subspan(written));
      input.remove_prefix(decoded.scalar.width);
    } else {
      if (output.size() - written < 6)
        throw ReadError(ReadFailure::ByteLimit, "JSON string output capacity exceeded");
      write_utf16_escape(input.front(), std::span<char, 6>(output.subspan(written, 6)));
      written += 6;
      input.remove_prefix(1);
    }
  }
  return written;
}

void ObjectPrefixFrame::reset() noexcept {
  position_ = depth_ = 0;
  started_ = quoted_ = escaped_ = complete_ = false;
}

// Frame only newly available bytes. Quotes/escapes shield container-looking
// text, while limits apply to this object rather than trailing protocol bytes.
void ObjectPrefixFrame::advance(std::string_view input) {
  if (input.size() < position_)
    throw ReadError(ReadFailure::Malformed, "JSON object prefix was shortened");
  while (!complete_ && position_ < input.size()) {
    if (position_ == limits_.bytes())
      throw ReadError(ReadFailure::ByteLimit, "JSON prefix byte limit exceeded");
    const char c = input[position_++];
    if (!started_) {
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
      if (c != '{')
        throw ReadError(ReadFailure::Malformed, "JSON prefix must be an object");
      started_ = true;
    }
    if (quoted_) {
      if (escaped_) escaped_ = false;
      else if (c == '\\') escaped_ = true;
      else if (c == '"') quoted_ = false;
    } else if (c == '"') {
      quoted_ = true;
    } else if (c == '{' || c == '[') {
      if (depth_ == limits_.nesting())
        throw ReadError(ReadFailure::NestingLimit, "JSON prefix nesting limit exceeded");
      ++depth_;
    } else if (c == '}' || c == ']') {
      if (!depth_)
        throw ReadError(ReadFailure::Malformed, "JSON prefix container is unmatched");
      complete_ = !--depth_;
    }
  }
}

nlohmann::json read_object_prefix(std::string_view input, std::size_t &consumed,
                                 bool reject_duplicate_keys,
                                 const ReadLimits &limits) {
  consumed = 0;
  ObjectPrefixFrame frame(limits);
  frame.advance(input);
  if (!frame.complete())
    throw ReadError(ReadFailure::Malformed, "JSON object prefix is incomplete");
  auto value = read(input.substr(0, frame.consumed()), reject_duplicate_keys, limits);
  consumed = frame.consumed();
  return value;
}

namespace {
template<class Value>
Value read_value(std::string_view input, bool reject_duplicate_keys,
                 const ReadLimits &limits) {
  if (input.size() > limits.bytes())
    throw ReadError(ReadFailure::ByteLimit, "JSON byte limit exceeded");
  // Local parser frames retain only container kind and decoded object keys.
  // Array children count as entries at their start; object members count at
  // their key, so a nested container is never counted twice.
  std::vector<bool> array_frames;
  std::vector<std::set<std::string>> object_keys;
  std::size_t entries = 0;
  using Event = typename Value::parse_event_t;
  auto callback = [&](int depth, Event event, Value &value) {
    if (depth < 0)
      throw ReadError(ReadFailure::NestingLimit, "JSON depth is invalid");
    const auto level = static_cast<std::size_t>(depth);
    const bool start = event == Event::object_start || event == Event::array_start;
    if (event == Event::key ||
        ((start || event == Event::value) && level &&
         level <= array_frames.size() && array_frames[level - 1])) {
      if (entries == limits.entries())
        throw ReadError(ReadFailure::EntryLimit, "JSON member/element limit exceeded");
      ++entries;
    }
    if (start) {
      if (level >= limits.nesting())
        throw ReadError(ReadFailure::NestingLimit, "JSON nesting limit exceeded");
      array_frames.resize(level + 1);
      array_frames[level] = event == Event::array_start;
      if (reject_duplicate_keys) {
        object_keys.resize(level + 1);
        object_keys[level].clear();
      }
    } else if (event == Event::key && reject_duplicate_keys) {
      if (!level || level > object_keys.size() ||
          !object_keys[level - 1].insert(value.template get<std::string>()).second)
        throw ReadError(ReadFailure::DuplicateKey, "duplicate JSON object key");
    } else if (event == Event::object_end || event == Event::array_end) {
      array_frames.resize(level);
      if (reject_duplicate_keys)
        object_keys.resize(level);
    }
    return true;
  };
  try {
    // Keep the established permissive format-read fast path when no bound or
    // duplicate check was requested. The underlying syntax/UTF-8 parser is
    // identical in both cases.
    if (!reject_duplicate_keys &&
        limits.nesting() == std::numeric_limits<std::size_t>::max() &&
        limits.entries() == std::numeric_limits<std::size_t>::max())
      return Value::parse(input);
    return Value::parse(input, callback, true, false);
  } catch (const nlohmann::json::exception &error) {
    throw ReadError(ReadFailure::Malformed, error.what());
  }
}

} // namespace

nlohmann::json read(std::string_view input, bool reject_duplicate_keys,
                    const ReadLimits &limits) {
  return read_value<nlohmann::json>(input, reject_duplicate_keys, limits);
}
nlohmann::ordered_json read_ordered(std::string_view input, bool reject_duplicate_keys,
                                    const ReadLimits &limits) {
  return read_value<nlohmann::ordered_json>(input, reject_duplicate_keys, limits);
}

} // namespace vulformer::json
