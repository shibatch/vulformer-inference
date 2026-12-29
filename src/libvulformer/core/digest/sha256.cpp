#include "core/digest/sha256.hpp"

#include <algorithm>
#include <iomanip>
#include <psha2.hpp>
#include <sstream>

namespace vulformer::digest {

void Sha256Sink::append(std::span<const std::uint8_t> input) noexcept {
  static_cast<PSHA2_256_Internal *>(state_)->append(input.data(), input.size());
}

Sha256Digest sha256_stream_erased(void *context,
                                  void (*feed)(void *, Sha256Sink &)) {
  PSHA2_256_Internal state;
  Sha256Sink sink(&state);
  feed(context, sink);
  Sha256Digest result;
  state.finalize_bytes(result.bytes.data());
  return result;
}

Sha256Digest sha256(std::span<const std::uint8_t> input) {
  constexpr std::size_t chunk_size = 64 * 1024 * 1024;
  return sha256_stream([input, chunk_size](Sha256Sink &sink) {
    for (std::size_t offset = 0; offset < input.size();) {
      const auto count = std::min(chunk_size, input.size() - offset);
      sink.append(input.subspan(offset, count));
      offset += count;
    }
  });
}

Sha256Digest sha256(std::string_view input) {
  return sha256(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t *>(input.data()), input.size()));
}

std::string lowercase_hex(const Sha256Digest &digest) {
  std::ostringstream result;
  for (const auto byte : digest.bytes)
    result << std::hex << std::setw(2) << std::setfill('0')
           << static_cast<unsigned>(byte);
  return result.str();
}

std::string prefixed_sha256(const Sha256Digest &digest) {
  return "sha256:" + lowercase_hex(digest);
}

} // namespace vulformer::digest
