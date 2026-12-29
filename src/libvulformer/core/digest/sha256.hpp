#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace vulformer::digest {

struct Sha256Digest {
  std::array<std::uint8_t, 32> bytes{};

  bool operator==(const Sha256Digest &) const noexcept = default;
};

class Sha256Sink {
public:
  void append(std::span<const std::uint8_t> input) noexcept;

private:
  friend Sha256Digest sha256_stream_erased(void *,
                                           void (*)(void *, Sha256Sink &));
  explicit Sha256Sink(void *state) noexcept : state_(state) {}

  void *state_;
};

Sha256Digest sha256_stream_erased(void *context,
                                  void (*feed)(void *, Sha256Sink &));

template <class Producer> Sha256Digest sha256_stream(Producer &&producer) {
  using ProducerType = std::remove_reference_t<Producer>;
  return sha256_stream_erased(std::addressof(producer),
                              [](void *context, Sha256Sink &sink) {
                                (*static_cast<ProducerType *>(context))(sink);
                              });
}

Sha256Digest sha256(std::span<const std::uint8_t> input);
Sha256Digest sha256(std::string_view input);
std::string lowercase_hex(const Sha256Digest &digest);
std::string prefixed_sha256(const Sha256Digest &digest);

} // namespace vulformer::digest
