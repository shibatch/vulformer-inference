#include "core/identity/stable_identity.hpp"

#include "core/bytes/little_endian.hpp"
#include "core/checked/checked.hpp"
#include "core/digest/sha256.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace vulformer::identity {
namespace {

std::uint64_t identity_length(std::size_t value) {
  const auto result = checked::try_narrow<std::uint64_t>(value);
  if (!result)
    throw std::length_error(
        "loaded source identity length is not representable");
  return result.value();
}

void append_u64(digest::Sha256Sink &sink, std::uint64_t value) {
  std::array<std::uint8_t, 8> encoded{};
  bytes::store_little_u64(value, encoded);
  sink.append(encoded);
}

void append_text(digest::Sha256Sink &sink, std::string_view value) {
  append_u64(sink, identity_length(value.size()));
  sink.append(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t *>(value.data()), value.size()));
}

std::string component_digest(std::span<const std::uint8_t> bytes) {
  return digest::lowercase_hex(digest::sha256(bytes));
}

} // namespace

LoadedSourceIdentityBuilder::LoadedSourceIdentityBuilder(std::string domain)
    : domain_(std::move(domain)) {
  if (domain_.empty())
    throw std::invalid_argument("loaded source identity domain is empty");
}

void LoadedSourceIdentityBuilder::record(std::string name,
                                         std::string_view bytes) {
  record(
      std::move(name),
      std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
}

void LoadedSourceIdentityBuilder::record(std::string name,
                                         std::span<const std::uint8_t> bytes) {
  if (name.empty())
    throw std::invalid_argument("loaded source identity component is empty");
  const auto digest = component_digest(bytes);
  const auto [iterator, inserted] = components_.emplace(name, digest);
  if (!inserted && iterator->second != digest)
    throw std::runtime_error("loaded source component changed while loading: " +
                             name);
}

void LoadedSourceIdentityBuilder::record_model_source_component(
    std::string name, std::span<const std::uint8_t> bytes) {
  if (bytes.size() < kMaximumExactModelSourceComponentBytes)
    record(std::move(name), bytes);
  else
    record_bounded_sample(std::move(name), bytes);
}

void LoadedSourceIdentityBuilder::record_bounded_sample(
    std::string name, std::span<const std::uint8_t> bytes) {
  constexpr std::size_t edge_bytes = 64;
  record(name + ":byte-count", std::to_string(bytes.size()));
  const auto prefix_size = std::min(edge_bytes, bytes.size());
  record(name + ":prefix", bytes.first(prefix_size));
  if (bytes.size() > prefix_size) {
    const auto suffix_size = std::min(edge_bytes, bytes.size() - prefix_size);
    record(name + ":suffix", bytes.last(suffix_size));
  }
}

std::string LoadedSourceIdentityBuilder::finish() const {
  if (components_.empty())
    throw std::runtime_error("loaded source identity has no components");
  const auto result = digest::sha256_stream([&](digest::Sha256Sink &sink) {
    append_text(sink, domain_);
    append_u64(sink, identity_length(components_.size()));
    for (const auto &[name, component] : components_) {
      append_text(sink, name);
      append_text(sink, component);
    }
  });
  return digest::lowercase_hex(result);
}

} // namespace vulformer::identity
