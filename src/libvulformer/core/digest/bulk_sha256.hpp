#pragma once

#include "core/digest/sha256.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <stop_token>

namespace vulformer::digest {

// Controller-only bulk provider. Use platform-accelerated full-file hashes
// for local inventory, including Debug servers. The standalone Worker keeps
// the portable digest implementation with no libcrypto dependency.
inline Sha256Digest bulk_sha256(std::span<const std::uint8_t> bytes,
                                std::stop_token stop) {
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(
      EVP_MD_CTX_new(), &EVP_MD_CTX_free);
  if (!context || EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1)
    throw std::runtime_error("cannot initialize package digest");
  while (!bytes.empty()) {
    if (stop.stop_requested())
      throw std::runtime_error("package verification stopped");
    const auto count = std::min<std::size_t>(8 * 1024 * 1024, bytes.size());
    if (EVP_DigestUpdate(context.get(), bytes.data(), count) != 1)
      throw std::runtime_error("cannot update package digest");
    bytes = bytes.subspan(count);
  }
  Sha256Digest hash;
  unsigned int size = 0;
  if (EVP_DigestFinal_ex(context.get(), hash.bytes.data(), &size) != 1 ||
      size != hash.bytes.size())
    throw std::runtime_error("cannot finish package digest");
  return hash;
}

} // namespace vulformer::digest
