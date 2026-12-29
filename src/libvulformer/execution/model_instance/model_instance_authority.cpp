#include "execution/model_instance/model_instance_authority.hpp"

#include "execution/model_instance/model_instance_authority_test_access.hpp"

#include <array>
#include <atomic>
#include <cerrno>
#include <limits>
#include <stdexcept>
#include <sys/random.h>

namespace vulformer {
namespace {

std::atomic<std::uint64_t> next_model_instance_authority{1};
thread_local bool fail_next_issuance_for_test = false;

const std::string &process_instance_nonce() {
  static const std::string nonce = [] {
    std::array<unsigned char, 16> bytes{};
    std::size_t offset = 0;
    while (offset < bytes.size()) {
      const auto count =
          ::getrandom(bytes.data() + offset, bytes.size() - offset, 0);
      if (count < 0 && errno == EINTR)
        continue;
      if (count <= 0)
        throw ModelInstanceAuthorityExhausted(
            "model instance process nonce issuance failed");
      offset += static_cast<std::size_t>(count);
    }
    constexpr char hexadecimal[] = "0123456789abcdef";
    std::string result;
    result.resize(bytes.size() * 2);
    for (std::size_t index = 0; index < bytes.size(); ++index) {
      result[index * 2] = hexadecimal[bytes[index] >> 4];
      result[index * 2 + 1] = hexadecimal[bytes[index] & 0x0f];
    }
    return result;
  }();
  return nonce;
}

} // namespace

ModelInstanceAuthority issue_model_instance_authority() {
  if (fail_next_issuance_for_test) {
    fail_next_issuance_for_test = false;
    throw ModelInstanceAuthorityExhausted("model instance authority exhausted");
  }
  auto candidate =
      next_model_instance_authority.load(std::memory_order_relaxed);
  for (;;) {
    if (candidate == std::numeric_limits<std::uint64_t>::max())
      throw ModelInstanceAuthorityExhausted(
          "model instance authority exhausted");
    if (next_model_instance_authority.compare_exchange_weak(
            candidate, candidate + 1, std::memory_order_relaxed,
            std::memory_order_relaxed))
      return ModelInstanceAuthority(candidate);
  }
}

std::string model_instance_opaque_key(ModelInstanceAuthority model_instance) {
  if (!model_instance.is_valid())
    throw std::invalid_argument("model instance authority is invalid");
  return process_instance_nonce() + ":" +
         std::to_string(model_instance.raw_value());
}

void model_instance_authority_test_fail_next_issuance() {
  if (fail_next_issuance_for_test)
    throw std::logic_error("model instance authority failure is already armed");
  fail_next_issuance_for_test = true;
}

} // namespace vulformer
