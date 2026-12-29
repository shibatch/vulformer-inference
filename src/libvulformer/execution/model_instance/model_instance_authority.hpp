#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace vulformer {

class ModelInstanceAuthorityExhausted final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class ModelInstanceAuthority {
public:
  ModelInstanceAuthority() noexcept = default;

  bool is_valid() const noexcept { return value_ != 0; }
  std::uint64_t raw_value() const noexcept { return value_; }

  bool operator==(const ModelInstanceAuthority &) const noexcept = default;
  bool operator<(const ModelInstanceAuthority &other) const noexcept {
    return value_ < other.value_;
  }

private:
  explicit ModelInstanceAuthority(std::uint64_t value) noexcept
      : value_(value) {}

  friend ModelInstanceAuthority issue_model_instance_authority();
  std::uint64_t value_ = 0;
};

ModelInstanceAuthority issue_model_instance_authority();

// Formats a process-scoped opaque fragment for public loaded-instance keys.
std::string model_instance_opaque_key(ModelInstanceAuthority model_instance);

} // namespace vulformer
