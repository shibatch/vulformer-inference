#pragma once

#include <cstdint>

namespace vulformer {

class ModelExecutionRequestId {
public:
  ModelExecutionRequestId() noexcept = default;
  explicit ModelExecutionRequestId(std::uint64_t id) noexcept : id_(id) {}
  bool is_valid() const noexcept { return id_ != 0; }
  bool operator==(const ModelExecutionRequestId &other) const noexcept {
    return id_ == other.id_;
  }
  bool operator!=(const ModelExecutionRequestId &other) const noexcept {
    return !(*this == other);
  }
  std::uint64_t raw_id() const noexcept { return id_; }

private:
  std::uint64_t id_ = 0;
};

struct ModelExecutionUnitIdentity {
  ModelExecutionRequestId request_id;
  std::uint64_t unit_index = 0;
  bool is_valid() const noexcept { return request_id.is_valid(); }
  bool operator==(const ModelExecutionUnitIdentity &other) const noexcept {
    return request_id == other.request_id && unit_index == other.unit_index;
  }
  bool operator!=(const ModelExecutionUnitIdentity &other) const noexcept {
    return !(*this == other);
  }
};

} // namespace vulformer
