#include "execution/protocol/activation_storage_mapping.hpp"

#include <stdexcept>

namespace vulformer {

TensorDType activation_tensor_dtype(ActivationStorageMode mode) {
  switch (mode) {
  case ActivationStorageMode::Float32:
    return TensorDType::Float32;
  case ActivationStorageMode::Float16:
    return TensorDType::Float16;
  case ActivationStorageMode::BFloat16:
    return TensorDType::BFloat16;
  }
  throw std::invalid_argument("invalid activation storage mode");
}

ActivationStorageMode activation_storage_mode_from_dtype(TensorDType dtype) {
  switch (dtype) {
  case TensorDType::Float32:
    return ActivationStorageMode::Float32;
  case TensorDType::Float16:
    return ActivationStorageMode::Float16;
  case TensorDType::BFloat16:
    return ActivationStorageMode::BFloat16;
  case TensorDType::UInt32:
    break;
  }
  throw std::invalid_argument("tensor dtype is not activation storage");
}

std::size_t activation_storage_size(ActivationStorageMode mode) {
  switch (mode) {
  case ActivationStorageMode::Float32:
    return sizeof(float);
  case ActivationStorageMode::Float16:
  case ActivationStorageMode::BFloat16:
    return sizeof(std::uint16_t);
  }
  throw std::invalid_argument("invalid activation storage mode");
}

} // namespace vulformer
