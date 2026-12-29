#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "core/process_fatal.hpp"
#include "core/bytes/binary16.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace vulformer {
namespace {

const std::byte *
readable_bytes(const ModelExecutionTensorBinding &binding) noexcept {
  return static_cast<const TensorStorage &>(*binding.tensor().storage())
             .host_ptr() +
         binding.tensor().offset_bytes();
}

std::byte *writable_bytes(const ModelExecutionTensorBinding &binding) noexcept {
  return binding.tensor().storage()->host_ptr() +
         binding.tensor().offset_bytes();
}

} // namespace

std::uint16_t cpu_float32_to_float16_rne(float value) noexcept {
  return bytes::binary16_rne(value);
}

std::uint16_t cpu_float32_to_float16_saturated_rne(float value) noexcept {
  return bytes::binary16_saturated_rne(value);
}

float cpu_float16_to_float32(std::uint16_t bits) noexcept {
  const auto sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16;
  auto exponent = static_cast<std::uint32_t>((bits >> 10) & 0x1fU);
  auto fraction = static_cast<std::uint32_t>(bits & 0x03ffU);
  std::uint32_t result = 0;
  if (exponent == 0) {
    if (fraction == 0)
      result = sign;
    else {
      int unbiased = -14;
      while ((fraction & 0x0400U) == 0) {
        fraction <<= 1;
        --unbiased;
      }
      fraction &= 0x03ffU;
      result = sign | (static_cast<std::uint32_t>(unbiased + 127) << 23) |
               (fraction << 13);
    }
  } else if (exponent == 0x1fU) {
    result = sign | 0x7f800000U | (fraction << 13);
  } else {
    result = sign | ((exponent - 15U + 127U) << 23) | (fraction << 13);
  }
  return std::bit_cast<float>(result);
}

std::uint16_t cpu_float32_to_bfloat16_rne(float value) noexcept {
  auto bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7f800000U) == 0x7f800000U && (bits & 0x007fffffU) != 0)
    return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

float cpu_bfloat16_to_float32(std::uint16_t bits) noexcept {
  return bytes::bfloat16(bits);
}

void validate_cpu_activation_binding(const ModelExecutionTensorBinding &binding,
                                     ModelExecutionTensorBindingRole role,
                                     ActivationStorageMode mode,
                                     std::span<const std::int64_t> shape,
                                     const char *diagnostic) {
  binding.validate();
  const auto &tensor = binding.tensor();
  const auto &storage = tensor.storage();
  // Binding validation already proves descriptor counts and byte extent.
  // Compare the requested dtype/shape directly, without allocating another
  // descriptor for each gathered row or prepared primitive.
  if (binding.role() != role ||
      tensor.desc().dtype != activation_tensor_dtype(mode) ||
      !std::equal(shape.begin(), shape.end(), tensor.desc().shape.begin(),
                  tensor.desc().shape.end()) ||
      tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable || !storage ||
      !storage->is_host_storage() || !storage->is_host_visible() ||
      !std::as_const(*storage).host_ptr() ||
      (role == ModelExecutionTensorBindingRole::Output && !storage->host_ptr()))
    throw std::runtime_error(diagnostic);
}

float load_cpu_activation(const ModelExecutionTensorBinding &binding,
                          std::size_t index) noexcept {
  const auto *data = readable_bytes(binding);
  switch (binding.tensor().desc().dtype) {
  case TensorDType::Float32:
    return reinterpret_cast<const float *>(data)[index];
  case TensorDType::Float16:
    return cpu_float16_to_float32(
        reinterpret_cast<const std::uint16_t *>(data)[index]);
  case TensorDType::BFloat16:
    return cpu_bfloat16_to_float32(
        reinterpret_cast<const std::uint16_t *>(data)[index]);
  case TensorDType::UInt32:
    break;
  }
  ::vulformer::process_fatal_invariant("cpu activation storage invariant");
}

void store_cpu_activation(const ModelExecutionTensorBinding &binding,
                          std::size_t index, float value) noexcept {
  auto *data = writable_bytes(binding);
  switch (binding.tensor().desc().dtype) {
  case TensorDType::Float32:
    reinterpret_cast<float *>(data)[index] = value;
    return;
  case TensorDType::Float16:
    reinterpret_cast<std::uint16_t *>(data)[index] =
        cpu_float32_to_float16_saturated_rne(value);
    return;
  case TensorDType::BFloat16:
    reinterpret_cast<std::uint16_t *>(data)[index] =
        cpu_float32_to_bfloat16_rne(value);
    return;
  case TensorDType::UInt32:
    break;
  }
  ::vulformer::process_fatal_invariant("cpu activation storage invariant");
}

void store_cpu_activation_scaled_sum(const ModelExecutionTensorBinding &output,
                                     std::size_t output_index,
                                     const ModelExecutionTensorBinding &left,
                                     std::size_t left_index,
                                     const ModelExecutionTensorBinding &right,
                                     std::size_t right_index,
                                     float scale) noexcept {
  const float value = (load_cpu_activation(left, left_index) +
                       load_cpu_activation(right, right_index)) *
                      scale;
  store_cpu_activation(output, output_index, value);
}

void load_cpu_activation_range(const ModelExecutionTensorBinding &binding,
                               std::size_t begin,
                               std::span<float> destination) noexcept {
  if (begin > binding.tensor().desc().element_count ||
      destination.size() > binding.tensor().desc().element_count - begin)
    ::vulformer::process_fatal_invariant("cpu activation storage invariant");
  if (binding.tensor().desc().dtype == TensorDType::Float32) {
    std::memcpy(destination.data(),
                reinterpret_cast<const float *>(readable_bytes(binding)) +
                    begin,
                destination.size_bytes());
    return;
  }
  for (std::size_t index = 0; index < destination.size(); ++index)
    destination[index] = load_cpu_activation(binding, begin + index);
}

void store_cpu_activation_range(const ModelExecutionTensorBinding &binding,
                                std::size_t begin,
                                std::span<const float> source) noexcept {
  if (begin > binding.tensor().desc().element_count ||
      source.size() > binding.tensor().desc().element_count - begin)
    ::vulformer::process_fatal_invariant("cpu activation storage invariant");
  if (binding.tensor().desc().dtype == TensorDType::Float32) {
    std::memcpy(reinterpret_cast<float *>(writable_bytes(binding)) + begin,
                source.data(), source.size_bytes());
    return;
  }
  for (std::size_t index = 0; index < source.size(); ++index)
    store_cpu_activation(binding, begin + index, source[index]);
}

void copy_cpu_activation_range(const ModelExecutionTensorBinding &source,
                               std::size_t source_begin,
                               const ModelExecutionTensorBinding &destination,
                               std::size_t destination_begin,
                               std::size_t count) {
  // Validation is complete before touching either range, including the exact
  // destination role and writable storage. Equal-format memmove also handles
  // aliasing without scratch or a second storage conversion.
  const auto mode =
      activation_storage_mode_from_dtype(source.tensor().desc().dtype);
  validate_cpu_activation_binding(source, source.role(), mode,
                                  source.tensor().desc().shape,
                                  "CPU activation copy source is unavailable");
  validate_cpu_activation_binding(
      destination, ModelExecutionTensorBindingRole::Output, mode,
      destination.tensor().desc().shape,
      "CPU activation copy destination is unavailable");
  const auto source_elements = source.tensor().desc().element_count;
  const auto destination_elements = destination.tensor().desc().element_count;
  if (source_begin > source_elements ||
      count > source_elements - source_begin ||
      destination_begin > destination_elements ||
      count > destination_elements - destination_begin)
    throw std::out_of_range("CPU activation copy range exceeds its binding");
  const auto width = activation_storage_size(mode);
  std::memmove(writable_bytes(destination) + destination_begin * width,
               readable_bytes(source) + source_begin * width, count * width);
}

} // namespace vulformer
