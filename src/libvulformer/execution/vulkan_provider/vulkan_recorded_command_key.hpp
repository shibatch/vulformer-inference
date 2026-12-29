#pragma once

#include "vulkan_dispatch.hpp"

#include <algorithm>
#include <compare>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>

namespace vulformer {

// Exact ordered secondary encoding. Invocation data published by the primary
// is absent. Only the recorded roles and their immutable operands belong here.
class VulkanRecordedCommandKey {
public:
  enum class Field {
    DispatchCount, Pipeline, Kernel, Revision, GroupsX, GroupsY, GroupsZ,
    PushBytes, PushWord, ConvertedInputReuse, ActiveRows, Palette,
    Conversion, ConversionRoot, ConversionDependency,
    ComputationMode, InputStorage, OutputStorage, ActivationMode, InputBytes,
    OutputBytes, AttentionTopology, AttentionPush, WriterPush
  };

  void append(Field field, std::uint64_t value) {
    fields_.emplace_back(field, value);
  }

  void append_bytes(Field field, std::span<const std::byte> bytes) {
    append(field, bytes.size());
    while (!bytes.empty()) {
      std::uint64_t word = 0;
      const auto size = std::min(sizeof(word), bytes.size());
      std::memcpy(&word, bytes.data(), size);
      append(Field::PushWord, word);
      bytes = bytes.subspan(size);
    }
  }

  void append_dispatch(vk::Pipeline pipeline, VulkanKernelId kernel,
                       std::uint32_t revision, VulkanDispatchWorkgroups groups,
                       std::span<const std::byte> push) {
    append(Field::Pipeline, handle(pipeline));
    append(Field::Kernel, static_cast<std::uint32_t>(kernel));
    append(Field::Revision, revision);
    append(Field::GroupsX, groups.x);
    append(Field::GroupsY, groups.y);
    append(Field::GroupsZ, groups.z);
    append_bytes(Field::PushBytes, push);
  }

  template <class Handle> static std::uint64_t handle(Handle value) noexcept {
    using Native = typename Handle::CType;
    if constexpr (std::is_pointer_v<Native>)
      return reinterpret_cast<std::uintptr_t>(static_cast<Native>(value));
    else
      return static_cast<Native>(value);
  }

  auto operator<=>(const VulkanRecordedCommandKey &) const = default;

  std::string to_string() const;

private:
  std::vector<std::pair<Field, std::uint64_t>> fields_;
};

} // namespace vulformer
