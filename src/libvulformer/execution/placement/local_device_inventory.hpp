#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer {

enum class LocalDeviceKind { Cpu, Vulkan };

// A handle is valid only for the inventory that issued it. Selection slots
// resolving to the same canonical device receive the same handle.
struct LocalDeviceHandle {
  std::uint64_t generation = 0;
  std::size_t index = 0;
  bool operator==(const LocalDeviceHandle &) const = default;
};

struct LocalDeviceDescriptor {
  std::string id;
  std::string name;
  LocalDeviceKind kind = LocalDeviceKind::Cpu;
  std::uint64_t capability_bits = 0;
  std::uint64_t memory_capacity_bytes = 0;
};

// One checked snapshot of production-usable local devices. Alias resolution
// belongs to the discovery owner; this value owns canonical selection identity
// and rejects foreign or stale handles before resource publication.
class LocalDeviceInventory final {
public:
  explicit LocalDeviceInventory(std::vector<LocalDeviceDescriptor> devices);
  LocalDeviceInventory(const LocalDeviceInventory &) = delete;
  LocalDeviceInventory &operator=(const LocalDeviceInventory &) = delete;
  LocalDeviceInventory(LocalDeviceInventory &&) = delete;
  LocalDeviceInventory &operator=(LocalDeviceInventory &&) = delete;

  std::span<const LocalDeviceDescriptor> devices() const noexcept {
    return devices_;
  }
  std::uint64_t generation() const noexcept { return generation_; }
  LocalDeviceHandle select(std::string_view canonical_id) const;
  const LocalDeviceDescriptor &device(LocalDeviceHandle handle) const;
  void require(LocalDeviceHandle handle, std::string_view canonical_id) const;

private:
  std::vector<LocalDeviceDescriptor> devices_;
  std::uint64_t generation_ = 0;
};

} // namespace vulformer
