#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>

namespace vulformer::identity {

inline constexpr std::size_t kMaximumExactModelSourceComponentBytes =
    std::size_t{1} << 30;

class LoadedSourceIdentityBuilder {
public:
  explicit LoadedSourceIdentityBuilder(std::string domain);

  void record(std::string name, std::string_view bytes);
  void record(std::string name, std::span<const std::uint8_t> bytes);
  // Hash small model-source components exactly and large ones only by sample.
  void record_model_source_component(
      std::string name, std::span<const std::uint8_t> bytes);
  // Associate a potentially large retained source without traversing it.
  void record_bounded_sample(std::string name,
                             std::span<const std::uint8_t> bytes);
  std::string finish() const;

private:
  std::string domain_;
  std::map<std::string, std::string> components_;
};

constexpr std::uint64_t mix_ordered_nonzero(std::uint64_t digest,
                                            std::uint64_t identity) noexcept {
  digest ^= identity + 0x9e3779b97f4a7c15ULL + (digest << 6) + (digest >> 2);
  return digest ? digest : 1;
}

} // namespace vulformer::identity
