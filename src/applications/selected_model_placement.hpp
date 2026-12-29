#pragma once

#include "cpu_placement_option.hpp"

#ifdef VULFORMER_ENABLE_VULKAN
#include "vulkan_runtime.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace vulformer::application {

// Owns the application-facing translation only. The native model loader owns
// semantic/physical placement validation and the resolved weight assignment.
class SelectedModelPlacement {
public:
  SelectedModelPlacement(
      std::string_view primary, std::uint64_t primary_memory_limit,
      std::span<const CpuPlacementRange> cpu,
      std::span<const GpuPlacementRange> gpu,
      std::span<const std::string_view> peers, bool auto_balance,
      std::span<const GpuMemoryLimit> memory_limits = {}) {
#ifdef VULFORMER_ENABLE_VULKAN
    const auto physical_devices = discover_vulkan_physical_devices();
#endif
    const auto same_device = [&](std::string_view left,
                                 std::string_view right) {
      if (left == right)
        return true;
#ifdef VULFORMER_ENABLE_VULKAN
      const auto first =
          resolve_vulkan_device_selector(physical_devices, left);
      const auto second =
          resolve_vulkan_device_selector(physical_devices, right);
      return first && second && *first == *second;
#else
      return false;
#endif
    };
    const auto add_device = [&](std::string_view name) {
      const auto found = std::find_if(
          devices_.begin(), devices_.end(), [&](const auto &candidate) {
            return same_device(device_name(candidate), name);
          });
      if (found != devices_.end())
        return static_cast<std::size_t>(found - devices_.begin());
      devices_.emplace_back();
      vulformer_device_selection_init(&devices_.back());
      devices_.back().device_id = {name.data(), name.size()};
      devices_.back().required = 1;
      return devices_.size() - 1;
    };
    devices_.reserve(2 + peers.size() + gpu.size());
    add_device(primary);
    devices_[0].memory_limit_bytes = primary_memory_limit;
    const auto cpu_index = cpu.empty() ? 0 : add_device("cpu");
    for (const auto peer : peers) {
      if (!is_gpu(peer))
        throw std::invalid_argument("peer GPU requires a Vulkan selector");
      add_device(peer);
    }
    std::vector<std::pair<std::uint64_t, vulformer_tensor_placement_rule>>
        ordered;
    ordered.reserve(cpu.size() + gpu.size());
    for (const auto &range : cpu)
      ordered.emplace_back(range.sequence,
                           cpu_placement_rule(range, cpu_index));
    for (const auto &range : gpu) {
      if (!is_gpu(range.device_id))
        throw std::invalid_argument("GPU placement requires a Vulkan selector");
      ordered.emplace_back(range.range.sequence,
                           cpu_placement_rule(range.range,
                                              add_device(range.device_id)));
    }
    std::vector<bool> overridden(devices_.size(), false);
    for (const auto &override : memory_limits) {
      if (!is_gpu(override.device_id) || override.bytes == 0)
        throw std::invalid_argument("GPU memory override is invalid");
      const auto found = std::find_if(
          devices_.begin(), devices_.end(), [&](const auto &candidate) {
            return same_device(device_name(candidate), override.device_id);
          });
      if (found == devices_.end())
        throw std::invalid_argument(
            "GPU memory override does not name a selected device");
      const auto index = static_cast<std::size_t>(found - devices_.begin());
      if (overridden[index] || (index == 0 && primary_memory_limit != 0))
        throw std::invalid_argument("GPU memory override is duplicated");
      overridden[index] = true;
      found->memory_limit_bytes = override.bytes;
    }
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const auto &left, const auto &right) {
                       return left.first < right.first;
                     });
    rules_.reserve(ordered.size());
    for (const auto &entry : ordered)
      rules_.push_back(entry.second);
    auto_balance_ = auto_balance &&
                    std::count_if(devices_.begin(), devices_.end(),
                                  [](const auto &device) {
                                    return is_gpu(device_name(device));
                                  }) >= 2;
  }

  void apply(vulformer_model_load_options &load) const noexcept {
    load.devices = devices_.data();
    load.device_count = devices_.size();
    load.placement_rules = rules_.data();
    load.placement_rule_count = rules_.size();
    load.auto_balance_selected_gpus = auto_balance_;
  }

  const std::vector<vulformer_device_selection> &devices() const noexcept {
    return devices_;
  }
  const std::vector<vulformer_tensor_placement_rule> &rules() const noexcept {
    return rules_;
  }
  bool auto_balance() const noexcept { return auto_balance_; }

private:
  static bool is_gpu(std::string_view name) noexcept {
    return is_vulkan_selector(name);
  }
  static std::string_view device_name(
      const vulformer_device_selection &device) noexcept {
    return {device.device_id.data, device.device_id.size};
  }

  std::vector<vulformer_device_selection> devices_;
  std::vector<vulformer_tensor_placement_rule> rules_;
  bool auto_balance_ = false;
};

} // namespace vulformer::application
