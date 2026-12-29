#pragma once

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::application {

// One name registry for CLI diagnostics. Selection is startup-only; all keeps
// its meaning when another named check is registered and consumed later.
inline constexpr std::array kRuntimeCheckNames{
    std::string_view{"all"}, std::string_view{"cohort-plan"},
    std::string_view{"attention-workspace"}, std::string_view{"kv-placement"},
    std::string_view{"capacity-plan"}};

inline std::string runtime_check_names_text() {
  std::string result;
  for (const auto name : kRuntimeCheckNames) {
    if (!result.empty())
      result += ", ";
    result += name;
  }
  return result;
}

inline void add_runtime_check(std::vector<std::string> &checks,
                              std::string_view name) {
  if (std::find(kRuntimeCheckNames.begin(), kRuntimeCheckNames.end(), name) ==
      kRuntimeCheckNames.end())
    throw std::invalid_argument("unknown check; available checks: " +
                                runtime_check_names_text());
  if (std::find(checks.begin(), checks.end(), name) == checks.end())
    checks.emplace_back(name);
}

inline bool runtime_check_enabled(std::span<const std::string> checks,
                                  std::string_view name) {
  return std::any_of(checks.begin(), checks.end(), [&](const auto &check) {
    return check == "all" || check == name;
  });
}

} // namespace vulformer::application
