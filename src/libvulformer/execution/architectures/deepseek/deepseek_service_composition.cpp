#include "execution/architectures/deepseek/deepseek_service_composition.hpp"

#include "core/checked/checked.hpp"

#include <algorithm>
#include <stdexcept>

namespace vulformer {

DeepSeekServiceDiagnostic::operator std::string() const {
  std::string result;
  result.reserve(prefix_.size() + suffix_.size());
  result.append(prefix_);
  result.append(suffix_);
  return result;
}

std::string operator+(std::string prefix,
                      DeepSeekServiceDiagnostic diagnostic) {
  prefix.append(diagnostic.prefix_);
  prefix.append(diagnostic.suffix_);
  return prefix;
}

namespace deepseek_service_detail {

std::size_t checked_add(std::size_t left, std::size_t right,
                        DeepSeekServiceDiagnostic owner) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::invalid_argument(std::string(owner) + " overflows");
  return result.value();
}

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             DeepSeekServiceDiagnostic owner) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::invalid_argument(std::string(owner) + " overflows");
  return result.value();
}

} // namespace deepseek_service_detail
} // namespace vulformer
