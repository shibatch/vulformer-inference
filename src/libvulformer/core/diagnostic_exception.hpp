#pragma once

#include <string_view>

namespace vulformer::diagnostic_reason {

// The same reviewed literals are used by the throw sites and the crash ZIP.
// Preserve the exception type exposed by the operation.
inline constexpr char runtime_invalid_buffer[] = "VulkanDeviceBuffer::runtime: invalid buffer";
inline constexpr char mapping_invalid_buffer[] = "VulkanDeviceBuffer::mapping_mutex: invalid buffer";
inline constexpr char upload_invalid_buffer[] = "VulkanDeviceBuffer::upload: invalid buffer";
inline constexpr char upload_null_data[] = "VulkanDeviceBuffer::upload: null data pointer";
inline constexpr char upload_empty[] = "VulkanDeviceBuffer::upload: size must be > 0";
inline constexpr char upload_out_of_range[] = "VulkanDeviceBuffer::upload: offset + size exceeds buffer size";
inline constexpr char download_invalid_buffer[] = "VulkanDeviceBuffer::download: invalid buffer";
inline constexpr char download_null_data[] = "VulkanDeviceBuffer::download: null data pointer";
inline constexpr char download_empty[] = "VulkanDeviceBuffer::download: size must be > 0";
inline constexpr char download_out_of_range[] = "VulkanDeviceBuffer::download: offset + size exceeds buffer size";

inline std::string_view reviewed_runtime_reason(std::string_view message) noexcept {
  constexpr std::string_view reasons[] = {
      runtime_invalid_buffer, mapping_invalid_buffer, upload_invalid_buffer,
      upload_null_data, upload_empty, upload_out_of_range, download_invalid_buffer,
      download_null_data, download_empty, download_out_of_range};
  for (const auto reason : reasons)
    if (message == reason)
      return reason;
  return {};
}

} // namespace vulformer::diagnostic_reason
