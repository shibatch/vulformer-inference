#pragma once

#include "gemm_backend.hpp"
#include <memory>

namespace vulformer {

#ifdef VULFORMER_ENABLE_VULKAN
std::shared_ptr<const PreparedGemmImpl> make_vulkan_prepared_gemm_impl(const PreparedGemmSpec& spec);
#endif

} // namespace vulformer
