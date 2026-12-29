#include "execution/architectures/paged_transformer/qwen2_moe/qwen2_moe_model_package.hpp"

#include "execution/model_instance/packed_gguf_model_package.hpp"

#include <stdexcept>
#include <utility>

namespace vulformer {

Qwen2MoeProductionAssets
load_qwen2_moe_gguf_production_assets(const std::string &path) {
  auto loaded = load_routed_gguf_production_assets(path);
  if (loaded.package->packed_source()->model_config().architecture !=
      "qwen2moe")
    throw std::invalid_argument("Qwen2 MoE GGUF source is incompatible");
  return loaded;
}

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_qwen2_moe_for_common_vulkan(
    std::shared_ptr<const Qwen2MoeModelPackage> package) {
  return adapt_routed_gguf_for_common_vulkan(std::move(package));
}

} // namespace vulformer
