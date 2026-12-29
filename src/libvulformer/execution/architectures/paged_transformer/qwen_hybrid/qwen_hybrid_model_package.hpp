#pragma once

#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"

#include <nlohmann/json_fwd.hpp>

namespace vulformer {

// Resolves source semantics only: hybrid attention, full-attention query gates,
// grouped recurrent projections and routed/shared versus dense FFN schedules.
TransformerExecutionConfig
resolve_qwen3_next_execution_config(const nlohmann::json &source);

enum class QwenHybridFamily { Qwen3Next, Qwen35Dense };

// Source package retains the neutral model and actual loaded-source identity.
// Provider admission and service lifecycle remain outside this schema owner.
struct QwenHybridModelPackage {
  std::shared_ptr<const DenseTransformerExecutionModel> execution;
  std::string source_identity;
  QwenHybridFamily family = QwenHybridFamily::Qwen3Next;
  const TransformerExecutionConfig &config() const noexcept {
    return execution->config();
  }
  ModelInstanceAuthority model_instance() const noexcept {
    return execution->model_instance();
  }
  const std::string &model_id() const noexcept { return source_identity; }
  ActivationStorageMode activation_storage() const noexcept {
    return execution->activation_storage();
  }
};

QwenHybridModelPackage
load_qwen3_next_hf_model_package(const std::string &model_directory);

QwenHybridModelPackage
load_qwen3_next_gguf_model_package(const std::string &model_file);

// Dense3.5 shares the same package/engine; only source schema and projection
// bindings differ. The qwen3_5 wrapper exposes its text component only.
TransformerExecutionConfig resolve_qwen35_execution_config(const nlohmann::json &source);
QwenHybridModelPackage load_qwen35_hf_model_package(const std::string &model_directory);
QwenHybridModelPackage load_qwen35_gguf_model_package(const std::string &model_file);

// Bind package lifetime/identity to the same common representation. No
// tensor payload is copied and no family-specific execution engine is created.
std::shared_ptr<const DenseTransformerExecutionModel>
adapt_qwen_hybrid_for_common_execution(
    std::shared_ptr<const QwenHybridModelPackage> package);

class TransformerVulkanExecutionProfile;
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_qwen_hybrid_for_common_vulkan(
    std::shared_ptr<const QwenHybridModelPackage> package);

} // namespace vulformer
