#pragma once

#include "execution/architectures/vision/siglip_vision_package.hpp"

#include <cstddef>
#include <memory>

namespace vulformer {

class OperationRegistry;

struct SiglipVisionBlockWorkspace {
  explicit SiglipVisionBlockWorkspace(const SiglipVisionGeometry &geometry);

  const TensorHandle normalized;
  const TensorHandle query;
  const TensorHandle key;
  const TensorHandle value;
  const TensorHandle attended;
  const TensorHandle attention_projection;
  const TensorHandle attention_residual;
  const TensorHandle expanded;
  const TensorHandle mlp_projection;
};

// A prepared stage owns its exact source and destination views. Block scratch
// can be shared only by sequential stages of the same prepared request.
class PreparedSiglipVisionStage {
public:
  static std::shared_ptr<const PreparedSiglipVisionStage>
  patches(const SiglipVisionPackage &model, ModelExecutionRequestId request,
          TensorHandle pixels);
  static std::shared_ptr<const PreparedSiglipVisionStage>
  block(const SiglipVisionPackage &model, ModelExecutionRequestId request,
        std::size_t index, TensorHandle input,
        const SiglipVisionBlockWorkspace &workspace);
  static std::shared_ptr<const PreparedSiglipVisionStage>
  final_norm(const SiglipVisionPackage &model, ModelExecutionRequestId request,
             TensorHandle input);
  // A covering device submission produces these exact views before the
  // ordinary operation driver commits its first unit and covered tail.
  static std::shared_ptr<const PreparedSiglipVisionStage>
  for_physical_completion(ModelExecutionUnitIdentity identity,
                          TensorHandle input, TensorHandle output);

  ~PreparedSiglipVisionStage();
  const ModelExecutionTensorBinding &output() const noexcept;
  void validate_against(const ModelExecutionUnitTensorBindings &bindings) const;
  void execute() const noexcept;

private:
  class Impl;
  explicit PreparedSiglipVisionStage(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

void register_siglip_vision_operation_executor(
    OperationRegistry &registry) noexcept;

} // namespace vulformer
