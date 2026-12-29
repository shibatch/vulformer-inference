#pragma once

#include "execution/protocol/model_execution_task_identity.hpp"
#include "tensor_handle.hpp"
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer {

enum class ModelExecutionTensorBindingRole { Input, Parameter, Output };

class ModelExecutionTensorBinding {
public:
  ModelExecutionTensorBinding() noexcept = default;
  ModelExecutionTensorBinding(const ModelExecutionTensorBinding &) = default;
  ModelExecutionTensorBinding &
  operator=(const ModelExecutionTensorBinding &) = delete;
  ModelExecutionTensorBinding(ModelExecutionTensorBinding &&) noexcept =
      default;
  ModelExecutionTensorBinding &
  operator=(ModelExecutionTensorBinding &&) = delete;
  static ModelExecutionTensorBinding input(TensorHandle tensor);
  static ModelExecutionTensorBinding parameter(TensorHandle tensor);
  static ModelExecutionTensorBinding parameter(TensorHandle tensor,
                                               std::string source_name);
  // A parameter constructed by the adapter, with no model-file source.
  static ModelExecutionTensorBinding generated_parameter(TensorHandle tensor);
  static ModelExecutionTensorBinding output(TensorHandle tensor);

  const TensorHandle &tensor() const noexcept;
  ModelExecutionTensorBindingRole role() const noexcept;
  // Original model tensor spelling, when the retained package supplied it.
  // Empty for runtime and synthetic parameter views without source metadata.
  std::string_view source_name() const noexcept;
  bool generated_parameter() const noexcept;
  void validate() const;

private:
  ModelExecutionTensorBinding(TensorHandle tensor,
                              ModelExecutionTensorBindingRole role,
                              std::string source_name = {},
                              bool generated_parameter = false);
  TensorHandle tensor_;
  ModelExecutionTensorBindingRole role_ =
      ModelExecutionTensorBindingRole::Parameter;
  std::string source_name_;
  bool generated_parameter_ = false;
};

bool same_model_execution_tensor_view(const TensorHandle &left,
                                      const TensorHandle &right) noexcept;
bool model_execution_tensor_views_overlap(const TensorHandle &left,
                                          const TensorHandle &right) noexcept;
bool is_local_host_pageable_float32_binding(
    const ModelExecutionTensorBinding &binding,
    ModelExecutionTensorBindingRole role, const TensorDesc &expected) noexcept;
bool is_local_host_pageable_activation_binding(
    const ModelExecutionTensorBinding &binding,
    ModelExecutionTensorBindingRole role, const TensorDesc &expected) noexcept;

struct ModelExecutionTensorAuthoritySet {
  std::vector<const ModelExecutionTensorBinding *> writable;
  std::vector<const ModelExecutionTensorBinding *> read_only;
  std::vector<const ModelExecutionTensorBinding *> immutable;
};

void validate_cross_member_tensor_authority(
    std::span<const ModelExecutionTensorAuthoritySet> members);

class ModelExecutionUnitTensorBindings {
public:
  ModelExecutionUnitTensorBindings(
      ModelExecutionUnitIdentity unit_identity,
      std::optional<ModelExecutionTensorBinding> input,
      ModelExecutionTensorBinding output);
  ModelExecutionUnitTensorBindings(const ModelExecutionUnitTensorBindings &) =
      default;
  ModelExecutionUnitTensorBindings &
  operator=(const ModelExecutionUnitTensorBindings &) = delete;
  ModelExecutionUnitTensorBindings(
      ModelExecutionUnitTensorBindings &&) noexcept = default;
  ModelExecutionUnitTensorBindings &
  operator=(ModelExecutionUnitTensorBindings &&) = delete;

  const ModelExecutionUnitIdentity &unit_identity() const noexcept;
  const std::optional<ModelExecutionTensorBinding> &input() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;
  void validate() const;

private:
  ModelExecutionUnitIdentity unit_identity_;
  std::optional<ModelExecutionTensorBinding> input_;
  ModelExecutionTensorBinding output_;
};

class ModelExecutionUnitResult {
public:
  ModelExecutionUnitResult(ModelExecutionUnitIdentity unit_identity,
                           TensorHandle output);
  ModelExecutionUnitResult(const ModelExecutionUnitResult &) = delete;
  ModelExecutionUnitResult &
  operator=(const ModelExecutionUnitResult &) = delete;
  ModelExecutionUnitResult(ModelExecutionUnitResult &&other) noexcept;
  ModelExecutionUnitResult &operator=(ModelExecutionUnitResult &&) = delete;

  bool is_valid() const noexcept;
  const ModelExecutionUnitIdentity &unit_identity() const noexcept;
  const TensorHandle &output() const noexcept;
  // Transfer the completed unit output without copying its tensor descriptor.
  TensorHandle take_output() && noexcept;
  void validate_against(const ModelExecutionUnitTensorBindings &bindings) const;

private:
  ModelExecutionUnitIdentity unit_identity_;
  TensorHandle output_;
};

} // namespace vulformer
