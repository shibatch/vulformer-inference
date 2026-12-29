#pragma once

#include "execution/protocol/model_execution_protocol.hpp"
#include "core/process_fatal.hpp"

#include <coroutine>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace vulformer {

struct ModelExecutionTaskPromise {
  enum class InternalState {
    InitialSuspended,
    Running,
    Waiting,
    CompletionResuming,
    CancellationResuming,
    Success,
    Cancelled
  };

  InternalState state_ = InternalState::InitialSuspended;
  PendingModelOperation pending_op_;
  ModelOperationResultPayload op_result_;
  std::uint64_t next_seq_value_ = 1;
  std::optional<ModelExecutionUnitResult> result_;
  std::optional<ModelExecutionUnitTensorBindings> bound_authority_;
  ModelExecutionUnitIdentity bound_identity_;
  bool is_bound_ = false;
  mutable std::mutex mutex_;
  std::shared_ptr<char> anchor_ = std::make_shared<char>('\0');

  ModelExecutionTask get_return_object() noexcept;
  std::suspend_always initial_suspend() noexcept { return {}; }
  std::suspend_always final_suspend() noexcept { return {}; }

  void return_value(ModelExecutionUnitResult result) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (state_ != InternalState::CancellationResuming &&
        state_ != InternalState::Cancelled)
      result_.emplace(std::move(result));
  }

  void unhandled_exception() noexcept {
    try {
      throw;
    } catch (const ModelExecutionCancelled &) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (state_ == InternalState::CancellationResuming ||
          state_ == InternalState::Cancelled)
        return;
      ::vulformer::process_fatal_invariant("model execution task invariant");
    } catch (...) {
      ::vulformer::process_fatal_invariant("model execution task invariant");
    }
  }
};

template <OperationKind Kind> struct TypedModelOperation {
  using Traits = ModelOperationTraits<Kind>;
  using RequestType = typename Traits::request_type;
  using ResultType = typename Traits::result_type;

  ModelExecutionUnitIdentity unit_identity;
  RequestType request;
  mutable ModelExecutionTaskPromise *promise_ptr_ = nullptr;

  TypedModelOperation() = delete;
  TypedModelOperation(const ModelExecutionUnitIdentity &identity,
                      const RequestType &operation_request)
      : unit_identity(identity), request(operation_request) {
    if (!identity.is_valid())
      throw std::runtime_error(
          "Cannot construct operation with an invalid unit identity");
  }

  bool await_ready() const noexcept { return false; }

  template <typename PromiseType>
  void await_suspend(std::coroutine_handle<PromiseType> handle) const;

  ResultType await_resume() const;
};

using TestModelOperation = TypedModelOperation<OperationKind::TestModel>;
using CpuReferenceOperation = TypedModelOperation<OperationKind::CpuReference>;
using IncrementOperation = TypedModelOperation<OperationKind::Increment>;
using Gemma4AttentionEnvelopeOperation =
    TypedModelOperation<OperationKind::Gemma4AttentionEnvelope>;
using DenseFfnOperation = TypedModelOperation<OperationKind::DenseFfn>;
using Gemma4PleOperation = TypedModelOperation<OperationKind::Gemma4Ple>;
using Gemma4EmbeddingOperation =
    TypedModelOperation<OperationKind::Gemma4Embedding>;
using Gemma4PleConditioningOperation =
    TypedModelOperation<OperationKind::Gemma4PleConditioning>;
using Gemma4FinalizationOperation =
    TypedModelOperation<OperationKind::Gemma4Finalization>;
using GptOssFullAttentionOperation =
    TypedModelOperation<OperationKind::GptOssFullAttention>;

class ModelExecutionTask {
public:
  using promise_type = ModelExecutionTaskPromise;
  using handle_type = std::coroutine_handle<promise_type>;

  ModelExecutionTask() noexcept : handle_(nullptr) {}
  ~ModelExecutionTask() noexcept;

  ModelExecutionTask(const ModelExecutionTask &) = delete;
  ModelExecutionTask &operator=(const ModelExecutionTask &) = delete;
  ModelExecutionTask(ModelExecutionTask &&other) noexcept;
  ModelExecutionTask &operator=(ModelExecutionTask &&other) noexcept;

  void resume();
  void destroy() noexcept;
  bool is_empty() const noexcept { return handle_ == nullptr; }
  bool is_done() const noexcept;
  ModelExecutionTaskState state() const noexcept;
  bool has_pending_operation() const noexcept;
  PendingModelOperation get_pending_operation() const;

  template <SupportedModelOperationResult Result>
  void complete_operation(ModelOperationIdentity sequence,
                          Result result) noexcept {
    complete_operation_payload(
        sequence, ModelOperationResultPayload(
                      std::in_place_type<std::remove_cvref_t<Result>>,
                      std::move(result)));
  }

  void bind_identity(const ModelExecutionUnitIdentity &identity);
  void bind_authority(const ModelExecutionUnitTensorBindings &bindings);
  void cancel();
  ModelExecutionUnitResult take_result();

  enum class ResumeKind { Initial, Completion, Cancellation };

private:
  void complete_operation_payload(ModelOperationIdentity sequence,
                                  ModelOperationResultPayload result) noexcept;
  void resume_with_kind(ResumeKind kind) noexcept;

  explicit ModelExecutionTask(handle_type handle) noexcept : handle_(handle) {}
  friend struct ModelExecutionTaskPromise;
  handle_type handle_ = nullptr;
};

inline ModelExecutionTask
ModelExecutionTaskPromise::get_return_object() noexcept {
  return ModelExecutionTask(
      std::coroutine_handle<ModelExecutionTaskPromise>::from_promise(*this));
}

struct GetUnitIdentityAwaiter {
  mutable ModelExecutionUnitIdentity identity;
  bool await_ready() const noexcept { return false; }

  template <typename PromiseType>
  bool await_suspend(std::coroutine_handle<PromiseType> handle) const {
    static_assert(std::is_same_v<PromiseType, ModelExecutionTaskPromise>,
                  "Awaitable can only be co_awaited inside ModelExecutionTask");
    auto &promise = handle.promise();
    if (!promise.is_bound_)
      throw std::runtime_error(
          "Task is not bound to an authoritative unit identity");
    identity = promise.bound_identity_;
    return false;
  }

  ModelExecutionUnitIdentity await_resume() const noexcept { return identity; }
};

class ModelUnitContext {
public:
  template <OperationKind Kind>
  TypedModelOperation<Kind>
  execute(typename ModelOperationTraits<Kind>::request_type request) const {
    return TypedModelOperation<Kind>(identity_, request);
  }

  ModelExecutionUnitResult finish(TensorHandle output) const {
    if (!authorized_output_ ||
        !same_model_execution_tensor_view(output, *authorized_output_))
      throw std::runtime_error("model unit final output is not authorized");
    return ModelExecutionUnitResult(identity_, std::move(output));
  }

private:
  ModelUnitContext(ModelExecutionUnitIdentity identity,
                   const TensorHandle &authorized_output) noexcept
      : identity_(identity), authorized_output_(&authorized_output) {}
  friend struct GetModelUnitContextAwaiter;
  ModelExecutionUnitIdentity identity_;
  const TensorHandle *authorized_output_ = nullptr;
};

struct GetModelUnitContextAwaiter {
  mutable ModelExecutionUnitIdentity identity;
  mutable const TensorHandle *output = nullptr;
  bool await_ready() const noexcept { return false; }

  template <typename PromiseType>
  bool await_suspend(std::coroutine_handle<PromiseType> handle) const {
    static_assert(std::is_same_v<PromiseType, ModelExecutionTaskPromise>,
                  "Awaitable can only be co_awaited inside ModelExecutionTask");
    auto &promise = handle.promise();
    if (!promise.is_bound_ || !promise.bound_authority_)
      throw std::runtime_error(
          "Task is not bound to authoritative model unit bindings");
    identity = promise.bound_identity_;
    output = &promise.bound_authority_->output().tensor();
    return false;
  }

  ModelUnitContext await_resume() const {
    if (!output)
      throw std::runtime_error("Model unit output authority is unavailable");
    return ModelUnitContext(identity, *output);
  }
};

template <OperationKind Kind>
void publish_operation_common(ModelExecutionTaskPromise &promise,
                              const TypedModelOperation<Kind> &operation) {
  std::lock_guard<std::mutex> lock(promise.mutex_);
  if (!operation.unit_identity.is_valid())
    throw std::runtime_error("Descriptor unit identity is invalid");
  if (!promise.is_bound_)
    throw std::runtime_error(
        "Task is not bound to an authoritative unit identity");
  if (operation.unit_identity.request_id != promise.bound_identity_.request_id)
    throw std::runtime_error("Descriptor request identity mismatch");
  if (operation.unit_identity.unit_index != promise.bound_identity_.unit_index)
    throw std::runtime_error("Descriptor unit index mismatch");
  if (promise.state_ != ModelExecutionTaskPromise::InternalState::Running &&
      promise.state_ !=
          ModelExecutionTaskPromise::InternalState::CompletionResuming)
    throw std::runtime_error(
        "Cannot publish operation from invalid coroutine state");
  if (promise.next_seq_value_ == std::numeric_limits<std::uint64_t>::max())
    throw std::runtime_error("Operation sequence exhaustion");

  const auto sequence = promise.next_seq_value_++;
  promise.pending_op_.sequence.sequence_ = sequence;
  promise.pending_op_.sequence.anchor_ = promise.anchor_;
  promise.pending_op_.unit_identity = operation.unit_identity;
  promise.pending_op_.kind = Kind;
  promise.pending_op_.payload = operation.request;
  promise.state_ = ModelExecutionTaskPromise::InternalState::Waiting;
  operation.promise_ptr_ = &promise;
}

template <OperationKind Kind>
template <typename PromiseType>
void TypedModelOperation<Kind>::await_suspend(
    std::coroutine_handle<PromiseType> handle) const {
  static_assert(std::is_same_v<PromiseType, ModelExecutionTaskPromise>,
                "Awaitable can only be co_awaited inside ModelExecutionTask");
  publish_operation_common(handle.promise(), *this);
}

template <OperationKind Kind>
typename ModelOperationTraits<Kind>::result_type
TypedModelOperation<Kind>::await_resume() const {
  if (!promise_ptr_)
    throw std::runtime_error(
        "Invalid internal state: promise pointer is null in await_resume");
  std::lock_guard<std::mutex> lock(promise_ptr_->mutex_);
  if (promise_ptr_->state_ ==
          ModelExecutionTaskPromise::InternalState::CancellationResuming ||
      promise_ptr_->state_ ==
          ModelExecutionTaskPromise::InternalState::Cancelled)
    throw ModelExecutionCancelled();

  using ResultType = typename ModelOperationTraits<Kind>::result_type;
  if (!std::holds_alternative<ResultType>(promise_ptr_->op_result_))
    throw std::runtime_error("No result stored or result type mismatch");
  return std::move(std::get<ResultType>(promise_ptr_->op_result_));
}

} // namespace vulformer
