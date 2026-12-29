#pragma once

#include "execution/observability/service_execution_activity.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace vulformer {

template <typename Submission, typename Handle, typename Result,
          typename Snapshot>
class TypedMultiRequestService {
public:
  using CompletionCallback = std::function<void(std::uint64_t)>;
  using ProgressCallback = std::function<bool(std::uint64_t, std::int64_t)>;

  virtual ~TypedMultiRequestService() = default;

  virtual std::vector<Handle>
  submit_batch(std::vector<Submission> submissions) = 0;
  virtual std::shared_ptr<const ServiceExecutionActivity>
  execution_activity() const noexcept = 0;
  virtual void start() = 0;
  virtual bool cancel(Handle handle) = 0;
  virtual void resume_progress(Handle handle) noexcept = 0;
  virtual std::optional<Result> wait_result(Handle handle) = 0;
  virtual void set_completion_callback(CompletionCallback callback) = 0;
  virtual void set_progress_callback(ProgressCallback callback) = 0;
  virtual Snapshot snapshot() const = 0;
  virtual void shutdown() = 0;
};

} // namespace vulformer
