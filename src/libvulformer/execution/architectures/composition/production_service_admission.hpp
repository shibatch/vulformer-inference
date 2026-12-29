#pragma once

#include "core/process_fatal.hpp"
#include "execution/facade/production_service_backend.hpp"

#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace vulformer {

namespace detail {
template <typename Prepared, typename Commit>
class PreparedTranslatedServiceBatch final : public ProductionServicePreparedBatch {
public:
  PreparedTranslatedServiceBatch(Prepared prepared,
                                std::vector<ProductionServiceHandle> output,
                                Commit commit)
      : prepared_(std::move(prepared)), output_(std::move(output)),
        commit_(std::move(commit)) {}

  std::vector<ProductionServiceHandle> commit() override {
    if (output_.empty())
      throw std::invalid_argument("empty or consumed prepared service batch");
    // Consume the attempt even on a recoverable precommit refusal. All output
    // capacity exists before the native service can accept numerical work.
    auto output = std::exchange(output_, {});
    auto handles = commit_(std::move(prepared_));
    if (handles.size() != output.size())
      process_fatal_invariant("typed service returned invalid handle cardinality");
    static_assert(std::is_nothrow_copy_assignable_v<ProductionServiceHandle>);
    for (std::size_t index = 0; index < handles.size(); ++index)
      output[index] = {handles[index].request_id, handles[index].request_epoch};
    return output;
  }

private:
  Prepared prepared_;
  std::vector<ProductionServiceHandle> output_;
  Commit commit_;
};
} // namespace detail

// One translation owner for the input and scalar-only accepted-handle boundary.
// GPU adapters supply the native private grant; source-specific CPU-only
// adapters retain their native host admission at commitment. Neither case
// accepts numerical work during this translation/preparation entry.
template <typename Submission, typename Factory, typename Prepare, typename Commit>
std::unique_ptr<ProductionServicePreparedBatch> prepare_translated_service_batch(
    std::vector<ProductionServiceSubmission> submissions, Factory &&factory,
    Prepare &&prepare, Commit &&commit) {
  std::vector<Submission> typed_submissions;
  typed_submissions.reserve(submissions.size());
  for (auto &submission : submissions)
    typed_submissions.push_back(factory(std::move(submission)));
  std::vector<ProductionServiceHandle> output(submissions.size());
  auto prepared = prepare(std::move(typed_submissions));
  using Batch = detail::PreparedTranslatedServiceBatch<decltype(prepared),
                                                       std::decay_t<Commit>>;
  return std::make_unique<Batch>(std::move(prepared), std::move(output),
                                std::forward<Commit>(commit));
}

} // namespace vulformer
