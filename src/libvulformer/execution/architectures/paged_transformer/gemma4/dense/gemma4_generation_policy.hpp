#pragma once

#include "execution/architectures/common/generation_status.hpp"
#include "execution/architectures/common/generation_selection.hpp"
#include "execution/architectures/common/request_sampler.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_cached_model_execution.hpp"

#include <functional>
#include <set>

namespace vulformer {

struct GreedyGenerationConfig {
  std::size_t vocabulary_size = 0;
  std::size_t max_new_tokens = 0;
  std::set<std::int64_t> eos_token_ids;
  std::set<std::int64_t> suppressed_token_ids;
  GenerationLogitObserver logit_observer;
  GenerationTeacherForcing teacher_forcing;
  BasicSamplingPolicy basic_sampling;
  void validate() const;
};

struct Gemma4GenerationResult {
  std::size_t prompt_token_count = 0;
  std::vector<std::int64_t> generated_token_ids;
  GreedyGenerationStopReason stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
  std::size_t prefill_job_count = 0;
  std::size_t decode_job_count = 0;
  std::size_t committed_tokens_before_release = 0;
};

using Gemma4StepTensorFactory =
    std::function<Gemma4CachedStepTensors(int rows, int committed_tokens)>;

} // namespace vulformer
