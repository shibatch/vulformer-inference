#pragma once

#include "request_runtime.hpp"
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

struct PrefillImageRange {
    int begin;
    int end;
};

// Immutable prompt geometry shared by admission, planning and settlement.
class PrefillImageLayout {
public:
    PrefillImageLayout(int prompt_tokens, int maximum_image_rows,
                       std::vector<PrefillImageRange> ranges);

    int prompt_tokens() const noexcept { return prompt_tokens_; }
    const PrefillImageRange* next(int position) const noexcept;

private:
    const int prompt_tokens_;
    const std::vector<PrefillImageRange> ranges_;
};

/**
 * @brief Records prompt-prefill progress for one request.
 */
struct PrefillProgress {
    RequestId request;

    int prompt_token_count = 0;
    int committed_prompt_tokens = 0;
    std::shared_ptr<const PrefillImageLayout> images = {};

    void validate() const;

    int remaining_prompt_tokens() const;
    bool started() const;
    bool complete() const;
    int image_rows_at_frontier() const noexcept;
    bool operator==(const PrefillProgress &) const = default;
};

/**
 * @brief Represents a planned contiguous prompt token chunk.
 */
struct PrefillChunk {
    RequestId request;

    int logical_token_begin = 0;
    int token_count = 0;

    void validate() const;

    int logical_token_end() const;
};

/**
 * @brief Configuration for bounding prefill chunks.
 */
struct PrefillChunkPlannerConfig {
    int max_chunk_tokens = 0;

    void validate() const;
};

/**
 * @brief Plans the next contiguous prompt chunk.
 *
 * Text chunks stop at the next image. An image is one exact logical chunk.
 * Returns std::nullopt if the prefill is already complete.
 */
std::optional<PrefillChunk> plan_next_prefill_chunk(
    const PrefillProgress& progress,
    const PrefillChunkPlannerConfig& config);

/**
 * @brief Transition that commits progress after a chunk has completed successfully.
 *
 * Returns a new PrefillProgress with updated committed_prompt_tokens.
 * Does not mutate the input progress object.
 * Throws std::runtime_error if validation fails or sequence progress is violated.
 */
PrefillProgress commit_prefill_chunk(
    const PrefillProgress& progress,
    const PrefillChunk& completed_chunk);

struct PrefillCohortBudget {
    int rows;
    std::size_t members;
};

struct PrefillCohortSource {
    PrefillProgress progress;
    bool follows_active_chunk = false;
    std::size_t maximum_chunks = std::numeric_limits<std::size_t>::max();
    bool in_previous_entrance = false;
};

struct PrefillCohortChunk {
    std::size_t cohort;
    PrefillChunk chunk;
};

// Append contiguous ranges in cohort order for the supplied, bounded window.
// Budgets have already reserved decode rows and any CPU returns.
// A second prompt can use the tail only if the first prompt finishes.
// The scheduler owns the grants and supplies frontiers in its scheduling order.
void plan_prefill_cohort_chunks(
    std::span<const PrefillCohortSource> requests, PrefillChunkPlannerConfig config,
    std::span<const PrefillCohortBudget> budgets,
    std::vector<PrefillCohortChunk>& plan);

} // namespace vulformer
