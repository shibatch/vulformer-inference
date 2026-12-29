#include "scheduler/prefill_chunk_planner.hpp"
#include "model_utils.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {

PrefillImageLayout::PrefillImageLayout(
    int prompt_tokens, int maximum_image_rows,
    std::vector<PrefillImageRange> ranges)
    : prompt_tokens_(prompt_tokens), ranges_(std::move(ranges)) {
    if (ranges_.empty() || maximum_image_rows <= 0)
        throw std::invalid_argument("empty prefill image layout");
    int previous_end = 0;
    for (const auto& range : ranges_) {
        if (range.begin < previous_end || range.end <= range.begin ||
            range.end > prompt_tokens_ ||
            range.end - range.begin > maximum_image_rows)
            throw std::invalid_argument("invalid prefill image range");
        previous_end = range.end;
    }
}

const PrefillImageRange* PrefillImageLayout::next(int position) const noexcept {
    const auto found = std::upper_bound(
        ranges_.begin(), ranges_.end(), position,
        [](int position, const PrefillImageRange& range) {
            return position < range.end;
        });
    return found == ranges_.end() ? nullptr : &*found;
}

// --- PrefillProgress ---

void PrefillProgress::validate() const {
    request.validate();

    if (prompt_token_count < 0) {
        throw std::runtime_error("prompt_token_count must be >= 0");
    }
    if (committed_prompt_tokens < 0) {
        throw std::runtime_error("committed_prompt_tokens must be >= 0");
    }
    if (committed_prompt_tokens > prompt_token_count) {
        throw std::runtime_error("committed_prompt_tokens cannot exceed prompt_token_count");
    }
    if (images) {
        const auto* image = images->next(committed_prompt_tokens);
        if (images->prompt_tokens() != prompt_token_count ||
            (image && image->begin < committed_prompt_tokens))
            throw std::invalid_argument("prefill progress splits an image range");
    }
}

int PrefillProgress::remaining_prompt_tokens() const {
    validate();
    // Overflow/underflow protected since prompt_token_count >= committed_prompt_tokens >= 0
    return prompt_token_count - committed_prompt_tokens;
}

bool PrefillProgress::started() const {
    validate();
    return committed_prompt_tokens > 0;
}

bool PrefillProgress::complete() const {
    validate();
    return committed_prompt_tokens == prompt_token_count;
}

int PrefillProgress::image_rows_at_frontier() const noexcept {
    if (images)
        if (const auto* image = images->next(committed_prompt_tokens);
            image && image->begin == committed_prompt_tokens)
            return image->end - image->begin;
    return 0;
}

// --- PrefillChunk ---

void PrefillChunk::validate() const {
    request.validate();

    if (logical_token_begin < 0) {
        throw std::runtime_error("logical_token_begin must be >= 0");
    }
    if (token_count <= 0) {
        throw std::runtime_error("token_count must be > 0");
    }

    // Checked arithmetic for overflow-safe end calculation
    checked_token_add(logical_token_begin, token_count);
}

int PrefillChunk::logical_token_end() const {
    validate();
    return logical_token_begin + token_count;
}

// --- PrefillChunkPlannerConfig ---

void PrefillChunkPlannerConfig::validate() const {
    if (max_chunk_tokens <= 0) {
        throw std::runtime_error("max_chunk_tokens must be > 0");
    }
}

// --- plan_next_prefill_chunk ---

std::optional<PrefillChunk> plan_next_prefill_chunk(
    const PrefillProgress& progress,
    const PrefillChunkPlannerConfig& config) {

    progress.validate();
    config.validate();

    if (progress.complete()) {
        return std::nullopt;
    }

    int remaining = progress.remaining_prompt_tokens();
    int chunk_size = std::min(config.max_chunk_tokens, remaining);
    if (progress.images) {
        const int position = progress.committed_prompt_tokens;
        if (const auto* image = progress.images->next(position)) {
            if (position < image->begin) {
                chunk_size = std::min(chunk_size, image->begin - position);
            } else {
                chunk_size = image->end - image->begin;
                if (chunk_size > config.max_chunk_tokens)
                    throw std::invalid_argument("image exceeds the prefill chunk capacity");
            }
        }
    }

    PrefillChunk chunk;
    chunk.request = progress.request;
    chunk.logical_token_begin = progress.committed_prompt_tokens;
    chunk.token_count = chunk_size;

    chunk.validate();
    return chunk;
}

// --- commit_prefill_chunk ---

PrefillProgress commit_prefill_chunk(
    const PrefillProgress& progress,
    const PrefillChunk& completed_chunk) {

    progress.validate();
    completed_chunk.validate();

    if (completed_chunk.request != progress.request) {
        throw std::runtime_error("RequestId mismatch between progress and completed chunk");
    }

    if (progress.complete()) {
        throw std::runtime_error("Cannot commit chunk because prefill progress is already complete");
    }

    if (completed_chunk.logical_token_begin != progress.committed_prompt_tokens) {
        if (completed_chunk.logical_token_begin < progress.committed_prompt_tokens) {
            throw std::runtime_error("Overlap: chunk logical_token_begin is behind committed_prompt_tokens");
        } else {
            throw std::runtime_error("Gap: chunk logical_token_begin skips uncommitted tokens");
        }
    }

    int chunk_end = completed_chunk.logical_token_end();
    if (chunk_end > progress.prompt_token_count) {
        throw std::runtime_error("Chunk end exceeds total prompt token count");
    }

    if (progress.images) {
        const auto* image = progress.images->next(progress.committed_prompt_tokens);
        if (image && (image->begin == progress.committed_prompt_tokens
                          ? chunk_end != image->end
                          : chunk_end > image->begin))
            throw std::invalid_argument("prefill completion splits an image range");
    }

    PrefillProgress next_progress = progress;
    next_progress.committed_prompt_tokens = chunk_end;
    next_progress.validate();

    return next_progress;
}


void plan_prefill_cohort_chunks(
    std::span<const PrefillCohortSource> requests, PrefillChunkPlannerConfig config,
    std::span<const PrefillCohortBudget> budgets,
    std::vector<PrefillCohortChunk>& plan) {
    config.validate();
    if (!plan.empty())
        throw std::logic_error("prefill cohort plan already contains ranges");

    // Fill each entrance in order. Cycle through eligible requests
    // before reusing a frontier, including the last actual entrance of
    // the previous window. O(cohorts * requests), without token scans.
    std::vector<PrefillCohortSource> pending(requests.begin(), requests.end());
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < pending.size(); ++i)
        if (pending[i].in_previous_entrance)
            cursor = (i + 1) % pending.size();
    // Several unfinished heads may have entered before this window.
    // Inside the window, only the final member can have a remaining suffix.
    std::optional<RequestId> previous;
    for (std::size_t i = 0; i < budgets.size(); ++i) {
        int room = budgets[i].rows;
        bool successor = false;
        std::optional<RequestId> last;
        for (std::size_t n = 0; n < 2 && n < budgets[i].members && room > 0; ++n) {
            const int rows = std::min(room, config.max_chunk_tokens);
            std::optional<std::size_t> selected;
            for (std::size_t offset = 0; offset < pending.size(); ++offset) {
                const auto index = (cursor + offset) % pending.size();
                const auto& source = pending[index];
                // Only one preclaimed successor can join ordinary heads.
                if (!source.maximum_chunks || source.progress.complete() ||
                    (successor && source.follows_active_chunk) ||
                    source.progress.image_rows_at_frontier() > rows)
                    continue;
                selected = index;
                if (i ? source.progress.request != previous : !source.in_previous_entrance)
                    break;
            }
            if (!selected)
                break;
            auto& source = pending[*selected];
            const auto chunk = plan_next_prefill_chunk(source.progress, {rows}).value();
            plan.push_back({i, chunk});
            successor |= source.follows_active_chunk;
            source.follows_active_chunk = true;
            source.progress.committed_prompt_tokens = chunk.logical_token_end();
            --source.maximum_chunks;
            room -= chunk.token_count;
            last = chunk.request;
            cursor = (*selected + 1) % pending.size();
            if (!source.progress.complete())
                break;
        }
        previous = last;
    }
}

} // namespace vulformer
