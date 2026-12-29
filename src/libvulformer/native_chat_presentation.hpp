#pragma once

#include <vulformer/vulformer.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace vulformer {

struct ChatTokenLogits {
  struct Candidate {
    vulformer_token token = 0;
    float score = 0;
  };
  std::array<Candidate, 3> candidates{};
  std::size_t count = 0;
  std::size_t nonfinite_count = 0;
  std::uint64_t step = 0;
  std::uint64_t position = 0;
  vulformer_token selected = 0;
};

// Private Web presentation options. Compact logit capture uses the normal
// generation stream with at most three scores attached to a token event.
VULFORMER_API vulformer_status_t
submit_chat_with_presentation(vulformer_service *,
                              const vulformer_generation_request *,
                              vulformer_request **, bool observe_reasoning,
                              bool capture_top_logits);

VULFORMER_API std::optional<ChatTokenLogits>
chat_token_logits(const vulformer_event *);

// Apply the ordinary text-chat preparation and context budget without admission.
VULFORMER_API vulformer_status_t
measure_chat_prompt(vulformer_service *, const vulformer_generation_request *,
                    std::uint64_t &prompt_tokens);

} // namespace vulformer
