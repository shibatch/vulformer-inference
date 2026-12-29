#pragma once

#include <cstdint>

namespace vulformer {

enum class AttentionScoreTransform {
    None,
    Softcap
};

inline constexpr std::uint64_t kPagedKvStableSummaryAlgebraIdentity =
    0x504147454154544eULL;
inline constexpr std::uint64_t kPagedKvStableSummaryAlgebraRevision = 1;

} // namespace vulformer
