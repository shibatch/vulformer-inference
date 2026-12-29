#pragma once

#include "kv/kv_block_codec.hpp"
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

// The request transaction selects authorized, unused candidate destinations.
// This writer stages every selected plane before touching any destination.
// A compact MLA candidate uses an encoded latent K entry and an F32 rotary V
// entry in the same transaction; a nonfinite late block cannot partially
// publish an earlier token. Publication/commit remain with the request state.
struct CpuKvCandidateEntry {
    std::span<std::byte> destination;
    std::span<const float> source;
    std::optional<KvBlockFormat> format;
    int head_count = 0;
    int head_dim = 0;
};

// Prepared before an authorized CPU step. Publication uses only this bounded
// storage, so a late candidate cannot allocate or partially change pages.
class CpuKvCandidateScratch final {
public:
  void prepare(std::size_t entry_count, std::size_t encoded_bytes);
  void prepare_token_entries(std::size_t token_count,
                             std::size_t key_entry_stride_bytes,
                             std::size_t value_entry_stride_bytes);
  std::span<CpuKvCandidateEntry> entry_slots(std::size_t count);
  std::span<std::uint8_t> encoded_bytes(std::size_t count);

private:
  std::vector<CpuKvCandidateEntry> entries_;
  std::vector<std::uint8_t> encoded_;
};

void write_cpu_kv_candidate_entries(
    std::span<const CpuKvCandidateEntry> entries,
    CpuKvCandidateScratch &scratch);

} // namespace vulformer
