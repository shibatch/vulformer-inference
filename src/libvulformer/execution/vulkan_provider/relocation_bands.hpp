#pragma once

#include "execution/vulkan_provider/compressed_relocation_program.hpp"

#include <iterator>
#include <map>
#include <stdexcept>

namespace vulformer::relocation {

// One command points to a run of descriptors within a batch-owned table.
// Addresses are absolute, so aliases and scratch reuse share one ordering.
struct BandDispatch {
  std::uint64_t table = 0;
  std::uint32_t base = 0, records = 0, groups = 0;
};
static_assert(sizeof(BandDispatch) == 24);

// Adapted from shibatch/inplace-interval-relocation (BSL-1.0). A chain
// owns even its read-only addresses. Cut the dispatch before any overlap
// with an earlier chain. The planner already proved within-chain order.
class BandTable {
  using Index = std::uint64_t;
  std::map<Index, Index> occupied_;
  std::vector<Index> descriptors_;
  Index groups_ = 0;

public:
  std::vector<Index> data;
  std::size_t vector_records = 0;

  // Flushes are ordered by the owning batch, including around every Move.
  template <class Emit>
  void flush(Emit emit) {
    if (!groups_)
      return;
    emit(BandDispatch{0, static_cast<std::uint32_t>(data.size()),
                      static_cast<std::uint32_t>(descriptors_.size() / 4),
                      static_cast<std::uint32_t>(groups_)});
    data.insert(data.end(), descriptors_.begin(), descriptors_.end());
    groups_ = 0;
    descriptors_.clear();
    occupied_.clear();
  }

  // Address lists and four-word records together use at most six entries
  // per logical transfer. A wave has disjoint operands by construction.
  template <class Emit>
  void append(std::span<const Index> addresses, Index words, bool rotation, bool wave, Emit emit) {
    static_assert(6 * max_transfers < UINT32_MAX);
    if (!words || words > UINT32_MAX || addresses.size() < 2 ||
        addresses.size() > max_rotation_links + 1)
      throw std::logic_error("invalid relocation band descriptor");
    // Only the independent wave shader can finish an incomplete vector.
    const bool vector = (wave || words % 4 == 0) &&
        std::ranges::all_of(addresses, [](Index address) { return address % 16 == 0; });
    const auto lanes = vector ? (words + 3) / 4 : words;
    vector_records += vector;
    const auto tiles = (lanes + workgroup_units - 1) / workgroup_units;
    if (groups_ + tiles > UINT32_MAX)
      flush(emit);
    if (!wave) {
      for (auto start : addresses) {
        const auto next = occupied_.lower_bound(start);
        if ((next != occupied_.end() && next->first < start + words * 4) ||
            (next != occupied_.begin() && std::prev(next)->second > start)) {
          flush(emit);
          break;
        }
      }
      for (auto start : addresses)
        occupied_.emplace(start, start + words * 4);
    }
    // Low byte is the store count. Bit 8 preserves the old head and
    // bit 9 switches the lane offset from four to sixteen bytes.
    const Index flags = (addresses.size() - 1) | (rotation ? 256u : 0u) | (vector ? 512u : 0u);
    descriptors_.insert(descriptors_.end(), {groups_, words, data.size(), flags});
    data.insert(data.end(), addresses.begin(), addresses.end());
    groups_ += tiles;
  }
};

} // namespace vulformer::relocation
