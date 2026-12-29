#include "execution/vulkan_provider/vulkan_kv_range_movement.hpp"

#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"
#include "execution/vulkan_provider/vulkan_reverse_exchange.hpp"
#include "execution/vulkan_provider/vulkan_rotation.hpp"

#include <algorithm>
#include <numeric>
#include <optional>
#include <queue>
#include <tuple>
#include <utility>

namespace vulformer {
namespace {
// Vulkan buffer-copy offsets and lengths are multiples of a four-byte word.
constexpr std::size_t transfer_word_bytes = sizeof(std::uint32_t);
using Address = std::pair<std::uint32_t, std::uint64_t>;
Address address(VulkanKvPageLocation location) {
  return {location.buffer_id, location.byte_offset};
}
std::uint64_t range_end(VulkanKvPageLocation first, std::size_t bytes) {
  const auto range = bytes::try_byte_range(first.byte_offset, bytes);
  if (!range)
    throw std::overflow_error("VRAM relocation range overflows");
  return range.value().end();
}
bool overlap(VulkanKvPageLocation a, std::size_t a_bytes,
             VulkanKvPageLocation b, std::size_t b_bytes) {
  return a.buffer_id == b.buffer_id &&
         a.byte_offset < range_end(b, b_bytes) &&
         b.byte_offset < range_end(a, a_bytes);
}
std::vector<std::size_t> sorted_indices(
    std::span<const VulkanKvRangeRelocation> moves, bool destination) {
  std::vector<std::size_t> order(moves.size());
  std::iota(order.begin(), order.end(), 0);
  const auto first = [&](std::size_t i) {
    return destination ? moves[i].destination : moves[i].source;
  };
  std::sort(order.begin(), order.end(), [&](auto a, auto b) {
    return address(first(a)) < address(first(b));
  });
  for (std::size_t i = 1; i < order.size(); ++i)
    if (overlap(first(order[i - 1]), moves[order[i - 1]].bytes,
                first(order[i]), moves[order[i]].bytes))
      throw std::invalid_argument(destination
          ? "VRAM relocation destinations overlap"
          : "VRAM relocation sources overlap");
  return order;
}

// With two disjoint interval families, enumerate only actual intersections.
template <class Visit>
void for_each_relocation_dependency(std::span<const VulkanKvRangeRelocation> moves,
                                    Visit &&visit) {
  const auto sources = sorted_indices(moves, false);
  const auto destinations = sorted_indices(moves, true);
  auto reader = sources.begin();
  auto writer = destinations.begin();
  while (reader != sources.end() && writer != destinations.end()) {
    const auto &source = moves[*reader];
    const auto &destination = moves[*writer];
    const auto source_end = range_end(source.source, source.bytes);
    const auto destination_end = range_end(destination.destination, destination.bytes);
    if (overlap(source.source, source.bytes, destination.destination, destination.bytes))
      visit(*reader, *writer);
    if (Address{source.source.buffer_id, source_end} <=
        Address{destination.destination.buffer_id, destination_end})
      ++reader;
    else
      ++writer;
  }
}

void merge_physical_ranges(std::vector<VulkanKvMovementRegion> &physical) {
  std::ranges::sort(physical, {}, [](const auto &range) {
    return address(range.first);
  });
  std::size_t count = 0;
  for (const auto range : physical) {
    if (count && physical[count - 1].first.buffer_id == range.first.buffer_id) {
      auto &previous = physical[count - 1];
      const auto previous_end = range_end(previous.first, previous.bytes);
      if (range.first.byte_offset <= previous_end) {
        previous.bytes = std::max(previous_end, range_end(range.first, range.bytes))
                         - previous.first.byte_offset;
        continue;
      }
    }
    physical[count++] = range;
  }
  physical.resize(count);
}

// Form the exact union of moving endpoints without filling unowned gaps.
std::vector<VulkanKvMovementRegion> participating_ranges(
    std::span<const VulkanKvRangeRelocation> moves,
    std::span<const VulkanKvMovementRegion> extra = {}) {
  std::vector<VulkanKvMovementRegion> physical(extra.begin(), extra.end());
  for (const auto &move : moves)
    if (move.source != move.destination) {
      physical.push_back({move.source, move.bytes});
      physical.push_back({move.destination, move.bytes});
    }
  merge_physical_ranges(physical);
  return physical;
}

// A tape concatenates only participating physical intervals. Untouched KV,
// stable workspaces and other backing contents never enter a rotation.
// For R live boundaries and M participating bytes, recursive stable
// partition uses O(R log^2(R+1)) metadata work and at most O(M log^2(R+1))
// copied bytes. Each reversal splits at physical extent boundaries.
class RangePermutation {
public:
  explicit RangePermutation(std::span<const VulkanKvRangeRelocation> moves)
      : moves_(moves) {
    const auto ranges = participating_ranges(moves_);
    tape_.reserve(ranges.size());
    for (const auto &range : ranges) {
      tape_.push_back({range.first, range.bytes, tape_bytes_});
      const auto total = checked::try_add(tape_bytes_, range.bytes);
      if (!total)
        throw std::overflow_error("VRAM relocation tape capacity overflows");
      tape_bytes_ = total.value();
    }
    const auto initial = layout(false);
    const auto target = layout(true);
    std::vector<std::size_t> free_cuts{0};
    const auto collect = [&](const auto &layout) {
      std::size_t free = 0;
      for (const auto &item : layout)
        if (item.id == moves_.size()) {
          free += item.bytes;
          free_cuts.push_back(free);
        }
      return free;
    };
    if (collect(initial) != collect(target))
      throw std::logic_error("VRAM relocation filler capacities differ");
    std::sort(free_cuts.begin(), free_cuts.end());
    free_cuts.erase(std::unique(free_cuts.begin(), free_cuts.end()), free_cuts.end());
    sizes_.reserve(moves_.size() + free_cuts.size());
    for (const auto &move : moves_)
      sizes_.push_back(move.bytes);
    for (std::size_t i = 1; i < free_cuts.size(); ++i)
      sizes_.push_back(free_cuts[i] - free_cuts[i - 1]);
    const auto expand = [&](const auto &layout) {
      std::vector<std::size_t> ids;
      std::size_t cut = 1;
      for (const auto &item : layout) {
        if (item.id != moves_.size()) {
          ids.push_back(item.id);
          continue;
        }
        auto remaining = item.bytes;
        while (remaining) {
          const auto bytes = free_cuts[cut] - free_cuts[cut - 1];
          if (bytes > remaining)
            throw std::logic_error("VRAM relocation filler boundary was lost");
          ids.push_back(moves_.size() + cut - 1);
          remaining -= bytes;
          ++cut;
        }
      }
      return ids;
    };
    order_ = expand(initial);
    const auto target_ids = expand(target);
    if (order_.size() != target_ids.size() || order_.size() != sizes_.size())
      throw std::logic_error("VRAM relocation block inventories differ");
    ranks_.resize(order_.size());
    for (std::size_t i = 0; i < target_ids.size(); ++i)
      ranks_[target_ids[i]] = i;
    result_.uses_range_permutation = true;
  }

  VulkanKvRangeCopyPlan plan() {
    sort(0, order_.size(), 0, 0, order_.size());
    for (std::size_t i = 0; i < order_.size(); ++i)
      if (ranks_[order_[i]] != i)
        throw std::logic_error("VRAM relocation left an unsorted block");
    return std::move(result_);
  }

private:
  struct TapeRange {
    VulkanKvPageLocation first;
    std::size_t bytes, begin;
  };
  struct Item { std::size_t id, bytes; };
  struct Partition { std::size_t low_end, low_bytes, total_bytes; };

  std::size_t tape_offset(VulkanKvPageLocation location) const {
    auto next = std::upper_bound(tape_.begin(), tape_.end(), address(location),
        [](const auto &key, const auto &range) { return key < address(range.first); });
    if (next == tape_.begin())
      throw std::logic_error("VRAM relocation address precedes its tape");
    const auto &range = *std::prev(next);
    if (range.first.buffer_id != location.buffer_id ||
        location.byte_offset - range.first.byte_offset >= range.bytes)
      throw std::logic_error("VRAM relocation address is outside its tape");
    return range.begin + location.byte_offset - range.first.byte_offset;
  }
  std::vector<Item> layout(bool destination) const {
    const auto indices = sorted_indices(moves_, destination);
    std::vector<Item> result;
    std::size_t next = 0;
    for (const auto index : indices) {
      const auto &move = moves_[index];
      const auto begin = tape_offset(destination ? move.destination : move.source);
      if (next < begin)
        result.push_back({moves_.size(), begin - next});
      result.push_back({index, move.bytes});
      next = begin + move.bytes;
    }
    if (next < tape_bytes_)
      result.push_back({moves_.size(), tape_bytes_ - next});
    return result;
  }
  std::pair<VulkanKvPageLocation, std::size_t> physical_at(std::size_t offset) const {
    auto after = std::upper_bound(tape_.begin(), tape_.end(), offset,
        [](std::size_t key, const auto &range) { return key < range.begin; });
    if (after == tape_.begin())
      throw std::logic_error("VRAM relocation tape position precedes its ranges");
    const auto &range = *std::prev(after);
    const auto within = offset - range.begin;
    if (within >= range.bytes)
      throw std::logic_error("VRAM relocation tape position exceeds capacity");
    return {{range.first.buffer_id, range.first.byte_offset + within},
             range.bytes - within};
  }
  // Pair mirrored, disjoint physical slices. One shader swaps each pair.
  void reverse(std::size_t start, std::size_t bytes) {
    auto pairs = bytes / (2 * transfer_word_bytes) * transfer_word_bytes;
    auto end = start + bytes;
    while (pairs) {
      const auto [left, forward] = physical_at(start);
      const auto [last, unused] = physical_at(end - transfer_word_bytes);
      const auto after = std::upper_bound(tape_.begin(), tape_.end(), end-transfer_word_bytes,
          [](auto pos, const auto &range){ return pos < range.begin; });
      const auto count = std::min({pairs, forward, end - std::prev(after)->begin});
      auto right = last;
      right.byte_offset -= count - transfer_word_bytes;
      result_.copies.push_back({left, right, count, false, false, true});
      start += count;
      end -= count;
      pairs -= count;
    }
  }
  void rotate(std::size_t first, std::size_t left, std::size_t right) {
    if (!left || !right) return;
    ++result_.rotations;
    const auto [location, available] = physical_at(first);
    if (left + right <= available && left + right <= vulkan_rotation_max_payload_bytes) {
      result_.copies.push_back({location, location, left + right, false, false, false, left});
      return;
    }
    reverse(first, left);
    reverse(first + left, right);
    reverse(first, left + right);
  }
  Partition partition(std::size_t first, std::size_t end, std::size_t begin,
                      std::size_t pivot) {
    if (end - first == 1) {
      const auto bytes = sizes_[order_[first]];
      const bool low = ranks_[order_[first]] < pivot;
      return {first + (low ? 1 : 0), low ? bytes : 0, bytes};
    }
    const auto middle = first + (end - first) / 2;
    const auto a = partition(first, middle, begin, pivot);
    const auto b = partition(middle, end, begin + a.total_bytes, pivot);
    rotate(begin + a.low_bytes, a.total_bytes - a.low_bytes, b.low_bytes);
    std::rotate(order_.begin() + a.low_end, order_.begin() + middle,
                order_.begin() + b.low_end);
    return {a.low_end + b.low_end - middle, a.low_bytes + b.low_bytes,
             a.total_bytes + b.total_bytes};
  }
  void sort(std::size_t first, std::size_t end, std::size_t begin,
            std::size_t rank_first, std::size_t rank_end) {
    if (end - first < 2)
      return;
    const auto pivot = rank_first + (rank_end - rank_first) / 2;
    const auto split = partition(first, end, begin, pivot);
    if (split.low_end - first != pivot - rank_first)
      throw std::logic_error("VRAM relocation partition lost a block");
    sort(first, split.low_end, begin, rank_first, pivot);
    sort(split.low_end, end, begin + split.low_bytes, pivot, rank_end);
  }
  std::span<const VulkanKvRangeRelocation> moves_;
  std::size_t tape_bytes_ = 0;
  std::vector<TapeRange> tape_;
  std::vector<std::size_t> sizes_, ranks_, order_;
  VulkanKvRangeCopyPlan result_;
};
} // namespace

// Scratch placement is independent of dependencies. Keep the copies in
// the original order, replacing a save or restore with adjacent fragments.
// For C records, S scratch ranges and F output fragments, this costs
// O(S + C log(S+1) + F) with no device work.
std::vector<VulkanKvRangeCopy> split_vulkan_kv_scratch_copies(
    std::span<const VulkanKvRangeCopy> copies,
    std::span<const std::size_t> scratch_region_bytes) {
  std::vector<std::size_t> ends;
  ends.reserve(scratch_region_bytes.size());
  std::size_t total = 0;
  for (const auto size : scratch_region_bytes) {
    if (!size || size % transfer_word_bytes)
      throw std::invalid_argument("invalid relocation scratch region extent");
    total = checked::try_add(total, size).value();
    ends.push_back(total);
  }
  std::vector<VulkanKvRangeCopy> result;
  result.reserve(copies.size());
  for (const auto &copy : copies) {
    if (copy.host_transfer ||
        (!copy.source_is_scratch && !copy.destination_is_scratch)) {
      result.push_back(copy);
      continue;
    }
    if ((copy.source_is_scratch && copy.destination_is_scratch) ||
        copy.reverse_exchange || copy.rotation_left_bytes)
      throw std::logic_error("relocation scratch may only save or restore a source");
    const auto logical = copy.source_is_scratch ? copy.source : copy.destination;
    if (range_end(logical, copy.bytes) > total)
      throw std::logic_error("relocation copy exceeds its scratch regions");
    auto region = std::upper_bound(ends.begin(), ends.end(), logical.byte_offset);
    std::size_t copied = 0;
    while (copied < copy.bytes) {
      const auto index = static_cast<std::size_t>(region - ends.begin());
      const auto scratch_begin = index ? ends[index - 1] : 0;
      const auto position = logical.byte_offset + copied;
      auto fragment = copy;
      fragment.bytes = std::min(copy.bytes - copied, *region - position);
      auto &scratch = copy.source_is_scratch ? fragment.source : fragment.destination;
      auto &data = copy.source_is_scratch ? fragment.destination : fragment.source;
      scratch = {checked::try_narrow<std::uint32_t>(index).value(),
                 position - scratch_begin};
      data.byte_offset += copied;
      result.push_back(fragment);
      copied += fragment.bytes;
      ++region;
    }
  }
  return result;
}

// Validate the compiled footprint before it becomes physical commands.
bool vulkan_kv_copy_plan_uses_declared_ranges(
    std::span<const VulkanKvRangeRelocation> moves,
    std::span<const VulkanKvRangeCopy> copies, std::size_t scratch_bytes,
    std::span<const VulkanKvMovementRegion> disposable_workspaces,
    std::size_t host_scratch_bytes) {
  const auto allowed = participating_ranges(moves, disposable_workspaces);
  // For M move extents and C copy operations, O(M log(M+1) + C log(M+1)).
  // Rotation and exchange operations use both declared endpoints. The
  // device compiler separately validates the dedicated rotation scratch.
  // A single lookup finds the last extent that could contain this endpoint.
  const auto contains = [&](VulkanKvPageLocation first, std::size_t bytes,
                            bool scratch, bool host) {
    if (!bytes)
      return false;
    const auto end = range_end(first, bytes);
    if (scratch)
      return host ? first.buffer_id == 0 && end <= host_scratch_bytes
                  : end <= scratch_bytes;
    const auto after = std::ranges::upper_bound(
        allowed, address(first), {}, [](const auto &range) {
          return address(range.first);
        });
    if (after == allowed.begin())
      return false;
    const auto &range = *std::prev(after);
    return range.first.buffer_id == first.buffer_id &&
           end <= range_end(range.first, range.bytes);
  };
  return std::ranges::all_of(copies, [&](const auto &copy) {
    if (copy.host_transfer &&
        (copy.source_is_scratch == copy.destination_is_scratch ||
         copy.reverse_exchange || copy.rotation_left_bytes))
      return false;
    return contains(copy.source, copy.bytes, copy.source_is_scratch, copy.host_transfer) &&
           contains(copy.destination, copy.bytes, copy.destination_is_scratch,
                    copy.host_transfer);
  });
}

void append_vulkan_kv_range(std::vector<VulkanKvRangeRelocation>& ranges,
                            VulkanKvRangeRelocation next) {
  if (!ranges.empty()) {
    auto& last = ranges.back();
    if (last.source.buffer_id == next.source.buffer_id &&
        last.destination.buffer_id == next.destination.buffer_id &&
        range_end(last.source, last.bytes) == next.source.byte_offset &&
        range_end(last.destination, last.bytes) == next.destination.byte_offset) {
      const auto combined = checked::try_add(last.bytes, next.bytes);
      if (!combined)
        throw std::overflow_error("VRAM relocation run size overflows");
      last.bytes = combined.value();
      return;
    }
  }
  ranges.push_back(next);
}

std::vector<VulkanKvRangeRelocation> normalize_vulkan_kv_ranges(
    std::span<const VulkanKvRangeRelocation> requested, std::size_t unit) {
  if (!unit)
    throw std::invalid_argument("VRAM relocation requires a positive transfer unit");
  for (const auto &move : requested) {
    if (!move.bytes || move.bytes % unit ||
        move.source.byte_offset % unit ||
        move.destination.byte_offset % unit)
      throw std::invalid_argument("VRAM relocation has invalid copy alignment");
    range_end(move.source, move.bytes);
    range_end(move.destination, move.bytes);
  }
  // Validate identity moves too: their live contents remain obstacles.
  const auto source_order = sorted_indices(requested, false);
  sorted_indices(requested, true);
  std::vector<VulkanKvRangeRelocation> moves;
  for (const auto index : source_order) {
    const auto &move = requested[index];
    if (move.source == move.destination)
      continue;
    append_vulkan_kv_range(moves, move);
  }
  return moves;
}

namespace {

// This inventory owns only extents supplied by the movement grant or already
// read by its program. A returned slice is available to later saves within
// this movement. Each stage consumes at most one contiguous logical slice.
class CycleCutScratch {
  static bool smaller(const VulkanKvMovementRegion &a,
                      const VulkanKvMovementRegion &b) {
    return a.bytes < b.bytes ||
           (a.bytes == b.bytes && address(a.first) > address(b.first));
  }
  using Regions = std::priority_queue<VulkanKvMovementRegion,
      std::vector<VulkanKvMovementRegion>, decltype(&smaller)>;

public:
  CycleCutScratch(std::span<const VulkanKvRangeRelocation> requested,
                  std::size_t device_capacity, const VulkanKvMovementReuse *reuse);
  void source_read(const VulkanKvRangeRelocation &move);
  VulkanKvRangeCopyPlan cut(std::span<const VulkanKvRangeRelocation> component);

private:
  std::size_t device_capacity_;
  bool recycle_;
  std::vector<VulkanKvMovementRegion> protected_;
  Regions reclaimed_{smaller};
};

VulkanKvRangeCopyPlan plan_range_copies(
    std::span<const VulkanKvRangeRelocation> requested, std::size_t scratch_bytes,
    std::vector<VulkanKvRangeRelocation> *diagnostic_extents,
    CycleCutScratch *cycle_scratch) {
  if (!scratch_bytes || scratch_bytes % transfer_word_bytes)
    throw std::invalid_argument("VRAM movement scratch has invalid copy alignment");
  const auto moves = normalize_vulkan_kv_ranges(requested, transfer_word_bytes);
  // Opt-in replay captures the same normalized intervals used below, never
  // the potentially much larger logical-page mapping or physical payload.
  if (diagnostic_extents)
    *diagnostic_extents = moves;
  if (moves.empty())
    return {};
  // A destination follows every reader of the old bytes it overwrites.
  // Build only actual overlaps between the two disjoint interval families.
  std::vector<std::vector<std::size_t>> dependents(moves.size());
  std::vector<std::size_t> blocked_by(moves.size(), 0), ready;
  for_each_relocation_dependency(moves, [&](std::size_t source, std::size_t destination) {
    dependents[source].push_back(destination);
    ++blocked_by[destination];
  });
  // Preserve the original ready/release ordering for the normal plan.
  for (auto &writers : dependents)
    std::ranges::sort(writers);
  for (std::size_t i = 0; i < moves.size(); ++i)
    if (!blocked_by[i])
      ready.push_back(i);
  VulkanKvRangeCopyPlan result;
  result.moving_extents = moves.size();
  std::vector<bool> done(moves.size(), false);
  std::size_t remaining = moves.size();
  const auto release_readers = [&](std::size_t index) {
    for (const auto next : dependents[index]) {
      if (!blocked_by[next])
        throw std::logic_error("VRAM relocation dependency count underflows");
      if (!--blocked_by[next])
        ready.push_back(next);
    }
    dependents[index].clear();
  };
  const auto emit_ready = [&](std::optional<std::size_t> &saved) {
    while (!ready.empty()) {
      const auto index = ready.back();
      ready.pop_back();
      if (done[index])
        throw std::logic_error("VRAM relocation repeats a completed move");
      const auto &move = moves[index];
      result.copies.push_back({saved == index ? VulkanKvPageLocation{} : move.source,
                               move.destination, move.bytes, saved == index, false});
      if (saved == index)
        saved.reset();
      done[index] = true;
      --remaining;
      release_readers(index);
      if (cycle_scratch)
        cycle_scratch->source_read(move);
    }
  };
  std::optional<std::size_t> saved;
  emit_ready(saved);
  if (!remaining)
    return result;
  // An isolated overlapping copy has memmove order. Vulkan requires each
  // individual device copy to be disjoint, so stage only overlapping chunks.
  for (std::size_t i = 0; i < moves.size(); ++i) {
    if (done[i] || blocked_by[i] != 1 || dependents[i].size() != 1 ||
        dependents[i].front() != i)
      continue;
    const auto &move = moves[i];
    const auto from = move.source.byte_offset;
    const auto to = move.destination.byte_offset;
    const bool backwards = to > from;
    // Reverse the two sides and their union. Only the source/destination
    // union is touched. The narrow side contains disposable source-only or
    // destination-only words. This move has no outside dependency.
    const auto reverse_words = [&](std::uint64_t begin, std::uint64_t bytes) {
      const auto half = bytes / (2 * transfer_word_bytes) * transfer_word_bytes;
      if (half)
        result.copies.push_back({{move.source.buffer_id, begin},
                                 {move.source.buffer_id, begin + bytes - half},
                                 static_cast<std::size_t>(half), false, false, true});
    };
    const auto begin = std::min(from, to);
    const auto middle = backwards ? from + move.bytes : from;
    const auto end = std::max(from, to) + move.bytes;
    if (end - begin <= vulkan_rotation_max_payload_bytes) {
      const VulkanKvPageLocation first{move.source.buffer_id, begin};
      result.copies.push_back({first, first, static_cast<std::size_t>(end - begin),
                               false, false, false, static_cast<std::size_t>(middle - begin)});
    } else {
      reverse_words(begin, middle - begin);
      reverse_words(middle, end - middle);
      reverse_words(begin, end - begin);
    }
    ++result.isolated_shifts;
    done[i] = true;
    --remaining;
    if (cycle_scratch)
      cycle_scratch->source_read(move);
  }
  // An unrelated large/unequal component must not promote ordinary page
  // cycles to whole-tape rotations. Each eligible vertex has one remaining
  // reader and one dependent; a closed walk therefore has no outside edges.
  // Visit each eligible vertex once, without recursive SCC discovery or any
  // expansion into bytes/alignment units. Non-closed walks stay complex.
  std::vector<bool> examined(moves.size(), false);
  const auto simple = [&](std::size_t i) {
    return !done[i] && blocked_by[i] == 1 && dependents[i].size() == 1;
  };
  for (std::size_t i = 0; i < moves.size(); ++i) {
    if (examined[i] || !simple(i))
      continue;
    auto cursor = i;
    auto smallest = i;
    do {
      examined[cursor] = true;
      const auto next = dependents[cursor].front();
      if (moves[cursor].bytes < moves[smallest].bytes)
        smallest = cursor;
      cursor = next;
    } while (cursor != i && !examined[cursor] && simple(cursor));
    if (cursor != i)
      continue;
    if (moves[smallest].bytes > scratch_bytes)
      continue;
    // Saving one whole source breaks even a cycle of partial overlaps.
    result.copies.push_back({moves[smallest].source, {}, moves[smallest].bytes, false, true});
    ++result.scratch_stages;
    saved = smallest;
    release_readers(smallest);
    emit_ready(saved);
    if (saved)
      throw std::logic_error("VRAM relocation cycle retained scratch");
  }
  if (!remaining)
    return result;
  // Only mutually dependent readers need to be permuted together. Visit
  // strongly connected components in dependency order (Kosaraju). Explicit
  // stacks keep host stack usage independent of the number of extents.
  std::vector<std::vector<std::size_t>> incoming(moves.size());
  for (std::size_t i = 0; i < moves.size(); ++i)
    if (!done[i])
      for (auto j : dependents[i])
        if (!done[j])
          incoming[j].push_back(i);
  auto visited = done;
  std::vector<std::size_t> finished;
  std::vector<std::pair<std::size_t, std::size_t>> stack;
  for (std::size_t root = 0; root < moves.size(); ++root) {
    if (visited[root]) continue;
    stack.emplace_back(root, 0);
    visited[root] = true;
    while (!stack.empty()) {
      auto &[node, edge] = stack.back();
      if (edge == dependents[node].size()) {
        finished.push_back(node);
        stack.pop_back();
      } else {
        const auto next = dependents[node][edge++];
        if (!visited[next]) {
          visited[next] = true;
          stack.emplace_back(next, 0);
        }
      }
    }
  }
  std::vector<std::size_t> pending;
  std::vector<VulkanKvRangeRelocation> component;
  for (auto it = finished.rbegin(); it != finished.rend(); ++it) {
    if (done[*it]) continue;
    component.clear();
    done[*it] = true;
    pending.push_back(*it);
    while (!pending.empty()) {
      const auto node = pending.back();
      pending.pop_back();
      component.push_back(moves[node]);
      for (auto pred : incoming[node])
        if (!done[pred]) {
          done[pred] = true;
          pending.push_back(pred);
        }
    }
    // Replanning a proper component removes its external dependencies and
    // exposes direct, directional and simple-cycle copies. One indivisible
    // residual component still requires the general rotation algorithm.
    auto part = component.size() != remaining
        ? plan_range_copies(component, scratch_bytes, nullptr, cycle_scratch)
        : cycle_scratch ? cycle_scratch->cut(component)
                        : RangePermutation(component).plan();
    result.uses_range_permutation |= part.uses_range_permutation;
    result.rotations += part.rotations;
    result.rotation_copies += part.uses_range_permutation &&
                              component.size() == remaining
        ? part.copies.size() : part.rotation_copies;
    result.isolated_shifts += part.isolated_shifts;
    result.scratch_stages += part.scratch_stages;
    result.reused_range_stages += part.reused_range_stages;
    result.peak_staged_bytes = std::max(result.peak_staged_bytes, part.peak_staged_bytes);
    result.peak_reused_range_bytes =
        std::max(result.peak_reused_range_bytes, part.peak_reused_range_bytes);
    result.host_stages += part.host_stages;
    result.host_staged_bytes =
        checked::try_add(result.host_staged_bytes, part.host_staged_bytes).value();
    result.host_scratch_bytes = std::max(result.host_scratch_bytes, part.host_scratch_bytes);
    result.copies.insert(result.copies.end(), part.copies.begin(), part.copies.end());
  }
  return result;
}

VulkanKvMovementCost estimate_movement(
    const VulkanKvRangeCopyPlan &plan, std::span<const std::size_t> regions,
    bool shader_int64) {
  VulkanKvMovementCost cost;
  const auto writes = [&](std::size_t bytes) {
    cost.written_bytes = checked::try_add(cost.written_bytes, bytes).value();
  };
  const auto exchange = [&](std::size_t bytes) {
    cost.commands += for_each_vulkan_reverse_exchange_window(
        0, 0, bytes, [](const auto &, std::uint32_t) {});
    writes(checked::try_multiply(bytes, std::size_t{2}).value());
  };
  for (const auto &copy : split_vulkan_kv_scratch_copies(plan.copies, regions)) {
    if (copy.reverse_exchange) {
      exchange(copy.bytes);
    } else if (copy.rotation_left_bytes &&
               (!shader_int64 || regions.empty() ||
                copy.bytes > vulkan_rotation_max_payload_bytes)) {
      for_each_vulkan_rotation_reversal(copy.bytes, copy.rotation_left_bytes,
          [&](std::size_t, std::size_t, std::size_t half) { exchange(half); });
    } else {
      ++cost.commands;
      writes(copy.bytes);
      if (copy.rotation_left_bytes) {
        const auto rotation = vulkan_rotation_geometry(
            copy.bytes, copy.rotation_left_bytes, regions.front());
        cost.commands += rotation.chunks > 1;
        writes(vulkan_rotation_head_bytes(rotation));
      }
    }
  }
  return cost;
}

// Cut only at an actual source/destination overlap boundary. For disjoint
// input intervals this adds O(R) fragments, independent of the byte lengths.
std::vector<VulkanKvRangeRelocation> split_relocation_overlaps(
    std::span<const VulkanKvRangeRelocation> moves) {
  std::vector<std::vector<std::size_t>> cuts(moves.size());
  for_each_relocation_dependency(moves, [&](std::size_t reader, std::size_t writer) {
    const auto &source = moves[reader];
    const auto &destination = moves[writer];
    const auto first = std::max(source.source.byte_offset, destination.destination.byte_offset);
    const auto last = std::min(range_end(source.source, source.bytes),
                               range_end(destination.destination, destination.bytes));
    cuts[reader].push_back(first - source.source.byte_offset);
    cuts[reader].push_back(last - source.source.byte_offset);
    cuts[writer].push_back(first - destination.destination.byte_offset);
    cuts[writer].push_back(last - destination.destination.byte_offset);
  });
  std::vector<VulkanKvRangeRelocation> split;
  for (std::size_t index = 0; index < moves.size(); ++index) {
    const auto &move = moves[index];
    auto &points = cuts[index];
    points.push_back(move.bytes);
    std::ranges::sort(points);
    std::size_t start = 0;
    for (auto end : points) {
      if (start == end)
        continue;
      split.push_back({{move.source.buffer_id, move.source.byte_offset + start},
                       {move.destination.buffer_id, move.destination.byte_offset + start},
                       end - start});
      start = end;
    }
  }
  return split;
}

void append_staged_copy(VulkanKvRangeCopyPlan &plan, VulkanKvRangeCopy next) {
  const auto merge = [](VulkanKvRangeCopy &first, const VulkanKvRangeCopy &second) {
    if (first.source.buffer_id != second.source.buffer_id ||
        first.destination.buffer_id != second.destination.buffer_id ||
        first.source_is_scratch != second.source_is_scratch ||
        first.destination_is_scratch != second.destination_is_scratch ||
        range_end(first.source, first.bytes) != second.source.byte_offset ||
        range_end(first.destination, first.bytes) != second.destination.byte_offset)
      return false;
    const auto combined = checked::try_add(first.bytes, second.bytes).value();
    if (first.source_is_scratch == first.destination_is_scratch &&
        overlap(first.source, combined, first.destination, combined))
      return false;
    first.bytes = combined;
    return true;
  };
  if (!plan.copies.empty()) {
    if (merge(plan.copies.back(), next))
      return;
    if (merge(next, plan.copies.back())) {
      plan.copies.back() = next;
      return;
    }
  }
  plan.copies.push_back(next);
}

// Direction preserves an overlapping move as a sequence of disjoint
// transfers. Callers bound the number before emitting any copies.
void append_directional_shift(VulkanKvRangeCopyPlan &plan,
                              const VulkanKvRangeRelocation &move,
                              std::size_t gap) {
  const bool backwards = move.destination.byte_offset > move.source.byte_offset;
  for (std::size_t consumed = 0; consumed < move.bytes;) {
    const auto bytes = std::min(gap, move.bytes - consumed);
    const auto offset = backwards ? move.bytes - consumed - bytes : consumed;
    append_staged_copy(plan,
        {{move.source.buffer_id, move.source.byte_offset + offset},
         {move.destination.buffer_id, move.destination.byte_offset + offset}, bytes});
    consumed += bytes;
  }
}

// Offer only aligned bytes outside the target. A source becomes available to
// this private program after its old contents have been read. Its original
// ownership prevents unrelated allocation until the movement publishes.
template <class Offer>
void offer_reusable_ranges(VulkanKvMovementRegion region,
                           std::span<const VulkanKvMovementRegion> protected_ranges,
                           Offer &&offer) {
  auto first = region.first;
  const auto end = range_end(first, region.bytes);
  auto next = std::ranges::lower_bound(protected_ranges, address(first), {},
      [](const auto &entry) { return address(entry.first); });
  if (next != protected_ranges.begin() &&
      overlap(std::prev(next)->first, std::prev(next)->bytes, first, region.bytes))
    --next;
  const auto emit = [&](std::uint64_t before) {
    const auto padding = (transfer_word_bytes - first.byte_offset % transfer_word_bytes) % transfer_word_bytes;
    if (first.byte_offset >= before || padding >= before - first.byte_offset)
      return;
    const auto begin = first.byte_offset + padding;
    const auto count = (before - begin) / transfer_word_bytes * transfer_word_bytes;
    if (count)
      offer(VulkanKvMovementRegion{{first.buffer_id, begin},
                                   checked::try_narrow<std::size_t>(count).value()});
  };
  for (; next != protected_ranges.end() && next->first.buffer_id == first.buffer_id &&
                                    next->first.byte_offset < end; ++next) {
    emit(next->first.byte_offset);
    first.byte_offset = range_end(next->first, next->bytes);
  }
  emit(end);
}

CycleCutScratch::CycleCutScratch(
    std::span<const VulkanKvRangeRelocation> requested,
    std::size_t device_capacity, const VulkanKvMovementReuse *reuse)
    : device_capacity_(device_capacity), recycle_(reuse != nullptr) {
  if (!reuse)
    return;
  protected_.assign(reuse->protected_destinations.begin(),
                    reuse->protected_destinations.end());
  for (const auto &move : requested)
    protected_.push_back({move.destination, move.bytes});
  merge_physical_ranges(protected_);
  for (const auto &region : reuse->disposable_workspaces)
    offer_reusable_ranges(region, protected_, [&](const auto &available) {
      reclaimed_.push(available);
    });
}

void CycleCutScratch::source_read(const VulkanKvRangeRelocation &move) {
  if (recycle_)
    offer_reusable_ranges({move.source, move.bytes}, protected_,
        [&](const auto &available) { reclaimed_.push(available); });
}

VulkanKvRangeCopyPlan CycleCutScratch::cut(
    std::span<const VulkanKvRangeRelocation> component) {
  // Two disjoint interval families give O(R) boundary fragments and edges.
  // Release each original reader once, and use keyed queues to pick work or
  // a small cut without another SCC search after each save.
  const auto moves = split_relocation_overlaps(component);
  std::vector<std::vector<std::size_t>> writers(moves.size());
  std::vector<std::size_t> blocked(moves.size()), directional_gap(moves.size());
  // A large self-overlap can use the same directional copies as the GPU
  // staging planner. Budget the additional commands once for the entire
  // component. Even one-word shifts cannot expand this schedule by bytes.
  std::size_t directional_budget = moves.size();
  for_each_relocation_dependency(moves, [&](std::size_t reader, std::size_t writer) {
    if (reader == writer) {
      const auto &move = moves[reader];
      const auto from = move.source.byte_offset;
      const auto to = move.destination.byte_offset;
      const auto gap = checked::try_narrow<std::size_t>(
          from < to ? to - from : from - to).value();
      const auto extra_commands = (move.bytes - 1) / gap;
      if (extra_commands <= directional_budget) {
        directional_budget -= extra_commands;
        directional_gap[reader] = gap;
        return;
      }
    }
    writers[reader].push_back(writer);
    ++blocked[writer];
  });
  const auto later_destination = [&](auto a, auto b) {
    return address(moves[a].destination) > address(moves[b].destination);
  };
  const auto larger_source = [&](auto a, auto b) {
    return std::tuple{moves[a].bytes, address(moves[a].source)} >
           std::tuple{moves[b].bytes, address(moves[b].source)};
  };
  std::priority_queue<std::size_t, std::vector<std::size_t>,
                      decltype(later_destination)> ready(later_destination);
  std::priority_queue<std::size_t, std::vector<std::size_t>,
                      decltype(larger_source)> cuts(larger_source);
  for (std::size_t index = 0; index < moves.size(); ++index) {
    if (!blocked[index])
      ready.push(index);
    cuts.push(index);
  }

  enum class Backing { DeviceScratch, Reclaimed, Host };
  struct Saved {
    VulkanKvPageLocation first;
    Backing backing;
  };
  std::vector<std::optional<Saved>> saved(moves.size());
  std::vector<bool> read(moves.size());
  const auto release = [&](std::size_t index) {
    read[index] = true;
    for (const auto writer : writers[index])
      if (!--blocked[writer])
        ready.push(writer);
    source_read(moves[index]);
  };

  Regions device{smaller};
  device.push({{}, device_capacity_});
  const auto take = [](Regions &regions, std::size_t bytes) {
    const auto region = regions.top();
    regions.pop();
    if (region.bytes > bytes) {
      const auto end = range_end(region.first, bytes);
      regions.push({{region.first.buffer_id, end}, region.bytes - bytes});
    }
    return region.first;
  };

  VulkanKvRangeCopyPlan result;
  result.moving_extents = component.size();
  std::size_t placed = 0, gpu_live = 0, reclaimed_live = 0;
  while (placed < moves.size()) {
    if (!ready.empty()) {
      const auto index = ready.top();
      ready.pop();
      const auto &move = moves[index];
      const auto &source = saved[index];
      if (source) {
        const bool host = source->backing == Backing::Host;
        const bool reused = source->backing == Backing::Reclaimed;
        VulkanKvRangeCopy copy{source->first, move.destination, move.bytes, !reused};
        copy.host_transfer = host;
        result.copies.push_back(copy);
        if (!host) {
          auto &pool = reused ? reclaimed_ : device;
          pool.push({source->first, move.bytes});
          gpu_live -= move.bytes;
          if (reused)
            reclaimed_live -= move.bytes;
        }
      } else {
        if (directional_gap[index])
          append_directional_shift(result, move, directional_gap[index]);
        else
          result.copies.push_back({move.source, move.destination, move.bytes});
        release(index);
      }
      ++placed;
      continue;
    }

    while (!cuts.empty() && read[cuts.top()])
      cuts.pop();
    if (cuts.empty())
      throw std::logic_error("KV cycle cut ran out of unread sources");
    const auto index = cuts.top();
    cuts.pop();
    const auto &move = moves[index];
    const auto plan_save = [&]() -> Saved {
      if (!device.empty() && device.top().bytes >= move.bytes)
        return {take(device, move.bytes), Backing::DeviceScratch};
      if (!reclaimed_.empty() && reclaimed_.top().bytes >= move.bytes)
        return {take(reclaimed_, move.bytes), Backing::Reclaimed};
      const auto offset = result.host_scratch_bytes;
      result.host_scratch_bytes = checked::try_add(offset, move.bytes).value();
      return {{0, offset}, Backing::Host};
    };
    const auto source = plan_save();
    saved[index] = source;
    const bool host = source.backing == Backing::Host;
    const bool reused = source.backing == Backing::Reclaimed;
    VulkanKvRangeCopy copy{move.source, source.first, move.bytes, false, !reused};
    copy.host_transfer = host;
    result.copies.push_back(copy);
    if (host) {
      ++result.host_stages;
      result.host_staged_bytes = result.host_scratch_bytes;
    } else {
      ++result.scratch_stages;
      gpu_live = checked::try_add(gpu_live, move.bytes).value();
      result.peak_staged_bytes = std::max(result.peak_staged_bytes, gpu_live);
      if (reused) {
        ++result.reused_range_stages;
        reclaimed_live = checked::try_add(reclaimed_live, move.bytes).value();
        result.peak_reused_range_bytes =
            std::max(result.peak_reused_range_bytes, reclaimed_live);
      }
    }
    release(index);
  }
  return result;
}

// Keep scratch sources until their own destination is ready. A saved reader
// no longer blocks writers of its original bytes. The remaining reads are
// peeled in dependency order. A search that cannot fit the chosen cycle can
// simply discard this plan, since no data or allocation has been touched.
std::optional<VulkanKvRangeCopyPlan> plan_staged_relocation(
    std::span<const VulkanKvRangeRelocation> moves, std::size_t scratch_bytes,
    std::size_t command_limit, const VulkanKvMovementReuse *reuse,
    std::span<const VulkanKvMovementRegion> protected_ranges) {
  std::vector<std::vector<std::size_t>> readers(moves.size()), writers(moves.size());
  for_each_relocation_dependency(moves, [&](std::size_t source, std::size_t destination) {
    readers[destination].push_back(source);
    writers[source].push_back(destination);
  });
  std::vector<std::size_t> blocked(moves.size());
  const auto later_destination = [&](std::size_t a, std::size_t b) {
    return address(moves[a].destination) > address(moves[b].destination);
  };
  // Consume adjacent destinations in physical order when dependencies allow.
  // Consecutive copies with the same translation can then share a command.
  std::priority_queue<std::size_t, std::vector<std::size_t>, decltype(later_destination)>
      ready(later_destination);
  struct SavedSource {
    VulkanKvPageLocation storage;
    // Nonzero when the save borrows a frozen physical extent instead of a
    // chunk of the external scratch address space.
    std::size_t borrowed_bytes = 0;
  };
  std::vector<std::optional<SavedSource>> staged(moves.size());
  std::vector<bool> done(moves.size(), false);
  for (std::size_t index = 0; index < moves.size(); ++index) {
    blocked[index] = readers[index].size();
    if (!blocked[index])
      ready.push(index);
  }
  const auto release_read = [&](std::size_t reader) {
    for (auto writer : writers[reader])
      if (--blocked[writer] == 0 && !done[writer])
        ready.push(writer);
    writers[reader].clear();
  };
  VulkanKvByteRanges scratch;
  scratch.insert(0, scratch_bytes);
  const auto smaller_region = [](const auto &a, const auto &b) {
    if (a.bytes != b.bytes)
      return a.bytes < b.bytes;
    return address(a.first) > address(b.first);
  };
  std::priority_queue<VulkanKvMovementRegion, std::vector<VulkanKvMovementRegion>,
                      decltype(smaller_region)> reclaimed(smaller_region);
  const auto offer = [&](const auto &region) { reclaimed.push(region); };
  if (reuse)
    for (const auto &region : reuse->disposable_workspaces)
      offer_reusable_ranges(region, protected_ranges, offer);
  const auto finish_move = [&](std::size_t index) {
    done[index] = true;
    release_read(index);
    if (reuse)
      offer_reusable_ranges({moves[index].source, moves[index].bytes}, protected_ranges, offer);
  };
  VulkanKvRangeCopyPlan result;
  result.moving_extents = moves.size();
  const auto unvisited = moves.size();
  std::vector<std::size_t> on_path(moves.size(), unvisited), path;
  std::size_t first = 0, staged_bytes = 0, reused_bytes = 0;
  while (first < moves.size()) {
    if (result.copies.size() > command_limit)
      return std::nullopt;
    if (done[first]) {
      ++first;
      continue;
    }
    if (!ready.empty()) {
      const auto index = ready.top();
      ready.pop();
      const auto &move = moves[index];
      const auto &saved = staged[index];
      append_staged_copy(result, {saved ? saved->storage : move.source,
                                 move.destination, move.bytes, saved && !saved->borrowed_bytes, false});
      if (saved) {
        staged_bytes -= move.bytes;
        if (saved->borrowed_bytes) {
          reused_bytes -= move.bytes;
          reclaimed.push({saved->storage, saved->borrowed_bytes});
        } else if (!scratch.insert(saved->storage.byte_offset, move.bytes)) {
          throw std::logic_error("relocation staging range released twice");
        }
      }
      finish_move(index);
      continue;
    }
    // Follow one remaining predecessor to a cycle. Prefer a peer to a
    // self-edge, so a short shared cut can unlock several readers at once.
    path.clear();
    auto node = first;
    while (on_path[node] == unvisited) {
      on_path[node] = path.size();
      path.push_back(node);
      auto predecessor = std::ranges::find_if(readers[node], [&](auto reader) {
        return reader != node && !done[reader] && !staged[reader];
      });
      if (predecessor == readers[node].end())
        break;
      node = *predecessor;
    }
    const auto cycle = std::span(path).subspan(on_path[node]);
    const auto available = scratch.largest_range_bytes();
    if (cycle.size() == 1 && !staged[node] && overlap(
            moves[node].source, moves[node].bytes, moves[node].destination, moves[node].bytes)) {
      const auto &move = moves[node];
      const bool backwards = move.destination.byte_offset > move.source.byte_offset;
      const auto gap = backwards ? move.destination.byte_offset - move.source.byte_offset
                                 : move.source.byte_offset - move.destination.byte_offset;
      const auto commands = 1 + (move.bytes - 1) / gap;
      if (commands <= command_limit - result.copies.size()) {
        append_directional_shift(result, move, gap);
        finish_move(node);
        for (auto element : path)
          on_path[element] = unvisited;
        continue;
      }
    }
    std::optional<std::size_t> best;
    const auto reusable = reclaimed.empty() ? 0 : reclaimed.top().bytes;
    for (auto reader : cycle)
      if (!staged[reader] && moves[reader].bytes <= std::max(available, reusable) &&
          (!best || moves[reader].bytes < moves[*best].bytes))
        best = reader;
    for (auto element : path)
      on_path[element] = unvisited;
    if (!best)
      return std::nullopt;
    const auto index = *best;
    const auto &move = moves[index];
    if (move.bytes <= available) {
      const auto space = std::ranges::find_if(scratch, [&](const auto &range) {
        return range.second - range.first >= move.bytes;
      });
      const auto start = space->first;
      if (!scratch.erase(start, move.bytes))
        throw std::logic_error("relocation staging selected a used range");
      staged[index] = SavedSource{{0, start}};
    } else {
      const auto region = reclaimed.top();
      reclaimed.pop();
      staged[index] = SavedSource{region.first, region.bytes};
      ++result.reused_range_stages;
      reused_bytes = checked::try_add(reused_bytes, move.bytes).value();
      result.peak_reused_range_bytes = std::max(result.peak_reused_range_bytes, reused_bytes);
    }
    append_staged_copy(result, {move.source, staged[index]->storage, move.bytes,
                               false, !staged[index]->borrowed_bytes});
    ++result.scratch_stages;
    staged_bytes = checked::try_add(staged_bytes, move.bytes).value();
    result.peak_staged_bytes = std::max(result.peak_staged_bytes, staged_bytes);
    release_read(index);
  }
  return result;
}
} // namespace

VulkanKvRangeCopyPlan plan_vulkan_kv_range_copies(
    std::span<const VulkanKvRangeRelocation> moves, std::size_t scratch_bytes,
    std::vector<VulkanKvRangeRelocation> *diagnostic_extents) {
  return plan_range_copies(moves, scratch_bytes, diagnostic_extents, nullptr);
}

VulkanKvRangeCopyPlan plan_vulkan_kv_cycle_cuts(
    std::span<const VulkanKvRangeRelocation> moves, std::size_t gpu_scratch_bytes,
    const VulkanKvMovementReuse *reuse,
    std::vector<VulkanKvRangeRelocation> *diagnostic_extents) {
  CycleCutScratch scratch(moves, gpu_scratch_bytes, reuse);
  return plan_range_copies(moves, gpu_scratch_bytes, diagnostic_extents, &scratch);
}

VulkanKvMovementSelection select_vulkan_kv_range_copy_plan(
    std::span<const VulkanKvRangeRelocation> moves,
    std::span<const std::size_t> scratch_region_bytes, bool shader_int64,
    std::vector<VulkanKvRangeRelocation> *diagnostic_extents,
    const VulkanKvMovementReuse *reuse) {
  const auto scratch = std::accumulate(scratch_region_bytes.begin(),
      scratch_region_bytes.end(), std::size_t{0}, [](auto total, auto part) {
        return checked::try_add(total, part).value();
      });
  std::vector<VulkanKvRangeRelocation> normalized;
  VulkanKvMovementSelection result;
  result.plan = plan_vulkan_kv_range_copies(moves, scratch, &normalized);
  result.normal = result.selected = estimate_movement(result.plan, scratch_region_bytes, shader_int64);
  if (result.plan.uses_range_permutation && scratch) {
    std::vector<VulkanKvMovementRegion> protected_ranges;
    if (reuse) {
      protected_ranges.assign(reuse->protected_destinations.begin(), reuse->protected_destinations.end());
      for (const auto &move : moves)
        protected_ranges.push_back({move.destination, move.bytes});
      merge_physical_ranges(protected_ranges);
    }
    const auto consider = [&](std::span<const VulkanKvRangeRelocation> regions) {
      auto alternative = plan_staged_relocation(regions, scratch, result.normal.commands,
                                                 reuse, protected_ranges);
      if (!alternative)
        return;
      const auto cost = estimate_movement(*alternative, scratch_region_bytes, shader_int64);
      // Both writes and driver commands matter. Retain the normal encoding
      // when the alternative trades more of one resource for less of the other.
      if (cost.written_bytes <= result.normal.written_bytes &&
          cost.commands <= result.normal.commands &&
          std::tie(cost.written_bytes, cost.commands) <
              std::tie(result.selected.written_bytes, result.selected.commands)) {
        result.plan = std::move(*alternative);
        result.selected = cost;
        result.staged = true;
      }
    };
    consider(normalized);
    consider(split_relocation_overlaps(normalized));
    result.plan.moving_extents = normalized.size();
  }
  if (diagnostic_extents)
    *diagnostic_extents = std::move(normalized);
  return result;
}
} // namespace vulformer
