#pragma once

#include "kv/kv_byte_range_inventory.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <vector>

namespace vulformer {

enum class KvContiguousStreamRole { Key, Value, Workspace };

// Geometry and compatibility are resolved by the caller's allocation owner.
// Logical owner breaks ties independently of source addresses and generations.
struct KvContiguousPackingStream {
  VulkanKvByteRangeGeometry geometry;
  std::size_t stride;
  KvContiguousStreamRole role;
  std::array<std::uint64_t, 4> logical_owner;
  std::vector<std::uint32_t> compatible{};
  std::optional<VulkanKvPageLocation> destination{};
};

struct KvContiguousPackingBuffer {
  std::size_t origin;
  std::size_t reference_stride;
  bool key_preferred;
  bool value_preferred;
};

// Check individual extents and aggregate capacity without choosing destinations.
// Each backing ID is counted once per compatible set and once across all sets.
// Alignment and competition for individual ranges remain with exact packing.
template <class Stream, class Failure>
bool kv_contiguous_capacity_bounds(
    const std::vector<Stream> &streams,
    const std::vector<VulkanKvByteRanges> &available, Failure fail) {
  std::vector<std::size_t> largest;
  largest.reserve(available.size());
  for (const auto &ranges : available)
    largest.push_back(ranges.largest_range_bytes());
  const auto capacity = [&](const auto &ids) -> std::optional<std::size_t> {
    std::size_t bytes = 0;
    for (const auto id : ids) {
      const auto total = checked::try_add(bytes, available.at(id).bytes());
      if (!total)
        return std::nullopt; // Omit an aggregate bound that cannot be represented.
      bytes = total.value();
    }
    return bytes;
  };
  std::map<std::vector<std::uint32_t>, std::optional<std::size_t>> groups;
  std::vector<bool> included(available.size(), false);
  std::vector<std::uint32_t> union_ids;
  for (const auto &stream : streams) {
    const auto bytes = stream.geometry.charged_bytes();
    if (std::ranges::none_of(stream.compatible, [&](auto id) { return largest.at(id) >= bytes; })) {
      fail(stream, "no_compatible_free_run", &available);
      return false;
    }
    auto [group, fresh] = groups.try_emplace(stream.compatible);
    if (fresh) {
      group->second = capacity(stream.compatible);
      for (const auto id : stream.compatible)
        if (!included.at(id)) {
          included[id] = true;
          union_ids.push_back(id);
        }
    }
    if (auto &remaining = group->second) {
      if (bytes > *remaining) {
        fail(stream, "aggregate_capacity_shortfall", &available);
        return false;
      }
      *remaining -= bytes;
    }
  }
  if (groups.size() > 1)
    if (auto remaining = capacity(union_ids))
      for (const auto &stream : streams) {
        const auto bytes = stream.geometry.charged_bytes();
        if (bytes > *remaining) {
          fail(stream, "aggregate_capacity_shortfall", &available);
          return false;
        }
        *remaining -= bytes;
      }
  return true;
}

// Order and place scalar byte streams against a private copy of the exact
// free inventory. The caller owns backing roles, source capture, and applying
// a successful layout. Stream may carry its caller's publication data.
template <class Stream, class BufferGeometry, class Failure>
bool pack_kv_contiguous_ranges(std::vector<Stream> &streams,
                               const std::vector<VulkanKvByteRanges> &available,
                               BufferGeometry buffer_geometry, Failure fail) {
  if (!kv_contiguous_capacity_bounds(streams, available, fail)) {
    for (auto &entry : streams)
      entry.destination.reset();
    return false;
  }
  std::stable_sort(
      streams.begin(), streams.end(), [](const auto &a, const auto &b) {
        if (a.compatible.size() != b.compatible.size())
          return a.compatible.size() < b.compatible.size();
        if (a.geometry.alignment() != b.geometry.alignment())
          return a.geometry.alignment() > b.geometry.alignment();
        if (a.geometry.charged_bytes() != b.geometry.charged_bytes())
          return a.geometry.charged_bytes() > b.geometry.charged_bytes();
        if (a.logical_owner != b.logical_owner)
          return a.logical_owner < b.logical_owner;
        return a.geometry.payload_bytes() < b.geometry.payload_bytes();
      });
  // Both choices consume the same immutable stream order and byte geometry.
  // Best fit can strand an exact-fit paired layout (3,3,2,2 in two ten-slot
  // roots); the fixed largest-free-run repair handles that case without a
  // current-survivor preference or an unbounded packing search.
  const auto place_streams = [&](bool largest_free_run) {
    auto remaining = available;
    for (auto &stream : streams) {
      std::optional<VulkanKvPageLocation> selected;
      std::pair best_affinity{true, true};
      std::size_t best_extent =
          largest_free_run ? 0 : std::numeric_limits<std::size_t>::max();
      for (const auto id : stream.compatible) {
        const auto entry = buffer_geometry(id);
        // This preference comes only from immutable backing geometry/plane.
        // Workspace has no source-derived stride or plane affinity.
        const std::pair affinity{
            bool(stream.stride && entry.reference_stride != stream.stride),
            stream.role != KvContiguousStreamRole::Workspace &&
                !(stream.role == KvContiguousStreamRole::Value
                      ? entry.value_preferred
                      : entry.key_preferred)};
        for (const auto &[begin, end] : remaining[id]) {
          const auto first = stream.geometry.place(begin, end, entry.origin);
          if (!first || affinity > best_affinity ||
              (affinity == best_affinity && selected &&
               (largest_free_run ? end - begin <= best_extent
                                 : end - begin >= best_extent)))
            continue;
          selected = VulkanKvPageLocation{id, *first};
          best_affinity = affinity;
          best_extent = end - begin;
        }
      }
      if (!selected) {
        fail(stream, "no_compatible_free_run", &remaining);
        return false;
      }
      if (!remaining[selected->buffer_id].erase(
              selected->byte_offset, stream.geometry.charged_bytes()))
        throw std::logic_error(
            "selected compaction byte range was not available");
      stream.destination = *selected;
    }
    return true;
  };
  if (place_streams(false) || place_streams(true))
    return true;
  for (auto &stream : streams)
    stream.destination.reset();
  return false;
}
} // namespace vulformer
