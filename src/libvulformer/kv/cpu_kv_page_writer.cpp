#include "kv/cpu_kv_page_writer.hpp"
#include "kv/kv_page_storage.hpp"
#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"
#include "model_utils.hpp"
#include <stdexcept>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cmath>

namespace vulformer {

namespace {

// Helper for checked multiplication on size_t (using existing checked_mul)
inline size_t safe_size_mul(size_t a, size_t b) {
    return checked_mul(a, b);
}

// Helper for checked addition on size_t
inline size_t safe_size_add(size_t a, size_t b) {
    return checked_add(a, b);
}

} // namespace

void CpuKvCandidateScratch::prepare(std::size_t entry_count,
                                    std::size_t encoded_bytes) {
  entries_.resize(entry_count);
  encoded_.resize(encoded_bytes);
}

void CpuKvCandidateScratch::prepare_token_entries(
    std::size_t token_count, std::size_t key_entry_stride_bytes,
    std::size_t value_entry_stride_bytes) {
  prepare(safe_size_mul(token_count, 2),
          safe_size_mul(token_count, safe_size_add(key_entry_stride_bytes,
                                                  value_entry_stride_bytes)));
}

std::span<CpuKvCandidateEntry>
CpuKvCandidateScratch::entry_slots(std::size_t count) {
  if (count > entries_.size())
    throw std::invalid_argument("CPU KV candidate entry scratch is undersized");
  return std::span(entries_).first(count);
}

std::span<std::uint8_t>
CpuKvCandidateScratch::encoded_bytes(std::size_t count) {
  if (count > encoded_.size())
    throw std::invalid_argument("CPU KV candidate byte scratch is undersized");
  return std::span(encoded_).first(count);
}

void write_cpu_kv_candidate_entries(
    std::span<const CpuKvCandidateEntry> entries,
    CpuKvCandidateScratch &scratch) {
  size_t encoded_bytes = 0;
  for (const auto &entry : entries) {
    const auto element_count = checked::try_multiply(entry.head_count,
                                                      entry.head_dim);
    if (!element_count || element_count.value() <= 0 ||
        entry.source.size() != static_cast<size_t>(element_count.value()))
      throw std::invalid_argument("encoded CPU KV candidate source geometry is invalid");
    const auto layout = kv_page_byte_layout(1, entry.head_count,
                                             entry.head_dim, 0,
                                             entry.format, 1);
    if (entry.destination.size() != layout.entry_stride_bytes)
      throw std::invalid_argument("encoded CPU KV candidate destination extent is invalid");
    const auto destination_range = bytes::try_address_range(
        entry.destination.data(), entry.destination.size());
    const auto source_bytes = checked::try_multiply(entry.source.size(), sizeof(float));
    const auto source_range = source_bytes
        ? bytes::try_address_range(entry.source.data(), source_bytes.value())
        : checked::Result<bytes::AddressRange>::failure();
    if (!destination_range || !source_range ||
        bytes::ranges_overlap(destination_range.value(), source_range.value()))
      throw std::invalid_argument("encoded CPU KV candidate aliases its source");
    for (const auto &other : entries) {
      if (&other == &entry)
        break;
      const auto other_destination = bytes::try_address_range(
          other.destination.data(), other.destination.size());
      const auto other_source_bytes =
          checked::try_multiply(other.source.size(), sizeof(float));
      const auto other_source = other_source_bytes
          ? bytes::try_address_range(other.source.data(),
                                     other_source_bytes.value())
          : checked::Result<bytes::AddressRange>::failure();
      if (!other_destination || !other_source ||
          bytes::ranges_overlap(destination_range.value(),
                                other_destination.value()) ||
          bytes::ranges_overlap(destination_range.value(),
                                other_source.value()) ||
          bytes::ranges_overlap(source_range.value(),
                                other_destination.value()))
        throw std::invalid_argument(
            "encoded CPU KV candidate byte ranges overlap");
    }
    if (!entry.format &&
        std::any_of(entry.source.begin(), entry.source.end(),
                    [](float value) { return !std::isfinite(value); }))
      throw std::invalid_argument("CPU KV candidate contains nonfinite FP32 values");
    encoded_bytes = safe_size_add(encoded_bytes, entry.destination.size());
  }
  auto encoded = scratch.encoded_bytes(encoded_bytes);
  size_t offset = 0;
  for (const auto &entry : entries) {
    size_t cursor = 0;
    if (entry.format) {
      const size_t block_bytes = kv_block_payload_bytes(*entry.format);
      for (int head = 0; head < entry.head_count; ++head) {
        const auto source_head = entry.source.subspan(
            static_cast<size_t>(head) * entry.head_dim, entry.head_dim);
        for (size_t channel = 0; channel < source_head.size(); channel += 32) {
          const auto count = std::min<size_t>(32, source_head.size() - channel);
          encode_kv_block(*entry.format, source_head.subspan(channel, count),
                          encoded.subspan(offset + cursor, block_bytes));
          cursor += block_bytes;
        }
      }
    } else {
      std::memcpy(encoded.data() + offset, entry.source.data(),
                  entry.destination.size());
      cursor = entry.destination.size();
    }
    if (cursor != entry.destination.size())
      throw std::logic_error("encoded CPU KV candidate byte plan changed");
    offset += cursor;
  }
  offset = 0;
  for (const auto &entry : entries) {
    std::memcpy(entry.destination.data(), encoded.data() + offset,
                entry.destination.size());
    offset += entry.destination.size();
  }
}

} // namespace vulformer
