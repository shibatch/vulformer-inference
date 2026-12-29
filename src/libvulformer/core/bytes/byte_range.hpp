#pragma once

#include "core/checked/checked.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace vulformer::bytes {

class ByteRange {
public:
  std::uint64_t offset() const noexcept { return offset_; }
  std::uint64_t extent() const noexcept { return extent_; }
  std::uint64_t end() const noexcept { return end_; }

private:
  friend checked::Result<ByteRange> try_byte_range(std::uint64_t,
                                                   std::uint64_t) noexcept;

  ByteRange(std::uint64_t offset, std::uint64_t extent,
            std::uint64_t end) noexcept
      : offset_(offset), extent_(extent), end_(end) {}

  std::uint64_t offset_;
  std::uint64_t extent_;
  std::uint64_t end_;
};

class SizeByteRange {
public:
  std::size_t offset() const noexcept { return offset_; }
  std::size_t extent() const noexcept { return extent_; }
  std::size_t end() const noexcept { return end_; }

private:
  friend checked::Result<SizeByteRange>
  try_size_byte_range(std::size_t, std::size_t) noexcept;

  SizeByteRange(std::size_t offset, std::size_t extent,
                std::size_t end) noexcept
      : offset_(offset), extent_(extent), end_(end) {}

  std::size_t offset_;
  std::size_t extent_;
  std::size_t end_;
};

class AddressRange {
public:
  std::uintptr_t begin() const noexcept { return begin_; }
  std::uintptr_t extent() const noexcept { return extent_; }
  std::uintptr_t end() const noexcept { return end_; }

private:
  friend checked::Result<AddressRange> try_address_range(const void *,
                                                         std::size_t) noexcept;

  AddressRange(std::uintptr_t begin, std::uintptr_t extent,
               std::uintptr_t end) noexcept
      : begin_(begin), extent_(extent), end_(end) {}

  std::uintptr_t begin_;
  std::uintptr_t extent_;
  std::uintptr_t end_;
};

class ImmutableByteView final {
public:
  ImmutableByteView() = default;

  std::span<const std::uint8_t> bytes() const noexcept;
  const std::shared_ptr<const void> &owner() const noexcept;
  const void *storage_identity() const noexcept;

private:
  friend checked::Result<ImmutableByteView>
  try_immutable_byte_view(std::shared_ptr<const void>,
                          std::span<const std::uint8_t>,
                          const ByteRange &) noexcept;

  ImmutableByteView(std::shared_ptr<const void> owner, const std::uint8_t *data,
                    std::size_t size) noexcept;

  std::shared_ptr<const void> owner_;
  const std::uint8_t *data_ = nullptr;
  std::size_t size_ = 0;
};

checked::Result<ByteRange> try_byte_range(std::uint64_t offset,
                                          std::uint64_t extent) noexcept;
checked::Result<SizeByteRange> try_size_byte_range(std::size_t offset,
                                                   std::size_t extent) noexcept;
checked::Result<AddressRange> try_address_range(const void *data,
                                                std::size_t extent) noexcept;

bool ranges_overlap(const ByteRange &left, const ByteRange &right) noexcept;
bool ranges_overlap(const SizeByteRange &left,
                    const SizeByteRange &right) noexcept;
bool ranges_overlap(const AddressRange &left,
                    const AddressRange &right) noexcept;

checked::Result<std::span<const std::uint8_t>>
try_subspan(std::span<const std::uint8_t> input,
            const ByteRange &range) noexcept;
checked::Result<std::span<std::uint8_t>>
try_mutable_subspan(std::span<std::uint8_t> input,
                    const ByteRange &range) noexcept;
checked::Result<ImmutableByteView>
try_immutable_byte_view(std::shared_ptr<const void> owner,
                        std::span<const std::uint8_t> complete_storage,
                        const ByteRange &range) noexcept;

} // namespace vulformer::bytes
