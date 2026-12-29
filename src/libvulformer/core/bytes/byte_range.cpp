#include "core/bytes/byte_range.hpp"

#include <utility>

namespace vulformer::bytes {

checked::Result<ByteRange> try_byte_range(std::uint64_t offset,
                                          std::uint64_t extent) noexcept {
  const auto end = checked::try_offset_extent(offset, extent);
  if (!end)
    return checked::Result<ByteRange>::failure();
  return checked::Result<ByteRange>::success(
      ByteRange(offset, extent, end.value()));
}

checked::Result<SizeByteRange>
try_size_byte_range(std::size_t offset, std::size_t extent) noexcept {
  const auto end = checked::try_add(offset, extent);
  if (!end)
    return checked::Result<SizeByteRange>::failure();
  return checked::Result<SizeByteRange>::success(
      SizeByteRange(offset, extent, end.value()));
}

checked::Result<AddressRange> try_address_range(const void *data,
                                                std::size_t extent) noexcept {
  const auto narrowed = checked::try_narrow<std::uintptr_t>(extent);
  if (!narrowed)
    return checked::Result<AddressRange>::failure();
  const auto begin = reinterpret_cast<std::uintptr_t>(data);
  const auto end = checked::try_add(begin, narrowed.value());
  if (!end)
    return checked::Result<AddressRange>::failure();
  return checked::Result<AddressRange>::success(
      AddressRange(begin, narrowed.value(), end.value()));
}

namespace {

template <class Range>
bool overlap(const Range &left, const Range &right) noexcept {
  if (left.extent() == 0 || right.extent() == 0)
    return false;
  return left.offset() < right.end() && right.offset() < left.end();
}

} // namespace

bool ranges_overlap(const ByteRange &left, const ByteRange &right) noexcept {
  return overlap(left, right);
}

bool ranges_overlap(const SizeByteRange &left,
                    const SizeByteRange &right) noexcept {
  return overlap(left, right);
}

bool ranges_overlap(const AddressRange &left,
                    const AddressRange &right) noexcept {
  if (left.extent() == 0 || right.extent() == 0)
    return false;
  return left.begin() < right.end() && right.begin() < left.end();
}

checked::Result<std::span<const std::uint8_t>>
try_subspan(std::span<const std::uint8_t> input,
            const ByteRange &range) noexcept {
  const auto offset = checked::try_narrow<std::size_t>(range.offset());
  const auto extent = checked::try_narrow<std::size_t>(range.extent());
  if (!offset || !extent || offset.value() > input.size() ||
      extent.value() > input.size() - offset.value())
    return checked::Result<std::span<const std::uint8_t>>::failure();
  return checked::Result<std::span<const std::uint8_t>>::success(
      input.subspan(offset.value(), extent.value()));
}

checked::Result<std::span<std::uint8_t>>
try_mutable_subspan(std::span<std::uint8_t> input,
                    const ByteRange &range) noexcept {
  const auto selected = try_subspan(
      std::span<const std::uint8_t>(input.data(), input.size()), range);
  if (!selected)
    return checked::Result<std::span<std::uint8_t>>::failure();
  return checked::Result<std::span<std::uint8_t>>::success(
      input.subspan(static_cast<std::size_t>(range.offset()),
                    static_cast<std::size_t>(range.extent())));
}

ImmutableByteView::ImmutableByteView(std::shared_ptr<const void> owner,
                                     const std::uint8_t *data,
                                     std::size_t size) noexcept
    : owner_(std::move(owner)), data_(data), size_(size) {}

std::span<const std::uint8_t> ImmutableByteView::bytes() const noexcept {
  return {data_, size_};
}

const std::shared_ptr<const void> &ImmutableByteView::owner() const noexcept {
  return owner_;
}

const void *ImmutableByteView::storage_identity() const noexcept {
  return owner_.get();
}

checked::Result<ImmutableByteView>
try_immutable_byte_view(std::shared_ptr<const void> owner,
                        std::span<const std::uint8_t> complete_storage,
                        const ByteRange &range) noexcept {
  if (!owner)
    return checked::Result<ImmutableByteView>::failure();
  const auto selected = try_subspan(complete_storage, range);
  if (!selected)
    return checked::Result<ImmutableByteView>::failure();
  return checked::Result<ImmutableByteView>::success(ImmutableByteView(
      std::move(owner), selected.value().data(), selected.value().size()));
}

} // namespace vulformer::bytes
