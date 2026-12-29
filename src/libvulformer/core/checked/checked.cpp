#include "core/checked/checked.hpp"

namespace vulformer::checked {

Result<std::uint64_t> try_offset_extent(std::uint64_t offset,
                                        std::uint64_t extent) noexcept {
  return try_add(offset, extent);
}

} // namespace vulformer::checked
