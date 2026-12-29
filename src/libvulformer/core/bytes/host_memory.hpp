#pragma once

#include <cstddef>
#include <span>

namespace vulformer::bytes {

// Call after the last reader, before freeing an owned pageable allocation.
// Complete private pages can be reclaimed independently of the allocator.
void reclaim_large_host_allocation(std::span<std::byte> allocation) noexcept;
// Notify the process-wide allocator worker only after the owning allocation
// has actually been freed. Small releases are coalesced before a trim.
void trim_after_large_host_release(std::size_t released_bytes) noexcept;

} // namespace vulformer::bytes
