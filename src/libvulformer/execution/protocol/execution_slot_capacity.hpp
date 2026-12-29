#pragma once

namespace vulformer {

enum class ExecutionSlotCapacity { Available, Busy, InsufficientMemory, Unsupported };

// A successful retirement returns exactly one slot. Deferred means that
// an owner or an in-progress transition still prevents returning the tail.
enum class ExecutionSlotRetirement { Unavailable, Deferred, Retired };

} // namespace vulformer
