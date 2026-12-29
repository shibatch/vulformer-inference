#pragma once

#include "execution/protocol/execution_numeric_policy.hpp"
#include "tensor_handle.hpp"

#include <cstddef>

namespace vulformer {

// Maps one engine activation-storage selection to its concrete tensor dtype.
TensorDType activation_tensor_dtype(ActivationStorageMode mode);

// Maps a supported activation tensor dtype back to its engine selection.
ActivationStorageMode activation_storage_mode_from_dtype(TensorDType dtype);

// Returns the byte width retained for one value in the selected storage.
std::size_t activation_storage_size(ActivationStorageMode mode);

} // namespace vulformer
