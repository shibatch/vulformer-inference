#pragma once

namespace vulformer {

class OperationRegistry;

void register_paged_transformer_common_operation_executors(
    OperationRegistry &) noexcept;

} // namespace vulformer
