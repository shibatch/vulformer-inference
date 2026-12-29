#pragma once

namespace vulformer {

class OperationRegistry;

void register_gemma4_operation_executors(OperationRegistry &) noexcept;

} // namespace vulformer
