#pragma once

namespace vulformer {

class OperationRegistry;

void register_routed_expert_operation_executor(OperationRegistry &) noexcept;

} // namespace vulformer
