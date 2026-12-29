#pragma once

namespace vulformer {

class OperationRegistry;

void register_gpt_oss_operation_executors(OperationRegistry &) noexcept;

} // namespace vulformer
