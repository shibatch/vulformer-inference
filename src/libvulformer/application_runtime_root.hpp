#pragma once

#include <filesystem>

namespace vulformer {

// Private application-composition authority. This is intentionally absent
// from the installed public API.
const std::filesystem::path &application_runtime_root();

// Direct owner-test entry point. Production callers use the cached function
// above so one process cannot observe multiple runtime compositions.
std::filesystem::path resolve_application_runtime_root_for_executable(
    const std::filesystem::path &executable);

} // namespace vulformer
