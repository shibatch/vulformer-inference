#pragma once

namespace vulformer {

enum class KvPageBackingKind {
    CpuRam,
    GpuMemory,
    FileBacked,
    RemoteOwned,
};

enum class KvPageResidencyTier {
    Cpu,
    Gpu,
};

} // namespace vulformer
