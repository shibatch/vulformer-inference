#pragma once

#include <cstddef>

namespace vulformer::file_io::test {

enum class HookPoint {
  SnapshotBeforeEndSeek,
  SnapshotBeforePosition,
  SnapshotBeforeSizeRepresentation,
  SnapshotAfterMeasurement,
  SnapshotBeforeOriginSeek,
  LegacyAfterByte,
  CheckedAfterByte,
  ExactBeforeSeek,
  ExactBeforeTransfer,
  DescriptorBeforeRead,
  DescriptorBeforeTrailingProbe,
  DescriptorBeforeFinalStatus,
};

enum class HookAction {
  None,
  FailSeek,
  FailPosition,
  FailSizeRepresentation,
  FailReadState,
  StopWithReadStateFailure,
  InterruptDescriptorRead,
  FailDescriptorRead,
};

using Hook = HookAction (*)(HookPoint point, std::size_t progress,
                            void *context);

class ScopedHook {
public:
  ScopedHook(Hook hook, void *context) noexcept;
  ~ScopedHook();
  ScopedHook(const ScopedHook &) = delete;
  ScopedHook &operator=(const ScopedHook &) = delete;

private:
  Hook previous_hook_;
  void *previous_context_;
};

HookAction invoke(HookPoint point, std::size_t progress) noexcept;

} // namespace vulformer::file_io::test
