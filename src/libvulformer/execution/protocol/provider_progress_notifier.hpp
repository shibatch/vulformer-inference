#pragma once

#include <exception>
#include "core/process_fatal.hpp"

namespace vulformer {

class ProviderProgressNotifierOwner;
struct ProviderProgressNotifierTestPeer;

class ProviderProgressNotifier {
public:
  // Publishes provider state and reports whether unavailable work became
  // available, so the synchronization owner can suppress redundant wakes.
  using Publication = bool (*)(void *) noexcept;

  ProviderProgressNotifier() noexcept = default;
  explicit operator bool() const noexcept { return synchronize_ != nullptr; }

  void publish(Publication publication,
               void *publication_context) const noexcept {
    if (!synchronize_ || !publication)
      ::vulformer::process_fatal_invariant("provider progress notifier invariant");
    synchronize_(owner_context_, publication, publication_context);
  }

private:
  friend class ProviderProgressNotifierOwner;
  friend struct ProviderProgressNotifierTestPeer;
  using Synchronize = void (*)(void *, Publication, void *) noexcept;

  ProviderProgressNotifier(void *owner_context,
                           Synchronize synchronize) noexcept
      : owner_context_(owner_context), synchronize_(synchronize) {}

  void *owner_context_ = nullptr;
  Synchronize synchronize_ = nullptr;
};

// Lower owners that implement the notifier's predicate synchronization may
// derive privately from this capability factory. Providers receive only the
// opaque notifier and cannot inspect or retain the synchronization primitive.
class ProviderProgressNotifierOwner {
protected:
  using Synchronize = void (*)(void *, ProviderProgressNotifier::Publication,
                               void *) noexcept;

  static ProviderProgressNotifier
  make_provider_progress_notifier(void *owner_context,
                                  Synchronize synchronize) noexcept {
    return ProviderProgressNotifier(owner_context, synchronize);
  }
};

} // namespace vulformer
