#pragma once

#include <cstdint>

namespace vulformer {

// Coordinator-owned, per-request state for opt-in decode route diagnostics.
// Request lifetime resets the trace; unrelated requests never cause a change.
class DecodeRouteTrace {
public:
  // The application enables this only after opening its process log sink.
  // Route choice and counters never depend on whether logging is enabled.
  static void set_logging_enabled(bool enabled) noexcept;
  static bool logging_enabled() noexcept;

  enum class Route {
    None,
    FastWholeToken,
    C1fWholeToken,
    UnifiedWholeToken,
    UnifiedAllTransformerLayers,
    UnifiedLayerSpan,
    FastCyclicVisit,
    C1fCyclicVisit,
    OrdinaryGpuDecode,
  };

  bool changed(Route selected) noexcept {
    if (selected == last_)
      return false;
    last_ = selected;
    return true;
  }

  // The coordinator reports completed work in token order. Count every
  // physical layer, but count a token only once even if its route is unchanged.
  void completed_physical_layer(int token, std::uint64_t layers = 1) noexcept {
    physical_layer_visits_ += layers;
    if (token != last_physical_token_) {
      last_physical_token_ = token;
      ++physical_layer_tokens_;
    }
  }
  void completed_whole_token(int token) noexcept {
    if (token != last_whole_token_) {
      last_whole_token_ = token;
      ++whole_token_steps_;
    }
  }
  std::uint64_t physical_layer_tokens() const noexcept {
    return physical_layer_tokens_;
  }
  std::uint64_t physical_layer_visits() const noexcept {
    return physical_layer_visits_;
  }
  std::uint64_t whole_token_steps() const noexcept { return whole_token_steps_; }

private:
  Route last_ = Route::None;
  int last_physical_token_ = -1;
  int last_whole_token_ = -1;
  std::uint64_t physical_layer_tokens_ = 0;
  std::uint64_t physical_layer_visits_ = 0;
  std::uint64_t whole_token_steps_ = 0;
};

} // namespace vulformer
