#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>

namespace vulformer {

// Failure-only provenance for one request slot, not graph ownership or route
// authority. Updates under the existing backend mutex are O(1), allocation-free
// and never inspect GPU state. A fresh Slot starts a fresh history. Keep both
// latest events so a new binding can be distinguished from an older clearing.
class TransformerDecodeGraphDiagnostics {
public:
  struct Binding {
    std::size_t graph, row, program, generation;
    std::uint64_t projection_generation, operation, activation_generation;
    int token_begin;
    std::size_t token_rows, first_layer, layer_end;
    bool local_span;
  };
  enum class ClearReason {
    RequestRelease,
    CoveredSpanSettlement,
    LayerSpanDrain,
    FinalizationComplete
  };
  struct Clearing {
    ClearReason reason;
    std::uint64_t predecessor_operation, activation_generation;
    std::size_t predecessor_unit;
  };

  void bound(Binding value) noexcept {
    binding_ = value;
    binding_event_ = ++event_;
  }
  void cleared(Clearing value) noexcept {
    clearing_ = value;
    clearing_binding_event_ = binding_event_;
    clearing_event_ = ++event_;
  }

  // Called only at the first detected fatal mismatch. Formatting may allocate;
  // historical values remain explicit even when a later token uses the slot.
  std::string describe() const {
    std::ostringstream out;
    out << "graph_history={last_bind=";
    if (binding_) {
      const auto &b = *binding_;
      out << "{event=" << binding_event_ << " graph=" << b.graph
          << " row=" << b.row << " program=" << b.program
          << " generation=" << b.generation
          << " projection_generation=" << b.projection_generation
          << " operation=" << b.operation
          << " activation_generation=" << b.activation_generation
          << " token_begin=" << b.token_begin << " token_rows=" << b.token_rows
          << " first_layer=" << b.first_layer << " layer_end=" << b.layer_end
          << " local_span=" << b.local_span << '}';
    } else {
      out << "none";
    }
    out << " last_clear=";
    if (clearing_) {
      const auto &c = *clearing_;
      out << "{event=" << clearing_event_
          << " binding_event=" << clearing_binding_event_
          << " reason=" << reason_name(c.reason)
          << " predecessor_operation=" << c.predecessor_operation
          << " predecessor_unit=" << c.predecessor_unit
          << " activation_generation=" << c.activation_generation << '}';
    } else {
      out << "none";
    }
    out << '}';
    return out.str();
  }

private:
  static const char *reason_name(ClearReason reason) noexcept {
    switch (reason) {
    case ClearReason::RequestRelease: return "request_release";
    case ClearReason::CoveredSpanSettlement: return "covered_span_settlement";
    case ClearReason::LayerSpanDrain: return "layer_span_drain";
    case ClearReason::FinalizationComplete: return "finalization_complete";
    }
    return "unknown";
  }
  std::optional<Binding> binding_;
  std::optional<Clearing> clearing_;
  std::uint64_t event_ = 0, binding_event_ = 0, clearing_event_ = 0,
                clearing_binding_event_ = 0;
};

} // namespace vulformer
