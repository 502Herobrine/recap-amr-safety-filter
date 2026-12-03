#pragma once

#include "amr_control_core/responsibility.hpp"

namespace amr_control_core {

struct ControllerConfig;
struct FleetInput;

enum class ExactHoldReason {
  Selected,
  ProjectionDisabled,
  NoQualifiedHold,
  BothEndsHold,
  EmptyPrefixSupport,
  EmptyResponsibilityInterval,
  DriftNotPositive,
  NonzeroActualRowMargin,
  HeldDomainNotExactZeroSingleton,
  NonfiniteHoldBoundary,
  HoldBoundaryNotExactlyTight,
  InvalidReleasedDrift,
};
const char* exact_hold_reason(ExactHoldReason) noexcept;

struct ExactHoldDecision {
  double baseline_gamma = 0.5, boundary_gamma = 0.5, drift = 0.0;
  int held_side = -1;
  bool selected = false, changed = false;
  double released_drift = 0.0, held_residual = 0.0;
  ExactHoldReason reason = ExactHoldReason::NoQualifiedHold;
};

ExactHoldDecision exact_hold_decision(
  double baseline, const ResponsibilityInterval&, double drift,
  const InputBox&, const InputBox&, double ci, double cj, double mi, double mj,
  bool fallback_i, bool fallback_j, bool project, const std::array<bool, 2>&) noexcept;

// Original exact singleton elimination: this never enlarges a responsibility
// interval, changes a margin, or admits a rejected complete prefix.
double exact_hold_gamma(
  double baseline, const ResponsibilityInterval&, double drift,
  const InputBox&, const InputBox&, double ci, double cj, double mi, double mj,
  bool fallback_i, bool fallback_j, bool project, const std::array<bool, 2>&) noexcept;

// The offline owner flag represents validated deterministic F1 provenance:
// actual states/effective modes/current model/whole-fleet synchronous execution
// are bound before entry. ROS has no authority to set it. Qualification below
// additionally checks the entire consumed nominal model and exact raw/NET rest.
bool exact_hold_f1_qualified(const ControllerConfig&, const FleetInput&, std::size_t robot,
                             const InputBox& raw, const InputBox& net) noexcept;

}  // namespace amr_control_core
