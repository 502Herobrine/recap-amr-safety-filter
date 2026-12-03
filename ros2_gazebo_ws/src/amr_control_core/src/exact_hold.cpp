#include "amr_control_core/exact_hold.hpp"
#include "amr_control_core/controller.hpp"

namespace amr_control_core {
namespace {
bool zero_singleton(const InputBox& box) noexcept {
  return box.lower[0] == 0.0 && box.lower[1] == 0.0 && box.upper[0] == 0.0 && box.upper[1] == 0.0;
}
bool nominal_consumed_drive(const DriveParameters& p) noexcept {
  for (double value : {p.b_v, p.b_omega, p.a_min, p.a_max, p.alpha_max,
      p.damping_v_bound, p.damping_omega_bound, p.damping_v_slope, p.damping_omega_slope,
      p.residual_v_bound, p.residual_omega_bound}) if (!std::isfinite(value)) return false;
  const auto limits = p.net_limits();
  return p.b_v > 0.0 && p.b_omega > 0.0 && p.a_min < 0.0 && p.a_max > 0.0 && p.alpha_max > 0.0 &&
    p.damping_v_bound >= 0.0 && p.damping_omega_bound >= 0.0 &&
    p.damping_v_slope >= 0.0 && p.damping_omega_slope >= 0.0 &&
    p.residual_v_bound == 0.0 && p.residual_omega_bound == 0.0 &&
    finite(limits) && limits[0] > 0.0 && limits[1] > 0.0;
}
}  // namespace

const char* exact_hold_reason(ExactHoldReason reason) noexcept {
  switch (reason) {
    case ExactHoldReason::Selected: return "exact_hold_singleton_elimination";
    case ExactHoldReason::ProjectionDisabled: return "capability_projection_disabled";
    case ExactHoldReason::NoQualifiedHold: return "no_qualified_hold";
    case ExactHoldReason::BothEndsHold: return "both_ends_hold";
    case ExactHoldReason::EmptyPrefixSupport: return "empty_prefix_support";
    case ExactHoldReason::EmptyResponsibilityInterval: return "empty_responsibility_interval";
    case ExactHoldReason::DriftNotPositive: return "drift_is_not_positive";
    case ExactHoldReason::NonzeroActualRowMargin: return "nonzero_actual_row_margin";
    case ExactHoldReason::HeldDomainNotExactZeroSingleton: return "held_domain_is_not_exact_zero_singleton";
    case ExactHoldReason::NonfiniteHoldBoundary: return "nonfinite_hold_boundary";
    case ExactHoldReason::HoldBoundaryNotExactlyTight: return "hold_boundary_is_not_exactly_tight";
    case ExactHoldReason::InvalidReleasedDrift: return "invalid_released_drift";
  }
  return "no_qualified_hold";
}

ExactHoldDecision exact_hold_decision(double baseline, const ResponsibilityInterval& interval, double drift,
  const InputBox& box_i, const InputBox& box_j, double ci, double cj, double mi, double mj,
  bool fallback_i, bool fallback_j, bool project, const std::array<bool, 2>& qualification) noexcept {
  ExactHoldDecision result;
  result.baseline_gamma = result.boundary_gamma = baseline;
  result.drift = drift;
  ExactHoldReason reason = ExactHoldReason::Selected;
  if (!project) reason = ExactHoldReason::ProjectionDisabled;
  else if (!qualification[0] && !qualification[1]) reason = ExactHoldReason::NoQualifiedHold;
  else if (qualification[0] && qualification[1]) reason = ExactHoldReason::BothEndsHold;
  else if (fallback_i || fallback_j) reason = ExactHoldReason::EmptyPrefixSupport;
  else if (!interval.feasible()) reason = ExactHoldReason::EmptyResponsibilityInterval;
  else if (!std::isfinite(drift) || drift <= 0.0) reason = ExactHoldReason::DriftNotPositive;
  else if (mi != 0.0 || mj != 0.0) reason = ExactHoldReason::NonzeroActualRowMargin;
  else {
    result.held_side = qualification[0] ? 0 : 1;
    const auto& held_box = result.held_side == 0 ? box_i : box_j;
    const double held_capacity = result.held_side == 0 ? ci : cj;
    if (!zero_singleton(held_box) || held_capacity != 0.0)
      reason = ExactHoldReason::HeldDomainNotExactZeroSingleton;
  }
  double boundary = reason == ExactHoldReason::Selected ? (result.held_side == 0 ? interval.lower : interval.upper) : baseline;
  if (reason == ExactHoldReason::Selected && !std::isfinite(boundary)) reason = ExactHoldReason::NonfiniteHoldBoundary;
  double residual = reason == ExactHoldReason::Selected ? (result.held_side == 0 ? boundary : 1.0 - boundary) * drift : 0.0;
  if (reason == ExactHoldReason::Selected && residual != 0.0) reason = ExactHoldReason::HoldBoundaryNotExactlyTight;
  double released = 0.0;
  if (reason == ExactHoldReason::Selected) {
    released = (result.held_side == 0 ? baseline : 1.0 - baseline) * drift;
    if (!std::isfinite(released) || released < 0.0) reason = ExactHoldReason::InvalidReleasedDrift;
  }
  result.selected = reason == ExactHoldReason::Selected;
  if (!result.selected) { boundary = baseline; released = residual = 0.0; }
  result.boundary_gamma = boundary; result.released_drift = released; result.held_residual = residual;
  result.changed = result.selected && baseline != boundary; result.reason = reason;
  return result;
}

double exact_hold_gamma(double baseline, const ResponsibilityInterval& interval, double drift,
  const InputBox& box_i, const InputBox& box_j, double ci, double cj, double mi, double mj,
  bool fallback_i, bool fallback_j, bool project, const std::array<bool, 2>& qualification) noexcept {
  return exact_hold_decision(baseline, interval, drift, box_i, box_j, ci, cj, mi, mj,
    fallback_i, fallback_j, project, qualification).boundary_gamma;
}

bool exact_hold_f1_qualified(const ControllerConfig& config, const FleetInput& input, std::size_t robot,
                            const InputBox& raw, const InputBox& net) noexcept {
  if (!input.deterministic_f1_plant_offline || config.method != Method::Full || !config.pair_braking_continuation ||
      config.count < 2 || config.count > kMaxRobots || input.count != config.count || robot >= input.count || input.epoch_ns < 0)
    return false;
  if (config.dispatch_delay_ns != 0 || config.execution_delay_ns != 0 ||
      config.execution_net_error_v != 0.0 || config.execution_net_error_w != 0.0 ||
      config.source_position_error_m != 0.0 || config.source_yaw_error_rad != 0.0 ||
      config.source_speed_error != 0.0 || config.source_yaw_rate_error != 0.0 ||
      config.robustness.gain_error != Vec2{} || config.robustness.drift_error != 0.0 ||
      config.robustness.temporal_lipschitz != 0.0 || !std::isfinite(config.stopping.dt) || config.stopping.dt <= 0.0)
    return false;
  for (std::size_t i = 0; i < input.count; ++i)
    if (!nominal_consumed_drive(config.drives[i]) || !finite(input.states[i])) return false;
  const auto& state = input.states[robot];
  return input.modes[robot] == MotionMode::YIELD_HOLD && state[3] == 0.0 && state[4] == 0.0 &&
    zero_singleton(raw) && zero_singleton(net);
}

}  // namespace amr_control_core
