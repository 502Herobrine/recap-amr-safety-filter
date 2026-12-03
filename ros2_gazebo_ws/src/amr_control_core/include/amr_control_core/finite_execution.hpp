#pragma once

#include "amr_control_core/types.hpp"
#include <cstdint>

namespace amr_control_core {

// Independent development primitive. No original MotionMode, STOP/HOLD box,
// reference release, production qualification or history is changed by this API.
// The model is ds/dt = a + e(t), with a constant NET command during each hold
// and |e(t)| <= r on EVERY prefix, not merely for a period-averaged residual.
enum class FiniteExecutionModel : std::uint8_t { Unspecified, PointwiseHeldNet };
enum class FiniteExecutionReason : std::uint8_t {
  Accepted, InvalidParameters, InvalidState, InvalidStateInterval, UnsupportedNumericRange,
  UnsupportedModel, UnsupportedApplyDelay, UnsupportedLateralMotion,
  TubeBelowResidualHold, TubeBelowObservationAndResidualHold,
  InsufficientRobustStopAuthority, EmptyRobustNetInterval, InvalidDrive,
  OriginalRawMappingRejected, NonfiniteBudget
};
const char* finite_execution_reason(FiniteExecutionReason) noexcept;

struct FiniteAxisState {
  double lower = 0.0;
  double upper = 0.0;
};
struct FiniteAxisParameters {
  double net_limit = 0.0;       // L: requestable nominal NET half-width, not enlarged
  double residual_bound = 0.0;  // r: actual pointwise execution/damping residual
  double tube_radius = 0.0;     // S: speed (m/s) or angular speed (rad/s)
  double stop_rate = 0.0;       // original a_stop or alpha_stop, never reduced
  double control_period_s = 0.02;
  double physics_step_s = 0.001;
};
struct FiniteAxisContract {
  bool admitted = false;
  bool initially_in_tube = false;
  bool endpoint_in_tube = false;
  FiniteExecutionReason reason = FiniteExecutionReason::InvalidParameters;
  double net_lower = 0.0;
  double net_upper = 0.0;
  double endpoint_lower = 0.0;
  double endpoint_upper = 0.0;
  double whole_hold_magnitude_upper = 0.0;
  double endpoint_magnitude_upper = 0.0;
};

// For every s in [lower,upper], with c=stop_rate*dt, the endpoint lies in
// [-max(S,-s-c), max(S,s-c)]. Thus an outside state enters the tube or reduces
// |s| by at least c; throughout the hold |s(t)| <= max(|s|,S).
// The returned NET interval is intersected with [-L,L]. Numerical interval
// construction rounds inward; unsupported extreme arithmetic is refused.
// This new linear finite-tube law requires stop_rate+r <= L; it does not
// inherit the old square-root law's stop_rate <= L/2 sufficient condition.
FiniteAxisContract finite_axis_contract(const FiniteAxisState&,
                                       const FiniteAxisParameters&) noexcept;

struct FiniteAxisBudget {
  bool admitted = false;
  FiniteExecutionReason reason = FiniteExecutionReason::InvalidParameters;
  std::uint64_t stopping_periods_upper = 0;
  double stopping_time_upper_s = 0.0;
  double continuous_stop_distance_upper = 0.0;
  double control_period_remainder_upper = 0.0;
  double sampled_stop_distance_upper = 0.0;
  double physics_edge_remainder_upper = 0.0;
  double finite_hold_distance_upper = 0.0;
  double total_distance_upper = 0.0;
};

// A repeated interval observer is required to have no greater width than the
// supplied interval. S >= (upper-lower)/2 + r*dt guarantees globally nonempty
// tube/stop intervals for that observer; a one-hold admission alone is weaker.
// Distances are m for speed and rad for yaw rate. The 20ms remainder is
// S*dt + stop_rate*dt^2/8. The explicitly separate physics-edge term bounds
// one additional interval of length physics_step_s under |a+e| <= L+r.
// It is not a source/apply-delay allowance or a replacement for swept auditing.
FiniteAxisBudget finite_axis_stopping_budget(const FiniteAxisState&,
  const FiniteAxisParameters&, double finite_hold_horizon_s) noexcept;

struct FiniteExecutionParameters {
  FiniteExecutionModel model = FiniteExecutionModel::Unspecified;
  Vec2 tube_radii{};
  Vec2 speed_observation_errors{};
  double physics_step_s = 0.001;
  double finite_hold_horizon_s = 0.0;
  double source_to_apply_delay_s = 0.0;  // nonzero delay is not covered here
  double lateral_speed_bound = 0.0;     // nonholonomic model; nonzero is refused
  double position_error_m = 0.0;
  double yaw_error_rad = 0.0;
};
struct FiniteExecutionContract {
  bool admitted = false;  // mathematical declared-model admission only
  FiniteExecutionReason reason = FiniteExecutionReason::InvalidParameters;
  std::array<FiniteAxisContract, 2> axes{};
  InputBox net_box{};
  InputBox raw_box{};
};

// Uses original DriveParameters::net_limits and actuator_box_for_net;
// r and the unchanged stop rates are taken from drive/stopping respectively.
// net_limits already deducts damping and residual reserves for raw requests;
// r is separately used to bound the actual NET trajectory on every prefix.
FiniteExecutionContract finite_execution_contract(const State&,
  const DriveParameters&, const StoppingParameters&,
  const FiniteExecutionParameters&) noexcept;

struct FiniteExecutionBudget {
  bool admitted = false;
  FiniteExecutionReason reason = FiniteExecutionReason::InvalidParameters;
  std::array<FiniteAxisBudget, 2> axes{};
  double centre_position_upper_m = 0.0;
  double yaw_upper_rad = 0.0;
  double body_point_motion_upper_m = 0.0;
  double finite_hold_body_motion_upper_m = 0.0;
};

// For a rectangular body with corner radius R, any body-point displacement
// is bounded by position_error + integral |v| + R*(yaw_error + integral |w|).
// This is a local motion budget, not a wall/peer clearance certificate.
FiniteExecutionBudget finite_execution_stopping_budget(const State&,
  const DriveParameters&, const StoppingParameters&, const Rectangle&,
  const FiniteExecutionParameters&) noexcept;

}  // namespace amr_control_core
