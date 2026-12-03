#include "amr_control_core/finite_execution.hpp"
#include "amr_control_core/geometry.hpp"

#include <cfenv>
#include <cmath>
#include <limits>

#ifdef __FAST_MATH__
#error "Finite execution interval bounds require fast-math disabled"
#endif

static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53,
              "Finite execution interval bounds require IEEE binary64");

namespace amr_control_core {
namespace {
// Error-free sum / FMA residual bounds assume IEEE binary64, round-to-nearest,
// no fast-math and no intermediate under/overflow. Refuse extreme values so
// the smallest two-product residual remains normal (2^-900 * 2^-106 > 2^-1022).
bool supported(double value) noexcept {
  const double magnitude = std::abs(value);
  return std::isfinite(value) && (value == 0.0 ||
    (magnitude >= std::ldexp(1.0, -900) && magnitude <= std::ldexp(1.0, 900)));
}
double invalid_number() noexcept { return std::numeric_limits<double>::quiet_NaN(); }
double rounded(double value, double error, bool upper) noexcept {
  if (!supported(value) || !std::isfinite(error)) return invalid_number();
  if ((upper && error > 0.0) || (!upper && error < 0.0))
    value = std::nextafter(value, upper ? std::numeric_limits<double>::infinity() :
                                       -std::numeric_limits<double>::infinity());
  return supported(value) ? value : invalid_number();
}
double add(double first, double second, bool upper) noexcept {
  const double sum = first + second;
  if (!supported(first) || !supported(second) || !supported(sum)) return invalid_number();
  const double tail = sum - first;
  const double error = (first - (sum - tail)) + (second - tail);
  return rounded(sum, error, upper);
}
double multiply(double first, double second, bool upper) noexcept {
  const double product = first * second;
  if (!supported(first) || !supported(second) || !supported(product) ||
      (product == 0.0 && first != 0.0 && second != 0.0)) return invalid_number();
  return rounded(product, std::fma(first, second, -product), upper);
}
double divide(double numerator, double denominator, bool upper) noexcept {
  if (!supported(numerator) || !supported(denominator) || denominator <= 0.0) return invalid_number();
  const double quotient = numerator / denominator;
  if (!supported(quotient) || (quotient == 0.0 && numerator != 0.0)) return invalid_number();
  const double product = quotient * denominator;
  if (!supported(product)) return invalid_number();
  return rounded(quotient, std::fma(-quotient, denominator, numerator), upper);
}
double up_add(double a, double b) noexcept { return add(a, b, true); }
double up_sub(double a, double b) noexcept { return add(a, -b, true); }
double down_sub(double a, double b) noexcept { return add(a, -b, false); }
double up_mul(double a, double b) noexcept { return multiply(a, b, true); }
double down_mul(double a, double b) noexcept { return multiply(a, b, false); }
double up_div(double a, double b) noexcept { return divide(a, b, true); }
double down_div(double a, double b) noexcept { return divide(a, b, false); }

FiniteExecutionReason axis_parameters(const FiniteAxisParameters& p) noexcept {
  if (std::fegetround() != FE_TONEAREST) return FiniteExecutionReason::UnsupportedNumericRange;
  for (const double value : {p.net_limit, p.residual_bound, p.tube_radius,
                            p.stop_rate, p.control_period_s, p.physics_step_s}) {
    if (!std::isfinite(value)) return FiniteExecutionReason::InvalidParameters;
    if (!supported(value)) return FiniteExecutionReason::UnsupportedNumericRange;
  }
  if (p.net_limit <= 0.0 || p.residual_bound < 0.0 || p.tube_radius < 0.0 ||
      p.stop_rate <= 0.0 || p.control_period_s <= 0.0 || p.physics_step_s <= 0.0 ||
      p.physics_step_s > p.control_period_s) return FiniteExecutionReason::InvalidParameters;
  const double authority = up_add(p.stop_rate, p.residual_bound);
  const double hold_error = up_mul(p.residual_bound, p.control_period_s);
  if (!std::isfinite(authority) || !std::isfinite(hold_error)) return FiniteExecutionReason::UnsupportedNumericRange;
  if (authority > p.net_limit) return FiniteExecutionReason::InsufficientRobustStopAuthority;
  if (p.tube_radius < hold_error) return FiniteExecutionReason::TubeBelowResidualHold;
  return FiniteExecutionReason::Accepted;
}
FiniteExecutionReason state_interval(const FiniteAxisState& s) noexcept {
  if (!std::isfinite(s.lower) || !std::isfinite(s.upper) || s.lower > s.upper)
    return FiniteExecutionReason::InvalidStateInterval;
  return supported(s.lower) && supported(s.upper) ? FiniteExecutionReason::Accepted :
                                                  FiniteExecutionReason::UnsupportedNumericRange;
}
FiniteExecutionReason execution_parameters(const FiniteExecutionParameters& p) noexcept {
  if (p.model != FiniteExecutionModel::PointwiseHeldNet) return FiniteExecutionReason::UnsupportedModel;
  for (const double value : {p.tube_radii[0], p.tube_radii[1], p.speed_observation_errors[0],
      p.speed_observation_errors[1], p.physics_step_s, p.finite_hold_horizon_s,
      p.source_to_apply_delay_s, p.lateral_speed_bound, p.position_error_m, p.yaw_error_rad})
    if (!std::isfinite(value) || value < 0.0) return FiniteExecutionReason::InvalidParameters;
    else if (!supported(value)) return FiniteExecutionReason::UnsupportedNumericRange;
  if (p.source_to_apply_delay_s != 0.0) return FiniteExecutionReason::UnsupportedApplyDelay;
  if (p.lateral_speed_bound != 0.0) return FiniteExecutionReason::UnsupportedLateralMotion;
  return FiniteExecutionReason::Accepted;
}
bool valid_drive(const DriveParameters& d) noexcept {
  for (const double value : {d.b_v, d.b_omega, d.a_min, d.a_max, d.alpha_max,
      d.damping_v_bound, d.damping_omega_bound, d.damping_v_slope, d.damping_omega_slope,
      d.residual_v_bound, d.residual_omega_bound}) if (!supported(value)) return false;
  return d.b_v > 0.0 && d.b_omega > 0.0 && d.a_min < 0.0 && d.a_max > 0.0 && d.alpha_max > 0.0 &&
    d.damping_v_bound >= 0.0 && d.damping_omega_bound >= 0.0 && d.damping_v_slope >= 0.0 &&
    d.damping_omega_slope >= 0.0 && d.residual_v_bound >= 0.0 && d.residual_omega_bound >= 0.0;
}
FiniteAxisParameters axis(const DriveParameters& d, const StoppingParameters& stopping,
                          const FiniteExecutionParameters& p, std::size_t k) noexcept {
  return {d.net_limits()[k], d.residual_bounds()[k], p.tube_radii[k],
          k == 0 ? stopping.a_stop : stopping.alpha_stop, stopping.dt, p.physics_step_s};
}
FiniteAxisState measured_axis(const State& state, const FiniteExecutionParameters& p,
                             std::size_t k) noexcept {
  return {down_sub(state[3 + k], p.speed_observation_errors[k]),
          up_add(state[3 + k], p.speed_observation_errors[k])};
}
}  // namespace

const char* finite_execution_reason(FiniteExecutionReason reason) noexcept {
  switch (reason) {
    case FiniteExecutionReason::Accepted: return "declared_finite_model_admitted";
    case FiniteExecutionReason::InvalidParameters: return "invalid_finite_parameters";
    case FiniteExecutionReason::InvalidState: return "invalid_finite_state";
    case FiniteExecutionReason::InvalidStateInterval: return "invalid_finite_state_interval";
    case FiniteExecutionReason::UnsupportedNumericRange: return "unsupported_finite_numeric_range";
    case FiniteExecutionReason::UnsupportedModel: return "pointwise_held_NET_model_not_declared";
    case FiniteExecutionReason::UnsupportedApplyDelay: return "finite_source_apply_delay_not_supported";
    case FiniteExecutionReason::UnsupportedLateralMotion: return "finite_lateral_motion_not_supported";
    case FiniteExecutionReason::TubeBelowResidualHold: return "tube_below_residual_times_hold";
    case FiniteExecutionReason::TubeBelowObservationAndResidualHold: return "tube_below_observation_width_and_residual_hold";
    case FiniteExecutionReason::InsufficientRobustStopAuthority: return "residual_leaves_insufficient_original_stop_authority";
    case FiniteExecutionReason::EmptyRobustNetInterval: return "empty_finite_robust_NET_interval";
    case FiniteExecutionReason::InvalidDrive: return "invalid_finite_drive";
    case FiniteExecutionReason::OriginalRawMappingRejected: return "original_raw_NET_mapping_rejected";
    case FiniteExecutionReason::NonfiniteBudget: return "nonfinite_finite_stop_budget";
  }
  return "unknown_finite_execution_reason";
}

FiniteAxisContract finite_axis_contract(const FiniteAxisState& s, const FiniteAxisParameters& p) noexcept {
  FiniteAxisContract result;
  result.reason = axis_parameters(p);
  if (result.reason != FiniteExecutionReason::Accepted) return result;
  result.reason = state_interval(s);
  if (result.reason != FiniteExecutionReason::Accepted) return result;
  const double decrement = up_mul(p.stop_rate, p.control_period_s);
  const double negative_target = down_sub(-s.lower, decrement);
  const double positive_target = down_sub(s.upper, decrement);
  if (!std::isfinite(decrement) || !std::isfinite(negative_target) || !std::isfinite(positive_target)) {
    result.reason = FiniteExecutionReason::UnsupportedNumericRange; return result;
  }
  result.endpoint_lower = -std::max(p.tube_radius, negative_target);
  result.endpoint_upper = std::max(p.tube_radius, positive_target);
  const double lower = up_add(up_div(up_sub(result.endpoint_lower, s.lower), p.control_period_s), p.residual_bound);
  const double upper = down_sub(down_div(down_sub(result.endpoint_upper, s.upper), p.control_period_s), p.residual_bound);
  if (!std::isfinite(lower) || !std::isfinite(upper)) {
    result.reason = FiniteExecutionReason::UnsupportedNumericRange; return result;
  }
  result.net_lower = std::max(-p.net_limit, lower);
  result.net_upper = std::min(p.net_limit, upper);
  if (result.net_lower > result.net_upper) {
    result.reason = FiniteExecutionReason::EmptyRobustNetInterval; return result;
  }
  result.initially_in_tube = s.lower >= -p.tube_radius && s.upper <= p.tube_radius;
  result.endpoint_magnitude_upper = std::max(-result.endpoint_lower, result.endpoint_upper);
  result.endpoint_in_tube = result.endpoint_magnitude_upper <= p.tube_radius;
  result.whole_hold_magnitude_upper = std::max({p.tube_radius, std::abs(s.lower), std::abs(s.upper)});
  result.reason = FiniteExecutionReason::Accepted; result.admitted = true;
  return result;
}

FiniteAxisBudget finite_axis_stopping_budget(const FiniteAxisState& s, const FiniteAxisParameters& p,
                                           double hold_horizon) noexcept {
  FiniteAxisBudget result;
  const auto contract = finite_axis_contract(s, p);
  result.reason = contract.reason;
  if (!contract.admitted) return result;
  const double observer_radius = up_div(up_sub(s.upper, s.lower), 2.0);
  const double required_radius = up_add(observer_radius, up_mul(p.residual_bound, p.control_period_s));
  if (!std::isfinite(required_radius)) { result.reason = FiniteExecutionReason::UnsupportedNumericRange; return result; }
  if (required_radius > p.tube_radius) {
    result.reason = FiniteExecutionReason::TubeBelowObservationAndResidualHold; return result;
  }
  if (!std::isfinite(hold_horizon) || hold_horizon < 0.0) {
    result.reason = FiniteExecutionReason::InvalidParameters; return result;
  }
  if (!supported(hold_horizon)) { result.reason = FiniteExecutionReason::UnsupportedNumericRange; return result; }
  const double q = std::max(std::abs(s.lower), std::abs(s.upper));
  if (q > p.tube_radius) {
    const double gap = up_sub(q, p.tube_radius);
    const double count = std::ceil(up_div(gap, down_mul(p.stop_rate, p.control_period_s)));
    // Avoid a rounded double-to-uint64 boundary and unreasonable finite work contracts.
    if (!std::isfinite(count) || count < 1.0 || count > 0x1p52) {
      result.reason = FiniteExecutionReason::NonfiniteBudget; return result;
    }
    result.stopping_periods_upper = static_cast<std::uint64_t>(count);
    result.stopping_time_upper_s = up_mul(count, p.control_period_s);
    result.continuous_stop_distance_upper = up_div(up_mul(gap, up_add(q, p.tube_radius)), down_mul(2.0, p.stop_rate));
    result.control_period_remainder_upper = up_add(up_mul(p.tube_radius, p.control_period_s),
      up_div(up_mul(p.stop_rate, up_mul(p.control_period_s, p.control_period_s)), 8.0));
    result.sampled_stop_distance_upper = up_add(result.continuous_stop_distance_upper,
                                              result.control_period_remainder_upper);
  }
  const double speed = std::max(q, p.tube_radius);
  result.physics_edge_remainder_upper = up_add(up_mul(speed, p.physics_step_s),
    up_div(up_mul(up_add(p.net_limit, p.residual_bound), up_mul(p.physics_step_s, p.physics_step_s)), 2.0));
  result.finite_hold_distance_upper = up_mul(p.tube_radius, hold_horizon);
  result.total_distance_upper = up_add(up_add(result.sampled_stop_distance_upper,
    result.physics_edge_remainder_upper), result.finite_hold_distance_upper);
  for (const double value : {result.stopping_time_upper_s, result.continuous_stop_distance_upper,
      result.control_period_remainder_upper, result.sampled_stop_distance_upper,
      result.physics_edge_remainder_upper, result.finite_hold_distance_upper, result.total_distance_upper})
    if (!std::isfinite(value) || value < 0.0) { result.reason = FiniteExecutionReason::NonfiniteBudget; return result; }
  result.admitted = true; result.reason = FiniteExecutionReason::Accepted;
  return result;
}

FiniteExecutionContract finite_execution_contract(const State& state, const DriveParameters& d,
    const StoppingParameters& stopping, const FiniteExecutionParameters& p) noexcept {
  FiniteExecutionContract result;
  result.reason = execution_parameters(p);
  if (result.reason != FiniteExecutionReason::Accepted) return result;
  if (!finite(state)) { result.reason = FiniteExecutionReason::InvalidState; return result; }
  if (!valid_drive(d)) { result.reason = FiniteExecutionReason::InvalidDrive; return result; }
  for (std::size_t k = 0; k < 2; ++k) {
    result.axes[k] = finite_axis_contract(measured_axis(state, p, k), axis(d, stopping, p, k));
    if (!result.axes[k].admitted) { result.reason = result.axes[k].reason; return result; }
    result.net_box.lower[k] = result.axes[k].net_lower;
    result.net_box.upper[k] = result.axes[k].net_upper;
  }
  try { result.raw_box = actuator_box_for_net(state, result.net_box, d); }
  catch (...) { result.reason = FiniteExecutionReason::OriginalRawMappingRejected; return result; }
  if (!result.raw_box.valid() || result.raw_box.lower[0] < d.a_min || result.raw_box.upper[0] > d.a_max ||
      result.raw_box.lower[1] < -d.alpha_max || result.raw_box.upper[1] > d.alpha_max) {
    result.reason = FiniteExecutionReason::OriginalRawMappingRejected; return result;
  }
  result.reason = FiniteExecutionReason::Accepted; result.admitted = true;
  return result;
}

FiniteExecutionBudget finite_execution_stopping_budget(const State& state, const DriveParameters& d,
    const StoppingParameters& stopping, const Rectangle& shape, const FiniteExecutionParameters& p) noexcept {
  FiniteExecutionBudget result;
  const auto contract = finite_execution_contract(state, d, stopping, p);
  result.reason = contract.reason;
  if (!contract.admitted) return result;
  if (!supported(shape.half_length) || !supported(shape.half_width) ||
      shape.half_length <= 0.0 || shape.half_width <= 0.0) {
    result.reason = FiniteExecutionReason::InvalidParameters; return result;
  }
  for (std::size_t k = 0; k < 2; ++k) {
    result.axes[k] = finite_axis_stopping_budget(measured_axis(state, p, k), axis(d, stopping, p, k), p.finite_hold_horizon_s);
    if (!result.axes[k].admitted) { result.reason = result.axes[k].reason; return result; }
  }
  // Upward squared norm followed by an upward root bounds the corner radius.
  const double squared_radius = up_add(up_mul(shape.half_length, shape.half_length),
                                       up_mul(shape.half_width, shape.half_width));
  const double radius = std::nextafter(std::sqrt(squared_radius), std::numeric_limits<double>::infinity());
  result.centre_position_upper_m = up_add(p.position_error_m, result.axes[0].total_distance_upper);
  result.yaw_upper_rad = up_add(p.yaw_error_rad, result.axes[1].total_distance_upper);
  result.body_point_motion_upper_m = up_add(result.centre_position_upper_m, up_mul(radius, result.yaw_upper_rad));
  result.finite_hold_body_motion_upper_m = up_add(result.axes[0].finite_hold_distance_upper,
                                                up_mul(radius, result.axes[1].finite_hold_distance_upper));
  for (const double value : {result.centre_position_upper_m, result.yaw_upper_rad,
                            result.body_point_motion_upper_m, result.finite_hold_body_motion_upper_m})
    if (!std::isfinite(value) || value < 0.0) { result.reason = FiniteExecutionReason::NonfiniteBudget; return result; }
  result.reason = FiniteExecutionReason::Accepted; result.admitted = true;
  return result;
}

}  // namespace amr_control_core
