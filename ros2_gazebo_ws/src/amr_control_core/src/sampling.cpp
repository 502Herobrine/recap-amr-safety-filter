#include "amr_control_core/sampling.hpp"

#include <algorithm>
#include <limits>

namespace amr_control_core {
namespace {
Vec2 unit_axis(Vec2 axis) {
  // Match the original np.linalg.norm(axis) arithmetic. A hypot rewrite can
  // move an almost-unit body axis by one ulp; the endpoint inverse budget
  // amplifies that projected-gap difference by 1/dt^2.
  const double norm = std::sqrt(dot(axis, axis));
  if (!finite(axis) || std::abs(norm - 1) > 1e-10)
    throw std::invalid_argument("A unit separating axis is required");
  return {axis[0] / norm, axis[1] / norm};
}
void add_cycle_row(FrozenAxisCycleRows& out, const VertexJet& first, const VertexJet& second,
                   int i, int j, double clearance, double remainder, bool static_second, double error) {
  const double h = second.position - first.position - clearance;
  const double hdot = second.velocity - first.velocity;
  const double lf2 = static_second ? -first.drift : second.drift - first.drift;
  out.minimum_h = std::min(out.minimum_h, h);
  const double requirement = gap_acceleration_requirement(h, hdot, out.dt);
  if (!std::isfinite(requirement)) {
    const auto reason = h < 0 ? CycleGapDiagnostic::Reason::NegativeInitialGap :
      h == 0 ? CycleGapDiagnostic::Reason::ClosingAtZeroGap : CycleGapDiagnostic::Reason::NonfiniteRequirement;
    out.diagnostics.push({{i, j}, h, hdot, reason});
    return;
  }
  out.rows.push({h, hdot, lf2, lf2 - error - remainder * out.dt / 3 - requirement,
    {{{-first.gain[0], -first.gain[1]}, static_second ? Vec2{0, 0} : second.gain}},
    requirement, error, remainder, out.dt, {i, j}});
}
}

BodyBounds body_bounds(const State& state, const Rectangle& shape, const DriveParameters& drive,
                        const InputBox& box, double dt) {
  const auto limits = drive.net_limits();
  if (!box.valid() || !finite(state) || !std::isfinite(dt) || dt <= 0 ||
      box.lower[0] < -limits[0] - 1e-12 || box.lower[1] < -limits[1] - 1e-12 ||
      box.upper[0] > limits[0] + 1e-12 || box.upper[1] > limits[1] + 1e-12)
    throw std::invalid_argument("Cycle net box exceeds compensated input authority");
  const double A = std::max(std::abs(box.lower[0]), std::abs(box.upper[0]));
  const double B = std::max(std::abs(box.lower[1]), std::abs(box.upper[1]));
  const double V = std::max({std::abs(state[3]), std::abs(state[3] + box.lower[0] * dt),
                            std::abs(state[3] + box.upper[0] * dt)});
  const double W = std::max({std::abs(state[4]), std::abs(state[4] + box.lower[1] * dt),
                            std::abs(state[4] + box.upper[1] * dt)});
  return {std::hypot(V * W * W, 2 * A * W + V * B) +
            shape.radius() * std::hypot(3 * B * W, W * W * W),
          V * drive.residual_omega_bound,
          drive.residual_v_bound + shape.radius() * drive.residual_omega_bound};
}
double harmonic_absolute_maximum(double a, double b, double lower, double upper) {
  const double phase = std::atan2(b, a), amplitude = std::hypot(a, b);
  if (std::ceil((lower - phase) / kPi) <= std::floor((upper - phase) / kPi)) return amplitude;
  return std::min(amplitude, std::max(std::abs(a * std::cos(lower) + b * std::sin(lower)),
                                    std::abs(a * std::cos(upper) + b * std::sin(upper))));
}
std::array<double, 4> wall_residual_bounds(const State& state, const Rectangle& shape,
  const DriveParameters& drive, const Vec2& axis, double dt, const InputBox& box, double yaw_error) {
  if (!std::isfinite(yaw_error) || yaw_error < 0)
    throw std::invalid_argument("Initial yaw error bound must be finite nonnegative");
  const double radius = yaw_error + std::abs(state[4]) * dt +
    .5 * (std::max(std::abs(box.lower[1]), std::abs(box.upper[1])) + drive.residual_omega_bound) * dt * dt;
  const double lower = state[2] - radius, upper = state[2] + radius;
  const double translation = harmonic_absolute_maximum(axis[0], axis[1], lower, upper);
  std::array<double, 4> errors{};
  for (int k = 0; k < 4; ++k) {
    const auto point = rotated_corner({0, 0, 0, 0, 0}, shape, k);
    const double rotation = harmonic_absolute_maximum(axis[1] * point[0] - axis[0] * point[1],
      -axis[0] * point[0] - axis[1] * point[1], lower, upper);
    errors[k] = drive.residual_v_bound * translation + drive.residual_omega_bound * rotation;
  }
  return errors;
}
std::array<VertexJet, 4> vertex_jets(const State& state, const Rectangle& shape,
  const DriveParameters& drive, const Vec2& axis) {
  const double c = std::cos(state[2]), s = std::sin(state[2]);
  const Vec2 e{c, s}, Je{-s, c};
  const auto f = damping(state, drive);
  std::array<VertexJet, 4> result{};
  for (int k = 0; k < 4; ++k) {
    const auto r = rotated_corner(state, shape, k);
    const Vec2 Jr{-r[1], r[0]};
    const Vec2 position{state[0] + r[0], state[1] + r[1]};
    const Vec2 velocity{state[3] * e[0] + state[4] * Jr[0], state[3] * e[1] + state[4] * Jr[1]};
    const Vec2 drift{f[0] * e[0] + state[3] * state[4] * Je[0] + f[1] * Jr[0] - state[4] * state[4] * r[0],
                    f[0] * e[1] + state[3] * state[4] * Je[1] + f[1] * Jr[1] - state[4] * state[4] * r[1]};
    result[k] = {dot(axis, position), dot(axis, velocity), dot(axis, drift),
                 {drive.b_v * dot(axis, e), drive.b_omega * dot(axis, Jr)}};
  }
  return result;
}
double gap_acceleration_requirement(double h, double hdot, double dt) {
  if (!std::isfinite(h) || !std::isfinite(hdot) || !std::isfinite(dt) || dt <= 0)
    throw std::invalid_argument("Gap, derivative and positive hold must be finite");
  if (h < 0 || (h == 0 && hdot < 0)) return std::numeric_limits<double>::infinity();
  if (h > 0 && hdot < 0 && -hdot * dt > 2 * h) return hdot * hdot / (2 * h);
  return -2 * (h + hdot * dt) / (dt * dt);
}
double CycleSeparationRow::residual(const Gain& controls) const noexcept {
  return dot(gains[0], controls[0]) + dot(gains[1], controls[1]) + drift;
}
double CycleSeparationRow::effective_acceleration(const Gain& controls) const noexcept {
  return residual(controls) + required_acceleration;
}
double CycleSeparationRow::minimum_cycle_lower_bound(const Gain& controls) const noexcept {
  const double a = effective_acceleration(controls);
  const double end = h + hdot * dt + 0.5 * a * dt * dt;
  double minimum = std::min(h, end);
  if (a > 0 && hdot < 0) {
    const double time = -hdot / a;
    if (time < dt) minimum = std::min(minimum, h - hdot * hdot / (2 * a));
  }
  return minimum;
}
double FrozenAxisCycleRows::minimum_cycle_lower_bound(const Gain& controls) const noexcept {
  if (!admissible) return -std::numeric_limits<double>::infinity();
  double result = std::numeric_limits<double>::infinity();
  for (const auto& row : rows) result = std::min(result, row.minimum_cycle_lower_bound(controls));
  return result;
}
FrozenAxisCycleRows frozen_axis_cycle_rows(const std::array<State, 2>& states,
  const std::array<Rectangle, 2>& shapes, const std::array<DriveParameters, 2>& drives, Vec2 axis,
  double clearance, double dt, const std::array<InputBox, 2>& boxes, bool static_second) {
  if (!std::isfinite(clearance) || clearance < 0 || !std::isfinite(dt) || dt <= 0)
    throw std::invalid_argument("Protected clearance nonnegative and hold positive are required");
  axis = unit_axis(axis);
  if (static_second && (states[1][3] != 0 || states[1][4] != 0))
    throw std::invalid_argument("A static second body must have zero velocity");
  if (axis[0] * (states[1][0] - states[0][0]) + axis[1] * (states[1][1] - states[0][1]) < 0) {
    axis[0] = -axis[0]; axis[1] = -axis[1];
  }
  const std::array<BodyBounds, 2> bounds{
    body_bounds(states[0], shapes[0], drives[0], boxes[0], dt),
    static_second ? BodyBounds{} : body_bounds(states[1], shapes[1], drives[1], boxes[1], dt)};
  FrozenAxisCycleRows result{};
  result.axis = axis; result.dt = dt; result.static_second = static_second;
  result.jerk_bounds = {bounds[0].jerk, bounds[1].jerk};
  result.residual_transport_rates = {bounds[0].residual_transport, bounds[1].residual_transport};
  result.acceleration_error = bounds[0].acceleration_error + bounds[1].acceleration_error;
  const double remainder = bounds[0].jerk + bounds[1].jerk +
    bounds[0].residual_transport + bounds[1].residual_transport;
  const std::array<std::array<VertexJet, 4>, 2> jets{
    vertex_jets(states[0], shapes[0], drives[0], axis), vertex_jets(states[1], shapes[1], drives[1], axis)};
  int static_corner = 0;
  for (int k = 1; k < 4; ++k) if (jets[1][k].position < jets[1][static_corner].position) static_corner = k;
  for (int i = 0; i < 4; ++i) {
    if (static_second)
      add_cycle_row(result, jets[0][i], jets[1][static_corner], i, static_corner, clearance, remainder, true, result.acceleration_error);
    else for (int j = 0; j < 4; ++j)
      add_cycle_row(result, jets[0][i], jets[1][j], i, j, clearance, remainder, false, result.acceleration_error);
  }
  result.admissible = result.diagnostics.size == 0;
  if (!result.admissible) result.rows.clear();
  return result;
}
FrozenAxisCycleRows wall_cycle_rows(const State& state, const Rectangle& shape,
  const DriveParameters& drive, const Wall& wall, double clearance, double dt, const InputBox& box, double yaw_error) {
  if (!std::isfinite(clearance) || clearance < 0 || !std::isfinite(dt) || dt <= 0 ||
      !std::isfinite(wall.offset)) throw std::invalid_argument("Invalid wall period parameters");
  const double norm = std::sqrt(dot(wall.normal, wall.normal));
  const Vec2 axis = unit_axis(wall.normal);
  const double offset = wall.offset / norm;
  const auto bounds = body_bounds(state, shape, drive, box, dt);
  const double remainder = bounds.jerk + bounds.residual_transport;
  FrozenAxisCycleRows result{};
  result.axis = axis; result.dt = dt; result.static_second = true;
  result.jerk_bounds = {bounds.jerk, 0}; result.residual_transport_rates = {bounds.residual_transport, 0};
  const auto errors = wall_residual_bounds(state, shape, drive, axis, dt, box, yaw_error);
  result.acceleration_error = *std::max_element(errors.begin(), errors.end());
  const auto jets = vertex_jets(state, shape, drive, axis);
  const VertexJet plane{offset, 0, 0, {0, 0}};
  for (int k = 0; k < 4; ++k) add_cycle_row(result, jets[k], plane, k, -1, clearance, remainder, true, errors[k]);
  result.admissible = result.diagnostics.size == 0;
  if (!result.admissible) result.rows.clear();
  return result;
}
std::array<Vec2, 4> sat_axes(const std::array<State, 2>& states) noexcept {
  const double ci = std::cos(states[0][2]), si = std::sin(states[0][2]);
  const double cj = std::cos(states[1][2]), sj = std::sin(states[1][2]);
  return {{{ci, si}, {-si, ci}, {cj, sj}, {-sj, cj}}};
}
FixedBuffer<Vec2, 5> cycle_axes(const std::array<State, 2>& states, const std::array<Rectangle, 2>& shapes) {
  const auto axes = sat_axes(states);
  const auto vi = corners(states[0], shapes[0]), vj = corners(states[1], shapes[1]);
  std::array<Vec2, 4> oriented{};
  std::array<double, 4> gaps{};
  std::array<int, 4> order{0, 1, 2, 3};
  const Vec2 delta{states[1][0] - states[0][0], states[1][1] - states[0][1]};
  for (int k = 0; k < 4; ++k) {
    oriented[k] = axes[k];
    if (dot(axes[k], delta) < 0) { oriented[k][0] = -oriented[k][0]; oriented[k][1] = -oriented[k][1]; }
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (int corner = 0; corner < 4; ++corner) {
      lo = std::min(lo, dot(vj[corner], oriented[k]));
      hi = std::max(hi, dot(vi[corner], oriented[k]));
    }
    gaps[k] = lo - hi;
  }
  std::stable_sort(order.begin(), order.end(), [&gaps](int a, int b) {
    const double ar = std::nearbyint(gaps[a] * 1e10), br = std::nearbyint(gaps[b] * 1e10);
    return ar == br ? a < b : ar > br;
  });
  FixedBuffer<Vec2, 5> result{};
  auto append_axis = [&result](const Vec2& axis) {
    for (const auto& previous : result) if (std::abs(dot(axis, previous)) > 1 - 1e-12) return;
    result.push(axis);
  };
  for (int k : order) append_axis(oriented[k]);
  constexpr std::array<int, 4> boundary{0, 1, 3, 2};
  const std::array<std::array<Vec2, 4>, 2> vertices{vi, vj};
  double best_sq = std::numeric_limits<double>::infinity(), best_rounded = best_sq;
  Vec2 best_delta{};
  for (int owner = 0; owner < 2; ++owner) for (int vertex = 0; vertex < 4; ++vertex) {
    const auto point = vertices[owner][boundary[vertex]];
    for (int edge = 0; edge < 4; ++edge) {
      const auto start = vertices[1 - owner][boundary[edge]];
      const auto end = vertices[1 - owner][boundary[(edge + 1) % 4]];
      const Vec2 direction{end[0] - start[0], end[1] - start[1]};
      const Vec2 from{point[0] - start[0], point[1] - start[1]};
      const double fraction = std::clamp(dot(from, direction) / dot(direction, direction), 0.0, 1.0);
      const Vec2 closest{start[0] + fraction * direction[0], start[1] + fraction * direction[1]};
      const Vec2 d = owner == 0 ? Vec2{closest[0] - point[0], closest[1] - point[1]} :
                                  Vec2{point[0] - closest[0], point[1] - closest[1]};
      const double squared = dot(d, d), rounded = std::nearbyint(squared * 1e14);
      if (rounded < best_rounded) { best_sq = squared; best_rounded = rounded; best_delta = d; }
    }
  }
  if (best_sq > 0) {
    const double length = std::sqrt(best_sq);
    append_axis({best_delta[0] / length, best_delta[1] / length});
  }
  return result;
}

double endpoint_acceleration_requirement(double ch, double cd, double dt, const BrakingParameters& p) {
  if (!std::isfinite(ch) || !std::isfinite(cd) || !std::isfinite(dt) || dt <= 0)
    throw std::invalid_argument("Finite endpoint coefficients and positive period are required");
  const double boundary = -2 * ch / (dt * dt);
  double result;
  if (p.k1 > 0) {
    const double root = -(cd + p.k1 * ch) / (dt + p.k1 * dt * dt / 2);
    result = std::max(boundary, root);
  } else if (cd + dt * boundary >= 0) result = boundary;
  else {
    const double scale = std::sqrt(2 * p.eta * p.a_eff);
    const double b = ch - dt * cd / 2;
    const double c = 2 * scale * std::sqrt(p.epsilon_h) + dt * scale * scale / 2;
    const double d_star = -2 * scale * scale * b / (c + std::hypot(c, 2 * scale * std::sqrt(b)));
    result = (d_star - cd) / dt;
  }
  if (!std::isfinite(result)) throw std::invalid_argument("Endpoint acceleration threshold is not finite");
  return result;
}
Vec3 PairEndpointRow::endpoint_lower(const Gain& controls, const BrakingParameters& p) const {
  const double a = period_row.lf2 + dot(period_row.gains[0], controls[0]) + dot(period_row.gains[1], controls[1]);
  const double h = ch + 0.5 * period_row.dt * period_row.dt * a;
  const double d = cd + period_row.dt * a;
  return {h, d, d + alpha_brk(h, p)};
}
Vec3 PairEndpointCertificate::minimum_endpoint_lower(const Gain& controls, const BrakingParameters& p) const {
  if (!admissible) {
    const double negative = -std::numeric_limits<double>::infinity();
    return {negative, negative, negative};
  }
  Vec3 result{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
              std::numeric_limits<double>::infinity()};
  for (const auto& row : rows) {
    const auto lower = row.endpoint_lower(controls, p);
    for (int k = 0; k < 3; ++k) result[k] = std::min(result[k], lower[k]);
  }
  return result;
}
namespace {
PairEndpointCertificate fixed_axis_endpoint_certificate(const FrozenAxisCycleRows& period,
  double qd, double reserve, const BrakingParameters& p, Vec2 endpoint_error) {
  PairEndpointCertificate result{};
  result.numerical_reserve = reserve;
  result.velocity_remainder_rate = qd;
  result.minimum_initial_h = std::numeric_limits<double>::infinity();
  result.minimum_initial_psi = std::numeric_limits<double>::infinity();
  for (const auto& row : period.rows) {
    const double h = row.h - reserve;
    const double psi = row.hdot + alpha_brk(h, p);
    double ch = h + row.hdot * row.dt - row.acceleration_error * row.dt * row.dt / 2;
    ch -= row.remainder_rate * row.dt * row.dt * row.dt / 6;
    double cd = row.hdot - row.acceleration_error * row.dt - qd * row.dt * row.dt / 2;
    if (endpoint_error[0] != 0) ch -= endpoint_error[0];
    if (endpoint_error[1] != 0) cd -= endpoint_error[1];
    const double a_end = endpoint_acceleration_requirement(ch, cd, row.dt, p);
    const double required = std::max(row.required_acceleration,
      a_end - row.acceleration_error - row.remainder_rate * row.dt / 3);
    CycleSeparationRow strengthened = row;
    strengthened.required_acceleration = required;
    strengthened.drift = row.lf2 - row.acceleration_error - row.remainder_rate * row.dt / 3 - required;
    result.rows.push({row, strengthened, h, psi, ch, cd, qd, a_end});
    result.minimum_initial_h = std::min(result.minimum_initial_h, h);
    result.minimum_initial_psi = std::min(result.minimum_initial_psi, psi);
  }
  result.admissible = result.minimum_initial_h >= 0 && result.minimum_initial_psi >= 0;
  if (!result.admissible) result.reason = PairEndpointCertificate::Reason::InitialBrakingNotQualified;
  return result;
}
double endpoint_velocity_transport(const State& state, const Rectangle& shape,
  const DriveParameters& drive, const InputBox& box, double dt) {
  const double v = std::max({std::abs(state[3]), std::abs(state[3] + box.lower[0] * dt),
                            std::abs(state[3] + box.upper[0] * dt)});
  const double w = std::max({std::abs(state[4]), std::abs(state[4] + box.lower[1] * dt),
                            std::abs(state[4] + box.upper[1] * dt)});
  return (v + shape.radius() * w) * drive.residual_omega_bound;
}
Vec2 pose_endpoint_error(const State& state, const Rectangle& shape,
  const DriveParameters& drive, const InputBox& box, double dt, Vec2 pose_error) {
  const double v = std::max({std::abs(state[3]), std::abs(state[3] + box.lower[0] * dt),
                            std::abs(state[3] + box.upper[0] * dt)});
  const double w = std::max({std::abs(state[4]), std::abs(state[4] + box.lower[1] * dt),
                            std::abs(state[4] + box.upper[1] * dt)});
  const double chord = 2 * std::sin(std::min(pose_error[1], kPi) / 2), r = shape.radius();
  return {2 * pose_error[0] + 2 * r * chord + v * pose_error[1] * dt,
          (2 * (v + r * w) + (drive.residual_v_bound + r * drive.residual_omega_bound) * dt) * chord};
}
}

PairEndpointCertificate pair_endpoint_certificate(const FrozenAxisCycleRows& period,
  const std::array<State, 2>& states, const std::array<Rectangle, 2>& shapes,
  const std::array<DriveParameters, 2>& drives, const std::array<InputBox, 2>& boxes,
  double reserve, const BrakingParameters& p, Vec2 pose_error_bounds) {
  if (period.static_second || period.rows.size != 16 || !period.admissible) {
    PairEndpointCertificate result{};
    result.numerical_reserve = reserve;
    result.reason = PairEndpointCertificate::Reason::IncompletePairPeriod;
    return result;
  }
  if (!std::isfinite(reserve) || reserve < 0)
    throw std::invalid_argument("Pair endpoint numerical reserve must be nonnegative");
  double transport = 0;
  for (int body = 0; body < 2; ++body)
    transport += endpoint_velocity_transport(states[body], shapes[body], drives[body], boxes[body], period.dt);
  const double qd = period.jerk_bounds[0] + period.jerk_bounds[1] + transport;
  Vec2 error{};
  for (int body = 0; body < 2; ++body) {
    const auto debit = pose_endpoint_error(states[body], shapes[body], drives[body], boxes[body], period.dt, pose_error_bounds);
    for (int k = 0; k < 2; ++k) error[k] += debit[k];
  }
  return fixed_axis_endpoint_certificate(period, qd, reserve, p, error);
}

WallEndpointCertificate wall_endpoint_certificate(const FrozenAxisCycleRows& period,
  const State& state, const Rectangle& shape, const DriveParameters& drive, const InputBox& box,
  double reserve, const BrakingParameters& p, Vec2 pose_error_bounds) {
  if (!std::isfinite(reserve) || reserve < 0)
    throw std::invalid_argument("Wall endpoint numerical reserve must be nonnegative");
  bool complete = period.static_second && period.admissible && period.rows.size == 4;
  for (std::size_t k = 0; k < period.rows.size; ++k)
    complete = complete && period.rows[k].corners == std::array<int, 2>{static_cast<int>(k), -1} &&
      period.rows[k].gains[1] == Vec2{0, 0};
  if (!complete) {
    WallEndpointCertificate result{};
    result.numerical_reserve = reserve;
    result.reason = WallEndpointCertificate::Reason::IncompleteWallPeriod;
    return result;
  }
  const double qd = period.jerk_bounds[0] + period.jerk_bounds[1] +
    endpoint_velocity_transport(state, shape, drive, box, period.dt);
  return fixed_axis_endpoint_certificate(period, qd, reserve, p,
    pose_endpoint_error(state, shape, drive, box, period.dt, pose_error_bounds));
}

}  // namespace amr_control_core
