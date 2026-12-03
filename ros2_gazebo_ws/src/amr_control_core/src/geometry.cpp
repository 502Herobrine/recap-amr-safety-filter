#include "amr_control_core/geometry.hpp"

#include <algorithm>
#include <limits>

namespace amr_control_core {
namespace {
void valid_shape(const Rectangle& shape) {
  if (!std::isfinite(shape.half_length + shape.half_width) ||
      std::min(shape.half_length, shape.half_width) <= 0)
    throw std::invalid_argument("Rectangle dimensions must be finite and positive");
}
void valid_geometry(const GeometryParameters& p) {
  if (!std::isfinite(p.epsilon_d + p.epsilon_s + p.kappa + p.pair_clearance + p.wall_clearance) ||
      std::min({p.epsilon_d, p.epsilon_s, p.kappa}) <= 0 ||
      std::min(p.pair_clearance, p.wall_clearance) < 0)
    throw std::invalid_argument("Invalid smoothing or clearance parameters");
}
void valid_braking(const BrakingParameters& p) {
  if (!std::isfinite(p.a_eff + p.eta + p.epsilon_h + p.k2 + p.k1) ||
      std::min({p.a_eff, p.epsilon_h, p.k2}) <= 0 || !(p.eta > 0 && p.eta < 1))
    throw std::invalid_argument("Invalid braking parameters");
}
void valid_wall(const Wall& w) {
  if (!finite(w.normal) || !std::isfinite(w.offset) ||
      std::abs(std::hypot(w.normal[0], w.normal[1]) - 1) > 1e-10)
    throw std::invalid_argument("Wall requires a finite offset and a unit normal");
}
double rounded_exp(double x) noexcept { return x < -746.0 ? 0.0 : std::exp(x); }
}

RadiusDerivatives radius_derivatives(double angle, const Rectangle& shape, double epsilon) {
  valid_shape(shape);
  if (!std::isfinite(angle) || !std::isfinite(epsilon) || epsilon <= 0)
    throw std::invalid_argument("Invalid smoothed support input");
  const double c = std::cos(angle), s = std::sin(angle);
  const double fc = std::hypot(c, epsilon), fs = std::hypot(s, epsilon);
  const double pc = c / fc, ps = s / fs;
  const double qc = epsilon * epsilon / (fc * fc * fc);
  const double qs = epsilon * epsilon / (fs * fs * fs);
  return {shape.half_length * fc + shape.half_width * fs,
          -shape.half_length * pc * s + shape.half_width * ps * c,
          shape.half_length * (qc * s * s - pc * c) +
            shape.half_width * (qs * c * c - ps * s)};
}

Vec2 rotated_corner(const State& state, const Rectangle& shape, int corner) noexcept {
  const double c = std::cos(state[2]), s = std::sin(state[2]);
  const double x = shape.half_length * (corner & 1 ? 1 : -1);
  const double y = shape.half_width * (corner & 2 ? 1 : -1);
  return {c * x - s * y, s * x + c * y};
}
std::array<Vec2, 4> corners(const State& state, const Rectangle& shape) noexcept {
  std::array<Vec2, 4> result{};
  for (int k = 0; k < 4; ++k) {
    const auto r = rotated_corner(state, shape, k);
    result[k] = {state[0] + r[0], state[1] + r[1]};
  }
  return result;
}

GeometryEvaluation pair_geometry(const State& qi, const State& qj, const Rectangle& si,
                                 const Rectangle& sj, const GeometryParameters& p,
                                 bool fixed_second) {
  valid_shape(si); valid_shape(sj); valid_geometry(p);
  if (!finite(qi) || !finite(qj)) throw std::invalid_argument("States must be finite");
  const std::size_t dim = fixed_second ? 3 : 6;
  std::array<GeometryEvaluation, 4> jets{};
  const double dx = qj[0] - qi[0], dy = qj[1] - qi[1];
  const std::array<Rectangle, 2> shapes{si, sj};
  const std::array<double, 2> angles{qi[2], qj[2]};
  for (std::size_t axis = 0; axis < 4; ++axis) {
    const std::size_t owner = axis / 2, ai = 3 * owner + 2;
    const double phi = angles[owner] + (axis % 2) * (kPi / 2);
    const double nx = std::cos(phi), ny = std::sin(phi), px = -ny, py = nx;
    const double z = nx * dx + ny * dy;
    Vec6 dz{};
    Mat6 hz{};
    dz[0] = -nx; dz[1] = -ny;
    if (!fixed_second) { dz[3] = nx; dz[4] = ny; }
    if (!(fixed_second && owner == 1)) {
      dz[ai] = px * dx + py * dy;
      hz[0][ai] = hz[ai][0] = -px;
      hz[1][ai] = hz[ai][1] = -py;
      if (!fixed_second) {
        hz[3][ai] = hz[ai][3] = px;
        hz[4][ai] = hz[ai][4] = py;
      }
      hz[ai][ai] = -z;
    }
    const double az = std::hypot(z, p.epsilon_d), a = z / az;
    const double b = p.epsilon_d * p.epsilon_d / (az * az * az);
    auto& jet = jets[axis];
    jet.dimension = dim;
    jet.value = az - p.epsilon_d - p.pair_clearance;
    for (std::size_t r = 0; r < dim; ++r) {
      jet.gradient[r] = a * dz[r];
      for (std::size_t t = 0; t < dim; ++t)
        jet.hessian[r][t] = b * dz[r] * dz[t] + a * hz[r][t];
    }
    for (std::size_t body = 0; body < 2; ++body) {
      const auto radius = radius_derivatives(angles[body] - phi, shapes[body], p.epsilon_s);
      jet.value -= radius.value;
      if (body == owner) continue;
      Vec6 direction{};
      if (body == 0 || !fixed_second) direction[3 * body + 2] += 1;
      if (owner == 0 || !fixed_second) direction[ai] -= 1;
      for (std::size_t r = 0; r < dim; ++r) {
        jet.gradient[r] -= radius.first * direction[r];
        for (std::size_t t = 0; t < dim; ++t)
          jet.hessian[r][t] -= radius.second * direction[r] * direction[t];
      }
    }
  }
  double top = -std::numeric_limits<double>::infinity();
  for (const auto& jet : jets) top = std::max(top, jet.value);
  std::array<double, 4> weights{};
  double total = 0;
  for (std::size_t axis = 0; axis < 4; ++axis) {
    weights[axis] = rounded_exp(p.kappa * (jets[axis].value - top));
    total += weights[axis];
  }
  GeometryEvaluation result{};
  result.dimension = dim;
  result.value = top + std::log(total / 4) / p.kappa;
  for (double& weight : weights) weight /= total;
  for (std::size_t r = 0; r < dim; ++r)
    for (std::size_t axis = 0; axis < 4; ++axis)
      result.gradient[r] += weights[axis] * jets[axis].gradient[r];
  Mat6 hessian{};
  for (std::size_t r = 0; r < dim; ++r) for (std::size_t t = 0; t < dim; ++t) {
    double mean = 0, covariance = 0;
    for (std::size_t axis = 0; axis < 4; ++axis) {
      mean += weights[axis] * jets[axis].hessian[r][t];
      covariance += weights[axis] * jets[axis].gradient[r] * jets[axis].gradient[t];
    }
    hessian[r][t] = mean + p.kappa * (covariance - result.gradient[r] * result.gradient[t]);
  }
  for (std::size_t r = 0; r < dim; ++r) for (std::size_t t = 0; t < dim; ++t)
    result.hessian[r][t] = (hessian[r][t] + hessian[t][r]) / 2;
  return result;
}

GeometryEvaluation wall_geometry(const State& state, const Wall& wall, const Rectangle& shape,
                                 const GeometryParameters& p) {
  valid_wall(wall); valid_geometry(p);
  const auto radius = radius_derivatives(state[2] - std::atan2(wall.normal[1], wall.normal[0]), shape,
                                         p.epsilon_s);
  GeometryEvaluation result{};
  result.value = wall.offset - (wall.normal[0] * state[0] + wall.normal[1] * state[1]) -
    radius.value - p.wall_clearance;
  result.gradient = {-wall.normal[0], -wall.normal[1], -radius.first, 0, 0, 0};
  result.hessian[2][2] = -radius.second;
  return result;
}
std::array<GeometryEvaluation, 4> corner_wall_geometry(
  const State& state, const Wall& wall, const Rectangle& shape, double clearance) {
  valid_wall(wall); valid_shape(shape);
  std::array<GeometryEvaluation, 4> result{};
  for (int k = 0; k < 4; ++k) {
    const auto r = rotated_corner(state, shape, k);
    const double angular = -wall.normal[0] * r[1] + wall.normal[1] * r[0];
    result[k].value = wall.offset - (wall.normal[0] * (state[0] + r[0]) +
      wall.normal[1] * (state[1] + r[1])) - clearance;
    result[k].gradient = {-wall.normal[0], -wall.normal[1], -angular, 0, 0, 0};
    result[k].hessian[2][2] = dot(wall.normal, r);
  }
  return result;
}
std::array<GeometryEvaluation, 16> frozen_pair_vertex_geometry(
  const std::array<State, 2>& states, const std::array<Rectangle, 2>& shapes,
  Vec2 axis, double clearance) {
  const double length = std::hypot(axis[0], axis[1]);
  if (!finite(axis) || length <= 0) throw std::invalid_argument("Pair axis must be nonzero");
  axis[0] /= length; axis[1] /= length;
  if (axis[0] * (states[1][0] - states[0][0]) + axis[1] * (states[1][1] - states[0][1]) < 0) {
    axis[0] = -axis[0]; axis[1] = -axis[1];
  }
  std::array<GeometryEvaluation, 16> result{};
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
    const auto ri = rotated_corner(states[0], shapes[0], i);
    const auto rj = rotated_corner(states[1], shapes[1], j);
    auto& row = result[4 * i + j];
    row.dimension = 6;
    row.gradient = {-axis[0], -axis[1], axis[0] * ri[1] - axis[1] * ri[0],
                    axis[0], axis[1], -axis[0] * rj[1] + axis[1] * rj[0]};
    row.hessian[2][2] = dot(axis, ri);
    row.hessian[5][5] = -dot(axis, rj);
    row.value = axis[0] * (states[1][0] + rj[0] - states[0][0] - ri[0]) +
      axis[1] * (states[1][1] + rj[1] - states[0][1] - ri[1]) - clearance;
  }
  return result;
}

double rectangle_distance(const State& qi, const State& qj, const Rectangle& si,
                           const Rectangle& sj) noexcept {
  const double ci = std::cos(qi[2]), sni = std::sin(qi[2]);
  const double cj = std::cos(qj[2]), snj = std::sin(qj[2]);
  const double dx = qj[0] - qi[0], dy = qj[1] - qi[1];
  const double ix = dx * ci + dy * sni, iy = -dx * sni + dy * ci;
  const double jx = dx * cj + dy * snj, jy = -dx * snj + dy * cj;
  const double c = ci * cj + sni * snj, s = ci * snj - sni * cj;
  const double ac = std::abs(c), as = std::abs(s), ni = ci * ci + sni * sni, nj = cj * cj + snj * snj;
  const double sat = std::max({
    std::abs(ix) - si.half_length * ni - sj.half_length * ac - sj.half_width * as,
    std::abs(iy) - si.half_width * ni - sj.half_length * as - sj.half_width * ac,
    std::abs(jx) - si.half_length * ac - si.half_width * as - sj.half_length * nj,
    std::abs(jy) - si.half_length * as - si.half_width * ac - sj.half_width * nj});
  if (sat <= 0) return sat;
  double squared = std::numeric_limits<double>::infinity();
  for (double sx : {-1.0, 1.0}) for (double sy : {-1.0, 1.0}) {
    const double xj = ix + sj.half_length * sx * c - sj.half_width * sy * s;
    const double yj = iy + sj.half_length * sx * s + sj.half_width * sy * c;
    const double xi = -jx + si.half_length * sx * c + si.half_width * sy * s;
    const double yi = -jy - si.half_length * sx * s + si.half_width * sy * c;
    const double exj = std::max(std::abs(xj) - si.half_length, 0.0);
    const double eyj = std::max(std::abs(yj) - si.half_width, 0.0);
    const double exi = std::max(std::abs(xi) - sj.half_length, 0.0);
    const double eyi = std::max(std::abs(yi) - sj.half_width, 0.0);
    squared = std::min({squared, exj * exj + eyj * eyj, exi * exi + eyi * eyi});
  }
  return std::sqrt(squared);
}

double alpha_brk(double h, const BrakingParameters& p) {
  valid_braking(p);
  if (!std::isfinite(h)) throw std::invalid_argument("Observed h must be finite");
  if (p.k1 > 0) return p.k1 * h;
  if (h < 0) return std::sqrt(p.eta * p.a_eff / (2 * p.epsilon_h)) * h;
  return std::sqrt(2 * p.eta * p.a_eff) * h / (std::sqrt(h + p.epsilon_h) + std::sqrt(p.epsilon_h));
}
double alpha_brk_prime(double h, const BrakingParameters& p) {
  valid_braking(p);
  if (!std::isfinite(h)) throw std::invalid_argument("Observed h must be finite");
  if (p.k1 > 0) return p.k1;
  return std::sqrt(p.eta * p.a_eff / (2 * (h < 0 ? p.epsilon_h : h + p.epsilon_h)));
}
Vec2 damping(const State& state, const DriveParameters& p) noexcept {
  return {-p.damping_v_bound * std::tanh(p.damping_v_slope * state[3] /
            (p.damping_v_bound > 0 ? p.damping_v_bound : 1.0)),
          -p.damping_omega_bound * std::tanh(p.damping_omega_slope * state[4] /
            (p.damping_omega_bound > 0 ? p.damping_omega_bound : 1.0))};
}
Vec2 net_acceleration(const State& state, const Vec2& raw, const DriveParameters& p) noexcept {
  const auto f = damping(state, p);
  return {p.b_v * raw[0] + f[0], p.b_omega * raw[1] + f[1]};
}
Vec2 raw_control(const State& state, const Vec2& net, const DriveParameters& p) noexcept {
  const auto f = damping(state, p);
  return {(net[0] - f[0]) / p.b_v, (net[1] - f[1]) / p.b_omega};
}
InputBox actuator_box_for_net(const State& state, const InputBox& net_box, const DriveParameters& p) {
  const auto limits = p.net_limits(), f = damping(state, p);
  if (!net_box.valid() || net_box.lower[0] < -limits[0] - 1e-12 ||
      net_box.lower[1] < -limits[1] - 1e-12 || net_box.upper[0] > limits[0] + 1e-12 ||
      net_box.upper[1] > limits[1] + 1e-12)
    throw std::invalid_argument("Net box exceeds guaranteed compensation budget");
  return {{(net_box.lower[0] - f[0]) / p.b_v, (net_box.lower[1] - f[1]) / p.b_omega},
          {(net_box.upper[0] - f[0]) / p.b_v, (net_box.upper[1] - f[1]) / p.b_omega}};
}
Kinematics kinematics(const State& state, const DriveParameters& p) noexcept {
  const double c = std::cos(state[2]), s = std::sin(state[2]), v = state[3], w = state[4];
  const auto f = damping(state, p);
  return {{v * c, v * s, w}, {f[0] * c - v * w * s, f[0] * s + v * w * c, f[1]},
          {{{p.b_v * c, 0}, {p.b_v * s, 0}, {0, p.b_omega}}}};
}
HOCBFEvaluation braking_hocbf(const GeometryEvaluation& geo,
                             const std::array<Kinematics, 2>& kin, const BrakingParameters& p) {
  if (geo.dimension != 3 && geo.dimension != 6) throw std::invalid_argument("Invalid geometry dimension");
  Vec6 qdot{}, qdrift{};
  const std::size_t count = geo.dimension / 3;
  for (std::size_t body = 0; body < count; ++body) for (std::size_t j = 0; j < 3; ++j) {
    qdot[3 * body + j] = kin[body].qdot[j];
    qdrift[3 * body + j] = kin[body].drift[j];
  }
  HOCBFEvaluation result{};
  result.h = geo.value;
  result.body_count = count;
  for (std::size_t r = 0; r < geo.dimension; ++r) {
    result.hdot += geo.gradient[r] * qdot[r];
    result.lf2 += geo.gradient[r] * qdrift[r];
    for (std::size_t t = 0; t < geo.dimension; ++t)
      result.lf2 += qdot[r] * geo.hessian[r][t] * qdot[t];
  }
  for (std::size_t body = 0; body < count; ++body) for (std::size_t j = 0; j < 2; ++j)
    for (std::size_t r = 0; r < 3; ++r)
      result.gains[body][j] += geo.gradient[3 * body + r] * kin[body].gains[r][j];
  result.psi1 = result.hdot + alpha_brk(result.h, p);
  result.drift = result.lf2 + alpha_brk_prime(result.h, p) * result.hdot + p.k2 * result.psi1;
  return result;
}
HOCBFEvaluation braking_hocbf(const GeometryEvaluation& geo, const State& state,
                             const DriveParameters& drive, const BrakingParameters& p) {
  return braking_hocbf(geo, std::array<Kinematics, 2>{kinematics(state, drive), {}}, p);
}
HOCBFEvaluation braking_hocbf(const GeometryEvaluation& geo, const std::array<State, 2>& states,
                             const std::array<DriveParameters, 2>& drives, const BrakingParameters& p) {
  return braking_hocbf(geo, std::array<Kinematics, 2>{kinematics(states[0], drives[0]),
                                                   kinematics(states[1], drives[1])}, p);
}
std::array<HOCBFEvaluation, 16> frozen_pair_vertex_branch(
  const std::array<State, 2>& states, const std::array<Rectangle, 2>& shapes,
  const std::array<DriveParameters, 2>& drives, Vec2 axis, double clearance, const BrakingParameters& p) {
  const auto jets = frozen_pair_vertex_geometry(states, shapes, axis, clearance);
  const std::array<Kinematics, 2> kin{kinematics(states[0], drives[0]), kinematics(states[1], drives[1])};
  std::array<HOCBFEvaluation, 16> result{};
  for (std::size_t k = 0; k < 16; ++k) result[k] = braking_hocbf(jets[k], kin, p);
  return result;
}

PairBranch frozen_static_vertex_branch(const State& state, const Rectangle& shape,
  const DriveParameters& drive, const State& obstacle, const Rectangle& obstacle_shape,
  Vec2 axis, double clearance, const BrakingParameters& p, const std::string& label) {
  const double norm = std::hypot(axis[0], axis[1]);
  if (!finite(axis) || norm <= 0) throw std::invalid_argument("A static separating axis must be nonzero");
  axis[0] /= norm; axis[1] /= norm;
  if (axis[0] * (obstacle[0] - state[0]) + axis[1] * (obstacle[1] - state[1]) < 0) {
    axis[0] = -axis[0]; axis[1] = -axis[1];
  }
  double support = std::numeric_limits<double>::infinity();
  for (const auto& vertex : corners(obstacle, obstacle_shape)) support = std::min(support, dot(vertex, axis));
  const Wall plane{axis, support, label};
  const auto geometries = corner_wall_geometry(state, plane, shape, clearance);
  const std::array<Kinematics, 2> kin{kinematics(state, drive), {}};
  PairBranch result{};
  result.label = label;
  for (const auto& geo : geometries) result.rows.push(braking_hocbf(geo, kin, p));
  return result;
}
FixedBuffer<Vec2, 2> active_wall_basis(const std::array<State, 2>& states,
  const std::array<Rectangle, 2>& shapes, const Wall* walls, std::size_t wall_count,
  double activation_distance) {
  const std::array<std::array<Vec2, 4>, 2> vertices{corners(states[0], shapes[0]), corners(states[1], shapes[1])};
  bool selected = false;
  double best = 0;
  const Wall* nearest = nullptr;
  for (std::size_t i = 0; i < wall_count; ++i) {
    // Python's semantic-label dict uses the last wall for a repeated label.
    bool superseded = false;
    for (std::size_t j = i + 1; j < wall_count; ++j) if (walls[j].label == walls[i].label) { superseded = true; break; }
    if (superseded) continue;
    const auto& wall = walls[i];
    double distance = std::numeric_limits<double>::infinity();
    for (const auto& body : vertices) {
      double projection = -std::numeric_limits<double>::infinity();
      for (const auto& point : body) projection = std::max(projection, dot(point, wall.normal));
      distance = std::min(distance, wall.offset - projection);
    }
    if (distance > activation_distance) continue;
    const double rounded = std::nearbyint(distance * 1e10);
    if (!selected || rounded < best || (rounded == best && wall.label < nearest->label)) {
      selected = true; best = rounded; nearest = &wall;
    }
  }
  FixedBuffer<Vec2, 2> result{};
  if (selected) {
    result.push({-nearest->normal[1], nearest->normal[0]});
    result.push(nearest->normal);
  }
  return result;
}
FixedBuffer<PairBranch, 3> certified_pair_branches(const std::array<State, 2>& states,
  const std::array<Rectangle, 2>& shapes, const std::array<DriveParameters, 2>& drives,
  const GeometryParameters& geometry, const BrakingParameters& braking, const Wall* walls,
  std::size_t wall_count, bool include_sat, bool include_nonrotating,
  double activation_distance, const HOCBFEvaluation* sat_evaluation) {
  FixedBuffer<PairBranch, 3> result{};
  const std::array<Kinematics, 2> kin{kinematics(states[0], drives[0]), kinematics(states[1], drives[1])};
  if (include_sat) {
    const auto sat = sat_evaluation ? *sat_evaluation : braking_hocbf(
      pair_geometry(states[0], states[1], shapes[0], shapes[1], geometry), kin, braking);
    if (sat.h >= 0 && sat.psi1 >= 0) {
      PairBranch branch{};
      branch.label = "sat";
      branch.rows.push(sat);
      result.push(branch);
    }
  }
  if (!include_nonrotating) return result;
  const auto axes = active_wall_basis(states, shapes, walls, wall_count, activation_distance);
  constexpr std::array<const char*, 2> labels{"tangent", "normal"};
  for (std::size_t i = 0; i < axes.size; ++i) {
    PairBranch branch{};
    branch.label = labels[i];
    const auto geometries = frozen_pair_vertex_geometry(states, shapes, axes[i], geometry.pair_clearance);
    bool admitted = true;
    for (const auto& geo : geometries) {
      const auto row = braking_hocbf(geo, kin, braking);
      admitted = admitted && row.h >= 0 && row.psi1 >= 0;
      branch.rows.push(row);
    }
    if (admitted) result.push(branch);
  }
  return result;
}
HOCBFEvaluation fixed_axis_smooth_evaluation(const std::array<State, 2>& states,
  const std::array<Rectangle, 2>& shapes, const std::array<DriveParameters, 2>& drives,
  const GeometryParameters& geometry, const BrakingParameters& braking, int axis) {
  if (axis != 0 && axis != 1) throw std::invalid_argument("Require fixed world axis 0 or 1");
  const double sign = states[1][axis] >= states[0][axis] ? 1 : -1;
  const double phase = axis == 0 ? 0 : kPi / 2;
  GeometryEvaluation result{};
  result.dimension = 6;
  result.value = sign * (states[1][axis] - states[0][axis]) - geometry.pair_clearance;
  result.gradient[axis] = -sign; result.gradient[3 + axis] = sign;
  for (int body = 0; body < 2; ++body) {
    const auto r = radius_derivatives(states[body][2] - phase, shapes[body], geometry.epsilon_s);
    result.value -= r.value;
    result.gradient[3 * body + 2] = -r.first;
    result.hessian[3 * body + 2][3 * body + 2] = -r.second;
  }
  return braking_hocbf(result, states, drives, braking);
}

HOCBFEvaluation fixed_direction_smooth_evaluation(const std::array<State, 2>& states,
  const std::array<Rectangle, 2>& shapes, const std::array<DriveParameters, 2>& drives,
  const GeometryParameters& geometry, const BrakingParameters& braking, Vec2 axis) {
  const double length = std::sqrt(dot(axis, axis));
  if (!finite(axis) || std::abs(length - 1) > 1e-10)
    throw std::invalid_argument("Fixed smooth separation requires a unit direction");
  axis = {axis[0] / length, axis[1] / length};
  const Vec2 delta{states[1][0] - states[0][0], states[1][1] - states[0][1]};
  if (dot(axis, delta) < 0) axis = {-axis[0], -axis[1]};
  const double phase = std::atan2(axis[1], axis[0]);
  GeometryEvaluation result{}; result.dimension = 6;
  result.value = dot(axis, delta) - geometry.pair_clearance;
  for (int coordinate = 0; coordinate < 2; ++coordinate) {
    result.gradient[coordinate] = -axis[coordinate];
    result.gradient[3 + coordinate] = axis[coordinate];
  }
  for (int body = 0; body < 2; ++body) {
    const auto r = radius_derivatives(states[body][2] - phase, shapes[body], geometry.epsilon_s);
    result.value -= r.value; result.gradient[3 * body + 2] = -r.first;
    result.hessian[3 * body + 2][3 * body + 2] = -r.second;
  }
  return braking_hocbf(result, states, drives, braking);
}

double parallel_curvature(const Rectangle& shape, double epsilon) {
  const double l = shape.half_length, w = shape.half_width;
  if (!(l > w) || !(epsilon > 0 && epsilon < w / std::sqrt(l * l - w * w)))
    throw std::invalid_argument("Lemma 1 requires l>w and bounded epsilon_s");
  return l / epsilon - w / std::sqrt(1 + epsilon * epsilon);
}
double critical_angle(const Rectangle& shape, double epsilon) {
  parallel_curvature(shape, epsilon);
  const double l = shape.half_length, w = shape.half_width, d = l * l - w * w;
  return std::atan(std::sqrt((l * l + d * epsilon * epsilon) / (w * w - d * epsilon * epsilon)));
}
ParallelBounds parallel_omega_bounds(double v, double h, double curvature, const BrakingParameters& p) {
  if (!std::isfinite(v) || !std::isfinite(curvature) || curvature <= 0)
    throw std::invalid_argument("Invalid parallel velocity/curvature");
  const double alpha = std::max(0.0, alpha_brk(h, p));
  const double root = std::sqrt(v * v + 4 * curvature * p.k2 * alpha);
  const double ratio = root > 0 ? v / root : 0;
  const double dh = h > 0 ? p.k2 * alpha_brk_prime(h, p) / root : 0;
  return {(-v - root) / (2 * curvature), (-v + root) / (2 * curvature),
          (-1 + ratio) / (2 * curvature), dh, (-1 - ratio) / (2 * curvature), -dh};
}
FixedBuffer<AffineConstraint, 2> parallel_wall_constraints(
  const State& state, const DriveParameters& drive, const Wall& wall, const GeometryEvaluation& geo,
  const Rectangle& shape, const GeometryParameters& smoothing, const BrakingParameters& p,
  const ParallelParameters& activation, bool force) {
  FixedBuffer<AffineConstraint, 2> rows{};
  const Vec2 heading{std::cos(state[2]), std::sin(state[2])};
  const Vec2 tangent{wall.normal[1], -wall.normal[0]};
  if (!force && !(std::abs(dot(wall.normal, heading)) <= std::sin(activation.angle_activation) &&
                 geo.value <= activation.clearance_activation)) return rows;
  const double orientation = dot(tangent, heading) >= 0 ? 1 : -1;
  const auto bounds = parallel_omega_bounds(orientation * state[3], geo.value,
    parallel_curvature(shape, smoothing.epsilon_s), p);
  const auto f = damping(state, drive);
  const auto kin = kinematics(state, drive);
  double hdot = 0;
  for (int j = 0; j < 3; ++j) hdot += geo.gradient[j] * kin.qdot[j];
  rows.push({{bounds.upper_v * orientation * drive.b_v, -drive.b_omega},
    bounds.upper_v * orientation * f[0] + bounds.upper_h * hdot - f[1] +
      activation.k_omega * (bounds.upper - state[4]), wall.label + ":parallel+", "parallel"});
  rows.push({{-bounds.lower_v * orientation * drive.b_v, drive.b_omega},
    f[1] - bounds.lower_v * orientation * f[0] - bounds.lower_h * hdot +
      activation.k_omega * (state[4] - bounds.lower), wall.label + ":parallel-", "parallel"});
  return rows;
}

std::array<double, 9> wall_sample_array(const State& state, const DriveParameters& drive,
  const Rectangle&, const WallSamplingParameters& sampling, const InputBox* net_box) {
  if (sampling.dt <= 0 || sampling.substeps <= 0 || sampling.reserve < 0)
    throw std::invalid_argument("Invalid wall sampling parameters");
  const auto limits = drive.net_limits(), error = drive.residual_bounds();
  const Vec2 lower = net_box ? net_box->lower : Vec2{-limits[0], -limits[1]};
  const Vec2 upper = net_box ? net_box->upper : limits;
  const double A = std::max(std::abs(lower[0]), std::abs(upper[0])) + error[0];
  const double B = std::max(std::abs(lower[1]), std::abs(upper[1])) + error[1];
  const double V = std::max({std::abs(state[3]), std::abs(state[3] + lower[0] * sampling.dt),
                            std::abs(state[3] + upper[0] * sampling.dt)}) + error[0] * sampling.dt;
  const double W = std::max({std::abs(state[4]), std::abs(state[4] + lower[1] * sampling.dt),
                            std::abs(state[4] + upper[1] * sampling.dt)}) + error[1] * sampling.dt;
  return {sampling.dt, sampling.dt_sub(), sampling.reserve, A, B, V, W, error[0], error[1]};
}
WallIntervalBounds wall_interval_bounds(const State& state, const DriveParameters& drive,
  const Wall& wall, const Rectangle& shape, const GeometryParameters& geometry,
  const WallSamplingParameters& sampling, const InputBox* net_box) {
  const auto sample = wall_sample_array(state, drive, shape, sampling, net_box);
  const double dt = sample[0], A = sample[3], B = sample[4], V = sample[5], W = sample[6];
  const double c = std::cos(state[2]), s = std::sin(state[2]);
  const double nx = wall.normal[0], ny = wall.normal[1], R = shape.radius();
  const double span = std::abs(state[4]) * dt + 0.5 * B * dt * dt;
  const double e1 = std::min(1.0, std::abs(nx * c + ny * s) + span);
  const double e2 = std::min(1.0, std::abs(-nx * s + ny * c) + span);
  const double norm_bound = std::hypot(A, V * W) + R * std::hypot(B, W * W);
  WallIntervalBounds result{};
  for (int k = 0; k < 4; ++k) {
    const auto r = rotated_corner(state, shape, k);
    const double radial = nx * r[0] + ny * r[1], angular = -nx * r[1] + ny * r[0];
    result.values[k] = wall.offset - nx * state[0] - ny * state[1] - radial - geometry.wall_clearance;
    result.derivatives[k] = -(nx * c + ny * s) * state[3] - angular * state[4];
    const double projection = A * e1 + V * W * e2 + B * std::min(R, std::abs(angular) + R * span) +
      W * W * std::min(R, std::abs(radial) + R * span);
    result.curvatures[k] = std::min(norm_bound, projection);
    result.lower[k] = std::min(result.values[k], result.values[k] + dt * result.derivatives[k] -
      0.5 * result.curvatures[k] * dt * dt);
  }
  return result;
}
CornerWallResult corner_wall_constraints(const State& state, const DriveParameters& drive,
  const Wall& wall, const Rectangle& shape, const GeometryParameters& geometry,
  const BrakingParameters& braking, double margin, const WallSamplingParameters& sampling,
  const InputBox* net_box, bool four_vertex_braking, int activation_override) {
  // Offline row calibration retains the recorded activation branch. The
  // controller uses the default and evaluates the original state predicate.
  if (activation_override < -1 || activation_override > 1)
    throw std::invalid_argument("Wall activation override must be -1, 0, or 1");
  const auto corners_geo = corner_wall_geometry(state, wall, shape, geometry.wall_clearance);
  const auto kin = kinematics(state, drive);
  CornerWallResult result{};
  for (int k = 0; k < 4; ++k) {
    auto evaluation = braking_hocbf(corners_geo[k], std::array<Kinematics, 2>{kin, {}}, braking);
    result.evaluations[k] = evaluation;
    result.rows.push({evaluation.gains[0], evaluation.drift - margin -
      (std::abs(evaluation.gains[0][0] / drive.b_v) * drive.residual_v_bound +
       std::abs(evaluation.gains[0][1] / drive.b_omega) * drive.residual_omega_bound),
      wall.label + ":corner:" + std::to_string(k), "wall"});
    result.minimum_h = std::min(result.minimum_h, evaluation.h);
    result.minimum_psi = std::min(result.minimum_psi, evaluation.psi1);
    result.minimum_drift = std::min(result.minimum_drift, evaluation.drift);
  }
  result.evaluation_count = 4;
  const auto sample = wall_sample_array(state, drive, shape, sampling, net_box);
  const auto interval = wall_interval_bounds(state, drive, wall, shape, geometry, sampling, net_box);
  const double cycle_lower = *std::min_element(interval.lower.begin(), interval.lower.end());
  const double R = shape.radius();
  const double activation = (sample[5] + R * sample[6]) * sampling.dt + 0.5 *
    (std::hypot(sample[3], sample[5] * sample[6]) + R * std::hypot(sample[4], sample[6] * sample[6])) *
    sampling.dt * sampling.dt;
  if (activation_override == 1 ||
      (activation_override == -1 && result.minimum_h <= activation)) {
    const auto f = damping(state, drive);
    const double rhs = 2 * (sampling.reserve + cycle_lower) / sampling.dt_sub();
    if (sampling.state_assertions_in_qp) {
      result.rows.push({{0, 0}, (cycle_lower + sampling.reserve) / (sampling.dt * sampling.dt),
                        wall.label + ":cycle", "wall"});
      result.rows.push({{0, 0}, (rhs - std::abs(state[3]) - R * std::abs(state[4])) / sampling.dt,
                        wall.label + ":start", "wall"});
    }
    const double error_speed = drive.residual_v_bound + R * drive.residual_omega_bound;
    constexpr std::array<Vec2, 4> signs{{{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}};
    for (int k = 0; k < 4; ++k) {
      const double sv = signs[k][0], sw = signs[k][1];
      const double value = rhs - error_speed * sampling.dt - sv * state[3] - sw * R * state[4];
      result.rows.push({{-sv * drive.b_v, -sw * R * drive.b_omega},
        -sv * f[0] - sw * R * f[1] + value / sampling.dt,
        wall.label + ":rem:" + std::to_string(k), "wall"});
    }
  }
  if (!four_vertex_braking) {
    const auto evaluation = braking_hocbf(wall_geometry(state, wall, shape, geometry),
                                         std::array<Kinematics, 2>{kin, {}}, braking);
    for (std::size_t k = 4; k < result.rows.size; ++k) result.rows[k - 3] = result.rows[k];
    result.rows.size -= 3;
    result.rows[0] = {evaluation.gains[0], evaluation.drift - margin -
      (std::abs(evaluation.gains[0][0] / drive.b_v) * drive.residual_v_bound +
       std::abs(evaluation.gains[0][1] / drive.b_omega) * drive.residual_omega_bound),
      wall.label + ":smooth_support", "wall"};
    result.evaluations[0] = evaluation;
    result.evaluation_count = 1;
    result.minimum_h = evaluation.h; result.minimum_psi = evaluation.psi1;
    result.minimum_drift = evaluation.drift;
  }
  return result;
}

Vec2 stopping_magnitudes(double speed, double limit, double rate, double gamma, double dt, bool linear) {
  if (!std::isfinite(speed + limit + rate + gamma + dt) || speed < 0 ||
      std::min({limit, rate, gamma, dt}) <= 0 || rate > limit / 2 + 1e-12)
    throw std::invalid_argument("Invalid stopping magnitude parameters");
  const double shape = linear ? speed : std::sqrt(speed);
  return {std::min({rate, 0.5 * gamma * shape, speed / dt}),
          std::min({limit, gamma * shape, speed / dt})};
}
InputBox net_input_box(const State& state, MotionMode mode, const DriveParameters& drive,
                      const StoppingParameters& p, const Vec2* linear) {
  if (!finite(state)) throw std::invalid_argument("State must be finite");
  const auto limits = drive.net_limits(), error = drive.residual_bounds();
  const bool residual = error[0] != 0 || error[1] != 0;
  if (p.speed_tube_v > 0 || p.speed_tube_w > 0) {
    if (p.speed_tube_v < error[0] * p.dt || p.speed_tube_w < error[1] * p.dt ||
        limits[0] <= error[0] || limits[1] <= error[1])
      throw std::invalid_argument("Stopping tube requires disturbance-sized sampling reserve and control authority");
    const bool reverse = mode == MotionMode::YIELD_REV_CRUISE || mode == MotionMode::YIELD_REV_STOP;
    const bool capture = mode == MotionMode::YIELD_BRAKE || mode == MotionMode::YIELD_REV_STOP || mode == MotionMode::YIELD_HOLD;
    const double vlo = mode == MotionMode::YIELD_HOLD ? p.v_min : reverse ? p.v_min : -p.speed_tube_v;
    const double vhi = mode == MotionMode::YIELD_HOLD ? p.v_max : reverse ? p.speed_tube_v : p.v_max;
    const double wlim = reverse ? p.omega_max_reverse : p.omega_max;
    if (state[3] < vlo - 1e-12 || state[3] > vhi + 1e-12 || std::abs(state[4]) > wlim + 1e-12)
      throw std::invalid_argument("Velocity outside robust mode domain");
    InputBox result{{-limits[0], -limits[1]}, limits};
    const Vec2 velocity{state[3], state[4]}, tube{p.speed_tube_v, p.speed_tube_w};
    const Vec2 rate{std::min(p.a_stop, (limits[0] - error[0]) / 2),
                    std::min(p.alpha_stop, (limits[1] - error[1]) / 2)};
    const Vec2 lower{vlo, -wlim}, upper{vhi, wlim};
    for (std::size_t axis = 0; axis < 2; ++axis) {
      double low = lower[axis], high = upper[axis];
      if (capture) {
        const double radius = std::max(tube[axis], std::abs(velocity[axis]) - rate[axis] * p.dt);
        low = std::max(low, -radius); high = std::min(high, radius);
      }
      result.lower[axis] = std::max(result.lower[axis], (low - velocity[axis]) / p.dt + error[axis]);
      result.upper[axis] = std::min(result.upper[axis], (high - velocity[axis]) / p.dt - error[axis]);
    }
    if (!result.valid()) throw std::invalid_argument("Robust velocity endpoint intersection is empty");
    return result;
  }
  if (residual && mode != MotionMode::CRUISE && mode != MotionMode::PASS)
    throw UnsupportedControlContract("Exact stopping/HOLD requires zero residual acceleration");
  if (!residual && (p.a_stop > limits[0] / 2 + 1e-12 || p.alpha_stop > limits[1] / 2 + 1e-12))
    throw std::invalid_argument("Lemma 3 requires stop rates <= half net rates");
  if (linear && (!finite(*linear) || (*linear)[0] <= 0 || (*linear)[1] <= 0))
    throw std::invalid_argument("Linear stopping gains must be positive");
  if (mode == MotionMode::YIELD_HOLD && !linear) {
    if (state[3] != 0 || state[4] != 0) throw std::invalid_argument("YIELD_HOLD requires exact zero");
    return {{0, 0}, {0, 0}};
  }
  const bool reverse = mode == MotionMode::YIELD_REV_CRUISE || mode == MotionMode::YIELD_REV_STOP ||
    (mode == MotionMode::YIELD_HOLD && state[3] < 0);
  const double vlo = reverse ? p.v_min : 0, vhi = reverse ? 0 : p.v_max;
  const double wlim = reverse ? p.omega_max_reverse : p.omega_max;
  if (state[3] < vlo - 1e-12 || state[3] > vhi + 1e-12 || std::abs(state[4]) > wlim + 1e-12)
    throw std::invalid_argument("Velocity outside legal mode domain");
  const double v = std::clamp(state[3], vlo, vhi), w = std::clamp(state[4], -wlim, wlim);
  Vec2 vi{}, wi{};
  if (mode == MotionMode::YIELD_BRAKE || mode == MotionMode::YIELD_REV_STOP ||
      (mode == MotionMode::YIELD_HOLD && linear)) {
    const double gv = linear ? (*linear)[0] : p.gamma_v, gw = linear ? (*linear)[1] : p.gamma_omega;
    const auto vm = stopping_magnitudes(std::abs(v), limits[0], p.a_stop, gv, p.dt, linear != nullptr);
    const auto wm = stopping_magnitudes(std::abs(w), limits[1], p.alpha_stop, gw, p.dt, linear != nullptr);
    vi = v >= 0 ? Vec2{-vm[1], -vm[0]} : vm;
    wi = w >= 0 ? Vec2{-wm[1], -wm[0]} : wm;
  } else {
    vi = {-std::min({limits[0], p.k_v * (v - vlo), (v - vlo) / p.dt}),
           std::min({limits[0], p.k_v * (vhi - v), (vhi - v) / p.dt})};
    wi = {-std::min({limits[1], p.k_omega * (wlim + w), (wlim + w) / p.dt}),
           std::min({limits[1], p.k_omega * (wlim - w), (wlim - w) / p.dt})};
  }
  InputBox result{{vi[0], wi[0]}, {vi[1], wi[1]}};
  if (residual) {
    result.lower[0] = std::max(result.lower[0], (vlo - state[3]) / p.dt + error[0]);
    result.lower[1] = std::max(result.lower[1], (-wlim - state[4]) / p.dt + error[1]);
    result.upper[0] = std::min(result.upper[0], (vhi - state[3]) / p.dt - error[0]);
    result.upper[1] = std::min(result.upper[1], (wlim - state[4]) / p.dt - error[1]);
    if (!result.valid()) throw std::invalid_argument("Residual velocity budget has an empty box");
  }
  return result;
}
double slew_velocity_reserve(double previous, double residual, double change, double dt) {
  if (!std::isfinite(previous) || !std::isfinite(residual) || !std::isfinite(change) ||
      !std::isfinite(dt) || residual < 0 || change <= 0 || dt <= 0)
    throw std::invalid_argument("Invalid slew velocity reserve operands");
  // Sum only positive terms: d - previous - j*change, j=1,...,N.
  // Long double avoids cancellation at the ramp's final zero term.
  const long double deficit = static_cast<long double>(residual) - previous;
  const long double n = std::max(0.0L, std::ceil(deficit / change) - 1.0L);
  const long double reserve = dt * n * (deficit - (n + 1) * change / 2);
  if (!std::isfinite(reserve) || reserve > std::numeric_limits<double>::max())
    throw std::invalid_argument("Slew reserve exceeds finite velocity capacity");
  return std::max(0.0, static_cast<double>(reserve));
}

namespace {
InputBox viable_box_in_bounds(const State& state, const DriveParameters& drive, const StoppingParameters& p,
                             const Vec2& previous, const Vec2& change, InputBox box,
                             const Vec2& lower, const Vec2& upper) {
  const Vec2 velocity{state[3], state[4]};
  const auto residual = drive.residual_bounds(), authority = drive.net_limits();
  for (std::size_t axis = 0; axis < 2; ++axis) {
    if (change[axis] == 0) continue;
    if (!std::isfinite(previous[axis]) || !std::isfinite(change[axis]) || change[axis] < 0 ||
        authority[axis] <= residual[axis])
      throw UnsupportedControlContract("Slew velocity continuation requires inward disturbance authority");
    const double low_margin = velocity[axis] - lower[axis], high_margin = upper[axis] - velocity[axis];
    if (low_margin + 1e-12 < slew_velocity_reserve(previous[axis], residual[axis], change[axis], p.dt) ||
        high_margin + 1e-12 < slew_velocity_reserve(-previous[axis], residual[axis], change[axis], p.dt))
      throw UnsupportedControlContract("Observed velocity and actual request are outside the slew continuation domain");
    box.lower[axis] = std::max(box.lower[axis], previous[axis] - change[axis]);
    box.upper[axis] = std::min(box.upper[axis], previous[axis] + change[axis]);
    const double roundoff = 32 * std::numeric_limits<double>::epsilon() *
      std::max({1.0, std::abs(box.lower[axis]), std::abs(box.upper[axis])});
    if (box.lower[axis] > box.upper[axis] && box.lower[axis] - box.upper[axis] <= roundoff)
      box.lower[axis] = box.upper[axis] = (box.lower[axis] + box.upper[axis]) / 2;
    // The endpoint keeps the new request's entire subsequent ramp reserve.
    auto low_residual = [&](double u) {
      return low_margin + p.dt * (u - residual[axis]) -
        slew_velocity_reserve(u, residual[axis], change[axis], p.dt);
    };
    auto high_residual = [&](double u) {
      return high_margin - p.dt * (u + residual[axis]) -
        slew_velocity_reserve(-u, residual[axis], change[axis], p.dt);
    };
    if (box.lower[axis] > box.upper[axis] || low_residual(box.upper[axis]) < -1e-12 ||
        high_residual(box.lower[axis]) < -1e-12)
      throw UnsupportedControlContract("Slew continuation and original mode box have empty intersection");
    if (low_residual(box.lower[axis]) < 0) {
      double lo = box.lower[axis], hi = box.upper[axis];
      for (int k = 0; k < 64; ++k) {
        const double mid = lo + (hi - lo) / 2;
        if (low_residual(mid) >= 0) hi = mid; else lo = mid;
      }
      box.lower[axis] = hi;
    }
    if (high_residual(box.upper[axis]) < 0) {
      double lo = box.lower[axis], hi = box.upper[axis];
      for (int k = 0; k < 64; ++k) {
        const double mid = lo + (hi - lo) / 2;
        if (high_residual(mid) >= 0) lo = mid; else hi = mid;
      }
      box.upper[axis] = lo;
    }
    if (!box.valid() || low_residual(box.lower[axis]) < -1e-12 || high_residual(box.upper[axis]) < -1e-12)
      throw UnsupportedControlContract("Joint slew velocity continuation domain is empty");
  }
  return box;
}
}

InputBox slew_viable_input_box(const State& state, MotionMode mode, const DriveParameters& drive,
                              const StoppingParameters& p, const Vec2& previous, const Vec2& change) {
  const auto box = net_input_box(state, mode, drive, p);
  const bool tube = p.speed_tube_v > 0 || p.speed_tube_w > 0;
  const bool reverse = mode == MotionMode::YIELD_REV_CRUISE || mode == MotionMode::YIELD_REV_STOP ||
    (!tube && mode == MotionMode::YIELD_HOLD && state[3] < 0);
  const double vlo = tube && mode == MotionMode::YIELD_HOLD ? p.v_min : reverse ? p.v_min : tube ? -p.speed_tube_v : 0;
  const double vhi = tube && mode == MotionMode::YIELD_HOLD ? p.v_max : reverse ? (tube ? p.speed_tube_v : 0) : p.v_max;
  const double wlim = reverse ? p.omega_max_reverse : p.omega_max;
  return viable_box_in_bounds(state, drive, p, previous, change, box, {vlo, -wlim}, {vhi, wlim});
}

Vec2 slew_capture_floor(const DriveParameters& drive, const StoppingParameters& p, const Vec2& change) {
  const auto authority = drive.net_limits(), residual = drive.residual_bounds();
  Vec2 floor{p.speed_tube_v, p.speed_tube_w};
  for (std::size_t axis = 0; axis < 2; ++axis) {
    if (!std::isfinite(floor[axis]) || floor[axis] <= 0 || !std::isfinite(change[axis]) ||
        change[axis] <= 0 || authority[axis] <= residual[axis])
      throw UnsupportedControlContract("Slew capture requires positive tubes/slew and inward disturbance authority");
    // Width needed for a nonempty controlled-invariant (velocity, previous request) domain.
    const double extreme = std::max(authority[axis], residual[axis] + change[axis]);
    floor[axis] = std::max(floor[axis], .5 * slew_velocity_reserve(-extreme, residual[axis], change[axis], p.dt));
  }
  return floor;
}

SlewCaptureBox slew_capture_input_box(const State& state, MotionMode mode, const DriveParameters& drive,
                                     const StoppingParameters& p, const Vec2& previous, const Vec2& change) {
  if (!finite(state) || (mode != MotionMode::YIELD_BRAKE && mode != MotionMode::YIELD_REV_STOP && mode != MotionMode::YIELD_HOLD))
    throw UnsupportedControlContract("Slew capture requires a finite stopping/HOLD observation");
  SlewCaptureBox result; result.floor_radius = slew_capture_floor(drive, p, change);
  const auto authority = drive.net_limits(), residual = drive.residual_bounds();
  const bool reverse = mode == MotionMode::YIELD_REV_STOP;
  const double wlim = reverse ? p.omega_max_reverse : p.omega_max;
  const Vec2 lower{p.v_min, -wlim}, upper{p.v_max, wlim};
  const Vec2 velocity{state[3], state[4]};
  for (std::size_t axis = 0; axis < 2; ++axis) {
    const double capacity = std::min(-lower[axis], upper[axis]);
    if (result.floor_radius[axis] > capacity + 1e-12 || std::abs(previous[axis]) > authority[axis] + 1e-12 ||
        velocity[axis] < lower[axis] - 1e-12 || velocity[axis] > upper[axis] + 1e-12)
      throw UnsupportedControlContract("Physical velocity/request domain cannot contain the slew capture envelope");
    result.floor_radius[axis] = std::min(result.floor_radius[axis], capacity);
  }
  const InputBox physical{{-authority[0], -authority[1]}, authority};
  result.box = viable_box_in_bounds(state, drive, p, previous, change, physical, lower, upper);
  for (std::size_t axis = 0; axis < 2; ++axis) {
    auto reserve = [&](double u) { return slew_velocity_reserve(u, residual[axis], change[axis], p.dt); };
    auto low_radius = [&](double u) { return residual[axis]*p.dt + reserve(u) - velocity[axis] - p.dt*u; };
    auto high_radius = [&](double u) { return residual[axis]*p.dt + reserve(-u) + velocity[axis] + p.dt*u; };
    auto required_radius = [&](double u) { return std::max(low_radius(u), high_radius(u)); };
    result.source_radius[axis] = std::max({result.floor_radius[axis],
      reserve(previous[axis]) - velocity[axis], reserve(-previous[axis]) + velocity[axis]});
    double lo = result.box.lower[axis], hi = result.box.upper[axis];
    if (low_radius(lo) > high_radius(lo) && low_radius(hi) < high_radius(hi)) {
      for (int k = 0; k < 64; ++k) {
        const double mid = lo + (hi-lo)/2;
        if (low_radius(mid) > high_radius(mid)) lo = mid; else hi = mid;
      }
    } else if (low_radius(lo) <= high_radius(lo)) hi = lo;
    else lo = hi;
    const double minimum = std::min(required_radius(lo), required_radius(hi));
    const double rate = std::min(axis == 0 ? p.a_stop : p.alpha_stop,
                                 (authority[axis] - residual[axis])/2);
    if (minimum > result.source_radius[axis] + 1e-12)
      throw UnsupportedControlContract("Slew capture has no nonexpanding memory envelope");
    result.target_radius[axis] = std::max({result.floor_radius[axis],
      result.source_radius[axis] - rate*p.dt, minimum});
    const double target = std::nextafter(result.target_radius[axis], std::numeric_limits<double>::infinity());
    if (low_radius(result.box.lower[axis]) > target) {
      lo = result.box.lower[axis]; hi = result.box.upper[axis];
      for (int k = 0; k < 64; ++k) {
        const double mid = lo + (hi-lo)/2;
        if (low_radius(mid) > target) lo = mid; else hi = mid;
      }
      result.box.lower[axis] = hi;
    }
    if (high_radius(result.box.upper[axis]) > target) {
      lo = result.box.lower[axis]; hi = result.box.upper[axis];
      for (int k = 0; k < 64; ++k) {
        const double mid = lo + (hi-lo)/2;
        if (high_radius(mid) > target) hi = mid; else lo = mid;
      }
      result.box.upper[axis] = lo;
    }
    if (!result.box.valid() || required_radius(result.box.lower[axis]) > target + 1e-12 ||
        required_radius(result.box.upper[axis]) > target + 1e-12)
      throw UnsupportedControlContract("Slew capture endpoint envelope has an empty input interval");
  }
  return result;
}

double stopping_distance_continuous(double speed, double rate, double gamma) {
  if (!std::isfinite(speed + rate + gamma) || std::min(rate, gamma) <= 0)
    throw std::invalid_argument("Invalid stopping distance parameters");
  speed = std::abs(speed);
  const double threshold = (2 * rate / gamma) * (2 * rate / gamma);
  if (speed <= threshold) return 4 * std::pow(speed, 1.5) / (3 * gamma);
  return speed * speed / (2 * rate) + 8 * std::pow(rate, 3) / (3 * std::pow(gamma, 4));
}
double stopping_distance_sampled(double speed, double rate, double gamma, double dt) {
  if (!std::isfinite(dt) || dt <= 0) throw std::invalid_argument("Sampling period must be positive");
  const double continuous = stopping_distance_continuous(speed, rate, gamma);
  const double capture = std::min(rate * dt, gamma * gamma * dt * dt / 4);
  return continuous + 0.5 * std::min(std::abs(speed), capture) * dt;
}

}  // namespace amr_control_core
