#include "amr_control_core/dmpc.hpp"
#include "amr_control_core/replan_epoch.hpp"

#include <casadi/casadi.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <numeric>
#include <vector>

namespace amr_control_core {
namespace {
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
using casadi::SX;
constexpr std::array<double, 10> gauss_nodes{
  -0.9739065285171717, -0.8650633666889845, -0.6794095682990244,
  -0.4333953941292472, -0.14887433898163122, 0.14887433898163122,
  0.4333953941292472, 0.6794095682990244, 0.8650633666889845, 0.9739065285171717};
constexpr std::array<double, 10> gauss_weights{
  0.06667134430868807, 0.14945134915058036, 0.219086362515982,
  0.2692667193099965, 0.295524224714753, 0.295524224714753,
  0.2692667193099965, 0.219086362515982, 0.14945134915058036, 0.06667134430868807};
constexpr std::array<const char*, 11> residual_categories{
  "dynamics_position_m", "dynamics_heading_rad", "dynamics_speed_mps", "dynamics_rate_radps",
  "geometry_m", "position_bound_m", "heading_bound_rad", "speed_bound_mps", "rate_bound_radps",
  "acceleration_bound_mps2", "angular_acceleration_bound_radps2"};
using OriginalParameters = DMPCOriginalProblem;
std::int64_t steady_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
bool valid_fleet(const FleetInput& input, std::size_t count) noexcept {
  if (input.count != count || count != 2 || input.epoch_ns < 0 || input.sequence < 0) return false;
  if (!std::isfinite(input.priority)) return false;
  for (std::size_t i = 0; i < count; ++i) {
    if (!finite(input.states[i]) || static_cast<unsigned>(input.modes[i]) > static_cast<unsigned>(MotionMode::YIELD_HOLD) ||
        (input.references_provided && !finite(input.references[i])) ||
        (input.nominal_provided && !finite(input.nominal_controls[i]))) return false;
    if (input.pair_priorities_provided) for (std::size_t j = 0; j < count; ++j)
      if (!std::isfinite(input.pair_priorities[i][j])) return false;
  }
  return true;
}

bool request_memory_matches(const FleetInput& input, const ControllerConfig& config) noexcept {
  if (!config.acceleration_slew_enabled()) return true;
  const auto period = static_cast<std::int64_t>(std::llround(config.stopping.dt * 1e9));
  for (std::size_t i = 0; i < input.count; ++i)
    if (!input.previous_applied_provided[i] || input.previous_applied_epoch_ns[i] != input.epoch_ns - period ||
        !std::isfinite(input.previous_applied_acceleration[i]) || !std::isfinite(input.previous_applied_alpha[i])) return false;
  return true;
}

bool same_source_values(const FleetInput& a, const FleetInput& b) noexcept {
  if (a.count != b.count || a.epoch_ns != b.epoch_ns || a.sequence != b.sequence || a.priority != b.priority ||
      a.mission_complete != b.mission_complete || a.nominal_provided != b.nominal_provided ||
      a.references_provided != b.references_provided || a.pair_priorities_provided != b.pair_priorities_provided ||
      a.native_task_guidance != b.native_task_guidance || a.terminal_recovery != b.terminal_recovery ||
      a.deterministic_f1_plant_offline != b.deterministic_f1_plant_offline) return false;
  for (std::size_t i = 0; i < a.count; ++i) {
    if (a.states[i] != b.states[i] || a.modes[i] != b.modes[i] || a.references[i] != b.references[i] ||
        a.nominal_controls[i] != b.nominal_controls[i] || a.terminal_eligible[i] != b.terminal_eligible[i] ||
        a.previous_applied_provided[i] != b.previous_applied_provided[i] ||
        a.previous_applied_epoch_ns[i] != b.previous_applied_epoch_ns[i] ||
        a.previous_applied_acceleration[i] != b.previous_applied_acceleration[i] ||
        a.previous_applied_alpha[i] != b.previous_applied_alpha[i]) return false;
    for (std::size_t j = 0; j < a.count; ++j) if (a.pair_priorities[i][j] != b.pair_priorities[i][j]) return false;
  }
  return true;
}

struct Parameters {
  double planning_step = 0.1;
  std::size_t horizon_steps = 20;
  double neighbor_range = 4.0, obstacle_range = 2.5;
  double pair_margin = 0.05, static_margin = 0.03;
  double position_weight = 10.0, heading_weight = 1.0, speed_weight = 1.0, terminal_weight = 50.0;
  double acceleration_weight = 0.1, angular_acceleration_weight = 0.1;
  double tolerance = 1e-6, acceptable_tolerance = 1e-4, feasibility_tolerance = 1e-6;
  int max_iterations = 200;
  std::array<double, 11> residual_tolerances{1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6,
                                          1e-6, 1e-6, 1e-6, 1e-6, 1e-6};
};
Parameters parameters(const Json& document) {
  Parameters p;
  if (document.contains("method") && document["method"].value("name", "") == "dmpc_core") {
    p.pair_margin = 0.0; p.static_margin = 0.0;
  }
  Json j = document.value("common", Json::object()).value("dmpc", Json::object());
  if (document.contains("method") && document["method"].contains("dmpc")) {
    if (!j.empty() && j != document["method"]["dmpc"])
      throw std::invalid_argument("Conflicting common/method DMPC parameters");
    j = document["method"]["dmpc"];
  }
#define PARAM(x) p.x = j.value(#x, p.x)
  PARAM(planning_step); PARAM(horizon_steps); PARAM(neighbor_range); PARAM(obstacle_range);
  PARAM(pair_margin); PARAM(static_margin); PARAM(position_weight); PARAM(heading_weight);
  PARAM(speed_weight); PARAM(terminal_weight); PARAM(acceleration_weight);
  PARAM(angular_acceleration_weight); PARAM(tolerance); PARAM(acceptable_tolerance);
  PARAM(feasibility_tolerance); PARAM(max_iterations);
#undef PARAM
  p.residual_tolerances = {
    j.value("position_tolerance_m", 1e-6), j.value("heading_tolerance_rad", 1e-6),
    j.value("speed_tolerance_mps", 1e-6), j.value("rate_tolerance_radps", 1e-6),
    j.value("geometry_tolerance_m", 1e-6), j.value("position_tolerance_m", 1e-6),
    j.value("heading_tolerance_rad", 1e-6), j.value("speed_tolerance_mps", 1e-6),
    j.value("rate_tolerance_radps", 1e-6), j.value("acceleration_tolerance_mps2", 1e-6),
    j.value("angular_acceleration_tolerance_radps2", 1e-6)};
  if (p.horizon_steps == 0 || p.horizon_steps > kDMPCMaximumHorizon || p.max_iterations < 1 ||
      !(p.planning_step > 0 && p.neighbor_range > 0 && p.obstacle_range > 0 && p.position_weight > 0 &&
        p.tolerance > 0 && p.acceptable_tolerance > 0 && p.feasibility_tolerance > 0))
    throw std::invalid_argument("Invalid DMPC steps/ranges/weights/tolerances");
  for (double value : p.residual_tolerances) if (!std::isfinite(value) || value <= 0)
    throw std::invalid_argument("Invalid DMPC residual tolerance");
  return p;
}
State held_state(const State& x, const Vec2& u, double tau) noexcept {
  double sx = 0, sy = 0;
  for (std::size_t k = 0; k < gauss_nodes.size(); ++k) {
    const double s = 0.5 * tau * (gauss_nodes[k] + 1);
    const double heading = x[2] + x[4] * s + 0.5 * u[1] * s * s;
    const double speed = x[3] + u[0] * s;
    sx += gauss_weights[k] * speed * std::cos(heading);
    sy += gauss_weights[k] * speed * std::sin(heading);
  }
  return {x[0] + 0.5 * tau * sx, x[1] + 0.5 * tau * sy,
          x[2] + x[4] * tau + 0.5 * u[1] * tau * tau,
          x[3] + u[0] * tau, x[4] + u[1] * tau};
}
SX symbolic_held_state(const SX& x, const SX& u, double tau) {
  SX sx = 0, sy = 0;
  for (std::size_t k = 0; k < gauss_nodes.size(); ++k) {
    const double s = 0.5 * tau * (gauss_nodes[k] + 1);
    const SX heading = x(2) + x(4) * s + 0.5 * u(1) * s * s;
    const SX speed = x(3) + u(0) * s;
    sx = sx + gauss_weights[k] * speed * SX::cos(heading);
    sy = sy + gauss_weights[k] * speed * SX::sin(heading);
  }
  return SX::vertcat({x(0) + 0.5 * tau * sx, x(1) + 0.5 * tau * sy,
    x(2) + x(4) * tau + 0.5 * u(1) * tau * tau, x(3) + u(0) * tau, x(4) + u(1) * tau});
}
SX support(const SX& angle, double length, double width, double epsilon) {
  const SX c = SX::cos(angle), s = SX::sin(angle);
  return length * SX::sqrt(c * c + epsilon * epsilon) + width * SX::sqrt(s * s + epsilon * epsilon);
}
SX symbolic_sat(const SX& qi, const SX& qj, const Rectangle& half, const GeometryParameters& p,
                 double clearance) {
  const SX dx = qj(0) - qi(0), dy = qj(1) - qi(1);
  std::vector<SX> gaps;
  gaps.reserve(4);
  for (int owner = 0; owner < 2; ++owner) for (double phase : {0.0, kPi / 2}) {
    const SX phi = (owner == 0 ? qi(2) : qj(2)) + phase;
    const SX z = SX::cos(phi) * dx + SX::sin(phi) * dy;
    SX gap = SX::sqrt(z * z + p.epsilon_d * p.epsilon_d) - p.epsilon_d - clearance;
    gap = gap - support(qi(2) - phi, half.half_length, half.half_width, p.epsilon_s);
    gap = gap - support(qj(2) - phi, half.half_length, half.half_width, p.epsilon_s);
    gaps.push_back(gap);
  }
  const SX stacked = SX::vertcat(gaps), top = SX::mmax(stacked);
  return top + SX::log(SX::sum1(SX::exp(p.kappa * (stacked - top))) / 4) / p.kappa;
}

struct LanePath {
  std::vector<Vec2> points;
  std::vector<double> arc;
  std::pair<Vec2, Vec2> at(double s) const {
    s = std::clamp(s, 0.0, arc.back());
    const auto upper = std::upper_bound(arc.begin(), arc.end(), s);
    const std::size_t k = std::min(static_cast<std::size_t>(upper - arc.begin() - 1), arc.size() - 2);
    const double length = arc[k + 1] - arc[k];
    const Vec2 tangent{(points[k + 1][0] - points[k][0]) / length,
                       (points[k + 1][1] - points[k][1]) / length};
    return {{points[k][0] + (s - arc[k]) * tangent[0], points[k][1] + (s - arc[k]) * tangent[1]}, tangent};
  }
  double project(const Vec2& position, double low, double high) const {
    low = std::max(low, 0.0); high = std::min(high, arc.back());
    double minimum = std::numeric_limits<double>::infinity(), result = low;
    for (std::size_t k = 0; k + 1 < points.size(); ++k) {
      if (arc[k + 1] < low || arc[k] > high) continue;
      const double length = arc[k + 1] - arc[k];
      const Vec2 direction{points[k + 1][0] - points[k][0], points[k + 1][1] - points[k][1]};
      const Vec2 delta{position[0] - points[k][0], position[1] - points[k][1]};
      const double t = dot(delta, direction) / (length * length);
      const double s = std::clamp(arc[k] + t * length, std::max(arc[k], low), std::min(arc[k + 1], high));
      const Vec2 closest{points[k][0] + ((s - arc[k]) / length) * direction[0],
                         points[k][1] + ((s - arc[k]) / length) * direction[1]};
      const double distance = std::hypot(closest[0] - position[0], closest[1] - position[1]);
      if (distance < minimum) { minimum = distance; result = s; }
    }
    return result;
  }
};
LanePath straight_lane(const State& start, const Vec3& goal) {
  const double dx = goal[0] - start[0], dy = goal[1] - start[1], length = std::hypot(dx, dy);
  if (!(length > 0)) throw std::invalid_argument("A DMPC route segment must have positive length");
  const int count = std::max(1, static_cast<int>(std::ceil(length / 0.05)));
  LanePath path;
  path.points.reserve(count + 1); path.arc.reserve(count + 1);
  for (int k = 0; k <= count; ++k) {
    const double t = static_cast<double>(k) / count;
    const Vec2 point{start[0] + t * dx, start[1] + t * dy};
    path.points.push_back(point);
    path.arc.push_back(k == 0 ? 0 : path.arc.back() + std::hypot(point[0] - path.points[k - 1][0],
                                                              point[1] - path.points[k - 1][1]));
  }
  return path;
}
using Timeline = std::array<Vec3, 2 * kDMPCMaximumHorizon>;
Timeline timeline(const DMPCPlan& plan, double step) {
  Timeline result{};
  for (std::size_t k = 0; k < plan.horizon; ++k) {
    const auto middle = held_state(plan.states[k], plan.inputs[k], step / 2);
    result[2 * k] = {middle[0], middle[1], middle[2]};
    result[2 * k + 1] = {plan.states[k + 1][0], plan.states[k + 1][1], plan.states[k + 1][2]};
  }
  return result;
}
DMPCPlan braking_plan(const State& state, std::size_t horizon, double step, const Vec2& limits) {
  DMPCPlan result{};
  result.horizon = horizon; result.states[0] = state;
  for (std::size_t k = 0; k < horizon; ++k) {
    result.inputs[k] = {std::clamp(-result.states[k][3] / step, -limits[0], limits[0]),
                        std::clamp(-result.states[k][4] / step, -limits[1], limits[1])};
    result.states[k + 1] = held_state(result.states[k], result.inputs[k], step);
  }
  return result;
}
bool stopped(MotionMode mode) noexcept {
  return mode == MotionMode::YIELD_BRAKE || mode == MotionMode::YIELD_REV_STOP || mode == MotionMode::YIELD_HOLD;
}
}

struct NativeDMPC::Workspace {
  struct Problem {
    casadi::Function solver, evaluate;
    SX variables_symbol, parameters_symbol, objective_symbol, constraints_symbol;
    std::vector<double> x0, candidate, values, lbx, ubx, lbg, ubg, g, iw_unused;
    std::vector<const double*> arguments, eval_arguments;
    std::vector<double*> results, eval_results;
    std::vector<casadi_int> iw, eval_iw;
    std::vector<double> w, eval_w;
    int memory = -1, eval_memory = -1;
    std::size_t neighbors = 0;
    std::size_t memory_row_begin = std::numeric_limits<std::size_t>::max();
    ~Problem() {
      if (memory >= 0) solver.release(memory);
      if (eval_memory >= 0) evaluate.release(eval_memory);
    }
    Problem(const ControllerConfig& config, const Parameters& p, std::size_t neighbors_, bool with_solver = true)
      : neighbors(neighbors_) {
      const casadi_int N = static_cast<casadi_int>(p.horizon_steps);
      const SX X = SX::sym("X", 5, N + 1), U = SX::sym("U", 2, N);
      const SX reference = SX::sym("ref", 4, N), others = SX::sym("nb", 3, neighbors * 2 * N);
      const SX boxes = SX::sym("obs", 5, 0), planes = SX::sym("wall", 3, config.walls.size);
      const SX request_anchor = SX::sym("actual_request_and_source_box", config.acceleration_slew_enabled() ? 6 : 0);
      std::vector<SX> constraints, poses;
      constraints.reserve(5 * N + 2 * N * (neighbors + config.walls.size)); poses.reserve(2 * N);
      SX cost = 0;
      for (casadi_int k = 0; k < N; ++k) {
        const SX x = X(casadi::Slice(), k), u = U(casadi::Slice(), k);
        constraints.push_back(X(casadi::Slice(), k + 1) - symbolic_held_state(x, u, p.planning_step));
        lbg.insert(lbg.end(), 5, 0.0); ubg.insert(ubg.end(), 5, 0.0);
        poses.push_back(symbolic_held_state(x, u, p.planning_step / 2)(casadi::Slice(0, 3)));
        poses.push_back(X(casadi::Slice(0, 3), k + 1));
        const SX following = X(casadi::Slice(), k + 1), target = reference(casadi::Slice(), k);
        const SX ex = following(0) - target(0), ey = following(1) - target(1), ev = following(3) - target(3);
        cost = cost + p.position_weight * (ex * ex + ey * ey);
        cost = cost + p.heading_weight * (1 - SX::cos(following(2) - target(2)));
        cost = cost + p.speed_weight * ev * ev;
        cost = cost + p.acceleration_weight * u(0) * u(0);
        cost = cost + p.angular_acceleration_weight * u(1) * u(1);
      }
      const SX dx = X(0, N) - reference(0, N - 1), dy = X(1, N) - reference(1, N - 1);
      cost = cost + p.terminal_weight * (dx * dx + dy * dy);
      for (std::size_t slot = 0; slot < neighbors; ++slot) for (std::size_t t = 0; t < poses.size(); ++t) {
        constraints.push_back(symbolic_sat(poses[t], others(casadi::Slice(), slot * 2 * N + t),
          config.shapes[0], config.geometry, config.geometry.pair_clearance));
        lbg.push_back(p.pair_margin); ubg.push_back(std::numeric_limits<double>::infinity());
      }
      for (std::size_t slot = 0; slot < config.walls.size; ++slot) for (const auto& pose : poses) {
        const SX normal = planes(casadi::Slice(0, 2), slot), offset = planes(2, slot);
        const SX angle = pose(2) - SX::atan2(normal(1), normal(0));
        constraints.push_back(offset - normal(0) * pose(0) - normal(1) * pose(1) -
          support(angle, config.shapes[0].half_length, config.shapes[0].half_width, config.geometry.epsilon_s) -
          config.geometry.wall_clearance);
        lbg.push_back(p.static_margin); ubg.push_back(std::numeric_limits<double>::infinity());
      }
      if (config.acceleration_slew_enabled()) {
        memory_row_begin = lbg.size();
        // Inputs are constant across each 100ms planning interval. Only one
        // actual jump occurs at its start, so five holds do not permit 5*Delta.
        for (casadi_int k = 0; k < N; ++k) {
          const SX previous = k == 0 ? request_anchor(casadi::Slice(0, 2)) : U(casadi::Slice(), k - 1);
          constraints.push_back(U(casadi::Slice(), k) - previous);
          for (double change : {config.linear_slew_limit_mps2, config.angular_slew_limit_radps2}) {
            const double bound = change > 0 ? change : std::numeric_limits<double>::infinity();
            lbg.push_back(-bound); ubg.push_back(bound);
          }
        }
        // The first control must also satisfy the current memory-aware speed
        // continuation box. Its witness travels with the immutable joint plan.
        constraints.push_back(U(casadi::Slice(), 0) - request_anchor(casadi::Slice(2, 4)));
        constraints.push_back(request_anchor(casadi::Slice(4, 6)) - U(casadi::Slice(), 0));
        lbg.insert(lbg.end(), 4, 0.0); ubg.insert(ubg.end(), 4, std::numeric_limits<double>::infinity());
      }
      const SX variables = SX::vertcat({SX::reshape(X, 5 * (N + 1), 1), SX::reshape(U, 2 * N, 1)});
      const SX parameters = SX::vertcat({SX::reshape(reference, 4 * N, 1), SX::reshape(others, 6 * neighbors * N, 1),
        SX::reshape(boxes, 0, 1), SX::reshape(planes, 3 * config.walls.size, 1), request_anchor});
      const SX symbolic_g = SX::vertcat(constraints);
      variables_symbol = variables; parameters_symbol = parameters;
      objective_symbol = cost; constraints_symbol = symbolic_g;
      const casadi::SXDict nlp{{"x", variables}, {"p", parameters}, {"f", cost}, {"g", symbolic_g}};
      const casadi::Dict options{{"print_time", false}, {"ipopt.print_level", 0}, {"ipopt.sb", "yes"},
        {"ipopt.tol", p.tolerance}, {"ipopt.acceptable_tol", p.acceptable_tolerance},
        {"ipopt.max_iter", p.max_iterations}, {"ipopt.constr_viol_tol", 0.1 * p.feasibility_tolerance},
        {"ipopt.linear_solver", "mumps"}};
      if (with_solver) solver = casadi::nlpsol("dmpc", "ipopt", nlp, options);
      evaluate = casadi::Function("dmpc_g", {variables, parameters}, {symbolic_g});
      const std::size_t variable_count = 5 * (N + 1) + 2 * N;
      x0.resize(variable_count); candidate.resize(variable_count); values.resize(static_cast<std::size_t>(parameters.numel()));
      lbx.assign(variable_count, -std::numeric_limits<double>::infinity());
      ubx.assign(variable_count, std::numeric_limits<double>::infinity());
      for (std::size_t k = 1; k <= static_cast<std::size_t>(N); ++k) {
        lbx[5 * k + 3] = config.stopping.v_min; ubx[5 * k + 3] = config.stopping.v_max;
        lbx[5 * k + 4] = -config.stopping.omega_max; ubx[5 * k + 4] = config.stopping.omega_max;
      }
      lbx[5 * N + 3] = ubx[5 * N + 3] = 0; lbx[5 * N + 4] = ubx[5 * N + 4] = 0;
      const auto limits = config.drives[0].net_limits();
      for (std::size_t k = 0; k < static_cast<std::size_t>(N); ++k) for (std::size_t j = 0; j < 2; ++j) {
        lbx[5 * (N + 1) + 2 * k + j] = -limits[j]; ubx[5 * (N + 1) + 2 * k + j] = limits[j];
      }
      g.resize(lbg.size());
      if (with_solver) {
        arguments.assign(solver.sz_arg(), nullptr); results.assign(solver.sz_res(), nullptr);
        arguments[solver.index_in("x0")] = x0.data(); arguments[solver.index_in("p")] = values.data();
        arguments[solver.index_in("lbx")] = lbx.data(); arguments[solver.index_in("ubx")] = ubx.data();
        arguments[solver.index_in("lbg")] = lbg.data(); arguments[solver.index_in("ubg")] = ubg.data();
        results[solver.index_out("x")] = candidate.data();
        iw.resize(solver.sz_iw()); w.resize(solver.sz_w()); memory = static_cast<int>(solver.checkout());
      }
      eval_arguments.assign(evaluate.sz_arg(), nullptr); eval_results.assign(evaluate.sz_res(), nullptr);
      eval_arguments[0] = candidate.data(); eval_arguments[1] = values.data(); eval_results[0] = g.data();
      eval_iw.resize(evaluate.sz_iw()); eval_w.resize(evaluate.sz_w()); eval_memory = static_cast<int>(evaluate.checkout());
    }
    std::array<double, 11> violation(const double* point, std::size_t N) {
      eval_arguments[0] = point;
      if (evaluate(eval_arguments.data(), eval_results.data(), eval_iw.data(), eval_w.data(), eval_memory) != 0)
        throw std::runtime_error("Native OCP residual evaluation failed");
      std::array<double, 11> peaks{};
      for (std::size_t k = 0; k < g.size(); ++k) {
        if (!std::isfinite(g[k])) throw std::runtime_error("Nonfinite OCP constraint");
        const double row = std::max({0.0, lbg[k] - g[k], g[k] - ubg[k]});
        const std::size_t category = k >= memory_row_begin ? 9 + (k - memory_row_begin) % 2 :
          k < 5 * N ? (k % 5 < 2 ? 0 : k % 5 - 1) : 4;
        peaks[category] = std::max(peaks[category], row);
      }
      for (std::size_t k = 0; k < x0.size(); ++k) {
        if (!std::isfinite(point[k])) throw std::runtime_error("Nonfinite OCP variable");
        const double bound = std::max({0.0, lbx[k] - point[k], point[k] - ubx[k]});
        std::size_t category;
        if (k < 5 * (N + 1)) category = k % 5 < 2 ? 5 : k % 5 + 4;
        else category = (k - 5 * (N + 1)) % 2 + 9;
        peaks[category] = std::max(peaks[category], bound);
      }
      return peaks;
    }
  };
  ControllerConfig config;
  Parameters p;
  Vec2 limits;
  double cruise = 0.35, terminal_distance = 0.06;
  std::size_t stride = 5;
  std::unique_ptr<ReplanEpochSchedule> schedule;
  bool has_plans = false;
  std::array<LanePath, kMaxRobots> paths{};
  std::array<double, kMaxRobots> progress{};
  std::array<DMPCPlan, kMaxRobots> plans{}, current{};
  std::array<Timeline, kMaxRobots> timelines{};
  std::array<DMPCDiagnostic, kMaxRobots> diagnostics{};
  std::array<OriginalParameters, kMaxRobots> original_parameters{};
  std::array<int, kMaxRobots> tiers{};
  std::array<double, kMaxRobots> slack{};
  std::array<std::unique_ptr<Problem>, kMaxRobots> layouts{};
  Workspace(const ControllerConfig& c, bool with_solver = true) : config(c) {
    const auto document = Json::parse(config.canonical_config);
    p = parameters(document);
    const double ratio = p.planning_step / config.stopping.dt;
    if (std::abs(ratio - std::nearbyint(ratio)) > 1e-9 || ratio < 1)
      throw std::invalid_argument("DMPC planning step must be an integer number of control periods");
    stride = static_cast<std::size_t>(std::nearbyint(ratio));
    schedule = std::make_unique<ReplanEpochSchedule>(
      static_cast<std::int64_t>(std::llround(config.stopping.dt * 1e9)), stride);
    if (config.count != 2 || config.obstacles.size != 0)
      throw std::invalid_argument("Native DMPC first migration requires the common two-car corridor task without rack boxes");
    const auto& scene = document.at("scenario");
    if (scene.contains("routes") && !scene["routes"].is_null())
      for (const auto& route : scene["routes"]) if (!route.empty())
        throw std::invalid_argument("Native DMPC first migration supports declared direct Exp 1 routes only");
    if (scene.contains("route_lanes") && !scene["route_lanes"].is_null())
      throw std::invalid_argument("Native DMPC first migration requires explicit straight lanes in the common starts/goals");
    cruise = scene.at("cruise_speed");
    terminal_distance = document.value("common", Json::object()).value("nominal", Json::object()).value(
      "goal_position_tolerance", 0.06);
    limits = config.drives[0].net_limits();
    for (std::size_t i = 0; i < config.count; ++i) {
      if (config.shapes[i].half_length != config.shapes[0].half_length ||
          config.shapes[i].half_width != config.shapes[0].half_width || config.drives[i].net_limits() != limits)
        throw std::invalid_argument("DMPC requires common robot footprints and compensated drive limits");
      const auto start = scene.at("initial_states")[i].get<State>();
      paths[i] = straight_lane(start, config.goals[i]);
      diagnostics[i].tolerances = p.residual_tolerances;
      diagnostics[i].status.reserve(256);
      tiers[i] = 1;
    }
    // Exp 1 has precisely the original zero/one-neighbor layouts. Both graph
    // and CasADi argument/result/iw/w memory are ready before a control epoch.
    layouts[0] = std::make_unique<Problem>(config, p, 0, with_solver);
    layouts[1] = std::make_unique<Problem>(config, p, 1, with_solver);
  }
  InputBox applied_box(const State& state, MotionMode mode, const DriveParameters& drive,
                       const Vec2& previous = {}, RobotResult* audit = nullptr) const {
    const Vec2 change{config.linear_slew_limit_mps2, config.angular_slew_limit_radps2};
    const bool capture_active = config.slew_aware_capture &&
      (stopped(mode) || mode == MotionMode::YIELD_REV_STOP);
    if (audit) {
      audit->linear_slew_active = change[0] > 0; audit->angular_slew_active = change[1] > 0;
      audit->linear_slew_limit_mps2 = change[0]; audit->angular_slew_limit_radps2 = change[1];
      audit->linear_slew_anchor = change[0] > 0 ? previous[0] : 0;
      audit->angular_slew_anchor = change[1] > 0 ? previous[1] : 0;
      audit->slew_capture_active = capture_active;
      audit->capture_floor_radius = audit->capture_source_radius = audit->capture_target_radius = {};
    }
    if (capture_active) {
      const auto capture = slew_capture_input_box(state, mode, drive, config.stopping, previous, change);
      if (audit) {
        audit->capture_floor_radius = capture.floor_radius; audit->capture_source_radius = capture.source_radius;
        audit->capture_target_radius = capture.target_radius;
      }
      return capture.box;
    }
    if (config.acceleration_slew_enabled())
      return slew_viable_input_box(state, mode, drive, config.stopping, previous, change);
    if (stopped(mode)) {
      if (mode == MotionMode::YIELD_BRAKE && state[3] < 0) mode = MotionMode::YIELD_REV_STOP;
      return net_input_box(state, mode, drive, config.stopping);
    }
    const double dt = config.stopping.dt;
    const Vec2 lower{std::max(-limits[0], (config.stopping.v_min - state[3]) / dt),
                     std::max(-limits[1], (-config.stopping.omega_max - state[4]) / dt)};
    const Vec2 upper{std::min(limits[0], (config.stopping.v_max - state[3]) / dt),
                     std::min(limits[1], (config.stopping.omega_max - state[4]) / dt)};
    return {{std::min(lower[0], upper[0]), std::min(lower[1], upper[1])}, upper};
  }
  DMPCPlan stop_plan(const State& state, MotionMode mode, const DriveParameters& drive, Vec2 previous = {}) const {
    DMPCPlan result{};
    result.horizon = p.horizon_steps; result.states[0] = state;
    if (mode == MotionMode::YIELD_HOLD && !config.acceleration_slew_enabled()) {
      for (std::size_t k = 0; k < p.horizon_steps; ++k) result.states[k + 1] = state;
      return result;
    }
    for (std::size_t k = 0; k < p.horizon_steps; ++k) {
      State current = result.states[k];
      for (std::size_t substep = 0; substep < stride; ++substep) {
        const auto box = applied_box(current, mode, drive, previous);
        const auto net = box.clip({-current[3] / config.stopping.dt, -current[4] / config.stopping.dt});
        const auto state_before = current;
        current = held_state(current, net, config.stopping.dt);
        previous = net;
        for (std::size_t channel = 0; channel < 2; ++channel)
          if (std::abs(current[3 + channel]) <= 8 * std::numeric_limits<double>::epsilon() *
              (std::abs(state_before[3 + channel]) + std::abs(config.stopping.dt * net[channel]))) current[3 + channel] = 0;
      }
      result.states[k + 1] = current;
      result.inputs[k] = {(current[3] - result.states[k][3]) / p.planning_step,
                          (current[4] - result.states[k][4]) / p.planning_step};
    }
    return result;
  }
  void update_progress(std::size_t i, const State& state) {
    const auto& path = paths[i];
    const double old = progress[i];
    const double projection = path.project({state[0], state[1]}, old - 0.75, old + 1.0);
    const double speed = std::min(cruise, 1.5 * (path.arc.back() - old));
    const double lead = std::max(old - projection, 0.0);
    const double advance = old + (speed - lead / 2.0) * p.planning_step;
    progress[i] = std::min({std::max(advance, projection), projection + 0.5, path.arc.back()});
  }
  void pack_reference(std::size_t i, Problem& problem) const {
    double origin = progress[i];
    for (std::size_t k = 0; k < p.horizon_steps; ++k) {
      const double remaining = paths[i].arc.back() - origin;
      const auto goal = config.goals[i];
      if (remaining <= terminal_distance) {
        problem.values[4 * k] = goal[0]; problem.values[4 * k + 1] = goal[1];
        problem.values[4 * k + 2] = goal[2]; problem.values[4 * k + 3] = 0;
      } else {
        const double speed = std::min(cruise, 1.5 * remaining);
        origin = std::min(paths[i].arc.back(), origin + speed * p.planning_step);
        const auto target = paths[i].at(origin);
        problem.values[4 * k] = target.first[0]; problem.values[4 * k + 1] = target.first[1];
        problem.values[4 * k + 2] = std::atan2(target.second[1], target.second[0]);
        problem.values[4 * k + 3] = speed;
      }
    }
  }
  void pack_plan(const DMPCPlan& plan, double* values) const noexcept {
    for (std::size_t k = 0; k <= p.horizon_steps; ++k) for (std::size_t j = 0; j < 5; ++j) values[5 * k + j] = plan.states[k][j];
    for (std::size_t k = 0; k < p.horizon_steps; ++k) for (std::size_t j = 0; j < 2; ++j)
      values[5 * (p.horizon_steps + 1) + 2 * k + j] = plan.inputs[k][j];
  }
  void unpack_plan(const double* values, DMPCPlan& plan) const noexcept {
    plan.horizon = p.horizon_steps;
    for (std::size_t k = 0; k <= p.horizon_steps; ++k) for (std::size_t j = 0; j < 5; ++j) plan.states[k][j] = values[5 * k + j];
    for (std::size_t k = 0; k < p.horizon_steps; ++k) for (std::size_t j = 0; j < 2; ++j)
      plan.inputs[k][j] = values[5 * (p.horizon_steps + 1) + 2 * k + j];
  }
  bool residual_accepted(const std::array<double, 11>& residuals) const noexcept {
    for (std::size_t j = 0; j < residuals.size(); ++j)
      if (!std::isfinite(residuals[j]) || residuals[j] > p.residual_tolerances[j]) return false;
    return true;
  }
  void solve(std::size_t i, const FleetInput& input) {
    const auto start = Clock::now();
    const std::size_t other = 1 - i;
    const bool neighbor = std::hypot(input.states[other][0] - input.states[i][0],
                                     input.states[other][1] - input.states[i][1]) <= p.neighbor_range;
    auto& problem = *layouts[neighbor ? 1 : 0];
    pack_reference(i, problem);
    std::size_t cursor = 4 * p.horizon_steps;
    if (neighbor) for (std::size_t t = 0; t < 2 * p.horizon_steps; ++t)
      for (std::size_t j = 0; j < 3; ++j) problem.values[cursor++] = timelines[other][t][j];
    for (const auto& wall : config.walls) {
      problem.values[cursor++] = wall.normal[0]; problem.values[cursor++] = wall.normal[1];
      problem.values[cursor++] = wall.offset;
    }
    if (config.acceleration_slew_enabled()) {
      const Vec2 previous{input.previous_applied_acceleration[i], input.previous_applied_alpha[i]};
      const auto first = applied_box(input.states[i], input.modes[i], config.drives[i], previous);
      for (double value : {previous[0], previous[1], first.lower[0], first.lower[1], first.upper[0], first.upper[1]})
        problem.values[cursor++] = value;
    }
    auto& record = original_parameters[i];
    record.count = problem.values.size(); record.neighbors = neighbor ? 1 : 0;
    std::copy(problem.values.begin(), problem.values.end(), record.values.begin());
    for (std::size_t j = 0; j < 5; ++j) problem.lbx[j] = problem.ubx[j] = input.states[i][j];
    for (std::size_t k = 1; k < p.horizon_steps; ++k)
      problem.ubx[5 * k + 3] = std::min(config.stopping.v_max, cruise);
    pack_plan(current[i], problem.x0.data());
    auto& diag = diagnostics[i];
    diag.replanned = true;
    try {
      const int success = problem.solver(problem.arguments.data(), problem.results.data(),
        problem.iw.data(), problem.w.data(), problem.memory);
      if (success != 0) throw std::runtime_error("CasADi nlpsol returned a nonzero evaluation code");
      diag.status = problem.solver.stats(problem.memory).at("return_status").to_string();
      diag.attempted = problem.violation(problem.candidate.data(), p.horizon_steps);
      diag.accepted = residual_accepted(diag.attempted);
    } catch (const std::exception& error) {
      diag.status = std::string("solver_exception: ") + error.what();
      diag.attempted.fill(std::numeric_limits<double>::infinity());
      diag.accepted = false;
    }
    if (diag.accepted) {
      unpack_plan(problem.candidate.data(), current[i]);
      diag.applied = diag.attempted;
      tiers[i] = 1;
    } else {
      // Keep every shifted warm state/input; only the measured initial node
      // replaces its predecessor, exactly as in the Python fallback.
      current[i].states[0] = input.states[i];
      pack_plan(current[i], problem.x0.data());
      try { diag.applied = problem.violation(problem.x0.data(), p.horizon_steps); }
      catch (const std::exception&) { diag.applied.fill(std::numeric_limits<double>::infinity()); }
      tiers[i] = 2;
    }
    slack[i] = *std::max_element(diag.applied.begin(), diag.applied.end());
    diag.ocp_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    timelines[i] = timeline(current[i], p.planning_step);
  }
};

NativeDMPC::NativeDMPC(const ControllerConfig& config) : workspace_(std::make_unique<Workspace>(config)) {}
NativeDMPC::~NativeDMPC() = default;
void NativeDMPC::step(const FleetInput& input, StepResult& result) {
  auto& w = *workspace_;
  if (input.count != w.config.count || input.count != 2) throw std::invalid_argument("DMPC fleet count mismatch");
  if (!request_memory_matches(input, w.config))
    throw UnsupportedControlContract("DMPC slew requires the immediately preceding actual applied NET request");
  result.count = input.count; result.epoch_ns = input.epoch_ns; result.sequence = input.sequence;
  result.pairs.clear();
  const bool replan = w.schedule->advance(input.epoch_ns);
  result.timing.replanned = replan;
  result.timing.ocp_s = 0; result.timing.replan_round_s = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t i = 0; i < input.count; ++i) {
    w.diagnostics[i].replanned = false;
    w.diagnostics[i].ocp_seconds = std::numeric_limits<double>::quiet_NaN();
  }
  if (replan) {
    const auto begin = Clock::now();
    for (std::size_t i = 0; i < input.count; ++i) {
      if (stopped(input.modes[i])) w.current[i] = w.stop_plan(input.states[i], input.modes[i], w.config.drives[i],
        {input.previous_applied_acceleration[i], input.previous_applied_alpha[i]});
      else if (!w.has_plans) w.current[i] = braking_plan(input.states[i], w.p.horizon_steps, w.p.planning_step, w.limits);
      else {
        auto& shifted = w.current[i];
        shifted.horizon = w.p.horizon_steps;
        for (std::size_t k = 0; k < w.p.horizon_steps; ++k) shifted.states[k] = w.plans[i].states[k + 1];
        shifted.states[w.p.horizon_steps] = w.plans[i].states[w.p.horizon_steps];
        for (std::size_t k = 0; k + 1 < w.p.horizon_steps; ++k) shifted.inputs[k] = w.plans[i].inputs[k + 1];
        shifted.inputs[w.p.horizon_steps - 1] = {0, 0};
        const double turns = std::nearbyint((input.states[i][2] - shifted.states[0][2]) / (2 * kPi));
        if (turns != 0) for (std::size_t k = 0; k <= w.p.horizon_steps; ++k) shifted.states[k][2] += 2 * kPi * turns;
      }
      w.timelines[i] = timeline(w.current[i], w.p.planning_step);
    }
    for (std::size_t i = 0; i < input.count; ++i) {
      if (stopped(input.modes[i])) continue;
      w.update_progress(i, input.states[i]);
      w.solve(i, input);
      result.timing.ocp_s += w.diagnostics[i].ocp_seconds;
    }
    w.plans = w.current; w.has_plans = true;
    result.timing.replan_round_s = std::chrono::duration<double>(Clock::now() - begin).count();
  }
  bool qualified = true;
  for (std::size_t i = 0; i < input.count; ++i) {
    auto& robot = result.robots[i];
    const auto& state = input.states[i]; const auto& drive = w.config.drives[i];
    robot.rows.clear();
    robot.net_box = w.applied_box(state, input.modes[i], drive,
      {input.previous_applied_acceleration[i], input.previous_applied_alpha[i]}, &robot);
    robot.input_box = actuator_box_for_net(state, robot.net_box, drive);
    const auto brake = robot.net_box.clip({-state[3] / w.config.stopping.dt, -state[4] / w.config.stopping.dt});
    robot.brake_raw = raw_control(state, brake, drive);
    if (stopped(input.modes[i])) {
      robot.net_control = brake; robot.tier = 1; robot.maximum_slack = 0;
    } else {
      robot.net_control = robot.net_box.clip(w.plans[i].inputs[0]);
      robot.tier = w.tiers[i];
      // Categorized OCP roundoff is retained below. An accepted Tier-1 OCP
      // introduces no safety slack variable and must not be reported as one.
      robot.maximum_slack = robot.tier == 1 ? 0.0 : w.slack[i];
    }
    robot.raw_control = raw_control(state, robot.net_control, drive);
    robot.solution.control = robot.raw_control; robot.solution.tier = robot.tier;
    robot.solution.maximum_slack = robot.maximum_slack;
    robot.solution.safety_slack.clear(); robot.solution.residuals.clear();
    robot.minimum_residual = std::numeric_limits<double>::infinity();
    robot.wall_h = std::numeric_limits<double>::infinity();
    robot.wall_psi = std::numeric_limits<double>::quiet_NaN();
    robot.pair_h = std::numeric_limits<double>::infinity();
    for (const auto& wall : w.config.walls) robot.wall_h = std::min(robot.wall_h,
      wall_geometry(state, wall, w.config.shapes[i], w.config.geometry).value);
    robot.static_support_nonempty = true; robot.common_feasible = true; robot.coverage_complete = true;
    robot.algebraic_feasible = finite(robot.raw_control) && robot.input_box.contains(robot.raw_control);
    bool plan_ok = stopped(input.modes[i]) || w.residual_accepted(w.diagnostics[i].applied);
    if (!stopped(input.modes[i]) && w.config.acceleration_slew_enabled())
      for (std::size_t channel = 0; channel < 2; ++channel) {
        const double deviation = std::abs(robot.net_control[channel] - w.plans[i].inputs[0][channel]);
        plan_ok = plan_ok && deviation <= w.p.residual_tolerances[9 + channel];
      }
    robot.execution_qualified = robot.algebraic_feasible && plan_ok;
    robot.qualification_reason = robot.execution_qualified ? "native_dmpc_original_ocp_and_input_box" :
      "native_dmpc_applied_plan_or_input_rejected";
    robot.ocp_seconds = w.diagnostics[i].ocp_seconds;
    robot.planner_status = w.diagnostics[i].status;
    robot.planner_attempted = w.diagnostics[i].attempted;
    robot.planner_applied = w.diagnostics[i].applied;
    robot.planner_tolerances = w.diagnostics[i].tolerances;
    robot.planner_maximum_violation = w.slack[i];
    if (!stopped(input.modes[i]) && w.config.acceleration_slew_enabled()) {
      for (std::size_t channel = 0; channel < 2; ++channel)
        robot.planner_applied[9 + channel] = std::max(robot.planner_applied[9 + channel],
          std::abs(robot.net_control[channel] - w.plans[i].inputs[0][channel]));
      robot.planner_maximum_violation = *std::max_element(robot.planner_applied.begin(), robot.planner_applied.end());
    }
    robot.planner_accepted = w.diagnostics[i].accepted;
    qualified = qualified && robot.execution_qualified;
  }
  const double pair_h = pair_geometry(input.states[0], input.states[1], w.config.shapes[0],
                                       w.config.shapes[1], w.config.geometry).value;
  PairResult pair{};
  pair.first = 0; pair.second = 1; pair.representative.h = pair_h;
  pair.representative.drift = std::numeric_limits<double>::quiet_NaN();
  pair.admitted = qualified; pair.selected_branch = "native_dmpc_multiple_shooting";
  result.pairs.push(pair);
  result.robots[0].pair_h = pair_h; result.robots[1].pair_h = pair_h;
  result.qualified = qualified; result.history_pending = false;
}
void NativeDMPC::reset() noexcept {
  auto& w = *workspace_;
  w.schedule->reset(); w.has_plans = false; w.progress.fill(0); w.tiers.fill(1); w.slack.fill(0);
  for (auto& diagnostic : w.diagnostics) {
    diagnostic.attempted.fill(0); diagnostic.applied.fill(0);
    diagnostic.accepted = diagnostic.replanned = false;
    diagnostic.ocp_seconds = std::numeric_limits<double>::quiet_NaN();
    diagnostic.status.clear();
  }
}

DMPCSession dmpc_session(std::uint64_t generation, std::int64_t barrier,
                         std::uint64_t configuration_version) {
  if (!generation || barrier < 0)
    throw std::invalid_argument("DMPC session requires generation and steady barrier");
  return {generation, barrier, configuration_version};
}
bool operator==(const DMPCSession& a, const DMPCSession& b) noexcept {
  return a.generation == b.generation && a.barrier_steady_ns == b.barrier_steady_ns &&
    a.configuration_version == b.configuration_version;
}
bool operator!=(const DMPCSession& a, const DMPCSession& b) noexcept { return !(a == b); }
bool operator==(const DMPCPlanIdentity& a, const DMPCPlanIdentity& b) noexcept {
  return a.session == b.session && a.job == b.job && a.planning_source_ns == b.planning_source_ns &&
    a.target_activation_ns == b.target_activation_ns && a.valid_until_ns == b.valid_until_ns;
}
bool operator!=(const DMPCPlanIdentity& a, const DMPCPlanIdentity& b) noexcept { return !(a == b); }
const char* dmpc_async_status(DMPCAsyncStatus status) noexcept {
#define STATUS(name) case DMPCAsyncStatus::name: return #name
  switch (status) {
    STATUS(Accepted); STATUS(AdmittedOriginalTierTwoFallback); STATUS(PlanReady); STATUS(NoPlan);
    STATUS(UnsupportedTargetPrediction); STATUS(InvalidSnapshot); STATUS(MissingCommonSource); STATUS(SourceGap);
    STATUS(FutureActivation); STATUS(ExpiredPlan); STATUS(RetiredSession); STATUS(PlanningDeadline);
    STATUS(JointPlanMismatch); STATUS(OriginalAnchorMismatch); STATUS(OriginalAppliedResidualRejected);
    STATUS(OriginalInputBoxRejected); STATUS(ModeChanged); STATUS(QueueFull); STATUS(OutcomeQueueFull);
    STATUS(DuplicateJob); STATUS(WorkerStopped);
  }
#undef STATUS
  return "InvalidStatus";
}

struct DMPCJointPlan::Data {
  DMPCPlanIdentity identity{};
  FleetInput source{}, target{};
  std::array<DMPCPlan, kMaxRobots> plans{};
  std::array<DMPCDiagnostic, kMaxRobots> diagnostics{};
  std::array<OriginalParameters, kMaxRobots> parameters{};
  std::array<double, kMaxRobots> progress{}, slack{};
  std::array<int, kMaxRobots> tiers{};
  std::int64_t enqueued = -1, begin = -1, end = -1, deadline = -1;
  double round_seconds = 0;
  bool offline_future = false, deadline_missed = false;

};
DMPCJointPlan::DMPCJointPlan(std::unique_ptr<Data> data) : data_(std::move(data)) {}
DMPCJointPlan::~DMPCJointPlan() = default;
const DMPCPlanIdentity& DMPCJointPlan::identity() const noexcept { return data_->identity; }
const DMPCPlan& DMPCJointPlan::plan(std::size_t robot) const {
  if (robot >= data_->target.count) throw std::out_of_range("DMPC joint plan robot index");
  return data_->plans[robot];
}
const DMPCDiagnostic& DMPCJointPlan::diagnostic(std::size_t robot) const {
  if (robot >= data_->target.count) throw std::out_of_range("DMPC joint diagnostic robot index");
  return data_->diagnostics[robot];
}
const DMPCOriginalProblem& DMPCJointPlan::original_problem(std::size_t robot) const {
  if (robot >= data_->target.count) throw std::out_of_range("DMPC original problem robot index");
  return data_->parameters[robot];
}
const FleetInput& DMPCJointPlan::planning_source() const noexcept { return data_->source; }
const FleetInput& DMPCJointPlan::target() const noexcept { return data_->target; }
int DMPCJointPlan::tier(std::size_t robot) const {
  if (robot >= data_->target.count) throw std::out_of_range("DMPC joint tier robot index");
  return data_->tiers[robot];
}
bool DMPCJointPlan::planning_deadline_missed() const noexcept { return data_->deadline_missed; }
std::int64_t DMPCJointPlan::worker_begin_steady_ns() const noexcept { return data_->begin; }
std::int64_t DMPCJointPlan::worker_end_steady_ns() const noexcept { return data_->end; }
std::int64_t DMPCJointPlan::deadline_steady_ns() const noexcept { return data_->deadline; }
double DMPCJointPlan::replan_round_seconds() const noexcept { return data_->round_seconds; }

DMPCReplanResult NativeDMPC::replan(const DMPCPlanningSnapshot& snapshot) {
  DMPCReplanResult result{};
  auto& w = *workspace_;
  if (!snapshot.supported_) { result.status = DMPCAsyncStatus::UnsupportedTargetPrediction; return result; }
  if (snapshot.identity_.session.configuration_version != w.config.configuration_version ||
      !valid_fleet(snapshot.target_, w.config.count) || !valid_fleet(snapshot.source_, w.config.count) ||
      !request_memory_matches(snapshot.target_, w.config) || !request_memory_matches(snapshot.source_, w.config)) return result;
  if (snapshot.warm_ && (snapshot.warm_->identity().session != snapshot.identity_.session ||
      snapshot.warm_->identity().target_activation_ns + static_cast<std::int64_t>(std::llround(w.p.planning_step * 1e9)) !=
        snapshot.identity_.target_activation_ns)) return result;
  // Every mutable planning seed is copied from this snapshot, not a previous
  // worker call. No schedule.advance, path progress advance or task/history call.
  w.progress = snapshot.progress_; w.has_plans = static_cast<bool>(snapshot.warm_);
  if (snapshot.warm_) w.plans = snapshot.warm_->data_->plans;
  w.tiers.fill(1); w.slack.fill(0);
  w.original_parameters.fill(OriginalParameters{});
  for (auto& diagnostic : w.diagnostics) {
    diagnostic.attempted.fill(0); diagnostic.applied.fill(0); diagnostic.accepted = diagnostic.replanned = false;
    diagnostic.ocp_seconds = std::numeric_limits<double>::quiet_NaN(); diagnostic.status.clear();
  }
  auto data = std::make_unique<DMPCJointPlan::Data>();
  data->identity = snapshot.identity_; data->source = snapshot.source_; data->target = snapshot.target_;
  data->enqueued = snapshot.enqueued_steady_ns_; data->deadline = snapshot.deadline_steady_ns_;
  data->offline_future = snapshot.offline_future_; data->begin = steady_ns();
  const auto& input = snapshot.target_;
  for (std::size_t i = 0; i < input.count; ++i) {
    if (stopped(input.modes[i])) w.current[i] = w.stop_plan(input.states[i], input.modes[i], w.config.drives[i],
      {input.previous_applied_acceleration[i], input.previous_applied_alpha[i]});
    else if (!w.has_plans) w.current[i] = braking_plan(input.states[i], w.p.horizon_steps, w.p.planning_step, w.limits);
    else {
      auto& shifted = w.current[i]; shifted.horizon = w.p.horizon_steps;
      for (std::size_t k = 0; k < w.p.horizon_steps; ++k) shifted.states[k] = w.plans[i].states[k + 1];
      shifted.states[w.p.horizon_steps] = w.plans[i].states[w.p.horizon_steps];
      for (std::size_t k = 0; k + 1 < w.p.horizon_steps; ++k) shifted.inputs[k] = w.plans[i].inputs[k + 1];
      shifted.inputs[w.p.horizon_steps - 1] = {0, 0};
      const double turns = std::nearbyint((input.states[i][2] - shifted.states[0][2]) / (2 * kPi));
      if (turns != 0) for (std::size_t k = 0; k <= w.p.horizon_steps; ++k) shifted.states[k][2] += 2 * kPi * turns;
    }
    w.timelines[i] = timeline(w.current[i], w.p.planning_step);
  }
  for (std::size_t i = 0; i < input.count; ++i) if (!stopped(input.modes[i])) w.solve(i, input);
  w.plans = w.current; w.has_plans = true;
  data->round_seconds = static_cast<double>(steady_ns() - data->begin) * 1e-9;
  data->plans = w.plans; data->diagnostics = w.diagnostics; data->parameters = w.original_parameters;
  data->progress = w.progress; data->tiers = w.tiers; data->slack = w.slack;
  auto* final_data = data.get();
  result.plan = std::shared_ptr<const DMPCJointPlan>(new DMPCJointPlan(std::move(data)));
  // Finish constructing the immutable object and its control block before
  // measuring readiness; the local result has not been published to a queue.
  final_data->end = steady_ns(); final_data->deadline_missed = final_data->end > final_data->deadline;
  result.status = result.plan->planning_deadline_missed() ? DMPCAsyncStatus::PlanningDeadline : DMPCAsyncStatus::PlanReady;
  return result;
}

struct DMPCHeldPlanOwner::Workspace {
  NativeDMPC::Workspace evaluate;
  DMPCSession session{};
  FleetInput observed_source{};
  DMPCAsyncStatus source_status = DMPCAsyncStatus::MissingCommonSource;
  std::shared_ptr<const DMPCJointPlan> active;
  bool due = false, broken = false;
  explicit Workspace(const ControllerConfig& config) : evaluate(config, false) {}
  bool source_matches(const FleetInput& current) const {
    return source_status == DMPCAsyncStatus::Accepted && !broken &&
      current.epoch_ns == evaluate.schedule->previous_ns() && same_source_values(current, observed_source);
  }
};
DMPCHeldPlanOwner::DMPCHeldPlanOwner(const ControllerConfig& config) : workspace_(std::make_unique<Workspace>(config)) {}
DMPCHeldPlanOwner::~DMPCHeldPlanOwner() = default;
void DMPCHeldPlanOwner::reset_session(const DMPCSession& session) {
  auto& w = *workspace_;
  const auto expected = dmpc_session(session.generation, session.barrier_steady_ns, w.evaluate.config.configuration_version);
  if (expected != session || (w.session.generation && session.generation <= w.session.generation))
    throw std::invalid_argument("DMPC session reset requires matching model and increasing generation");
  w.session = session; w.active.reset(); w.evaluate.schedule->reset();
  w.broken = w.due = false; w.source_status = DMPCAsyncStatus::MissingCommonSource;
}
DMPCAsyncStatus DMPCHeldPlanOwner::observe_source(const FleetInput& source, const DMPCSession& session) {
  auto& w = *workspace_;
  if (!w.session.generation || session != w.session) return DMPCAsyncStatus::RetiredSession;
  if (w.broken) return DMPCAsyncStatus::SourceGap;
  if (!valid_fleet(source, w.evaluate.config.count) || !request_memory_matches(source, w.evaluate.config))
    return DMPCAsyncStatus::InvalidSnapshot;
  try { w.due = w.evaluate.schedule->advance(source.epoch_ns); }
  catch (const UnsupportedControlContract&) {
    w.broken = true; w.due = false; w.active.reset(); w.source_status = DMPCAsyncStatus::SourceGap;
    return w.source_status;
  }
  w.observed_source = source;
  w.source_status = DMPCAsyncStatus::Accepted;
  return w.source_status;
}
bool DMPCHeldPlanOwner::replan_due() const noexcept { return workspace_->due; }
DMPCAsyncStatus DMPCHeldPlanOwner::prepare_snapshot(const FleetInput& source, const DMPCSession& session,
    std::uint64_t job, std::int64_t activation, const DMPCJobTiming& timing, DMPCPlanningSnapshot& output,
    const std::shared_ptr<const DMPCJointPlan>& warm, const DMPCOfflineHeldMotion* offline) {
  output = DMPCPlanningSnapshot{};
  auto& owner = *workspace_; auto& w = owner.evaluate;
  if (!owner.session.generation || session != owner.session) return DMPCAsyncStatus::RetiredSession;
  if (!valid_fleet(source, w.config.count) || !job || !owner.source_matches(source)) return DMPCAsyncStatus::MissingCommonSource;
  const auto period = static_cast<std::int64_t>(std::llround(w.p.planning_step * 1e9));
  if (activation < source.epoch_ns || activation > std::numeric_limits<std::int64_t>::max() - period ||
      activation - source.epoch_ns > period || (activation - w.schedule->origin_ns()) % period != 0 ||
      timing.source_steady_ns < session.barrier_steady_ns || timing.enqueued_steady_ns < timing.source_steady_ns)
    return DMPCAsyncStatus::InvalidSnapshot;
  const auto budget = activation == source.epoch_ns ? static_cast<std::int64_t>(std::llround(w.config.stopping.dt * 1e9)) : activation - source.epoch_ns;
  if (timing.source_steady_ns > std::numeric_limits<std::int64_t>::max() - budget) return DMPCAsyncStatus::InvalidSnapshot;
  if (warm && (warm->identity().session != session ||
      warm->identity().target_activation_ns + period != activation)) return DMPCAsyncStatus::InvalidSnapshot;
  FleetInput target = source; target.epoch_ns = activation;
  const bool future = activation != source.epoch_ns;
  if (future) {
    const auto& c = w.config;
    if (c.acceleration_slew_enabled() || !offline || !source.deterministic_f1_plant_offline || offline->source_epoch_ns != source.epoch_ns ||
        offline->hold_until_ns < activation || c.dispatch_delay_ns || c.execution_delay_ns ||
        c.execution_net_error_v != 0 || c.execution_net_error_w != 0 || c.source_position_error_m != 0 ||
        c.source_yaw_error_rad != 0 || c.source_speed_error != 0 || c.source_yaw_rate_error != 0)
      return DMPCAsyncStatus::UnsupportedTargetPrediction;
    const double tau = static_cast<double>(activation - source.epoch_ns) * 1e-9;
    for (std::size_t i = 0; i < source.count; ++i) {
      if (!finite(offline->net[i]) || !w.applied_box(source.states[i], source.modes[i], c.drives[i]).contains(offline->net[i]))
        return DMPCAsyncStatus::UnsupportedTargetPrediction;
      target.states[i] = held_state(source.states[i], offline->net[i], tau);
    }
  }
  output.source_ = source; output.target_ = target; output.warm_ = warm;
  output.identity_.session = session; output.identity_.job = job; output.identity_.planning_source_ns = source.epoch_ns;
  output.identity_.target_activation_ns = activation; output.identity_.valid_until_ns = activation + period;
  output.source_steady_ns_ = timing.source_steady_ns; output.enqueued_steady_ns_ = timing.enqueued_steady_ns;
  output.deadline_steady_ns_ = timing.source_steady_ns + budget; output.offline_future_ = future;
  w.progress.fill(0); if (warm) w.progress = warm->data_->progress;
  for (std::size_t i = 0; i < target.count; ++i) if (!stopped(target.modes[i])) w.update_progress(i, target.states[i]);
  output.progress_ = w.progress;
  output.supported_ = true;
  return DMPCAsyncStatus::Accepted;
}
DMPCAsyncStatus DMPCHeldPlanOwner::activate(const FleetInput& current, const DMPCSession& session,
    const std::shared_ptr<const DMPCJointPlan>& plan, const DMPCPlanIdentity& jointly_ready, std::int64_t now) {
  auto& owner = *workspace_;
  if (session != owner.session || (plan && plan->identity().session != session)) return DMPCAsyncStatus::RetiredSession;
  if (!owner.source_matches(current)) return owner.broken ? DMPCAsyncStatus::SourceGap : DMPCAsyncStatus::MissingCommonSource;
  if (!plan) return DMPCAsyncStatus::NoPlan;
  const auto& data = *plan->data_;
  if (data.identity.session.configuration_version != owner.evaluate.config.configuration_version ||
      data.identity != jointly_ready) return DMPCAsyncStatus::JointPlanMismatch;
  if (current.epoch_ns < data.identity.target_activation_ns) return DMPCAsyncStatus::FutureActivation;
  if (current.epoch_ns != data.identity.target_activation_ns) return DMPCAsyncStatus::ExpiredPlan;
  if (now < data.end || data.deadline_missed || now > data.deadline) return DMPCAsyncStatus::PlanningDeadline;
  if (data.offline_future && !current.deterministic_f1_plant_offline) return DMPCAsyncStatus::UnsupportedTargetPrediction;
  owner.active = plan;
  // Adopting the immutable candidate does not grant command qualification.
  return DMPCAsyncStatus::PlanReady;
}
DMPCApplyResult DMPCHeldPlanOwner::apply_held(const FleetInput& input, const DMPCSession& session, StepResult& result) {
  DMPCApplyResult checked{};
  auto& owner = *workspace_; auto& w = owner.evaluate;
  result.count = input.count; result.epoch_ns = input.epoch_ns; result.sequence = input.sequence;
  result.pairs.clear(); result.qualified = false; result.history_pending = false;
  result.timing.replanned = false; result.timing.ocp_s = 0;
  result.timing.replan_round_s = std::numeric_limits<double>::quiet_NaN();
  checked.status = session != owner.session ? DMPCAsyncStatus::RetiredSession :
    !owner.source_matches(input) ? (owner.broken ? DMPCAsyncStatus::SourceGap : DMPCAsyncStatus::MissingCommonSource) : DMPCAsyncStatus::NoPlan;
  const auto plan = owner.active;
  bool eligible = plan && session == owner.session && owner.source_matches(input);
  if (plan) {
    checked.identity = plan->identity();
    if (input.epoch_ns < checked.identity.target_activation_ns) { checked.status = DMPCAsyncStatus::FutureActivation; eligible = false; }
    if (input.epoch_ns >= checked.identity.valid_until_ns) { checked.status = DMPCAsyncStatus::ExpiredPlan; eligible = false; }
    if (plan->data_->offline_future && !input.deterministic_f1_plant_offline) {
      checked.status = DMPCAsyncStatus::UnsupportedTargetPrediction; eligible = false;
    }
  }
  if (!valid_fleet(input, w.config.count)) { checked.status = DMPCAsyncStatus::InvalidSnapshot; eligible = false; }
  bool all = eligible;
  for (std::size_t i = 0; i < std::min(input.count, w.config.count); ++i) {
    auto& robot = result.robots[i]; const auto& state = input.states[i]; const auto& drive = w.config.drives[i];
    robot.rows.clear(); robot.solution.safety_slack.clear(); robot.solution.residuals.clear();
    robot.net_box = w.applied_box(state, input.modes[i], drive,
      {input.previous_applied_acceleration[i], input.previous_applied_alpha[i]}, &robot);
    robot.input_box = actuator_box_for_net(state, robot.net_box, drive);
    const auto brake = robot.net_box.clip({-state[3] / w.config.stopping.dt, -state[4] / w.config.stopping.dt});
    robot.brake_raw = raw_control(state, brake, drive); robot.net_control = brake;
    robot.tier = 1; robot.maximum_slack = 0; robot.planner_accepted = false;
    robot.planner_attempted.fill(0); robot.planner_applied.fill(0); robot.planner_tolerances = w.p.residual_tolerances;
    robot.planner_status = dmpc_async_status(checked.status); robot.planner_maximum_violation = 0;
    bool robot_ok = eligible;
    if (plan) {
      const auto& data = *plan->data_; const auto& diagnostic = data.diagnostics[i];
      robot.planner_attempted = diagnostic.attempted; robot.planner_accepted = diagnostic.accepted; robot.planner_status = diagnostic.status;
      checked.residuals[i] = diagnostic.applied;
      robot.tier = stopped(input.modes[i]) ? 1 : data.tiers[i];
      if (!stopped(input.modes[i])) robot.net_control = robot.net_box.clip(data.plans[i].inputs[0]);
      if (input.modes[i] != data.target.modes[i]) { checked.status = DMPCAsyncStatus::ModeChanged; robot_ok = false; }
      if (!stopped(input.modes[i]) && eligible) {
        const auto& record = data.parameters[i]; auto& problem = *w.layouts[record.neighbors];
        std::copy_n(record.values.begin(), record.count, problem.values.begin());
        for (std::size_t j = 0; j < 5; ++j) problem.lbx[j] = problem.ubx[j] = data.target.states[i][j];
        for (std::size_t k = 1; k < w.p.horizon_steps; ++k) problem.ubx[5 * k + 3] = std::min(w.config.stopping.v_max, w.cruise);
        w.pack_plan(data.plans[i], problem.candidate.data());
        try { checked.residuals[i] = problem.violation(problem.candidate.data(), w.p.horizon_steps); }
        catch (const std::exception&) { checked.residuals[i].fill(std::numeric_limits<double>::infinity()); }
        if (!w.residual_accepted(checked.residuals[i])) { checked.status = DMPCAsyncStatus::OriginalAppliedResidualRejected; robot_ok = false; }
        const double elapsed = static_cast<double>(input.epoch_ns - data.identity.target_activation_ns) * 1e-9;
        const auto anchor = held_state(data.target.states[i], data.plans[i].inputs[0], elapsed);
        for (std::size_t j = 0; j < 5; ++j) {
          const auto category = j < 2 ? 5 : j + 4;
          const double difference = std::abs(j == 2 ? std::remainder(state[j] - anchor[j], 2 * kPi) : state[j] - anchor[j]);
          checked.residuals[i][category] = std::max(checked.residuals[i][category], difference);
          if (difference > w.p.residual_tolerances[category]) { checked.status = DMPCAsyncStatus::OriginalAnchorMismatch; robot_ok = false; }
        }
        for (std::size_t j = 0; j < 2; ++j) {
          const double delta = std::abs(robot.net_control[j] - data.plans[i].inputs[0][j]);
          checked.residuals[i][9 + j] = std::max(checked.residuals[i][9 + j], delta);
          if (delta > w.p.residual_tolerances[9 + j]) { checked.status = DMPCAsyncStatus::OriginalInputBoxRejected; robot_ok = false; }
        }
      }
      robot.planner_applied = checked.residuals[i];
      robot.planner_maximum_violation = *std::max_element(checked.residuals[i].begin(), checked.residuals[i].end());
      robot.maximum_slack = robot.tier == 1 ? 0.0 : robot.planner_maximum_violation;
    }
    robot.raw_control = raw_control(state, robot.net_control, drive); robot.solution.control = robot.raw_control;
    robot.solution.tier = robot.tier; robot.solution.maximum_slack = robot.maximum_slack;
    robot.minimum_residual = std::numeric_limits<double>::infinity(); robot.wall_h = std::numeric_limits<double>::infinity();
    robot.wall_psi = std::numeric_limits<double>::quiet_NaN(); robot.pair_h = std::numeric_limits<double>::infinity();
    for (const auto& wall : w.config.walls) robot.wall_h = std::min(robot.wall_h, wall_geometry(state, wall, w.config.shapes[i], w.config.geometry).value);
    robot.static_support_nonempty = true; robot.common_feasible = true; robot.coverage_complete = true;
    robot.algebraic_feasible = finite(robot.raw_control) && robot.input_box.contains(robot.raw_control);
    robot.execution_qualified = robot_ok && robot.algebraic_feasible;
    robot.qualification_reason = robot.execution_qualified ? "native_dmpc_current_anchor_original_ocp_and_input_box" : dmpc_async_status(checked.status);
    robot.ocp_seconds = std::numeric_limits<double>::quiet_NaN(); all = all && robot.execution_qualified;
  }
  if (input.count == 2 && valid_fleet(input, 2)) {
    const double pair_h = pair_geometry(input.states[0], input.states[1], w.config.shapes[0], w.config.shapes[1], w.config.geometry).value;
    PairResult pair{}; pair.first = 0; pair.second = 1; pair.representative.h = pair_h;
    pair.representative.drift = std::numeric_limits<double>::quiet_NaN(); pair.admitted = all;
    pair.selected_branch = "native_dmpc_multiple_shooting"; result.pairs.push(pair);
    result.robots[0].pair_h = result.robots[1].pair_h = pair_h;
  }
  if (all) {
    checked.status = DMPCAsyncStatus::Accepted;
    for (std::size_t i = 0; i < input.count; ++i) if (result.robots[i].tier == 2) checked.status = DMPCAsyncStatus::AdmittedOriginalTierTwoFallback;
  }
  checked.qualified = result.qualified = all;
  return checked;
}
std::shared_ptr<const DMPCJointPlan> DMPCHeldPlanOwner::active_plan() const noexcept { return workspace_->active; }

const DMPCDiagnostic& NativeDMPC::diagnostic(std::size_t robot) const {
  if (robot >= workspace_->config.count) throw std::out_of_range("DMPC diagnostic robot index");
  return workspace_->diagnostics[robot];
}
const DMPCPlan& NativeDMPC::plan(std::size_t robot) const {
  if (robot >= workspace_->config.count) throw std::out_of_range("DMPC plan robot index");
  return workspace_->plans[robot];
}
std::size_t NativeDMPC::replan_steps() const noexcept { return workspace_->stride; }
std::string NativeDMPC::audit_json() const {
  Json robots = Json::array();
  for (std::size_t i = 0; i < workspace_->config.count; ++i) {
    const auto& d = workspace_->diagnostics[i];
    Json attempted = Json::object(), applied = Json::object(), tolerances = Json::object();
    for (std::size_t j = 0; j < residual_categories.size(); ++j) {
      attempted[residual_categories[j]] = std::isfinite(d.attempted[j]) ? Json(d.attempted[j]) : Json("inf");
      applied[residual_categories[j]] = std::isfinite(d.applied[j]) ? Json(d.applied[j]) : Json("inf");
      tolerances[residual_categories[j]] = d.tolerances[j];
    }
    robots.push_back({{"robot_id", i}, {"attempted", attempted}, {"applied", applied}, {"tolerances", tolerances},
      {"accepted", d.accepted}, {"status", d.status}, {"replanned", d.replanned},
      {"ocp_seconds", std::isfinite(d.ocp_seconds) ? Json(d.ocp_seconds) : Json(nullptr)}});
  }
  return Json{{"backend", "native_cpp_casadi_ipopt_mumps"}, {"planning_step", workspace_->p.planning_step},
    {"horizon_steps", workspace_->p.horizon_steps}, {"replan_control_periods", workspace_->stride},
    {"source_phase_origin_ns", workspace_->schedule->origin_ns()},
    {"last_source_epoch_ns", workspace_->schedule->previous_ns()},
    {"supported_task", "direct_two_car_exp1_corridor"}, {"robots", robots}}.dump();
}
std::string NativeDMPC::replay_graph_json(const std::string& configuration_json,
                                          const std::string& input_json) {
  const auto config = config_from_json(configuration_json);
  Workspace workspace(config);
  const auto input = Json::parse(input_json);
  const std::size_t neighbor_count = input.at("neighbors");
  if (neighbor_count > 1) throw std::invalid_argument("Native Exp 1 graph has only zero/one neighbor layout");
  auto& problem = *workspace.layouts[neighbor_count];
  const auto point = input.at("w").get<std::vector<double>>();
  const auto values = input.at("p").get<std::vector<double>>();
  const auto lambda = input.at("lambda_g").get<std::vector<double>>();
  const double sigma = input.value("sigma", 1.0);
  if (point.size() != problem.x0.size() || values.size() != problem.values.size() || lambda.size() != problem.g.size())
    throw std::invalid_argument("DMPC graph reference vector dimensions differ from original OCP");
  const auto state = input.at("state").get<State>();
  for (std::size_t j = 0; j < 5; ++j) problem.lbx[j] = problem.ubx[j] = state[j];
  for (std::size_t k = 1; k < workspace.p.horizon_steps; ++k)
    problem.ubx[5 * k + 3] = std::min(config.stopping.v_max, workspace.cruise);
  const SX sigma_symbol = SX::sym("sigma"), lambda_symbol = SX::sym("lambda_g", problem.g.size());
  const SX gradient = SX::jacobian(problem.objective_symbol, problem.variables_symbol).T();
  const SX jacobian = SX::jacobian(problem.constraints_symbol, problem.variables_symbol);
  const SX hessian = SX::hessian(sigma_symbol * problem.objective_symbol +
    SX::dot(lambda_symbol, problem.constraints_symbol), problem.variables_symbol);
  const casadi::Function evaluate("dmpc_graph_audit", {problem.variables_symbol, problem.parameters_symbol,
    sigma_symbol, lambda_symbol}, {problem.objective_symbol, problem.constraints_symbol, gradient, jacobian, hessian});
  const auto outputs = evaluate(std::vector<casadi::DM>{casadi::DM(point), casadi::DM(values),
    casadi::DM(sigma), casadi::DM(lambda)});
  auto encoded_number = [](double value) -> Json {
    if (std::isfinite(value)) return value;
    if (std::isnan(value)) throw std::runtime_error("NaN in original native OCP graph");
    return value > 0 ? Json("inf") : Json("-inf");
  };
  auto encoded_vector = [&encoded_number](const std::vector<double>& vector) -> Json {
    Json values = Json::array();
    for (double value : vector) values.push_back(encoded_number(value));
    return values;
  };
  auto encoded_matrix = [&encoded_number](const casadi::DM& matrix) -> Json {
    const auto elements = casadi::DM::densify(matrix).nonzeros();
    Json rows = Json::array();
    for (casadi_int r = 0; r < matrix.size1(); ++r) {
      Json row = Json::array();
      for (casadi_int c = 0; c < matrix.size2(); ++c) row.push_back(encoded_number(elements[c * matrix.size1() + r]));
      rows.push_back(row);
    }
    return rows;
  };
  return Json{{"f", static_cast<double>(outputs[0])},
    {"g", encoded_vector(casadi::DM::densify(outputs[1]).nonzeros())},
    {"grad_f", encoded_vector(casadi::DM::densify(outputs[2]).nonzeros())},
    {"jac_g", encoded_matrix(outputs[3])}, {"hessian_lagrangian", encoded_matrix(outputs[4])},
    {"lbg", encoded_vector(problem.lbg)}, {"ubg", encoded_vector(problem.ubg)},
    {"lbx", encoded_vector(problem.lbx)}, {"ubx", encoded_vector(problem.ubx)}}.dump();
}
nlohmann::json dmpc_graph_replay(const nlohmann::json& input) {
  return Json::parse(NativeDMPC::replay_graph_json(input.at("config").dump(), input.dump()));
}

}  // namespace amr_control_core
