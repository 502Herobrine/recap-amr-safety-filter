#include "amr_control_core/pocket_policy.hpp"

#include <nlohmann/json.hpp>
#include <memory>

namespace amr_control_core {
namespace {

double wrapped(double angle) { return std::atan2(std::sin(angle), std::cos(angle)); }
bool stopped(const State& state, double tolerance) {
  return std::abs(state[3]) <= tolerance && std::abs(state[4]) <= tolerance;
}
void positive(double value, const char* message) {
  if (!std::isfinite(value) || value <= 0) throw std::invalid_argument(message);
}
void validate_stopping(const StoppingParameters& p) {
  positive(p.dt, "Sampling period must be finite and positive");
  positive(p.v_max, "Forward speed limit must be positive");
  if (!std::isfinite(p.v_min) || p.v_min >= 0) throw std::invalid_argument("Reverse speed limit must be negative");
  for (double value : {p.omega_max, p.omega_max_reverse, p.k_v, p.k_omega,
                       p.a_stop, p.alpha_stop, p.gamma_v, p.gamma_omega})
    positive(value, "Stopping rates, gains and angular speed limits must be positive");
}
void validate_nominal(const PocketNominalParameters& p) {
  for (double value : {p.speed_gain, p.heading_gain, p.omega_gain,
                       p.goal_position_tolerance, p.goal_heading_tolerance})
    positive(value, "Pocket guidance gains and goal tolerances must be positive");
}
const char* name(MotionMode mode) {
  switch (mode) {
    case MotionMode::CRUISE: return "CRUISE";
    case MotionMode::PASS: return "PASS";
    case MotionMode::YIELD_BRAKE: return "YIELD_BRAKE";
    case MotionMode::YIELD_REV_CRUISE: return "YIELD_REV_CRUISE";
    case MotionMode::YIELD_REV_STOP: return "YIELD_REV_STOP";
    case MotionMode::YIELD_HOLD: return "YIELD_HOLD";
  }
  throw std::invalid_argument("Unknown pocket motion mode");
}

}  // namespace

Vec2 PocketBudget::totals(const StoppingParameters& p) const {
  return {position_trigger + stopping_distance_sampled(std::abs(p.v_min), p.a_stop, p.gamma_v, p.dt),
          heading_trigger + stopping_distance_sampled(omega_trigger, p.alpha_stop, p.gamma_omega, p.dt)};
}
void PocketBudget::validate(const StoppingParameters& p) const {
  validate_stopping(p);
  for (double value : {position_tolerance, heading_tolerance, position_trigger,
                       heading_trigger, omega_trigger, dwell_time})
    positive(value, "Pocket tolerances, rates and dwell time must be positive");
  const auto required = totals(p);
  if (required[0] > position_tolerance || required[1] > heading_tolerance || omega_trigger > p.omega_max_reverse)
    throw std::invalid_argument("Pocket trigger violates sampled position/heading stopping budget");
}

YieldAutomaton::YieldAutomaton(const Vec3& pose, const StoppingParameters& p,
                             const PocketBudget& budget, double tolerance) {
  configure(pose, p, budget, tolerance);
}
void YieldAutomaton::configure(const Vec3& pose, const StoppingParameters& p,
                              const PocketBudget& budget, double tolerance) {
  budget.validate(p);
  if (!finite(pose) || !std::isfinite(tolerance) || tolerance < 0)
    throw std::invalid_argument("Pocket pose must be finite and stop tolerance nonnegative");
  pocket_pose_ = pose; parameters_ = p; budget_ = budget; stop_tolerance_ = tolerance;
  mode_ = MotionMode::CRUISE; entered_at_ = 0; last_release_ = last_update_ = -std::numeric_limits<double>::infinity();
  events_.clear(); fault_ = nullptr; configured_ = true;
}
void YieldAutomaton::reset() noexcept {
  mode_ = MotionMode::CRUISE; entered_at_ = 0.0;
  last_release_ = last_update_ = -std::numeric_limits<double>::infinity();
  events_.clear(); fault_ = nullptr;
}
Vec2 YieldAutomaton::pose_errors(const State& state) const {
  if (!finite(state)) throw std::invalid_argument("Pocket state must be finite");
  return {std::hypot(state[0] - pocket_pose_[0], state[1] - pocket_pose_[1]),
          std::abs(wrapped(state[2] - pocket_pose_[2]))};
}
void YieldAutomaton::transition(MotionMode mode, double time, const char* reason) {
  events_.push({time, mode_, mode, reason}); mode_ = mode; entered_at_ = time;
}
MotionMode YieldAutomaton::advance(const State& state, double time, const YieldGuards& guards) {
  if (!configured_) throw std::logic_error("Pocket automaton has not been configured");
  if (!std::isfinite(time) || time < last_update_)
    throw std::invalid_argument("Automaton time must be finite and monotonic");
  last_update_ = time;
  const bool at_rest = stopped(state, stop_tolerance_);
  const auto errors = pose_errors(state);
  switch (mode_) {
    case MotionMode::CRUISE:
      if (guards.yield_requested && time - last_release_ >= budget_.dwell_time)
        transition(MotionMode::YIELD_BRAKE, time, "single_lane_conflict");
      else if (guards.pass_requested)
        transition(MotionMode::PASS, time, "priority_granted");
      break;
    case MotionMode::PASS:
      if (guards.peer_cleared && time - entered_at_ >= budget_.dwell_time)
        transition(MotionMode::CRUISE, time, "conflict_clear_and_dwell_elapsed");
      break;
    case MotionMode::YIELD_BRAKE:
      if (at_rest && guards.route_clear)
        transition(MotionMode::YIELD_REV_CRUISE, time, "both_channels_zero_and_route_clear");
      break;
    case MotionMode::YIELD_REV_CRUISE:
      if (errors[0] <= budget_.position_trigger && errors[1] <= budget_.heading_trigger &&
          std::abs(state[4]) <= budget_.omega_trigger)
        transition(MotionMode::YIELD_REV_STOP, time, "sampled_dual_budget_trigger");
      break;
    case MotionMode::YIELD_REV_STOP:
      if (at_rest) {
        if (errors[0] <= budget_.position_tolerance && errors[1] <= budget_.heading_tolerance)
          transition(MotionMode::YIELD_HOLD, time, "zero_speed_and_certified_pose");
        else fault_ = "stopped_outside_certified_pocket_pose";
      }
      break;
    case MotionMode::YIELD_HOLD:
      if (guards.peer_cleared && time - entered_at_ >= budget_.dwell_time) {
        last_release_ = time;
        transition(MotionMode::CRUISE, time, "peer_clear_and_dwell_elapsed");
      }
      break;
  }
  return mode_;
}

void ReversePocketPath::validate() const {
  if (!finite(start) || !finite(finish) || finish[0] >= start[0])
    throw std::invalid_argument("Reverse pocket path requires finite endpoints toward decreasing x");
}
Vec3 ReversePocketPath::evaluate(double progress_value) const {
  validate();
  if (!std::isfinite(progress_value)) throw std::invalid_argument("Path progress must be finite");
  const double s = std::clamp(progress_value, 0.0, 1.0), dx = finish[0] - start[0], dy = finish[1] - start[1];
  const double blend = 10 * std::pow(s, 3) - 15 * std::pow(s, 4) + 6 * std::pow(s, 5);
  const double derivative = 30 * s * s * (1 - s) * (1 - s);
  return {start[0] + dx * s, start[1] + dy * blend, std::atan2(-dy * derivative, -dx)};
}
double ReversePocketPath::progress(const State& state) const {
  validate();
  if (!finite(state)) throw std::invalid_argument("Path state must be finite");
  return std::clamp((state[0] - start[0]) / (finish[0] - start[0]), 0.0, 1.0);
}
double ReversePocketPath::tracking_heading(const State& state, bool reverse, double lookahead) const {
  if (!std::isfinite(lookahead)) throw std::invalid_argument("Path lookahead must be finite");
  const double increment = lookahead / std::abs(finish[0] - start[0]);
  const auto target = evaluate(std::clamp(progress(state) + (reverse ? increment : -increment), 0.0, 1.0));
  const Vec2 delta{target[0] - state[0], target[1] - state[1]};
  if (std::hypot(delta[0], delta[1]) < 1e-8) return target[2];
  return wrapped(std::atan2(delta[1], delta[0]) + (reverse ? kPi : 0));
}

Vec2 pocket_nominal_reference(const State& state, const Vec3& goal, double cruise_speed,
                             const PocketNominalParameters& p, const StoppingParameters& stopping,
                             const ReversePocketPath* path, bool reverse, bool waiting) {
  if (!finite(state) || !finite(goal)) throw std::invalid_argument("Pocket guidance state and goal must be finite");
  validate_nominal(p); positive(cruise_speed, "Pocket guidance speed must be positive");
  double speed, omega;
  if (path != nullptr) {
    const double progress = path->progress(state);
    const auto pose = path->evaluate(progress);
    const double dx = path->finish[0] - path->start[0], dy = path->finish[1] - path->start[1];
    const double derivative = 30 * progress * progress * (1 - progress) * (1 - progress);
    const double second = 60 * progress * (1 - progress) * (1 - 2 * progress);
    const double slope = dy * derivative / dx;
    const double theta_x = (dy * second / (dx * dx)) / (1 + slope * slope);
    const double lateral = (state[1] - pose[1]) * std::cos(pose[2]);
    const double direction = reverse ? -1 : 1, heading_error = wrapped(pose[2] - state[2]);
    omega = theta_x * state[3] * std::cos(state[2]) + p.heading_gain * heading_error - direction * 1.5 * lateral;
    speed = direction * cruise_speed * std::max(0.1, std::cos(heading_error));
  } else {
    const double dx = goal[0] - state[0], dy = goal[1] - state[1], distance = std::hypot(dx, dy);
    const bool terminal = distance <= p.goal_position_tolerance;
    const double heading = terminal ? goal[2] : std::atan2(dy / std::max(distance, 1e-12), dx / std::max(distance, 1e-12));
    const double error = wrapped(heading - state[2]);
    omega = p.heading_gain * error;
    speed = terminal ? 0.0 : std::min(cruise_speed, 1.5 * distance) * std::max(0.0, std::cos(error));
  }
  if (waiting) speed = omega = 0.0;
  const double limit = reverse ? stopping.omega_max_reverse : stopping.omega_max;
  return {speed, std::clamp(omega, -limit, limit)};
}
bool pocket_goal_brake_ready(const State& state, const Vec3& goal, const PocketNominalParameters& p,
                             const StoppingParameters& stopping) {
  return std::hypot(state[0] - goal[0], state[1] - goal[1]) +
      stopping_distance_sampled(state[3], stopping.a_stop, stopping.gamma_v, stopping.dt) <= p.goal_position_tolerance &&
    std::abs(wrapped(state[2] - goal[2])) +
      stopping_distance_sampled(state[4], stopping.alpha_stop, stopping.gamma_omega, stopping.dt) <= p.goal_heading_tolerance;
}
bool pocket_goal_satisfied(const State& state, const Vec3& goal, const PocketNominalParameters& p,
                          double stop_tolerance) {
  return std::hypot(state[0] - goal[0], state[1] - goal[1]) <= p.goal_position_tolerance &&
    std::abs(wrapped(state[2] - goal[2])) <= p.goal_heading_tolerance && stopped(state, stop_tolerance);
}

FleetPocketPolicy::FleetPocketPolicy(const PocketFleetConfig& config) { configure(config); }
void FleetPocketPolicy::configure(const PocketFleetConfig& config) {
  if (config.count < 2 || config.count > kMaxRobots || config.passer >= config.count ||
      config.yielders.size == 0 || config.yielders.size >= config.count)
    throw std::invalid_argument("Pocket fleet requires a passer and distinct yielding robots");
  if (config.protocol == PocketFleetProtocol::ROS_CASCADE &&
      (config.count != 3 || config.yielders.size != 2))
    throw std::invalid_argument("Original ROS cascade requires one passer and two yielders");
  config.budget.validate(config.stopping); validate_nominal(config.nominal);
  positive(config.conflict_distance, "Pocket conflict distance must be positive");
  positive(config.cruise_speed, "Pocket cruise speed must be positive");
  positive(config.path_speed, "Pocket path speed must be positive");
  if (config.cruise_speed > config.stopping.v_max || config.path_speed > config.stopping.v_max ||
      !std::isfinite(config.stop_tolerance) || config.stop_tolerance < 0)
    throw std::invalid_argument("Pocket speed/tolerance violates its declared stopping domain");
  role_.fill(-1);
  for (std::size_t k = 0; k < config.count; ++k) {
    if (!finite(config.goals[k])) throw std::invalid_argument("Pocket goal must be finite");
    const auto limits = config.drives[k].net_limits();
    if (config.stopping.a_stop > limits[0] / 2 + 1e-12 || config.stopping.alpha_stop > limits[1] / 2 + 1e-12)
      throw std::invalid_argument("Pocket stop rates exceed half the guaranteed net authority");
  }
  for (std::size_t slot = 0; slot < config.yielders.size; ++slot) {
    const auto& spec = config.yielders[slot];
    if (spec.robot >= config.count || spec.robot == config.passer || role_[spec.robot] != -1 ||
        !finite(spec.pocket_pose) || !std::isfinite(spec.clear_distance))
      throw std::invalid_argument("Pocket yielder declaration is invalid");
    role_[spec.robot] = static_cast<int>(slot);
    auto& current = slots_[slot];
    current.automaton.configure(spec.pocket_pose, config.stopping, config.budget, config.stop_tolerance);
    current.has_path = current.complete = current.exit_path = false;
  }
  config_ = config; goal_braking_.fill(false); completed_.fill(false);
  result_ = PocketFleetResult{}; result_.count = config.count;
  last_update_ = -std::numeric_limits<double>::infinity(); configured_ = true;
}
void FleetPocketPolicy::reset() noexcept {
  for (auto& slot : slots_) {
    slot.automaton.reset(); slot.path = ReversePocketPath{};
    slot.has_path = slot.complete = slot.exit_path = false;
  }
  goal_braking_.fill(false); completed_.fill(false);
  result_ = PocketFleetResult{}; result_.count = config_.count;
  last_update_ = -std::numeric_limits<double>::infinity();
}
const YieldAutomaton& FleetPocketPolicy::automaton(std::size_t robot) const {
  if (robot >= config_.count || role_[robot] < 0) throw std::out_of_range("Robot is not a configured pocket yielder");
  return slots_[static_cast<std::size_t>(role_[robot])].automaton;
}
ReversePocketPath FleetPocketPolicy::retreat_request(std::size_t robot, const State& state) const {
  if (robot >= config_.count || role_[robot] < 0) throw std::out_of_range("Robot is not a configured pocket yielder");
  const auto& spec = config_.yielders[static_cast<std::size_t>(role_[robot])];
  ReversePocketPath path{{state[0], state[1]}, {spec.pocket_pose[0], spec.pocket_pose[1]}};
  path.validate(); return path;
}
const ReversePocketPath* FleetPocketPolicy::active_path(std::size_t robot) const noexcept {
  if (robot >= config_.count || role_[robot] < 0) return nullptr;
  const auto& slot = slots_[static_cast<std::size_t>(role_[robot])];
  return slot.has_path ? &slot.path : nullptr;
}
const PocketFleetResult& FleetPocketPolicy::advance(const std::array<State, kMaxRobots>& states,
                                                  double time, const PocketFleetGuards& guards) {
  if (!configured_) throw std::logic_error("Pocket fleet policy has not been configured");
  if (!std::isfinite(time) || time < last_update_) throw std::invalid_argument("Pocket fleet time must be monotonic");
  for (std::size_t k = 0; k < config_.count; ++k)
    if (!finite(states[k])) throw std::invalid_argument("Pocket fleet state must be finite");
  last_update_ = time; result_.fault = nullptr; result_.guard_reason.fill(nullptr);
  result_.execution_guard_reason.fill(nullptr);
  const double passer_x = states[config_.passer][0];
  double front = -std::numeric_limits<double>::infinity(); bool active = false;
  for (std::size_t k = 0; k < config_.yielders.size; ++k)
    if (!slots_[k].complete) { front = std::max(front, states[config_.yielders[k].robot][0]); active = true; }
  if (!active) front = std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < config_.yielders.size; ++k) {
    const auto& spec = config_.yielders[k]; auto& slot = slots_[k];
    const auto robot = spec.robot; const auto previous = slot.automaton.mode();
    bool route_clear = true;
    if (previous == MotionMode::YIELD_BRAKE && stopped(states[robot], config_.stop_tolerance)) {
      slot.path = retreat_request(robot, states[robot]); slot.has_path = true;
      route_clear = guards.retreat_evaluated[robot] && guards.retreat_clear[robot];
      if (!route_clear) result_.guard_reason[robot] = guards.retreat_evaluated[robot] ?
        "retreat_route_certificate_rejected" : "retreat_route_certificate_missing";
    }
    bool peer_cleared = passer_x <= spec.pocket_pose[0] - spec.clear_distance;
    for (std::size_t other = 0; other < config_.yielders.size; ++other)
      if (config_.yielders[other].pocket_pose[0] > spec.pocket_pose[0] &&
          !(slots_[other].complete && !slots_[other].exit_path)) peer_cleared = false;
    if (peer_cleared && previous == MotionMode::YIELD_HOLD) {
      peer_cleared = guards.exit_evaluated[robot] && guards.exit_clear[robot];
      if (!peer_cleared) result_.guard_reason[robot] = guards.exit_evaluated[robot] ?
        "exit_route_certificate_rejected" : "exit_route_certificate_missing";
    }
    const bool conflict = !slot.complete && passer_x > front && passer_x - front < config_.conflict_distance;
    result_.modes[robot] = slot.automaton.advance(states[robot], time, {conflict, false, route_clear, peer_cleared});
    if (previous == MotionMode::YIELD_HOLD && result_.modes[robot] == MotionMode::CRUISE)
      slot.complete = slot.exit_path = true;
    if (slot.automaton.fault()) result_.fault = slot.automaton.fault();
  }
  result_.all_yield_cycles_complete = true;
  for (std::size_t k = 0; k < config_.yielders.size; ++k)
    result_.all_yield_cycles_complete = result_.all_yield_cycles_complete && slots_[k].complete;
  result_.modes[config_.passer] = result_.all_yield_cycles_complete ? MotionMode::CRUISE : MotionMode::PASS;
  for (std::size_t robot = 0; robot < config_.count; ++robot) {
    if ((config_.protocol == PocketFleetProtocol::ROS_CASCADE && completed_[robot]) ||
        (goal_braking_[robot] && pocket_goal_satisfied(states[robot], config_.goals[robot], config_.nominal, config_.stop_tolerance))) {
      completed_[robot] = true; result_.modes[robot] = MotionMode::YIELD_HOLD;
    } else if (goal_braking_[robot]) result_.modes[robot] = MotionMode::YIELD_BRAKE;
    else if ((result_.modes[robot] == MotionMode::CRUISE || result_.modes[robot] == MotionMode::PASS) &&
             pocket_goal_brake_ready(states[robot], config_.goals[robot], config_.nominal, config_.stopping)) {
      goal_braking_[robot] = true; result_.modes[robot] = MotionMode::YIELD_BRAKE;
    }
  }
  result_.waiting = false;
  for (std::size_t k = 0; k < config_.yielders.size; ++k)
    if (!slots_[k].complete && slots_[k].automaton.mode() != MotionMode::YIELD_HOLD) result_.waiting = true;
  for (std::size_t robot = 0; robot < config_.count; ++robot) {
    const bool reverse = result_.modes[robot] == MotionMode::YIELD_REV_CRUISE;
    SlotState* slot = role_[robot] < 0 ? nullptr : &slots_[static_cast<std::size_t>(role_[robot])];
    const ReversePocketPath* path = slot && slot->has_path && (reverse || slot->exit_path) ? &slot->path : nullptr;
    if (slot && slot->exit_path && slot->path.progress(states[robot]) <= 0.015) {
      slot->exit_path = false; path = nullptr;
    }
    result_.requested_modes[robot] = result_.modes[robot];
    const double reverse_factor = config_.protocol == PocketFleetProtocol::ROS_CASCADE ? 0.8 : 1.0;
    const double speed = reverse ? reverse_factor * std::abs(config_.stopping.v_min) : (path ? config_.path_speed : config_.cruise_speed);
    auto reference = pocket_nominal_reference(states[robot], config_.goals[robot], speed, config_.nominal,
                                               config_.stopping, path, reverse, robot == config_.passer && result_.waiting);
    if (result_.modes[robot] == MotionMode::YIELD_BRAKE || result_.modes[robot] == MotionMode::YIELD_REV_STOP ||
        result_.modes[robot] == MotionMode::YIELD_HOLD) reference = {0, 0};
    if (config_.protocol == PocketFleetProtocol::ROS_CASCADE) {
      const bool reverse_mode = result_.modes[robot] == MotionMode::YIELD_REV_CRUISE ||
        result_.modes[robot] == MotionMode::YIELD_REV_STOP;
      const bool residual_hold = result_.modes[robot] == MotionMode::YIELD_HOLD &&
        (states[robot][3] != 0.0 || states[robot][4] != 0.0);
      const bool wrong_sign = reverse_mode ? states[robot][3] > 0.0 : states[robot][3] < 0.0;
      if (residual_hold || wrong_sign) {
        result_.modes[robot] = states[robot][3] < 0.0 ? MotionMode::YIELD_REV_STOP : MotionMode::YIELD_BRAKE;
        reference = {0, 0};
        result_.execution_guard_reason[robot] = residual_hold ? "hold_has_observed_velocity_residual" : "observed_velocity_has_wrong_mode_sign";
      }
    }
    result_.references[robot] = reference;
    const Vec2 net{config_.nominal.speed_gain * (reference[0] - states[robot][3]),
                   config_.nominal.omega_gain * (reference[1] - states[robot][4])};
    result_.nominal_raw[robot] = raw_control(states[robot], net, config_.drives[robot]);
    result_.yield_complete[robot] = slot && slot->complete; result_.exit_path[robot] = slot && slot->exit_path;
    result_.goal_complete[robot] = completed_[robot];
    result_.terminal_eligible[robot] = (robot == config_.passer && !result_.waiting && result_.all_yield_cycles_complete) ||
      (slot && slot->complete && !slot->exit_path);
  }
  result_.all_goals_complete = true;
  for (std::size_t k = 0; k < config_.count; ++k) result_.all_goals_complete = result_.all_goals_complete && completed_[k];
  return result_;
}

namespace {
using json = nlohmann::json;
StoppingParameters stopping_json(const json& v) {
  StoppingParameters p;
#define POCKET_READ(key) p.key = v.value(#key, p.key)
  POCKET_READ(dt); POCKET_READ(v_max); POCKET_READ(v_min); POCKET_READ(omega_max); POCKET_READ(omega_max_reverse);
  POCKET_READ(k_v); POCKET_READ(k_omega); POCKET_READ(a_stop); POCKET_READ(alpha_stop); POCKET_READ(gamma_v); POCKET_READ(gamma_omega);
#undef POCKET_READ
  return p;
}
PocketBudget budget_json(const json& v) {
  PocketBudget p;
#define POCKET_READ(key) p.key = v.value(#key, p.key)
  POCKET_READ(position_tolerance); POCKET_READ(heading_tolerance); POCKET_READ(position_trigger);
  POCKET_READ(heading_trigger); POCKET_READ(omega_trigger); POCKET_READ(dwell_time);
#undef POCKET_READ
  return p;
}
PocketNominalParameters nominal_json(const json& v) {
  PocketNominalParameters p;
#define POCKET_READ(key) p.key = v.value(#key, p.key)
  POCKET_READ(speed_gain); POCKET_READ(heading_gain); POCKET_READ(omega_gain);
  POCKET_READ(goal_position_tolerance); POCKET_READ(goal_heading_tolerance);
#undef POCKET_READ
  return p;
}
DriveParameters drive_json(const json& v) {
  DriveParameters p;
#define POCKET_READ(key) p.key = v.value(#key, p.key)
  POCKET_READ(b_v); POCKET_READ(b_omega); POCKET_READ(a_min); POCKET_READ(a_max); POCKET_READ(alpha_max);
  POCKET_READ(damping_v_bound); POCKET_READ(damping_omega_bound); POCKET_READ(damping_v_slope); POCKET_READ(damping_omega_slope);
  POCKET_READ(residual_v_bound); POCKET_READ(residual_omega_bound);
#undef POCKET_READ
  return p;
}
json finite_json(double value) {
  return std::isfinite(value) ? json(value) : json(value > 0 ? "inf" : "-inf");
}
json nullable(const char* value) { return value ? json(value) : json(nullptr); }
json automaton_json(const YieldAutomaton& automaton, const State& state) {
  json events = json::array();
  for (const auto& event : automaton.events())
    events.push_back({{"time", event.time}, {"previous", name(event.previous)}, {"current", name(event.current)},
                      {"reason", event.reason}});
  return {{"mode", name(automaton.mode())}, {"pose_errors", automaton.pose_errors(state)},
          {"entered_at", automaton.entered_at()}, {"last_release", finite_json(automaton.last_release())},
          {"last_update", finite_json(automaton.last_update())}, {"fault", nullable(automaton.fault())}, {"events", events}};
}
}  // namespace

std::string pocket_replay_json(const std::string& operation, const std::string& input_json) {
  const auto input = json::parse(input_json);
  if (operation == "pocket_budget") {
    const auto p = stopping_json(input.value("stopping", json::object()));
    const auto budget = budget_json(input.value("budget", json::object()));
    bool valid = true;
    try { budget.validate(p); } catch (const std::invalid_argument&) { valid = false; }
    return json({{"totals", budget.totals(p)}, {"valid", valid}}).dump();
  }
  if (operation == "yield_automaton") {
    auto automaton = std::make_unique<YieldAutomaton>(input.at("pocket_pose").get<Vec3>(),
      stopping_json(input.value("stopping", json::object())), budget_json(input.value("budget", json::object())),
      input.value("stop_tolerance", 0.0));
    json steps = json::array();
    for (const auto& step : input.at("steps")) {
      const auto state = step.at("state").get<State>();
      const auto g = step.value("guards", json::object());
      automaton->advance(state, step.at("time"), {g.value("yield_requested", false), g.value("pass_requested", false),
                         g.value("route_clear", true), g.value("peer_cleared", false)});
      steps.push_back(automaton_json(*automaton, state));
    }
    return json({{"steps", steps}}).dump();
  }
  if (operation == "pocket_path") {
    const ReversePocketPath path{input.at("start").get<Vec2>(), input.at("finish").get<Vec2>()};
    const auto state = input.at("state").get<State>();
    return json({{"pose", path.evaluate(input.at("progress"))}, {"state_progress", path.progress(state)},
      {"reverse_heading", path.tracking_heading(state, true)}, {"forward_heading", path.tracking_heading(state, false)},
      {"reverse_reference", pocket_nominal_reference(state, input.at("goal").get<Vec3>(), input.at("reverse_speed"),
        nominal_json(input.value("nominal", json::object())), stopping_json(input.value("stopping", json::object())), &path, true)},
      {"forward_reference", pocket_nominal_reference(state, input.at("goal").get<Vec3>(), input.at("forward_speed"),
        nominal_json(input.value("nominal", json::object())), stopping_json(input.value("stopping", json::object())), &path, false)}}).dump();
  }
  if (operation == "pocket_fleet") {
    const auto& c = input.at("config"); PocketFleetConfig config;
    config.count = c.at("count"); config.passer = c.at("passer");
    config.stopping = stopping_json(c.value("stopping", json::object())); config.budget = budget_json(c.value("budget", json::object()));
    config.nominal = nominal_json(c.value("nominal", json::object()));
    config.conflict_distance = c.value("conflict_distance", 4.0); config.cruise_speed = c.value("cruise_speed", 0.35);
    config.path_speed = c.value("path_speed", 0.15); config.stop_tolerance = c.value("stop_tolerance", 0.0);
    const auto protocol = c.value("protocol", std::string("benchmark"));
    if (protocol == "benchmark") config.protocol = PocketFleetProtocol::BENCHMARK;
    else if (protocol == "ros_cascade") config.protocol = PocketFleetProtocol::ROS_CASCADE;
    else throw std::invalid_argument("Unknown pocket fleet protocol");
    for (std::size_t k = 0; k < config.count; ++k) {
      config.goals[k] = c.at("goals")[k].get<Vec3>(); config.drives[k] = drive_json(c.value("drive", json::object()));
    }
    for (const auto& yielder : c.at("yielders")) config.yielders.push({yielder.at("robot"),
      yielder.at("pocket_pose").get<Vec3>(), yielder.at("clear_distance")});
    auto policy = std::make_unique<FleetPocketPolicy>(config); json steps = json::array();
    for (const auto& step : input.at("steps")) {
      std::array<State, kMaxRobots> states{}; PocketFleetGuards guards;
      for (std::size_t robot = 0; robot < config.count; ++robot) states[robot] = step.at("states")[robot].get<State>();
      const auto g = step.value("guards", json::object());
      for (std::size_t robot = 0; robot < config.count; ++robot) {
        if (g.contains("retreat_evaluated")) guards.retreat_evaluated[robot] = g["retreat_evaluated"][robot];
        if (g.contains("retreat_clear")) guards.retreat_clear[robot] = g["retreat_clear"][robot];
        if (g.contains("exit_evaluated")) guards.exit_evaluated[robot] = g["exit_evaluated"][robot];
        if (g.contains("exit_clear")) guards.exit_clear[robot] = g["exit_clear"][robot];
      }
      const auto& result = policy->advance(states, step.at("time"), guards);
      json r = {{"modes", json::array()}, {"requested_modes", json::array()}, {"references", json::array()}, {"nominal_raw", json::array()},
        {"yield_complete", json::array()}, {"exit_path", json::array()}, {"goal_complete", json::array()},
        {"terminal_eligible", json::array()}, {"guard_reason", json::array()}, {"execution_guard_reason", json::array()}, {"automata", json::array()},
        {"waiting", result.waiting}, {"all_yield_cycles_complete", result.all_yield_cycles_complete},
        {"all_goals_complete", result.all_goals_complete}, {"fault", nullable(result.fault)}};
      for (std::size_t robot = 0; robot < config.count; ++robot) {
        r["modes"].push_back(name(result.modes[robot])); r["requested_modes"].push_back(name(result.requested_modes[robot]));
        r["references"].push_back(result.references[robot]);
        r["nominal_raw"].push_back(result.nominal_raw[robot]); r["yield_complete"].push_back(result.yield_complete[robot]);
        r["exit_path"].push_back(result.exit_path[robot]); r["goal_complete"].push_back(result.goal_complete[robot]);
        r["terminal_eligible"].push_back(result.terminal_eligible[robot]); r["guard_reason"].push_back(nullable(result.guard_reason[robot]));
        r["execution_guard_reason"].push_back(nullable(result.execution_guard_reason[robot]));
      }
      for (const auto& spec : config.yielders) r["automata"].push_back(automaton_json(policy->automaton(spec.robot), states[spec.robot]));
      steps.push_back(r);
    }
    return json({{"steps", steps}}).dump();
  }
  throw std::invalid_argument("Unsupported pocket migration operation");
}

}  // namespace amr_control_core
