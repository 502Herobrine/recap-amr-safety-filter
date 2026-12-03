#include "amr_control_core/terminal_policy.hpp"

namespace amr_control_core {
namespace {
constexpr std::size_t kMaximumRecoveryWindow = 4096;
double wrap(double angle) noexcept { return std::remainder(angle, 2.0 * kPi); }
}
void RecoveryParameters::validate() const {
  for (double value : {window_s, position_span_m, heading_span_rad, terminal_radius_m,
      behind_m, release_m, stop_margin_m, max_reverse_s, interior_h_m})
    if (!std::isfinite(value) || value <= 0.0) throw std::invalid_argument("Terminal recovery parameters must be positive and finite");
  if (release_m >= behind_m) throw std::invalid_argument("Terminal release must be below entry distance");
  if (finite_inward_stop_target && !(enabled && feasible_braking))
    throw std::invalid_argument("Finite inward targets require enabled legal terminal stop recovery");
  if (reference_stop_release && !(enabled && reverse_mode && feasible_braking))
    throw std::invalid_argument("Reference stop release requires enabled reverse and legal stop recovery");
}
const char* terminal_phase_name(TerminalPhase value) noexcept {
  switch (value) {
    case TerminalPhase::Idle: return "idle"; case TerminalPhase::Share: return "share";
    case TerminalPhase::Brake: return "brake"; case TerminalPhase::Reverse: return "reverse";
    case TerminalPhase::Stop: return "stop"; case TerminalPhase::Align: return "align";
  }
  return "invalid";
}
TerminalPhase terminal_phase(const std::string& value) {
  for (auto phase : {TerminalPhase::Idle, TerminalPhase::Share, TerminalPhase::Brake,
      TerminalPhase::Reverse, TerminalPhase::Stop, TerminalPhase::Align})
    if (value == terminal_phase_name(phase)) return phase;
  throw std::invalid_argument("Unknown original terminal recovery phase");
}
const char* reference_stop_episode_name(ReferenceStopEpisode value) noexcept {
  switch (value) {
    case ReferenceStopEpisode::None: return "none";
    case ReferenceStopEpisode::Stopping: return "stopping";
    case ReferenceStopEpisode::Stopped: return "stopped";
    case ReferenceStopEpisode::Invalidated: return "invalidated";
  }
  return "invalid";
}
struct TerminalRecoveryPolicy::Workspace {
  RecoveryParameters parameters;
  PocketNominalParameters nominal;
  StoppingParameters stopping;
  std::size_t count, window;
  double dt;
  TerminalRecoveryState state{};
  std::array<std::array<Vec3, kMaximumRecoveryWindow>, kMaxRobots> history{};
  std::array<std::size_t, kMaxRobots> size{}, next{};
  Workspace(const RecoveryParameters& p, std::size_t c, double d,
            const PocketNominalParameters& n, const StoppingParameters& s)
    : parameters(p), nominal(n), stopping(s), count(c),
      window(static_cast<std::size_t>(std::ceil(p.window_s / d)) + 1), dt(d) {
    p.validate();
    if (c == 0 || c > kMaxRobots || !std::isfinite(d) || d <= 0.0 || window > kMaximumRecoveryWindow)
      throw std::invalid_argument("Terminal recovery history exceeds its initialized capacity");
    state.reference_stop_epoch.fill(-1);
  }
  void clear(std::size_t i) noexcept { size[i] = next[i] = 0; }
};
TerminalRecoveryPolicy::TerminalRecoveryPolicy(const RecoveryParameters& p, std::size_t c,
    double dt, const PocketNominalParameters& n, const StoppingParameters& s)
  : workspace_(std::make_unique<Workspace>(p, c, dt, n, s)) {}
TerminalRecoveryPolicy::~TerminalRecoveryPolicy() = default;
const RecoveryParameters& TerminalRecoveryPolicy::parameters() const noexcept { return workspace_->parameters; }
const TerminalRecoveryState& TerminalRecoveryPolicy::state() const noexcept { return workspace_->state; }
bool TerminalRecoveryPolicy::restore(const TerminalRecoveryState& state) {
  auto& w = *workspace_;
  for (std::size_t i = 0; i < w.count; ++i)
    if (!std::isfinite(state.since[i]) || !finite(state.origins[i]) ||
        std::string(terminal_phase_name(state.phases[i])) == "invalid") return false;
  w.state = state; w.size.fill(0); w.next.fill(0); return true;
}
void TerminalRecoveryPolicy::reset() noexcept {
  auto& w = *workspace_;
  w.state = TerminalRecoveryState{};
  w.state.reference_stop_epoch.fill(-1);
  w.size.fill(0); w.next.fill(0);
}
TerminalReference TerminalRecoveryPolicy::reference(std::size_t i, const State& state,
    const Vec3& goal, MotionMode mode, bool eligible, double time_s) {
  auto& w = *workspace_; const auto& p = w.parameters;
  if (i >= w.count || !finite(state) || !finite(goal) || !std::isfinite(time_s))
    throw std::invalid_argument("Invalid terminal recovery observation");
  TerminalReference result; result.mode = mode;
  if (!p.enabled) return result;
  auto& phase = w.state.phases[i]; const bool stopped =
    std::abs(state[3]) <= w.stopping.speed_tube_v && std::abs(state[4]) <= w.stopping.speed_tube_w;
  const Vec2 delta{goal[0] - state[0], goal[1] - state[1]};
  const double distance = std::hypot(delta[0], delta[1]);
  const double along = delta[0] * std::cos(state[2]) + delta[1] * std::sin(state[2]);
  if (pocket_goal_satisfied(state, goal, w.nominal)) {
    w.clear(i); phase = TerminalPhase::Idle; return result;
  }
  if (!eligible) {
    w.clear(i);
    if (phase != TerminalPhase::Idle) phase = state[3] < 0.0 ? TerminalPhase::Stop : TerminalPhase::Brake;
    else return result;
  }
  if (phase == TerminalPhase::Idle) {
    w.history[i][w.next[i]] = {state[0], state[1], state[2]};
    w.next[i] = (w.next[i] + 1) % w.window; w.size[i] = std::min(w.size[i] + 1, w.window);
    if (w.size[i] < w.window) return result;
    const auto& first = w.history[i][w.next[i]];
    Vec3 low{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    Vec3 high{-low[0], -low[1], -low[2]};
    for (std::size_t k = 0; k < w.window; ++k) {
      const auto& q = w.history[i][k]; const Vec3 v{q[0], q[1], wrap(q[2] - first[2])};
      for (std::size_t axis = 0; axis < 3; ++axis) { low[axis] = std::min(low[axis], v[axis]); high[axis] = std::max(high[axis], v[axis]); }
    }
    if (!(std::hypot(high[0] - low[0], high[1] - low[1]) <= p.position_span_m &&
        high[2] - low[2] <= p.heading_span_rad && distance <= p.terminal_radius_m && along < -p.behind_m)) return result;
    phase = p.reverse_mode ? TerminalPhase::Brake : TerminalPhase::Share;
    w.state.since[i] = time_s; w.state.origins[i] = {state[0], state[1]};
    result.entered = true; w.clear(i);
  }
  if (phase == TerminalPhase::Share) {
    if (!eligible || distance > p.terminal_radius_m) { phase = TerminalPhase::Idle; w.clear(i); }
    return result;
  }
  auto stopped_reference = [&](MotionMode requested) {
    result.mode = requested; result.reference = {}; result.override_reference = true;
  };
  if (phase == TerminalPhase::Brake) {
    if (!stopped) { stopped_reference(state[3] < 0.0 ? MotionMode::YIELD_REV_STOP : MotionMode::YIELD_BRAKE); return result; }
    if (!eligible) { phase = TerminalPhase::Idle; return result; }
    phase = TerminalPhase::Reverse; w.state.since[i] = time_s;
  }
  if (phase == TerminalPhase::Reverse) {
    const double budget = stopping_distance_sampled(state[3], w.stopping.a_stop, w.stopping.gamma_v, w.dt);
    if (pocket_goal_brake_ready(state, goal, w.nominal, w.stopping) ||
        distance <= std::max(0.03, budget + p.stop_margin_m) || along >= -p.release_m ||
        time_s - w.state.since[i] >= p.max_reverse_s ||
        std::hypot(state[0] - w.state.origins[i][0], state[1] - w.state.origins[i][1]) >= p.terminal_radius_m)
      phase = TerminalPhase::Stop;
    else {
      const double error = wrap(std::atan2(-delta[1], -delta[0]) - state[2]);
      result.mode = MotionMode::YIELD_REV_CRUISE; result.override_reference = true;
      result.reference = {std::max(w.stopping.v_min, -1.5 * distance) * std::max(0.0, std::cos(error)),
        std::clamp(w.nominal.heading_gain * error, -w.stopping.omega_max_reverse, w.stopping.omega_max_reverse)};
      return result;
    }
  }
  if (phase == TerminalPhase::Stop) {
    if (!stopped) { stopped_reference(MotionMode::YIELD_REV_STOP); return result; }
    phase = TerminalPhase::Align;
  }
  if (!eligible || distance > w.nominal.goal_position_tolerance) { phase = TerminalPhase::Idle; w.clear(i); return result; }
  if (pocket_goal_brake_ready(state, goal, w.nominal, w.stopping)) { stopped_reference(MotionMode::YIELD_BRAKE); return result; }
  const double error = wrap(goal[2] - state[2]);
  result.mode = MotionMode::CRUISE; result.override_reference = true;
  result.reference = {0.0, std::clamp(w.nominal.heading_gain * error, -w.stopping.omega_max, w.stopping.omega_max)};
  return result;
}
void TerminalRecoveryPolicy::accept_reference_stop(std::size_t i, std::int64_t epoch, bool stopped) {
  auto& state = workspace_->state;
  state.phases.at(i) = TerminalPhase::Stop; state.reference_stop_epoch.at(i) = epoch;
  state.reference_stop_status.at(i) = stopped ? ReferenceStopEpisode::Stopped : ReferenceStopEpisode::Stopping;
}
void TerminalRecoveryPolicy::finish_episode(std::size_t i, bool stopped, MotionMode mode) {
  auto& status = workspace_->state.reference_stop_status.at(i);
  if (status == ReferenceStopEpisode::Stopping && stopped) status = ReferenceStopEpisode::Stopped;
  if (status == ReferenceStopEpisode::Stopping && mode != MotionMode::YIELD_BRAKE && mode != MotionMode::YIELD_REV_STOP)
    status = ReferenceStopEpisode::Invalidated;
}
}  // namespace amr_control_core
