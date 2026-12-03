#pragma once

#include "amr_control_core/geometry.hpp"

namespace amr_control_core {

// The position and angular budgets are the original Lemma 3 quantities.
// Geometry certification and route availability are supplied by the caller.
struct PocketBudget {
  double position_tolerance = 0.05;
  double heading_tolerance = 5.0 * kPi / 180.0;
  double position_trigger = 0.02;
  double heading_trigger = 2.5 * kPi / 180.0;
  double omega_trigger = 0.15;
  double dwell_time = 0.5;
  Vec2 totals(const StoppingParameters&) const;
  void validate(const StoppingParameters&) const;
};

struct YieldGuards {
  bool yield_requested = false;
  bool pass_requested = false;
  bool route_clear = true;
  bool peer_cleared = false;
};

struct PocketTransition {
  double time = 0.0;
  MotionMode previous = MotionMode::CRUISE;
  MotionMode current = MotionMode::CRUISE;
  const char* reason = nullptr;
};

constexpr std::size_t kMaxPocketTransitions = 1024;

// Native translation of python_sim.core.sqrt_stopping_automaton.YieldAutomaton.
// The zero default retains the exact two-channel finite-step stopping guard.
class YieldAutomaton {
public:
  YieldAutomaton() = default;
  YieldAutomaton(const Vec3& pocket_pose, const StoppingParameters& parameters = {},
                 const PocketBudget& budget = {}, double stop_tolerance = 0.0);
  void configure(const Vec3&, const StoppingParameters&, const PocketBudget&,
                 double stop_tolerance = 0.0);
  void reset() noexcept;
  Vec2 pose_errors(const State&) const;
  MotionMode advance(const State&, double time, const YieldGuards& guards = {});
  MotionMode mode() const noexcept { return mode_; }
  const Vec3& pocket_pose() const noexcept { return pocket_pose_; }
  double entered_at() const noexcept { return entered_at_; }
  double last_release() const noexcept { return last_release_; }
  double last_update() const noexcept { return last_update_; }
  double stop_tolerance() const noexcept { return stop_tolerance_; }
  const char* fault() const noexcept { return fault_; }
  const FixedBuffer<PocketTransition, kMaxPocketTransitions>& events() const noexcept { return events_; }
private:
  void transition(MotionMode, double time, const char* reason);
  Vec3 pocket_pose_{};
  StoppingParameters parameters_{};
  PocketBudget budget_{};
  MotionMode mode_ = MotionMode::CRUISE;
  double stop_tolerance_ = 0.0, entered_at_ = 0.0;
  double last_release_ = -std::numeric_limits<double>::infinity();
  double last_update_ = -std::numeric_limits<double>::infinity();
  const char* fault_ = nullptr;
  bool configured_ = false;
  FixedBuffer<PocketTransition, kMaxPocketTransitions> events_{};
};

struct ReversePocketPath {
  Vec2 start{}, finish{};
  void validate() const;
  Vec3 evaluate(double progress) const;
  double progress(const State&) const;
  double tracking_heading(const State&, bool reverse, double lookahead = 0.22) const;
};

struct PocketNominalParameters {
  double speed_gain = 3.0;
  double heading_gain = 2.5;
  double omega_gain = 10.0;
  double goal_position_tolerance = 0.08;
  double goal_heading_tolerance = 5.0 * kPi / 180.0;
};

Vec2 pocket_nominal_reference(const State&, const Vec3& goal, double cruise_speed,
                             const PocketNominalParameters&, const StoppingParameters&,
                             const ReversePocketPath* path = nullptr,
                             bool reverse = false, bool waiting = false);
bool pocket_goal_brake_ready(const State&, const Vec3&, const PocketNominalParameters&,
                             const StoppingParameters&);
bool pocket_goal_satisfied(const State&, const Vec3&, const PocketNominalParameters&,
                          double stop_tolerance = 0.0);

struct PocketSlot {
  std::size_t robot = 0;
  Vec3 pocket_pose{};
  double clear_distance = 1.1;
};

// The frozen software benchmark and the existing ROS cascade deliberately
// have different guidance protocols. This choice does not qualify exact HOLD.
enum class PocketFleetProtocol { BENCHMARK, ROS_CASCADE };

struct PocketFleetConfig {
  std::size_t count = 2, passer = 1;
  FixedBuffer<PocketSlot, kMaxRobots> yielders{};
  std::array<Vec3, kMaxRobots> goals{};
  std::array<DriveParameters, kMaxRobots> drives{};
  StoppingParameters stopping{};
  PocketBudget budget{};
  PocketNominalParameters nominal{};
  double conflict_distance = 4.0;
  double cruise_speed = 0.35, path_speed = 0.15;
  double stop_tolerance = 0.0;
  PocketFleetProtocol protocol = PocketFleetProtocol::BENCHMARK;
};

// Each route certificate must be tied to this state/path by the geometry owner.
// Missing or rejected certificates keep the blocked robot stopped.
struct PocketFleetGuards {
  std::array<bool, kMaxRobots> retreat_evaluated{}, retreat_clear{};
  std::array<bool, kMaxRobots> exit_evaluated{}, exit_clear{};
};

struct PocketFleetResult {
  std::size_t count = 0;
  std::array<MotionMode, kMaxRobots> modes{}, requested_modes{};
  std::array<Vec2, kMaxRobots> references{}, nominal_raw{};
  std::array<bool, kMaxRobots> yield_complete{}, exit_path{}, goal_complete{}, terminal_eligible{};
  std::array<const char*, kMaxRobots> guard_reason{}, execution_guard_reason{};
  bool waiting = false, all_yield_cycles_complete = false, all_goals_complete = false;
  const char* fault = nullptr;
};

// Explicit original pocket.py group rules: shared front conflict, retreat
// availability, front-first release and certified exit paths. There is no
// synthesized route-clear signal or task geometry/time-limit adjustment.
class FleetPocketPolicy {
public:
  FleetPocketPolicy() = default;
  explicit FleetPocketPolicy(const PocketFleetConfig&);
  void configure(const PocketFleetConfig&);
  void reset() noexcept;
  const PocketFleetResult& advance(const std::array<State, kMaxRobots>&,
                                  double time, const PocketFleetGuards&);
  const YieldAutomaton& automaton(std::size_t robot) const;
  ReversePocketPath retreat_request(std::size_t robot, const State&) const;
  const ReversePocketPath* active_path(std::size_t robot) const noexcept;
  const PocketFleetConfig& config() const noexcept { return config_; }
private:
  struct SlotState {
    YieldAutomaton automaton{};
    ReversePocketPath path{};
    bool has_path = false, complete = false, exit_path = false;
  };
  PocketFleetConfig config_{};
  std::array<SlotState, kMaxRobots> slots_{};
  std::array<int, kMaxRobots> role_{};
  std::array<bool, kMaxRobots> goal_braking_{}, completed_{};
  PocketFleetResult result_{};
  bool configured_ = false;
  double last_update_ = -std::numeric_limits<double>::infinity();
};

// JSON is only used by the offline migration replay, outside the control beat.
std::string pocket_replay_json(const std::string& operation, const std::string& input_json);

}  // namespace amr_control_core
