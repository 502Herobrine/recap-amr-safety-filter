#pragma once

#include "amr_control_core/controller.hpp"
#include "amr_control_core/pocket_policy.hpp"

namespace amr_control_core {

constexpr std::size_t kMaxTaskWaypoints = 64;
constexpr std::size_t kPocketCertificateSamples = 501;

struct NativePocketPoseCertificate {
  bool certified = false;
  double wall_clearance_lower_bound_m = -std::numeric_limits<double>::infinity();
  double pass_envelope_clearance_lower_bound_m = -std::numeric_limits<double>::infinity();
  double pass_envelope_top_m = 0.0;
};

struct NativeRouteCertificate {
  bool evaluated = false, clear = false;
  std::size_t robot = 0, samples = kPocketCertificateSamples;
  Vec2 start{}, finish{};
  double source_time_s = 0.0;
  double clearance_lower_bound_m = -std::numeric_limits<double>::infinity();
  double minimum_wall_clearance_m = std::numeric_limits<double>::infinity();
  double minimum_peer_clearance_m = std::numeric_limits<double>::infinity();
  double position_tube_m = 0.015, heading_tube_rad = 2.0 * kPi / 180.0;
  double sampling_remainder_m = 0.0;
};

// Original paths.py certificates: all physical walls/shoulders, all peers,
// 501 points, the original tracking tubes and global quintic remainder.
NativePocketPoseCertificate certify_native_pocket_pose(
  const ControllerConfig&, std::size_t robot, const Vec3&, const PocketBudget&,
  double pass_envelope_top);
NativeRouteCertificate certify_native_pocket_route(
  const ControllerConfig&, std::size_t robot, const ReversePocketPath&,
  const std::array<State, kMaxRobots>&, double source_time_s);

struct NativeTaskResult {
  std::size_t count = 0;
  std::array<MotionMode, kMaxRobots> modes{}, requested_modes{};
  std::array<Vec2, kMaxRobots> references{}, nominal_raw{};
  std::array<Vec3, kMaxRobots> targets{};
  std::array<std::size_t, kMaxRobots> route_indices{};
  std::array<bool, kMaxRobots> terminal_eligible{}, goal_complete{}, yield_complete{}, exit_path{};
  std::array<const char*, kMaxRobots> guard_reason{}, execution_guard_reason{};
  std::array<NativeRouteCertificate, kMaxRobots> retreat_certificates{}, exit_certificates{};
  std::array<NativePocketPoseCertificate, kMaxRobots> pocket_pose_certificates{};
  std::array<std::array<double, kMaxRobots>, kMaxRobots> pair_priorities{};
  bool pair_priorities_provided = false;
  bool mission_complete = false, pocket_extension = false, waiting = false;
  bool circulation_requested = false, circulation_passable = false;
  std::array<Vec2, kMaxRobots> tangential_excitation{};
  const char* fault = nullptr;
};

// Every supported task is parsed/preallocated during construction. A task
// outside this physical implementation is retained as an unsupported task;
// advance rejects it explicitly, while pure offline controller replay remains
// able to construct warehouse/rigid-map controllers.
class NativeTaskPolicy {
public:
  explicit NativeTaskPolicy(const ControllerConfig&);
  ~NativeTaskPolicy();
  NativeTaskPolicy(const NativeTaskPolicy&) = delete;
  NativeTaskPolicy& operator=(const NativeTaskPolicy&) = delete;
  const NativeTaskResult& advance(const std::array<State, kMaxRobots>&, double source_time_s);
  const NativeTaskResult& last_result() const noexcept;
  void reset() noexcept;
  bool supported() const noexcept;
  const char* unsupported_reason() const noexcept;
  bool straight_lane_axis(std::size_t first, std::size_t second, Vec2& across) const;
private:
  struct Workspace;
  std::unique_ptr<Workspace> workspace_;
};

// Offline migration serialization only; the production control beat never
// parses or assembles JSON.
std::string native_task_replay_json(const std::string& operation, const std::string& input_json);

}  // namespace amr_control_core
