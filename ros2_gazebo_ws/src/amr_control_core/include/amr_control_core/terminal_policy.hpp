#pragma once

#include "amr_control_core/pocket_policy.hpp"

#include <memory>

namespace amr_control_core {

struct RecoveryParameters {
  bool enabled = false, reverse_mode = true, interior_drift_share = true;
  bool feasible_braking = false, finite_inward_stop_target = false;
  bool reference_stop_release = false;
  double window_s = 2.0, position_span_m = 0.005, heading_span_rad = 0.02;
  double terminal_radius_m = 0.8, behind_m = 0.02, release_m = 0.01;
  double stop_margin_m = 0.01, max_reverse_s = 20.0, interior_h_m = 0.05;
  void validate() const;
};

enum class TerminalPhase { Idle, Share, Brake, Reverse, Stop, Align };
const char* terminal_phase_name(TerminalPhase) noexcept;
TerminalPhase terminal_phase(const std::string&);
enum class ReferenceStopEpisode { None, Stopping, Stopped, Invalidated };
const char* reference_stop_episode_name(ReferenceStopEpisode) noexcept;

struct TerminalRecoveryState {
  std::array<TerminalPhase, kMaxRobots> phases{};
  std::array<double, kMaxRobots> since{};
  std::array<Vec2, kMaxRobots> origins{};
  std::array<std::int64_t, kMaxRobots> reference_stop_epoch{{-1, -1, -1, -1}};
  std::array<ReferenceStopEpisode, kMaxRobots> reference_stop_status{};
};

struct TerminalRobotAudit {
  TerminalPhase phase = TerminalPhase::Idle;
  bool entered = false, stop_mode_changed = false, stop_mode_rejected = false;
  MotionMode requested_mode = MotionMode::CRUISE;
  bool finite_attempted = false, finite_accepted = false;
  const char* finite_reason = "";
  double finite_lambda = std::numeric_limits<double>::quiet_NaN();
  bool reference_attempted = false, reference_geometry_qualified = false, reference_accepted = false;
  const char* reference_reason = "not_in_eligible_reverse";
  double reference_budget = std::numeric_limits<double>::quiet_NaN();
  double angular_budget = std::numeric_limits<double>::quiet_NaN();
  double position_envelope = std::numeric_limits<double>::quiet_NaN();
  double static_margin = std::numeric_limits<double>::quiet_NaN();
  std::size_t static_entities_checked = 0;
  bool reference_precheck_nonempty = false, budget_invalidated = false;
  std::int64_t reference_stop_epoch = -1;
  ReferenceStopEpisode reference_stop_status = ReferenceStopEpisode::None;
};
struct TerminalAudit {
  bool applied = false;
  std::array<TerminalRobotAudit, kMaxRobots> robots{};
  std::size_t stop_prechecks = 0, reference_prechecks = 0, shared_pairs = 0;
  bool reference_periods = false, reference_endpoints = false, reference_coverage = false;
  double stop_precheck_s = 0.0, reference_precheck_s = 0.0;
};

struct TerminalReference {
  MotionMode mode = MotionMode::CRUISE;
  Vec2 reference{};
  bool override_reference = false, entered = false;
};

// The phase/history part of the original optional terminal guide. Domain
// acceptance and phase commitment for proposals remain with Controller.
class TerminalRecoveryPolicy {
public:
  TerminalRecoveryPolicy(const RecoveryParameters&, std::size_t count, double dt,
                         const PocketNominalParameters&, const StoppingParameters&);
  ~TerminalRecoveryPolicy();
  TerminalRecoveryPolicy(const TerminalRecoveryPolicy&) = delete;
  TerminalRecoveryPolicy& operator=(const TerminalRecoveryPolicy&) = delete;
  TerminalReference reference(std::size_t, const State&, const Vec3&, MotionMode,
                              bool eligible, double time_s);
  const RecoveryParameters& parameters() const noexcept;
  const TerminalRecoveryState& state() const noexcept;
  bool restore(const TerminalRecoveryState&);
  void reset() noexcept;
  void accept_reference_stop(std::size_t, std::int64_t epoch, bool stopped);
  void finish_episode(std::size_t, bool stopped, MotionMode effective_mode);
private:
  struct Workspace;
  std::unique_ptr<Workspace> workspace_;
};

}  // namespace amr_control_core
