#pragma once

#include "amr_control_core/responsibility.hpp"
#include "amr_control_core/sampling.hpp"
#include "amr_control_core/terminal_policy.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace amr_control_core {

constexpr std::size_t kMaxPairs = kMaxRobots * (kMaxRobots - 1) / 2;
constexpr std::size_t kMaxStaticEntities = 128;
enum class Method { Full, PolyCBF, ShapeAwareDMPC };
struct StaticRectangle { State state{}; Rectangle shape{}; std::string label; };
struct FiniteFace {
  Wall wall{};
  int along = 0, across = 1;
  double centre = 0.0, half = 0.0, face = 0.0, side = 1.0;
  std::array<Vec2, 2> basis{{{1.0, 0.0}, {0.0, 1.0}}};
  Vec2 origin{};
};
struct NativeTiming {
  double guidance_s = 0.0, geometry_s = 0.0, constraints_s = 0.0;
  double responsibility_s = 0.0, qp_s = 0.0, qualification_s = 0.0;
  double ocp_s = 0.0, replan_round_s = 0.0;
  bool replanned = false;
};
struct ControllerConfig {
  Method method = Method::Full;
  std::string method_name = "full_rollback_local";
  std::size_t count = 2;
  std::array<Rectangle, kMaxRobots> shapes{};
  std::array<DriveParameters, kMaxRobots> drives{};
  GeometryParameters geometry{};
  BrakingParameters braking{};
  ParallelParameters parallel{};
  StoppingParameters stopping{};
  WallSamplingParameters wall_sampling{};
  QPParameters qp{};
  RobustnessBounds robustness{};
  FixedBuffer<Wall, kMaxStaticEntities> walls{};
  FixedBuffer<StaticRectangle, kMaxStaticEntities> obstacles{};
  FixedBuffer<FiniteFace, 4 * kMaxStaticEntities> finite_faces{};
  std::array<Vec3, kMaxRobots> goals{};
  double speed_gain = 3.0, omega_gain = 10.0;
  double pair_sampling_reserve = 0.0005;
  double required_clearance = 0.02;
  double neighbor_radius = std::numeric_limits<double>::infinity();
  double branch_activation_distance = 1.0;
  double static_distance_range = 2.5;
  double max_observation_age_s = 0.1;
  double execution_net_error_v = 0.0, execution_net_error_w = 0.0;
  double angular_slew_limit_radps2 = 0.0;  // maximum NET request change per control hold
  double linear_slew_limit_mps2 = 0.0;
  bool acceleration_slew_enabled() const noexcept {
    return angular_slew_limit_radps2 > 0 || linear_slew_limit_mps2 > 0;
  }
  double source_position_error_m = 0.0, source_yaw_error_rad = 0.0;
  double source_speed_error = 0.0, source_yaw_rate_error = 0.0;
  std::int64_t dispatch_delay_ns = 0;
  std::int64_t execution_delay_ns = 0;
  bool sampled_separation = true, pair_braking_continuation = true;
  bool sampled_wall_braking = false;
  bool static_capability_domain = true, enforce_parallel = true;
  bool capability_projection = true;
  bool keep_separation_branch = true, prefer_sat = true;  // prefer_sat applies only to static obstacle branches.
  bool corner_wall_cbf = true;
  bool static_frozen_axis_recovery = true, pair_frozen_axis_recovery = true;
  bool nonrotating_braking_candidates = true, four_vertex_wall_braking = true;
  bool preserve_straight_lane_separation = false;
  bool slew_aware_capture = false;
  bool finite_soft_target = true;
  // This exact plant factor is deliberately unavailable to a noisy ROS observation.
  bool exact_hold_responsibility = false;
  double poly_k1 = 2.0;
  std::string canonical_config;
  std::uint64_t configuration_version = 0;
};
ControllerConfig load_config(const std::string& path);
ControllerConfig config_from_json(const std::string& bytes);
void validate_sampled_wall_contract(const ControllerConfig&);
State predict_held_net_state(const State&, const Vec2& net_control, double dt);

struct FleetInput {
  std::array<State, kMaxRobots> states{};
  std::array<MotionMode, kMaxRobots> modes{};
  std::array<Vec2, kMaxRobots> references{};
  std::array<Vec2, kMaxRobots> nominal_controls{};
  std::size_t count = 2;
  double priority = 0.5;
  std::array<std::array<double, kMaxRobots>, kMaxRobots> pair_priorities{};
  std::int64_t epoch_ns = 0;
  std::int64_t sequence = 0;
  bool mission_complete = false, nominal_provided = false, references_provided = true;
  bool pair_priorities_provided = false;
  bool native_task_guidance = false, terminal_recovery = false;
  std::array<double, kMaxRobots> previous_applied_alpha{};
  std::array<double, kMaxRobots> previous_applied_acceleration{};
  std::array<std::int64_t, kMaxRobots> previous_applied_epoch_ns{};
  std::array<bool, kMaxRobots> previous_applied_provided{};
  // Only the offline replay's explicitly validated deterministic plant owner
  // may set this. A ROS message has no corresponding authority field.
  bool deterministic_f1_plant_offline = false;
  std::array<bool, kMaxRobots> terminal_eligible{};
};
constexpr std::size_t kPlannerResidualCategories = 11;
struct RobotResult {
  Vec2 raw_control{}, net_control{}, nominal_raw{}, brake_raw{};
  InputBox input_box{}, net_box{};
  RowBuffer rows{};
  QPResult solution{};
  int tier = 2;
  double maximum_slack = 0.0, minimum_residual = 0.0;
  bool algebraic_feasible = false, execution_qualified = false;
  bool common_feasible = false, static_support_nonempty = false, coverage_complete = false;
  double wall_h = std::numeric_limits<double>::infinity();
  double wall_psi = std::numeric_limits<double>::infinity();
  double wall_drift = std::numeric_limits<double>::infinity();
  std::size_t parallel_count = 0;
  double pair_h = std::numeric_limits<double>::infinity();
  double wall_cycle_lower_bound = std::numeric_limits<double>::infinity();
  double wall_start_budget = std::numeric_limits<double>::infinity();
  bool wall_endpoint_required = false, wall_endpoint_certified = false;
  bool angular_slew_active = false;
  bool slew_capture_active = false;
  Vec2 capture_floor_radius{}, capture_source_radius{}, capture_target_radius{};
  double angular_slew_anchor = 0.0, angular_slew_limit_radps2 = 0.0;
  bool linear_slew_active = false;
  double linear_slew_anchor = 0.0, linear_slew_limit_mps2 = 0.0;
  double wall_endpoint_h = std::numeric_limits<double>::infinity();
  double wall_endpoint_d = std::numeric_limits<double>::infinity();
  double wall_endpoint_psi = std::numeric_limits<double>::infinity();
  std::string qualification_reason;
  MotionMode task_requested_mode = MotionMode::CRUISE;
  std::string task_guard_reason, task_execution_guard_reason;
  bool task_goal_complete = false, task_yield_complete = false, task_exit_path = false;
  bool retreat_evaluated = false, retreat_clear = false, exit_evaluated = false, exit_clear = false;
  bool pocket_pose_certified = false;
  double retreat_clearance_lower = -std::numeric_limits<double>::infinity();
  double exit_clearance_lower = -std::numeric_limits<double>::infinity();
  double pocket_wall_clearance_lower = -std::numeric_limits<double>::infinity();
  double pocket_pass_clearance_lower = -std::numeric_limits<double>::infinity();
  std::size_t route_index = 0;
  double ocp_seconds = 0.0;
  std::string planner_status;
  std::array<double, kPlannerResidualCategories> planner_attempted{}, planner_applied{}, planner_tolerances{};
  double planner_maximum_violation = 0.0;
  bool planner_accepted = false;
};
struct CycleRowProof {
  std::size_t row_index = 0;
  std::array<int, 2> corners{};
  bool redundant = false, support_available = false;
  Vec2 minimum_support{}, maximum_support{};
  double offset = 0.0, guard = 0.0;
};
struct PairResult {
  std::size_t first = 0, second = 1;
  HOCBFEvaluation representative{};
  AllocationBuffer allocations{};
  EvaluationBuffer evaluations{};
  FrozenAxisCycleRows period{};
  PairEndpointCertificate endpoint{};
  bool admitted = false, history_axis = false;
  double endpoint_h = -std::numeric_limits<double>::infinity();
  double endpoint_d = -std::numeric_limits<double>::infinity();
  double endpoint_psi = -std::numeric_limits<double>::infinity();
  double minimum_residual = -std::numeric_limits<double>::infinity();
  std::string selected_branch;
  std::size_t order_attempts = 0, witness_attempts = 0;
  std::array<std::size_t, 2> original_prefix_counts{}, period_prefix_counts{};
  std::size_t ordinary_count = 0;
  FixedBuffer<CycleRowProof, 16> row_proofs{};
  FixedBuffer<std::size_t, kMaxGroupRows> allocation_order{};
  bool complete_group = false, shared_witness_available = false;
  WitnessResult::Status witness_status = WitnessResult::Status::NotAttempted;
  Gain shared_raw_witness{};
  double witness_minimum_residual = -std::numeric_limits<double>::infinity();
  std::size_t witness_affine_rows = 0, witness_zero_drift_rows = 0;
};
struct HistoryEntry {
  std::size_t first = 0, second = 0;
  Vec2 axis{};
};
struct StepResult {
  std::array<RobotResult, kMaxRobots> robots{};
  FixedBuffer<PairResult, kMaxPairs> pairs{};
  std::size_t count = 2;
  std::int64_t epoch_ns = 0, sequence = 0;
  std::int64_t history_input_epoch = -1, history_pending_epoch = -1, history_output_epoch = -1;
  bool qualified = false, history_pending = false;
  bool history_context_accepted = true;
  std::string history_status = "initial";
  std::array<MotionMode, kMaxRobots> effective_modes{};
  std::array<Vec2, kMaxRobots> effective_references{}, effective_nominal_raw{};
  std::array<std::array<double, kMaxRobots>, kMaxRobots> effective_priorities{};
  std::array<bool, kMaxRobots> exact_hold_qualified{};
  std::array<State, kMaxRobots> source_states{};
  std::uint64_t configuration_version = 0;
  FixedBuffer<HistoryEntry, kMaxPairs> history_input_entries{}, history_pending_entries{};
  bool mission_complete = false;
  std::string task_fault;
  TerminalAudit terminal{};
  NativeTiming timing{};
};
struct ExecutionEvidence {
  std::size_t robot_id = 0;
  std::int64_t epoch_ns = 0, sequence = 0, source_ns = 0, receipt_ns = 0;
  std::int64_t apply_ns = 0, hold_end_ns = 0, hold_until_ns = 0;
  Vec2 raw_control{}, net_control{}, maximum_net_error{};
  State apply_state{}, end_state{};
  bool state_available = false;
  bool valid = false, complete = false, brake = false, physical_fault = false;
  std::uint8_t status = 0;
};
struct CommittedHistory {
  FixedBuffer<HistoryEntry, kMaxPairs> entries{};
  std::int64_t target_epoch_ns = -1;
  std::uint64_t configuration_version = 0;
  bool actual_execution_committed = false;
};
// An explicit diagnostic assumption, never an ExecutionEvidence or an actual
// history grant. Only original step axes and exactly issued raw commands enter
// this record; the next step still uses its real new observation.
struct DiagnosticModelAssumption {
  bool committed = false, pending_resolved = false, original_candidate_qualified = false;
  bool retired = false;
  bool history_model_assumed = false, history_complete = false;
  bool actual_execution_committed = false;
  std::int64_t source_epoch_ns = -1, target_epoch_ns = -1, sequence = -1;
  std::size_t count = 0, history_entries = 0, expected_history_entries = 0;
  std::array<Vec2, kMaxRobots> issued_raw{}, model_net{};
  std::array<InputBox, kMaxRobots> original_input_boxes{}, physical_raw_boxes{};
  std::array<bool, kMaxRobots> original_input_box_contains_raw{}, physical_raw_box_contains_raw{};
  std::string original_actual_commit_failure, reason, retirement_reason;
};
struct DMPCControlCycle;

class Controller {
public:
  explicit Controller(const ControllerConfig&);
  ~Controller();
  Controller(const Controller&) = delete;
  Controller& operator=(const Controller&) = delete;
  const StepResult& step(const FleetInput&);
  // Same task/terminal effective input and original pending/commit path.
  // The optional DMPC branch evaluates held plans, never solves an OCP.
  const StepResult& step_with_held_dmpc(const FleetInput&, DMPCControlCycle&);
  // Acknowledge complete issued holds. Residual measurements do not gate
  // transport or axis reuse; the next control step uses the measured state.
  bool commit_actual(std::int64_t epoch_ns,
                     const std::array<ExecutionEvidence, kMaxRobots>&, std::size_t count);
  // Call only after recording the genuine failed actual commit for a completed
  // diagnostic physical hold. It never calls commit_actual or sets its flags.
  bool commit_diagnostic_model_assumption(std::int64_t source_epoch_ns,
    const std::array<Vec2, kMaxRobots>& issued_raw, std::size_t count);
  // Retire only the diagnostic pending slot after recording a real actual
  // failure, including a missing hold. No axes, command, or actual grant are
  // invented; a new real source may reevaluate the unchanged original core.
  bool retire_diagnostic_candidate(std::int64_t source_epoch_ns);
  const DiagnosticModelAssumption& last_diagnostic_model_assumption() const noexcept;
  bool diagnostic_ready_for_epoch(std::int64_t epoch_ns) const noexcept;
  bool ready_for_epoch(std::int64_t epoch_ns) const noexcept;
  CommittedHistory committed_history() const;
  void committed_history(CommittedHistory& output) const;
  bool restore_committed_history(const CommittedHistory&);
  void reset_history() noexcept;
  // Lifecycle/clock recovery discards every dynamic task and plan episode.
  // Mathematical row workspaces and the selected configuration are retained.
  void reset_session() noexcept;
  const ControllerConfig& config() const noexcept;
  const StepResult& last_result() const noexcept;
  const std::string& last_commit_failure() const noexcept;
  void configure_terminal_recovery(const RecoveryParameters&);
  bool restore_terminal_recovery(const TerminalRecoveryState&);
  const TerminalRecoveryState& terminal_recovery_state() const noexcept;
  const RecoveryParameters& terminal_recovery_parameters() const noexcept;
  // Called only by the diagnostics worker after copying a completed record.
  static std::string audit_json(const StepResult&);
private:
  const StepResult& step_impl(const FleetInput&, DMPCControlCycle*);
  struct Workspace;
  std::unique_ptr<Workspace> workspace_;
};

}  // namespace amr_control_core
