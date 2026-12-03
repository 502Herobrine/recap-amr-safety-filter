#pragma once

#include "amr_control_core/controller.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>

namespace amr_control_core {

constexpr std::size_t kDMPCResidualCategories = kPlannerResidualCategories;
constexpr std::size_t kDMPCMaximumHorizon = 40;
struct DMPCDiagnostic {
  std::array<double, kDMPCResidualCategories> attempted{}, applied{}, tolerances{};
  bool accepted = false, replanned = false;
  double ocp_seconds = std::numeric_limits<double>::quiet_NaN();
  std::string status;
};
struct DMPCPlan {
  std::array<State, kDMPCMaximumHorizon + 1> states{};
  std::array<Vec2, kDMPCMaximumHorizon> inputs{};
  std::size_t horizon = 20;
};

struct DMPCSession {
  std::uint64_t generation = 0;
  std::int64_t barrier_steady_ns = -1;
  std::uint64_t configuration_version = 0;
};
DMPCSession dmpc_session(std::uint64_t generation, std::int64_t barrier_steady_ns,
                         std::uint64_t configuration_version);
bool operator==(const DMPCSession&, const DMPCSession&) noexcept;
bool operator!=(const DMPCSession&, const DMPCSession&) noexcept;

enum class DMPCAsyncStatus {
  Accepted, AdmittedOriginalTierTwoFallback, PlanReady, NoPlan,
  UnsupportedTargetPrediction, InvalidSnapshot, MissingCommonSource, SourceGap,
  FutureActivation, ExpiredPlan, RetiredSession, PlanningDeadline, JointPlanMismatch,
  OriginalAnchorMismatch, OriginalAppliedResidualRejected, OriginalInputBoxRejected,
  ModeChanged, QueueFull, OutcomeQueueFull, DuplicateJob, WorkerStopped
};
const char* dmpc_async_status(DMPCAsyncStatus) noexcept;

struct DMPCPlanIdentity {
  DMPCSession session{};
  std::uint64_t job = 0;
  std::int64_t planning_source_ns = -1, target_activation_ns = -1, valid_until_ns = -1;
};
bool operator==(const DMPCPlanIdentity&, const DMPCPlanIdentity&) noexcept;
bool operator!=(const DMPCPlanIdentity&, const DMPCPlanIdentity&) noexcept;
constexpr std::size_t kDMPCMaximumProblemParameters = 10 * kDMPCMaximumHorizon + 3 * kMaxStaticEntities + 6;
struct DMPCOriginalProblem {
  std::array<double, kDMPCMaximumProblemParameters> values{};
  std::size_t count = 0, neighbors = 0;
};
struct DMPCJobTiming {
  std::int64_t source_steady_ns = -1, enqueued_steady_ns = -1;
};
// This is an offline F1 execution declaration, never a physical predictor.
// The library integrates it itself, requires deterministic_f1_plant_offline,
// and rejects noisy/delayed/error-bound configurations. ROS has no authority
// field that can construct a supported future snapshot from this declaration.
struct DMPCOfflineHeldMotion {
  std::array<Vec2, kMaxRobots> net{};
  std::int64_t source_epoch_ns = -1, hold_until_ns = -1;
};
class DMPCJointPlan;
class DMPCHeldPlanOwner;

// Only the owner factory can bind target states to their supported source.
// Slots copy snapshots; callers cannot overwrite the private prediction gate.
class DMPCPlanningSnapshot {
public:
  const FleetInput& source() const noexcept { return source_; }
  const FleetInput& target() const noexcept { return target_; }
  const DMPCPlanIdentity& identity() const noexcept { return identity_; }
  bool supported() const noexcept { return supported_; }
  std::int64_t deadline_steady_ns() const noexcept { return deadline_steady_ns_; }
private:
  FleetInput source_{}, target_{};
  DMPCPlanIdentity identity_{};
  std::array<double, kMaxRobots> progress_{};
  std::shared_ptr<const DMPCJointPlan> warm_;
  std::int64_t source_steady_ns_ = -1, enqueued_steady_ns_ = -1, deadline_steady_ns_ = -1;
  bool supported_ = false, offline_future_ = false;
  friend class NativeDMPC;
  friend class DMPCHeldPlanOwner;
};

// Both robot plans and their original, ordered neighbor parameter witnesses
// belong to one immutable object. A plan has no public mutation API.
class DMPCJointPlan {
public:
  ~DMPCJointPlan();
  DMPCJointPlan(const DMPCJointPlan&) = delete;
  DMPCJointPlan& operator=(const DMPCJointPlan&) = delete;
  const DMPCPlanIdentity& identity() const noexcept;
  const DMPCPlan& plan(std::size_t robot) const;
  const DMPCDiagnostic& diagnostic(std::size_t robot) const;
  const DMPCOriginalProblem& original_problem(std::size_t robot) const;
  const FleetInput& planning_source() const noexcept;
  const FleetInput& target() const noexcept;
  int tier(std::size_t robot) const;
  bool planning_deadline_missed() const noexcept;
  std::int64_t worker_begin_steady_ns() const noexcept;
  std::int64_t worker_end_steady_ns() const noexcept;
  std::int64_t deadline_steady_ns() const noexcept;
  double replan_round_seconds() const noexcept;
private:
  struct Data;
  explicit DMPCJointPlan(std::unique_ptr<Data>);
  std::unique_ptr<const Data> data_;
  friend class NativeDMPC;
  friend class DMPCHeldPlanOwner;
};
struct DMPCReplanResult {
  DMPCAsyncStatus status = DMPCAsyncStatus::InvalidSnapshot;
  std::shared_ptr<const DMPCJointPlan> plan;
};
struct DMPCApplyResult {
  DMPCAsyncStatus status = DMPCAsyncStatus::NoPlan;
  DMPCPlanIdentity identity{};
  std::array<std::array<double, kDMPCResidualCategories>, kMaxRobots> residuals{};
  bool qualified = false;
};

// Symbolic multiple shooting with native CasADi/IPOPT. Graphs, slot layouts,
// primal buffers and paths are initialized before the first control callback.
class NativeDMPC {
public:
  explicit NativeDMPC(const ControllerConfig&);
  ~NativeDMPC();
  NativeDMPC(const NativeDMPC&) = delete;
  NativeDMPC& operator=(const NativeDMPC&) = delete;
  void step(const FleetInput&, StepResult&);
  // Pure snapshot replan: no source schedule, task, history or Controller call.
  // Exclusive worker ownership is required; step is the synchronous reference.
  DMPCReplanResult replan(const DMPCPlanningSnapshot&);
  void reset() noexcept;
  const DMPCDiagnostic& diagnostic(std::size_t robot) const;
  const DMPCPlan& plan(std::size_t robot) const;
  std::size_t replan_steps() const noexcept;
  std::string audit_json() const;
  static std::string replay_graph_json(const std::string& configuration_json,
                                       const std::string& input_json);
private:
  struct Workspace;
  std::unique_ptr<Workspace> workspace_;
  friend class DMPCHeldPlanOwner;
};

// A separate, initialized CasADi constraint evaluator; it never invokes IPOPT.
// The control owner observes every 20ms source, adopts only a jointly ready
// plan at its bound activation, and rechecks the original residual categories
// plus the current held-state anchor/input box on every apply. Actual ROS
// source/receipt/apply deadlines and execution evidence remain the node's duty.
class DMPCHeldPlanOwner {
public:
  explicit DMPCHeldPlanOwner(const ControllerConfig&);
  ~DMPCHeldPlanOwner();
  DMPCHeldPlanOwner(const DMPCHeldPlanOwner&) = delete;
  DMPCHeldPlanOwner& operator=(const DMPCHeldPlanOwner&) = delete;
  void reset_session(const DMPCSession&);
  DMPCAsyncStatus observe_source(const FleetInput&, const DMPCSession&);
  bool replan_due() const noexcept;
  DMPCAsyncStatus prepare_snapshot(const FleetInput&, const DMPCSession&, std::uint64_t job,
    std::int64_t target_activation_ns, const DMPCJobTiming&, DMPCPlanningSnapshot&,
    const std::shared_ptr<const DMPCJointPlan>& warm = std::shared_ptr<const DMPCJointPlan>{},
    const DMPCOfflineHeldMotion* offline_motion = nullptr);
  DMPCAsyncStatus activate(const FleetInput& current, const DMPCSession&,
    const std::shared_ptr<const DMPCJointPlan>&, const DMPCPlanIdentity& jointly_ready_identity,
    std::int64_t now_steady_ns);
  DMPCApplyResult apply_held(const FleetInput& current, const DMPCSession&, StepResult&);
  std::shared_ptr<const DMPCJointPlan> active_plan() const noexcept;
private:
  struct Workspace;
  std::unique_ptr<Workspace> workspace_;
};
// Allocate once during node configuration. effective_input is the exact input
// after Controller task/terminal guidance; use this for prepare_snapshot after
// the same cycle. The worker never calls task advance, Controller or history.
struct DMPCControlCycle {
  DMPCHeldPlanOwner* owner = nullptr;
  DMPCSession session{};
  std::shared_ptr<const DMPCJointPlan> ready;
  DMPCPlanIdentity jointly_ready_identity{};
  std::int64_t now_steady_ns = -1;
  DMPCAsyncStatus source_status = DMPCAsyncStatus::MissingCommonSource;
  DMPCAsyncStatus activation_status = DMPCAsyncStatus::NoPlan;
  DMPCApplyResult checked{};
  FleetInput effective_input{};
};
nlohmann::json dmpc_graph_replay(const nlohmann::json& input);

}  // namespace amr_control_core
