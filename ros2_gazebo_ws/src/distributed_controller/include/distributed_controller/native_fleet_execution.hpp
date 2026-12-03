#pragma once

#include "amr_control_core/dmpc_worker.hpp"
#include "distributed_controller/native_transport.hpp"
#include <amr_interfaces/fleet_planner_token.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>

namespace distributed_controller {
namespace fleet_planner = amr_interfaces::fleet_planner;

inline std::int64_t fleet_steady_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct FleetTruth {
  std::int64_t stamp_ns = -1;
  double speed = std::numeric_limits<double>::quiet_NaN();
  double yaw_rate = std::numeric_limits<double>::quiet_NaN();
};
inline bool fleet_physical_rest(const std::array<FleetTruth, amr_control_core::kMaxRobots>& truth,
    std::size_t count, std::int64_t now_ns, double maximum_age_s, double original_stop_tolerance) noexcept {
  if (!count || count > truth.size() || !std::isfinite(original_stop_tolerance) ||
      original_stop_tolerance < 0 || original_stop_tolerance > 0.001 ||
      !std::isfinite(maximum_age_s) || maximum_age_s <= 0) return false;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& t = truth[i];
    if (t.stamp_ns < 0 || now_ns < t.stamp_ns || (now_ns - t.stamp_ns) * 1e-9 > maximum_age_s ||
        !std::isfinite(t.speed) || !std::isfinite(t.yaw_rate) ||
        std::abs(t.speed) > original_stop_tolerance || std::abs(t.yaw_rate) > original_stop_tolerance) return false;
  }
  return true;
}
struct FleetReaderCounts {
  std::array<std::size_t, amr_control_core::kMaxRobots> command{}, emergency{};
  std::size_t count = 0;
  bool all_at_least(std::size_t minimum) const noexcept {
    if (!count || count > command.size()) return false;
    for (std::size_t i = 0; i < count; ++i)
      if (command[i] < minimum || emergency[i] < minimum) return false;
    return true;
  }
  std::size_t minimum_command() const noexcept {
    return count && count <= command.size() ? *std::min_element(command.begin(), command.begin() + count) : 0;
  }
  std::size_t minimum_emergency() const noexcept {
    return count && count <= emergency.size() ? *std::min_element(emergency.begin(), emergency.begin() + count) : 0;
  }
};
inline bool complete_fleet_qualification(const amr_control_core::StepResult& result,
                                        std::size_t count) noexcept {
  if (!result.qualified || result.count != count || !count || count > amr_control_core::kMaxRobots) return false;
  for (std::size_t i = 0; i < count; ++i) if (!result.robots[i].execution_qualified) return false;
  return true;
}

// Full requires its complete zero-slack certificate in diagnostic mode too.
// Diagnostic timing misses remain measurable after this safety admission.
// Baseline soft trajectories retain their own diagnostic continuation semantics.
inline bool diagnostic_fleet_physical_raw(const amr_control_core::StepResult& result,
                                         const amr_control_core::ControllerConfig& config) noexcept {
  if (!config.count || config.count > amr_control_core::kMaxRobots || result.count != config.count) return false;
  if (config.method == amr_control_core::Method::Full && !complete_fleet_qualification(result, config.count)) return false;
  for (std::size_t i = 0; i < config.count; ++i) {
    const auto& robot = result.robots[i]; const auto& drive = config.drives[i];
    const amr_control_core::InputBox physical{{drive.a_min, -drive.alpha_max}, {drive.a_max, drive.alpha_max}};
    if (!physical.valid() || !amr_control_core::finite(robot.raw_control) ||
        !amr_control_core::finite(robot.net_control) || !physical.contains(robot.raw_control, 2e-10)) return false;
  }
  return true;
}

inline bool fleet_deadline_missed(std::int64_t receipt_steady_ns, std::int64_t finished_steady_ns,
                                 double original_upstream_guidance_s) noexcept {
  return receipt_steady_ns < 0 || finished_steady_ns < receipt_steady_ns ||
    !std::isfinite(original_upstream_guidance_s) || original_upstream_guidance_s < 0 ||
    static_cast<double>(finished_steady_ns - receipt_steady_ns) * 1e-9 +
      original_upstream_guidance_s > kControlDeadlineS;
}

struct FleetRobotPublication {
  std::int64_t motion_publish_ns = -1, motion_publish_steady_ns = -1, motion_done_steady_ns = -1;
  std::int64_t brake_publish_ns = -1, brake_publish_steady_ns = -1, brake_done_steady_ns = -1;
  std::size_t command_readers = 0, emergency_readers = 0;
  bool motion_published = false, brake_published = false, source_metadata_present = false;
  double metadata_setter_s = 0;
};

struct DiagnosticTerminalSnapshot {
  std::int64_t source_epoch_ns = -1, publication_done_steady_ns = -1, resolved_steady_ns = -1;
  std::int64_t last_terminal_steady_ns = -1, blocked_source_epoch_ns = -1;
  std::int64_t blocked_receipt_steady_ns = -1, first_blocked_steady_ns = -1;
  std::uint64_t sequence = 0;
  std::size_t fleet_count = 0, terminal_count = 0;
  std::array<bool, amr_control_core::kMaxRobots> terminal_seen{};
  bool waiting = false, faulted = false;
};

// Core readiness covers qualified pending candidates. This independent owner
// covers every actually published diagnostic fleet command, including a first
// Tier-2 command with no core pending slot. Cross-topic DDS ordering cannot
// allow a new source to overwrite last_result before the old real fleet join.
class DiagnosticTerminalBarrier {
  DiagnosticTerminalSnapshot state_{};
public:
  const DiagnosticTerminalSnapshot& snapshot() const noexcept { return state_; }
  void reset() noexcept { state_ = {}; }
  void fault() noexcept { state_.waiting = false; state_.faulted = true; }
  bool waiting_for_prior_source(std::int64_t next_source) const noexcept {
    return state_.waiting && next_source > state_.source_epoch_ns;
  }
  bool permits_core_step(std::int64_t source) const noexcept {
    return !state_.faulted && !waiting_for_prior_source(source);
  }
  void record_blocked_source(std::int64_t source, std::int64_t receipt_steady_ns,
                            std::int64_t now_steady_ns) noexcept {
    if (!waiting_for_prior_source(source) || receipt_steady_ns < 0 || now_steady_ns < receipt_steady_ns) return;
    if (state_.blocked_source_epoch_ns != source) {
      state_.blocked_source_epoch_ns = source; state_.blocked_receipt_steady_ns = receipt_steady_ns;
      state_.first_blocked_steady_ns = now_steady_ns;
    }
  }
  bool begin_complete_publication(std::int64_t source, std::uint64_t sequence, std::size_t count,
                                  std::int64_t publication_done_steady_ns) noexcept {
    if (state_.waiting || state_.faulted || source < 0 || source % kControlPeriodNs ||
        sequence != static_cast<std::uint64_t>(source_sequence(source)) || !count ||
        count > amr_control_core::kMaxRobots || publication_done_steady_ns < 0) return false;
    state_ = {}; state_.source_epoch_ns = source; state_.sequence = sequence; state_.fleet_count = count;
    state_.publication_done_steady_ns = publication_done_steady_ns; state_.waiting = true; return true;
  }
  bool observe_terminal(const amr_control_core::ExecutionEvidence& actual, std::int64_t received_steady_ns) noexcept {
    if (!state_.waiting || state_.faulted || actual.source_ns != state_.source_epoch_ns ||
        actual.epoch_ns != state_.source_epoch_ns || actual.sequence <= 0 ||
        static_cast<std::uint64_t>(actual.sequence) != state_.sequence || actual.robot_id >= state_.fleet_count ||
        actual.status != 2 || !actual.complete || !actual.state_available ||
        received_steady_ns < state_.publication_done_steady_ns || state_.terminal_seen[actual.robot_id]) return false;
    state_.terminal_seen[actual.robot_id] = true; ++state_.terminal_count;
    state_.last_terminal_steady_ns = received_steady_ns; return true;
  }
  bool resolve_actual_join(std::int64_t source, std::uint64_t sequence, std::size_t count,
                           std::int64_t resolved_steady_ns) noexcept {
    if (!state_.waiting || state_.faulted || source != state_.source_epoch_ns || sequence != state_.sequence ||
        count != state_.fleet_count || state_.terminal_count != count ||
        resolved_steady_ns < state_.last_terminal_steady_ns) return false;
    for (std::size_t i = 0; i < count; ++i) if (!state_.terminal_seen[i]) return false;
    state_.waiting = false; state_.resolved_steady_ns = resolved_steady_ns; return true;
  }
};

// The production node supplies real steady-clock, DDS-reader and publication
// callbacks. The entire fleet must qualify before the first motion write. A
// deadline crossed by any later car fails the round; the caller brakes all
// cars and retains both the actual motion and subsequent brake timestamps.
template<class Now, class ReadersReady, class Publish>
TransportFault publish_complete_fleet(const amr_control_core::StepResult& result, std::size_t count,
    std::int64_t receipt_steady_ns, double upstream_guidance_s, Now&& now,
    ReadersReady&& readers_ready, Publish&& publish, bool diagnostic_execution = false,
    const amr_control_core::ControllerConfig* diagnostic_config = nullptr) {
  if (!diagnostic_execution && !complete_fleet_qualification(result, count)) return TransportFault::Unqualified;
  if (diagnostic_execution) {
    if (!count || count > amr_control_core::kMaxRobots || result.count != count) return TransportFault::Malformed;
    if (!diagnostic_config || diagnostic_config->count != count ||
        !diagnostic_fleet_physical_raw(result, *diagnostic_config)) return TransportFault::Unqualified;
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (!diagnostic_execution && fleet_deadline_missed(receipt_steady_ns, now(), upstream_guidance_s)) return TransportFault::Deadline;
    if (!readers_ready(i)) return TransportFault::LogCapacity;
    publish(i);
  }
  return !diagnostic_execution && fleet_deadline_missed(receipt_steady_ns, now(), upstream_guidance_s) ?
    TransportFault::Deadline : TransportFault::None;
}

class FleetPlannerCommandLedger {
public:
  static constexpr std::size_t kCapacity = ExecutionJoin::kCapacity;
  struct Entry {
    std::int64_t source_epoch_ns = -1;
    std::uint64_t sequence = 0;
    std::array<std::int64_t, amr_control_core::kMaxRobots> publish_steady_ns{};
    std::array<amr_control_core::Vec2, amr_control_core::kMaxRobots> issued_raw{}, requested_net{};
    fleet_planner::Identity identity{};
    std::size_t count = 0;
    bool published_complete = false, certificate_qualified = false, planner = false, diagnostic = false;
  };
  void reset() noexcept { entries_.fill(Entry{}); }
  bool record(const Entry& entry) noexcept {
    if (entry.source_epoch_ns < 0 || !entry.sequence || !entry.count ||
        entry.count > amr_control_core::kMaxRobots || !entry.published_complete ||
        (!entry.certificate_qualified && !entry.diagnostic)) return false;
    entries_[entry.sequence % kCapacity] = entry;
    return true;
  }
  void revoke(std::uint64_t sequence) noexcept {
    auto& entry = entries_[sequence % kCapacity];
    if (entry.sequence == sequence) entry.published_complete = false;
  }
  const Entry* find(std::uint64_t sequence, std::int64_t source_epoch_ns) const noexcept {
    const auto& entry = entries_[sequence % kCapacity];
    return entry.published_complete && entry.sequence == sequence && entry.source_epoch_ns == source_epoch_ns ? &entry : nullptr;
  }
  template<class Report> bool matches(const Report& report) const noexcept {
    if (!report.sequence || report.robot_id >= amr_control_core::kMaxRobots) return false;
    const auto& entry = entries_[report.sequence % kCapacity];
    if (!entry.published_complete || (!entry.certificate_qualified && !entry.diagnostic) ||
        entry.diagnostic != report.diagnostic_execution || entry.sequence != report.sequence ||
        entry.source_epoch_ns != report.source_epoch_ns || report.robot_id >= entry.count ||
        entry.publish_steady_ns[report.robot_id] != report.publish_steady_ns ||
        entry.planner != report.planner_command || entry.issued_raw[report.robot_id] != report.raw_control ||
        entry.requested_net[report.robot_id] != report.requested_net) return false;
    if (!entry.planner) return true;
    return report.planner_gate_checked && report.planner_gate_accepted &&
      report.planner_gate_epoch_ns == report.source_epoch_ns &&
      report.planner_gate_code == static_cast<std::uint8_t>(fleet_planner::Code::Accepted) &&
      fleet_planner::read_identity(report) == entry.identity;
  }
private:
  std::array<Entry, kCapacity> entries_{};
};

struct FleetDMPCOutcomeAudit {
  amr_control_core::DMPCWorkerOutcome outcome{};
  amr_control_core::DMPCAsyncStatus owner_acceptance = amr_control_core::DMPCAsyncStatus::NoPlan;
  std::int64_t source_steady_ns = -1, enqueued_steady_ns = -1, phase_origin_ns = -1;
  bool lifecycle_undelivered = false;
};
struct FleetDMPCCycleAudit {
  amr_control_core::DMPCAsyncStatus source = amr_control_core::DMPCAsyncStatus::MissingCommonSource;
  amr_control_core::DMPCAsyncStatus activation = amr_control_core::DMPCAsyncStatus::NoPlan;
  amr_control_core::DMPCAsyncStatus held = amr_control_core::DMPCAsyncStatus::NoPlan;
  amr_control_core::DMPCAsyncStatus prepare = amr_control_core::DMPCAsyncStatus::NoPlan;
  amr_control_core::DMPCAsyncStatus submit = amr_control_core::DMPCAsyncStatus::NoPlan;
  std::uint64_t attempted_job = 0;
  std::int64_t phase_origin_ns = -1, requested_activation_ns = -1;
  std::int64_t actual_enqueue_steady_ns = -1;
  bool held_qualified = false, job_submitted = false;
  fleet_planner::Identity active_identity{};
  // Keep any overwritten/retired immutable plan alive until the diagnostics
  // consumer releases this queued audit frame, outside the control callback.
  std::shared_ptr<const amr_control_core::DMPCJointPlan> previous_active, retired_ready;
};

// One ROS/common fleet owner holds this link. The only planner producer is its
// initialized NativeDMPCWorker. No DDS or caller-provided plan import exists.
// The worker exclusively uses NativeDMPC::replan; it cannot call Controller,
// advance task/history, or grant qualification. The control owner does those.
class FleetDMPCLink {
  static constexpr std::size_t kJobCapacity = 8, kReadyCapacity = 2;
  struct Job {
    amr_control_core::DMPCPlanIdentity identity{};
    std::int64_t source_steady_ns = -1, enqueued_steady_ns = -1, phase_origin_ns = -1;
    bool submitted = false, outcome_recorded = false, undelivered_recorded = false;
  };
  struct Ready {
    std::shared_ptr<const amr_control_core::DMPCJointPlan> plan;
    std::int64_t result_ready_steady_ns = -1;
  };
  amr_control_core::DMPCHeldPlanOwner held_owner_;
  amr_control_core::NativeDMPCWorker worker_;
  amr_control_core::DMPCControlCycle cycle_{};
  amr_control_core::DMPCPlanningSnapshot planning_workspace_{};
  amr_control_core::DMPCSession session_{};
  std::array<Job, kJobCapacity> jobs_{};
  std::array<Ready, kReadyCapacity> ready_{};
  std::uint64_t next_job_ = 0;
  std::int64_t phase_origin_ns_ = -1, active_result_ready_steady_ns_ = -1;

  Job* find_job(const amr_control_core::DMPCPlanIdentity& identity) noexcept {
    for (auto& job : jobs_) if (job.submitted && job.identity == identity) return &job;
    return nullptr;
  }
  const Job* find_job(const amr_control_core::DMPCPlanIdentity& identity) const noexcept {
    return const_cast<FleetDMPCLink*>(this)->find_job(identity);
  }
  Job* available_job_slot() noexcept {
    const auto active = held_owner_.active_plan();
    for (auto& job : jobs_) {
      if (!job.submitted) return &job;
      if (!job.outcome_recorded) continue;  // A lifecycle note is not delivery.
      if (active && find_job(active->identity()) == &job) continue;
      bool pending_ready = false;
      for (const auto& ready : ready_) if (ready.plan && find_job(ready.plan->identity()) == &job) pending_ready = true;
      if (!pending_ready) return &job;
    }
    return nullptr;
  }
  fleet_planner::Identity active_identity() const {
    fleet_planner::Identity token{};
    const auto active = held_owner_.active_plan();
    if (!cycle_.checked.qualified || !active) return token;
    const auto& identity = active->identity();
    const auto* job = find_job(identity);
    if (!job || identity != cycle_.checked.identity || identity.session != session_)
      throw amr_control_core::UnsupportedControlContract("Common held plan has no matching authoritative worker job");
    token.schema = fleet_planner::kSchema; token.fleet_count = static_cast<std::uint32_t>(active->target().count);
    token.session_generation = session_.generation; token.session_barrier_steady_ns = session_.barrier_steady_ns;
    token.configuration_version = session_.configuration_version; token.job = identity.job;
    token.phase_origin_ns = job->phase_origin_ns; token.planning_source_ns = identity.planning_source_ns;
    token.target_activation_ns = identity.target_activation_ns; token.valid_until_ns = identity.valid_until_ns;
    token.source_steady_ns = job->source_steady_ns; token.enqueued_steady_ns = job->enqueued_steady_ns;
    token.worker_begin_steady_ns = active->worker_begin_steady_ns(); token.worker_end_steady_ns = active->worker_end_steady_ns();
    token.result_ready_steady_ns = active_result_ready_steady_ns_; token.deadline_steady_ns = active->deadline_steady_ns();
    token.jointly_ready = true;  // Only after this owner's original full-fleet apply check.
    return token;
  }
public:
  FleetDMPCLink(const amr_control_core::ControllerConfig& config, const amr_control_core::DMPCSession& session)
    : held_owner_(config), worker_(config, session), session_(session) {
    held_owner_.reset_session(session); cycle_.owner = &held_owner_; cycle_.session = session;
  }
  void start() { worker_.start(); }
  void stop() noexcept { worker_.stop(); }
  template<class RecordOutcome> void stop_and_account(RecordOutcome&& record) {
    worker_.stop();
    poll(-1, record);
    // stop() cannot expose an internal queue-full result. Preserve each
    // accepted job and explicitly record the missing delivery; retain its
    // ledger until a later real retired outcome is consumed, never overwrite
    // it with the next session or pretend its actual worker time is known.
    for (auto& job : jobs_) if (job.submitted && !job.outcome_recorded && !job.undelivered_recorded) {
      FleetDMPCOutcomeAudit audit;
      audit.outcome.requested_identity = job.identity;
      audit.outcome.result.status = amr_control_core::DMPCAsyncStatus::WorkerStopped;
      audit.owner_acceptance = amr_control_core::DMPCAsyncStatus::WorkerStopped;
      audit.source_steady_ns = job.source_steady_ns; audit.enqueued_steady_ns = job.enqueued_steady_ns;
      audit.phase_origin_ns = job.phase_origin_ns; audit.lifecycle_undelivered = true;
      constexpr char reason[] = "accepted_job_not_delivered_at_worker_stop";
      std::copy_n(reason, sizeof(reason) - 1, audit.outcome.failure.data());
      record(audit); job.undelivered_recorded = true;
    }
  }
  bool running() const noexcept { return worker_.running(); }
  void reset_session(const amr_control_core::DMPCSession& session) {
    // Core retires in-flight/queued/outcome work without rewriting its identity.
    worker_.reset_session(session); held_owner_.reset_session(session); session_ = session;
    cycle_ = {}; cycle_.owner = &held_owner_; cycle_.session = session;
    ready_.fill(Ready{}); planning_workspace_ = {};
    phase_origin_ns_ = active_result_ready_steady_ns_ = -1; next_job_ = 0;
  }
  template<class RecordOutcome> void poll(std::int64_t current_source_ns, RecordOutcome&& record) {
    for (std::size_t k = 0; k < kReadyCapacity; ++k) {
      amr_control_core::DMPCWorkerOutcome outcome;
      if (!worker_.try_pop(outcome)) break;
      FleetDMPCOutcomeAudit audit; audit.outcome = outcome;
      auto* job = find_job(outcome.requested_identity);
      if (job) {
        audit.source_steady_ns = job->source_steady_ns; audit.enqueued_steady_ns = job->enqueued_steady_ns;
        audit.phase_origin_ns = job->phase_origin_ns;
      }
      audit.owner_acceptance = outcome.result.status;
      if (outcome.requested_identity.session != session_) audit.owner_acceptance = amr_control_core::DMPCAsyncStatus::RetiredSession;
      else if (!job || !outcome.result.plan || outcome.result.plan->identity() != outcome.requested_identity ||
          outcome.result.plan->identity().session != session_) {
        if (outcome.result.status == amr_control_core::DMPCAsyncStatus::PlanReady)
          audit.owner_acceptance = amr_control_core::DMPCAsyncStatus::JointPlanMismatch;
      } else if (outcome.result.plan->identity().target_activation_ns < current_source_ns)
        audit.owner_acceptance = amr_control_core::DMPCAsyncStatus::ExpiredPlan;
      if (audit.owner_acceptance == amr_control_core::DMPCAsyncStatus::PlanReady) {
        Ready* slot = nullptr;
        for (auto& candidate : ready_) if (!candidate.plan) { slot = &candidate; break; }
        if (!slot) audit.owner_acceptance = amr_control_core::DMPCAsyncStatus::OutcomeQueueFull;
        else *slot = {outcome.result.plan, outcome.result_ready_steady_ns};
      }
      record(audit);  // Caller copies to fixed audit queue; JSON remains outside tick.
      if (job) job->outcome_recorded = true;
    }
  }
  const amr_control_core::StepResult& step(amr_control_core::Controller& controller,
      const amr_control_core::FleetInput& input, std::int64_t common_source_steady_ns,
      std::int64_t now_steady_ns, FleetDMPCCycleAudit& audit) {
    if (input.deterministic_f1_plant_offline)
      throw amr_control_core::UnsupportedControlContract("ROS fleet owner cannot declare the deterministic offline F1 plant");
    audit = FleetDMPCCycleAudit{};
    audit.previous_active = held_owner_.active_plan();
    Ready* chosen = nullptr;
    for (auto& candidate : ready_) {
      if (candidate.plan && (!chosen || candidate.plan->identity().target_activation_ns < chosen->plan->identity().target_activation_ns))
        chosen = &candidate;
    }
    cycle_.ready = chosen ? chosen->plan : nullptr;
    const auto* ready_job = cycle_.ready ? find_job(cycle_.ready->identity()) : nullptr;
    cycle_.jointly_ready_identity = ready_job ? ready_job->identity : amr_control_core::DMPCPlanIdentity{};
    cycle_.now_steady_ns = now_steady_ns;
    // This is the only Controller/task/history call for this shared source.
    const auto& result = controller.step_with_held_dmpc(input, cycle_);
    audit.source = cycle_.source_status; audit.activation = cycle_.activation_status;
    audit.held = cycle_.checked.status; audit.held_qualified = cycle_.checked.qualified;
    if (chosen && cycle_.activation_status != amr_control_core::DMPCAsyncStatus::FutureActivation) {
      audit.retired_ready = chosen->plan;
      if (cycle_.activation_status == amr_control_core::DMPCAsyncStatus::PlanReady)
        active_result_ready_steady_ns_ = chosen->result_ready_steady_ns;
      chosen->plan.reset(); cycle_.ready.reset();
    }
    if (phase_origin_ns_ < 0 && cycle_.source_status == amr_control_core::DMPCAsyncStatus::Accepted)
      phase_origin_ns_ = input.epoch_ns;
    audit.phase_origin_ns = phase_origin_ns_;
    audit.active_identity = active_identity();
    if (cycle_.source_status != amr_control_core::DMPCAsyncStatus::Accepted || !held_owner_.replan_due()) return result;
    audit.attempted_job = ++next_job_;
    if (input.epoch_ns > std::numeric_limits<std::int64_t>::max() - fleet_planner::kPlanningNs) {
      audit.prepare = amr_control_core::DMPCAsyncStatus::InvalidSnapshot; return result;
    }
    audit.requested_activation_ns = phase_origin_ns_ +
      ((input.epoch_ns - phase_origin_ns_) / fleet_planner::kPlanningNs + 1) * fleet_planner::kPlanningNs;
    // Read at the actual enqueue boundary, after the owner's complete same-
    // cycle Controller work. Callback-entry time is not an enqueue timestamp.
    const auto enqueued_steady_ns = fleet_steady_ns();
    audit.actual_enqueue_steady_ns = enqueued_steady_ns;
    if (common_source_steady_ns < session_.barrier_steady_ns || enqueued_steady_ns < common_source_steady_ns) {
      audit.prepare = amr_control_core::DMPCAsyncStatus::MissingCommonSource; return result;
    }
    // Future physical prediction is deliberately not supplied: no oracle,
    // source-as-target substitution or ROS promotion of the offline flag.
    audit.prepare = held_owner_.prepare_snapshot(cycle_.effective_input, session_, audit.attempted_job,
      audit.requested_activation_ns, {common_source_steady_ns, enqueued_steady_ns}, planning_workspace_,
      held_owner_.active_plan(), nullptr);
    if (audit.prepare == amr_control_core::DMPCAsyncStatus::Accepted) {
      auto* job_slot = available_job_slot();
      if (!job_slot) { audit.submit = amr_control_core::DMPCAsyncStatus::QueueFull; return result; }
      audit.submit = worker_.submit(planning_workspace_);
      audit.job_submitted = audit.submit == amr_control_core::DMPCAsyncStatus::Accepted;
      if (audit.job_submitted) *job_slot =
        {planning_workspace_.identity(), common_source_steady_ns, enqueued_steady_ns, phase_origin_ns_, true, false, false};
    }
    return result;
  }
  const amr_control_core::DMPCControlCycle& cycle() const noexcept { return cycle_; }
};
}  // namespace distributed_controller
