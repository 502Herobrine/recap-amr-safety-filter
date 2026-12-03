#pragma once

// Fixed planner provenance for the explicit common fleet execution owner.
// Tokens compare one authoritative immutable plan; they do not solve, predict,
// replace original qualification, or import a plan from the wire.
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace amr_interfaces::fleet_planner {
constexpr std::uint32_t kSchema = 2;
constexpr std::size_t kMaxRobots = 8;
constexpr std::int64_t kControlNs = 20'000'000, kPlanningNs = 100'000'000;

enum class Code : std::uint8_t {
  NonPlanner, Accepted, CalibrationIgnored, Shape, MixedPlannerModes,
  NotReady, Schema, FleetCount, InvalidIdentity, TimingOrder,
  SourceMismatch, OutsideValidity, JointMismatch, PlanningDeadline
};
inline const char* name(Code value) noexcept {
  switch (value) {
#define PLANNER_NAME(x) case Code::x: return #x
    PLANNER_NAME(NonPlanner); PLANNER_NAME(Accepted); PLANNER_NAME(CalibrationIgnored);
    PLANNER_NAME(Shape); PLANNER_NAME(MixedPlannerModes); PLANNER_NAME(NotReady);
    PLANNER_NAME(Schema); PLANNER_NAME(FleetCount); PLANNER_NAME(InvalidIdentity);
    PLANNER_NAME(TimingOrder); PLANNER_NAME(SourceMismatch); PLANNER_NAME(OutsideValidity);
    PLANNER_NAME(JointMismatch); PLANNER_NAME(PlanningDeadline);
#undef PLANNER_NAME
  }
  return "UnknownPlannerToken";
}

struct Identity {
  std::uint32_t schema = 0, fleet_count = 0;
  std::uint64_t session_generation = 0, job = 0;
  std::int64_t session_barrier_steady_ns = -1, phase_origin_ns = -1;
  std::int64_t planning_source_ns = -1, target_activation_ns = -1, valid_until_ns = -1;
  std::int64_t source_steady_ns = -1, enqueued_steady_ns = -1;
  std::int64_t worker_begin_steady_ns = -1, worker_end_steady_ns = -1;
  std::int64_t result_ready_steady_ns = -1, deadline_steady_ns = -1;
  std::uint64_t configuration_version = 0;
  bool jointly_ready = false;
};
inline bool operator==(const Identity& a, const Identity& b) noexcept {
  return a.schema == b.schema && a.fleet_count == b.fleet_count &&
    a.session_generation == b.session_generation && a.job == b.job &&
    a.session_barrier_steady_ns == b.session_barrier_steady_ns && a.phase_origin_ns == b.phase_origin_ns &&
    a.planning_source_ns == b.planning_source_ns && a.target_activation_ns == b.target_activation_ns &&
    a.valid_until_ns == b.valid_until_ns && a.source_steady_ns == b.source_steady_ns &&
    a.enqueued_steady_ns == b.enqueued_steady_ns && a.worker_begin_steady_ns == b.worker_begin_steady_ns &&
    a.worker_end_steady_ns == b.worker_end_steady_ns && a.result_ready_steady_ns == b.result_ready_steady_ns &&
    a.deadline_steady_ns == b.deadline_steady_ns && a.configuration_version == b.configuration_version &&
    a.jointly_ready == b.jointly_ready;
}

struct CommandView {
  Identity planner{};
  std::int64_t header_ns = -1, source_epoch_ns = -1, publish_steady_ns = -1;
  std::int64_t not_before_ns = -1, hold_until_ns = -1;
  std::uint64_t sequence = 0;
  bool planner_command = false, qualified = false, brake = true;
};
inline Code validate(const CommandView* commands, std::size_t count, std::int64_t source_ns,
                     std::int64_t now_steady_ns, bool calibration_only = false) noexcept {
  // CAL_ONLY retains its own source/apply/guard domain and never consumes this.
  if (calibration_only) return Code::CalibrationIgnored;
  if (!commands || !count || count > kMaxRobots) return Code::Shape;
  const bool planner = commands[0].planner_command;
  for (std::size_t i = 1; i < count; ++i)
    if (commands[i].planner_command != planner) return Code::MixedPlannerModes;
  if (!planner) return Code::NonPlanner;
  const auto& common = commands[0].planner;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& c = commands[i]; const auto& p = c.planner;
    if (c.brake || !c.qualified || !p.jointly_ready) return Code::NotReady;
    if (p.schema != kSchema) return Code::Schema;
    if (p.fleet_count != count) return Code::FleetCount;
    if (!p.session_generation || !p.job || p.session_barrier_steady_ns < 0 || p.phase_origin_ns < 0 ||
        p.planning_source_ns < p.phase_origin_ns || p.target_activation_ns < p.planning_source_ns ||
        p.target_activation_ns - p.planning_source_ns > kPlanningNs ||
        (p.target_activation_ns - p.phase_origin_ns) % kPlanningNs != 0 ||
        p.valid_until_ns < p.target_activation_ns || p.valid_until_ns - p.target_activation_ns != kPlanningNs)
      return Code::InvalidIdentity;
    if (p.source_steady_ns < p.session_barrier_steady_ns || p.enqueued_steady_ns < p.source_steady_ns ||
        p.worker_begin_steady_ns < p.enqueued_steady_ns || p.worker_end_steady_ns < p.worker_begin_steady_ns ||
        p.result_ready_steady_ns < p.worker_end_steady_ns || c.publish_steady_ns < p.result_ready_steady_ns ||
        now_steady_ns < c.publish_steady_ns) return Code::TimingOrder;
    const auto budget = p.target_activation_ns == p.planning_source_ns ? kControlNs :
      p.target_activation_ns - p.planning_source_ns;
    if (p.deadline_steady_ns < p.source_steady_ns || p.deadline_steady_ns - p.source_steady_ns != budget ||
        p.result_ready_steady_ns > p.deadline_steady_ns)
      return Code::PlanningDeadline;
    // The planning deadline admits the immutable result once. Subsequent
    // 20ms held commands keep that real job identity and are each gated by
    // the plugin's current-source 20ms deadline, never by a renewed job.
    if (c.source_epoch_ns != source_ns || c.header_ns != source_ns || source_ns < 0 ||
        c.sequence != static_cast<std::uint64_t>(source_ns / kControlNs + 1)) return Code::SourceMismatch;
    if (source_ns < p.target_activation_ns || source_ns >= p.valid_until_ns ||
        (source_ns - p.target_activation_ns) % kControlNs != 0 || c.not_before_ns < source_ns ||
        c.not_before_ns > std::numeric_limits<std::int64_t>::max() - kControlNs ||
        c.hold_until_ns != c.not_before_ns + kControlNs || c.hold_until_ns > p.valid_until_ns)
      return Code::OutsideValidity;
    if (!(p == common)) return Code::JointMismatch;
  }
  return Code::Accepted;
}

template<class Message> Identity read_identity(const Message& m) noexcept {
  Identity p;
  p.schema = m.planner_identity_schema_version; p.fleet_count = m.planner_fleet_count;
  p.session_generation = m.planner_owner_session_generation;
  p.session_barrier_steady_ns = m.planner_owner_session_barrier_steady_ns;
  p.job = m.planner_job; p.phase_origin_ns = m.planner_phase_origin_ns;
  p.planning_source_ns = m.planner_planning_source_ns; p.target_activation_ns = m.planner_target_activation_ns;
  p.valid_until_ns = m.planner_valid_until_ns; p.source_steady_ns = m.planner_source_steady_ns;
  p.enqueued_steady_ns = m.planner_enqueued_steady_ns; p.worker_begin_steady_ns = m.planner_worker_begin_steady_ns;
  p.worker_end_steady_ns = m.planner_worker_end_steady_ns; p.result_ready_steady_ns = m.planner_result_ready_steady_ns;
  p.deadline_steady_ns = m.planner_deadline_steady_ns; p.configuration_version = m.planner_configuration_version;
  p.jointly_ready = m.planner_jointly_ready;
  return p;
}
template<class Message> void write_identity(Message& m, const Identity& p, bool planner_command) noexcept {
  m.planner_command = planner_command; m.planner_identity_schema_version = p.schema; m.planner_fleet_count = p.fleet_count;
  m.planner_owner_session_generation = p.session_generation;
  m.planner_owner_session_barrier_steady_ns = p.session_barrier_steady_ns;
  m.planner_job = p.job; m.planner_phase_origin_ns = p.phase_origin_ns;
  m.planner_planning_source_ns = p.planning_source_ns; m.planner_target_activation_ns = p.target_activation_ns;
  m.planner_valid_until_ns = p.valid_until_ns; m.planner_source_steady_ns = p.source_steady_ns;
  m.planner_enqueued_steady_ns = p.enqueued_steady_ns; m.planner_worker_begin_steady_ns = p.worker_begin_steady_ns;
  m.planner_worker_end_steady_ns = p.worker_end_steady_ns; m.planner_result_ready_steady_ns = p.result_ready_steady_ns;
  m.planner_deadline_steady_ns = p.deadline_steady_ns; m.planner_configuration_version = p.configuration_version;
  m.planner_jointly_ready = p.jointly_ready;
}
template<class Message> CommandView view(const Message& m) noexcept {
  CommandView c; c.planner = read_identity(m); c.planner_command = m.planner_command;
  c.header_ns = static_cast<std::int64_t>(m.header.stamp.sec) * 1'000'000'000 + m.header.stamp.nanosec;
  c.source_epoch_ns = m.source_epoch_ns; c.sequence = m.sequence; c.publish_steady_ns = m.publish_steady_ns;
  c.not_before_ns = m.not_before_ns; c.hold_until_ns = m.hold_until_ns; c.qualified = m.qualified; c.brake = m.brake;
  return c;
}
}  // namespace amr_interfaces::fleet_planner
