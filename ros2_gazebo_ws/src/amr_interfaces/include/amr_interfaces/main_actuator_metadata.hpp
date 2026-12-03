#pragma once

// Optional MAIN actuator provenance and PRE diagnostics; no control or safety authority.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace amr_interfaces::main_metadata {

constexpr std::size_t kMaxRobots = 8;
constexpr std::size_t kSourceCapacity = 128;
constexpr std::uint32_t kMetadataSchema = 3;
constexpr std::uint8_t kMain = 0, kPreNextIIR = 1;
constexpr std::int64_t kPhysicsStepNs = 1'000'000;
constexpr std::int64_t kControlPeriodNs = 20'000'000;
using Pair = std::array<double, 2>;

// These constants cannot be enabled by metadata, a model version or a test.
struct Authority {
  static constexpr bool model_support_granted = false;
  static constexpr bool command_qualification_granted = false;
  static constexpr bool history_granted = false;
  static constexpr bool independent_gain_supported = false;
  static constexpr bool pointwise_supported = false;
  static constexpr bool finite_supported = false;
};

enum class Code : std::uint8_t {
  Ready, Disabled, Missing, Shape, Scope, Frame, Robot, Epoch, Schema,
  MemoryPhase, MemoryInvalid, ForceGap, ReferenceMissing, ReferencePhase,
  ReferenceEpoch, NonFinite, ActuatorParameter, WallTime, Session,
  CalibrationIdentity, FleetIdentity, CommonSourceWall,
  LastCommand, AuthorityAttempt, PhysicalFault, Duplicate, Conflict,
  Stale, CommandIdentity, SourceNotFound, ApplyIdentity, ApplyInvalid,
  ApplyMemoryMismatch, ApplyReferenceMismatch, DelayRequiresForceChain
};
const char* code_name(Code code) noexcept;

// Allowlist view of PlantSample. It has no pose, state, twist or speed fields.
// Its string_views borrow the immutable received message only during decode.
struct PlantView {
  std::string_view frame_id;
  std::uint64_t plant_model_version = 0;
  std::string_view calibration_session_id, calibration_profile_id;
  std::uint32_t robot_id = 0, fleet_count = 0, schema = 0;
  std::uint64_t session_generation = 0, last_command_sequence = 0;
  std::int64_t epoch_ns = -1, sample_steady_ns = -1, source_steady_ns = -1;
  std::int64_t session_barrier_steady_ns = -1;
  std::int64_t last_force_epoch_ns = -1, next_force_epoch_ns = -1, next_force_dt_ns = 0;
  std::int64_t reference_pre_epoch_ns = -1, last_command_source_epoch_ns = -1;
  std::uint8_t execution_scope = kMain, memory_phase = 0, reference_pre_phase = 0;
  bool memory_valid = false, reference_pre_valid = false;
  Pair motor_memory_pre_nm{}, servo_reference_pre{};
  Pair last_desired_torque_nm{}, last_joint_torque_nm{};
  Pair last_raw_request{}, last_unclipped_raw_request{}, wheel_effort_limit_nm{};
  std::array<bool, 2> last_raw_saturated{}, last_wheel_saturated{};
  double motor_time_constant_s = 0, next_iir_beta = 0;
  double assembled_mass_kg = 0, assembled_yaw_inertia_kg_m2 = 0;
  double wheel_radius_m = 0, wheel_separation_m = 0;
  bool independent_gain_supported = false, pointwise_supported = false, finite_supported = false;
  bool physical_fault = false, measurement_gap = false;
};

// Caller-owned fixed storage. No geometry is carried into this structure.
struct Metadata {
  std::uint64_t model_version = 0;
  std::uint32_t robot_id = 0, fleet_count = 0;
  std::uint64_t session_generation = 0, last_command_sequence = 0;
  std::int64_t epoch_ns = -1, sample_steady_ns = -1, source_steady_ns = -1;
  std::int64_t session_barrier_steady_ns = -1;
  std::int64_t last_force_epoch_ns = -1, next_force_epoch_ns = -1, next_force_dt_ns = 0;
  std::int64_t reference_pre_epoch_ns = -1, last_command_source_epoch_ns = -1;
  Pair motor_memory_pre_nm{}, servo_reference_pre{};
  Pair last_desired_torque_nm{}, last_joint_torque_nm{};
  Pair last_raw_request{}, last_unclipped_raw_request{}, wheel_effort_limit_nm{};
  std::array<bool, 2> last_raw_saturated{}, last_wheel_saturated{};
  double motor_time_constant_s = 0, next_iir_beta = 0;
  double assembled_mass_kg = 0, assembled_yaw_inertia_kg_m2 = 0;
  double wheel_radius_m = 0, wheel_separation_m = 0;
  std::uint8_t memory_phase = 0, reference_pre_phase = 0;
  bool memory_valid = false, reference_pre_valid = false, ready = false;
};

struct SessionExpectation {
  // Plant lifecycle identity, never NativeSafetyNode::session_generation_.
  bool present = false;
  std::uint64_t generation = 0;
  std::int64_t barrier_steady_ns = -1;
};
struct DecodePolicy {
  std::size_t fleet_count = 0;
  bool enabled = false;
  bool synchronous_common_source = true;
  std::array<SessionExpectation, kMaxRobots> expected_plant_sessions{};
};
struct FleetMetadata {
  std::array<Metadata, kMaxRobots> robots{};
  std::size_t count = 0;
  std::int64_t epoch_ns = -1;
  Code code = Code::Missing;
  bool ready = false;
};

Code decode_one(const PlantView& sample, std::size_t expected_count,
                std::int64_t observation_epoch_ns, const SessionExpectation& expected,
                Metadata& output) noexcept;
Code decode_fleet(const PlantView* samples, std::size_t sample_count,
                  std::int64_t observation_epoch_ns, const DecodePolicy& policy,
                  FleetMetadata& output) noexcept;
bool same_metadata(const Metadata& a, const Metadata& b) noexcept;

enum class CaptureStage : std::uint8_t { BeforeApplyAndIntegration, AfterIntegration };
struct ReferenceCapture {
  std::int64_t epoch_ns = -1;
  Pair reference{};
  std::uint8_t phase = 0;
  bool valid = false;
};
ReferenceCapture capture_pre_reference(std::int64_t epoch_ns, const Pair& real_reference,
                                      bool contiguous_force_step, CaptureStage stage) noexcept;

// Every ordinary command binds a source packet; this does not qualify a command.
struct CommandMetadata {
  bool present = false;
  std::uint32_t robot_id = 0, fleet_count = 0, schema = 0;
  std::uint64_t model_version = 0;
  std::uint64_t session_generation = 0, last_command_sequence = 0;
  std::int64_t plant_epoch_ns = -1, session_barrier_steady_ns = -1;
  std::int64_t last_force_epoch_ns = -1, reference_pre_epoch_ns = -1;
  std::int64_t last_command_source_epoch_ns = -1;
  std::uint8_t memory_phase = 0, reference_pre_phase = 0;
  bool reference_pre_valid = false;
  Pair motor_memory_pre_nm{}, servo_reference_pre{};
};
struct CommandIdentity {
  // Frame/topic robot id supplied by the native/plugin caller.
  std::uint32_t robot_id = 0, fleet_count = 0;
  std::int64_t header_epoch_ns = -1, source_epoch_ns = -1;
  std::uint64_t sequence = 0;
  std::int64_t publish_steady_ns = -1;
};
CommandMetadata bind_command_metadata(const FleetMetadata& fleet, std::size_t robot_id) noexcept;
bool command_matches_source(const CommandIdentity& identity, const CommandMetadata& command,
                            const Metadata& source) noexcept;

// Plugin-owned ring. record() takes a value copy before any same-epoch apply.
// Explicit lifecycle reset clears the ring and does not reset any core history.
class SourceRing {
public:
  void reset() noexcept;
  Code record(const Metadata& source) noexcept;
  const Metadata* find(const CommandMetadata& command) const noexcept;
private:
  std::array<Metadata, kSourceCapacity> entries_{};
  std::int64_t last_epoch_ns_ = -1;
  SessionExpectation session_{};
  std::uint32_t robot_id_ = static_cast<std::uint32_t>(kMaxRobots), fleet_count_ = 0;
  std::uint64_t model_version_ = 0;
};

struct ApplyBinding {
  Code code = Code::Missing;
  bool source_packet_bound = false;
  bool actual_pre_recorded = false;
  bool model_version_present = false;
  bool source_apply_memory_bound = false;
  bool source_apply_reference_pre_equal = false;
  bool apply_reference_reset_observed = false;
  std::int64_t source_epoch_ns = -1, apply_epoch_ns = -1;
  std::int64_t apply_last_force_epoch_ns = -1;
  Pair source_motor_memory_pre_nm{}, apply_motor_memory_pre_nm{};
  Pair source_servo_reference_pre{}, apply_servo_reference_pre{};
  Pair apply_servo_reference_initial{};
};
ApplyBinding bind_actual_apply(const CommandIdentity& identity, const CommandMetadata& command,
                              const SourceRing& sources, const Metadata& actual_pre,
                              bool brake, const Pair& actual_apply_speed,
                              const Pair& original_reference_after_apply_reset) noexcept;

// ROS-compatible templates deliberately read no direct PlantSample kinematics.
template<class PlantMessage>
PlantView plant_view(const PlantMessage& sample) noexcept {
  PlantView v;
  v.frame_id = sample.header.frame_id;
  v.epoch_ns = static_cast<std::int64_t>(sample.header.stamp.sec) * 1'000'000'000 + sample.header.stamp.nanosec;
  v.robot_id = sample.robot_id; v.fleet_count = sample.fleet_count;
  v.schema = sample.actuator_metadata_schema_version;
  v.session_generation = sample.session_generation;
  v.sample_steady_ns = sample.sample_steady_ns; v.source_steady_ns = sample.source_steady_ns;
  v.session_barrier_steady_ns = sample.session_barrier_steady_ns;
  v.plant_model_version = sample.plant_model_version;
  v.calibration_session_id = sample.calibration_session_id; v.calibration_profile_id = sample.calibration_profile_id;
  v.execution_scope = sample.execution_scope; v.memory_phase = sample.memory_phase;
  v.memory_valid = sample.memory_valid; v.last_force_epoch_ns = sample.memory_last_force_epoch_ns;
  v.next_force_epoch_ns = sample.next_force_epoch_ns; v.next_force_dt_ns = sample.next_force_dt_ns;
  v.motor_memory_pre_nm = sample.motor_memory_pre_nm;
  v.reference_pre_valid = sample.reference_pre_valid; v.reference_pre_phase = sample.reference_pre_phase;
  v.reference_pre_epoch_ns = sample.reference_pre_epoch_ns; v.servo_reference_pre = sample.servo_reference_pre;
  v.last_desired_torque_nm = sample.last_desired_torque_nm; v.last_joint_torque_nm = sample.last_joint_torque_nm;
  v.last_raw_request = sample.last_raw_request; v.last_unclipped_raw_request = sample.last_unclipped_raw_request;
  v.last_raw_saturated = sample.last_raw_saturated; v.last_wheel_saturated = sample.last_wheel_saturated;
  v.last_command_sequence = sample.last_command_sequence;
  v.last_command_source_epoch_ns = sample.last_command_source_epoch_ns;
  v.motor_time_constant_s = sample.motor_time_constant_s; v.next_iir_beta = sample.next_iir_beta;
  v.assembled_mass_kg = sample.assembled_mass_kg; v.assembled_yaw_inertia_kg_m2 = sample.assembled_yaw_inertia_kg_m2;
  v.wheel_radius_m = sample.wheel_radius_m; v.wheel_separation_m = sample.wheel_separation_m;
  v.wheel_effort_limit_nm = sample.wheel_effort_limit_nm;
  v.independent_gain_supported = sample.independent_gain_supported;
  v.pointwise_supported = sample.pointwise_supported; v.finite_supported = sample.finite_supported;
  v.physical_fault = sample.physical_fault; v.measurement_gap = sample.measurement_gap;
  return v;
}

// No acceleration/raw/qualified/history/timing/execution_scope field is touched.
template<class NetCommandMessage>
void write_command_metadata(NetCommandMessage& out, const CommandMetadata& m) {
  out.source_actuator_metadata_present = m.present;
  out.source_actuator_metadata_schema_version = m.schema;
  out.plant_model_version = m.model_version;
  out.plant_session_generation = m.session_generation;
  out.source_plant_epoch_ns = m.plant_epoch_ns;
  out.source_memory_last_force_epoch_ns = m.last_force_epoch_ns;
  out.source_memory_phase = m.memory_phase;
  out.source_motor_memory_pre_nm = m.motor_memory_pre_nm;
  out.source_session_barrier_steady_ns = m.session_barrier_steady_ns;
  out.source_reference_pre_valid = m.reference_pre_valid;
  out.source_reference_pre_phase = m.reference_pre_phase;
  out.source_reference_pre_epoch_ns = m.reference_pre_epoch_ns;
  out.source_servo_reference_pre = m.servo_reference_pre;
  out.source_last_command_sequence = m.last_command_sequence;
  out.source_last_command_source_epoch_ns = m.last_command_source_epoch_ns;
}

template<class NetCommandMessage>
CommandMetadata read_command_metadata(const NetCommandMessage& in, std::uint32_t robot_id,
                                     std::uint32_t fleet_count) noexcept {
  CommandMetadata m;
  m.present = in.source_actuator_metadata_present;
  m.schema = in.source_actuator_metadata_schema_version; m.robot_id = robot_id; m.fleet_count = fleet_count;
  m.model_version = in.plant_model_version;
  m.session_generation = in.plant_session_generation; m.plant_epoch_ns = in.source_plant_epoch_ns;
  m.last_force_epoch_ns = in.source_memory_last_force_epoch_ns; m.memory_phase = in.source_memory_phase;
  m.motor_memory_pre_nm = in.source_motor_memory_pre_nm;
  m.session_barrier_steady_ns = in.source_session_barrier_steady_ns;
  m.reference_pre_valid = in.source_reference_pre_valid; m.reference_pre_phase = in.source_reference_pre_phase;
  m.reference_pre_epoch_ns = in.source_reference_pre_epoch_ns; m.servo_reference_pre = in.source_servo_reference_pre;
  m.last_command_sequence = in.source_last_command_sequence;
  m.last_command_source_epoch_ns = in.source_last_command_source_epoch_ns;
  return m;
}

template<class PlantMessage>
void write_pre_reference(PlantMessage& out, const ReferenceCapture& pre) noexcept {
  out.actuator_metadata_schema_version = kMetadataSchema;
  out.reference_pre_phase = pre.phase; out.reference_pre_valid = pre.valid;
  out.reference_pre_epoch_ns = pre.epoch_ns; out.servo_reference_pre = pre.reference;
}


namespace detail {
inline bool finite(const Pair& p) noexcept { return std::isfinite(p[0]) && std::isfinite(p[1]); }
inline bool same_session(const Metadata& a, const Metadata& b) noexcept {
  return a.session_generation == b.session_generation &&
    a.session_barrier_steady_ns == b.session_barrier_steady_ns;
}
inline bool valid_actual_pre(const Metadata& m) noexcept {
  return m.ready && m.memory_valid && m.reference_pre_valid &&
    m.memory_phase == kPreNextIIR && m.reference_pre_phase == kPreNextIIR &&
    m.epoch_ns >= kPhysicsStepNs && m.last_force_epoch_ns == m.epoch_ns - kPhysicsStepNs &&
    m.next_force_epoch_ns == m.epoch_ns && m.next_force_dt_ns == kPhysicsStepNs &&
    m.reference_pre_epoch_ns == m.epoch_ns && finite(m.motor_memory_pre_nm) && finite(m.servo_reference_pre);
}
}  // namespace detail

inline const char* code_name(Code code) noexcept {
  switch (code) {
#define NAME(x) case Code::x: return #x
    NAME(Ready); NAME(Disabled); NAME(Missing); NAME(Shape); NAME(Scope); NAME(Frame);
    NAME(Robot); NAME(Epoch); NAME(Schema); NAME(MemoryPhase); NAME(MemoryInvalid);
    NAME(ForceGap); NAME(ReferenceMissing); NAME(ReferencePhase); NAME(ReferenceEpoch);
    NAME(NonFinite); NAME(ActuatorParameter); NAME(WallTime); NAME(Session);
    NAME(CalibrationIdentity); NAME(FleetIdentity); NAME(CommonSourceWall);
    NAME(LastCommand); NAME(AuthorityAttempt); NAME(PhysicalFault); NAME(Duplicate);
    NAME(Conflict); NAME(Stale); NAME(CommandIdentity); NAME(SourceNotFound);
    NAME(ApplyIdentity); NAME(ApplyInvalid); NAME(ApplyMemoryMismatch);
    NAME(ApplyReferenceMismatch); NAME(DelayRequiresForceChain);
#undef NAME
  }
  return "Unknown";
}

inline Code decode_one(const PlantView& s, std::size_t expected_count, std::int64_t epoch,
                const SessionExpectation& expected, Metadata& out) noexcept {
  out = Metadata{};
  if (expected_count == 0 || expected_count > kMaxRobots || s.fleet_count != expected_count) return Code::Shape;
  if (s.execution_scope != kMain) return Code::Scope;
  if (s.frame_id != "world") return Code::Frame;
  if (s.robot_id >= expected_count) return Code::Robot;
  if (epoch < kPhysicsStepNs || epoch % kControlPeriodNs != 0 || s.epoch_ns != epoch || s.next_force_epoch_ns != epoch)
    return Code::Epoch;
  if (s.schema != kMetadataSchema) return Code::Schema;
  if (s.memory_phase != kPreNextIIR) return Code::MemoryPhase;
  if (!s.memory_valid) return Code::MemoryInvalid;
  if (s.last_force_epoch_ns != epoch - kPhysicsStepNs || s.next_force_dt_ns != kPhysicsStepNs) return Code::ForceGap;
  if (!s.reference_pre_valid) return Code::ReferenceMissing;
  if (s.reference_pre_phase != kPreNextIIR) return Code::ReferencePhase;
  if (s.reference_pre_epoch_ns != epoch) return Code::ReferenceEpoch;
  if (!detail::finite(s.motor_memory_pre_nm) || !detail::finite(s.servo_reference_pre) || !detail::finite(s.last_desired_torque_nm) ||
      !detail::finite(s.last_joint_torque_nm) || !detail::finite(s.last_raw_request) || !detail::finite(s.last_unclipped_raw_request)) return Code::NonFinite;
  if (!std::isfinite(s.motor_time_constant_s) || s.motor_time_constant_s < 0 ||
      !std::isfinite(s.next_iir_beta) || s.next_iir_beta <= 0 || s.next_iir_beta > 1 ||
      !std::isfinite(s.assembled_mass_kg) || s.assembled_mass_kg <= 0 ||
      !std::isfinite(s.assembled_yaw_inertia_kg_m2) || s.assembled_yaw_inertia_kg_m2 <= 0 ||
      !std::isfinite(s.wheel_radius_m) || s.wheel_radius_m <= 0 ||
      !std::isfinite(s.wheel_separation_m) || s.wheel_separation_m <= 0 ||
      !detail::finite(s.wheel_effort_limit_nm) || s.wheel_effort_limit_nm[0] <= 0 || s.wheel_effort_limit_nm[1] <= 0)
    return Code::ActuatorParameter;
  if (s.sample_steady_ns < 0 || s.source_steady_ns < s.sample_steady_ns ||
      s.session_barrier_steady_ns < 0 || s.source_steady_ns < s.session_barrier_steady_ns) return Code::WallTime;
  if (expected.present && (s.session_generation != expected.generation ||
      s.session_barrier_steady_ns != expected.barrier_steady_ns)) return Code::Session;
  if (!s.calibration_session_id.empty() || !s.calibration_profile_id.empty()) return Code::CalibrationIdentity;
  out.model_version = s.plant_model_version;
  if (s.last_command_sequence == 0) {
    if (s.last_command_source_epoch_ns != -1) return Code::LastCommand;
  } else if (s.last_command_source_epoch_ns < 0 || s.last_command_source_epoch_ns >= epoch ||
      s.last_command_source_epoch_ns % kControlPeriodNs != 0 ||
      s.last_command_sequence != static_cast<std::uint64_t>(s.last_command_source_epoch_ns / kControlPeriodNs + 1))
    return Code::LastCommand;
  if (s.independent_gain_supported || s.pointwise_supported || s.finite_supported) return Code::AuthorityAttempt;
  if (s.physical_fault || s.measurement_gap) return Code::PhysicalFault;
  out.robot_id = s.robot_id; out.fleet_count = s.fleet_count; out.session_generation = s.session_generation;
  out.last_command_sequence = s.last_command_sequence; out.last_command_source_epoch_ns = s.last_command_source_epoch_ns;
  out.epoch_ns = epoch; out.sample_steady_ns = s.sample_steady_ns; out.source_steady_ns = s.source_steady_ns;
  out.session_barrier_steady_ns = s.session_barrier_steady_ns;
  out.last_force_epoch_ns = s.last_force_epoch_ns; out.next_force_epoch_ns = s.next_force_epoch_ns; out.next_force_dt_ns = s.next_force_dt_ns;
  out.reference_pre_epoch_ns = s.reference_pre_epoch_ns;
  out.motor_memory_pre_nm = s.motor_memory_pre_nm; out.servo_reference_pre = s.servo_reference_pre;
  out.last_desired_torque_nm = s.last_desired_torque_nm; out.last_joint_torque_nm = s.last_joint_torque_nm;
  out.last_raw_request = s.last_raw_request; out.last_unclipped_raw_request = s.last_unclipped_raw_request;
  out.last_raw_saturated = s.last_raw_saturated; out.last_wheel_saturated = s.last_wheel_saturated;
  out.motor_time_constant_s = s.motor_time_constant_s; out.next_iir_beta = s.next_iir_beta;
  out.assembled_mass_kg = s.assembled_mass_kg; out.assembled_yaw_inertia_kg_m2 = s.assembled_yaw_inertia_kg_m2;
  out.wheel_radius_m = s.wheel_radius_m; out.wheel_separation_m = s.wheel_separation_m; out.wheel_effort_limit_nm = s.wheel_effort_limit_nm;
  out.memory_phase = s.memory_phase; out.memory_valid = s.memory_valid;
  out.reference_pre_phase = s.reference_pre_phase; out.reference_pre_valid = s.reference_pre_valid;
  out.ready = true;
  return Code::Ready;
}

inline Code decode_fleet(const PlantView* samples, std::size_t sample_count, std::int64_t epoch,
                  const DecodePolicy& policy, FleetMetadata& out) noexcept {
  out = FleetMetadata{};
  const auto refuse = [&out](Code code) { out = FleetMetadata{}; out.code = code; return code; };
  if (!policy.enabled) return refuse(Code::Disabled);
  if (!samples || sample_count == 0) return refuse(Code::Missing);
  if (sample_count != policy.fleet_count || !policy.fleet_count || policy.fleet_count > kMaxRobots) return refuse(Code::Shape);
  std::array<bool, kMaxRobots> seen{};
  for (std::size_t i = 0; i < sample_count; ++i) {
    const auto& s = samples[i];
    if (s.robot_id >= policy.fleet_count) return refuse(Code::Robot);
    if (seen[s.robot_id]) return refuse(Code::Duplicate);
    const Code code = decode_one(s, policy.fleet_count, epoch, policy.expected_plant_sessions[s.robot_id], out.robots[s.robot_id]);
    if (code != Code::Ready) return refuse(code);
    seen[s.robot_id] = true;
  }
  const auto& first = out.robots[0];
  for (std::size_t i = 1; i < sample_count; ++i) {
    if (!(first.model_version == out.robots[i].model_version)) return refuse(Code::FleetIdentity);
    if (policy.synchronous_common_source && (first.source_steady_ns != out.robots[i].source_steady_ns ||
        first.session_barrier_steady_ns != out.robots[i].session_barrier_steady_ns)) return refuse(Code::CommonSourceWall);
  }
  out.count = sample_count; out.epoch_ns = epoch; out.code = Code::Ready; out.ready = true;
  return Code::Ready;
}

inline bool same_metadata(const Metadata& a, const Metadata& b) noexcept {
  return a.model_version == b.model_version && a.robot_id == b.robot_id && a.fleet_count == b.fleet_count &&
    detail::same_session(a, b) && a.epoch_ns == b.epoch_ns && a.sample_steady_ns == b.sample_steady_ns &&
    a.source_steady_ns == b.source_steady_ns && a.last_force_epoch_ns == b.last_force_epoch_ns &&
    a.next_force_epoch_ns == b.next_force_epoch_ns && a.next_force_dt_ns == b.next_force_dt_ns &&
    a.reference_pre_epoch_ns == b.reference_pre_epoch_ns && a.motor_memory_pre_nm == b.motor_memory_pre_nm &&
    a.servo_reference_pre == b.servo_reference_pre && a.last_command_sequence == b.last_command_sequence &&
    a.last_command_source_epoch_ns == b.last_command_source_epoch_ns &&
    a.last_desired_torque_nm == b.last_desired_torque_nm && a.last_joint_torque_nm == b.last_joint_torque_nm &&
    a.last_raw_request == b.last_raw_request && a.last_unclipped_raw_request == b.last_unclipped_raw_request &&
    a.last_raw_saturated == b.last_raw_saturated && a.last_wheel_saturated == b.last_wheel_saturated &&
    a.motor_time_constant_s == b.motor_time_constant_s && a.next_iir_beta == b.next_iir_beta &&
    a.assembled_mass_kg == b.assembled_mass_kg && a.assembled_yaw_inertia_kg_m2 == b.assembled_yaw_inertia_kg_m2 &&
    a.wheel_radius_m == b.wheel_radius_m && a.wheel_separation_m == b.wheel_separation_m &&
    a.wheel_effort_limit_nm == b.wheel_effort_limit_nm && a.memory_phase == b.memory_phase &&
    a.reference_pre_phase == b.reference_pre_phase && a.memory_valid == b.memory_valid &&
    a.reference_pre_valid == b.reference_pre_valid && a.ready == b.ready;
}

inline ReferenceCapture capture_pre_reference(std::int64_t epoch, const Pair& real_reference,
                                      bool contiguous_force_step, CaptureStage stage) noexcept {
  ReferenceCapture result;
  result.epoch_ns = epoch; result.reference = real_reference;
  if (stage == CaptureStage::BeforeApplyAndIntegration) result.phase = kPreNextIIR;
  result.valid = result.phase == kPreNextIIR && epoch >= kPhysicsStepNs && contiguous_force_step && detail::finite(real_reference);
  return result;
}

inline CommandMetadata bind_command_metadata(const FleetMetadata& fleet, std::size_t id) noexcept {
  CommandMetadata result;
  if (!fleet.ready || id >= fleet.count || id >= kMaxRobots || !fleet.robots[id].ready) return result;
  const auto& m = fleet.robots[id];
  result.present = true; result.schema = kMetadataSchema; result.robot_id = m.robot_id; result.fleet_count = m.fleet_count;
  result.model_version = m.model_version; result.session_generation = m.session_generation;
  result.plant_epoch_ns = m.epoch_ns; result.session_barrier_steady_ns = m.session_barrier_steady_ns;
  result.last_force_epoch_ns = m.last_force_epoch_ns; result.motor_memory_pre_nm = m.motor_memory_pre_nm;
  result.memory_phase = m.memory_phase; result.reference_pre_phase = m.reference_pre_phase;
  result.reference_pre_valid = m.reference_pre_valid; result.reference_pre_epoch_ns = m.reference_pre_epoch_ns;
  result.servo_reference_pre = m.servo_reference_pre; result.last_command_sequence = m.last_command_sequence;
  result.last_command_source_epoch_ns = m.last_command_source_epoch_ns;
  return result;
}

inline bool command_matches_source(const CommandIdentity& i, const CommandMetadata& c, const Metadata& s) noexcept {
  return c.present && c.schema == kMetadataSchema && detail::valid_actual_pre(s) &&
    i.robot_id == s.robot_id && i.fleet_count == s.fleet_count && c.robot_id == s.robot_id && c.fleet_count == s.fleet_count &&
    i.source_epoch_ns == s.epoch_ns && i.header_epoch_ns == i.source_epoch_ns &&
    i.sequence == static_cast<std::uint64_t>(s.epoch_ns / kControlPeriodNs + 1) && i.publish_steady_ns >= s.source_steady_ns &&
    c.plant_epoch_ns == s.epoch_ns && c.model_version == s.model_version && c.session_generation == s.session_generation &&
    c.session_barrier_steady_ns == s.session_barrier_steady_ns && c.memory_phase == s.memory_phase &&
    c.last_force_epoch_ns == s.last_force_epoch_ns && c.motor_memory_pre_nm == s.motor_memory_pre_nm &&
    c.reference_pre_phase == s.reference_pre_phase && c.reference_pre_valid &&
    c.reference_pre_epoch_ns == s.reference_pre_epoch_ns && c.servo_reference_pre == s.servo_reference_pre &&
    c.last_command_sequence == s.last_command_sequence && c.last_command_source_epoch_ns == s.last_command_source_epoch_ns;
}

inline void SourceRing::reset() noexcept {
  entries_.fill(Metadata{}); last_epoch_ns_ = -1; session_ = SessionExpectation{};
  robot_id_ = static_cast<std::uint32_t>(kMaxRobots); fleet_count_ = 0; model_version_ = 0;
}
inline Code SourceRing::record(const Metadata& s) noexcept {
  if (!detail::valid_actual_pre(s) || s.epoch_ns % kControlPeriodNs != 0) return Code::ApplyInvalid;
  if (session_.present && (session_.generation != s.session_generation || session_.barrier_steady_ns != s.session_barrier_steady_ns)) return Code::Session;
  if (session_.present && s.robot_id != robot_id_) return Code::Robot;
  if (session_.present && (s.fleet_count != fleet_count_ || !(s.model_version == model_version_))) return Code::FleetIdentity;
  auto& slot = entries_[static_cast<std::uint64_t>(s.epoch_ns / kControlPeriodNs) % kSourceCapacity];
  if (slot.ready && slot.epoch_ns == s.epoch_ns) return same_metadata(slot, s) ? Code::Duplicate : Code::Conflict;
  if (s.epoch_ns <= last_epoch_ns_) return Code::Stale;
  slot = s; last_epoch_ns_ = s.epoch_ns;
  session_ = {true, s.session_generation, s.session_barrier_steady_ns};
  robot_id_ = s.robot_id; fleet_count_ = s.fleet_count; model_version_ = s.model_version;
  return Code::Ready;
}
inline const Metadata* SourceRing::find(const CommandMetadata& c) const noexcept {
  if (!c.present || c.plant_epoch_ns < kPhysicsStepNs || c.plant_epoch_ns % kControlPeriodNs != 0) return nullptr;
  const auto& s = entries_[static_cast<std::uint64_t>(c.plant_epoch_ns / kControlPeriodNs) % kSourceCapacity];
  return s.ready && s.epoch_ns == c.plant_epoch_ns && s.robot_id == c.robot_id && s.fleet_count == c.fleet_count &&
    s.session_generation == c.session_generation && s.session_barrier_steady_ns == c.session_barrier_steady_ns ? &s : nullptr;
}

inline ApplyBinding bind_actual_apply(const CommandIdentity& identity, const CommandMetadata& command,
                              const SourceRing& sources, const Metadata& actual,
                              bool brake, const Pair& actual_speed, const Pair& reset_reference) noexcept {
  ApplyBinding r;
  r.source_epoch_ns = identity.source_epoch_ns; r.apply_epoch_ns = actual.epoch_ns;
  r.apply_servo_reference_initial = reset_reference;
  // Observe the unchanged assignment. Never perform that assignment here.
  r.apply_reference_reset_observed = detail::finite(actual_speed) && detail::finite(reset_reference) &&
    reset_reference == (brake ? Pair{} : actual_speed);
  const auto* source = sources.find(command);
  if (!source) { r.code = Code::SourceNotFound; return r; }
  if (!command_matches_source(identity, command, *source)) { r.code = Code::CommandIdentity; return r; }
  r.source_packet_bound = true; r.model_version_present = source->model_version != 0;
  r.source_motor_memory_pre_nm = source->motor_memory_pre_nm; r.source_servo_reference_pre = source->servo_reference_pre;
  if (!detail::valid_actual_pre(actual)) { r.code = Code::ApplyInvalid; return r; }
  r.actual_pre_recorded = true; r.apply_last_force_epoch_ns = actual.last_force_epoch_ns;
  r.apply_motor_memory_pre_nm = actual.motor_memory_pre_nm; r.apply_servo_reference_pre = actual.servo_reference_pre;
  if (source->robot_id != actual.robot_id || source->fleet_count != actual.fleet_count ||
      !detail::same_session(*source, actual) || !(source->model_version == actual.model_version)) { r.code = Code::ApplyIdentity; return r; }
  if (actual.epoch_ns != source->epoch_ns) { r.code = Code::DelayRequiresForceChain; return r; }
  const bool same_memory = source->last_force_epoch_ns == actual.last_force_epoch_ns &&
    source->next_force_dt_ns == actual.next_force_dt_ns && source->motor_memory_pre_nm == actual.motor_memory_pre_nm;
  r.source_apply_reference_pre_equal = source->servo_reference_pre == actual.servo_reference_pre &&
    source->last_command_sequence == actual.last_command_sequence &&
    source->last_command_source_epoch_ns == actual.last_command_source_epoch_ns;
  // An unavailable model version cannot bind physical source/apply identity.
  r.source_apply_memory_bound = r.model_version_present && same_memory && r.source_apply_reference_pre_equal;
  r.code = !same_memory ? Code::ApplyMemoryMismatch : !r.source_apply_reference_pre_equal ? Code::ApplyReferenceMismatch : Code::Ready;
  return r;
}


}  // namespace amr_interfaces::main_metadata
