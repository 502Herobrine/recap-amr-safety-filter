#include <amr_interfaces/main_actuator_metadata.hpp>
#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

static std::atomic<std::size_t> allocation_count{0};
void* operator new(std::size_t size) {
  allocation_count.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace m = amr_interfaces::main_metadata;
constexpr std::int64_t E = 660'000'000;
constexpr std::uint64_t version_a = 1, version_b = 2;

void require(bool condition, const char* reason) {
  if (!condition) throw std::runtime_error(reason);
}
bool no_authority() {
  return !m::Authority::model_support_granted && !m::Authority::command_qualification_granted &&
    !m::Authority::history_granted && !m::Authority::independent_gain_supported &&
    !m::Authority::pointwise_supported && !m::Authority::finite_supported;
}
static_assert(!m::Authority::model_support_granted && !m::Authority::command_qualification_granted &&
              !m::Authority::history_granted && !m::Authority::pointwise_supported && !m::Authority::finite_supported);

// Synthetic metadata fixture, not an original physics row or calibrated model.
m::PlantView sample(std::uint32_t id = 0, std::int64_t epoch = E, bool known_model = true) {
  m::PlantView s;
  s.frame_id = "world"; s.plant_model_version = known_model ? version_a : 0;
  s.robot_id = id; s.fleet_count = 2; s.schema = m::kMetadataSchema;
  s.session_generation = 3; s.session_barrier_steady_ns = 10'000;
  s.epoch_ns = epoch; s.sample_steady_ns = 15'000 + id; s.source_steady_ns = 20'000;
  s.memory_phase = m::kPreNextIIR; s.memory_valid = true;
  s.last_force_epoch_ns = epoch - m::kPhysicsStepNs; s.next_force_epoch_ns = epoch; s.next_force_dt_ns = m::kPhysicsStepNs;
  s.reference_pre_valid = true; s.reference_pre_phase = m::kPreNextIIR; s.reference_pre_epoch_ns = epoch;
  s.motor_memory_pre_nm = {0.90000000000000002, 0.91000000000000003};
  s.servo_reference_pre = {0.0007, -0.0003};
  s.last_desired_torque_nm = {3.2, 3.1}; s.last_joint_torque_nm = s.motor_memory_pre_nm;
  s.last_raw_request = {1.05, -0.01}; s.last_unclipped_raw_request = s.last_raw_request;
  s.last_command_source_epoch_ns = epoch - m::kControlPeriodNs;
  s.last_command_sequence = static_cast<std::uint64_t>(s.last_command_source_epoch_ns / m::kControlPeriodNs + 1);
  s.motor_time_constant_s = 0.02; s.next_iir_beta = -std::expm1(-0.001 / 0.02);
  s.assembled_mass_kg = 50.200000000000003; s.assembled_yaw_inertia_kg_m2 = 5.5917460000000005;
  s.wheel_radius_m = 0.12; s.wheel_separation_m = 0.48; s.wheel_effort_limit_nm = {20, 20};
  return s;
}
m::DecodePolicy policy() {
  m::DecodePolicy p; p.enabled = true; p.fleet_count = 2;
  p.expected_plant_sessions[0] = p.expected_plant_sessions[1] = {true, 3, 10'000};
  return p;
}
m::FleetMetadata fleet(bool known_model = true, std::int64_t epoch = E) {
  std::array<m::PlantView, 2> rows{sample(0, epoch, known_model), sample(1, epoch, known_model)};
  m::FleetMetadata f;
  require(m::decode_fleet(rows.data(), rows.size(), epoch, policy(), f) == m::Code::Ready, "valid fixture decode");
  return f;
}
m::CommandIdentity command_identity(std::int64_t epoch = E) {
  return {0, 2, epoch, epoch, static_cast<std::uint64_t>(epoch / m::kControlPeriodNs + 1), 21'000};
}

struct Header {
  struct Stamp { std::int32_t sec = 0; std::uint32_t nanosec = 0; } stamp;
  std::string frame_id = "world";
};
struct PlantStub {
  Header header;
  std::uint32_t robot_id = 0, fleet_count = 2, actuator_metadata_schema_version = 3;
  std::uint64_t session_generation = 3, last_command_sequence = 33;
  std::int64_t sample_steady_ns = 15'000, source_steady_ns = 20'000, session_barrier_steady_ns = 10'000;
  std::uint64_t plant_model_version = version_a;
  std::string calibration_session_id, calibration_profile_id;
  std::uint8_t execution_scope = 0, memory_phase = 1, reference_pre_phase = 1;
  bool memory_valid = true, reference_pre_valid = true;
  std::int64_t memory_last_force_epoch_ns = E - 1'000'000, next_force_epoch_ns = E, next_force_dt_ns = 1'000'000;
  std::int64_t reference_pre_epoch_ns = E, last_command_source_epoch_ns = E - 20'000'000;
  m::Pair motor_memory_pre_nm{0.9, 0.91}, servo_reference_pre{0.0007, -0.0003};
  m::Pair last_desired_torque_nm{3.2, 3.1}, last_joint_torque_nm{0.9, 0.91};
  m::Pair last_raw_request{1.05, -0.01}, last_unclipped_raw_request{1.05, -0.01};
  std::array<bool, 2> last_raw_saturated{}, last_wheel_saturated{};
  double motor_time_constant_s = .02, next_iir_beta = -std::expm1(-.001 / .02);
  double assembled_mass_kg = 50.200000000000003, assembled_yaw_inertia_kg_m2 = 5.5917460000000005;
  double wheel_radius_m = .12, wheel_separation_m = .48;
  m::Pair wheel_effort_limit_nm{20, 20};
  bool independent_gain_supported = false, pointwise_supported = false, finite_supported = false;
  bool physical_fault = false, measurement_gap = false;
  // Compile-time poison: any attempt to index true geometry fails to compile.
  struct ForbiddenGeometry { double operator[](std::size_t) const = delete; } state, pose_se3, raw_world_twist, raw_relative_twist;
};
struct CommandStub {
  Header header;
  m::Pair acceleration{1.05, -0.0}, raw_control{1.0500000000000003, -0.0};
  bool brake = false, qualified = false;
  std::int64_t history_epoch = -1;
  std::uint64_t sequence = 34;
  std::int64_t source_epoch_ns = E, receipt_ns = E, receipt_steady_ns = 20'500;
  std::int64_t publish_ns = E, publish_steady_ns = 21'000;
  std::int64_t not_before_ns = E, not_after_ns = E, hold_until_ns = E + 20'000'000;
  std::uint8_t execution_scope = 0;
  std::string calibration_session_id, calibration_profile_id;
  bool source_actuator_metadata_present = false;
  std::uint32_t source_actuator_metadata_schema_version = 0;
  std::uint64_t plant_model_version = 0;
  std::uint64_t plant_session_generation = 0, source_last_command_sequence = 0;
  std::int64_t source_plant_epoch_ns = 0, source_memory_last_force_epoch_ns = 0;
  std::uint8_t source_memory_phase = 0;
  m::Pair source_motor_memory_pre_nm{};
  std::int64_t source_session_barrier_steady_ns = -1;
  bool source_reference_pre_valid = false;
  std::uint8_t source_reference_pre_phase = 0;
  std::int64_t source_reference_pre_epoch_ns = -1, source_last_command_source_epoch_ns = -1;
  m::Pair source_servo_reference_pre{};
};
bool original_command_unchanged(const CommandStub& a, const CommandStub& b) {
  return std::memcmp(a.acceleration.data(), b.acceleration.data(), sizeof(m::Pair)) == 0 &&
    std::memcmp(a.raw_control.data(), b.raw_control.data(), sizeof(m::Pair)) == 0 &&
    a.header.frame_id == b.header.frame_id && a.header.stamp.sec == b.header.stamp.sec && a.header.stamp.nanosec == b.header.stamp.nanosec &&
    a.brake == b.brake && a.qualified == b.qualified && a.history_epoch == b.history_epoch && a.sequence == b.sequence &&
    a.source_epoch_ns == b.source_epoch_ns && a.receipt_ns == b.receipt_ns && a.receipt_steady_ns == b.receipt_steady_ns &&
    a.publish_ns == b.publish_ns && a.publish_steady_ns == b.publish_steady_ns && a.not_before_ns == b.not_before_ns &&
    a.not_after_ns == b.not_after_ns && a.hold_until_ns == b.hold_until_ns && a.execution_scope == b.execution_scope &&
    a.calibration_session_id == b.calibration_session_id && a.calibration_profile_id == b.calibration_profile_id;
}

template<class Mutate>
void reject_decode(m::Code expected, const Mutate& mutate) {
  std::array<m::PlantView, 2> rows{sample(0), sample(1)};
  mutate(rows[0]);
  m::FleetMetadata out = fleet();
  require(m::decode_fleet(rows.data(), rows.size(), E, policy(), out) == expected, "wrong rejection classification");
  require(!out.ready && !out.robots[0].ready && !out.robots[1].ready, "failed decode retained old metadata");
  require(!m::bind_command_metadata(out, 0).present && no_authority(), "rejected metadata gained authority");
}

TEST(MainActuatorMetadata, common_epoch_valid_allowlist_decode) {
  ([] { const auto f = fleet(); require(f.epoch_ns == E && f.count == 2 && f.robots[0].servo_reference_pre == sample().servo_reference_pre, "metadata lost"); })();
}

TEST(MainActuatorMetadata, default_disabled_accepts_original_missing_plants) {
  ([] { m::DecodePolicy p; m::FleetMetadata out = fleet(); require(m::decode_fleet(nullptr, 0, E, p, out) == m::Code::Disabled && !out.ready && no_authority(), "default changed"); })();
}

TEST(MainActuatorMetadata, enabled_missing_plants_is_diagnostic_unavailable) {
  ([] { m::FleetMetadata out; require(m::decode_fleet(nullptr, 0, E, policy(), out) == m::Code::Missing && !out.ready, "missing plants accepted"); })();
}

TEST(MainActuatorMetadata, CAL_ONLY_cannot_enter_MAIN) {
  reject_decode(m::Code::Scope, [](auto& s) { s.execution_scope = 1; });
}

TEST(MainActuatorMetadata, wrong_frame) {
  reject_decode(m::Code::Frame, [](auto& s) { s.frame_id = "map"; });
}

TEST(MainActuatorMetadata, wrong_robot) {
  reject_decode(m::Code::Robot, [](auto& s) { s.robot_id = 2; });
}

TEST(MainActuatorMetadata, wrong_fleet_count) {
  reject_decode(m::Code::Shape, [](auto& s) { s.fleet_count = 3; });
}

TEST(MainActuatorMetadata, wrong_observation_epoch) {
  reject_decode(m::Code::Epoch, [](auto& s) { s.epoch_ns += 1'000'000; });
}

TEST(MainActuatorMetadata, next_force_epoch_mismatch) {
  reject_decode(m::Code::Epoch, [](auto& s) { s.next_force_epoch_ns += 1'000'000; });
}

TEST(MainActuatorMetadata, old_schema_has_no_PRE_reference) {
  reject_decode(m::Code::Schema, [](auto& s) { s.schema = 1; });
}

TEST(MainActuatorMetadata, post_IIR_memory_phase) {
  reject_decode(m::Code::MemoryPhase, [](auto& s) { s.memory_phase = 2; });
}

TEST(MainActuatorMetadata, memory_unavailable) {
  reject_decode(m::Code::MemoryInvalid, [](auto& s) { s.memory_valid = false; });
}

TEST(MainActuatorMetadata, missing_force_tick) {
  reject_decode(m::Code::ForceGap, [](auto& s) { s.last_force_epoch_ns -= 1'000'000; });
}

TEST(MainActuatorMetadata, wrong_force_dt) {
  reject_decode(m::Code::ForceGap, [](auto& s) { s.next_force_dt_ns = 2'000'000; });
}

TEST(MainActuatorMetadata, reference_missing_no_speed_substitution) {
  reject_decode(m::Code::ReferenceMissing, [](auto& s) { s.reference_pre_valid = false; });
}

TEST(MainActuatorMetadata, post_integrate_reference_phase) {
  reject_decode(m::Code::ReferencePhase, [](auto& s) { s.reference_pre_phase = 2; });
}

TEST(MainActuatorMetadata, reference_from_next_epoch) {
  reject_decode(m::Code::ReferenceEpoch, [](auto& s) { s.reference_pre_epoch_ns += 1'000'000; });
}

TEST(MainActuatorMetadata, nonfinite_real_reference) {
  reject_decode(m::Code::NonFinite, [](auto& s) { s.servo_reference_pre[0] = std::numeric_limits<double>::quiet_NaN(); });
}

TEST(MainActuatorMetadata, nonfinite_motor_memory) {
  reject_decode(m::Code::NonFinite, [](auto& s) { s.motor_memory_pre_nm[1] = std::numeric_limits<double>::infinity(); });
}

TEST(MainActuatorMetadata, invalid_actuator_parameter) {
  reject_decode(m::Code::ActuatorParameter, [](auto& s) { s.assembled_mass_kg = 0; });
}

TEST(MainActuatorMetadata, invalid_IIR_beta) {
  reject_decode(m::Code::ActuatorParameter, [](auto& s) { s.next_iir_beta = 1.1; });
}

TEST(MainActuatorMetadata, source_before_sample_wall) {
  reject_decode(m::Code::WallTime, [](auto& s) { s.source_steady_ns = s.sample_steady_ns - 1; });
}

TEST(MainActuatorMetadata, old_source_before_session_barrier) {
  reject_decode(m::Code::WallTime, [](auto& s) { s.session_barrier_steady_ns = s.source_steady_ns + 1; });
}

TEST(MainActuatorMetadata, plant_generation_mismatch) {
  reject_decode(m::Code::Session, [](auto& s) { ++s.session_generation; });
}

TEST(MainActuatorMetadata, plant_barrier_mismatch) {
  reject_decode(m::Code::Session, [](auto& s) { ++s.session_barrier_steady_ns; });
}

TEST(MainActuatorMetadata, MAIN_calibration_identity_leak) {
  reject_decode(m::Code::CalibrationIdentity, [](auto& s) { s.calibration_session_id = "old-cal-session"; });
}

TEST(MainActuatorMetadata, malformed_model_token) {
}

TEST(MainActuatorMetadata, model_token_disagrees_across_fleet) {
  reject_decode(m::Code::FleetIdentity, [](auto& s) { s.plant_model_version = version_b; });
}

TEST(MainActuatorMetadata, synchronous_common_source_wall_mismatch) {
  reject_decode(m::Code::CommonSourceWall, [](auto& s) { ++s.source_steady_ns; });
}

TEST(MainActuatorMetadata, last_command_sequence_mismatch) {
  reject_decode(m::Code::LastCommand, [](auto& s) { ++s.last_command_sequence; });
}

TEST(MainActuatorMetadata, last_command_from_future_epoch) {
  reject_decode(m::Code::LastCommand, [](auto& s) { s.last_command_source_epoch_ns = E; });
}

TEST(MainActuatorMetadata, sample_cannot_grant_gain_support) {
  reject_decode(m::Code::AuthorityAttempt, [](auto& s) { s.independent_gain_supported = true; });
}

TEST(MainActuatorMetadata, sample_cannot_grant_pointwise_support) {
  reject_decode(m::Code::AuthorityAttempt, [](auto& s) { s.pointwise_supported = true; });
}

TEST(MainActuatorMetadata, sample_cannot_grant_finite_support) {
  reject_decode(m::Code::AuthorityAttempt, [](auto& s) { s.finite_supported = true; });
}

TEST(MainActuatorMetadata, physical_fault_remains_visible) {
  reject_decode(m::Code::PhysicalFault, [](auto& s) { s.physical_fault = true; });
}

TEST(MainActuatorMetadata, measurement_gap_remains_visible) {
  reject_decode(m::Code::PhysicalFault, [](auto& s) { s.measurement_gap = true; });
}

TEST(MainActuatorMetadata, duplicate_robot_refused) {
  ([] { auto rows = std::array<m::PlantView, 2>{sample(0), sample(0)}; m::FleetMetadata out; require(m::decode_fleet(rows.data(), 2, E, policy(), out) == m::Code::Duplicate, "duplicate accepted"); })();
}

TEST(MainActuatorMetadata, reordered_robot_array_joins_by_id) {
  ([] { auto rows = std::array<m::PlantView, 2>{sample(1), sample(0)}; m::FleetMetadata out; require(m::decode_fleet(rows.data(), 2, E, policy(), out) == m::Code::Ready && out.robots[0].robot_id == 0, "array order used as identity"); })();
}

TEST(MainActuatorMetadata, async_common_epoch_retains_distinct_source_walls) {
  ([] { auto rows = std::array<m::PlantView, 2>{sample(0), sample(1)}; ++rows[1].source_steady_ns; auto p = policy(); p.synchronous_common_source = false; m::FleetMetadata out; require(m::decode_fleet(rows.data(), 2, E, p, out) == m::Code::Ready && out.robots[1].source_steady_ns != out.robots[0].source_steady_ns, "async wall identity fabricated"); })();
}

TEST(MainActuatorMetadata, empty_MAIN_digest_remains_unknown) {
  ([] { const auto f = fleet(false); require(f.ready && !(f.robots[0].model_version != 0) && no_authority(), "empty identity fabricated"); })();
}

TEST(MainActuatorMetadata, plant_lifecycle_is_not_native_session_counter) {
  ([] { auto p = policy(); p.expected_plant_sessions[0] = {true, 3, 10'000}; m::Metadata out; require(m::decode_one(sample(), 2, E, p.expected_plant_sessions[0], out) == m::Code::Ready && out.session_generation == 3, "native counter substituted"); })();
}

TEST(MainActuatorMetadata, compile_time_geometry_poison_allowlist_bridge) {
  ([] { PlantStub s; s.header.stamp.nanosec = static_cast<std::uint32_t>(E); m::Metadata out; require(m::decode_one(m::plant_view(s), 2, E, policy().expected_plant_sessions[0], out) == m::Code::Ready, "geometry read or metadata rejected"); })();
}

TEST(MainActuatorMetadata, PRE_capture_keeps_real_warm_reference) {
  ([] { const m::Pair ref{.0007, -.0003}, measured_speed{.00008, .00001}; auto c = m::capture_pre_reference(E, ref, true, m::CaptureStage::BeforeApplyAndIntegration); require(c.valid && c.reference == ref && c.reference != measured_speed, "warm reference replaced by measured speed"); })();
}

TEST(MainActuatorMetadata, post_integrate_capture_cannot_claim_PRE) {
  ([] { const auto c = m::capture_pre_reference(E, {.0007 + 1.05 * .001, -.0003}, true, m::CaptureStage::AfterIntegration); require(!c.valid && c.phase == 0, "post integration tagged PRE"); })();
}

TEST(MainActuatorMetadata, zero_NET_does_not_erase_phase_requirement) {
  ([] { const auto c = m::capture_pre_reference(E, {.0007, -.0003}, true, m::CaptureStage::AfterIntegration); require(!c.valid, "equal value granted wrong phase"); })();
}

TEST(MainActuatorMetadata, gap_reference_capture_remains_invalid) {
  ([] { const auto c = m::capture_pre_reference(E, {.0007, -.0003}, false, m::CaptureStage::BeforeApplyAndIntegration); require(!c.valid, "gap reference accepted"); })();
}

TEST(MainActuatorMetadata, typed_PRE_reference_writer_only_changes_added_fields) {
  ([] { PlantStub s; const auto memory = s.motor_memory_pre_nm; const auto last_raw = s.last_raw_request; auto c = m::capture_pre_reference(E, {.004, -.002}, true, m::CaptureStage::BeforeApplyAndIntegration); m::write_pre_reference(s, c); require(s.servo_reference_pre == c.reference && s.motor_memory_pre_nm == memory && s.last_raw_request == last_raw, "writer changed original actuator values"); })();
}

TEST(MainActuatorMetadata, ordinary_command_roundtrip_preserves_original_numbers_and_gates) {
  ([] { auto f = fleet(); CommandStub out; const auto original = out; auto mdata = m::bind_command_metadata(f, 0); m::write_command_metadata(out, mdata); auto back = m::read_command_metadata(out, 0, 2); require(original_command_unchanged(out, original) && m::command_matches_source(command_identity(), back, f.robots[0]) && !out.qualified && out.history_epoch == -1 && no_authority(), "metadata changed original MAIN command"); })();
}

TEST(MainActuatorMetadata, existing_qualification_bit_is_preserved_not_recomputed) {
  ([] { CommandStub out; out.qualified = true; out.history_epoch = E - 20'000'000; const auto original = out; m::write_command_metadata(out, m::bind_command_metadata(fleet(), 0)); require(original_command_unchanged(out, original) && no_authority(), "old qualification overwritten"); })();
}

TEST(MainActuatorMetadata, missing_metadata_clears_reused_source_fields) {
  ([] { CommandStub out; m::write_command_metadata(out, m::bind_command_metadata(fleet(), 0)); const auto original = out; m::write_command_metadata(out, {}); require(!out.source_actuator_metadata_present && out.plant_model_version == 0 && out.source_memory_phase == 0 && !out.source_reference_pre_valid && out.source_plant_epoch_ns == -1 && original_command_unchanged(out, original), "old source packet leaked"); })();
}

TEST(MainActuatorMetadata, source_ring_is_immutable_value_copy) {
  ([] { auto f = fleet(); auto s = f.robots[0]; const auto c = m::bind_command_metadata(f, 0); m::SourceRing ring; require(ring.record(s) == m::Code::Ready, "record rejected"); s.servo_reference_pre[0] += .02; require(ring.find(c) && ring.find(c)->servo_reference_pre == f.robots[0].servo_reference_pre, "published source mutated"); })();
}

TEST(MainActuatorMetadata, duplicate_source_refused_without_overwrite) {
  ([] { auto f = fleet(); m::SourceRing ring; ring.record(f.robots[0]); require(ring.record(f.robots[0]) == m::Code::Duplicate, "duplicate accepted"); })();
}

TEST(MainActuatorMetadata, conflicting_source_refused_without_overwrite) {
  ([] { auto f = fleet(); m::SourceRing ring; ring.record(f.robots[0]); auto changed = f.robots[0]; changed.motor_memory_pre_nm[0] += .001; require(ring.record(changed) == m::Code::Conflict && ring.find(m::bind_command_metadata(f, 0))->motor_memory_pre_nm == f.robots[0].motor_memory_pre_nm, "conflict overwrote first source"); })();
}

TEST(MainActuatorMetadata, stale_source_refused) {
  ([] { m::SourceRing ring; ring.record(fleet().robots[0]); require(ring.record(fleet(true, E - 20'000'000).robots[0]) == m::Code::Stale, "stale source accepted"); })();
}

TEST(MainActuatorMetadata, source_ring_robot_change_refused) {
  ([] { m::SourceRing ring; ring.record(fleet().robots[0]); require(ring.record(fleet(true, E + 20'000'000).robots[1]) == m::Code::Robot, "robot context changed"); })();
}

TEST(MainActuatorMetadata, source_ring_model_change_requires_reset) {
  ([] { m::SourceRing ring; auto f = fleet(); ring.record(f.robots[0]); auto next = fleet(true, E + 20'000'000).robots[0]; next.model_version = version_b; require(ring.record(next) == m::Code::FleetIdentity, "model identity changed mid-session"); })();
}

TEST(MainActuatorMetadata, source_ring_session_change_requires_explicit_reset) {
  ([] { m::SourceRing ring; auto f = fleet(); ring.record(f.robots[0]); auto next = fleet(true, E + 20'000'000).robots[0]; ++next.session_generation; require(ring.record(next) == m::Code::Session, "session changed silently"); ring.reset(); require(ring.record(next) == m::Code::Ready && !ring.find(m::bind_command_metadata(f, 0)), "reset did not reject old source"); })();
}

TEST(MainActuatorMetadata, fixed_ring_overwrite_cannot_renew_old_source) {
  ([] { m::SourceRing ring; auto first = fleet(); auto old = m::bind_command_metadata(first, 0); ring.record(first.robots[0]); for (std::size_t i = 1; i <= m::kSourceCapacity; ++i) ring.record(fleet(true, E + static_cast<std::int64_t>(i) * m::kControlPeriodNs).robots[0]); require(!ring.find(old), "overwritten source renewed"); })();
}

TEST(MainActuatorMetadata, missing_source_command_cannot_bind) {
  ([] { const auto f = fleet(); auto c = m::bind_command_metadata(f, 0); c.present = false; require(!m::command_matches_source(command_identity(), c, f.robots[0]), "absent source accepted"); })();
}

TEST(MainActuatorMetadata, command_source_reference_tamper_refused) {
  ([] { const auto f = fleet(); auto c = m::bind_command_metadata(f, 0); c.servo_reference_pre[0] += .001; require(!m::command_matches_source(command_identity(), c, f.robots[0]), "tampered reference accepted"); })();
}

TEST(MainActuatorMetadata, command_source_memory_tamper_refused) {
  ([] { const auto f = fleet(); auto c = m::bind_command_metadata(f, 0); c.motor_memory_pre_nm[0] += .001; require(!m::command_matches_source(command_identity(), c, f.robots[0]), "tampered memory accepted"); })();
}

TEST(MainActuatorMetadata, command_robot_epoch_sequence_wall_mismatches_refused) {
  ([] { const auto f = fleet(); const auto c = m::bind_command_metadata(f, 0); auto i = command_identity(); ++i.robot_id; require(!m::command_matches_source(i, c, f.robots[0]), "wrong robot"); i = command_identity(); ++i.header_epoch_ns; require(!m::command_matches_source(i, c, f.robots[0]), "wrong header epoch"); i = command_identity(); ++i.sequence; require(!m::command_matches_source(i, c, f.robots[0]), "wrong sequence"); i = command_identity(); i.publish_steady_ns = 19'999; require(!m::command_matches_source(i, c, f.robots[0]), "publication before source"); })();
}

TEST(MainActuatorMetadata, same_epoch_actual_memory_and_reference_bind_only_diagnostics) {
  ([] { auto f = fleet(); m::SourceRing ring; ring.record(f.robots[0]); const m::Pair speed{.00008, .00001}; const auto b = m::bind_actual_apply(command_identity(), m::bind_command_metadata(f, 0), ring, f.robots[0], false, speed, speed); require(b.code == m::Code::Ready && b.source_packet_bound && b.actual_pre_recorded && b.source_apply_memory_bound && b.source_apply_reference_pre_equal && b.apply_reference_reset_observed && no_authority(), "same-epoch diagnostic failed"); })();
}

TEST(MainActuatorMetadata, empty_model_same_epoch_does_not_claim_physical_memory_binding) {
  ([] { auto f = fleet(false); m::SourceRing ring; ring.record(f.robots[0]); const auto b = m::bind_actual_apply(command_identity(), m::bind_command_metadata(f, 0), ring, f.robots[0], false, {0, 0}, {0, 0}); require(b.source_packet_bound && b.actual_pre_recorded && !b.model_version_present && !b.source_apply_memory_bound && no_authority(), "unknown identity gained claim"); })();
}

TEST(MainActuatorMetadata, apply_old_session_does_not_bind) {
  ([] { auto f = fleet(); m::SourceRing ring; ring.record(f.robots[0]); auto actual = f.robots[0]; ++actual.session_generation; const auto b = m::bind_actual_apply(command_identity(), m::bind_command_metadata(f, 0), ring, actual, false, {0, 0}, {0, 0}); require(b.code == m::Code::ApplyIdentity && !b.source_apply_memory_bound, "old session bound"); })();
}

TEST(MainActuatorMetadata, same_epoch_changed_motor_memory_refused) {
  ([] { auto f = fleet(); m::SourceRing ring; ring.record(f.robots[0]); auto actual = f.robots[0]; actual.motor_memory_pre_nm[0] += .01; const auto b = m::bind_actual_apply(command_identity(), m::bind_command_metadata(f, 0), ring, actual, false, {0, 0}, {0, 0}); require(b.code == m::Code::ApplyMemoryMismatch && !b.source_apply_memory_bound, "changed memory bound"); })();
}

TEST(MainActuatorMetadata, same_epoch_changed_PRE_reference_refused) {
  ([] { auto f = fleet(); m::SourceRing ring; ring.record(f.robots[0]); auto actual = f.robots[0]; actual.servo_reference_pre[0] += 1.05 * .001; const auto b = m::bind_actual_apply(command_identity(), m::bind_command_metadata(f, 0), ring, actual, false, {0, 0}, {0, 0}); require(b.code == m::Code::ApplyReferenceMismatch && !b.source_apply_memory_bound, "post-integrate ref bound"); })();
}

TEST(MainActuatorMetadata, execution_delay_keeps_source_and_actual_distinct) {
  ([] { auto f = fleet(); m::SourceRing ring; ring.record(f.robots[0]); auto actual = f.robots[0]; actual.epoch_ns += 1'000'000; actual.last_force_epoch_ns += 1'000'000; actual.next_force_epoch_ns += 1'000'000; actual.reference_pre_epoch_ns += 1'000'000; actual.motor_memory_pre_nm[0] += .15; actual.servo_reference_pre[0] += .00105; const auto b = m::bind_actual_apply(command_identity(), m::bind_command_metadata(f, 0), ring, actual, false, {.0002, 0}, {.0002, 0}); require(b.code == m::Code::DelayRequiresForceChain && b.source_packet_bound && b.actual_pre_recorded && !b.source_apply_memory_bound && !b.source_apply_reference_pre_equal && b.apply_epoch_ns != b.source_epoch_ns && no_authority(), "delayed memory equality fabricated"); })();
}

TEST(MainActuatorMetadata, actual_force_gap_cannot_bind) {
  ([] { auto f = fleet(); m::SourceRing ring; ring.record(f.robots[0]); auto actual = f.robots[0]; actual.last_force_epoch_ns -= 1'000'000; const auto b = m::bind_actual_apply(command_identity(), m::bind_command_metadata(f, 0), ring, actual, false, {0, 0}, {0, 0}); require(b.code == m::Code::ApplyInvalid && !b.actual_pre_recorded && !b.source_apply_memory_bound, "actual force gap accepted"); })();
}

TEST(MainActuatorMetadata, actual_apply_reset_only_initial_step_not_warm_reference) {
  ([] { auto f = fleet(); m::SourceRing ring; ring.record(f.robots[0]); const m::Pair speed{.00008, .00001}; const auto b = m::bind_actual_apply(command_identity(), m::bind_command_metadata(f, 0), ring, f.robots[0], false, speed, speed); require(b.apply_reference_reset_observed && b.apply_servo_reference_initial == speed && b.apply_servo_reference_pre == f.robots[0].servo_reference_pre && b.apply_servo_reference_pre != speed, "reset overwritten warm PRE reference"); })();
}

TEST(MainActuatorMetadata, brake_reset_logs_zero_without_granting_motion) {
  ([] { auto f = fleet(); m::SourceRing ring; ring.record(f.robots[0]); const auto b = m::bind_actual_apply(command_identity(), m::bind_command_metadata(f, 0), ring, f.robots[0], true, {.2, .1}, {0, 0}); require(b.apply_reference_reset_observed && b.apply_servo_reference_initial == m::Pair{} && no_authority(), "brake reset wrong"); })();
}

TEST(MainActuatorMetadata, post_integrate_value_is_not_an_apply_reset) {
  ([] { auto f = fleet(); m::SourceRing ring; ring.record(f.robots[0]); const auto b = m::bind_actual_apply(command_identity(), m::bind_command_metadata(f, 0), ring, f.robots[0], false, {.00008, 0}, {.00008 + .00105, 0}); require(!b.apply_reference_reset_observed && no_authority(), "post integral reported as reset"); })();
}

TEST(MainActuatorMetadata, Full_Poly_DMPC_receive_identical_metadata_without_method_switch) {
  ([] { const auto f = fleet(); const auto full = m::bind_command_metadata(f, 0), poly = m::bind_command_metadata(f, 0), dmpc = m::bind_command_metadata(f, 0); require(full.servo_reference_pre == poly.servo_reference_pre && full.servo_reference_pre == dmpc.servo_reference_pre && full.motor_memory_pre_nm == poly.motor_memory_pre_nm && full.motor_memory_pre_nm == dmpc.motor_memory_pre_nm && no_authority(), "method-dependent auxiliary information"); })();
}

TEST(MainActuatorMetadata, initialized_online_metadata_operations_allocate_zero) {
  ([] { const auto rows = std::array<m::PlantView, 2>{sample(0), sample(1)}; auto p = policy(); m::FleetMetadata out; m::SourceRing ring; CommandStub command; const auto before = allocation_count.load(); const auto code = m::decode_fleet(rows.data(), rows.size(), E, p, out); const auto record = ring.record(out.robots[0]); const auto bound = m::bind_command_metadata(out, 0); m::write_command_metadata(command, bound); const auto back = m::read_command_metadata(command, 0, 2); const auto applied = m::bind_actual_apply(command_identity(), back, ring, out.robots[0], false, {0, 0}, {0, 0}); const auto after = allocation_count.load(); require(code == m::Code::Ready && record == m::Code::Ready && applied.source_packet_bound && before == after, "online metadata allocated"); })();
}
