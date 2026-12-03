#pragma once

#include <amr_interfaces/msg/calibration_command.hpp>
#include <amr_interfaces/msg/execution_report.hpp>
#include <amr_interfaces/msg/plant_sample.hpp>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace distributed_controller::calibration {

using Sample = amr_interfaces::msg::PlantSample;
using Command = amr_interfaces::msg::CalibrationCommand;
using Report = amr_interfaces::msg::ExecutionReport;
constexpr std::int64_t kPeriodNs = 20'000'000;
constexpr std::int64_t kStepNs = 1'000'000;
constexpr std::size_t kFleet = 2;
constexpr std::int64_t kPreconditionNs = 3'000'000'000;
constexpr std::int64_t kOuterWallNs = 180'000'000'000;

inline bool precondition_expired(std::int64_t activation_epoch, std::int64_t now, bool pulse_sent) noexcept {
  return !pulse_sent && (activation_epoch < 0 || now < activation_epoch || now - activation_epoch > kPreconditionNs);
}
inline bool outer_wall_expired(std::int64_t activation_steady, std::int64_t now) noexcept {
  return activation_steady < 0 || now < activation_steady || now - activation_steady > kOuterWallNs;
}

inline std::int64_t epoch(const builtin_interfaces::msg::Time& stamp) noexcept {
  return static_cast<std::int64_t>(stamp.sec) * 1'000'000'000 + stamp.nanosec;
}

template<std::size_t N> bool finite(const std::array<double, N>& values) noexcept {
  for (double value : values) if (!std::isfinite(value)) return false;
  return true;
}

struct Identity {
  std::uint64_t model_version = 0;
  std::string session_id, profile_id;
  std::uint32_t active_robot = 0;
  std::uint8_t axis = 0;
  double signed_pulse = 0.0;
};

// This reader is confined to the separate calibration observation topic.
// It does not grant any original controller/history/finite-model authority.
inline bool valid_sample(const Sample& sample, const Identity& identity) noexcept {
  const auto source = epoch(sample.header.stamp);
  if (sample.header.frame_id != "world" || sample.robot_id >= kFleet || sample.fleet_count != kFleet ||
      source < kStepNs || source % kPeriodNs != 0 || sample.execution_scope != Sample::CAL_ONLY ||
      sample.plant_model_version != identity.model_version || sample.calibration_session_id != identity.session_id ||
      sample.calibration_profile_id != identity.profile_id || !sample.session_generation ||
      sample.memory_phase != Sample::PRE_NEXT_IIR || !sample.memory_valid ||
      sample.memory_last_force_epoch_ns != source - kStepNs || sample.next_force_epoch_ns != source ||
      sample.next_force_dt_ns != kStepNs || sample.source_steady_ns < sample.sample_steady_ns ||
      sample.sample_steady_ns < 0 || sample.session_barrier_steady_ns < 0 ||
      sample.source_steady_ns < sample.session_barrier_steady_ns ||
      sample.motor_time_constant_s != 0.02 || sample.wheel_radius_m != 0.12 || sample.wheel_separation_m != 0.48 ||
      sample.wheel_effort_limit_nm != std::array<double, 2>{20.0, 20.0} ||
      !std::isfinite(sample.assembled_mass_kg) || sample.assembled_mass_kg <= 0.0 ||
      !std::isfinite(sample.assembled_yaw_inertia_kg_m2) || sample.assembled_yaw_inertia_kg_m2 <= 0.0 ||
      !std::isfinite(sample.next_iir_beta) || sample.next_iir_beta != -std::expm1(-0.001 / 0.02) ||
      !finite(sample.motor_memory_pre_nm) || !finite(sample.last_desired_torque_nm) ||
      !finite(sample.last_joint_torque_nm) || !finite(sample.last_raw_request) ||
      !finite(sample.last_unclipped_raw_request) || !finite(sample.state) || !finite(sample.pose_se3) ||
      !finite(sample.raw_world_twist) || !finite(sample.raw_relative_twist) ||
      !finite(sample.pose_increment_velocity) || !finite(sample.rim_velocity_m_s) || !finite(sample.wheel_slip_m_s) ||
      sample.raw_relative_twist[0] != sample.state[3] || sample.raw_relative_twist[5] != sample.state[4] ||
      sample.physical_fault || sample.measurement_gap || sample.body_contacts || sample.peer_contacts || sample.wall_contacts ||
      !sample.left_ground_support || !sample.right_ground_support || sample.ground_contacts < 2 ||
      sample.startup_motion_schema_version != 2 || !sample.startup_admitted || sample.startup_admission_ns < 0 ||
      sample.startup_admission_ns > source || sample.independent_gain_supported || sample.pointwise_supported || sample.finite_supported)
    return false;
  if (!sample.c01_guard_observed || !sample.c01_guard_valid || sample.c01_guard_epoch_ns != source ||
      sample.c01_abort || sample.c01_abort_code != 0 || sample.c01_abort_epoch_ns != -1 ||
      !std::isfinite(sample.c01_guard_pair_projection_lower_m) || sample.c01_guard_pair_projection_lower_m < 0.020 ||
      !finite(sample.c01_guard_wall_lower_m) || sample.c01_guard_wall_lower_m[0] < 0.020 || sample.c01_guard_wall_lower_m[1] < 0.020 ||
      !finite(sample.c01_guard_tilt_padding_m) || sample.c01_guard_tilt_padding_m[0] < 0 || sample.c01_guard_tilt_padding_m[1] < 0)
    return false;
  return true;
}

inline void reserve_sample(Sample& sample) {
  sample.header.frame_id.reserve(64);
  sample.calibration_session_id.reserve(32); sample.calibration_profile_id.reserve(192);
}

enum class Insert { Waiting, Complete, Refused };

class FleetReader {
public:
  static constexpr std::size_t kCapacity = 8;
  struct Slot {
    std::int64_t epoch_ns = -1;
    std::array<Sample, kFleet> samples{};
    std::array<bool, kFleet> seen{};
  };

  FleetReader() {
    for (auto& slot : slots_) for (auto& sample : slot.samples) reserve_sample(sample);
  }

  Insert add(const Sample& sample, const Identity& identity) {
    const auto source = epoch(sample.header.stamp);
    if (!valid_sample(sample, identity) || source <= last_emitted_ns_) return Insert::Refused;
    auto& slot = slots_[static_cast<std::uint64_t>(source / kPeriodNs) % kCapacity];
    if (slot.epoch_ns != source) {
      if (slot.epoch_ns > last_emitted_ns_ && slot.epoch_ns >= 0) return Insert::Refused;
      slot.epoch_ns = source; slot.seen.fill(false);
    }
    if (slot.seen[sample.robot_id]) return Insert::Refused;
    slot.samples[sample.robot_id] = sample; slot.seen[sample.robot_id] = true;
    if (!slot.seen[0] || !slot.seen[1]) return Insert::Waiting;
    const auto& first = slot.samples[0]; const auto& second = slot.samples[1];
    if (first.session_generation != second.session_generation ||
        first.session_barrier_steady_ns != second.session_barrier_steady_ns ||
        first.source_steady_ns != second.source_steady_ns ||
        first.plant_model_version != second.plant_model_version) return Insert::Refused;
    if (last_emitted_ns_ >= 0 && source != last_emitted_ns_ + kPeriodNs) return Insert::Refused;
    last_emitted_ns_ = source; complete_ = &slot.samples;
    return Insert::Complete;
  }

  const std::array<Sample, kFleet>& complete() const { return *complete_; }

private:
  std::array<Slot, kCapacity> slots_{};
  std::int64_t last_emitted_ns_ = -1;
  const std::array<Sample, kFleet>* complete_ = nullptr;
};

inline bool report_matches(const Report& report, const Command& request,
                           const Sample& source) noexcept {
  const auto& command = request.command;
  const auto source_epoch = epoch(source.header.stamp);
  if (command.execution_scope != Sample::CAL_ONLY || command.qualified || command.brake || command.history_epoch != -1 ||
      command.header.frame_id != (source.robot_id == 0 ? "amr_0/base_link" : "amr_1/base_link") ||
      command.source_epoch_ns != source_epoch || epoch(command.header.stamp) != source_epoch ||
      command.source_plant_epoch_ns != source_epoch || command.not_before_ns != source_epoch ||
      command.not_after_ns != source_epoch || command.hold_until_ns != source_epoch + kPeriodNs ||
      command.sequence != static_cast<std::uint64_t>(source_epoch / kPeriodNs + 1) ||
      command.plant_model_version != source.plant_model_version || command.plant_session_generation != source.session_generation ||
      command.source_memory_phase != Sample::PRE_NEXT_IIR ||
      command.source_memory_last_force_epoch_ns != source.memory_last_force_epoch_ns ||
      command.source_motor_memory_pre_nm != source.motor_memory_pre_nm ||
      command.calibration_session_id != request.calibration_session_id || command.calibration_profile_id != request.profile_id ||
      report.header.frame_id != "world" || epoch(report.header.stamp) != report.hold_end_ns ||
      report.phase != 2 || !report.measurement_available || !report.complete || !report.valid || report.history_epoch != -1 ||
      report.brake || report.watchdog || report.physical_fault || report.measurement_gap ||
      report.physical_contact_fault || report.motor_fault || report.tilt_fault ||
      report.body_contacts || report.peer_contacts || report.wall_contacts || report.ground_contacts < 2 ||
      report.wheel_saturated[0] || report.wheel_saturated[1] ||
      report.execution_scope != Sample::CAL_ONLY || report.original_qualified ||
      report.calibration_session_id != request.calibration_session_id || report.calibration_profile_id != request.profile_id ||
      report.plant_model_version != source.plant_model_version || report.plant_session_generation != source.session_generation ||
      report.robot_id != source.robot_id || report.robot_id != request.active_robot_id ||
      report.sequence != command.sequence || report.source_epoch_ns != command.source_epoch_ns ||
      report.planned_apply_ns != command.not_before_ns || report.apply_ns != command.source_epoch_ns ||
      report.hold_until_ns != command.hold_until_ns ||
      report.hold_end_ns != command.source_epoch_ns + kPeriodNs ||
      report.raw_control != command.raw_control || report.requested_net != command.acceleration || report.apply_state != source.state ||
      report.apply_memory_phase != Sample::PRE_NEXT_IIR || !report.source_apply_memory_bound ||
      report.source_memory_last_force_epoch_ns != source.memory_last_force_epoch_ns ||
      report.apply_memory_last_force_epoch_ns != source.memory_last_force_epoch_ns ||
      report.source_motor_memory_pre_nm != source.motor_memory_pre_nm || report.apply_motor_memory_pre_nm != source.motor_memory_pre_nm ||
      !finite(report.measured_net_mean) || !finite(report.maximum_net_error) || !finite(report.apply_state) || !finite(report.end_state) ||
      report.maximum_net_error[0] < 0.0 || report.maximum_net_error[1] < 0.0 ||
      report.independent_gain_supported || report.pointwise_supported || report.finite_supported) return false;
  if (!report.c01_guard_observed || !report.c01_guard_valid || report.c01_guard_epoch_ns != report.hold_end_ns ||
      report.c01_abort || report.c01_abort_code != 0 || report.c01_abort_epoch_ns != -1 ||
      !std::isfinite(report.c01_guard_pair_projection_lower_m) || report.c01_guard_pair_projection_lower_m < 0.020 ||
      !finite(report.c01_guard_wall_lower_m) || report.c01_guard_wall_lower_m[0] < 0.020 || report.c01_guard_wall_lower_m[1] < 0.020)
    return false;
  return report.source_steady_ns == source.source_steady_ns &&
    report.publish_steady_ns == command.publish_steady_ns &&
    command.publish_steady_ns >= source.source_steady_ns &&
    command.publish_steady_ns - source.source_steady_ns <= kPeriodNs &&
    report.command_receipt_steady_ns >= command.publish_steady_ns &&
    report.apply_steady_ns >= report.command_receipt_steady_ns &&
    report.apply_steady_ns - source.source_steady_ns <= kPeriodNs &&
    report.hold_end_steady_ns >= report.apply_steady_ns;
}

inline bool terminal_ack_expired(std::int64_t source_steady, std::int64_t now) noexcept {
  return source_steady < 0 || now < source_steady || now - source_steady > kPeriodNs;
}

// A brake-apply receipt is a CAL_ONLY phase4, never a measured phase2 hold.
// The last100ms rest was already observed before this receipt barrier arms.
inline bool terminal_brake_ack_matches(const Report& report, const Command& request,
    const Sample& source, const Identity& identity, std::int64_t receipt_steady) noexcept {
  const auto& command = request.command;
  const auto source_epoch = epoch(source.header.stamp);
  if (!valid_sample(source, identity) || request.calibration_session_id != identity.session_id ||
      request.profile_id != identity.profile_id || request.active_robot_id != identity.active_robot ||
      request.axis != identity.axis || request.signed_pulse != identity.signed_pulse ||
      command.execution_scope != Sample::CAL_ONLY || command.qualified || !command.brake || command.history_epoch != -1 ||
      command.header.frame_id != (source.robot_id == 0 ? "amr_0/base_link" : "amr_1/base_link") ||
      epoch(command.header.stamp) != source_epoch || command.source_epoch_ns != source_epoch ||
      command.source_plant_epoch_ns != source_epoch || command.not_before_ns != source_epoch ||
      command.not_after_ns != source_epoch || command.hold_until_ns != source_epoch + kPeriodNs ||
      command.sequence != static_cast<std::uint64_t>(source_epoch / kPeriodNs + 1) ||
      command.acceleration != std::array<double, 2>{} || command.raw_control != std::array<double, 2>{} ||
      command.plant_model_version != source.plant_model_version || command.plant_session_generation != source.session_generation ||
      command.source_memory_phase != Sample::PRE_NEXT_IIR ||
      command.source_memory_last_force_epoch_ns != source.memory_last_force_epoch_ns ||
      command.source_motor_memory_pre_nm != source.motor_memory_pre_nm ||
      command.calibration_session_id != request.calibration_session_id || command.calibration_profile_id != request.profile_id ||
      report.header.frame_id != "world" || epoch(report.header.stamp) != source_epoch || report.phase != 4 ||
      report.measurement_available || report.complete || !report.valid || !report.brake || report.watchdog ||
      report.reason != "explicit_emergency_brake" || report.history_epoch != -1 || report.original_qualified ||
      report.execution_scope != Sample::CAL_ONLY || report.robot_id != source.robot_id ||
      report.sequence != command.sequence || report.source_epoch_ns != source_epoch ||
      report.planned_apply_ns != source_epoch || report.apply_ns != source_epoch ||
      report.hold_until_ns != command.hold_until_ns || report.hold_end_ns != -1 || report.hold_end_steady_ns != -1 ||
      report.raw_control != command.raw_control || report.requested_net != command.acceleration ||
      report.apply_state != source.state || report.end_state != source.state ||
      report.plant_model_version != source.plant_model_version || report.plant_session_generation != source.session_generation ||
      report.calibration_session_id != request.calibration_session_id || report.calibration_profile_id != request.profile_id ||
      report.apply_memory_phase != Sample::PRE_NEXT_IIR || !report.source_apply_memory_bound ||
      report.source_memory_last_force_epoch_ns != source.memory_last_force_epoch_ns ||
      report.apply_memory_last_force_epoch_ns != source.memory_last_force_epoch_ns ||
      report.source_motor_memory_pre_nm != source.motor_memory_pre_nm || report.apply_motor_memory_pre_nm != source.motor_memory_pre_nm ||
      report.physical_fault || report.measurement_gap || report.physical_contact_fault || report.motor_fault || report.tilt_fault ||
      report.physics_fault_code != 0 || report.body_contacts || report.peer_contacts || report.wall_contacts || report.ground_contacts < 2 ||
      report.wheel_saturated[0] || report.wheel_saturated[1] || !finite(report.apply_state) || !finite(report.end_state) ||
      report.independent_gain_supported || report.pointwise_supported || report.finite_supported ||
      !report.c01_guard_observed || !report.c01_guard_valid || report.c01_guard_epoch_ns != source_epoch ||
      report.c01_abort || report.c01_abort_code != 0 || report.c01_abort_epoch_ns != -1 ||
      !std::isfinite(report.c01_guard_pair_projection_lower_m) || report.c01_guard_pair_projection_lower_m < 0.020 ||
      !finite(report.c01_guard_wall_lower_m) || report.c01_guard_wall_lower_m[0] < 0.020 || report.c01_guard_wall_lower_m[1] < 0.020 ||
      !finite(report.c01_guard_tilt_padding_m) || report.c01_guard_tilt_padding_m[0] < 0 || report.c01_guard_tilt_padding_m[1] < 0)
    return false;
  return report.source_steady_ns == source.source_steady_ns && report.publish_steady_ns == command.publish_steady_ns &&
    command.receipt_steady_ns >= source.source_steady_ns && command.publish_steady_ns >= command.receipt_steady_ns &&
    report.command_receipt_steady_ns >= command.publish_steady_ns && report.apply_steady_ns >= report.command_receipt_steady_ns &&
    receipt_steady >= report.apply_steady_ns && !terminal_ack_expired(source.source_steady_ns, receipt_steady);
}

}  // namespace distributed_controller::calibration
