// Synthetic transport tests; no physical/calibration authority follows.
#include "distributed_controller/calibration_reader.hpp"
#include <gtest/gtest.h>

namespace cal = distributed_controller::calibration;

static cal::Identity identity() {
  return {1, std::string(32, 'b'), "C01_v_020_pos_r0_s3111_fit", 0, 0, 0.02};
}

static cal::Sample sample(std::uint32_t robot, std::int64_t source = 120'000'000) {
  const auto id = identity();
  cal::Sample result;
  result.header.frame_id = "world";
  result.header.stamp.sec = static_cast<std::int32_t>(source / 1'000'000'000);
  result.header.stamp.nanosec = static_cast<std::uint32_t>(source % 1'000'000'000);
  result.robot_id = robot; result.fleet_count = 2; result.session_generation = 1;
  result.session_barrier_steady_ns = 1'000'000'000;
  result.sample_steady_ns = 1'010'000'000; result.source_steady_ns = 1'011'000'000;
  result.plant_model_version = id.model_version; result.calibration_session_id = id.session_id;
  result.calibration_profile_id = id.profile_id; result.execution_scope = cal::Sample::CAL_ONLY;
  result.memory_phase = cal::Sample::PRE_NEXT_IIR; result.memory_valid = true;
  result.memory_last_force_epoch_ns = source - cal::kStepNs;
  result.next_force_epoch_ns = source; result.next_force_dt_ns = cal::kStepNs;
  result.motor_time_constant_s = 0.02; result.next_iir_beta = -std::expm1(-0.001 / 0.02);
  result.assembled_mass_kg = 42.0; result.assembled_yaw_inertia_kg_m2 = 5.0;
  result.wheel_radius_m = 0.12; result.wheel_separation_m = 0.48;
  result.wheel_effort_limit_nm = {20.0, 20.0}; result.pose_se3[6] = 1.0;
  result.pose_increment_valid = true; result.pose_previous_epoch_ns = source - cal::kStepNs;
  result.pose_increment_dt_ns = cal::kStepNs;
  result.left_ground_support = result.right_ground_support = true; result.ground_contacts = 2;
  result.startup_motion_schema_version = 2; result.startup_admitted = true;
  result.startup_admission_ns = 100'000'000; result.startup_stable_ns = 100'000'000;
  result.c01_guard_observed = result.c01_guard_valid = true; result.c01_guard_epoch_ns = source;
  result.c01_guard_pair_projection_lower_m = 5.0; result.c01_guard_wall_lower_m = {0.39, 0.39};
  result.c01_abort_epoch_ns = -1;
  return result;
}

static cal::Command command(const cal::Sample& source) {
  const auto id = identity(); const auto stamp = cal::epoch(source.header.stamp);
  cal::Command result;
  result.calibration_session_id = id.session_id; result.profile_id = id.profile_id;
  result.active_robot_id = 0; result.axis = 0; result.signed_pulse = 0.02;
  auto& c = result.command; c.header = source.header; c.sequence = stamp / cal::kPeriodNs + 1;
  c.header.frame_id = "amr_0/base_link";
  c.source_epoch_ns = c.source_plant_epoch_ns = c.not_before_ns = c.not_after_ns = stamp;
  c.hold_until_ns = stamp + cal::kPeriodNs; c.history_epoch = -1;
  c.execution_scope = cal::Sample::CAL_ONLY; c.acceleration = {0.02, 0.0}; c.raw_control = {0.02, 0.0};
  c.plant_model_version = source.plant_model_version; c.plant_session_generation = source.session_generation;
  c.source_memory_phase = source.memory_phase; c.source_memory_last_force_epoch_ns = source.memory_last_force_epoch_ns;
  c.source_motor_memory_pre_nm = source.motor_memory_pre_nm;
  c.calibration_session_id = id.session_id; c.calibration_profile_id = id.profile_id;
  c.publish_steady_ns = source.source_steady_ns + 1'000'000;
  return result;
}

static cal::Report report(const cal::Sample& source, const cal::Command& request) {
  const auto& c = request.command;
  cal::Report result;
  result.phase = 2; result.measurement_available = result.complete = result.valid = true;
  result.ground_contacts = 2; result.execution_scope = cal::Sample::CAL_ONLY; result.history_epoch = -1;
  result.calibration_session_id = request.calibration_session_id; result.calibration_profile_id = request.profile_id;
  result.plant_model_version = source.plant_model_version; result.plant_session_generation = source.session_generation;
  result.robot_id = source.robot_id; result.sequence = c.sequence; result.source_epoch_ns = c.source_epoch_ns;
  result.planned_apply_ns = c.not_before_ns; result.apply_ns = c.source_epoch_ns;
  result.hold_until_ns = result.hold_end_ns = c.hold_until_ns;
  result.header.frame_id = "world";
  result.header.stamp.sec = static_cast<std::int32_t>(result.hold_end_ns / 1'000'000'000);
  result.header.stamp.nanosec = static_cast<std::uint32_t>(result.hold_end_ns % 1'000'000'000);
  result.raw_control = c.raw_control; result.requested_net = c.acceleration; result.apply_state = source.state;
  result.apply_memory_phase = cal::Sample::PRE_NEXT_IIR; result.source_apply_memory_bound = true;
  result.source_memory_last_force_epoch_ns = result.apply_memory_last_force_epoch_ns = source.memory_last_force_epoch_ns;
  result.source_motor_memory_pre_nm = result.apply_motor_memory_pre_nm = source.motor_memory_pre_nm;
  result.source_steady_ns = source.source_steady_ns; result.publish_steady_ns = c.publish_steady_ns;
  result.command_receipt_steady_ns = c.publish_steady_ns + 1'000'000;
  result.apply_steady_ns = result.command_receipt_steady_ns + 1'000'000;
  result.hold_end_steady_ns = result.apply_steady_ns + cal::kPeriodNs;
  result.c01_guard_observed = result.c01_guard_valid = true; result.c01_guard_epoch_ns = result.hold_end_ns;
  result.c01_guard_pair_projection_lower_m = 5.0; result.c01_guard_wall_lower_m = {0.39, 0.39};
  result.c01_abort_epoch_ns = -1;
  return result;
}

TEST(CalibrationReader, CombinesOnlyTheExactCommonEpoch) {
  cal::FleetReader reader;
  EXPECT_EQ(reader.add(sample(1), identity()), cal::Insert::Waiting);
  EXPECT_EQ(reader.add(sample(0), identity()), cal::Insert::Complete);
  EXPECT_EQ(reader.complete()[0].robot_id, 0U);
  EXPECT_EQ(reader.complete()[1].robot_id, 1U);
  EXPECT_EQ(reader.add(sample(0, 140'000'000), identity()), cal::Insert::Waiting);
  EXPECT_EQ(reader.add(sample(1, 140'000'000), identity()), cal::Insert::Complete);
}

TEST(CalibrationReader, DuplicateMissingEpochAndCrossSessionAreRefused) {
  cal::FleetReader duplicate;
  EXPECT_EQ(duplicate.add(sample(0), identity()), cal::Insert::Waiting);
  EXPECT_EQ(duplicate.add(sample(0), identity()), cal::Insert::Refused);
  cal::FleetReader missing;
  EXPECT_EQ(missing.add(sample(0), identity()), cal::Insert::Waiting);
  EXPECT_EQ(missing.add(sample(1), identity()), cal::Insert::Complete);
  EXPECT_EQ(missing.add(sample(0, 160'000'000), identity()), cal::Insert::Waiting);
  EXPECT_EQ(missing.add(sample(1, 160'000'000), identity()), cal::Insert::Refused);
  cal::FleetReader cross;
  auto other = sample(1); ++other.session_generation;
  EXPECT_EQ(cross.add(sample(0), identity()), cal::Insert::Waiting);
  EXPECT_EQ(cross.add(other, identity()), cal::Insert::Refused);
}

TEST(CalibrationReader, WrongPhaseModelScopeAndAuthorityAreRefused) {
  auto value = sample(0);
  ASSERT_TRUE(cal::valid_sample(value, identity()));
  value.memory_phase = 0; EXPECT_FALSE(cal::valid_sample(value, identity()));
  value = sample(0); ++value.plant_model_version; EXPECT_FALSE(cal::valid_sample(value, identity()));
  value = sample(0); value.execution_scope = cal::Sample::MAIN; EXPECT_FALSE(cal::valid_sample(value, identity()));
  value = sample(0); value.pointwise_supported = true; EXPECT_FALSE(cal::valid_sample(value, identity()));
  value = sample(0); value.finite_supported = true; EXPECT_FALSE(cal::valid_sample(value, identity()));
  value = sample(0); value.independent_gain_supported = true; EXPECT_FALSE(cal::valid_sample(value, identity()));
}

TEST(CalibrationReader, CompleteApplyHoldBindsTheUnmodifiedSource) {
  const auto source = sample(0); const auto request = command(source);
  auto value = report(source, request);
  ASSERT_TRUE(cal::report_matches(value, request, source));
  value.apply_motor_memory_pre_nm[0] += 1e-12; EXPECT_FALSE(cal::report_matches(value, request, source));
  value = report(source, request); value.apply_state[3] += 1e-12; EXPECT_FALSE(cal::report_matches(value, request, source));
  value = report(source, request); ++value.apply_ns; EXPECT_FALSE(cal::report_matches(value, request, source));
  value = report(source, request); --value.hold_end_ns; EXPECT_FALSE(cal::report_matches(value, request, source));
}

TEST(CalibrationReader, MainQualificationHistoryAndFalseModelClaimsAreRefused) {
  const auto source = sample(0); auto request = command(source); auto value = report(source, request);
  request.command.qualified = true; EXPECT_FALSE(cal::report_matches(value, request, source));
  request = command(source); value.original_qualified = true; EXPECT_FALSE(cal::report_matches(value, request, source));
  value = report(source, request); value.history_epoch = 0; EXPECT_FALSE(cal::report_matches(value, request, source));
  value = report(source, request); value.pointwise_supported = true; EXPECT_FALSE(cal::report_matches(value, request, source));
  value = report(source, request); value.finite_supported = true; EXPECT_FALSE(cal::report_matches(value, request, source));
  value = report(source, request); value.independent_gain_supported = true; EXPECT_FALSE(cal::report_matches(value, request, source));
}

TEST(CalibrationReader, OriginalTwentyMsDeadlineAndPhysicalRejectionsRemain) {
  const auto source = sample(0); const auto request = command(source); auto value = report(source, request);
  value.apply_steady_ns = source.source_steady_ns + cal::kPeriodNs;
  EXPECT_TRUE(cal::report_matches(value, request, source));
  ++value.apply_steady_ns; EXPECT_FALSE(cal::report_matches(value, request, source));
  value = report(source, request); value.wheel_saturated[0] = true; EXPECT_FALSE(cal::report_matches(value, request, source));
  value = report(source, request); value.physical_fault = true; EXPECT_FALSE(cal::report_matches(value, request, source));
  value = report(source, request); value.watchdog = true; EXPECT_FALSE(cal::report_matches(value, request, source));
}

TEST(CalibrationReader, GuardEpochTwentyMmAndPersistentAbortAreRequired) {
  auto source = sample(0); ASSERT_TRUE(cal::valid_sample(source, identity()));
  source.c01_guard_epoch_ns -= cal::kStepNs; EXPECT_FALSE(cal::valid_sample(source, identity()));
  source = sample(0); source.c01_guard_wall_lower_m[0] = std::nextafter(0.020, 0.0);
  EXPECT_FALSE(cal::valid_sample(source, identity()));
  source = sample(0); source.c01_abort = true; EXPECT_FALSE(cal::valid_sample(source, identity()));
  source = sample(0); const auto request = command(source); auto held = report(source, request);
  held.c01_guard_epoch_ns = cal::epoch(source.header.stamp); EXPECT_FALSE(cal::report_matches(held, request, source));
}

TEST(CalibrationReader, ActivationThreeSecondsAndOuter180SecondsIncludeBoundaryWithoutGT) {
  constexpr std::int64_t anchor = 50'000'000;
  EXPECT_FALSE(cal::precondition_expired(anchor, anchor + cal::kPreconditionNs, false));
  EXPECT_TRUE(cal::precondition_expired(anchor, anchor + cal::kPreconditionNs + 1, false));
  EXPECT_TRUE(cal::precondition_expired(anchor, anchor - 1, false));
  EXPECT_FALSE(cal::precondition_expired(anchor, anchor + cal::kPreconditionNs + 1, true));
  EXPECT_FALSE(cal::outer_wall_expired(anchor, anchor + cal::kOuterWallNs));
  EXPECT_TRUE(cal::outer_wall_expired(anchor, anchor + cal::kOuterWallNs + 1));
}

static cal::Command terminal_command(const cal::Sample& source) {
  auto result = command(source);
  result.command.header.frame_id = source.robot_id == 0 ? "amr_0/base_link" : "amr_1/base_link";
  result.command.brake = true; result.command.acceleration = result.command.raw_control = {};
  result.command.receipt_steady_ns = source.source_steady_ns;
  return result;
}

static cal::Report terminal_report(const cal::Sample& source, const cal::Command& request) {
  auto result = report(source, request);
  result.phase = 4; result.measurement_available = result.complete = false; result.brake = true;
  result.reason = "explicit_emergency_brake"; result.header.stamp = source.header.stamp;
  result.hold_end_ns = result.hold_end_steady_ns = -1;
  result.end_state = source.state; result.c01_guard_epoch_ns = cal::epoch(source.header.stamp);
  return result;
}

TEST(CalibrationReader, TerminalBothRobotBrakesUseApplyReceiptsWithoutForgingMeasuredHolds) {
  for (std::uint32_t robot = 0; robot < 2; ++robot) {
    const auto source = sample(robot); const auto request = terminal_command(source);
    auto value = terminal_report(source, request);
    EXPECT_TRUE(cal::terminal_brake_ack_matches(value, request, source, identity(), value.apply_steady_ns + 1));
    EXPECT_FALSE(cal::report_matches(value, request, source));
    value.phase = 2; value.complete = value.measurement_available = true;
    EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), value.apply_steady_ns + 1));
  }
}

TEST(CalibrationReader, TerminalAcknowledgmentUsesOnlyTheOriginalTwentyMsRemainingTime) {
  const auto source = sample(0); const auto request = terminal_command(source); const auto value = terminal_report(source, request);
  EXPECT_TRUE(cal::terminal_brake_ack_matches(value, request, source, identity(), source.source_steady_ns + cal::kPeriodNs));
  EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), source.source_steady_ns + cal::kPeriodNs + 1));
  EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), value.apply_steady_ns - 1));
  EXPECT_FALSE(cal::terminal_ack_expired(source.source_steady_ns, source.source_steady_ns + cal::kPeriodNs));
  EXPECT_TRUE(cal::terminal_ack_expired(source.source_steady_ns, source.source_steady_ns + cal::kPeriodNs + 1));
}

TEST(CalibrationReader, TerminalReceiptsRejectStaleSourceMemoryMainAndQualification) {
  const auto source = sample(1); const auto request = terminal_command(source);
  auto value = terminal_report(source, request); const auto receipt = value.apply_steady_ns + 1;
  ++value.source_epoch_ns; EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), receipt));
  value = terminal_report(source, request); value.apply_motor_memory_pre_nm[0] += 1e-12;
  EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), receipt));
  value = terminal_report(source, request); value.execution_scope = cal::Sample::MAIN;
  EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), receipt));
  value = terminal_report(source, request); value.original_qualified = true;
  EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), receipt));
  value = terminal_report(source, request); value.history_epoch = 0;
  EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), receipt));
}

TEST(CalibrationReader, TerminalReceiptsKeepFaultSaturationAndTwentyMmGuardRejections) {
  const auto source = sample(0); const auto request = terminal_command(source);
  auto value = terminal_report(source, request); const auto receipt = value.apply_steady_ns + 1;
  value.physical_fault = true; EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), receipt));
  value = terminal_report(source, request); value.wheel_saturated[0] = true;
  EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), receipt));
  value = terminal_report(source, request); value.c01_abort = true;
  EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), receipt));
  value = terminal_report(source, request); value.c01_guard_wall_lower_m[0] = std::nextafter(0.020, 0.0);
  EXPECT_FALSE(cal::terminal_brake_ack_matches(value, request, source, identity(), receipt));
}
