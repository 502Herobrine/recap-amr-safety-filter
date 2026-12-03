#include "amr_description/execution_guard.hpp"
#include <gtest/gtest.h>
#include <fstream>
#include <future>
#include <map>
#include <sstream>
#include <thread>
#include <vector>

using namespace safe_amr::execution;

TEST(CommandNotification, CommandArrivalBetweenPredicateAndWaitWakesPhysics) {
  std::mutex gate;
  std::condition_variable changed;
  std::promise<void> arrived, notified;
  auto arrival = arrived.get_future(), notification = notified.get_future();
  std::unique_lock<std::mutex> lock(gate);
  std::thread producer([&] {
    arrived.set_value();
    notify_physics_waiter(gate, changed);
    notified.set_value();
  });
  arrival.wait();
  // Physics has checked the command slot but has not yet begun its wait.
  EXPECT_EQ(notification.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  EXPECT_EQ(changed.wait_for(lock, std::chrono::seconds(1)), std::cv_status::no_timeout);
  lock.unlock();
  producer.join();
  EXPECT_EQ(notification.wait_for(std::chrono::milliseconds(0)), std::future_status::ready);
}

TEST(CommandWatchdog, PausedPhysicsWaitUsesPhysicalAgeAndMissingMotionStillExpires) {
  constexpr std::int64_t source = 17'440'000'000;
  EXPECT_FALSE(command_watchdog_expired(true, source + kPhysicsStepNs, source, .12, 5.0, true));
  EXPECT_TRUE(command_watchdog_expired(true, source + 121'000'000, source, .12, .01, true));
  EXPECT_TRUE(command_watchdog_expired(true, source + kPhysicsStepNs, source, .12, 5.0, false));
  EXPECT_TRUE(command_watchdog_expired(false, source, source, .12, .01, true));
}

static Timing native() {
  return Timing{51, 1'000'000'000, 1'000'000'000, 1'000'000'000,
                1'000'000'000, 1'020'000'000, true, false};
}

TEST(PluginExecutionGuard, RequiresExactSharedSourceAndTwentyMillisecondHold) {
  auto command = native();
  EXPECT_TRUE(native_contract(command));
  EXPECT_TRUE(synchronous_source(command, 1'000'000'000));
  command.hold_until_ns += 1;
  EXPECT_FALSE(native_contract(command));
  EXPECT_FALSE(synchronous_source(command, 1'000'000'000));
  command = native();
  command.sequence = 52;
  EXPECT_FALSE(native_contract(command));
  command = native();
  command.not_before_ns = std::numeric_limits<std::int64_t>::max();
  command.not_after_ns = command.not_before_ns;
  EXPECT_FALSE(native_contract(command));
}

TEST(PluginExecutionGuard, NonzeroDelayRequiresItsSeparateApplyInterval) {
  auto command = native();
  command.not_before_ns += 2'000'000;
  command.not_after_ns = command.not_before_ns;
  command.hold_until_ns += 2'000'000;
  EXPECT_TRUE(native_contract(command));
  EXPECT_FALSE(synchronous_source(command, 1'000'000'000));
  EXPECT_FALSE(expired_or_reordered(command, 1'002'000'000, 980'000'000, 120'000'000));
  EXPECT_TRUE(expired_or_reordered(command, 1'002'000'001, 980'000'000, 120'000'000));
  EXPECT_TRUE(expired_or_reordered(command, 1'002'000'000, 1'000'000'000, 120'000'000));
}

TEST(PluginExecutionGuard, ReusedSimEpochCannotRenewAnOldNativeMotionPublication) {
  auto command = native();
  EXPECT_TRUE(current_motion_session(command, 8'002'000'000, 8'000'000'000));
  EXPECT_FALSE(current_motion_session(command, 8'002'000'000, 8'010'000'000));
  EXPECT_FALSE(current_motion_session(command, -1, 8'010'000'000));
  EXPECT_TRUE(current_motion_session(command, 8'010'000'000, 8'010'000'000));
  command.brake = true;
  EXPECT_TRUE(current_motion_session(command, 8'002'000'000, 8'010'000'000));
  SourceTimestamps<3> timestamps;
  ASSERT_TRUE(timestamps.record(command.source_ns, 8'000'000'000));
  const auto original_active_source = timestamps.lookup(command.source_ns);
  timestamps.reset();
  EXPECT_EQ(timestamps.lookup(command.source_ns), -1);
  ASSERT_TRUE(timestamps.record(command.source_ns, 8'020'000'000));
  EXPECT_EQ(timestamps.lookup(command.source_ns), 8'020'000'000);
  EXPECT_EQ(original_active_source, 8'000'000'000);
}

TEST(PluginExecutionGuard, ApplyOrInterruptedEvidenceCannotCompleteTheHold) {
  EXPECT_TRUE(complete_hold(1'020'000'000, 1'020'000'000, 0.02, false));
  EXPECT_FALSE(complete_hold(1'000'000'000, 1'020'000'000, 0, false));
  EXPECT_FALSE(complete_hold(1'020'000'000, 1'020'000'000, 0.019, false));
  EXPECT_FALSE(complete_hold(1'020'000'000, 1'020'000'000, 0.02, true));
  EXPECT_FALSE(complete_hold(1'020'000'000, 1'020'000'000,
                             std::numeric_limits<double>::quiet_NaN(), false));
}

TEST(PluginExecutionGuard, SourceToApplyIncludesEveryNanosecondOfTheOriginalDeadline) {
  EXPECT_TRUE(within_deadline(3'000'000'000, 3'020'000'000));
  EXPECT_FALSE(within_deadline(3'000'000'000, 3'020'000'001));
  EXPECT_FALSE(within_deadline(3'000'000'000, 2'999'999'999));
  EXPECT_FALSE(within_deadline(-1, 0));
}

TEST(PluginExecutionGuard, GroundWheelAndCasterContactsDoNotHideBodyOrWallContacts) {
  EXPECT_TRUE(legal_ground_support("floor", "amr_0::left_wheel::collision"));
  EXPECT_TRUE(legal_ground_support("ground_plane", "base_link_fixed_joint_lump__front_caster_collision"));
  EXPECT_FALSE(legal_ground_support("floor", "amr_0::base_link::base_collision"));
  EXPECT_FALSE(legal_ground_support("warehouse_wall", "amr_0::left_wheel::collision"));
  EXPECT_FALSE(legal_ground_support("amr_1", "amr_0::front_caster::collision"));
}

TEST(PluginExecutionGuard, AsyncReportsKeepTheirOriginalSourceTimestampAcrossNewSamples) {
  SourceTimestamps<3> timestamps;
  EXPECT_EQ(timestamps.lookup(0), -1);
  EXPECT_TRUE(timestamps.record(0, 8'000'000'000));
  EXPECT_TRUE(timestamps.record(kPeriodNs, 8'020'000'000));
  EXPECT_TRUE(timestamps.record(2 * kPeriodNs, 8'040'000'000));
  EXPECT_EQ(timestamps.lookup(0), 8'000'000'000);
  EXPECT_EQ(timestamps.lookup(kPeriodNs), 8'020'000'000);
  EXPECT_TRUE(timestamps.record(3 * kPeriodNs, 8'060'000'000));
  EXPECT_EQ(timestamps.lookup(0), -1);
  EXPECT_EQ(timestamps.lookup(3 * kPeriodNs), 8'060'000'000);
  EXPECT_FALSE(timestamps.record(-1, 0));
  EXPECT_FALSE(timestamps.record(kPeriodNs + 1, 0));
  EXPECT_FALSE(timestamps.record(kPeriodNs, -1));
  EXPECT_EQ(timestamps.lookup(kPeriodNs), 8'020'000'000);
}

TEST(PluginExecutionGuard, ExplicitRecoveryRequiresFiniteActualSignedRest) {
  EXPECT_TRUE(physical_rest(-0.001, 0.001));
  EXPECT_FALSE(physical_rest(-0.0010000001, 0));
  EXPECT_FALSE(physical_rest(0, -0.0010000001));
  EXPECT_FALSE(physical_rest(std::numeric_limits<double>::quiet_NaN(), 0));
  EXPECT_FALSE(physical_rest(0, std::numeric_limits<double>::infinity()));
}

static StartupSample settled() {
  StartupSample sample;
  sample.left_ground = sample.right_ground = sample.fault_free = true;
  sample.motion_valid = sample.quaternion_unit = true;
  return sample;
}

static StartupSample pose_sample(const StartupMotion& motion) {
  auto sample = settled();
  sample.base_velocity = motion.velocity;
  sample.motion_valid = motion.valid; sample.quaternion_unit = motion.quaternion_unit;
  return sample;
}

TEST(PluginExecutionGuard, StartupRequiresBothWheelSupportsAndExcludesCasters) {
  EXPECT_EQ(ground_wheel_support("floor", "amr_0::left_wheel::collision"), GroundWheelSupport::Left);
  EXPECT_EQ(ground_wheel_support("ground_plane", "amr_0::right_wheel::collision"), GroundWheelSupport::Right);
  EXPECT_EQ(ground_wheel_support("floor", "base_link_fixed_joint_lump__front_caster_collision"), GroundWheelSupport::None);
  EXPECT_EQ(ground_wheel_support("warehouse_wall", "amr_0::left_wheel::collision"), GroundWheelSupport::None);
  EXPECT_EQ(ground_wheel_support("amr_1", "amr_0::right_wheel::collision"), GroundWheelSupport::None);
  auto sample = settled();
  EXPECT_TRUE(startup_conditions(sample));
  sample.left_ground = false; EXPECT_FALSE(startup_conditions(sample));
  sample.left_ground = true; sample.right_ground = false; EXPECT_FALSE(startup_conditions(sample));
  sample.right_ground = true; sample.fault_free = false; EXPECT_FALSE(startup_conditions(sample));
}

TEST(PluginExecutionGuard, StartupChecksAllSixBaseAndBothRimVelocityBounds) {
  auto sample = settled();
  sample.base_velocity.fill(kRestLimit); sample.rim_velocity.fill(-kRestLimit);
  EXPECT_TRUE(startup_rest(sample));
  for (std::size_t channel = 0; channel < 8; ++channel) for (double sign : {-1.0, 1.0}) {
    auto boundary = settled();
    double& value = channel < 6 ? boundary.base_velocity[channel] : boundary.rim_velocity[channel - 6];
    value = sign * kRestLimit; EXPECT_TRUE(startup_rest(boundary));
    value = sign * std::nextafter(kRestLimit, std::numeric_limits<double>::infinity());
    EXPECT_FALSE(startup_rest(boundary)) << "channel " << channel;
  }
}

TEST(PluginExecutionGuard, StartupRequiresOneHundredMillisecondsOfCompleteOneMillisecondRecords) {
  StartupAdmission admission;
  const auto sample = settled();
  for (std::int64_t i = 0; i < 100; ++i) EXPECT_FALSE(admission.observe(i * kPhysicsStepNs, sample));
  EXPECT_EQ(admission.stable_ns(), 99 * kPhysicsStepNs);
  EXPECT_TRUE(admission.observe(kStartupStableNs, sample));
  EXPECT_EQ(admission.stable_ns(), kStartupStableNs);
}

TEST(PluginExecutionGuard, MissingOrDuplicatePhysicsRecordRestartsStartupQualification) {
  StartupAdmission admission;
  const auto sample = settled();
  for (std::int64_t i = 0; i < 100; ++i) admission.observe(i * kPhysicsStepNs, sample);
  EXPECT_FALSE(admission.observe(101 * kPhysicsStepNs, sample));
  EXPECT_EQ(admission.stable_ns(), 0);
  for (std::int64_t i = 102; i < 201; ++i) EXPECT_FALSE(admission.observe(i * kPhysicsStepNs, sample));
  EXPECT_TRUE(admission.observe(201 * kPhysicsStepNs, sample));
  EXPECT_FALSE(admission.observe(201 * kPhysicsStepNs, sample));
  EXPECT_EQ(admission.stable_ns(), 0);
}

TEST(PluginExecutionGuard, LostWheelSupportRequiresAFreshCompleteStartupInterval) {
  StartupAdmission admission;
  auto sample = settled();
  for (std::int64_t i = 0; i <= 100; ++i) admission.observe(i * kPhysicsStepNs, sample);
  ASSERT_TRUE(admission.admissible());
  sample.right_ground = false;
  EXPECT_FALSE(admission.observe(101 * kPhysicsStepNs, sample));
  EXPECT_EQ(admission.stable_since_ns(), -1);
  sample.right_ground = true;
  for (std::int64_t i = 102; i < 202; ++i) EXPECT_FALSE(admission.observe(i * kPhysicsStepNs, sample));
  EXPECT_TRUE(admission.observe(202 * kPhysicsStepNs, sample));
}

TEST(PluginExecutionGuard, NonfiniteVelocityAndClockRollbackCannotReuseStartupHistory) {
  StartupAdmission admission;
  auto sample = settled();
  for (std::int64_t i = 0; i < 100; ++i) admission.observe(i * kPhysicsStepNs, sample);
  sample.base_velocity[2] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(admission.observe(100 * kPhysicsStepNs, sample));
  EXPECT_EQ(admission.stable_ns(), 0);
  sample = settled();
  sample.rim_velocity[1] = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(admission.observe(101 * kPhysicsStepNs, sample));
  sample = settled();
  EXPECT_FALSE(admission.observe(102 * kPhysicsStepNs, sample));
  EXPECT_FALSE(admission.observe(50 * kPhysicsStepNs, sample));
  EXPECT_EQ(admission.stable_ns(), 0);
  EXPECT_FALSE(admission.observe(-1, sample));
  EXPECT_EQ(admission.stable_since_ns(), -1);
}

TEST(PluginExecutionGuard, SynchronousStartupCannotPublishSourceOrApplyAsynchronousMotion) {
  EXPECT_FALSE(source_publication_allowed(true, false));
  EXPECT_TRUE(source_publication_allowed(true, true));
  EXPECT_TRUE(source_publication_allowed(false, false));
  EXPECT_FALSE(asynchronous_motion_allowed(true));
  EXPECT_TRUE(asynchronous_motion_allowed(false));
}

TEST(PluginExecutionGuard, PlanarRestDoesNotAdmitTheRecordedFreefallStartupFailure) {
  StartupAdmission admission;
  auto sample = settled();
  sample.left_ground = sample.right_ground = false;
  sample.base_velocity[2] = -0.137;
  EXPECT_TRUE(physical_rest(sample.base_velocity[0], sample.base_velocity[5]));
  EXPECT_FALSE(startup_conditions(sample));
  for (std::int64_t i = 0; i <= 100; ++i) EXPECT_FALSE(admission.observe(i * kPhysicsStepNs, sample));
  sample.left_ground = sample.right_ground = true;
  sample.base_velocity[2] = -0.002;
  EXPECT_FALSE(admission.observe(101 * kPhysicsStepNs, sample));
  EXPECT_EQ(admission.stable_ns(), 0);
}

TEST(PluginExecutionGuard, StartupFirstPoseIsAnAnchorAndCannotQualify) {
  StartupMotionTracker tracker;
  const auto motion = tracker.observe(10 * kPhysicsStepNs, StartupPose{});
  EXPECT_FALSE(motion.valid);
  EXPECT_TRUE(motion.quaternion_unit);
  EXPECT_EQ(motion.previous_stamp_ns, -1);
  EXPECT_EQ(motion.dt_ns, 0);
  for (double value : motion.velocity) EXPECT_DOUBLE_EQ(value, 0);
  EXPECT_FALSE(startup_conditions(pose_sample(motion)));
}

TEST(PluginExecutionGuard, StartupUsesAllSixPoseMotionChannelsDespiteZeroEngineReadings) {
  for (std::size_t channel = 0; channel < 6; ++channel) for (double sign : {-1.0, 1.0})
    for (double magnitude : {0.5 * kRestLimit, 2 * kRestLimit}) {
      StartupMotionTracker tracker;
      tracker.observe(0, StartupPose{});
      StartupPose pose;
      const double rate = sign * magnitude;
      if (channel < 3) pose.position[channel] = rate * 0.001;
      else {
        pose.quaternion[channel - 3] = std::sin(rate * 0.001 / 2);
        pose.quaternion[3] = std::cos(rate * 0.001 / 2);
      }
      const auto motion = tracker.observe(kPhysicsStepNs, pose);
      ASSERT_TRUE(motion.valid) << "channel " << channel;
      EXPECT_NEAR(motion.velocity[channel], rate, 1e-15);
      EXPECT_EQ(startup_conditions(pose_sample(motion)), magnitude <= kRestLimit) << "channel " << channel;
    }
}

TEST(PluginExecutionGuard, StartupTranslationUsesThePreviousBodyFrameIncludingRoll) {
  StartupMotionTracker tracker;
  StartupPose before;
  const double half = 3.14159265358979323846 / 4;
  before.quaternion = {std::sin(half), 0, 0, std::cos(half)};
  tracker.observe(0, before);
  auto after = before;
  after.position = {2e-7, 3e-7, 4e-7};
  const auto motion = tracker.observe(kPhysicsStepNs, after);
  ASSERT_TRUE(motion.valid);
  EXPECT_NEAR(motion.velocity[0], 0.0002, 1e-15);
  EXPECT_NEAR(motion.velocity[1], 0.0004, 1e-15);
  EXPECT_NEAR(motion.velocity[2], -0.0003, 1e-15);
  EXPECT_TRUE(startup_conditions(pose_sample(motion)));
}

TEST(PluginExecutionGuard, StartupPrincipalQuaternionLogIgnoresStoredSignChanges) {
  StartupMotionTracker tracker;
  StartupPose before;
  before.quaternion = {0, std::sin(0.3), 0, std::cos(0.3)};
  tracker.observe(0, before);
  auto after = before;
  for (double& value : after.quaternion) value = -value;
  const auto motion = tracker.observe(kPhysicsStepNs, after);
  ASSERT_TRUE(motion.valid);
  for (double value : motion.velocity) EXPECT_DOUBLE_EQ(value, 0);
  EXPECT_TRUE(startup_conditions(pose_sample(motion)));
}

TEST(PluginExecutionGuard, StartupQuaternionMustBeFiniteAndUnitBeforeNormalization) {
  const std::array<std::array<double, 4>, 3> nonunit{{
    {0, 0, 0, 0}, {0, 0, 0, 2}, {0, 0, 0, 1 + 2 * kQuaternionUnitNormTolerance}}};
  for (const auto& quaternion : nonunit) {
    StartupMotionTracker tracker;
    tracker.observe(0, StartupPose{});
    StartupPose pose; pose.quaternion = quaternion;
    const auto motion = tracker.observe(kPhysicsStepNs, pose);
    EXPECT_FALSE(motion.quaternion_unit);
    EXPECT_FALSE(motion.valid);
    EXPECT_FALSE(startup_conditions(pose_sample(motion)));
    EXPECT_FALSE(tracker.observe(2 * kPhysicsStepNs, StartupPose{}).valid);
    EXPECT_TRUE(tracker.observe(3 * kPhysicsStepNs, StartupPose{}).valid);
  }
  for (std::size_t channel = 0; channel < 4; ++channel)
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      StartupMotionTracker tracker;
      tracker.observe(0, StartupPose{});
      StartupPose pose; pose.quaternion[channel] = value;
      const auto motion = tracker.observe(kPhysicsStepNs, pose);
      EXPECT_FALSE(motion.quaternion_unit);
      EXPECT_FALSE(startup_conditions(pose_sample(motion)));
    }
}

TEST(PluginExecutionGuard, StartupRejectsEveryNonfinitePositionAndRawVelocityChannel) {
  for (std::size_t channel = 0; channel < 3; ++channel)
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      StartupMotionTracker tracker;
      tracker.observe(0, StartupPose{});
      StartupPose pose; pose.position[channel] = value;
      EXPECT_FALSE(startup_conditions(pose_sample(tracker.observe(kPhysicsStepNs, pose))));
    }
  for (std::size_t channel = 0; channel < 12; ++channel)
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      auto sample = settled();
      if (channel < 6) sample.raw_world_velocity[channel] = value;
      else sample.raw_relative_velocity[channel - 6] = value;
      EXPECT_FALSE(startup_raw_velocity_finite(sample));
      EXPECT_FALSE(startup_conditions(sample)) << "raw channel " << channel;
    }
}

TEST(PluginExecutionGuard, StartupDuplicateGapRollbackAndResetInvalidatePoseContinuation) {
  StartupMotionTracker tracker;
  const StartupPose pose;
  tracker.observe(0, pose);
  ASSERT_TRUE(tracker.observe(kPhysicsStepNs, pose).valid);
  auto motion = tracker.observe(3 * kPhysicsStepNs, pose);
  EXPECT_FALSE(motion.valid);
  EXPECT_EQ(motion.previous_stamp_ns, kPhysicsStepNs);
  EXPECT_EQ(motion.dt_ns, 2 * kPhysicsStepNs);
  ASSERT_TRUE(tracker.observe(4 * kPhysicsStepNs, pose).valid);
  motion = tracker.observe(4 * kPhysicsStepNs, pose);
  EXPECT_FALSE(motion.valid); EXPECT_EQ(motion.dt_ns, 0);
  EXPECT_EQ(motion.previous_stamp_ns, 4 * kPhysicsStepNs);
  ASSERT_TRUE(tracker.observe(5 * kPhysicsStepNs, pose).valid);
  motion = tracker.observe(3 * kPhysicsStepNs, pose);
  EXPECT_FALSE(motion.valid); EXPECT_EQ(motion.dt_ns, -2 * kPhysicsStepNs);
  EXPECT_EQ(motion.previous_stamp_ns, 5 * kPhysicsStepNs);
  EXPECT_FALSE(tracker.observe(-1, pose).valid);
  EXPECT_FALSE(tracker.observe(0, pose).valid);
  ASSERT_TRUE(tracker.observe(kPhysicsStepNs, pose).valid);
  tracker.reset();
  motion = tracker.observe(2 * kPhysicsStepNs, pose);
  EXPECT_FALSE(motion.valid); EXPECT_EQ(motion.previous_stamp_ns, -1);
}

TEST(PluginExecutionGuard, StartupNeeds101QualifiedMotionRecordsAndTheirPredecessorPose) {
  StartupMotionTracker tracker;
  StartupAdmission admission;
  const StartupPose pose;
  EXPECT_FALSE(admission.observe(0, pose_sample(tracker.observe(0, pose))));
  for (std::int64_t i = 1; i <= 100; ++i)
    EXPECT_FALSE(admission.observe(i * kPhysicsStepNs, pose_sample(tracker.observe(i * kPhysicsStepNs, pose))));
  EXPECT_EQ(admission.stable_since_ns(), kPhysicsStepNs);
  EXPECT_EQ(admission.stable_ns(), 99 * kPhysicsStepNs);
  EXPECT_TRUE(admission.observe(101 * kPhysicsStepNs,
    pose_sample(tracker.observe(101 * kPhysicsStepNs, pose))));
  EXPECT_EQ(admission.stable_ns(), kStartupStableNs);
}

TEST(PluginExecutionGuard, StartupRetainsControllerSourceRestDespiteAStationaryPose) {
  StartupMotionTracker tracker;
  tracker.observe(0, StartupPose{});
  const auto motion = tracker.observe(kPhysicsStepNs, StartupPose{});
  ASSERT_TRUE(motion.valid);
  for (std::size_t channel : {std::size_t{0}, std::size_t{5}}) for (double sign : {-1.0, 1.0}) {
    auto sample = pose_sample(motion);
    sample.raw_relative_velocity[channel] = sign * kRestLimit;
    EXPECT_TRUE(startup_conditions(sample));
    sample.raw_relative_velocity[channel] = sign * std::nextafter(kRestLimit, std::numeric_limits<double>::infinity());
    EXPECT_FALSE(startup_conditions(sample));
  }
}

TEST(PluginExecutionGuard, StartupKeepsFiniteEngineVerticalVelocitySeparateFromPoseMotion) {
  auto sample = settled();
  sample.raw_world_velocity[2] = -0.06380227112721501;
  sample.raw_relative_velocity[2] = -0.06380227112721501;
  ASSERT_TRUE(startup_conditions(sample));
  EXPECT_DOUBLE_EQ(sample.raw_world_velocity[2], -0.06380227112721501);
  EXPECT_DOUBLE_EQ(sample.raw_relative_velocity[2], -0.06380227112721501);
  sample.base_velocity[2] = -0.002;
  EXPECT_FALSE(startup_conditions(sample));
}

static std::vector<std::string> csv_fields(const std::string& line) {
  std::vector<std::string> fields;
  std::istringstream stream(line);
  std::string field;
  while (std::getline(stream, field, ',')) fields.push_back(field);
  return fields;
}

static std::array<double, 3> world_to_body(const std::array<double, 4>& raw,
                                         const std::array<double, 3>& world) {
  const double norm = std::sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3]);
  const double x = raw[0] / norm, y = raw[1] / norm, z = raw[2] / norm, w = raw[3] / norm;
  return {(1 - 2 * (y * y + z * z)) * world[0] + 2 * (x * y + w * z) * world[1] + 2 * (x * z - w * y) * world[2],
          2 * (x * y - w * z) * world[0] + (1 - 2 * (x * x + z * z)) * world[1] + 2 * (y * z + w * x) * world[2],
          2 * (x * z + w * y) * world[0] + 2 * (y * z - w * x) * world[1] + (1 - 2 * (x * x + y * y)) * world[2]};
}

TEST(PluginExecutionGuard, StartupAdmitsTheCompleteRecordedSE3CounterexampleWithRawEvidencePreserved) {
  std::ifstream stream(std::string(AMR_STARTUP_TEST_DATA_DIR) + "/schema1_robot0_v4_startup_tail102.csv");
  ASSERT_TRUE(stream.is_open());
  std::string line;
  ASSERT_TRUE(static_cast<bool>(std::getline(stream, line)));
  const auto header = csv_fields(line);
  std::map<std::string, std::size_t> columns;
  for (std::size_t i = 0; i < header.size(); ++i) columns[header[i]] = i;
  StartupMotionTracker tracker;
  StartupAdmission admission;
  std::size_t count = 0;
  while (std::getline(stream, line)) {
    const auto fields = csv_fields(line);
    ASSERT_EQ(fields.size(), header.size());
    const auto value = [&](const char* name) { return std::stod(fields.at(columns.at(name))); };
    const auto epoch = std::stoll(fields.at(columns.at("stamp_ns")));
    StartupPose pose;
    pose.position = {value("x"), value("y"), value("z")};
    pose.quaternion = {value("qx"), value("qy"), value("qz"), value("qw")};
    const auto motion = tracker.observe(epoch, pose);
    auto sample = pose_sample(motion);
    sample.left_ground = value("left_ground_support") == 1;
    sample.right_ground = value("right_ground_support") == 1;
    sample.fault_free = value("body_contacts") == 0;
    sample.rim_velocity = {value("rim_velocity_l"), value("rim_velocity_r")};
    sample.raw_world_velocity = {value("vx"), value("vy"), value("vz"), value("wx"), value("wy"), value("wz")};
    // Schema-1 did not log all Relative channels. Reconstruct only those
    // additional channels; vx/wz remain the exact original source v/omega.
    const auto linear = world_to_body(pose.quaternion, {value("vx"), value("vy"), value("vz")});
    const auto angular = world_to_body(pose.quaternion, {value("wx"), value("wy"), value("wz")});
    sample.raw_relative_velocity = {value("v"), linear[1], linear[2], angular[0], angular[1], value("omega")};
    EXPECT_DOUBLE_EQ(sample.raw_world_velocity[2], value("vz"));
    EXPECT_GT(std::abs(sample.raw_world_velocity[2]), 0.06);
    EXPECT_EQ(value("startup_rest"), 0);
    EXPECT_EQ(value("startup_admitted"), 0);
    if (count == 0) EXPECT_FALSE(motion.valid);
    else EXPECT_TRUE(startup_conditions(sample));
    const bool admitted = admission.observe(epoch, sample);
    EXPECT_EQ(admitted, count == 101);
    ++count;
  }
  EXPECT_EQ(count, 102);
  EXPECT_TRUE(admission.admissible());
  EXPECT_EQ(admission.stable_ns(), kStartupStableNs);
}
