// Source candidate tests: software phase/timing only, no plant qualification.
#include "amr_description/motor_memory.hpp"
#include <gtest/gtest.h>
#include <limits>

namespace cal = safe_amr::calibration;
namespace exec = safe_amr::execution;

TEST(ForceSession, DeactivationAfterApplyCannotRetagTheCurrentForceEpoch) {
  cal::ForceSessionRecord record;
  record.begin(820'000'000, 1);
  record.applied(820'000'000, 1);
  record.begin(820'000'000, 2);
  EXPECT_EQ(record.generation(), 1u);
  record.begin(821'000'000, 2);
  EXPECT_EQ(record.generation(), 2u);
}

TEST(ForceSession, SharedGatePeerApplyPrecedesItsOwnUpdate) {
  cal::ForceSessionRecord peer;
  peer.applied(820'000'000, 1);
  peer.begin(820'000'000, 2);
  EXPECT_EQ(peer.generation(), 1u);
}

static void force(cal::MemoryPhaseBuffer& buffer, std::int64_t epoch, const cal::Pair& memory) {
  buffer.commit_force(epoch, memory, memory, memory, {}, {}, {}, {});
}

TEST(MotorMemory, PreNextIIRUsesThePreviousForceMemory) {
  cal::MemoryPhaseBuffer buffer;
  const cal::Pair previous{0.25, -0.5};
  force(buffer, 119'000'000, previous);
  const auto source = buffer.before_next(120'000'000, previous);
  ASSERT_TRUE(source.valid);
  EXPECT_EQ(source.last_force_epoch_ns, 119'000'000);
  EXPECT_EQ(source.next_dt_ns, exec::kPhysicsStepNs);
  EXPECT_EQ(source.memory, previous);
  EXPECT_FALSE(buffer.before_next(120'000'000, {0.26, -0.5}).valid);
}

TEST(MotorMemory, PublishedCopySurvivesTheNextCommit) {
  cal::MemoryPhaseBuffer buffer;
  const cal::Pair previous{0.25, -0.5}, next{0.3, -0.4};
  force(buffer, 119'000'000, previous);
  const auto source = buffer.before_next(120'000'000, previous);
  const auto apply = buffer.before_next(120'000'000, previous);
  force(buffer, 120'000'000, next);
  EXPECT_EQ(source.memory, previous);
  EXPECT_TRUE(cal::source_apply_binding(source, apply, cal::kPreNextIIR));
  EXPECT_FALSE(buffer.before_next(120'000'000, next).valid);
  EXPECT_FALSE(cal::source_apply_binding(source, buffer.before_next(121'000'000, next), cal::kPreNextIIR));
}

TEST(MotorMemory, MissingDuplicateGapResetAndNonfiniteCannotQualify) {
  cal::MemoryPhaseBuffer buffer;
  EXPECT_FALSE(buffer.before_next(120'000'000, {}).valid);
  force(buffer, 119'000'000, {});
  EXPECT_FALSE(buffer.before_next(119'000'000, {}).valid);
  EXPECT_FALSE(buffer.before_next(121'000'000, {}).valid);
  EXPECT_FALSE(buffer.before_next(120'000'000, {std::numeric_limits<double>::quiet_NaN(), 0}).valid);
  buffer.reset();
  EXPECT_FALSE(buffer.before_next(120'000'000, {}).valid);
}

TEST(MotorMemory, CalibrationTimingHasSeparateAuthorityAndExactOriginalWindow) {
  exec::Timing timing{7, 120'000'000, 120'000'000, 120'000'000, 120'000'000, 140'000'000, false, false};
  EXPECT_TRUE(cal::calibration_timing(timing));
  EXPECT_FALSE(exec::native_contract(timing));
  timing.qualified = true;
  EXPECT_FALSE(cal::calibration_timing(timing));
  EXPECT_TRUE(exec::native_contract(timing));
  timing.qualified = false;
  timing.not_after_ns += 1;
  EXPECT_FALSE(cal::calibration_timing(timing));
  timing.not_after_ns -= 1;
  timing.hold_until_ns += 1;
  EXPECT_FALSE(cal::calibration_timing(timing));
  EXPECT_TRUE(exec::within_deadline(100, 100 + exec::kPeriodNs));
  EXPECT_FALSE(exec::within_deadline(100, 101 + exec::kPeriodNs));
}

TEST(MotorMemory, ExactlyTwelveSignedSingleAxisPulsesAndSeparateBrake) {
  const std::array<std::array<double, 3>, 2> amplitudes{{{0.02, 0.05, 0.08}, {0.01, 0.03, 0.05}}};
  std::size_t count = 0;
  for (std::uint8_t axis = 0; axis < 2; ++axis) for (const auto amplitude : amplitudes[axis])
    for (const int sign : {-1, 1}) {
      const double pulse = sign * amplitude;
      cal::Pair net{}; net[axis] = pulse;
      EXPECT_TRUE(cal::c01_pulse(axis, pulse));
      EXPECT_TRUE(cal::c01_intent(axis, pulse, false, false, net));
      net[1 - axis] = 0.01;
      EXPECT_FALSE(cal::c01_intent(axis, pulse, false, false, net));
      EXPECT_TRUE(cal::c01_intent(axis, pulse, true, true, {}));
      EXPECT_FALSE(cal::c01_intent(axis, pulse, true, false, {}));
      ++count;
    }
  EXPECT_EQ(count, 12U);
  EXPECT_FALSE(cal::c01_pulse(2, 0.02));
  EXPECT_FALSE(cal::c01_pulse(0, 0.021));
  EXPECT_FALSE(cal::c01_pulse(1, 0.0));
}

TEST(MotorMemory, ActualApplyCannotChangePhaseEpochOrMemory) {
  const cal::PreMemory source{120'000'000, 119'000'000, exec::kPhysicsStepNs, {0.25, -0.5}, true};
  auto apply = source;
  EXPECT_TRUE(cal::source_apply_binding(source, apply, cal::kPreNextIIR));
  EXPECT_FALSE(cal::source_apply_binding(source, apply, 0));
  apply.memory[0] += 1e-12;
  EXPECT_FALSE(cal::source_apply_binding(source, apply, cal::kPreNextIIR));
  apply = source; apply.epoch_ns += exec::kPhysicsStepNs;
  EXPECT_FALSE(cal::source_apply_binding(source, apply, cal::kPreNextIIR));
  apply = source; apply.valid = false;
  EXPECT_FALSE(cal::source_apply_binding(source, apply, cal::kPreNextIIR));
}
