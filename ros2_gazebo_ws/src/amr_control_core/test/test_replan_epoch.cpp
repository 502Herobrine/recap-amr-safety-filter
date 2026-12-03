#include "amr_control_core/replan_epoch.hpp"
#include <gtest/gtest.h>
#include <limits>

using namespace amr_control_core;

TEST(ReplanEpoch, UsesTheCommonNonzeroSourceOriginAndOneHundredMillisecondPlans) {
  constexpr std::int64_t hold = 20'000'000;
  constexpr std::int64_t origin = 7'613'000'000;
  ReplanEpochSchedule schedule(hold, 5);
  for (std::int64_t k = 0; k <= 15; ++k) {
    EXPECT_EQ(schedule.advance(origin + k * hold), k % 5 == 0);
    EXPECT_EQ(schedule.origin_ns(), origin);
    EXPECT_EQ(schedule.previous_ns(), origin + k * hold);
  }
}

TEST(ReplanEpoch, LostObservationDoesNotSilentlyMoveThePlanningPhase) {
  ReplanEpochSchedule schedule(20'000'000, 5);
  ASSERT_TRUE(schedule.advance(1'000'000'000));
  ASSERT_FALSE(schedule.advance(1'020'000'000));
  EXPECT_THROW(schedule.advance(1'060'000'000), UnsupportedControlContract);
  EXPECT_EQ(schedule.previous_ns(), 1'020'000'000);
  EXPECT_FALSE(schedule.advance(1'040'000'000));
  EXPECT_FALSE(schedule.advance(1'060'000'000));
  EXPECT_FALSE(schedule.advance(1'080'000'000));
  EXPECT_TRUE(schedule.advance(1'100'000'000));
}

TEST(ReplanEpoch, DuplicateReorderedAndClockResetSourcesAreRejected) {
  ReplanEpochSchedule schedule(20'000'000, 5);
  ASSERT_TRUE(schedule.advance(1'000'000'000));
  EXPECT_THROW(schedule.advance(1'000'000'000), UnsupportedControlContract);
  EXPECT_THROW(schedule.advance(980'000'000), UnsupportedControlContract);
  EXPECT_THROW(schedule.advance(0), UnsupportedControlContract);
  EXPECT_EQ(schedule.previous_ns(), 1'000'000'000);
}

TEST(ReplanEpoch, NewSessionDiscardsTheOldOrigin) {
  ReplanEpochSchedule schedule(20'000'000, 5);
  ASSERT_TRUE(schedule.advance(1'000'000'000));
  ASSERT_FALSE(schedule.advance(1'020'000'000));
  schedule.reset();
  EXPECT_EQ(schedule.origin_ns(), -1);
  EXPECT_EQ(schedule.previous_ns(), -1);
  EXPECT_TRUE(schedule.advance(0));
  EXPECT_FALSE(schedule.advance(20'000'000));
}

TEST(ReplanEpoch, RejectsInvalidInitializationAndNegativeTime) {
  EXPECT_THROW(ReplanEpochSchedule(0, 5), std::invalid_argument);
  EXPECT_THROW(ReplanEpochSchedule(20'000'000, 0), std::invalid_argument);
  ReplanEpochSchedule schedule(20'000'000, 5);
  EXPECT_THROW(schedule.advance(-1), std::invalid_argument);
  EXPECT_EQ(schedule.origin_ns(), -1);
}

TEST(ReplanEpoch, HandlesLargePositiveEpochsWithoutLocalCounterDrift) {
  constexpr auto origin = std::numeric_limits<std::int64_t>::max() - 100'000'000;
  ReplanEpochSchedule schedule(20'000'000, 5);
  EXPECT_TRUE(schedule.advance(origin));
  for (int k = 1; k <= 5; ++k)
    EXPECT_EQ(schedule.advance(origin + k * 20'000'000), k == 5);
}
