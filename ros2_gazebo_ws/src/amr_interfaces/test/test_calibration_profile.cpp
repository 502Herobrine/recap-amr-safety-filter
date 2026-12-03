#include <amr_interfaces/calibration_profile.hpp>
#include <gtest/gtest.h>

namespace cal = amr_interfaces::calibration_profile;

TEST(C02Profile, WarmAndTransitionUseActualApplyOrder) {
  for (std::uint8_t transition = 0; transition < 4; ++transition) {
    cal::C02Schedule owner;
    const std::int64_t start = 500'000'000;
    for (std::size_t k = 0; k < 11; ++k) {
      const auto requested = cal::c02_intent(0, 0.05, transition, k, true);
      const auto epoch = start + k * cal::kHoldNs;
      ASSERT_TRUE(owner.permits(epoch, 0, 0.05, transition, true, requested.brake, requested.net));
      ASSERT_EQ(owner.index(), k);  // receipt did not advance the schedule
      owner.applied(epoch, true, requested.brake);
      if (!requested.brake)
        EXPECT_FALSE(owner.permits(epoch, 0, 0.05, transition, true, false, requested.net));
    }
    EXPECT_FALSE(owner.permits(start + 11 * cal::kHoldNs, 0, 0.05, transition, true, false, {0.05, 0.0}));
  }
}

TEST(C02Profile, ReversalCannotArriveEarlyOrSkipAHold) {
  cal::C02Schedule owner;
  EXPECT_FALSE(owner.permits(500'000'000, 0, 0.05, 1, true, false, {-0.05, 0.0}));
  owner.applied(500'000'000, true, false);
  EXPECT_FALSE(owner.permits(540'000'000, 0, 0.05, 1, true, false, {0.05, 0.0}));
  EXPECT_FALSE(owner.permits(520'000'000, 0, 0.05, 1, true, false, {0.0, 0.03}));
  owner.applied(520'000'000, true, true);
  EXPECT_FALSE(owner.permits(540'000'000, 0, 0.05, 1, true, false, {0.05, 0.0}));
}

TEST(C02Profile, ZeroRequestIsAFullMotionHoldAndInactiveRobotOnlyBrakes) {
  const auto zero = cal::c02_intent(1, -0.03, 2, 10, true);
  EXPECT_FALSE(zero.brake);
  EXPECT_EQ(zero.net, (cal::Pair{0.0, 0.0}));
  cal::C02Schedule owner;
  EXPECT_FALSE(owner.permits(500'000'000, 1, -0.03, 2, false, false, {0.0, 0.0}));
  EXPECT_TRUE(owner.permits(500'000'000, 1, -0.03, 2, false, true, {0.0, 0.0}));
  EXPECT_FALSE(cal::valid_c02(0, 0.08, 0));
  EXPECT_FALSE(cal::valid_c02(1, 0.03, 4));
}
