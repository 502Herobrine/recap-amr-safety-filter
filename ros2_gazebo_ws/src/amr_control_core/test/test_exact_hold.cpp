#include "amr_control_core/exact_hold.hpp"
#include "amr_control_core/controller.hpp"
#include <gtest/gtest.h>

using namespace amr_control_core;
namespace {
const InputBox zero{{0, 0}, {0, 0}}, moving{{-1, -1}, {1, 1}};
ExactHoldDecision decision(double drift, const std::array<bool, 2>& q, bool project = true,
                          double mi = 0.0, double mj = 0.0,
                          ResponsibilityInterval interval = {0.0, 1.0}, bool fallback = false) {
  return exact_hold_decision(0.5, interval, drift, q[0] ? zero : moving, q[1] ? zero : moving,
    q[0] ? 0.0 : 1.0, q[1] ? 0.0 : 1.0, mi, mj, fallback, false, project, q);
}
}  // namespace

TEST(ExactHold, PositiveDriftSelectsOriginalFullSignedBoundaryForEitherSingleton) {
  const auto left = exact_hold_decision(0.5, {0.0, 3.0}, 4.0, zero, moving, 0.0, 8.0, 0.0, 0.0,
    false, false, true, {true, false});
  ASSERT_TRUE(left.selected); EXPECT_EQ(left.boundary_gamma, 0.0);
  EXPECT_EQ(left.released_drift, 2.0); EXPECT_EQ(left.held_residual, 0.0); EXPECT_TRUE(left.changed);
  const auto right = exact_hold_decision(0.5, {-2.0, 1.0}, 4.0, moving, zero, 8.0, 0.0, 0.0, 0.0,
    false, false, true, {false, true});
  ASSERT_TRUE(right.selected); EXPECT_EQ(right.boundary_gamma, 1.0);
  EXPECT_EQ(right.released_drift, 2.0); EXPECT_EQ(right.held_residual, 0.0); EXPECT_TRUE(right.changed);
}

TEST(ExactHold, ZeroNegativeAndNonfiniteDriftKeepOriginalBaseline) {
  for (double drift : {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    const auto result = decision(drift, {true, false});
    EXPECT_FALSE(result.selected); EXPECT_EQ(result.reason, ExactHoldReason::DriftNotPositive);
    EXPECT_EQ(result.boundary_gamma, 0.5); EXPECT_EQ(result.held_residual, 0.0);
  }
}

TEST(ExactHold, AnyActualMarginOrNonSingletonBlocksEliminationWithoutTolerance) {
  const auto tiny_margin = decision(4.0, {true, false}, true, std::numeric_limits<double>::denorm_min());
  EXPECT_FALSE(tiny_margin.selected); EXPECT_EQ(tiny_margin.reason, ExactHoldReason::NonzeroActualRowMargin);
  const InputBox almost_zero{{0, 0}, {std::numeric_limits<double>::denorm_min(), 0}};
  const auto loose = exact_hold_decision(0.5, {0, 1}, 4.0, almost_zero, moving, 0.0, 1.0, 0.0, 0.0,
    false, false, true, {true, false});
  EXPECT_FALSE(loose.selected); EXPECT_EQ(loose.reason, ExactHoldReason::HeldDomainNotExactZeroSingleton);
  const auto capacity = exact_hold_decision(0.5, {0, 1}, 4.0, zero, moving,
    std::numeric_limits<double>::denorm_min(), 1.0, 0.0, 0.0, false, false, true, {true, false});
  EXPECT_FALSE(capacity.selected); EXPECT_EQ(capacity.reason, ExactHoldReason::HeldDomainNotExactZeroSingleton);
}

TEST(ExactHold, CapabilityAndCompletePrefixRemainRequired) {
  EXPECT_EQ(decision(4.0, {true, false}, false).reason, ExactHoldReason::ProjectionDisabled);
  EXPECT_EQ(decision(4.0, {false, false}).reason, ExactHoldReason::NoQualifiedHold);
  EXPECT_EQ(decision(4.0, {true, true}).reason, ExactHoldReason::BothEndsHold);
  EXPECT_EQ(decision(4.0, {true, false}, true, 0, 0, {0, 1}, true).reason, ExactHoldReason::EmptyPrefixSupport);
  EXPECT_EQ(decision(4.0, {true, false}, true, 0, 0, {1, -1}).reason, ExactHoldReason::EmptyResponsibilityInterval);
}

TEST(ExactHold, NonExactOrNonfiniteBoundaryAndNegativeReleasedDriftAreRejected) {
  const auto non_tight = decision(4.0, {true, false}, true, 0, 0,
    {std::numeric_limits<double>::denorm_min(), 1.0});
  EXPECT_EQ(non_tight.reason, ExactHoldReason::HoldBoundaryNotExactlyTight); EXPECT_EQ(non_tight.boundary_gamma, 0.5);
  const auto infinite = decision(4.0, {true, false}, true, 0, 0,
    {-std::numeric_limits<double>::infinity(), 1.0});
  EXPECT_EQ(infinite.reason, ExactHoldReason::NonfiniteHoldBoundary);
  const auto negative_credit = exact_hold_decision(-1.0, {0, 1}, 4.0, zero, moving, 0, 1, 0, 0,
    false, false, true, {true, false});
  EXPECT_EQ(negative_credit.reason, ExactHoldReason::InvalidReleasedDrift); EXPECT_EQ(negative_credit.boundary_gamma, -1.0);
}

TEST(ExactHold, OfflineOwnerAndNominalWholeFleetAreRequiredForExactRest) {
  ControllerConfig config; FleetInput input;
  input.modes[0] = MotionMode::YIELD_HOLD;
  EXPECT_FALSE(exact_hold_f1_qualified(config, input, 0, zero, zero));
  input.deterministic_f1_plant_offline = true;
  ASSERT_TRUE(exact_hold_f1_qualified(config, input, 0, zero, zero));
  input.states[0][3] = 1e-15;
  EXPECT_FALSE(exact_hold_f1_qualified(config, input, 0, zero, zero)); input.states[0][3] = 0.0;
  input.modes[0] = MotionMode::CRUISE;
  EXPECT_FALSE(exact_hold_f1_qualified(config, input, 0, zero, zero)); input.modes[0] = MotionMode::YIELD_HOLD;
  config.drives[1].residual_v_bound = 1e-15;
  EXPECT_FALSE(exact_hold_f1_qualified(config, input, 0, zero, zero)); config.drives[1].residual_v_bound = 0.0;
  config.execution_delay_ns = 1;
  EXPECT_FALSE(exact_hold_f1_qualified(config, input, 0, zero, zero)); config.execution_delay_ns = 0;
  config.source_position_error_m = 1e-15;
  EXPECT_FALSE(exact_hold_f1_qualified(config, input, 0, zero, zero)); config.source_position_error_m = 0.0;
  config.robustness.drift_error = 1e-15;
  EXPECT_FALSE(exact_hold_f1_qualified(config, input, 0, zero, zero)); config.robustness.drift_error = 0.0;
  EXPECT_FALSE(exact_hold_f1_qualified(config, input, 0, moving, zero));
  EXPECT_FALSE(exact_hold_f1_qualified(config, input, 0, zero, moving));
}
