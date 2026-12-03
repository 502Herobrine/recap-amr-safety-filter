#include "amr_control_core/finite_execution.hpp"
#include "amr_control_core/geometry.hpp"
#include <gtest/gtest.h>

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

// One translation unit for bounded standalone development verification.
// The registered library test leaves this macro unset and exercises its API.
#ifdef AMR_FINITE_EXECUTION_STANDALONE
#include "../src/finite_execution.cpp"
#endif

using namespace amr_control_core;

namespace {
FiniteAxisParameters dyadic() {
  return {2.0, 0.125, 1.0 / 512.0, 0.5, 1.0 / 64.0, 1.0 / 1024.0};
}
FiniteExecutionParameters development_parameters() {
  FiniteExecutionParameters p;
  p.model = FiniteExecutionModel::PointwiseHeldNet;
  p.tube_radii = {0.002, 0.003};
  p.finite_hold_horizon_s = 2.0;
  return p;
}
DriveParameters residual_drive() {
  DriveParameters d;
  d.residual_v_bound = 0.02;
  d.residual_omega_bound = 0.03;
  return d;
}

// Independent forward integration of unknown signed/switching residuals.
// Dyadic cases are exact in long double, so these comparisons need no tolerance.
void verify_prefixes(const FiniteAxisState& observation, const FiniteAxisParameters& p) {
  const auto c = finite_axis_contract(observation, p);
  ASSERT_TRUE(c.admitted) << finite_execution_reason(c.reason);
  constexpr int pieces = 128;
  for (int sample = 0; sample <= 8; ++sample) {
    const long double initial = static_cast<long double>(observation.lower) +
      (static_cast<long double>(observation.upper) - observation.lower) * sample / 8;
    for (const double a : {c.net_lower, std::clamp((c.net_lower + c.net_upper) / 2, c.net_lower, c.net_upper), c.net_upper}) {
      for (int pattern = 0; pattern < 4; ++pattern) {
        long double actual = initial;
        const long double prefix_bound = std::max(std::abs(initial), static_cast<long double>(p.tube_radius));
        for (int k = 0; k < pieces; ++k) {
          const int sign = pattern == 0 ? 1 : pattern == 1 ? -1 :
            pattern == 2 ? (k < pieces / 2 ? 1 : -1) : (k < pieces / 2 ? -1 : 1);
          actual += (static_cast<long double>(a) + sign * p.residual_bound) * p.control_period_s / pieces;
          ASSERT_LE(std::abs(actual), prefix_bound) << "sample=" << sample << " pattern=" << pattern << " prefix=" << k;
        }
        const long double target = std::max(static_cast<long double>(p.tube_radius),
          std::abs(initial) - static_cast<long double>(p.stop_rate) * p.control_period_s);
        ASSERT_LE(std::abs(actual), target) << "initial=" << static_cast<double>(initial) << " command=" << a;
        if (initial > p.tube_radius) EXPECT_GE(actual, -p.tube_radius);
        if (initial < -p.tube_radius) EXPECT_LE(actual, p.tube_radius);
      }
    }
  }
}
}  // namespace

TEST(FiniteExecution, ClosedTubeBoundaryHoldsForEveryUnknownResidualPrefix) {
  const auto p = dyadic();
  ASSERT_EQ(p.tube_radius, p.residual_bound * p.control_period_s);
  for (int k = -8; k <= 8; ++k) verify_prefixes({p.tube_radius * k / 8, p.tube_radius * k / 8}, p);
}

TEST(FiniteExecution, OutsidePositiveAndNegativeStatesMakeOriginalRateProgress) {
  auto p = dyadic();
  for (const double s : {-0.25, -0.125, 0.125, 0.25}) verify_prefixes({s, s}, p);
}

TEST(FiniteExecution, LastPartialStopPeriodEntersTubeWithoutOppositeOvershoot) {
  const auto p = dyadic();
  const double near = p.tube_radius + p.stop_rate * p.control_period_s / 2;
  for (const double s : {-near, near}) {
    const auto c = finite_axis_contract({s, s}, p);
    ASSERT_TRUE(c.admitted);
    EXPECT_TRUE(c.endpoint_in_tube);
    verify_prefixes({s, s}, p);
  }
}

TEST(FiniteExecution, ActualSpeedIntervalsPreservePerStateProgress) {
  auto p = dyadic();
  p.tube_radius *= 4;
  for (const FiniteAxisState s : {FiniteAxisState{-0.25, -0.125}, FiniteAxisState{0.125, 0.25},
      FiniteAxisState{-p.tube_radius / 2, p.tube_radius / 2}}) verify_prefixes(s, p);
}

TEST(FiniteExecution, ExcessSpeedUncertaintyMakesWholeHoldIntervalEmpty) {
  const FiniteAxisParameters p{2.0, 0.125, 1.0 / 256, 0.5, 1.0 / 64, 1.0 / 1024};
  const auto c = finite_axis_contract({-1.0 / 256, 1.0 / 256}, p);
  EXPECT_FALSE(c.admitted);
  EXPECT_EQ(c.reason, FiniteExecutionReason::EmptyRobustNetInterval);
}

TEST(FiniteExecution, OneHoldAdmissionDoesNotInventFutureObserverTubeFeasibility) {
  auto p = dyadic(); p.tube_radius *= 4;
  const FiniteAxisState uncertain{0.125, 0.25};
  ASSERT_TRUE(finite_axis_contract(uncertain, p).admitted);
  const auto b = finite_axis_stopping_budget(uncertain, p, 1.0);
  EXPECT_FALSE(b.admitted);
  EXPECT_EQ(b.reason, FiniteExecutionReason::TubeBelowObservationAndResidualHold);
}

TEST(FiniteExecution, NewFiniteLawKeepsDefaultStopRateUnderNonzeroYawResidual) {
  DriveParameters d; d.residual_omega_bound = 0.03;
  const auto c = finite_execution_contract(State{}, d, StoppingParameters{}, development_parameters());
  ASSERT_GT(StoppingParameters{}.alpha_stop, d.net_limits()[1] / 2);
  ASSERT_LE(StoppingParameters{}.alpha_stop + d.residual_omega_bound, d.net_limits()[1]);
  EXPECT_TRUE(c.admitted);
}

TEST(FiniteExecution, SingletonZeroCommandCannotClaimExactRestWithUnknownResidual) {
  const auto p = dyadic();
  const auto c = finite_axis_contract({0.0, 0.0}, p);
  ASSERT_TRUE(c.admitted);
  EXPECT_EQ(c.net_lower, 0.0); EXPECT_EQ(c.net_upper, 0.0);
  const double positive_end = p.residual_bound * p.control_period_s;
  const double negative_end = -positive_end;
  EXPECT_GT(positive_end, 0.0); EXPECT_LT(negative_end, 0.0);
  EXPECT_EQ(positive_end, p.tube_radius); EXPECT_EQ(negative_end, -p.tube_radius);
}

TEST(FiniteExecution, AveragedEndpointResidualDoesNotCoverAnOutwardMiddlePrefix) {
  const auto p = dyadic();
  const double observed = p.tube_radius;
  const double middle = observed + p.residual_bound * p.control_period_s / 2;
  const double endpoint = middle - p.residual_bound * p.control_period_s / 2;
  EXPECT_EQ(endpoint, observed);
  EXPECT_GT(middle, p.tube_radius);
  const auto c = finite_axis_contract({observed, observed}, p);
  ASSERT_TRUE(c.admitted);
  EXPECT_LT(c.net_upper, 0.0);  // a=0 is refused despite its zero averaged residual
}

TEST(FiniteExecution, TubeSmallerThanResidualTimesPeriodIsRefused) {
  auto p = dyadic(); p.tube_radius /= 2;
  const auto c = finite_axis_contract({0.0, 0.0}, p);
  EXPECT_FALSE(c.admitted);
  EXPECT_EQ(c.reason, FiniteExecutionReason::TubeBelowResidualHold);
}

TEST(FiniteExecution, NewFiniteProofNeedsRobustAuthorityAndKeepsOriginalRate) {
  auto p = dyadic(); p.net_limit = 0.75; p.stop_rate = 0.5;
  const auto c = finite_axis_contract({0.25, 0.25}, p);
  ASSERT_GT(p.stop_rate, p.net_limit / 2);
  ASSERT_LE(p.stop_rate + p.residual_bound, p.net_limit);
  EXPECT_TRUE(c.admitted);
  EXPECT_EQ(p.stop_rate, 0.5);
  verify_prefixes({0.25, 0.25}, p);
}

TEST(FiniteExecution, OriginalHalfAuthorityAloneCanLeaveInsufficientRobustBraking) {
  FiniteAxisParameters p{1.0, 0.625, 1.0 / 64, 0.5, 1.0 / 64, 1.0 / 1024};
  ASSERT_LE(p.stop_rate, p.net_limit / 2);
  const auto c = finite_axis_contract({0.25, 0.25}, p);
  EXPECT_FALSE(c.admitted);
  EXPECT_EQ(c.reason, FiniteExecutionReason::InsufficientRobustStopAuthority);
  const double best_worst_endpoint = 0.25 + (-p.net_limit + p.residual_bound) * p.control_period_s;
  EXPECT_GT(best_worst_endpoint, 0.25 - p.stop_rate * p.control_period_s);
}

TEST(FiniteExecution, BudgetContainsDiscreteTrapezoidsAndBothSamplingRemainders) {
  const auto p = dyadic();
  const double q = 0.125;
  const auto b = finite_axis_stopping_budget({q, q}, p, 2.0);
  ASSERT_TRUE(b.admitted);
  const auto steps = static_cast<unsigned>(std::ceil((q - p.tube_radius) / (p.stop_rate * p.control_period_s)));
  long double trapezoid = 0;
  for (unsigned k = 0; k < steps; ++k) {
    const long double first = std::max(static_cast<long double>(p.tube_radius),
      static_cast<long double>(q) - k * static_cast<long double>(p.stop_rate) * p.control_period_s);
    const long double second = std::max(static_cast<long double>(p.tube_radius),
      static_cast<long double>(q) - (k + 1) * static_cast<long double>(p.stop_rate) * p.control_period_s);
    trapezoid += (first + second) * p.control_period_s / 2;
  }
  EXPECT_GE(b.stopping_periods_upper, steps);
  EXPECT_GE(static_cast<long double>(b.sampled_stop_distance_upper), trapezoid);
  EXPECT_GT(b.control_period_remainder_upper, 0.0);
  EXPECT_GT(b.physics_edge_remainder_upper, 0.0);
  EXPECT_GE(b.finite_hold_distance_upper, 2 * p.tube_radius);
  EXPECT_GE(static_cast<long double>(b.total_distance_upper), trapezoid +
    b.physics_edge_remainder_upper + static_cast<long double>(2) * p.tube_radius);
}

TEST(FiniteExecution, TwentyMsAndOneMsBudgetsRoundOutwardInTheirOriginalUnits) {
  const FiniteAxisParameters p{1.2, 0.1, 0.003, 0.5, 0.02, 0.001};
  const auto b = finite_axis_stopping_budget({0.17, 0.17}, p, 3.0);
  ASSERT_TRUE(b.admitted);
  const long double d = p.control_period_s, h = p.physics_step_s;
  const long double control = p.tube_radius * d + p.stop_rate * d * d / 8;
  const long double physics = static_cast<long double>(0.17) * h +
    (static_cast<long double>(p.net_limit) + p.residual_bound) * h * h / 2;
  EXPECT_GE(static_cast<long double>(b.control_period_remainder_upper), control);
  EXPECT_GE(static_cast<long double>(b.physics_edge_remainder_upper), physics);
  EXPECT_GE(static_cast<long double>(b.finite_hold_distance_upper), static_cast<long double>(p.tube_radius) * 3);
}

TEST(FiniteExecution, FiniteHoldingDriftScalesWithHorizonAndIsNeverZeroRest) {
  const auto p = dyadic();
  const auto a = finite_axis_stopping_budget({p.tube_radius, p.tube_radius}, p, 1.0);
  const auto b = finite_axis_stopping_budget({p.tube_radius, p.tube_radius}, p, 2.0);
  ASSERT_TRUE(a.admitted); ASSERT_TRUE(b.admitted);
  EXPECT_EQ(a.stopping_periods_upper, 0U);
  EXPECT_EQ(a.sampled_stop_distance_upper, 0.0);
  EXPECT_EQ(b.finite_hold_distance_upper, 2 * a.finite_hold_distance_upper);
  EXPECT_GT(a.finite_hold_distance_upper, 0.0);
}

TEST(FiniteExecution, DualAxisRawMappingUsesOriginalDriveWithoutChangingInputAuthority) {
  const auto d = residual_drive(); const auto p = development_parameters();
  const State state{1.0, 0.0, 0.1, -0.07, 0.04};
  const auto c = finite_execution_contract(state, d, StoppingParameters{}, p);
  ASSERT_TRUE(c.admitted) << finite_execution_reason(c.reason);
  const auto original = actuator_box_for_net(state, c.net_box, d);
  EXPECT_EQ(c.raw_box.lower, original.lower); EXPECT_EQ(c.raw_box.upper, original.upper);
  for (const double v : {c.raw_box.lower[0], c.raw_box.upper[0]})
    for (const double w : {c.raw_box.lower[1], c.raw_box.upper[1]}) {
      const auto net = net_acceleration(state, {v, w}, d);
      const auto back = raw_control(state, net, d);
      EXPECT_NEAR(back[0], v, 2 * std::numeric_limits<double>::epsilon());
      EXPECT_NEAR(back[1], w, 2 * std::numeric_limits<double>::epsilon());
      EXPECT_GE(v, d.a_min); EXPECT_LE(v, d.a_max);
      EXPECT_GE(w, -d.alpha_max); EXPECT_LE(w, d.alpha_max);
    }
}

TEST(FiniteExecution, OriginalExactStoppingAndHoldGuardsRemainInForce) {
  const auto d = residual_drive();
  for (const auto mode : {MotionMode::YIELD_BRAKE, MotionMode::YIELD_REV_STOP,
                         MotionMode::YIELD_REV_CRUISE, MotionMode::YIELD_HOLD})
    EXPECT_THROW(net_input_box(State{}, mode, d, StoppingParameters{}), std::invalid_argument);
  DriveParameters nominal;
  nominal.alpha_max = 1.1;  // zero residual, but original alpha_stop exceeds L/2
  ASSERT_EQ(nominal.residual_omega_bound, 0.0);
  ASSERT_GT(StoppingParameters{}.alpha_stop, nominal.net_limits()[1] / 2);
  EXPECT_THROW(net_input_box(State{}, MotionMode::YIELD_BRAKE, nominal, StoppingParameters{}), std::invalid_argument);
}

TEST(FiniteExecution, DualBudgetsIncludeInitialPoseAndCornerRotation) {
  const auto d = residual_drive(); auto p = development_parameters();
  p.position_error_m = 0.001; p.yaw_error_rad = 0.002;
  const Rectangle shape{};
  const auto b = finite_execution_stopping_budget(State{0, 0, 0, 0.1, -0.15}, d, StoppingParameters{}, shape, p);
  ASSERT_TRUE(b.admitted) << finite_execution_reason(b.reason);
  const long double radius = std::sqrt(static_cast<long double>(shape.half_length) * shape.half_length +
                                      static_cast<long double>(shape.half_width) * shape.half_width);
  const long double centre = static_cast<long double>(p.position_error_m) + b.axes[0].total_distance_upper;
  const long double yaw = static_cast<long double>(p.yaw_error_rad) + b.axes[1].total_distance_upper;
  EXPECT_GE(static_cast<long double>(b.centre_position_upper_m), centre);
  EXPECT_GE(static_cast<long double>(b.yaw_upper_rad), yaw);
  EXPECT_GE(static_cast<long double>(b.body_point_motion_upper_m), centre + radius * yaw);
  EXPECT_GE(static_cast<long double>(b.finite_hold_body_motion_upper_m),
    b.axes[0].finite_hold_distance_upper + radius * b.axes[1].finite_hold_distance_upper);
}

TEST(FiniteExecution, UndeclaredAverageModelDelayAndLateralMotionAreRefused) {
  const auto d = residual_drive(); auto p = development_parameters();
  p.model = FiniteExecutionModel::Unspecified;
  EXPECT_EQ(finite_execution_contract(State{}, d, StoppingParameters{}, p).reason, FiniteExecutionReason::UnsupportedModel);
  p.model = FiniteExecutionModel::PointwiseHeldNet; p.source_to_apply_delay_s = 0.01;
  EXPECT_EQ(finite_execution_contract(State{}, d, StoppingParameters{}, p).reason, FiniteExecutionReason::UnsupportedApplyDelay);
  p.source_to_apply_delay_s = 0; p.lateral_speed_bound = 0.001;
  EXPECT_EQ(finite_execution_contract(State{}, d, StoppingParameters{}, p).reason, FiniteExecutionReason::UnsupportedLateralMotion);
}

TEST(FiniteExecution, NonfiniteReversedAndExtremeInputsFailBeforeQualification) {
  auto p = dyadic();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(finite_axis_contract({nan, 0}, p).reason, FiniteExecutionReason::InvalidStateInterval);
  EXPECT_EQ(finite_axis_contract({1, -1}, p).reason, FiniteExecutionReason::InvalidStateInterval);
  EXPECT_EQ(finite_axis_contract({1e-300, 1e-300}, p).reason, FiniteExecutionReason::UnsupportedNumericRange);
  p.physics_step_s = p.control_period_s * 2;
  EXPECT_EQ(finite_axis_contract({0, 0}, p).reason, FiniteExecutionReason::InvalidParameters);
  auto d = residual_drive(); d.b_v = 0;
  EXPECT_EQ(finite_execution_contract(State{}, d, StoppingParameters{}, development_parameters()).reason, FiniteExecutionReason::InvalidDrive);
  auto state = State{}; state[0] = nan;
  EXPECT_EQ(finite_execution_contract(state, residual_drive(), StoppingParameters{}, development_parameters()).reason, FiniteExecutionReason::InvalidState);
}

TEST(FiniteExecution, NonfiniteOrUnboundedStoppingHorizonIsRefused) {
  const auto p = dyadic();
  EXPECT_EQ(finite_axis_stopping_budget({0, 0}, p, std::numeric_limits<double>::infinity()).reason,
            FiniteExecutionReason::InvalidParameters);
  EXPECT_EQ(finite_axis_stopping_budget({1e20, 1e20}, p, 1.0).reason, FiniteExecutionReason::EmptyRobustNetInterval);
  EXPECT_EQ(finite_axis_stopping_budget({1e14, 1e14}, p, 1.0).reason, FiniteExecutionReason::NonfiniteBudget);
}

TEST(FiniteExecution, NonDyadicInputBoundsAndBudgetsExportForExactRationalAudit) {
  std::ostringstream csv;
  csv << std::setprecision(17);
  csv << "lo,hi,L,r,S,rate,dt,h,T,net_lo,net_hi,N,time,Dcont,R20,Dstop,R1,Dhold,Dtotal\n";
  for (int k = 1; k <= 256; ++k) {
    const double r = (k % 17 + 1) * 0.007;
    const FiniteAxisParameters p{1.2, r, (k % 5 + 2) * 0.003 + r * 0.02, 0.5, 0.02, 0.001};
    const double centre = (k - 128) * 0.00713, uncertainty = (k % 3) * 0.0003;
    const FiniteAxisState s{centre - uncertainty, centre + uncertainty};
    const auto c = finite_axis_contract(s, p);
    const auto b = finite_axis_stopping_budget(s, p, 2.3);
    ASSERT_TRUE(c.admitted) << k << ':' << finite_execution_reason(c.reason);
    ASSERT_TRUE(b.admitted) << k << ':' << finite_execution_reason(b.reason);
    for (const double initial : {s.lower, s.upper}) {
      const long double decrement = static_cast<long double>(p.stop_rate) * p.control_period_s;
      const long double lower = -std::max(static_cast<long double>(p.tube_radius), -initial - decrement);
      const long double upper = std::max(static_cast<long double>(p.tube_radius), initial - decrement);
      for (const double a : {c.net_lower, c.net_upper}) {
        const long double low_end = static_cast<long double>(initial) +
          (static_cast<long double>(a) - p.residual_bound) * p.control_period_s;
        const long double high_end = static_cast<long double>(initial) +
          (static_cast<long double>(a) + p.residual_bound) * p.control_period_s;
        ASSERT_GE(low_end, lower) << "case=" << k;
        ASSERT_LE(high_end, upper) << "case=" << k;
      }
    }
    csv << s.lower << ',' << s.upper << ',' << p.net_limit << ',' << p.residual_bound << ',' << p.tube_radius << ','
        << p.stop_rate << ',' << p.control_period_s << ',' << p.physics_step_s << ',' << 2.3 << ','
        << c.net_lower << ',' << c.net_upper << ',' << b.stopping_periods_upper << ',' << b.stopping_time_upper_s << ','
        << b.continuous_stop_distance_upper << ',' << b.control_period_remainder_upper << ','
        << b.sampled_stop_distance_upper << ',' << b.physics_edge_remainder_upper << ','
        << b.finite_hold_distance_upper << ',' << b.total_distance_upper << '\n';
  }
  RecordProperty("exact_rational_samples_csv", csv.str());
}
