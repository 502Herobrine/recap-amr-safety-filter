#include "amr_control_core/geometry.hpp"
#include <gtest/gtest.h>

using namespace amr_control_core;

namespace {
DriveParameters robust_drive() {
  DriveParameters d; d.residual_v_bound = 1.1; d.residual_omega_bound = .8;
  d.reserve_residual_in_raw_authority = false; return d;
}
StoppingParameters robust_stop() {
  StoppingParameters p; p.speed_tube_v = .03; p.speed_tube_w = .02; return p;
}
double independent_ramp(double a, double d, double delta, double dt) {
  double total = 0;
  for (int k = 1; k < 100 && a + k * delta < d; ++k) total += dt * (d - a - k * delta);
  return total;
}
}

TEST(SlewViability, SavedConflictHasInsufficientReserveEvenWithoutDisturbance) {
  const double a = -1.455047, v = .010362;
  EXPECT_NEAR(slew_velocity_reserve(a, 0, .3, .02), .05640376, 1e-10);
  EXPECT_NEAR(slew_velocity_reserve(a, 1.1, .3, .02), .19280752, 1e-10);
  EXPECT_GT(slew_velocity_reserve(a, 0, .3, .02), v + .03);
  auto p = robust_stop(); p.v_min = -.1;
  EXPECT_THROW(slew_viable_input_box({0, 0, 0, v, 0}, MotionMode::CRUISE, robust_drive(), p,
    {a, 0}, {.3, .3}), UnsupportedControlContract);
}

TEST(SlewViability, FiniteSumMatchesIndependentRampAndSignSymmetry) {
  for (double d : {0., .8, 1.1}) for (int k = -15; k <= 15; ++k) {
    const double a = .1 * k;
    EXPECT_NEAR(slew_velocity_reserve(a, d, .3, .02), independent_ramp(a, d, .3, .02), 1e-14);
  }
  EXPECT_THROW(slew_velocity_reserve(0, 1, 0, .02), std::invalid_argument);
}

TEST(SlewViability, MeasuredRestJitterIsInteriorAndRealBoundaryViolationIsRejected) {
  constexpr double delta_v = 1e-8;
  auto p = robust_stop(); p.speed_tube_v = .03 + delta_v;
  const auto drive = robust_drive();
  const auto reserve = slew_velocity_reserve(0, 1.1, .3, .02);
  for (double v : {-delta_v/2, delta_v/2}) {
    EXPECT_GT(v + p.speed_tube_v, reserve);
    EXPECT_NO_THROW(slew_viable_input_box((State{0,0,0,v,0}), MotionMode::CRUISE,
      drive, p, {}, (Vec2{.3,.3})));
  }
  // The existing 1e-12 comparison remains active; test strictly beyond it.
  for (double v : {-(delta_v + 2e-12), -2*delta_v}) {
    EXPECT_THROW(slew_viable_input_box((State{0,0,0,v,0}), MotionMode::CRUISE,
      drive, p, {}, (Vec2{.3,.3})), UnsupportedControlContract);
  }
}

TEST(SlewViability, EndpointOnlyRequestIsExcludedBeforeSavedConflict) {
  const auto d = robust_drive(); auto p = robust_stop(); p.v_min = -.03;
  const State s{0, 0, 0, .12, 0}; const Vec2 previous{-.8, 0};
  const auto original = net_input_box(s, MotionMode::CRUISE, d, p);
  EXPECT_LE(original.lower[0], -1.1);
  const auto box = slew_viable_input_box(s, MotionMode::CRUISE, d, p, previous, {.3, .3});
  EXPECT_GT(box.lower[0], -1.1);
  const double endpoint = s[3] + .02 * (-1.1 - 1.1);
  EXPECT_GE(endpoint, -.03);
  EXPECT_LT(endpoint + .03, slew_velocity_reserve(-1.1, 1.1, .3, .02));
}

TEST(SlewViability, EveryBoxCornerRetainsBothReservesForExtremeDisturbances) {
  const auto d = robust_drive(); auto p = robust_stop(); p.v_min = -.03;
  const Vec2 delta{.3, .3};
  for (double a : {-1.4, -.8, 0., .8, 1.4}) for (double w : {-0.4, 0., .4}) {
    const Vec2 previous{a, .2};
    const double low = -.03 + slew_velocity_reserve(a, 1.1, .3, .02);
    const double high = p.v_max - slew_velocity_reserve(-a, 1.1, .3, .02);
    for (double v : {low + 1e-9, (low + high) / 2, high - 1e-9}) {
      const State s{0, 0, 0, v, w};
      const auto box = slew_viable_input_box(s, MotionMode::CRUISE, d, p, previous, delta);
      ASSERT_TRUE(box.valid());
      const auto errors = d.residual_bounds();
      for (std::size_t axis = 0; axis < 2; ++axis) for (double u : {box.lower[axis], box.upper[axis]}) {
        EXPECT_LE(std::abs(u - previous[axis]), .3 + 1e-12);
        const double zlo = axis == 0 ? -.03 : -p.omega_max;
        const double zhi = axis == 0 ? p.v_max : p.omega_max;
        for (double error : {-errors[axis], errors[axis]}) {
          const double next = s[axis + 3] + p.dt * (u + error);
          EXPECT_GE(next - zlo + 1e-12, slew_velocity_reserve(u, errors[axis], .3, p.dt));
          EXPECT_GE(zhi - next + 1e-12, slew_velocity_reserve(-u, errors[axis], .3, p.dt));
        }
      }
    }
  }
}

TEST(SlewViability, RepeatedAdversarialHoldsKeepModeAndActualRequestMemory) {
  const auto d = robust_drive(); auto p = robust_stop(); p.v_min = -.03;
  State s{}; Vec2 previous{};
  for (int k = 0; k < 300; ++k) {
    SCOPED_TRACE(::testing::Message() << "hold=" << k << " v=" << s[3] << " w=" << s[4]
      << " previous_a=" << previous[0] << " previous_alpha=" << previous[1]);
    InputBox box;
    ASSERT_NO_THROW(box = slew_viable_input_box(s, MotionMode::CRUISE, d, p, previous, (Vec2{.3, .3})));
    const Vec2 nominal{k % 31 < 15 ? -1.5 : 1.5, k % 23 < 11 ? -1. : 1.};
    const auto u = box.clip(nominal);
    const Vec2 error{k % 17 < 8 ? -1.1 : 1.1, k % 13 < 6 ? -.8 : .8};
    s[3] += p.dt * (u[0] + error[0]); s[4] += p.dt * (u[1] + error[1]); previous = u;
    EXPECT_GE(s[3], -.03 - 1e-12); EXPECT_LE(s[3], p.v_max + 1e-12);
    EXPECT_LE(std::abs(s[4]), p.omega_max + 1e-12);
  }
}

TEST(SlewViability, DisabledSlewPreservesOriginalInputBox) {
  State s{0, 0, 0, .2, .1}; const auto d = robust_drive(); const auto p = robust_stop();
  const auto old = net_input_box(s, MotionMode::CRUISE, d, p);
  const auto box = slew_viable_input_box(s, MotionMode::CRUISE, d, p, {}, {});
  EXPECT_EQ(old.lower, box.lower); EXPECT_EQ(old.upper, box.upper);
}

TEST(SlewCapture, RestAllowsZeroAndTheMinimumTubeCoversBothMemoryBoundaries) {
  const auto d = robust_drive(); const auto p = robust_stop(); const Vec2 change{.3,.3};
  const auto floor = slew_capture_floor(d, p, change);
  EXPECT_NEAR(floor[0], .1, 1e-14); EXPECT_NEAR(floor[1], .051, 1e-14);
  const auto capture = slew_capture_input_box({}, MotionMode::YIELD_BRAKE, d, p, {}, change);
  EXPECT_TRUE(capture.box.contains({}, 1e-12));
  auto narrow = p; narrow.v_min = -.08;
  EXPECT_THROW(slew_capture_input_box({}, MotionMode::YIELD_BRAKE, d, narrow, {}, change), UnsupportedControlContract);
  const auto authority = d.net_limits(), residual = d.residual_bounds();
  for (std::size_t axis = 0; axis < 2; ++axis) for (int k = -50; k <= 50; ++k) {
    const double previous = authority[axis]*k/50;
    const double low = -floor[axis] + independent_ramp(previous,residual[axis],.3,.02);
    const double high = floor[axis] - independent_ramp(-previous,residual[axis],.3,.02);
    for (double velocity : {low, (low+high)/2, high}) {
      State s{}; Vec2 memory{}; s[axis+3] = velocity; memory[axis] = previous;
      SlewCaptureBox result;
      ASSERT_NO_THROW(result = slew_capture_input_box(s, MotionMode::YIELD_BRAKE, d, p, memory, change));
      for (double u : {result.box.lower[axis],result.box.upper[axis]}) for (double error : {-residual[axis],residual[axis]}) {
        const double next = velocity + .02*(u+error);
        const double radius = std::max(independent_ramp(u,residual[axis],.3,.02)-next,
                                      independent_ramp(-u,residual[axis],.3,.02)+next);
        EXPECT_LE(radius, floor[axis]+2e-12);
      }
    }
  }
}

TEST(SlewCapture, SavedModeSwitchRampsTheActualRequestAndNominalCaptureReachesRest) {
  const auto d = robust_drive(); const auto p = robust_stop(); const Vec2 change{.3,.3};
  State s{3.1478763212731189,-.345176, .00075,.15615450421770058,-.001190199962009993};
  Vec2 previous{-.5000964960735893,-.004190546493059992};
  EXPECT_THROW(slew_viable_input_box(s,MotionMode::YIELD_BRAKE,d,p,previous,change),UnsupportedControlContract);
  const auto initial = slew_capture_input_box(s,MotionMode::YIELD_BRAKE,d,p,previous,change);
  EXPECT_NEAR(initial.box.upper[0],previous[0]-.3,1e-12);
  for (int k = 0; k < 300; ++k) {
    const auto result = slew_capture_input_box(s,MotionMode::YIELD_BRAKE,d,p,previous,change);
    const auto u = result.box.clip({-3*s[3],-10*s[4]});
    for (std::size_t axis = 0; axis < 2; ++axis) {
      EXPECT_LE(std::abs(u[axis]-previous[axis]),.3+1e-12);
      EXPECT_LE(result.target_radius[axis],result.source_radius[axis]+1e-12);
      s[axis+3] += .02*u[axis];
    }
    previous = u;
  }
  EXPECT_LT(std::abs(s[3]),.001); EXPECT_LT(std::abs(s[4]),.001);
}

TEST(SlewCapture, AlternatingExtremeDisturbancesRetainTheShrinkingExtendedDomain) {
  const auto d = robust_drive(); const auto p = robust_stop(); const Vec2 change{.3,.3};
  State s{0,0,0,.35,.2}; Vec2 previous{};
  Vec2 last_radius{1,1};
  for (int k = 0; k < 1000; ++k) {
    SCOPED_TRACE(k);
    const auto result = slew_capture_input_box(s,MotionMode::YIELD_BRAKE,d,p,previous,change);
    const auto u = result.box.clip({-3*s[3],-10*s[4]});
    const Vec2 error{k%17<8 ? -1.1 : 1.1,k%13<6 ? -.8 : .8};
    for (std::size_t axis = 0; axis < 2; ++axis) {
      EXPECT_LE(result.source_radius[axis],last_radius[axis]+2e-12);
      EXPECT_LE(std::abs(u[axis]-previous[axis]),.3+2e-12);
      s[axis+3] += .02*(u[axis]+error[axis]);
      last_radius[axis]=result.target_radius[axis];
    }
    previous=u;
  }
  EXPECT_GE(s[3],p.v_min-1e-12); EXPECT_LE(s[3],p.v_max+1e-12);
}
