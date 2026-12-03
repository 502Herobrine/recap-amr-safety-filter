#include "amr_control_core/controller.hpp"
#include <gtest/gtest.h>

using namespace amr_control_core;

TEST(Controller, InflationIsSeparateFromThePhysicalLineAndSamplingReserves) {
  for (double rho : {0., .01, .03}) {
    const auto c = config_from_json(
      R"({"common":{"shape":{"half_length":0.5,"half_width":0.3},"clearance_budget":{"rho_m":)" + std::to_string(rho) +
      R"(}},"scenario":{"world":{"type":"corridor","x_min":-5,"x_max":5,"width":1.38},
      "initial_states":[[-3,0,0,0,0],[3,0,3.14,0,0]],"goals":[[3,0,0],[-3,0,3.14]]}})");
    EXPECT_EQ(c.required_clearance, .020);
    EXPECT_EQ(c.wall_sampling.reserve, .0005); EXPECT_EQ(c.pair_sampling_reserve, .0005);
    EXPECT_NEAR(c.geometry.wall_clearance - c.wall_sampling.reserve, .020 + rho, 1e-14);
    EXPECT_NEAR(c.geometry.pair_clearance - c.pair_sampling_reserve, .020 + 2 * rho, 1e-14);
  }
}

TEST(Controller, FreshPositionWallDomainUsesTheCompleteProjectedPeriod) {
  ControllerConfig c;
  c.geometry.wall_clearance = .0215; c.geometry.pair_clearance = .0225;
  c.required_clearance = .020; c.wall_sampling.reserve = c.pair_sampling_reserve = .0005;
  c.braking.a_eff = .5; c.braking.k2 = c.robustness.k2 = 2;
  c.walls.push({{0, -1}, .69, "lower"}); c.walls.push({{0, 1}, .69, "upper"});
  FleetInput input;
  input.states[0] = {-1.6404700948157123, -.2835616498863991, -.1808537091085569,
                    .29579129141393895, .11820741688547783};
  input.states[1] = {1.6314167029910576, .27427048375109775, 2.9414503679149555,
                    .29994617191823, .13225649624934074};
  input.epoch_ns = 4'200'000'000;
  Controller controller(c);
  const auto result = controller.step(input);
  for (std::size_t i = 0; i < input.count; ++i) {
    EXPECT_EQ(result.robots[i].tier, 1);
    EXPECT_TRUE(result.robots[i].static_support_nonempty);
    const auto period = wall_cycle_rows(input.states[i], c.shapes[i], c.drives[i], c.walls[0],
      c.geometry.wall_clearance - c.wall_sampling.reserve, c.stopping.dt, result.robots[i].net_box);
    ASSERT_TRUE(period.admissible); EXPECT_EQ(period.rows.size, 4u);
    EXPECT_GE(period.minimum_cycle_lower_bound({result.robots[i].raw_control, {0, 0}}), -1e-12);
  }
  EXPECT_LT(result.robots[0].wall_h, 0);
  EXPECT_NEAR(c.geometry.wall_clearance - c.wall_sampling.reserve - c.required_clearance, .001, 1e-14);
}

TEST(Controller, PoseSensorDelayAddsMotionToCurrentTickPoseBounds) {
  for (double age : {.02, .04}) {
    const auto c = config_from_json(
      R"({"common":{"shape":{"half_length":0.5,"half_width":0.3},
      "drive":{"residual_v_bound":1.1,"residual_omega_bound":0.8}},
      "observation":{"position_error_m":0.001,"yaw_error_rad":0.005,"pose_delay_s":)" + std::to_string(age) +
      R"(},"scenario":{"world":{"type":"corridor","x_min":-5,"x_max":5,"width":1.38},
      "initial_states":[[-3,0,0,0,0],[3,0,3.14,0,0]],"goals":[[3,0,0],[-3,0,3.14]]}})");
    EXPECT_NEAR(c.source_position_error_m, .001 + .622 * age, 1e-14);
    EXPECT_NEAR(c.source_yaw_error_rad, .005 + .616 * age, 1e-14);
    EXPECT_EQ(c.source_speed_error, 0.); EXPECT_EQ(c.source_yaw_rate_error, 0.);
  }
}

TEST(Controller, AngularSlewIsAHardNetBoxBeforeSafetyAndResponsibility) {
  ControllerConfig c;
  c.angular_slew_limit_radps2 = .3;
  FleetInput input;
  input.states[0] = {-3, -.345, 0, 0, 0}; input.states[1] = {3, .345, kPi, 0, 0};
  input.nominal_provided = true; input.references_provided = false;
  input.nominal_controls[0] = input.nominal_controls[1] = {0, 1};
  input.previous_applied_provided.fill(true); input.previous_applied_epoch_ns.fill(-20'000'000);
  Controller controller(c);
  const auto result = controller.step(input);
  for (std::size_t i = 0; i < input.count; ++i) {
    const auto& robot = result.robots[i];
    EXPECT_EQ(robot.net_box.lower[1], -.3); EXPECT_EQ(robot.net_box.upper[1], .3);
    EXPECT_TRUE(robot.angular_slew_active); EXPECT_EQ(robot.angular_slew_anchor, 0);
    EXPECT_EQ(robot.tier, 1); EXPECT_LE(std::abs(robot.net_control[1]), .3 + 1e-12);
  }
}

TEST(Controller, AngularSlewFallbackRetainsThePreviousActualRequestAnchor) {
  ControllerConfig c; c.angular_slew_limit_radps2 = .3; c.sampled_wall_braking = true;
  c.braking.a_eff = .5; c.geometry.wall_clearance = c.geometry.pair_clearance = .0205;
  c.walls.push({{0, -1}, .69, "lower"}); c.walls.push({{0, 1}, .69, "upper"});
  FleetInput input;
  input.states[0] = {-3, -.345, 0, 0, -.5}; input.states[1] = {3, .345, kPi, 0, 0};
  input.nominal_provided = true; input.references_provided = false;
  input.previous_applied_provided.fill(true); input.previous_applied_epoch_ns.fill(-20'000'000);
  input.previous_applied_alpha[0] = -.3;
  Controller controller(c);
  const auto result = controller.step(input);
  EXPECT_EQ(result.robots[0].tier, 2);
  EXPECT_TRUE(result.robots[0].algebraic_feasible);
  EXPECT_LE(std::abs(result.robots[0].net_control[1] + .3), .3 + 1e-12);
}

TEST(Controller, AngularSlewRejectsMissingStaleAndConflictingAnchors) {
  ControllerConfig c; c.angular_slew_limit_radps2 = .3;
  FleetInput input; input.states[0][0] = -3; input.states[1][0] = 3;
  Controller controller(c);
  EXPECT_THROW(controller.step(input), UnsupportedControlContract);
  input.previous_applied_provided.fill(true);
  EXPECT_THROW(controller.step(input), UnsupportedControlContract);
  input.previous_applied_epoch_ns.fill(-20'000'000);
  input.previous_applied_alpha[0] = 2;
  EXPECT_THROW(controller.step(input), UnsupportedControlContract);
  input.previous_applied_alpha[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(controller.step(input), UnsupportedControlContract);
}

TEST(Controller, DualSlewUsesActualRequestsBeforeTheHardSafetyQP) {
  ControllerConfig c; c.angular_slew_limit_radps2 = .3; c.linear_slew_limit_mps2 = .3;
  FleetInput input;
  input.states[0] = {-3, -.345, 0, 0, 0}; input.states[1] = {3, .345, kPi, 0, 0};
  input.nominal_provided = true; input.references_provided = false;
  input.nominal_controls[0] = input.nominal_controls[1] = {1, 1};
  input.previous_applied_provided.fill(true); input.previous_applied_epoch_ns.fill(-20'000'000);
  input.previous_applied_acceleration.fill(.1); input.previous_applied_alpha.fill(-.1);
  Controller controller(c);
  const auto result = controller.step(input);
  for (std::size_t i = 0; i < input.count; ++i) {
    const auto& robot = result.robots[i];
    EXPECT_TRUE(robot.linear_slew_active); EXPECT_EQ(robot.linear_slew_anchor, .1);
    EXPECT_EQ(robot.net_box.lower[0], 0); EXPECT_NEAR(robot.net_box.upper[0], .4, 1e-12);
    EXPECT_NEAR(robot.net_box.lower[1], -.4, 1e-12); EXPECT_NEAR(robot.net_box.upper[1], .2, 1e-12);
    EXPECT_EQ(robot.tier, 1);
    EXPECT_LE(std::abs(robot.net_control[0] - .1), .3 + 1e-12);
    EXPECT_LE(std::abs(robot.net_control[1] + .1), .3 + 1e-12);
  }
}

TEST(Controller, DualSlewRemainsHardDuringSafetyFallback) {
  ControllerConfig c; c.angular_slew_limit_radps2 = .3; c.linear_slew_limit_mps2 = .3;
  c.sampled_wall_braking = true; c.braking.a_eff = .5;
  c.geometry.wall_clearance = c.geometry.pair_clearance = .0205;
  c.walls.push({{0, -1}, .69, "lower"}); c.walls.push({{0, 1}, .69, "upper"});
  FleetInput input;
  input.states[0] = {-3, -.345, 0, 0, -.5}; input.states[1] = {3, .345, kPi, 0, 0};
  input.nominal_provided = true; input.references_provided = false;
  input.previous_applied_provided.fill(true); input.previous_applied_epoch_ns.fill(-20'000'000);
  input.previous_applied_acceleration[0] = .2; input.previous_applied_alpha[0] = -.3;
  Controller controller(c);
  const auto result = controller.step(input);
  EXPECT_EQ(result.robots[0].tier, 2); EXPECT_TRUE(result.robots[0].algebraic_feasible);
  EXPECT_LE(std::abs(result.robots[0].net_control[0] - .2), .3 + 1e-12);
  EXPECT_LE(std::abs(result.robots[0].net_control[1] + .3), .3 + 1e-12);
}

TEST(Controller, LinearSlewRejectsMissingStaleNonfiniteAndEmptyModeIntersection) {
  ControllerConfig c; c.linear_slew_limit_mps2 = .3;
  FleetInput input; input.states[0][0] = -3; input.states[1][0] = 3;
  Controller controller(c);
  EXPECT_THROW(controller.step(input), UnsupportedControlContract);
  input.previous_applied_provided.fill(true);
  EXPECT_THROW(controller.step(input), UnsupportedControlContract);
  input.previous_applied_epoch_ns.fill(-20'000'000);
  input.previous_applied_acceleration[0] = 2;
  EXPECT_THROW(controller.step(input), UnsupportedControlContract);
  input.previous_applied_acceleration[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(controller.step(input), UnsupportedControlContract);
  c.linear_slew_limit_mps2 = -.3; EXPECT_THROW(Controller{c}, std::invalid_argument);
}

TEST(Controller, SampledWallBrakingRestoresNominalYawAtOriginalRestStart) {
  ControllerConfig c;
  c.braking.a_eff = 0.5;
  c.geometry.wall_clearance = c.geometry.pair_clearance = .0205;
  c.walls.push({{0, -1}, 0.69, "lower"});
  c.walls.push({{0, 1}, 0.69, "upper"});
  c.stopping.speed_tube_v = .03; c.stopping.speed_tube_w = .02;
  for (auto& drive : c.drives) {
    drive.residual_v_bound = 1.1; drive.residual_omega_bound = .8;
    drive.reserve_residual_in_raw_authority = false;
  }
  FleetInput input;
  input.states[0] = {-3, -.345, 0, 0, 0};
  input.states[1] = {3, .345, kPi, 0, 0};
  input.nominal_provided = true; input.references_provided = false;
  input.nominal_controls[0] = input.nominal_controls[1] = {0, -.25};
  Controller continuous(c);
  const auto before = continuous.step(input);
  EXPECT_FALSE(before.robots[0].static_support_nonempty);
  EXPECT_EQ(before.robots[0].tier, 2);
  c.sampled_wall_braking = true;
  Controller sampled(c);
  const auto after = sampled.step(input);
  for (std::size_t i = 0; i < input.count; ++i) {
    EXPECT_TRUE(after.robots[i].static_support_nonempty);
    EXPECT_EQ(after.robots[i].tier, 1);
    EXPECT_TRUE(after.robots[i].wall_endpoint_required);
    EXPECT_TRUE(after.robots[i].wall_endpoint_certified);
    EXPECT_GE(after.robots[i].wall_endpoint_h, 0);
    EXPECT_GE(after.robots[i].wall_endpoint_psi, 0);
    EXPECT_LT(after.robots[i].net_control[1], -.2);
  }
  EXPECT_TRUE(after.qualified);
}

TEST(Controller, SampledWallInitialBrakingFailureUsesTheOriginalTierTwoBox) {
  ControllerConfig c;
  c.braking.a_eff = 0.5; c.sampled_wall_braking = true;
  c.geometry.wall_clearance = c.geometry.pair_clearance = .0205;
  c.walls.push({{0, -1}, 0.69, "lower"});
  c.walls.push({{0, 1}, 0.69, "upper"});
  FleetInput input;
  input.states[0] = {-3, -.345, 0, 0, -.5};
  input.states[1] = {3, .345, kPi, 0, 0};
  input.nominal_provided = true; input.references_provided = false;
  Controller controller(c);
  const auto result = controller.step(input);
  EXPECT_EQ(result.robots[0].tier, 2);
  EXPECT_TRUE(result.robots[0].algebraic_feasible);
  EXPECT_FALSE(result.robots[0].wall_endpoint_certified);
  EXPECT_FALSE(result.qualified);
}

TEST(Controller, SampledWallContractRequiresCompleteVerticesAndExactVelocities) {
  ControllerConfig c; c.sampled_wall_braking = true;
  c.source_speed_error = .001;
  EXPECT_THROW(Controller{c}, std::invalid_argument);
  c.source_speed_error = 0; c.four_vertex_wall_braking = false;
  EXPECT_THROW(Controller{c}, std::invalid_argument);
}

TEST(Controller, DirectConstructionRequiresPoseCoverageInBothWallAndPairRho) {
  ControllerConfig c; c.sampled_wall_braking = true; c.source_position_error_m = .001;
  EXPECT_THROW(Controller{c}, std::invalid_argument);
  c.geometry.wall_clearance = c.required_clearance + c.wall_sampling.reserve + .002;
  EXPECT_THROW(Controller{c}, std::invalid_argument);
  c.geometry.pair_clearance = c.required_clearance + c.pair_sampling_reserve + .004;
  EXPECT_NO_THROW(Controller{c});
  c.source_yaw_error_rad = .01;
  EXPECT_THROW(Controller{c}, std::invalid_argument);
}

TEST(Responsibility, PreservesPositiveNegativeAndExactZeroDrift) {
  const auto positive = responsibility_interval(-1.0, 2.0, 0.5);
  EXPECT_EQ(positive.lower, 2.0); EXPECT_EQ(positive.upper, 5.0);
  const auto negative = responsibility_interval(2.0, -0.5, -1.0);
  EXPECT_EQ(negative.lower, 1.5); EXPECT_EQ(negative.upper, 2.0);
  EXPECT_TRUE(responsibility_interval(1.0, 0.0, 0.0).feasible());
  EXPECT_FALSE(responsibility_interval(-1.0, 2.0, 0.0).feasible());
  EXPECT_GT(responsibility_interval(-1.0, 2.0, 1e-18).lower, 1e17);
}

TEST(QP, KeepsOriginalBoxDuringConflictingSafetyFallback) {
  LexicographicQP solver;
  RowBuffer rows;
  rows.push({{1.0, 0.0}, -0.8, "wall", "wall"});
  rows.push({{-1.0, 0.0}, -0.8, "pair", "vehicle"});
  const InputBox box{{-1.0, -1.0}, {1.0, 1.0}};
  const auto result = solver.solve({0.9, 0.9}, box, rows);
  EXPECT_EQ(result.tier, 2);
  EXPECT_TRUE(box.contains(result.control, 0.0));
  ASSERT_EQ(result.safety_slack.size, rows.size);
  for (std::size_t k = 0; k < rows.size; ++k) {
    EXPECT_GE(result.safety_slack[k], 0.0);
    EXPECT_GE(result.residuals[k] + result.safety_slack[k], -1e-12);
  }
}

TEST(Braking, NegativeObservationsHaveFiniteC1Extension) {
  BrakingParameters parameters;
  EXPECT_TRUE(std::isfinite(alpha_brk(-0.03, parameters)));
  EXPECT_TRUE(std::isfinite(alpha_brk_prime(-0.03, parameters)));
  EXPECT_EQ(alpha_brk_prime(-1e-12, parameters), alpha_brk_prime(0.0, parameters));
  EXPECT_NEAR(alpha_brk(1e-12, parameters) / 1e-12,
              alpha_brk_prime(0.0, parameters), 1e-5);
}

TEST(Input, NoExactHoldQualificationFromObservedZeroWithResidual) {
  DriveParameters drive;
  drive.residual_v_bound = 0.02; drive.residual_omega_bound = 0.01;
  EXPECT_THROW(net_input_box(State{}, MotionMode::YIELD_HOLD, drive, StoppingParameters{}),
               std::invalid_argument);
}

TEST(Input, RobustStopTubeContainsEveryDisturbedVelocityEndpoint) {
  DriveParameters drive;
  drive.residual_v_bound = 1.1; drive.residual_omega_bound = .3;
  drive.reserve_residual_in_raw_authority = false;
  StoppingParameters stop;
  stop.speed_tube_v = .03; stop.speed_tube_w = .01;
  for (const auto mode : {MotionMode::CRUISE, MotionMode::YIELD_BRAKE, MotionMode::YIELD_HOLD,
                          MotionMode::YIELD_REV_CRUISE, MotionMode::YIELD_REV_STOP}) {
    const bool reverse = mode == MotionMode::YIELD_REV_CRUISE || mode == MotionMode::YIELD_REV_STOP;
    for (const double v : {-0.029, 0.0, .001, .029, .08, .35, .6}) {
      if (reverse && v > stop.speed_tube_v) continue;
      for (const double w : {-.49, -.009, 0.0, .009, .49}) {
        const State state{0, 0, 0, v, w};
        const auto box = net_input_box(state, mode, drive, stop);
        ASSERT_TRUE(box.valid());
        const bool capture = mode == MotionMode::YIELD_BRAKE || mode == MotionMode::YIELD_REV_STOP || mode == MotionMode::YIELD_HOLD;
        for (const double a : {box.lower[0], box.upper[0]}) for (const double alpha : {box.lower[1], box.upper[1]}) {
          const auto raw = raw_control(state, {a, alpha}, drive);
          EXPECT_GE(raw[0], drive.a_min - 1e-12); EXPECT_LE(raw[0], drive.a_max + 1e-12);
          EXPECT_LE(std::abs(raw[1]), drive.alpha_max + 1e-12);
          for (const double dv : {-1.1, 1.1}) for (const double dw : {-.3, .3}) {
            const double next_v = v + stop.dt * (a + dv), next_w = w + stop.dt * (alpha + dw);
            EXPECT_GE(next_v, (reverse || mode == MotionMode::YIELD_HOLD ? stop.v_min : -stop.speed_tube_v) - 1e-12);
            EXPECT_LE(next_v, (reverse ? stop.speed_tube_v : stop.v_max) + 1e-12);
            EXPECT_LE(std::abs(next_w), (reverse ? stop.omega_max_reverse : stop.omega_max) + 1e-12);
            if (capture) {
              EXPECT_LE(std::abs(next_v), std::max(stop.speed_tube_v, std::abs(v) - .2 * stop.dt) + 1e-12);
              EXPECT_LE(std::abs(next_w), std::max(stop.speed_tube_w, std::abs(w) - .35 * stop.dt) + 1e-12);
            }
          }
        }
      }
    }
  }
}
