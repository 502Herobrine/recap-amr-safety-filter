#include "amr_control_core/native_task_policy.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstring>

using namespace amr_control_core;
using Json = nlohmann::json;

namespace {

Json task_config() {
  return Json::parse(R"({
    "common": {
      "shape":{"half_length":0.5,"half_width":0.3},"drive":{},
      "geometry":{"epsilon_d":0.001,"epsilon_s":0.001,"kappa":100.0,"pair_clearance":0.0205,"wall_clearance":0.0205},
      "braking":{"a_eff":0.5,"k2":2.0},
      "stopping":{"dt":0.02,"k_v":50.0,"k_omega":20.0,"gamma_v":9.0,"gamma_omega":8.0},
      "pocket_budget":{}
    },
    "scenario": {
      "name":"exp1","world":{"x_min":-4.0,"x_max":4.0,"width":1.38},
      "initial_states":[[-3.0,-0.345,0.0,0.0,0.0],[3.0,0.345,3.141592653589793,0.0,0.0]],
      "goals":[[3.2,-0.345,0.0],[-3.2,0.345,3.141592653589793]],
      "cruise_speed":0.35,"circulation":false,"max_time":90.0
    },
    "runtime":{"stop_tolerance":0.001},
    "method":{"name":"full_local_static_local"}
  })");
}

Json pocket_config(bool cascade = false) {
  auto json = task_config();
  auto& scene = json["scenario"];
  scene["name"] = cascade ? "exp3_cascade" : "exp3";
  scene["world"] = {{"x_min", -4.0}, {"x_max", 4.0}, {"width", 1.0},
    {"pocket_x_min", -3.2}, {"pocket_x_max", 0.8}, {"pocket_top", 1.3}};
  scene["initial_states"] = {{0.2, 0, 0, 0, 0}, {2.8, 0, kPi, 0, 0}};
  scene["goals"] = {{3.2, 0, 0}, {-3.2, 0, kPi}};
  scene["pocket_pose"] = {-2.0, 0.8, 0.0}; scene["clear_distance"] = 1.1;
  scene["pass_envelope_top"] = 0.35;
  if (cascade) {
    scene["world"] = {{"x_min", -5.0}, {"x_max", 4.4}, {"width", 1.0},
      {"pocket_x_min", -4.3}, {"pocket_x_max", 0.8}, {"pocket_top", 2.0}};
    scene["initial_states"] = {{0.9, 0, 0, 0, 0}, {3.4, 0, kPi, 0, 0}, {-0.8, 0, 0, 0, 0}};
    scene["goals"] = {{3.5, 0, 0}, {-4.2, 0, kPi}, {1.9, 0, 0}};
    scene["yielders"] = Json::array({{{"robot", 0}, {"pocket_pose", {-1.3, 1.2, 0}}, {"clear_distance", 1.1}},
      {{"robot", 2}, {"pocket_pose", {-3.3, 1.2, 0}}, {"clear_distance", 0.55}}});
    scene["passer"] = 1; scene["priority_ranks"] = {1, 0, 2};
    json["common"]["pocket_budget"] = {{"position_tolerance", 0.33}, {"heading_tolerance", 0.16}};
  }
  return json;
}

std::array<State, kMaxRobots> initial_states(const Json& json) {
  std::array<State, kMaxRobots> states{};
  for (std::size_t i = 0; i < json["scenario"]["initial_states"].size(); ++i)
    states[i] = json["scenario"]["initial_states"][i].get<State>();
  return states;
}

}  // namespace

TEST(NativeTask, PositionCirculationSurvivesRestAndTurnsBothCarsTowardTheirRightSide) {
  auto json = task_config(); json["scenario"]["circulation"] = true;
  // Co-linear task strips require transverse separation to be created.
  json["scenario"]["initial_states"][0][1] = 0;
  json["scenario"]["initial_states"][1][1] = 0;
  json["scenario"]["goals"][0][1] = 0; json["scenario"]["goals"][1][1] = 0;
  NativeTaskPolicy collinear(config_from_json(json.dump()));
  ASSERT_TRUE(collinear.supported());
  auto states = initial_states(json); states[0][0] = -1; states[1][0] = 1;
  const auto& result = collinear.advance(states, 0.0);
  EXPECT_TRUE(result.circulation_requested); EXPECT_TRUE(result.circulation_passable);
  EXPECT_LT(result.tangential_excitation[0][1], 0.0);
  EXPECT_GT(result.tangential_excitation[1][1], 0.0);
  EXPECT_LT(result.references[0][1], -.1); EXPECT_LT(result.references[1][1], -.1);
  EXPECT_LT(result.nominal_raw[0][1], 0.0); EXPECT_LT(result.nominal_raw[1][1], 0.0);
  EXPECT_DOUBLE_EQ(states[0][3], 0.0); EXPECT_DOUBLE_EQ(states[1][3], 0.0);
}

TEST(NativeTask, DisjointStraightLanesKeepCruiseWithoutOutwardCirculation) {
  auto json = task_config(); json["scenario"]["circulation"] = true;
  NativeTaskPolicy policy(config_from_json(json.dump()));
  auto states = initial_states(json); states[0][0] = -1; states[1][0] = 1;
  const auto& result = policy.advance(states, 0);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(result.tangential_excitation[i], (Vec2{}));
    EXPECT_NEAR(result.references[i][0], .35, 1e-14);
    EXPECT_NEAR(result.references[i][1], 0, 1e-14);
  }
  EXPECT_TRUE(result.circulation_requested); EXPECT_TRUE(result.circulation_passable);
}

TEST(NativeTask, StraightLaneGuidanceIsSharedIndependentlyOfInflatedSeparation) {
  for (const char* method : {"full_local_static_local", "poly_cbf", "dmpc"}) {
    auto json = task_config(); json["scenario"]["circulation"] = true; json["method"]["name"] = method;
    NativeTaskPolicy policy(config_from_json(json.dump()));
    const auto result = policy.advance(initial_states(json), 0);
    EXPECT_EQ(result.tangential_excitation[0], (Vec2{}));
    EXPECT_EQ(result.tangential_excitation[1], (Vec2{}));
    json["common"]["geometry"]["pair_clearance"] = .1;
    NativeTaskPolicy tight(config_from_json(json.dump()));
    const auto blocked = tight.advance(initial_states(json), 0);
    EXPECT_EQ(blocked.tangential_excitation[0], (Vec2{}));
    Vec2 across;
    EXPECT_FALSE(tight.straight_lane_axis(0, 1, across));
  }
}

TEST(NativeTask, PerturbedStraightLanesTrackLaneWithoutOutwardCirculation) {
  for (const char* method : {"full_local_static_local", "poly_cbf", "dmpc"}) {
    auto json = task_config(); json["scenario"]["circulation"] = true; json["method"]["name"] = method;
    json["scenario"]["initial_states"][0][1] = -.349;
    json["scenario"]["initial_states"][1][1] = .347;
    NativeTaskPolicy policy(config_from_json(json.dump()));
    auto states = initial_states(json); states[0][0] = -1; states[1][0] = 1;
    const auto result = policy.advance(states, 0);
    for (std::size_t i = 0; i < 2; ++i) {
      const double error = std::remainder(std::atan2(3 * (json["scenario"]["goals"][i][1].get<double>() - states[i][1]),
        std::cos(states[i][2])) - states[i][2], 2 * kPi);
      EXPECT_EQ(result.tangential_excitation[i], (Vec2{}));
      EXPECT_NEAR(result.references[i][1], 2.5 * error, 1e-14);
      EXPECT_NEAR(result.references[i][0], .35 * std::cos(error), 1e-14);
      EXPECT_GT(result.references[i][1], 0);
    }
  }
}

TEST(NativeTask, WaypointRoutesRetainPositionCirculation) {
  auto json = task_config(); json["scenario"]["circulation"] = true;
  json["scenario"]["routes"] = {{{-1, -.345}}, {{1, .345}}};
  NativeTaskPolicy policy(config_from_json(json.dump()));
  const auto result = policy.advance(initial_states(json), 0);
  EXPECT_NE(result.tangential_excitation[0], (Vec2{}));
  EXPECT_NE(result.tangential_excitation[1], (Vec2{}));
}

namespace {
ControllerConfig preserved_lanes(bool enabled = true) {
  auto json = task_config(); json["scenario"]["circulation"] = true;
  json["common"]["drive"] = {{"residual_v_bound",1.1},{"residual_omega_bound",.8}};
  json["runtime"] = {{"stop_tolerance",.001},{"fleet_owner",true},{"main_actuator_metadata",true},
    {"execution_protocol","synchronous"},{"robust_control",{{"speed_tube_v",.03},{"speed_tube_w",.02},
      {"reserve_residual_in_raw_authority",false},{"linear_slew_limit_mps2",.3},{"angular_slew_limit_radps2",.3}}}};
  json["method"]["sampled_wall_braking"] = true;
  json["method"]["preserve_straight_lane_separation"] = enabled;
  return config_from_json(json.dump());
}
}

TEST(NativeTask, TransverseRouteCertificateRetainsOriginalParallelCruiseThroughCrossing) {
  const auto config = preserved_lanes();
  for (double x : {-3., -1., 0., 1.}) {
    Controller controller(config); FleetInput input;
    input.native_task_guidance = true;
    input.states[0] = {x,-.345,0,.35,0}; input.states[1] = {-x,.345,kPi,.35,0};
    input.previous_applied_provided.fill(true); input.previous_applied_epoch_ns.fill(-20'000'000);
    const auto& result = controller.step(input);
    ASSERT_EQ(result.pairs.size, 1u); const auto& pair = result.pairs[0];
    EXPECT_EQ(pair.selected_branch, "route_transverse"); EXPECT_TRUE(pair.admitted);
    EXPECT_EQ(pair.period.rows.size, 16u); EXPECT_EQ(pair.endpoint.rows.size, 16u);
    EXPECT_NEAR(pair.period.axis[0], 0, 1e-14); EXPECT_NEAR(pair.period.axis[1], 1, 1e-14);
    for (const auto& robot : {result.robots[0], result.robots[1]}) {
      EXPECT_EQ(robot.tier, 1); EXPECT_TRUE(robot.wall_endpoint_certified);
      EXPECT_NEAR(robot.net_control[0], 0, 1e-12); EXPECT_NEAR(robot.net_control[1], 0, 1e-12);
      EXPECT_EQ(robot.maximum_slack, 0);
    }
  }
}

TEST(NativeTask, TransverseCandidateRejectsActualOverlapAndRespectsNonrotatingAblation) {
  for (bool nonrotating : {false,true}) {
    auto config = preserved_lanes(); config.nonrotating_braking_candidates = nonrotating;
    Controller controller(config); FleetInput input; input.native_task_guidance = true;
    input.states[0] = {-3, nonrotating ? -.2 : -.345, 0, .1, 0};
    input.states[1] = {3, nonrotating ? .2 : .345, kPi, .1, 0};
    input.previous_applied_provided.fill(true); input.previous_applied_epoch_ns.fill(-20'000'000);
    const auto& result = controller.step(input);
    EXPECT_NE(result.pairs[0].selected_branch, "route_transverse");
  }
}

TEST(NativeTask, SingleLaneRequiresAnActualPocketAndUsesExistingRetreatPolicy) {
  auto missing = task_config(); missing["scenario"]["circulation"] = true;
  missing["scenario"]["world"]["width"] = 1.0;
  NativeTaskPolicy without_pocket(config_from_json(missing.dump()));
  EXPECT_FALSE(without_pocket.supported());
  EXPECT_NE(std::string(without_pocket.unsupported_reason()).find("Single-lane"), std::string::npos);
  auto declared = pocket_config(); declared["scenario"]["name"] = "exp1";
  declared["scenario"]["circulation"] = true;
  NativeTaskPolicy with_pocket(config_from_json(declared.dump())); ASSERT_TRUE(with_pocket.supported());
  const auto& result = with_pocket.advance(initial_states(declared), 0.0);
  EXPECT_TRUE(result.pocket_extension); EXPECT_FALSE(result.circulation_passable);
  EXPECT_EQ(result.tangential_excitation[0], (Vec2{}));
}

TEST(NativeTask, CirculationIsGatedByTheInflatedBodyPassingWidth) {
  auto json = task_config(); json["scenario"]["circulation"] = true;
  json["common"]["geometry"]["wall_clearance"] = .0705;
  json["common"]["geometry"]["pair_clearance"] = .1205;
  NativeTaskPolicy policy(config_from_json(json.dump()));
  EXPECT_FALSE(policy.supported());
  EXPECT_NE(std::string(policy.unsupported_reason()).find("Single-lane"), std::string::npos);
}

TEST(Circulation, RotationEquivarianceAndUnavailablePassingDomain) {
  const Vec2 first{-1, -.2}, second{1, .3};
  const auto base = circulation_direction(first, second, .1);
  const auto rotated = circulation_direction({-first[1], first[0]}, {-second[1], second[0]}, .1);
  EXPECT_NEAR(rotated[0], -base[1], 1e-14); EXPECT_NEAR(rotated[1], base[0], 1e-14);
  EXPECT_EQ(circulation_direction(first, second, .1, 1.6, .35, false), (Vec2{}));
  EXPECT_EQ(circulation_direction(first, first, .1), (Vec2{}));
}

TEST(NativeTask, AllThreeMethodsUseTheSamePhysicalGoalReferenceAndSignedStopOrder) {
  std::array<Vec2, 2> reference{};
  for (const char* method : {"full_local_static_local", "poly_cbf", "dmpc"}) {
    auto json = task_config(); json["method"]["name"] = method;
    const auto config = config_from_json(json.dump()); NativeTaskPolicy policy(config);
    ASSERT_TRUE(policy.supported()); auto states = initial_states(json);
    const auto& first = policy.advance(states, 0.0);
    EXPECT_EQ(first.modes[0], MotionMode::CRUISE); EXPECT_EQ(first.modes[1], MotionMode::CRUISE);
    EXPECT_FALSE(first.mission_complete); EXPECT_TRUE(first.terminal_eligible[0]);
    if (std::string(method) == "full_local_static_local") reference = {first.references[0], first.references[1]};
    EXPECT_EQ(first.references[0], reference[0]); EXPECT_EQ(first.references[1], reference[1]);
    states[0] = {3.2, -0.345, 0, 0, 0}; states[1] = {-3.2, 0.345, kPi, 0, 0};
    const auto& braking = policy.advance(states, 2.0);
    EXPECT_EQ(braking.modes[0], MotionMode::YIELD_BRAKE); EXPECT_EQ(braking.modes[1], MotionMode::YIELD_BRAKE);
    EXPECT_FALSE(braking.mission_complete);
    const auto& held = policy.advance(states, 2.02);
    EXPECT_EQ(held.modes[0], MotionMode::YIELD_HOLD); EXPECT_EQ(held.modes[1], MotionMode::YIELD_HOLD);
    EXPECT_TRUE(held.mission_complete); EXPECT_EQ(held.references[0], (Vec2{0, 0}));
    states[0][3] = -0.0008;
    const auto& negative = policy.advance(states, 2.04);
    EXPECT_EQ(negative.requested_modes[0], MotionMode::YIELD_HOLD);
    EXPECT_EQ(negative.modes[0], MotionMode::YIELD_REV_STOP);
    EXPECT_EQ(negative.references[0], (Vec2{0, 0}));
    EXPECT_STREQ(negative.execution_guard_reason[0], "hold_has_observed_velocity_residual");
  }
}

TEST(NativeTask, ForwardNumericalBoundaryPreservesOriginalReferenceBoxAndMeasuredState) {
  constexpr double recorded_v = -3.2973795882593529e-13;
  constexpr double recorded_omega = -1.1983360999348062e-09;
  const std::array<double, 9> speeds{0.0, -0.0,
    std::nextafter(0.0, -std::numeric_limits<double>::infinity()), recorded_v,
    std::nextafter(-1e-12, 0.0), -1e-12,
    std::nextafter(-1e-12, -std::numeric_limits<double>::infinity()), -0.0008, 0.15};
  const PocketNominalParameters nominal;
  for (const char* method : {"full_local_static_local", "poly_cbf", "dmpc", "dmpc_core"}) {
    auto json = task_config(); json["method"]["name"] = method;
    const auto config = config_from_json(json.dump());
    for (double speed : speeds) {
      SCOPED_TRACE(::testing::Message() << method << " v=" << speed);
      NativeTaskPolicy policy(config); ASSERT_TRUE(policy.supported());
      auto states = initial_states(json); states[1][3] = speed; states[1][4] = recorded_omega;
      const auto before = states;
      const auto normal_reference = pocket_nominal_reference(states[1], config.goals[1], 0.35, nominal, config.stopping);
      const auto& result = policy.advance(states, 0.0);
      const bool forward = speed >= -1e-12;
      EXPECT_EQ(result.requested_modes[1], MotionMode::CRUISE);
      EXPECT_EQ(result.modes[1], forward ? MotionMode::CRUISE : MotionMode::YIELD_REV_STOP);
      const Vec2 expected_reference = forward ? normal_reference : Vec2{0, 0};
      EXPECT_EQ(result.references[1], expected_reference);
      EXPECT_EQ(result.nominal_raw[1], raw_control(states[1],
        {nominal.speed_gain * (expected_reference[0] - speed),
         nominal.omega_gain * (expected_reference[1] - recorded_omega)}, config.drives[1]));
      EXPECT_EQ(std::memcmp(states.data(), before.data(), sizeof(states)), 0);
      EXPECT_FALSE(result.mission_complete);
      if (forward) {
        EXPECT_EQ(result.execution_guard_reason[1], nullptr);
        for (auto mode : {MotionMode::CRUISE, MotionMode::PASS}) {
          const auto box = net_input_box(states[1], mode, config.drives[1], config.stopping);
          EXPECT_TRUE(box.valid());
          if (speed <= 0.0) {
            auto zero_speed = states[1]; zero_speed[3] = 0.0;
            const auto original_zero_box = net_input_box(zero_speed, mode, config.drives[1], config.stopping);
            EXPECT_EQ(box.lower, original_zero_box.lower); EXPECT_EQ(box.upper, original_zero_box.upper);
          }
        }
        if (speed == recorded_v) {
          auto zero_speed = states[1]; zero_speed[3] = 0.0;
          EXPECT_NE(result.nominal_raw[1], raw_control(zero_speed,
            {nominal.speed_gain * expected_reference[0],
             nominal.omega_gain * (expected_reference[1] - recorded_omega)}, config.drives[1]));
        }
      } else {
        EXPECT_STREQ(result.execution_guard_reason[1], "observed_velocity_has_wrong_mode_sign");
        EXPECT_THROW(net_input_box(states[1], MotionMode::CRUISE, config.drives[1], config.stopping), std::invalid_argument);
        EXPECT_TRUE(net_input_box(states[1], result.modes[1], config.drives[1], config.stopping).valid());
      }
    }
  }
}

TEST(NativeTask, ExistingBrakeAndReverseStopRetainTheirOriginalSignedResidualDomain) {
  const auto json = task_config(); const auto config = config_from_json(json.dump());
  for (double speed : {0.0, -3.2973795882593529e-13, -1e-12,
                      std::nextafter(-1e-12, -std::numeric_limits<double>::infinity()), -0.0008, 0.15}) {
    NativeTaskPolicy policy(config); auto states = initial_states(json);
    states[0] = {3.2, -0.345, 0, 0.2, 0};
    ASSERT_EQ(policy.advance(states, 0.0).modes[0], MotionMode::YIELD_BRAKE);
    states[0] = {2.0, -0.345, 0, -0.0008, 0};
    ASSERT_EQ(policy.advance(states, 0.02).modes[0], MotionMode::YIELD_REV_STOP);
    states[0][3] = speed; const auto before = states;
    const auto& result = policy.advance(states, 0.04);
    EXPECT_EQ(result.requested_modes[0], MotionMode::YIELD_BRAKE);
    EXPECT_EQ(result.modes[0], speed < 0 ? MotionMode::YIELD_REV_STOP : MotionMode::YIELD_BRAKE);
    EXPECT_EQ(result.references[0], (Vec2{0, 0}));
    EXPECT_EQ(std::memcmp(states.data(), before.data(), sizeof(states)), 0);
  }
}

TEST(NativeTask, EveryNonzeroHoldResidualStillRequiresTheOriginalSignedStop) {
  const auto json = task_config(); const auto config = config_from_json(json.dump());
  const double smallest = std::nextafter(0.0, std::numeric_limits<double>::infinity());
  for (const auto& residual : {Vec2{0, 0}, Vec2{-3.2973795882593529e-13, -1.1983360999348062e-09},
       Vec2{-1e-12, 0}, Vec2{smallest, 0}, Vec2{-smallest, 0}, Vec2{0, smallest}, Vec2{0, -smallest}}) {
    NativeTaskPolicy policy(config); auto states = initial_states(json);
    states[0] = {3.2, -0.345, 0, 0, 0};
    ASSERT_EQ(policy.advance(states, 0.0).modes[0], MotionMode::YIELD_BRAKE);
    ASSERT_EQ(policy.advance(states, 0.02).modes[0], MotionMode::YIELD_HOLD);
    states[0][3] = residual[0]; states[0][4] = residual[1]; const auto before = states;
    const auto& result = policy.advance(states, 0.04);
    const bool nonzero = residual[0] != 0.0 || residual[1] != 0.0;
    EXPECT_EQ(result.requested_modes[0], MotionMode::YIELD_HOLD);
    EXPECT_EQ(result.modes[0], nonzero ? (residual[0] < 0 ? MotionMode::YIELD_REV_STOP : MotionMode::YIELD_BRAKE) : MotionMode::YIELD_HOLD);
    EXPECT_EQ(result.references[0], (Vec2{0, 0}));
    EXPECT_EQ(std::memcmp(states.data(), before.data(), sizeof(states)), 0);
    if (nonzero) {
      EXPECT_STREQ(result.execution_guard_reason[0], "hold_has_observed_velocity_residual");
      EXPECT_THROW(net_input_box(states[0], MotionMode::YIELD_HOLD, config.drives[0], config.stopping), std::invalid_argument);
    }
  }
}

TEST(NativeTask, StraightWaypointsPreserveOriginalCrossingAndTerminalEligibility) {
  auto json = task_config();
  json["scenario"]["routes"] = {{{-1, -0.345}, {1, -0.345}}, {{1, 0.345}, {-1, 0.345}}};
  json["scenario"]["waypoint_switch_m"] = 0.2;
  const auto config = config_from_json(json.dump()); NativeTaskPolicy policy(config);
  ASSERT_TRUE(policy.supported()); auto states = initial_states(json);
  auto first = policy.advance(states, 0.0);
  EXPECT_EQ(first.route_indices[0], 0u); EXPECT_FALSE(first.terminal_eligible[0]);
  EXPECT_EQ(first.targets[0], (Vec3{-1, -0.345, 0}));
  states[0][0] = -0.8; states[1][0] = 0.8;
  const auto& crossed = policy.advance(states, 0.02);
  EXPECT_EQ(crossed.route_indices[0], 1u); EXPECT_EQ(crossed.route_indices[1], 1u);
  EXPECT_EQ(crossed.targets[0], (Vec3{1, -0.345, 0}));
  states[0][0] = 2.9; states[1][0] = -2.9;
  const auto& multiple = policy.advance(states, 0.04);
  EXPECT_EQ(multiple.route_indices[0], 2u); EXPECT_EQ(multiple.route_indices[1], 2u);
  EXPECT_TRUE(multiple.terminal_eligible[0]); EXPECT_TRUE(multiple.terminal_eligible[1]);
  EXPECT_EQ(multiple.targets[0], config.goals[0]);
}

TEST(NativeTask, UnsupportedGuidanceDoesNotPreventPureControllerConfiguration) {
  auto lanes = task_config(); lanes["scenario"]["route_lanes"] = true;
  const auto unsupported = config_from_json(lanes.dump());
  NativeTaskPolicy policy(unsupported);
  EXPECT_FALSE(policy.supported()); ASSERT_NE(policy.unsupported_reason(), nullptr);
  EXPECT_THROW(policy.advance(initial_states(lanes), 0.0), std::invalid_argument);
  auto turning = task_config();
  turning["scenario"]["routes"] = {{{-1, -0.345}, {1, -0.245}}, {{1, 0.345}, {-1, 0.345}}};
  NativeTaskPolicy turn(config_from_json(turning.dump())); EXPECT_FALSE(turn.supported());
  EXPECT_THROW(turn.advance(initial_states(turning), 0.0), std::invalid_argument);
  auto offline = task_config(); offline["scenario"]["name"] = "warehouse1011";
  offline["scenario"]["world"] = {{"type", "rigid"}, {"angle", 0.37}, {"translation", {1.0, -2.0}},
    {"base", {{"type", "warehouse"}, {"size", 30.0}, {"blocks", 3}}}};
  NativeTaskPolicy warehouse(config_from_json(offline.dump())); EXPECT_FALSE(warehouse.supported());
  EXPECT_THROW(warehouse.advance(initial_states(offline), 0.0), std::invalid_argument);
}

TEST(NativePocketCertificate, Full501PointsCheckEveryPeerAndFiniteShoulder) {
  auto json = pocket_config(true); const auto config = config_from_json(json.dump());
  auto states = initial_states(json);
  const auto front = certify_native_pocket_route(config, 0, {{0.9, 0}, {-1.3, 1.2}}, states, 0.02);
  EXPECT_TRUE(front.evaluated); EXPECT_EQ(front.samples, 501u); EXPECT_FALSE(front.clear);
  EXPECT_LT(front.minimum_peer_clearance_m, 0.0); EXPECT_GT(front.sampling_remainder_m, 0.0);
  const auto rear = certify_native_pocket_route(config, 2, {{-0.8, 0}, {-3.3, 1.2}}, states, 0.02);
  EXPECT_TRUE(rear.clear); EXPECT_GT(rear.clearance_lower_bound_m, 0.0);
  EXPECT_DOUBLE_EQ(rear.position_tube_m, 0.015);
  EXPECT_DOUBLE_EQ(rear.heading_tube_rad, 2 * kPi / 180);
  states[2] = {-3.3, 1.2, 0, 0, 0};
  EXPECT_TRUE(certify_native_pocket_route(config, 0, {{0.9, 0}, {-1.3, 1.2}}, states, 0.04).clear);
  auto narrow_json = pocket_config(); const auto narrow = config_from_json(narrow_json.dump());
  auto shoulder_states = initial_states(narrow_json);
  shoulder_states[0][0] = 2.0; shoulder_states[1][0] = 3.4;
  const auto shoulder = certify_native_pocket_route(narrow, 0, {{2.0, 0}, {0.1, 0.8}}, shoulder_states, 0.0);
  EXPECT_FALSE(shoulder.clear); EXPECT_LT(shoulder.minimum_wall_clearance_m, 0.0);
  EXPECT_GT(shoulder.minimum_peer_clearance_m, 0.0);
}

TEST(NativePocketCertificate, FixedGeometryRejectsAnUnsupportedLargerObservationBudget) {
  auto original = pocket_config(); const auto before = config_from_json(original.dump());
  original["common"]["clearance_budget"] = {{"delta_req_m", 0.02}, {"delta_num_wall_m", 0.0005},
    {"delta_num_pair_m", 0.0005}, {"rho_m", 0.03}};
  const auto robust = config_from_json(original.dump());
  const auto clean = certify_native_pocket_pose(before, 0, {-2, 0.8, 0}, {}, 0.35);
  const auto rejected = certify_native_pocket_pose(robust, 0, {-2, 0.8, 0}, {}, 0.35);
  EXPECT_TRUE(clean.certified); EXPECT_FALSE(rejected.certified);
  EXPECT_LT(rejected.pass_envelope_clearance_lower_bound_m, 0.0);
  EXPECT_EQ(before.walls.size, robust.walls.size);
  for (std::size_t i = 0; i < before.walls.size; ++i) {
    EXPECT_EQ(before.walls[i].normal, robust.walls[i].normal);
    EXPECT_EQ(before.walls[i].offset, robust.walls[i].offset);
  }
  NativeTaskPolicy task(robust); EXPECT_FALSE(task.supported());
  EXPECT_THROW(task.advance(initial_states(original), 0.0), std::invalid_argument);
}

TEST(NativeTask, NativeCascadeComputesTheOriginalBlockedRetreatCertificatesOnline) {
  auto json = pocket_config(true); const auto config = config_from_json(json.dump());
  NativeTaskPolicy policy(config); ASSERT_TRUE(policy.supported()); auto states = initial_states(json);
  policy.advance(states, 0.0);
  const auto& second = policy.advance(states, 0.02);
  EXPECT_EQ(second.modes[0], MotionMode::YIELD_BRAKE);
  EXPECT_EQ(second.modes[2], MotionMode::YIELD_REV_CRUISE);
  EXPECT_TRUE(second.retreat_certificates[0].evaluated); EXPECT_FALSE(second.retreat_certificates[0].clear);
  EXPECT_TRUE(second.retreat_certificates[2].evaluated); EXPECT_TRUE(second.retreat_certificates[2].clear);
  EXPECT_STREQ(second.guard_reason[0], "retreat_route_certificate_rejected");
  EXPECT_EQ(second.references[0], (Vec2{0, 0})); EXPECT_EQ(second.references[1], (Vec2{0, 0}));
  EXPECT_LT(second.references[2][0], 0.0); EXPECT_TRUE(second.pocket_extension); EXPECT_FALSE(second.mission_complete);
  EXPECT_DOUBLE_EQ(second.pair_priorities[0][1], 0.75);
  EXPECT_DOUBLE_EQ(second.pair_priorities[0][2], 0.25);
  EXPECT_DOUBLE_EQ(second.pair_priorities[1][2], 0.25);
}

TEST(NativeTask, SessionResetDiscardsMissionCompletionWaypointsAndTheOldClock) {
  auto json = task_config();
  json["scenario"]["routes"] = {{{-1, -0.345}, {1, -0.345}}, {{1, 0.345}, {-1, 0.345}}};
  NativeTaskPolicy policy(config_from_json(json.dump()));
  auto states = initial_states(json);
  policy.advance(states, 10.0);
  states[0] = {3.2, -0.345, 0, 0, 0}; states[1] = {-3.2, 0.345, kPi, 0, 0};
  policy.advance(states, 10.02);
  ASSERT_TRUE(policy.advance(states, 10.04).mission_complete);
  policy.reset();
  const auto& reset = policy.advance(initial_states(json), 0.0);
  EXPECT_FALSE(reset.mission_complete);
  EXPECT_FALSE(reset.goal_complete[0]); EXPECT_FALSE(reset.goal_complete[1]);
  EXPECT_EQ(reset.route_indices[0], 0u); EXPECT_EQ(reset.route_indices[1], 0u);
  EXPECT_EQ(reset.targets[0], (Vec3{-1, -0.345, 0}));
  EXPECT_EQ(reset.modes[0], MotionMode::CRUISE);
}

TEST(NativeTask, SessionResetRestoresTheOriginalCascadeConflict) {
  const auto json = pocket_config(true);
  NativeTaskPolicy policy(config_from_json(json.dump()));
  const auto states = initial_states(json);
  policy.advance(states, 10.0);
  ASSERT_EQ(policy.advance(states, 10.02).modes[2], MotionMode::YIELD_REV_CRUISE);
  policy.reset();
  const auto& reset = policy.advance(states, 0.0);
  EXPECT_EQ(reset.modes[2], MotionMode::YIELD_BRAKE);
  EXPECT_FALSE(reset.retreat_certificates[2].evaluated);
  EXPECT_FALSE(reset.yield_complete[2]); EXPECT_FALSE(reset.exit_path[2]);
  EXPECT_TRUE(reset.pocket_pose_certificates[2].certified);
}

TEST(ControllerSession, ResetInvalidatesPendingCommandsAndEveryTerminalEpisode) {
  const auto json = task_config(); const auto config = config_from_json(json.dump());
  Controller controller(config);
  FleetInput input;
  input.count = config.count; input.states = initial_states(json);
  input.epoch_ns = 1'000'000'000; input.sequence = 51;
  input.native_task_guidance = true; input.terminal_recovery = true;
  const auto& first = controller.step(input);
  ASSERT_TRUE(first.qualified);
  EXPECT_FALSE(controller.ready_for_epoch(input.epoch_ns + 20'000'000));
  TerminalRecoveryState episode;
  episode.phases[0] = TerminalPhase::Reverse;
  episode.reference_stop_epoch[0] = 43;
  episode.reference_stop_status[0] = ReferenceStopEpisode::Stopping;
  ASSERT_TRUE(controller.restore_terminal_recovery(episode));
  controller.reset_session();
  EXPECT_FALSE(controller.last_result().qualified);
  EXPECT_EQ(controller.last_result().epoch_ns, -1);
  EXPECT_TRUE(controller.ready_for_epoch(input.epoch_ns + 20'000'000));
  EXPECT_EQ(controller.terminal_recovery_state().phases[0], TerminalPhase::Idle);
  EXPECT_EQ(controller.terminal_recovery_state().reference_stop_epoch[0], -1);
  EXPECT_EQ(controller.terminal_recovery_state().reference_stop_status[0], ReferenceStopEpisode::None);
  std::array<ExecutionEvidence, kMaxRobots> old_evidence{};
  EXPECT_FALSE(controller.commit_actual(input.epoch_ns, old_evidence, input.count));
  EXPECT_EQ(controller.last_commit_failure(), "missing_uncommitted_qualified_candidate");
  input.epoch_ns = 0; input.sequence = 1;
  EXPECT_TRUE(controller.step(input).qualified);
  EXPECT_EQ(controller.last_result().history_status, "initial");
  EXPECT_FALSE(controller.last_result().mission_complete);
}
