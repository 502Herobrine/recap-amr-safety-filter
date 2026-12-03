#include "amr_control_core/dmpc.hpp"
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <algorithm>

using namespace amr_control_core;
using Json = nlohmann::json;

namespace {
Json task_config() {
  // A short native OCP tests its execution accounting. The physical Exp 1
  // configuration and the migration fixtures retain their original horizon.
  return Json::parse(R"({
    "common": {
      "shape":{"half_length":0.5,"half_width":0.3},"drive":{},
      "geometry":{"epsilon_d":0.001,"epsilon_s":0.001,"kappa":100.0,
                  "pair_clearance":0.0205,"wall_clearance":0.0205},
      "braking":{"a_eff":0.5,"k2":2.0},
      "stopping":{"dt":0.02,"k_v":50.0,"k_omega":20.0,"gamma_v":9.0,"gamma_omega":8.0},
      "dmpc":{"horizon_steps":3,"planning_step":0.1}
    },
    "scenario": {
      "name":"exp1","world":{"x_min":-4.0,"x_max":4.0,"width":1.38},
      "initial_states":[[-3.0,-0.345,0.0,0.0,0.0],[3.0,0.345,3.141592653589793,0.0,0.0]],
      "goals":[[3.2,-0.345,0.0],[-3.2,0.345,3.141592653589793]],
      "cruise_speed":0.35,"circulation":false,"max_time":90.0
    },
    "runtime":{"stop_tolerance":0.001},"method":{"name":"dmpc_core"}
  })");
}
FleetInput initial_input(const Json& document) {
  FleetInput input;
  input.count = 2; input.epoch_ns = 7'613'000'000; input.sequence = 381;
  for (std::size_t i = 0; i < input.count; ++i) {
    input.states[i] = document.at("scenario").at("initial_states")[i].get<State>();
    input.modes[i] = MotionMode::CRUISE;
  }
  return input;
}
Json memory_config() {
  auto document = task_config();
  document["common"]["dmpc"]["horizon_steps"] = 8;
  document["common"]["drive"] = {{"residual_v_bound", 1.1}, {"residual_omega_bound", .8}};
  document["runtime"].update({{"fleet_owner", true}, {"main_actuator_metadata", true}, {"execution_protocol", "synchronous"},
    {"robust_control", {{"linear_slew_limit_mps2", .3}, {"angular_slew_limit_radps2", .3},
      {"speed_tube_v", .03}, {"speed_tube_w", .02}, {"reserve_residual_in_raw_authority", false}}}});
  document["method"]["slew_aware_capture"] = true;
  return document;
}
void bind_memory(FleetInput& input, const std::array<Vec2, kMaxRobots>& previous) {
  for (std::size_t i = 0; i < input.count; ++i) {
    input.previous_applied_provided[i] = true;
    input.previous_applied_epoch_ns[i] = input.epoch_ns - 20'000'000;
    input.previous_applied_acceleration[i] = previous[i][0]; input.previous_applied_alpha[i] = previous[i][1];
  }
}
}

TEST(NativeDMPCExecution, PlanningJumpsAndEveryHeldApplyRespectActualRequestMemory) {
  const auto document = memory_config(); NativeDMPC planner(config_from_json(document.dump()));
  auto input = initial_input(document); std::array<Vec2, kMaxRobots> previous{}; StepResult result;
  for (int k = 0; k <= 15; ++k) {
    bind_memory(input, previous); planner.step(input, result);
    ASSERT_TRUE(result.qualified);
    EXPECT_EQ(result.timing.replanned, k % 5 == 0);
    for (std::size_t i = 0; i < 2; ++i) {
      const auto& robot = result.robots[i];
      for (std::size_t j = 0; j < 2; ++j) EXPECT_LE(std::abs(robot.net_control[j] - previous[i][j]), .3 + 1e-12);
      if (result.timing.replanned) {
        ASSERT_TRUE(planner.diagnostic(i).accepted) << planner.diagnostic(i).status;
        const auto& plan = planner.plan(i);
        for (std::size_t n = 0; n < plan.horizon; ++n) for (std::size_t j = 0; j < 2; ++j)
          EXPECT_LE(std::abs(plan.inputs[n][j] - (n ? plan.inputs[n - 1][j] : previous[i][j])), .3 + 1e-6);
      }
      previous[i] = robot.net_control;
      input.states[i] = predict_held_net_state(input.states[i], previous[i], .02);
    }
    input.epoch_ns += 20'000'000; ++input.sequence;
  }
}

TEST(NativeDMPCExecution, RestCaptureAdmitsZeroAndSavedSwitchRampsWithoutAnOCP) {
  const auto document = memory_config(); NativeDMPC planner(config_from_json(document.dump()));
  auto input = initial_input(document); input.modes.fill(MotionMode::YIELD_BRAKE);
  std::array<Vec2, kMaxRobots> previous{}; bind_memory(input, previous); StepResult result;
  planner.step(input, result);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(result.robots[i].net_control, Vec2{});
    EXPECT_NEAR(result.robots[i].capture_floor_radius[0], .1, 1e-14);
    EXPECT_NEAR(result.robots[i].capture_floor_radius[1], .051, 1e-14);
  }
  planner.reset();
  input.states[0][3] = input.states[1][3] = .15615450421770058;
  previous[0] = previous[1] = {-.5000964960735893, -.004190546493059992};
  bind_memory(input, previous); planner.step(input, result);
  ASSERT_TRUE(result.qualified); EXPECT_FALSE(result.timing.ocp_s > 0);
  EXPECT_NEAR(result.robots[0].net_control[0], previous[0][0] - .3, 1e-12);
  input.previous_applied_epoch_ns[0] -= 20'000'000;
  EXPECT_THROW(planner.step(input, result), UnsupportedControlContract);
  planner.reset(); input.modes.fill(MotionMode::YIELD_REV_STOP);
  input.states[0][3] = input.states[1][3] = -.02; previous[0] = previous[1] = {-.3, 0};
  bind_memory(input, previous); planner.step(input, result);
  EXPECT_EQ(result.timing.ocp_s, 0); EXPECT_TRUE(result.qualified);
}

TEST(NativeDMPCExecution, HeldPlanProjectionIsRecordedAsARejectedOriginalInput) {
  const auto document = memory_config(); NativeDMPC planner(config_from_json(document.dump()));
  auto input = initial_input(document); std::array<Vec2, kMaxRobots> previous{}; StepResult result;
  bind_memory(input, previous); planner.step(input, result); ASSERT_TRUE(result.qualified);
  ASSERT_GT(result.robots[0].net_control[0], .01);
  input.epoch_ns += 20'000'000; ++input.sequence;
  input.states[0][3] = input.states[1][3] = .06;
  previous[0] = previous[1] = {-.3, 0}; bind_memory(input, previous);
  planner.step(input, result);
  EXPECT_FALSE(result.timing.replanned); EXPECT_FALSE(result.qualified);
  EXPECT_LE(result.robots[0].net_control[0], 0);
  EXPECT_GT(result.robots[0].planner_applied[9], result.robots[0].planner_tolerances[9]);
}

TEST(NativeDMPCExecution, AcceptedNumericalResidualsAreCategorizedWithZeroSafetySlack) {
  const auto document = task_config();
  const auto config = config_from_json(document.dump());
  NativeDMPC planner(config);
  auto input = initial_input(document);
  StepResult result;
  planner.step(input, result);
  ASSERT_TRUE(result.timing.replanned);
  EXPECT_EQ(planner.replan_steps(), 5u);
  for (std::size_t i = 0; i < input.count; ++i) {
    const auto& robot = result.robots[i];
    const auto& diagnostic = planner.diagnostic(i);
    ASSERT_TRUE(diagnostic.accepted) << diagnostic.status;
    EXPECT_EQ(robot.tier, 1);
    EXPECT_EQ(robot.maximum_slack, 0.0);
    EXPECT_EQ(robot.solution.maximum_slack, 0.0);
    EXPECT_EQ(robot.solution.safety_slack.size, 0u);
    EXPECT_EQ(robot.planner_applied, diagnostic.applied);
    EXPECT_EQ(robot.planner_tolerances, diagnostic.tolerances);
    EXPECT_EQ(robot.planner_maximum_violation,
              *std::max_element(diagnostic.applied.begin(), diagnostic.applied.end()));
    EXPECT_TRUE(robot.execution_qualified);
  }
  for (int k = 1; k <= 5; ++k) {
    for (std::size_t i = 0; i < input.count; ++i)
      input.states[i] = predict_held_net_state(input.states[i], result.robots[i].net_control, 0.02);
    input.epoch_ns += 20'000'000; ++input.sequence;
    planner.step(input, result);
    EXPECT_EQ(result.timing.replanned, k == 5);
  }
  const auto audit = Json::parse(planner.audit_json());
  EXPECT_EQ(audit.at("source_phase_origin_ns"), 7'613'000'000);
  EXPECT_EQ(audit.at("last_source_epoch_ns"), input.epoch_ns);
}

TEST(NativeDMPCExecution, OriginalInfeasibleGeometryRetainsTierTwoAndItsResidual) {
  auto document = task_config();
  // This is the original default additional DMPC wall margin. It excludes
  // the fixed initial lanes and must remain a recorded failed plan.
  document["method"]["name"] = "dmpc";
  NativeDMPC planner(config_from_json(document.dump()));
  const auto input = initial_input(document);
  StepResult result;
  planner.step(input, result);
  for (std::size_t i = 0; i < input.count; ++i) {
    const auto& robot = result.robots[i];
    const auto& diagnostic = planner.diagnostic(i);
    EXPECT_FALSE(diagnostic.accepted);
    EXPECT_EQ(robot.tier, 2);
    EXPECT_GT(robot.maximum_slack, diagnostic.tolerances[4]);
    EXPECT_EQ(robot.maximum_slack, robot.planner_maximum_violation);
    EXPECT_EQ(robot.planner_applied, diagnostic.applied);
    EXPECT_FALSE(robot.execution_qualified);
    EXPECT_TRUE(robot.input_box.contains(robot.raw_control));
  }
}

TEST(NativeDMPCExecution, ResetAndMissingSourceHaveExplicitPlanningSemantics) {
  const auto document = task_config();
  NativeDMPC planner(config_from_json(document.dump()));
  auto input = initial_input(document);
  input.modes.fill(MotionMode::YIELD_HOLD);
  StepResult result;
  planner.step(input, result);
  ASSERT_TRUE(result.timing.replanned);
  input.epoch_ns += 40'000'000;
  EXPECT_THROW(planner.step(input, result), UnsupportedControlContract);
  planner.reset();
  input.epoch_ns = 0;
  planner.step(input, result);
  EXPECT_TRUE(result.timing.replanned);
  EXPECT_EQ(Json::parse(planner.audit_json()).at("source_phase_origin_ns"), 0);
}

TEST(ControllerSession, ResetAlsoDiscardsTheNativeDMPCSourcePhase) {
  const auto document = task_config();
  Controller controller(config_from_json(document.dump()));
  auto input = initial_input(document);
  input.modes.fill(MotionMode::YIELD_HOLD);
  ASSERT_TRUE(controller.step(input).timing.replanned);
  input.epoch_ns += 20'000'000;
  ++input.sequence;
  ASSERT_FALSE(controller.step(input).timing.replanned);
  controller.reset_session();
  input.epoch_ns = 0; input.sequence = 1;
  EXPECT_TRUE(controller.step(input).timing.replanned);
}
