#include "amr_control_core/finite_target.hpp"
#include "amr_control_core/geometry.hpp"
#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

using namespace amr_control_core;

TEST(FiniteTarget, RootUsesFirstAdjacentBinary64SurrogateBracket) {
  BrakingParameters braking; braking.a_eff = 0.5;
  constexpr double dt = 0.02, h = -1.1009730165739695e-08, hdot = 2.2000287563344508e-08;
  constexpr double goal = 1.056768714485244e-06;
  FiniteTargetRoot root;
  ASSERT_EQ(finite_target_first_root(-h, 9.373909505952192e-05, h, hdot, goal, braking, dt, root),
            FiniteTargetReason::Accepted);
  EXPECT_EQ(std::nextafter(root.root_bracket[0], std::numeric_limits<double>::infinity()), root.root_bracket[1]);
  EXPECT_LT(finite_target_surrogate(root.root_bracket[0], h, hdot, braking, dt), goal);
  EXPECT_GE(finite_target_surrogate(root.root_bracket[1], h, hdot, braking, dt), goal);
  EXPECT_GT(root.derivative, 0.0);
}

TEST(FiniteTarget, RejectsUnprovedConcaveIncreasingBranch) {
  BrakingParameters braking; braking.k2 = 50.0;
  FiniteTargetRoot root;
  EXPECT_EQ(finite_target_first_root(0.0, 0.01, 0.0, 0.0, 1e-6, braking, 0.02, root),
            FiniteTargetReason::SurrogateBranchNotEstablished);
}

TEST(FiniteTarget, ResidualModelCannotBorrowNominalFrozenSoftTarget) {
  ControllerConfig config; config.drives[0].residual_v_bound = 0.02;
  FleetInput original_input, candidate_input;
  auto original = std::make_unique<StepResult>(), candidate = std::make_unique<StepResult>();
  FiniteTargetWorkspace workspace;
  const auto& result = workspace.propose(config, original_input, candidate_input, *original, *candidate, 0, {});
  EXPECT_FALSE(result.accepted);
  EXPECT_EQ(result.reason, FiniteTargetReason::UnsupportedModel);
}

TEST(FiniteTarget, WallRangeRetainsTheOriginalPublishedOrder) {
  State state{0, -0.37, -0.01, 0.3, 0};
  DriveParameters drive;
  Wall wall{{0, -1}, 0.70, "bottom"};
  for (bool four_vertex : {false, true}) {
    const auto group = corner_wall_constraints(state, drive, wall, {}, {}, {}, 0, {}, nullptr, four_vertex);
    const std::size_t old_braking_count = four_vertex ? 4 : 1;
    for (bool sampled : {false, true}) for (bool endpoint : {false, true}) {
      const auto range = wall_corner_row_range(group, sampled, endpoint);
      EXPECT_EQ(range.first, endpoint ? old_braking_count : 0);
      EXPECT_EQ(range.second, sampled ? old_braking_count : group.rows.size);
    }
  }
}

TEST(FiniteTarget, OriginalNegativeCornerBindsSampledPublishedRows) {
  auto root = std::filesystem::path(__FILE__).parent_path();
  for (int i = 0; i < 4; ++i) root = root.parent_path();
  std::ifstream stream(root / "tests/fixtures/terminal_reference_stop_configuration.json");
  auto source = nlohmann::json::parse(stream);
  source["method"]["name"] = "full_sampled_core";
  source["method"]["exact_hold_responsibility"] = true;
  const auto config = config_from_json(source.dump());
  FleetInput original_input;
  original_input.epoch_ns = 1219LL * 20000000;
  original_input.nominal_provided = true;
  original_input.deterministic_f1_plant_offline = true;
  original_input.states[0] = {3.4460263970970533, -0.2695801715968932, 0.12483252016411146,
                              2.2952825430799066e-05, 6.181540073766222e-06};
  original_input.states[1] = {-3.197071670085897, 0.000399022885910365, 3.179207097587829, 0, 0};
  original_input.modes[0] = MotionMode::YIELD_BRAKE;
  original_input.modes[1] = MotionMode::YIELD_HOLD;
  auto candidate_input = original_input;
  candidate_input.modes[0] = MotionMode::CRUISE;
  Controller original_controller(config), candidate_controller(config);
  auto original = std::make_unique<StepResult>(original_controller.step(original_input));
  auto candidate = std::make_unique<StepResult>(candidate_controller.step(candidate_input));
  ASSERT_TRUE(candidate->robots[0].common_feasible);
  ASSERT_TRUE(candidate->robots[1].common_feasible);
  ASSERT_TRUE(candidate->robots[0].coverage_complete);
  ASSERT_TRUE(candidate->robots[1].coverage_complete);
  FiniteTargetWorkspace workspace;
  const auto& result = workspace.propose(config, original_input, candidate_input, *original, *candidate, 0,
    {candidate->history_context_accepted, true});
  ASSERT_TRUE(result.accepted) << finite_target_reason(result.reason);
  EXPECT_EQ(result.reason, FiniteTargetReason::Accepted);
  EXPECT_GE(result.minimum_original_row_residual, 0);
  EXPECT_LE(result.clf_residual, 0);
}

TEST(FiniteTarget, EndpointOnlyRowsDoNotBorrowUnpublishedCornerJets) {
  ControllerConfig config;
  config.count = 1;
  config.sampled_wall_braking = true;
  config.walls.push({{0, 1}, 0.70, "top"});
  FleetInput original_input;
  original_input.count = 1;
  original_input.states[0] = {0, 0, 0, 1e-5, 0};
  original_input.modes[0] = MotionMode::YIELD_BRAKE;
  auto candidate_input = original_input;
  candidate_input.modes[0] = MotionMode::CRUISE;
  auto original = std::make_unique<StepResult>(), candidate = std::make_unique<StepResult>();
  original->count = candidate->count = 1;
  const auto& state = original_input.states[0];
  const auto net = net_input_box(state, original_input.modes[0], config.drives[0], config.stopping);
  original->robots[0].input_box = actuator_box_for_net(state, net, config.drives[0]);
  // A rejected stop-period row and an accepted running-period row are supplied
  // by the hard-domain contract. Neither publishes a corner row or jet.
  original->robots[0].rows.push({{0, 0}, -1, "top:period", "wall"});
  candidate->robots[0].input_box = actuator_box_for_net(state,
    net_input_box(state, candidate_input.modes[0], config.drives[0], config.stopping), config.drives[0]);
  candidate->robots[0].rows.push({{0, 0}, 1, "top:period", "wall"});
  candidate->robots[0].coverage_complete = true;
  FiniteTargetWorkspace workspace;
  const auto& result = workspace.propose(config, original_input, candidate_input, *original, *candidate, 0, {true, true});
  EXPECT_FALSE(result.accepted);
  EXPECT_EQ(result.reason, FiniteTargetReason::NoNegativeCorner);
  const auto& missing = workspace.propose(config, original_input, candidate_input, *original, *candidate, 0, {true, false});
  EXPECT_FALSE(missing.accepted);
  EXPECT_EQ(missing.reason, FiniteTargetReason::MissingCoverage);
}
