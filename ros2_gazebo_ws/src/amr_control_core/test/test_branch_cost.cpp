#include "amr_control_core/controller.hpp"
#include <gtest/gtest.h>
#include <cstring>

using namespace amr_control_core;

namespace {
ControllerConfig config() {
  ControllerConfig c;
  c.braking.k2 = c.robustness.k2 = 4;
  c.braking.a_eff = .5;
  c.stopping.k_v = 50; c.stopping.k_omega = 20;
  c.geometry.wall_clearance = c.geometry.pair_clearance = .0245;
  c.walls.push({{0, -1}, 1.0, "lower"}); c.walls.push({{0, 1}, 1.0, "upper"});
  for (std::size_t i = 0; i < c.count; ++i) {
    c.drives[i].residual_v_bound = 1.1; c.drives[i].residual_omega_bound = .8;
    c.drives[i].reserve_residual_in_raw_authority = false;
  }
  return c;
}
FleetInput approaching() {
  FleetInput input;
  input.states[0] = {-1.3, -.2, .03, .25, 0};
  input.states[1] = {1.3, .2, kPi+.02, .25, 0};
  input.references[0] = input.references[1] = {.35, 0};
  return input;
}
double cost(const StepResult& result) {
  return result.robots[0].solution.objective + result.robots[1].solution.objective;
}
void same_bits(double a, double b) { EXPECT_EQ(std::memcmp(&a, &b, sizeof(double)), 0); }
}

TEST(BranchCost, AcceptedAlternativesUseTheSmallerOriginalJointQPCost) {
  auto c = config(); auto sat_config = c; sat_config.nonrotating_braking_candidates = false;
  Controller complete(c), sat(sat_config);
  auto input = approaching(); input.states[0][1] = -.4; input.states[1][1] = .4;
  const auto full = complete.step(input), only_sat = sat.step(input);
  ASSERT_TRUE(full.qualified); ASSERT_TRUE(only_sat.qualified);
  ASSERT_EQ(full.pairs.size, 1u); ASSERT_TRUE(full.pairs[0].admitted);
  EXPECT_LT(cost(full), cost(only_sat));
  RecordProperty("joint_qp_cost_selected", cost(full)); RecordProperty("joint_qp_cost_sat", cost(only_sat));
  EXPECT_EQ(full.robots[0].tier, 1); EXPECT_EQ(full.robots[1].tier, 1);
  EXPECT_GE(full.pairs[0].endpoint_h, -1e-12);
  EXPECT_GE(full.pairs[0].period.minimum_cycle_lower_bound(
    {full.robots[0].raw_control, full.robots[1].raw_control}), -1e-12);
}

TEST(BranchCost, ExactTiesRetainTheOriginalOrderForEitherStaticPreference) {
  for (bool prefer : {false, true}) {
    auto c = config(); c.prefer_sat = prefer;
    Controller controller(c);
    auto input = approaching();
    input.states[0] = {-3, -.2, 0, 0, 0}; input.states[1] = {3, .2, kPi, 0, 0};
    input.nominal_provided = true; input.references_provided = false;
    input.nominal_controls[0] = input.nominal_controls[1] = {1.1, 0};
    const auto result = controller.step(input);
    ASSERT_TRUE(result.qualified); EXPECT_DOUBLE_EQ(cost(result), 0);
    EXPECT_EQ(result.pairs[0].selected_branch, "sat");
  }
}

TEST(BranchCost, GeometricallyRejectedNormalIsNeverAnAcceptedChoice) {
  auto c = config(); c.pair_braking_continuation = c.sampled_separation = false;
  const auto input = approaching();
  const std::array<State, 2> states{input.states[0], input.states[1]};
  const std::array<Rectangle, 2> shapes{c.shapes[0], c.shapes[1]};
  const std::array<DriveParameters, 2> drives{c.drives[0], c.drives[1]};
  const auto rows = frozen_pair_vertex_branch(states, shapes, drives, {0, 1}, c.geometry.pair_clearance, c.braking);
  bool rejected = false; for (const auto& row : rows) rejected = rejected || row.h < 0 || row.psi1 < 0;
  ASSERT_TRUE(rejected);
  Controller controller(c); const auto result = controller.step(input);
  ASSERT_TRUE(result.pairs[0].admitted); EXPECT_NE(result.pairs[0].selected_branch, "normal");
}

TEST(BranchCost, IndependentEndsUseIdenticalBranchRowsAndPendingAxis) {
  auto c = config(); Controller first(c), second(c);
  const auto input = approaching();
  const auto a = first.step(input), b = second.step(input);
  ASSERT_TRUE(a.qualified); ASSERT_TRUE(b.qualified);
  EXPECT_EQ(a.pairs[0].selected_branch, b.pairs[0].selected_branch);
  EXPECT_EQ(a.pairs[0].period.axis, b.pairs[0].period.axis);
  EXPECT_EQ(a.history_pending_epoch, b.history_pending_epoch);
  for (std::size_t i = 0; i < input.count; ++i) {
    EXPECT_EQ(a.robots[i].raw_control, b.robots[i].raw_control);
    ASSERT_EQ(a.robots[i].rows.size, b.robots[i].rows.size);
    for (std::size_t k = 0; k < a.robots[i].rows.size; ++k) {
      EXPECT_EQ(a.robots[i].rows[k].normal, b.robots[i].rows[k].normal);
      same_bits(a.robots[i].rows[k].offset, b.robots[i].rows[k].offset);
    }
  }
}

TEST(RobustPoly, PairAndWallMarginsEqualProjectedResidualSupport) {
  auto c = config(); c.method = Method::PolyCBF; c.method_name = "poly_cbf";
  c.sampled_separation = c.pair_braking_continuation = c.enforce_parallel = false;
  auto robust_config = c; robust_config.method_name = "poly_robust";
  Controller poly(c), robust(robust_config);
  const auto input = approaching(); const auto original = poly.step(input), modified = robust.step(input);
  const auto& row = original.pairs[0].representative;
  const auto& allocation = modified.pairs[0].allocations[0];
  for (std::size_t i = 0; i < input.count; ++i) {
    const double expected = std::abs(row.gains[i][0]/c.drives[i].b_v)*1.1 + std::abs(row.gains[i][1]/c.drives[i].b_omega)*.8;
    EXPECT_GT(expected, 0); EXPECT_DOUBLE_EQ(i == 0 ? allocation.margin_i : allocation.margin_j, expected);
    EXPECT_EQ(original.robots[i].input_box.lower, modified.robots[i].input_box.lower);
    EXPECT_EQ(original.robots[i].input_box.upper, modified.robots[i].input_box.upper);
    for (std::size_t k = 0; k < c.walls.size; ++k) {
      const auto& before = original.robots[i].rows[k]; const auto& after = modified.robots[i].rows[k];
      EXPECT_EQ(before.normal, after.normal);
      const double margin = std::abs(before.normal[0]/c.drives[i].b_v)*1.1 + std::abs(before.normal[1]/c.drives[i].b_omega)*.8;
      EXPECT_GT(margin, 0); EXPECT_DOUBLE_EQ(after.offset, before.offset-margin);
    }
  }
}

TEST(RobustPoly, OriginalPolyRowsMatchTheUnmodifiedLinearHOCBFAndAllocatorBitwise) {
  auto c = config(); c.method = Method::PolyCBF; c.method_name = "poly_cbf";
  c.sampled_separation = c.pair_braking_continuation = c.enforce_parallel = false;
  Controller controller(c); const auto input = approaching(); const auto result = controller.step(input);
  auto linear = c.braking; linear.k1 = c.poly_k1;
  for (std::size_t i = 0; i < input.count; ++i) for (std::size_t k = 0; k < c.walls.size; ++k) {
    const auto geometry = polygon_wall_geometry(input.states[i], c.walls[k], c.shapes[i], c.geometry.kappa, c.geometry.wall_clearance);
    const auto expected = braking_hocbf(geometry, input.states[i], c.drives[i], linear);
    EXPECT_EQ(result.robots[i].rows[k].normal, expected.gains[0]);
    same_bits(result.robots[i].rows[k].offset, expected.drift);
  }
  EvaluationBuffer evaluations; evaluations.push(result.pairs[0].representative);
  GroupOptions options; options.project = c.capability_projection;
  ResponsibilityAllocator allocator; const RowBuffer empty;
  const auto expected = allocator.allocate_row_group(evaluations, result.robots[0].input_box,
    result.robots[1].input_box, empty, empty, options);
  const auto& actual = result.pairs[0].allocations[0];
  EXPECT_DOUBLE_EQ(actual.margin_i, 0); EXPECT_DOUBLE_EQ(actual.margin_j, 0);
  EXPECT_EQ(actual.row_i.normal, expected.allocations[0].row_i.normal);
  EXPECT_EQ(actual.row_j.normal, expected.allocations[0].row_j.normal);
  same_bits(actual.row_i.offset, expected.allocations[0].row_i.offset);
  same_bits(actual.row_j.offset, expected.allocations[0].row_j.offset);
}
