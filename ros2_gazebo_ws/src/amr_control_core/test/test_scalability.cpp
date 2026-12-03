#include "scalability_scene.hpp"
#include <gtest/gtest.h>

using namespace scalability;

TEST(Scalability, EveryFleetSizeEvaluatesEveryPairAndReturnsFiniteControls) {
  for (std::size_t count : {2u, 4u, 6u, 8u}) {
    SCOPED_TRACE(count);
    auto task = scene(SCALABILITY_CONFIG_PATH, count, 3001);
    Controller controller(task.config);
    for (int step = 0; step < 2; ++step) {
      references(task.input, task.config);
      const auto& result = controller.step(task.input);
      EXPECT_EQ(result.count, count);
      ASSERT_EQ(result.pairs.size, count * (count - 1) / 2);
      EXPECT_EQ(interacting(result), count * (count - 1) / 2);
      std::array<std::size_t, kMaxRobots> static_prefix_counts{};
      static_prefix_counts.fill(kMaxRows);
      for (const auto& pair : result.pairs) {
        EXPECT_NE(pair.selected_branch, "outside_radius");
        EXPECT_GT(pair.evaluations.size, 0u);
        EXPECT_GT(pair.allocations.size, 0u);
        static_prefix_counts[pair.first] = std::min(static_prefix_counts[pair.first], pair.original_prefix_counts[0]);
        static_prefix_counts[pair.second] = std::min(static_prefix_counts[pair.second], pair.original_prefix_counts[1]);
      }
      std::size_t static_prefix_rows = 0;
      for (std::size_t i = 0; i < count; ++i) static_prefix_rows += static_prefix_counts[i];
      EXPECT_GT(static_prefix_rows, 0u);
      std::size_t wall_rows = 0;
      for (std::size_t i = 0; i < count; ++i) {
        EXPECT_TRUE(finite(result.robots[i].net_control));
        EXPECT_TRUE(finite(result.robots[i].raw_control));
        EXPECT_GT(result.robots[i].rows.size, 0u);
        EXPECT_TRUE(std::isfinite(result.robots[i].wall_h));
        for (const auto& row : result.robots[i].rows) wall_rows += row.family == "wall";
      }
      EXPECT_GT(wall_rows, 0u);
      advance(controller, task.input, result);
    }
    EXPECT_EQ(task.config.method, Method::Full);
    EXPECT_TRUE(task.config.acceleration_slew_enabled());
    EXPECT_TRUE(task.input.previous_applied_provided[0]);
    EXPECT_DOUBLE_EQ(task.config.required_clearance, .02);
    EXPECT_DOUBLE_EQ(task.config.stopping.dt, .02);
    EXPECT_DOUBLE_EQ(task.config.drives[0].residual_v_bound, 1.1);
    EXPECT_DOUBLE_EQ(task.config.drives[0].residual_omega_bound, .8);
  }
}
