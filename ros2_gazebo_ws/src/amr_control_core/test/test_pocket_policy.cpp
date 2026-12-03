#include "amr_control_core/pocket_policy.hpp"

#include <gtest/gtest.h>
#include <memory>

using namespace amr_control_core;

namespace {

PocketFleetConfig two_robot_config() {
  PocketFleetConfig config;
  config.yielders.push({0, {-2.0, 0.8, 0.0}, 1.1});
  config.goals[0] = {3.2, 0.0, 0.0};
  config.goals[1] = {-3.2, 0.0, kPi};
  config.stopping.k_v = 50.0; config.stopping.k_omega = 20.0;
  config.stopping.gamma_v = 9.0; config.stopping.gamma_omega = 8.0;
  return config;
}

PocketFleetConfig three_robot_config(PocketFleetProtocol protocol = PocketFleetProtocol::BENCHMARK) {
  auto config = two_robot_config();
  config.count = 3; config.yielders.clear();
  config.yielders.push({0, {-1.3, 1.2, 0.0}, 1.1});
  config.yielders.push({2, {-3.3, 1.2, 0.0}, 0.55});
  config.goals[0] = {3.5, 0.0, 0.0};
  config.goals[1] = {-4.2, 0.0, kPi};
  config.goals[2] = {1.9, 0.0, 0.0};
  config.budget.position_tolerance = 0.33;
  config.budget.heading_tolerance = 0.16;
  config.protocol = protocol;
  return config;
}

std::array<State, kMaxRobots> three_initial() {
  std::array<State, kMaxRobots> states{};
  states[0] = {0.9, 0.0, 0.0, 0.0, 0.0};
  states[1] = {3.4, 0.0, kPi, 0.0, 0.0};
  states[2] = {-0.8, 0.0, 0.0, 0.0, 0.0};
  return states;
}

PocketFleetGuards declared_clear() {
  PocketFleetGuards guards;
  guards.retreat_evaluated.fill(true); guards.retreat_clear.fill(true);
  guards.exit_evaluated.fill(true); guards.exit_clear.fill(true);
  return guards;
}

void enter_three_holds(FleetPocketPolicy& policy, std::array<State, kMaxRobots>& states) {
  auto guards = declared_clear();
  EXPECT_EQ(policy.advance(states, 0.0, guards).modes[0], MotionMode::YIELD_BRAKE);
  guards.retreat_clear[0] = false;
  const auto& first = policy.advance(states, 0.02, guards);
  EXPECT_EQ(first.modes[0], MotionMode::YIELD_BRAKE);
  EXPECT_EQ(first.modes[2], MotionMode::YIELD_REV_CRUISE);
  states[2] = {-3.29, 1.2, 0.01, -0.05, 0.1};
  EXPECT_EQ(policy.advance(states, 0.04, guards).modes[2], MotionMode::YIELD_REV_STOP);
  states[2][3] = states[2][4] = 0.0; guards.retreat_clear[0] = true;
  EXPECT_EQ(policy.advance(states, 0.06, guards).modes[2], MotionMode::YIELD_HOLD);
  states[0] = {-1.29, 1.2, 0.01, -0.06, 0.1};
  EXPECT_EQ(policy.advance(states, 0.08, guards).modes[0], MotionMode::YIELD_REV_STOP);
  states[0][3] = states[0][4] = 0.0;
  const auto& held = policy.advance(states, 0.10, guards);
  EXPECT_EQ(held.modes[0], MotionMode::YIELD_HOLD);
  EXPECT_EQ(held.modes[2], MotionMode::YIELD_HOLD);
  EXPECT_FALSE(held.waiting); EXPECT_GT(held.references[1][0], 0.0);
}

}  // namespace

TEST(PocketBudget, RejectsInsufficientPositionHeadingOrAngularDomain) {
  const StoppingParameters stopping;
  PocketBudget budget;
  const auto totals = budget.totals(stopping);
  EXPECT_LE(totals[0], budget.position_tolerance);
  EXPECT_LE(totals[1], budget.heading_tolerance);
  EXPECT_GT(totals[0], budget.position_trigger);
  EXPECT_GT(totals[1], budget.heading_trigger);
  budget.position_tolerance = budget.position_trigger;
  EXPECT_THROW(budget.validate(stopping), std::invalid_argument);
  budget = PocketBudget{}; budget.omega_trigger = 0.5;
  EXPECT_THROW(budget.validate(stopping), std::invalid_argument);
  budget = PocketBudget{};
  auto restricted = stopping; restricted.omega_max_reverse = 0.1;
  EXPECT_THROW(budget.validate(restricted), std::invalid_argument);
}

TEST(PocketAutomaton, RequiresBothVelocityChannelsRouteAndBothPoseTriggers) {
  YieldAutomaton automaton({0.0, 0.0, 0.0});
  EXPECT_EQ(automaton.advance({1, 0, 0, 0.2, 0}, 0.0, {true}), MotionMode::YIELD_BRAKE);
  EXPECT_EQ(automaton.advance({1, 0, 0, 0, 1e-9}, 0.02), MotionMode::YIELD_BRAKE);
  EXPECT_EQ(automaton.advance({1, 0, 0, 1e-9, 0}, 0.04), MotionMode::YIELD_BRAKE);
  EXPECT_EQ(automaton.advance({1, 0, 0, 0, 0}, 0.06, {false, false, false}), MotionMode::YIELD_BRAKE);
  EXPECT_EQ(automaton.advance({1, 0, 0, 0, 0}, 0.08), MotionMode::YIELD_REV_CRUISE);
  EXPECT_EQ(automaton.advance({0.01, 0, 0.05, -0.1, 0.1}, 0.10), MotionMode::YIELD_REV_CRUISE);
  EXPECT_EQ(automaton.advance({0.01, 0, 0.01, -0.1, 0.2}, 0.12), MotionMode::YIELD_REV_CRUISE);
  EXPECT_EQ(automaton.advance({0.01, 0, 0.01, -0.1, 0.1}, 0.14), MotionMode::YIELD_REV_STOP);
  EXPECT_EQ(automaton.advance({0.01, 0, 0.01, 0, 1e-12}, 0.16), MotionMode::YIELD_REV_STOP);
  EXPECT_EQ(automaton.advance({0.01, 0, 0.01, 0, 0}, 0.18), MotionMode::YIELD_HOLD);
}

TEST(PocketAutomaton, PoseFaultRemainsVisibleAfterAnInBudgetObservation) {
  YieldAutomaton automaton({0.0, 0.0, 0.0});
  automaton.advance({1, 0, 0, 0.1, 0}, 0.0, {true});
  automaton.advance({1, 0, 0, 0, 0}, 0.02);
  automaton.advance({0.01, 0, 0, -0.08, 0.1}, 0.04);
  EXPECT_EQ(automaton.advance({0.051, 0, 0, 0, 0}, 0.06), MotionMode::YIELD_REV_STOP);
  ASSERT_NE(automaton.fault(), nullptr);
  EXPECT_STREQ(automaton.fault(), "stopped_outside_certified_pocket_pose");
  // The original automaton can observe a later pose, but its caller still
  // receives the sticky fault and must reject normal mission commands.
  automaton.advance({0.01, 0, 0, 0, 0}, 0.08);
  EXPECT_STREQ(automaton.fault(), "stopped_outside_certified_pocket_pose");
}

TEST(PocketAutomaton, EqualTimeObservationsCannotBypassDwellOrReverseTime) {
  YieldAutomaton automaton({0.0, 0.0, 0.0});
  for (int repeat = 0; repeat < 32; ++repeat)
    EXPECT_EQ(automaton.advance(State{}, 0.0, {false, true, true, true}), MotionMode::PASS);
  EXPECT_EQ(automaton.events().size, 1u);
  EXPECT_EQ(automaton.advance(State{}, 0.49, {false, false, true, true}), MotionMode::PASS);
  EXPECT_EQ(automaton.advance(State{}, 0.5, {false, false, true, true}), MotionMode::CRUISE);
  for (int repeat = 0; repeat < 32; ++repeat)
    automaton.advance(State{}, 0.5, {true, false, true, true});
  EXPECT_EQ(automaton.mode(), MotionMode::YIELD_HOLD);
  EXPECT_EQ(automaton.advance(State{}, 0.99, {false, false, true, true}), MotionMode::YIELD_HOLD);
  EXPECT_EQ(automaton.advance(State{}, 1.0, {false, false, true, true}), MotionMode::CRUISE);
  EXPECT_EQ(automaton.advance(State{}, 1.1, {true}), MotionMode::CRUISE);
  EXPECT_THROW(automaton.advance(State{}, 1.09), std::invalid_argument);
}

TEST(PocketFleet, MissingRejectedOrUnevaluatedRoutesDoNotCompleteYielding) {
  auto policy = std::make_unique<FleetPocketPolicy>(two_robot_config());
  std::array<State, kMaxRobots> states{};
  states[0] = {0.2, 0, 0, 0, 0}; states[1] = {2.8, 0, kPi, 0.15, 0};
  PocketFleetGuards guards;
  policy->advance(states, 0.0, guards);
  guards.retreat_clear[0] = true;
  const auto& missing = policy->advance(states, 0.02, guards);
  EXPECT_EQ(missing.modes[0], MotionMode::YIELD_BRAKE);
  EXPECT_STREQ(missing.guard_reason[0], "retreat_route_certificate_missing");
  EXPECT_TRUE(missing.waiting); EXPECT_FALSE(missing.yield_complete[0]);
  EXPECT_EQ(missing.references[0], (Vec2{0, 0})); EXPECT_EQ(missing.references[1], (Vec2{0, 0}));
  guards.retreat_evaluated[0] = true; guards.retreat_clear[0] = false;
  const auto& rejected = policy->advance(states, 0.04, guards);
  EXPECT_EQ(rejected.modes[0], MotionMode::YIELD_BRAKE);
  EXPECT_STREQ(rejected.guard_reason[0], "retreat_route_certificate_rejected");
  guards.retreat_clear[0] = true;
  EXPECT_EQ(policy->advance(states, 0.06, guards).modes[0], MotionMode::YIELD_REV_CRUISE);
  states[0] = {-1.99, 0.8, 0, -0.08, 0};
  EXPECT_EQ(policy->advance(states, 0.08, guards).modes[0], MotionMode::YIELD_REV_STOP);
  states[0][3] = 0;
  EXPECT_EQ(policy->advance(states, 0.10, guards).modes[0], MotionMode::YIELD_HOLD);
  states[1] = {-3.12, 0, kPi, 0.15, 0};
  guards.exit_clear[0] = true;
  const auto& exit_missing = policy->advance(states, 0.62, guards);
  EXPECT_EQ(exit_missing.modes[0], MotionMode::YIELD_HOLD);
  EXPECT_FALSE(exit_missing.yield_complete[0]); EXPECT_FALSE(exit_missing.terminal_eligible[0]);
  EXPECT_STREQ(exit_missing.guard_reason[0], "exit_route_certificate_missing");
  guards.exit_evaluated[0] = true; guards.exit_clear[0] = false;
  EXPECT_EQ(policy->advance(states, 0.64, guards).modes[0], MotionMode::YIELD_HOLD);
  guards.exit_clear[0] = true;
  const auto& released = policy->advance(states, 0.66, guards);
  EXPECT_TRUE(released.yield_complete[0]); EXPECT_TRUE(released.exit_path[0]);
  EXPECT_FALSE(released.terminal_eligible[0]); EXPECT_TRUE(released.terminal_eligible[1]);
}

TEST(PocketFleet, RearReleaseWaitsForTheFrontExitPathToFinish) {
  auto policy = std::make_unique<FleetPocketPolicy>(three_robot_config());
  auto states = three_initial();
  enter_three_holds(*policy, states);
  auto guards = declared_clear(); states[1] = {-4.0, 0, kPi, 0.35, 0};
  const auto& front = policy->advance(states, 0.62, guards);
  EXPECT_EQ(front.modes[0], MotionMode::CRUISE); EXPECT_TRUE(front.exit_path[0]);
  EXPECT_EQ(front.modes[2], MotionMode::YIELD_HOLD); EXPECT_FALSE(front.yield_complete[2]);
  states[0] = {0.9, 0, 0, 0.1, 0};
  const auto& clearing = policy->advance(states, 0.64, guards);
  EXPECT_FALSE(clearing.exit_path[0]); EXPECT_EQ(clearing.modes[2], MotionMode::YIELD_HOLD);
  const auto& rear = policy->advance(states, 0.66, guards);
  EXPECT_EQ(rear.modes[2], MotionMode::CRUISE); EXPECT_TRUE(rear.exit_path[2]);
  EXPECT_TRUE(rear.all_yield_cycles_complete); EXPECT_FALSE(rear.terminal_eligible[2]);
  states[2] = {-0.8, 0, 0, 0.1, 0};
  EXPECT_TRUE(policy->advance(states, 0.68, guards).terminal_eligible[2]);
}

TEST(PocketFleet, RosCascadeDeclaresItsOriginalReducedReverseReference) {
  auto benchmark = std::make_unique<FleetPocketPolicy>(three_robot_config());
  auto physical = std::make_unique<FleetPocketPolicy>(three_robot_config(PocketFleetProtocol::ROS_CASCADE));
  auto states = three_initial(); auto guards = declared_clear();
  benchmark->advance(states, 0.0, guards); physical->advance(states, 0.0, guards);
  const auto& baseline = benchmark->advance(states, 0.02, guards);
  const auto& ros = physical->advance(states, 0.02, guards);
  EXPECT_EQ(baseline.modes[2], MotionMode::YIELD_REV_CRUISE);
  EXPECT_EQ(ros.modes[2], MotionMode::YIELD_REV_CRUISE);
  EXPECT_DOUBLE_EQ(baseline.references[2][0], -0.1);
  EXPECT_DOUBLE_EQ(ros.references[2][0], -0.8 * 0.1);
  auto invalid = two_robot_config(); invalid.protocol = PocketFleetProtocol::ROS_CASCADE;
  EXPECT_THROW((FleetPocketPolicy{invalid}), std::invalid_argument);
}

TEST(PocketFleet, RosCascadeSelectsSignedStoppingForObservedHoldResiduals) {
  auto policy = std::make_unique<FleetPocketPolicy>(three_robot_config(PocketFleetProtocol::ROS_CASCADE));
  auto states = three_initial(); auto guards = declared_clear();
  // This robot is already at its declared task goal; it follows original
  // goal capture rather than entering a yielding cycle.
  states[0] = {3.5, 0, 0, 0, 0};
  EXPECT_EQ(policy->advance(states, 0.0, guards).modes[0], MotionMode::YIELD_BRAKE);
  EXPECT_EQ(policy->advance(states, 0.02, guards).modes[0], MotionMode::YIELD_HOLD);
  states[0][3] = -0.0002; states[0][4] = 0.0003;
  const auto& negative = policy->advance(states, 0.04, guards);
  EXPECT_EQ(negative.requested_modes[0], MotionMode::YIELD_HOLD);
  EXPECT_EQ(negative.modes[0], MotionMode::YIELD_REV_STOP);
  EXPECT_EQ(negative.references[0], (Vec2{0, 0}));
  EXPECT_STREQ(negative.execution_guard_reason[0], "hold_has_observed_velocity_residual");
  states[0][3] = 0.0002;
  EXPECT_EQ(policy->advance(states, 0.06, guards).modes[0], MotionMode::YIELD_BRAKE);
  states[0][3] = 0.0;
  EXPECT_EQ(policy->advance(states, 0.08, guards).modes[0], MotionMode::YIELD_BRAKE);
  states[0][4] = 0.0;
  EXPECT_EQ(policy->advance(states, 0.10, guards).modes[0], MotionMode::YIELD_HOLD);
  // Guidance may retain completed state; exact-HOLD qualification is owned
  // by the execution contract, and is never supplied by this policy.
  DriveParameters residual; residual.residual_v_bound = 0.02;
  EXPECT_THROW(net_input_box(states[0], MotionMode::YIELD_HOLD, residual, policy->config().stopping),
               std::invalid_argument);
}

TEST(PocketPath, ReusesTheCertifiedRetreatForExitWithoutReversingItsGeometry) {
  const ReversePocketPath path{{0.2, 0.0}, {-2.0, 0.8}};
  EXPECT_EQ(path.evaluate(0.0), (Vec3{0.2, 0.0, 0.0}));
  EXPECT_EQ(path.evaluate(1.0), (Vec3{-2.0, 0.8, 0.0}));
  EXPECT_EQ(path.evaluate(-0.1), path.evaluate(0.0));
  EXPECT_EQ(path.evaluate(1.1), path.evaluate(1.0));
  const State shoulder{-0.9, 0.4, -0.2, -0.08, 0.1};
  EXPECT_GT(path.progress(shoulder), 0.0); EXPECT_LT(path.progress(shoulder), 1.0);
  const auto reverse = pocket_nominal_reference(shoulder, {3.2, 0, 0}, 0.1, {}, {}, &path, true);
  const auto forward = pocket_nominal_reference(shoulder, {3.2, 0, 0}, 0.15, {}, {}, &path, false);
  EXPECT_LT(reverse[0], 0.0); EXPECT_GT(forward[0], 0.0);
  EXPECT_TRUE(finite(reverse)); EXPECT_TRUE(finite(forward));
  EXPECT_THROW((ReversePocketPath{{-2.0, 0.8}, {0.2, 0.0}}).validate(), std::invalid_argument);
}
