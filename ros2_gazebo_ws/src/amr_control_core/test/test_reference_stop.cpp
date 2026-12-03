#include "amr_control_core/reference_stop.hpp"

#include <boost/multiprecision/cpp_int.hpp>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <set>

using namespace amr_control_core;
namespace {
using boost::multiprecision::cpp_int;
using boost::multiprecision::cpp_rational;
using Json = nlohmann::json;

// Independent exact conversion via frexp, rather than the production bit
// decomposition. All test inputs are finite binary64 values.
cpp_rational rational(double value) {
  if (value == 0.0) return 0;
  int exponent = 0;
  const double fraction = std::frexp(std::abs(value), &exponent);
  cpp_int numerator = static_cast<std::uint64_t>(std::ldexp(fraction, 53));
  cpp_int denominator = 1;
  if (exponent >= 53) numerator <<= exponent - 53;
  else denominator <<= 53 - exponent;
  if (value < 0) numerator = -numerator;
  return cpp_rational(numerator) / denominator;
}
cpp_int integer_root(const cpp_int& value) {
  if (value == 0) return 0;
  cpp_int lower = 0, upper = cpp_int{1} << ((boost::multiprecision::msb(value) + 2) / 2);
  while (upper - lower > 1) {
    const cpp_int middle = (lower + upper) / 2;
    if (middle * middle <= value) lower = middle;
    else upper = middle;
  }
  return lower;
}
struct RationalInterval { cpp_rational lower, upper; };
RationalInterval original_budget(double speed, double rate, double gain, double period) {
  const cpp_rational s = rational(std::abs(speed)), a = rational(rate), g = rational(gain), h = rational(period);
  RationalInterval continuous{};
  if (s <= (2 * a / g) * (2 * a / g)) {
    const cpp_int scale = cpp_int{1} << 192;
    const cpp_int floor = integer_root(boost::multiprecision::numerator(s) * scale * scale /
                                      boost::multiprecision::denominator(s));
    continuous = {4 * s * cpp_rational(floor) / (3 * g * scale),
                  4 * s * cpp_rational(floor + 1) / (3 * g * scale)};
  } else {
    const cpp_rational exact = s * s / (2 * a) + 8 * a * a * a / (3 * g * g * g * g);
    continuous = {exact, exact};
  }
  const cpp_rational capture = std::min(s, std::min(cpp_rational(a * h), cpp_rational(g * g * h * h / 4)));
  const cpp_rational correction = h * capture / 2;
  return {continuous.lower + correction, continuous.upper + correction};
}

ControllerConfig configuration(const Json& world) {
  Json root{{"common", {{"shape", {{"half_length", 0.5}, {"half_width", 0.3}}},
    {"stopping", {{"dt", 0.02}, {"v_min", -0.1}, {"omega_max_reverse", 0.5},
      {"a_stop", 0.5}, {"alpha_stop", 0.5}, {"gamma_v", 9.0}, {"gamma_omega", 8.0}}}}},
    {"scenario", {{"world", world}, {"initial_states", {{-3.2, 0, 0, 0, 0}, {3.2, 0, kPi, 0, 0}}},
      {"goals", {{3.2, 0, 0}, {-3.2, 0, kPi}}}}},
    {"method", {{"name", "full_local_static_core"}}}};
  return config_from_json(root.dump());
}
Json corridor() { return Json{{"type", "corridor"}, {"x_min", -4}, {"x_max", 4}, {"width", 1.3}}; }
}  // namespace

TEST(ReferenceStop, RootIsTheNarrowestBinary64EnclosureIncludingSubnormals) {
  const std::array<double, 10> values{0.0, std::numeric_limits<double>::denorm_min(),
    std::numeric_limits<double>::min(), 1e-300, 0.1, 1.0, 2.0,
    std::nextafter(4.0, 0.0), 1e300, std::numeric_limits<double>::max()};
  for (double value : values) {
    const auto result = reference_stop_root_bounds({value, value});
    const cpp_rational exact = rational(value), lower = rational(result.lower), upper = rational(result.upper);
    ASSERT_LE(lower * lower, exact) << value;
    ASSERT_GE(upper * upper, exact) << value;
    if (result.lower != result.upper) {
      EXPECT_EQ(std::nextafter(result.lower, std::numeric_limits<double>::infinity()), result.upper);
    } else {
      EXPECT_EQ(lower * lower, exact);
    }
  }
}

TEST(ReferenceStop, SampledBudgetContainsIndependentOriginalLawAndFinalCapture) {
  const std::array<double, 11> speeds{0, 1e-15, 0.0001, 0.005, 0.01, 0.02, 0.1,
    0.39155948279568126, 0.5, 0.6, -0.1};
  const std::array<Vec3, 4> parameters{{{0.5, 8.0, 0.02}, {0.5, 9.0, 0.02},
                                      {0.1, 2.0, 0.05}, {0.25, 5.0, 0.01}}};
  for (const auto& p : parameters) for (double speed : speeds) {
    const auto result = sampled_stopping_budget_bounds(speed, p[0], p[1], p[2]);
    const auto independent = original_budget(speed, p[0], p[1], p[2]);
    EXPECT_LE(rational(result.lower), independent.lower);
    EXPECT_GE(rational(result.upper), independent.upper);
    EXPECT_LT(result.upper - result.lower, 1e-12 * std::max(1.0, result.upper));
    if (speed == 0.0) { EXPECT_EQ(result.lower, result.upper); }
  }
  // At the exact switch 2a/g = 1/8, both branches must be enclosed.
  const auto switching = sampled_stopping_budget_bounds(1.0 / 64.0, 0.5, 8.0, 0.02);
  const auto expected = original_budget(1.0 / 64.0, 0.5, 8.0, 0.02);
  EXPECT_LE(rational(switching.lower), expected.lower);
  EXPECT_GE(rational(switching.upper), expected.upper);
}

TEST(ReferenceStop, TrigonometryContainsIndependentAlternatingSeries) {
  for (double angle : std::array<double, 8>{0.0, 0.125, -0.125, 0.75, 1.0, -2.5, 2.5, kPi / 6}) {
    const auto bounds = reference_stop_trigonometric_bounds(angle);
    const cpp_rational x = rational(angle), x2 = x * x;
    for (unsigned parity = 0; parity < 2; ++parity) {
      cpp_rational total = 0, term = parity ? x : cpp_rational(1);
      for (unsigned k = 0; k < 80; ++k) {
        total += term;
        term *= -x2 / ((2 * k + parity + 1) * (2 * k + parity + 2));
      }
      const cpp_rational next = total + term;
      const auto exported = parity ? bounds.sine : bounds.cosine;
      EXPECT_LE(rational(exported.lower), std::min(total, next));
      EXPECT_GE(rational(exported.upper), std::max(total, next));
    }
  }
  const auto huge = reference_stop_trigonometric_bounds(1e300);
  EXPECT_EQ(huge.cosine.lower, -1.0); EXPECT_EQ(huge.cosine.upper, 1.0);
  EXPECT_EQ(huge.sine.lower, -1.0); EXPECT_EQ(huge.sine.upper, 1.0);
}

TEST(ReferenceStop, KnownOriginal1857StateQualifiesOnlyInsideCompletePositionAndStaticTube) {
  const auto config = configuration(corridor());
  ReferenceStopWorkspace workspace(config);
  const State state{3.1561163381830095, -0.04639045293289961, -1.0348349969013102, 0.0, -0.39155948279568126};
  const auto& result = workspace.qualify(state, {3.2, 0, 0}, config.shapes[0], config.stopping, 0.08, 0.0205);
  ASSERT_TRUE(result.qualified);
  EXPECT_EQ(result.reason, ReferenceStopReason::Qualified);
  EXPECT_EQ(result.static_entities.size, config.walls.size + config.obstacles.size);
  EXPECT_EQ(result.longitudinal_budget_upper, 0.0);
  EXPECT_GT(result.angular_budget_upper, 0.0);
  EXPECT_LT(result.position_envelope_upper, 0.08);
  EXPECT_GT(result.static_margin_lower, 0.0);

  const auto& far = workspace.qualify({3.05, 0, 0, 0, 0}, {3.2, 0, 0}, config.shapes[0], config.stopping, 0.08, 0.0205);
  EXPECT_FALSE(far.qualified); EXPECT_TRUE(far.bounds_available);
  EXPECT_EQ(far.reason, ReferenceStopReason::OutsidePositionBudget);
  const auto& near_wall = workspace.qualify({0, 0.067, 0, 0, 0}, {0, 0.067, 0}, config.shapes[0], config.stopping, 0.08, 0.0205);
  EXPECT_FALSE(near_wall.qualified); EXPECT_TRUE(near_wall.bounds_available);
  EXPECT_EQ(near_wall.reason, ReferenceStopReason::StaticTubeNotInside);
}

TEST(ReferenceStop, CompletePocketShouldersAndEveryWarehouseBayAreRetained) {
  Json pocket = corridor(); pocket.update({{"pocket_x_min", 1.0}, {"pocket_x_max", 2.0}, {"pocket_top", 1.0}});
  const auto pocket_config = configuration(pocket);
  ReferenceStopWorkspace pocket_workspace(pocket_config);
  const auto& shoulder = pocket_workspace.qualify({1.5, 0.35, 0, 0, 0}, {1.5, 0.35, 0},
    pocket_config.shapes[0], pocket_config.stopping, 0.08, 0.0205);
  EXPECT_EQ(shoulder.static_entities.size, pocket_config.walls.size + pocket_config.obstacles.size);
  EXPECT_FALSE(shoulder.qualified);
  bool negative_rectangle = false;
  for (const auto& entity : shoulder.static_entities)
    negative_rectangle = negative_rectangle || (entity.rectangle && entity.protected_tube_margin_lower < 0.0);
  EXPECT_TRUE(negative_rectangle);

  const auto warehouse_config = configuration({{"type", "warehouse"}, {"bay_length", 1.3}});
  ReferenceStopWorkspace warehouse_workspace(warehouse_config);
  const auto& bays = warehouse_workspace.qualify({0, 0, 0, 0, 0}, {0, 0, 0},
    warehouse_config.shapes[0], warehouse_config.stopping, 0.08, 0.0205);
  EXPECT_TRUE(bays.bounds_available);
  EXPECT_EQ(warehouse_config.obstacles.size, 72u);
  EXPECT_EQ(bays.static_entities.size, warehouse_config.walls.size + warehouse_config.obstacles.size);
  std::set<std::string> labels;
  for (const auto& entity : bays.static_entities)
    labels.insert(entity.rectangle ? warehouse_config.obstacles[entity.index].label : warehouse_config.walls[entity.index].label);
  EXPECT_EQ(labels.size(), bays.static_entities.size);
}

TEST(ReferenceStop, InvalidQualificationHasNoStaleGeometryFromPreviousCall) {
  auto config = configuration(corridor());
  ReferenceStopWorkspace workspace(config);
  const auto& first = workspace.qualify({0, 0, 0, 0, 0}, {0, 0, 0}, config.shapes[0], config.stopping, 0.08, 0.0205);
  ASSERT_TRUE(first.qualified); ASSERT_GT(first.static_entities.size, 0u);
  const auto& forward = workspace.qualify({0, 0, 0, 1e-12, 0}, {0, 0, 0}, config.shapes[0], config.stopping, 0.08, 0.0205);
  EXPECT_FALSE(forward.qualified); EXPECT_FALSE(forward.bounds_available);
  EXPECT_EQ(forward.reason, ReferenceStopReason::OutsideReverseVelocityDomain);
  EXPECT_EQ(forward.static_entities.size, 0u);
  const auto& invalid = workspace.qualify({0, 0, 0, 0, std::numeric_limits<double>::quiet_NaN()}, {0, 0, 0},
    config.shapes[0], config.stopping, 0.08, 0.0205);
  EXPECT_EQ(invalid.reason, ReferenceStopReason::UnqualifiedNumericGeometry);
  EXPECT_EQ(invalid.static_entities.size, 0u);

  auto json = Json::parse(config.canonical_config); json["scenario"]["world"]["type"] = "unknown";
  config.canonical_config = json.dump();
  ReferenceStopWorkspace unknown(config);
  const auto& rejected = unknown.qualify({0, 0, 0, 0, 0}, {0, 0, 0}, config.shapes[0], config.stopping, 0.08, 0.0205);
  EXPECT_EQ(rejected.reason, ReferenceStopReason::UnsupportedStaticWorld);
  EXPECT_FALSE(rejected.bounds_available); EXPECT_EQ(rejected.static_entities.size, 0u);
}

namespace {
ControllerConfig terminal_model(bool observed_position_error) {
  auto json = Json::parse(configuration(corridor()).canonical_config);
  json["observation"]["position_error_m"] = observed_position_error ? 0.001 : 0.0;
  return config_from_json(json.dump());
}
RecoveryParameters terminal_parameters() {
  RecoveryParameters parameters;
  parameters.enabled = true;
  parameters.reverse_mode = true;
  parameters.feasible_braking = true;
  parameters.interior_drift_share = false;
  parameters.reference_stop_release = true;
  return parameters;
}
FleetInput terminal_input(bool reverse) {
  FleetInput input;
  input.count = 2;
  input.epoch_ns = 20'000'000;
  input.sequence = 2;
  input.states[0] = reverse ? State{3.3, 0.0, 0.0, -0.001, 0.0} : State{-3.2, 0.0, 0.0, 0.0, 0.0};
  input.states[1] = {reverse ? -3.2 : 3.2, 0.0, kPi, 0.0, 0.0};
  input.references[0] = input.references[1] = {0.35, 0.0};
  input.terminal_recovery = true;
  input.terminal_eligible[0] = input.terminal_eligible[1] = true;
  return input;
}
void restore_reverse(Controller& controller) {
  TerminalRecoveryState episode;
  episode.phases[0] = TerminalPhase::Reverse;
  episode.origins[0] = {3.3, 0.0};
  ASSERT_TRUE(controller.restore_terminal_recovery(episode));
}
}  // namespace

TEST(ReferenceStop, UnsupportedUnusedReleaseDoesNotRejectIdleCruise) {
  Controller controller(terminal_model(true));
  controller.configure_terminal_recovery(terminal_parameters());
  const auto& result = controller.step(terminal_input(false));
  EXPECT_TRUE(result.qualified);
  EXPECT_EQ(result.effective_modes[0], MotionMode::CRUISE);
  EXPECT_FALSE(result.terminal.robots[0].reference_attempted);
  EXPECT_EQ(controller.terminal_recovery_state().phases[0], TerminalPhase::Idle);
}

TEST(ReferenceStop, UnsupportedEligibleReverseStillRejectsOriginalRelease) {
  Controller controller(terminal_model(true));
  controller.configure_terminal_recovery(terminal_parameters());
  restore_reverse(controller);
  EXPECT_THROW(controller.step(terminal_input(true)), UnsupportedControlContract);
}

TEST(ReferenceStop, IneligibleReverseUsesOriginalStopWithoutReleaseAttempt) {
  Controller controller(terminal_model(true));
  controller.configure_terminal_recovery(terminal_parameters());
  restore_reverse(controller);
  auto input = terminal_input(true);
  input.terminal_eligible[0] = false;
  const auto& result = controller.step(input);
  EXPECT_FALSE(result.terminal.robots[0].reference_attempted);
  EXPECT_EQ(result.effective_modes[0], MotionMode::YIELD_REV_STOP);
  EXPECT_EQ(controller.terminal_recovery_state().phases[0], TerminalPhase::Stop);
}

TEST(ReferenceStop, SupportedEligibleReverseRetainsOriginalGeometryCheck) {
  Controller controller(terminal_model(false));
  controller.configure_terminal_recovery(terminal_parameters());
  restore_reverse(controller);
  const auto& result = controller.step(terminal_input(true));
  EXPECT_TRUE(result.terminal.robots[0].reference_attempted);
  EXPECT_FALSE(result.terminal.robots[0].reference_geometry_qualified);
  EXPECT_FALSE(result.terminal.robots[0].reference_accepted);
}

namespace {
ControllerConfig bounded_terminal_model(bool sampled = true) {
  auto json = Json::parse(terminal_model(false).canonical_config);
  json["common"]["drive"] = {{"residual_v_bound", 1.1}, {"residual_omega_bound", .8}};
  json["runtime"]["robust_control"] = {{"speed_tube_v", .03}, {"speed_tube_w", .02},
    {"reserve_residual_in_raw_authority", false}};
  json["method"]["sampled_wall_braking"] = sampled;
  return config_from_json(json.dump());
}
void restore_brake(Controller& controller) {
  TerminalRecoveryState episode;
  episode.phases[0] = TerminalPhase::Brake;
  episode.reference_stop_status[0] = ReferenceStopEpisode::Stopping;
  episode.reference_stop_epoch[0] = 0;
  ASSERT_TRUE(controller.restore_terminal_recovery(episode));
}
}

TEST(ReferenceStop, SpeedTubeResumesAdmittedForwardTask) {
  auto config = bounded_terminal_model();
  config.linear_slew_limit_mps2 = config.angular_slew_limit_radps2 = .3;
  Controller controller(config);
  EXPECT_FALSE(controller.terminal_recovery_parameters().finite_inward_stop_target);
  restore_brake(controller);
  auto input = terminal_input(false); input.states[0][3] = -.01;
  input.previous_applied_provided.fill(true); input.previous_applied_epoch_ns.fill(0);
  input.previous_applied_acceleration[0] = .3;
  const auto& result = controller.step(input);
  EXPECT_TRUE(result.qualified);
  EXPECT_EQ(result.effective_modes[0], MotionMode::CRUISE);
  EXPECT_EQ(result.effective_references[0], (Vec2{.35, 0}));
  EXPECT_GT(result.robots[0].net_control[0], 0);
  EXPECT_LE(std::abs(result.robots[0].net_control[0] - .3), .3 + 1e-12);
  EXPECT_LE(std::abs(result.robots[0].net_control[1]), .3 + 1e-12);
  EXPECT_EQ(controller.terminal_recovery_state().phases[0], TerminalPhase::Idle);
  EXPECT_EQ(controller.terminal_recovery_state().reference_stop_status[0], ReferenceStopEpisode::Invalidated);
}

TEST(ReferenceStop, SpeedTubeRecoveryRejectsAnAlreadyConsumedSlewReserve) {
  auto config = bounded_terminal_model();
  config.linear_slew_limit_mps2 = config.angular_slew_limit_radps2 = .3;
  Controller controller(config); restore_brake(controller);
  auto input = terminal_input(false); input.states[0][3] = -.01;
  input.previous_applied_provided.fill(true); input.previous_applied_epoch_ns.fill(0);
  EXPECT_THROW(controller.step(input), UnsupportedControlContract);
}

TEST(ReferenceStop, BoundedRecoveryRejectsEmptyHardDomainAndIneligibleGoal) {
  auto config = bounded_terminal_model(false);
  Controller controller(config); restore_brake(controller);
  auto input = terminal_input(false); input.states[0][1] = -.305;
  const auto& blocked = controller.step(input);
  EXPECT_FALSE(blocked.terminal.robots[0].reference_attempted);
  EXPECT_FALSE(blocked.qualified);
  input.terminal_eligible[0] = false; restore_brake(controller);
  const auto& ineligible = controller.step(input);
  EXPECT_FALSE(ineligible.terminal.robots[0].reference_attempted);
}

TEST(ReferenceStop, BoundedRecoveryDoesNotReplaceGoalHoldOrIdleCruise) {
  Controller controller(bounded_terminal_model());
  auto input = terminal_input(false);
  const auto& idle = controller.step(input);
  EXPECT_FALSE(idle.terminal.robots[0].reference_attempted);
  EXPECT_EQ(idle.effective_references[0], (Vec2{.35, 0}));
  input.states[0] = {3.2, 0, 0, 0, 0}; input.states[1][0] = -3.2;
  input.modes[0] = MotionMode::YIELD_HOLD; input.references[0] = {};
  restore_brake(controller);
  const auto& held = controller.step(input);
  EXPECT_FALSE(held.terminal.robots[0].reference_attempted);
  EXPECT_EQ(held.effective_modes[0], MotionMode::YIELD_HOLD);
  EXPECT_EQ(held.effective_references[0], (Vec2{}));
}

TEST(ReferenceStop, BoundedNearGoalReverseKeepsItsOriginalTubeDomain) {
  Controller controller(bounded_terminal_model()); restore_reverse(controller);
  const auto& result = controller.step(terminal_input(true));
  EXPECT_FALSE(result.terminal.robots[0].reference_attempted);
  EXPECT_EQ(result.effective_modes[0], MotionMode::YIELD_REV_CRUISE);
  EXPECT_LE(result.robots[0].net_control[0], 0);
  EXPECT_TRUE(result.robots[0].net_box.contains(result.robots[0].net_control, 1e-12));
}
