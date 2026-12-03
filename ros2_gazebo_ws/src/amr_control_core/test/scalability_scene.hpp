#pragma once

#include "amr_control_core/controller.hpp"
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>

namespace scalability {
using namespace amr_control_core;
using Json = nlohmann::json;
constexpr double kCruiseSpeed = .04;

struct Scene { ControllerConfig config; FleetInput input; Json declaration; };

inline Scene scene(const std::string& path, std::size_t count, unsigned seed) {
  std::ifstream stream(path);
  Json doc; stream >> doc;
  // The offline owner supplies continuous actual-request anchors from exact NET holds.
  doc.erase("observation");
  doc.erase("experiment");
  auto& task = doc["scenario"];
  task = {{"name", "scalability_intersection"}, {"world", {{"type", "intersection"},
           {"half_extent", 4.5}, {"width", 3.2}}},
          {"cruise_speed", kCruiseSpeed},
          {"initial_states", Json::array()}, {"goals", Json::array()}};
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> jitter(-.008, .008);
  Scene output;
  output.input.count = count;
  output.input.previous_applied_provided.fill(true);
  output.input.previous_applied_epoch_ns.fill(-20'000'000);
  const double radius = count == 2 ? 1.15 : count == 8 ? 1.75 : 1.5;
  for (std::size_t i = 0; i < count; ++i) {
    const double angle = kPi / 8 + 2 * kPi * i / count;
    const double x = radius * std::cos(angle) + jitter(rng);
    const double y = radius * std::sin(angle) + jitter(rng);
    const double heading = std::atan2(-y, -x);
    State state{x, y, heading, kCruiseSpeed, 0};
    output.input.states[i] = state;
    output.input.modes[i] = MotionMode::CRUISE;
    task["initial_states"].push_back(state);
    task["goals"].push_back(Vec3{-x, -y, heading});
  }
  output.config = config_from_json(doc.dump());
  output.declaration = doc;
  return output;
}

inline void references(FleetInput& input, const ControllerConfig& config) {
  for (std::size_t i = 0; i < input.count; ++i) {
    const auto& state = input.states[i];
    const auto& goal = config.goals[i];
    const double heading = std::atan2(goal[1] - state[1], goal[0] - state[0]);
    const double error = std::remainder(heading - state[2], 2 * kPi);
    input.references[i] = {kCruiseSpeed * std::max(0.0, std::cos(error)), std::clamp(2.5 * error, -.6, .6)};
  }
}

inline std::size_t interacting(const StepResult& result) {
  std::size_t count = 0;
  for (const auto& pair : result.pairs)
    if (pair.selected_branch != "outside_radius" && pair.evaluations.size > 0) ++count;
  return count;
}

inline Vec2 applied_net_control(const FleetInput& input, const StepResult& result,
                               std::size_t i, double dt) {
  if (result.qualified) return result.robots[i].net_control;
  const auto& state = input.states[i];
  return result.robots[i].net_box.clip({-state[3] / dt, -state[4] / dt});
}

inline bool advance(Controller& controller, FleetInput& input, const StepResult& result) {
  const auto& config = controller.config();
  const auto dt_ns = std::llround(config.stopping.dt * 1e9);
  std::array<ExecutionEvidence, kMaxRobots> holds{};
  for (std::size_t i = 0; i < input.count; ++i) {
    auto& hold = holds[i];
    hold.robot_id = i;
    hold.epoch_ns = hold.source_ns = hold.receipt_ns = hold.apply_ns = input.epoch_ns;
    hold.sequence = input.sequence;
    hold.hold_until_ns = hold.hold_end_ns = input.epoch_ns + dt_ns;
    hold.brake = !result.qualified;
    hold.net_control = applied_net_control(input, result, i, config.stopping.dt);
    hold.raw_control = result.qualified ? result.robots[i].raw_control :
      raw_control(input.states[i], hold.net_control, config.drives[i]);
    hold.apply_state = input.states[i];
    hold.end_state = predict_held_net_state(hold.apply_state, hold.net_control, config.stopping.dt);
    hold.valid = hold.complete = hold.state_available = true;
    hold.status = 2;
  }
  const bool committed = result.qualified && controller.commit_actual(input.epoch_ns, holds, input.count);
  if (!committed) controller.reset_history();
  for (std::size_t i = 0; i < input.count; ++i) {
    input.states[i] = holds[i].end_state;
    input.previous_applied_acceleration[i] = holds[i].net_control[0];
    input.previous_applied_alpha[i] = holds[i].net_control[1];
    input.previous_applied_epoch_ns[i] = input.epoch_ns;
  }
  input.epoch_ns += dt_ns;
  ++input.sequence;
  return committed;
}
}  // namespace scalability
