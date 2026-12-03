#include "amr_control_core/native_task_policy.hpp"

#include <nlohmann/json.hpp>

namespace amr_control_core {
namespace {

using Json = nlohmann::json;

double norm(const Vec2& value) { return std::sqrt(value[0] * value[0] + value[1] * value[1]); }
bool stopped(const State& state, double tolerance) {
  return std::abs(state[3]) <= tolerance && std::abs(state[4]) <= tolerance;
}
void positive(double value, const char* reason) {
  if (!std::isfinite(value) || value <= 0.0) throw std::invalid_argument(reason);
}
double physical_wall_clearance(const ControllerConfig& config, const State& pose, const Rectangle& shape) {
  const double c = std::cos(pose[2]), s = std::sin(pose[2]);
  double minimum = std::numeric_limits<double>::infinity();
  for (const auto& wall : config.walls) {
    const double support = shape.half_length * std::abs(c * wall.normal[0] + s * wall.normal[1]) +
      shape.half_width * std::abs(-s * wall.normal[0] + c * wall.normal[1]);
    minimum = std::min(minimum, (wall.offset - (pose[0] * wall.normal[0] + pose[1] * wall.normal[1])) - support);
  }
  for (const auto& obstacle : config.obstacles)
    minimum = std::min(minimum, rectangle_distance(pose, obstacle.state, shape, obstacle.shape));
  return minimum;
}
PocketNominalParameters nominal_parameters(const Json& value) {
  PocketNominalParameters p;
#define READ_N(key) p.key = value.value(#key, p.key)
  READ_N(speed_gain); READ_N(heading_gain); READ_N(omega_gain);
  READ_N(goal_position_tolerance); READ_N(goal_heading_tolerance);
#undef READ_N
  for (double field : {p.speed_gain, p.heading_gain, p.omega_gain,
                       p.goal_position_tolerance, p.goal_heading_tolerance})
    positive(field, "Invalid native physical nominal gain or goal tolerance");
  for (const auto* key : {"circulation_gain", "circulation_beta"})
    if (value.contains(key) && (!value[key].is_number() || !std::isfinite(value[key].get<double>()) || value[key].get<double>() < 0.0))
      throw std::invalid_argument("Invalid original circulation gain declaration");
  if (value.contains("lane_tracking_gain")) positive(value["lane_tracking_gain"], "Invalid original lane tracking gain");
  return p;
}
PocketBudget pocket_budget(const Json& value) {
  PocketBudget p;
#define READ_P(key) p.key = value.value(#key, p.key)
  READ_P(position_tolerance); READ_P(heading_tolerance); READ_P(position_trigger);
  READ_P(heading_trigger); READ_P(omega_trigger); READ_P(dwell_time);
#undef READ_P
  return p;
}
const char* mode_name(MotionMode mode) {
  switch (mode) {
    case MotionMode::CRUISE: return "CRUISE";
    case MotionMode::PASS: return "PASS";
    case MotionMode::YIELD_BRAKE: return "YIELD_BRAKE";
    case MotionMode::YIELD_REV_CRUISE: return "YIELD_REV_CRUISE";
    case MotionMode::YIELD_REV_STOP: return "YIELD_REV_STOP";
    case MotionMode::YIELD_HOLD: return "YIELD_HOLD";
  }
  throw std::invalid_argument("Unknown native task mode");
}
Json number(double value) {
  return std::isfinite(value) ? Json(value) : Json(value > 0.0 ? "inf" : "-inf");
}
Json nullable(const char* text) { return text ? Json(text) : Json(nullptr); }
Json pose_json(const NativePocketPoseCertificate& c) {
  return {{"certified", c.certified}, {"wall_clearance_lower_bound_m", number(c.wall_clearance_lower_bound_m)},
          {"pass_envelope_clearance_lower_bound_m", number(c.pass_envelope_clearance_lower_bound_m)},
          {"pass_envelope_top_m", c.pass_envelope_top_m}};
}
Json route_json(const NativeRouteCertificate& c) {
  return {{"evaluated", c.evaluated}, {"clear", c.clear}, {"robot", c.robot}, {"samples", c.samples},
          {"start", c.start}, {"finish", c.finish}, {"source_time_s", c.source_time_s},
          {"clearance_lower_bound_m", number(c.clearance_lower_bound_m)},
          {"minimum_wall_clearance_m", number(c.minimum_wall_clearance_m)},
          {"minimum_peer_clearance_m", number(c.minimum_peer_clearance_m)},
          {"position_tube_m", c.position_tube_m}, {"heading_tube_rad", c.heading_tube_rad},
          {"sampling_remainder_m", c.sampling_remainder_m}};
}
Json task_json(const NativeTaskResult& result) {
  Json json = {{"count", result.count}, {"modes", Json::array()}, {"requested_modes", Json::array()},
    {"references", Json::array()}, {"nominal_raw", Json::array()}, {"targets", Json::array()},
    {"route_indices", Json::array()}, {"terminal_eligible", Json::array()}, {"goal_complete", Json::array()},
    {"yield_complete", Json::array()}, {"exit_path", Json::array()}, {"guard_reason", Json::array()},
    {"execution_guard_reason", Json::array()}, {"retreat_certificates", Json::array()},
    {"exit_certificates", Json::array()}, {"pocket_pose_certificates", Json::array()},
    {"pair_priorities", Json::array()}, {"pair_priorities_provided", result.pair_priorities_provided},
    {"mission_complete", result.mission_complete}, {"pocket_extension", result.pocket_extension},
    {"waiting", result.waiting}, {"fault", nullable(result.fault)},
    {"circulation_requested", result.circulation_requested}, {"circulation_passable", result.circulation_passable},
    {"tangential_excitation", Json::array()}};
  for (std::size_t i = 0; i < result.count; ++i) {
    json["modes"].push_back(mode_name(result.modes[i])); json["requested_modes"].push_back(mode_name(result.requested_modes[i]));
    json["references"].push_back(result.references[i]); json["nominal_raw"].push_back(result.nominal_raw[i]);
    json["tangential_excitation"].push_back(result.tangential_excitation[i]);
    json["targets"].push_back(result.targets[i]); json["route_indices"].push_back(result.route_indices[i]);
    json["terminal_eligible"].push_back(result.terminal_eligible[i]); json["goal_complete"].push_back(result.goal_complete[i]);
    json["yield_complete"].push_back(result.yield_complete[i]); json["exit_path"].push_back(result.exit_path[i]);
    json["guard_reason"].push_back(nullable(result.guard_reason[i]));
    json["execution_guard_reason"].push_back(nullable(result.execution_guard_reason[i]));
    json["retreat_certificates"].push_back(route_json(result.retreat_certificates[i]));
    json["exit_certificates"].push_back(route_json(result.exit_certificates[i]));
    json["pocket_pose_certificates"].push_back(pose_json(result.pocket_pose_certificates[i]));
    Json priorities = Json::array();
    for (std::size_t j = 0; j < result.count; ++j) priorities.push_back(result.pair_priorities[i][j]);
    json["pair_priorities"].push_back(priorities);
  }
  return json;
}

}  // namespace

NativePocketPoseCertificate certify_native_pocket_pose(
    const ControllerConfig& config, std::size_t robot, const Vec3& pose,
    const PocketBudget& budget, double pass_envelope_top) {
  if (robot >= config.count || !finite(pose) || !std::isfinite(pass_envelope_top))
    throw std::invalid_argument("Invalid pocket pose certificate input");
  budget.validate(config.stopping);
  const auto& shape = config.shapes[robot];
  const State state{pose[0], pose[1], pose[2], 0, 0};
  const double tube = budget.position_tolerance + shape.radius() * budget.heading_tolerance;
  const double radius = shape.half_length * std::abs(std::sin(pose[2])) + shape.half_width * std::abs(std::cos(pose[2]));
  NativePocketPoseCertificate certificate;
  certificate.wall_clearance_lower_bound_m = physical_wall_clearance(config, state, shape) - tube - config.geometry.wall_clearance;
  certificate.pass_envelope_clearance_lower_bound_m = pose[1] - radius - tube - pass_envelope_top - config.geometry.wall_clearance;
  certificate.pass_envelope_top_m = pass_envelope_top;
  certificate.certified = certificate.wall_clearance_lower_bound_m >= 0.0 && certificate.pass_envelope_clearance_lower_bound_m >= 0.0;
  return certificate;
}

NativeRouteCertificate certify_native_pocket_route(
    const ControllerConfig& config, std::size_t robot, const ReversePocketPath& path,
    const std::array<State, kMaxRobots>& states, double source_time_s) {
  if (robot >= config.count || !std::isfinite(source_time_s)) throw std::invalid_argument("Invalid pocket route certificate owner/time");
  for (std::size_t i = 0; i < config.count; ++i)
    if (!finite(states[i])) throw std::invalid_argument("Nonfinite pocket route participant");
  path.validate();
  NativeRouteCertificate certificate;
  certificate.evaluated = true; certificate.robot = robot; certificate.source_time_s = source_time_s;
  certificate.start = path.start; certificate.finish = path.finish;
  const auto& shape = config.shapes[robot];
  const double dx = path.finish[0] - path.start[0], dy = path.finish[1] - path.start[1];
  const double position_lipschitz = std::hypot(dx, 1.875 * dy);
  const double heading_lipschitz = 6.0 * std::abs(dy / dx);
  certificate.sampling_remainder_m = (position_lipschitz + shape.radius() * heading_lipschitz) /
    (2.0 * (kPocketCertificateSamples - 1));
  for (std::size_t sample = 0; sample < kPocketCertificateSamples; ++sample) {
    const auto pose = path.evaluate(sample * (1.0 / (kPocketCertificateSamples - 1)));
    const State state{pose[0], pose[1], pose[2], 0, 0};
    certificate.minimum_wall_clearance_m = std::min(certificate.minimum_wall_clearance_m,
      physical_wall_clearance(config, state, shape));
    for (std::size_t peer = 0; peer < config.count; ++peer)
      if (peer != robot) certificate.minimum_peer_clearance_m = std::min(certificate.minimum_peer_clearance_m,
        rectangle_distance(state, states[peer], shape, config.shapes[peer]));
  }
  const double tube = certificate.position_tube_m + shape.radius() * certificate.heading_tube_rad;
  certificate.clearance_lower_bound_m = std::min(certificate.minimum_wall_clearance_m, certificate.minimum_peer_clearance_m) -
    certificate.sampling_remainder_m - tube - config.geometry.wall_clearance;
  certificate.clear = certificate.clearance_lower_bound_m >= 0.0;
  return certificate;
}

struct NativeTaskPolicy::Workspace {
  explicit Workspace(const ControllerConfig& value) : config(value) {
    result.count = config.count; result.targets = config.goals;
    unsupported.reserve(512);
    try { initialize(); }
    catch (const std::exception& error) { unsupported = error.what(); result.fault = unsupported.c_str(); }
    initial_result = result;
  }

  void initialize() {
    const auto root = Json::parse(config.canonical_config);
    const auto& scene = root.at("scenario"); const auto& common = root.at("common");
    const auto name = scene.value("name", std::string{});
    if (name != "exp1" && name != "exp3" && name != "exp3_cascade")
      throw std::invalid_argument("Unsupported native physical task; offline constraint replay remains available");
    if (scene.contains("route_lanes") && !scene["route_lanes"].is_null() && scene["route_lanes"] != false)
      throw std::invalid_argument("Native shared guidance requires explicit straight task lanes");
    result.circulation_requested = scene.value("circulation", false);
    circulation_gain = common.value("nominal", Json::object()).value("circulation_gain", 1.6);
    circulation_beta = common.value("nominal", Json::object()).value("circulation_beta", .35);
    lane_tracking_gain = common.value("nominal", Json::object()).value("lane_tracking_gain", 3.0);
    nominal = nominal_parameters(common.value("nominal", Json::object()));
    if (config.stopping.dt != 0.02) throw std::invalid_argument("Native physical task retains its 20 ms period");
    cruise_speed = scene.at("cruise_speed"); positive(cruise_speed, "Invalid native task cruise speed");
    if (cruise_speed > config.stopping.v_max) throw std::invalid_argument("Native task cruise speed exceeds the declared domain");
    stop_tolerance = root.value("runtime", Json::object()).value("stop_tolerance", 0.0);
    if (!std::isfinite(stop_tolerance) || stop_tolerance < 0.0 || stop_tolerance > 0.001)
      throw std::invalid_argument("Native physical rest resolution must lie in [0, 0.001]");
    for (std::size_t i = 0; i < config.count; ++i) {
      const State state = scene.at("initial_states")[i].get<State>();
      if (!finite(state) || !finite(config.goals[i])) throw std::invalid_argument("Nonfinite native physical task state/goal");
      starts[i] = {state[0], state[1]};
    }
    initialize_priorities(scene);
    if (name == "exp1") {
      if (config.count != 2) throw std::invalid_argument("Native common Exp 1 requires two robots");
      const double passing_width = 2 * (config.shapes[0].half_width + config.shapes[1].half_width) +
        2 * config.geometry.wall_clearance + config.geometry.pair_clearance;
      result.circulation_passable = scene.at("world").at("width").get<double>() >= passing_width;
      if (result.circulation_requested && !result.circulation_passable) {
        if (!scene.at("world").contains("pocket_x_min") || scene.at("world")["pocket_x_min"].is_null())
          throw std::invalid_argument("Single-lane task has no declared passing pocket");
        result.pocket_extension = true;
        initialize_pocket(scene, common);
        return;
      }
      initialize_routes(scene);
      return;
    }
    result.pocket_extension = true;
    if (scene.contains("routes") && !scene["routes"].is_null()) throw std::invalid_argument("Pocket extension cannot silently consume a general waypoint route");
    initialize_pocket(scene, common);
  }

  void initialize_priorities(const Json& scene) {
    for (std::size_t i = 0; i < config.count; ++i)
      for (std::size_t j = 0; j < config.count; ++j) result.pair_priorities[i][j] = i == j ? 0.0 : 0.5;
    Json ranks;
    double share = 0.25;
    if (scene.contains("priority_ranks")) ranks = scene["priority_ranks"];
    if (scene.contains("priorities")) {
      const auto& declaration = scene["priorities"];
      const auto mode = declaration.at("mode").get<std::string>();
      if (mode == "rank") { ranks = declaration.at("ranks"); share = declaration.at("high_share"); }
      else if (mode == "uniform" || mode == "index_order") {
        share = declaration.at(mode == "uniform" ? "value" : "high_share");
        if (!std::isfinite(share) || share < 0.0 || share > 1.0) throw std::invalid_argument("Invalid native pair priority share");
        for (std::size_t i = 0; i < config.count; ++i) for (std::size_t j = i + 1; j < config.count; ++j) {
          result.pair_priorities[i][j] = share; result.pair_priorities[j][i] = 1.0 - share;
        }
        result.pair_priorities_provided = true; return;
      } else throw std::invalid_argument("Unsupported native task priority declaration");
    }
    if (!std::isfinite(share) || share < 0.0 || share > 1.0) throw std::invalid_argument("Invalid native rank priority share");
    if (!ranks.is_null()) {
      if (!ranks.is_array() || ranks.size() != config.count) throw std::invalid_argument("Native priority ranks require one rank per robot");
      std::array<bool, kMaxRobots> seen{};
      for (const auto& rank : ranks) {
        if (!rank.is_number_integer() || rank.get<int>() < 0 || rank.get<std::size_t>() >= config.count || seen[rank.get<std::size_t>()])
          throw std::invalid_argument("Native priority ranks must be a permutation");
        seen[rank.get<std::size_t>()] = true;
      }
      for (std::size_t i = 0; i < config.count; ++i) for (std::size_t j = i + 1; j < config.count; ++j) {
        result.pair_priorities[i][j] = ranks[i].get<int>() < ranks[j].get<int>() ? share : 1.0 - share;
        result.pair_priorities[j][i] = 1.0 - result.pair_priorities[i][j];
      }
    }
    result.pair_priorities_provided = true;
  }

  void initialize_routes(const Json& scene) {
    switch_m = scene.value("waypoint_switch_m", 0.2);
    if (!std::isfinite(switch_m) || switch_m < 0.0) throw std::invalid_argument("Invalid native waypoint switching distance");
    if (!scene.contains("routes") || scene["routes"].is_null()) return;
    const auto& declared = scene["routes"];
    if (!declared.is_array() || declared.size() != config.count) throw std::invalid_argument("Native routes require one finite waypoint list per robot");
    routes_provided = true;
    for (std::size_t i = 0; i < config.count; ++i) {
      if (!declared[i].is_array() || declared[i].size() > kMaxTaskWaypoints)
        throw std::invalid_argument("Native straight route exceeds its preallocated waypoint capacity");
      const Vec2 ray{config.goals[i][0] - starts[i][0], config.goals[i][1] - starts[i][1]};
      const double length = norm(ray); double previous = 0.0;
      for (const auto& item : declared[i]) {
        const auto point = item.get<Vec2>();
        if (!finite(point)) throw std::invalid_argument("Nonfinite native waypoint");
        const Vec2 delta{point[0] - starts[i][0], point[1] - starts[i][1]};
        const double cross = ray[0] * delta[1] - ray[1] * delta[0];
        const double along = length > 0.0 ? dot(delta, ray) / length : norm(delta);
        const double rounding = 128 * std::numeric_limits<double>::epsilon() * (1.0 + length * norm(delta));
        if (std::abs(cross) > rounding || along < previous - rounding || along > length + rounding)
          throw std::invalid_argument("Native physical task supports only monotonic straight waypoint routes; turning routes need an explicit implementation");
        routes[i].push(point); previous = along;
      }
    }
  }

  void initialize_pocket(const Json& scene, const Json& common) {
    const auto& world = scene.at("world");
    if (world.value("type", std::string("corridor")) != "corridor" || !world.contains("pocket_x_min") || world["pocket_x_min"].is_null())
      throw std::invalid_argument("Native pocket extension requires the original finite corridor pocket");
    const double width = world.at("width"), left = world.at("x_min"), right = world.at("x_max");
    const double pocket_left = world.at("pocket_x_min"), pocket_right = world.at("pocket_x_max"), top = world.at("pocket_top");
    if (!std::isfinite(width) || !std::isfinite(left) || !std::isfinite(right) || !std::isfinite(pocket_left) || !std::isfinite(pocket_right) || !std::isfinite(top) ||
        width <= 0.0 || !(left < pocket_left && pocket_left < pocket_right && pocket_right < right) || top <= width / 2)
      throw std::invalid_argument("Invalid original pocket geometry");
    const auto& shape = config.shapes[0];
    if (width >= 4 * shape.half_width + config.geometry.pair_clearance + 2 * config.geometry.wall_clearance)
      throw std::invalid_argument("Native Exp 3 violates the original single-lane width inequality");
    PocketFleetConfig fleet;
    fleet.count = config.count; fleet.passer = scene.value("passer", std::size_t{1});
    fleet.stopping = config.stopping; fleet.budget = pocket_budget(common.value("pocket_budget", Json::object()));
    fleet.nominal = nominal; fleet.goals = config.goals; fleet.drives = config.drives;
    fleet.cruise_speed = cruise_speed; fleet.path_speed = scene.value("path_speed", 0.15);
    fleet.conflict_distance = scene.value("conflict_distance", 4.0); fleet.stop_tolerance = stop_tolerance;
    const bool cascade = scene.value("name", std::string{}) == "exp3_cascade";
    const auto protocol = scene.value("native_pocket_protocol", cascade ? std::string("ros_cascade") : std::string("benchmark"));
    if (protocol == "benchmark") fleet.protocol = PocketFleetProtocol::BENCHMARK;
    else if (protocol == "ros_cascade") fleet.protocol = PocketFleetProtocol::ROS_CASCADE;
    else throw std::invalid_argument("Unsupported explicitly declared native pocket protocol");
    if (scene.contains("yielders")) {
      for (const auto& slot : scene["yielders"]) fleet.yielders.push({slot.at("robot"), slot.at("pocket_pose").get<Vec3>(), slot.at("clear_distance")});
    } else {
      if (config.count != 2) throw std::invalid_argument("Native pocket fleet requires explicit yielding roles");
      fleet.yielders.push({0, scene.at("pocket_pose").get<Vec3>(), scene.at("clear_distance")});
    }
    if (fleet.passer >= config.count || !(config.goals[fleet.passer][0] < starts[fleet.passer][0]))
      throw std::invalid_argument("Original pocket passer must travel toward decreasing x");
    const double pass_top = scene.at("pass_envelope_top");
    for (const auto& slot : fleet.yielders) {
      if (slot.robot >= config.count || !(slot.pocket_pose[0] < starts[slot.robot][0]))
        throw std::invalid_argument("Native pocket slot must lie behind its yielding robot");
      result.pocket_pose_certificates[slot.robot] = certify_native_pocket_pose(config, slot.robot, slot.pocket_pose, fleet.budget, pass_top);
      if (!result.pocket_pose_certificates[slot.robot].certified)
        throw std::invalid_argument("Original configured pocket pose/budget is not certified; geometry and time limit remain fixed");
    }
    for (std::size_t i = 0; i < fleet.yielders.size; ++i) for (std::size_t j = i + 1; j < fleet.yielders.size; ++j) {
      const auto& a = fleet.yielders[i]; const auto& b = fleet.yielders[j];
      const State qa{a.pocket_pose[0], a.pocket_pose[1], a.pocket_pose[2], 0, 0};
      const State qb{b.pocket_pose[0], b.pocket_pose[1], b.pocket_pose[2], 0, 0};
      const double tube_a = fleet.budget.position_tolerance + config.shapes[a.robot].radius() * fleet.budget.heading_tolerance;
      const double tube_b = fleet.budget.position_tolerance + config.shapes[b.robot].radius() * fleet.budget.heading_tolerance;
      if (rectangle_distance(qa, qb, config.shapes[a.robot], config.shapes[b.robot]) <= tube_a + tube_b + config.geometry.pair_clearance)
        throw std::invalid_argument("Original pocket stopping tubes overlap");
    }
    pocket = std::make_unique<FleetPocketPolicy>(fleet);
  }

  void update_targets(const std::array<State, kMaxRobots>& states) {
    result.targets = config.goals;
    if (!routes_provided) return;
    for (std::size_t i = 0; i < config.count; ++i) {
      auto& index = result.route_indices[i]; const auto& route = routes[i];
      while (index < route.size) {
        const auto& point = route[index]; const auto& previous = index ? route[index - 1] : starts[i];
        const Vec2 direction{point[0] - previous[0], point[1] - previous[1]};
        const double length = norm(direction);
        if (length > 0.0 && ((states[i][0] - point[0]) * direction[0] + (states[i][1] - point[1]) * direction[1]) / length < -switch_m) break;
        ++index;
      }
      if (index < route.size) {
        const auto& point = route[index];
        const Vec2 following = index + 1 < route.size ? route[index + 1] : Vec2{config.goals[i][0], config.goals[i][1]};
        result.targets[i] = {point[0], point[1], std::atan2(following[1] - point[1], following[0] - point[0])};
      }
    }
  }

  void advance_straight(const std::array<State, kMaxRobots>& states) {
    update_targets(states);
    for (std::size_t i = 0; i < config.count; ++i) {
      result.tangential_excitation[i] = {};
      const bool route_done = !routes_provided || result.route_indices[i] == routes[i].size;
      MotionMode mode;
      if (completed[i] || (braking[i] && pocket_goal_satisfied(states[i], config.goals[i], nominal, stop_tolerance))) {
        completed[i] = true; mode = MotionMode::YIELD_HOLD;
      } else if (braking[i]) mode = MotionMode::YIELD_BRAKE;
      else if (route_done && pocket_goal_brake_ready(states[i], config.goals[i], nominal, config.stopping)) {
        braking[i] = true; mode = MotionMode::YIELD_BRAKE;
      } else mode = MotionMode::CRUISE;
      auto reference = pocket_nominal_reference(states[i], result.targets[i], cruise_speed, nominal, config.stopping);
      if (result.circulation_requested && result.circulation_passable && mode == MotionMode::CRUISE) {
        const Vec2 delta{result.targets[i][0] - states[i][0], result.targets[i][1] - states[i][1]};
        const double distance = norm(delta);
        Vec2 direction{delta[0] / std::max(distance, 1e-12), delta[1] / std::max(distance, 1e-12)};
        const bool lane_tracking = !routes_provided && config.obstacles.size == 0 && config.count == 2 &&
          std::abs(std::sin(config.goals[0][2])) <= 1e-10 && std::abs(std::sin(config.goals[1][2])) <= 1e-10 &&
          std::cos(config.goals[0][2]) * std::cos(config.goals[1][2]) < 0 &&
          std::abs(config.goals[0][1] - config.goals[1][1]) > 1e-10;
        if (lane_tracking) direction = {std::cos(result.targets[i][2]),
          lane_tracking_gain * (result.targets[i][1] - states[i][1])};
        for (std::size_t j = 0; j < config.count; ++j) if (!lane_tracking && i != j && !separate_straight_lanes(i, j)) {
          const double h = pair_geometry(states[i], states[j], config.shapes[i], config.shapes[j], config.geometry).value;
          const auto tangent = circulation_direction({states[i][0], states[i][1]}, {states[j][0], states[j][1]},
            h, circulation_gain, circulation_beta, true);
          for (std::size_t axis = 0; axis < 2; ++axis) {
            result.tangential_excitation[i][axis] += tangent[axis]; direction[axis] += tangent[axis];
          }
        }
        const bool terminal = distance <= nominal.goal_position_tolerance;
        const double heading = terminal ? result.targets[i][2] : std::atan2(direction[1], direction[0]);
        const double error = std::remainder(heading - states[i][2], 2 * kPi);
        reference = {terminal ? 0.0 : std::min(cruise_speed, 1.5 * distance) * std::max(0.0, std::cos(error)),
          std::clamp(nominal.heading_gain * error, -config.stopping.omega_max, config.stopping.omega_max)};
      }
      if (mode == MotionMode::YIELD_BRAKE || mode == MotionMode::YIELD_HOLD) reference = {0, 0};
      result.requested_modes[i] = mode;
      const bool residual_hold = mode == MotionMode::YIELD_HOLD &&
        (std::abs(states[i][3]) > config.stopping.speed_tube_v || std::abs(states[i][4]) > config.stopping.speed_tube_w);
      // The original forward NET box accepts [-1e-12, 0) at its zero-speed
      // boundary. Keep the request/reference and unmodified measured state.
      const bool forward_numeric_domain = (mode == MotionMode::CRUISE || mode == MotionMode::PASS) &&
        states[i][3] >= -config.stopping.speed_tube_v - 1e-12;
      if (residual_hold || (states[i][3] < 0.0 && !forward_numeric_domain)) {
        mode = states[i][3] < 0.0 ? MotionMode::YIELD_REV_STOP : MotionMode::YIELD_BRAKE;
        reference = {0, 0};
        result.execution_guard_reason[i] = residual_hold ? "hold_has_observed_velocity_residual" : "observed_velocity_has_wrong_mode_sign";
      }
      result.modes[i] = mode; result.references[i] = reference;
      result.nominal_raw[i] = raw_control(states[i], {nominal.speed_gain * (reference[0] - states[i][3]),
                                                    nominal.omega_gain * (reference[1] - states[i][4])}, config.drives[i]);
      result.terminal_eligible[i] = route_done; result.goal_complete[i] = completed[i];
    }
    result.mission_complete = true;
    for (std::size_t i = 0; i < config.count; ++i) result.mission_complete = result.mission_complete && completed[i];
  }

  bool separate_straight_lanes(std::size_t i, std::size_t j, Vec2* separation_axis = nullptr) const {
    // A straight corridor with disjoint route strips already supplies the
    // transverse separation that circulation would otherwise create.
    // The safety QP still checks the actual poses and every sampled wall/pair row.
    if (routes_provided || config.obstacles.size != 0) return false;
    const Vec2 di{config.goals[i][0] - starts[i][0], config.goals[i][1] - starts[i][1]};
    const Vec2 dj{config.goals[j][0] - starts[j][0], config.goals[j][1] - starts[j][1]};
    const double li = norm(di), lj = norm(dj);
    if (li == 0 || lj == 0) return false;
    const Vec2 along{di[0] / li, di[1] / li}, across{-along[1], along[0]};
    if (std::abs(dot(across, dj)) > 1e-10 * lj) return false;
    const double theta_i = std::atan2(di[1], di[0]), theta_j = std::atan2(dj[1], dj[0]);
    const State pi{starts[i][0], starts[i][1], theta_i, 0, 0};
    const State pj{starts[j][0], starts[j][1], theta_j, 0, 0};
    if (physical_wall_clearance(config, pi, config.shapes[i]) < config.geometry.wall_clearance ||
        physical_wall_clearance(config, pj, config.shapes[j]) < config.geometry.wall_clearance ||
        physical_wall_clearance(config, {config.goals[i][0], config.goals[i][1], theta_i, 0, 0}, config.shapes[i]) < config.geometry.wall_clearance ||
        physical_wall_clearance(config, {config.goals[j][0], config.goals[j][1], theta_j, 0, 0}, config.shapes[j]) < config.geometry.wall_clearance)
      return false;
    const bool separated = std::abs(dot(across, {starts[j][0] - starts[i][0], starts[j][1] - starts[i][1]})) >=
      config.shapes[i].half_width + config.shapes[j].half_width + config.geometry.pair_clearance;
    if (separated && separation_axis) *separation_axis = across;
    return separated;
  }

  void advance_pocket(const std::array<State, kMaxRobots>& states, double time) {
    PocketFleetGuards guards;
    for (const auto& slot : pocket->config().yielders) {
      const auto robot = slot.robot;
      if (pocket->automaton(robot).mode() == MotionMode::YIELD_BRAKE && stopped(states[robot], stop_tolerance)) {
        const auto path = pocket->retreat_request(robot, states[robot]);
        result.retreat_certificates[robot] = certify_native_pocket_route(config, robot, path, states, time);
        guards.retreat_evaluated[robot] = true; guards.retreat_clear[robot] = result.retreat_certificates[robot].clear;
      }
      bool peer_cleared = states[pocket->config().passer][0] <= slot.pocket_pose[0] - slot.clear_distance;
      for (const auto& other : pocket->config().yielders)
        if (other.pocket_pose[0] > slot.pocket_pose[0] &&
            !(result.yield_complete[other.robot] && !result.exit_path[other.robot])) peer_cleared = false;
      if (peer_cleared && pocket->automaton(robot).mode() == MotionMode::YIELD_HOLD) {
        const auto* path = pocket->active_path(robot);
        if (path) {
          result.exit_certificates[robot] = certify_native_pocket_route(config, robot, *path, states, time);
          guards.exit_evaluated[robot] = true; guards.exit_clear[robot] = result.exit_certificates[robot].clear;
        }
      }
    }
    const auto& selected = pocket->advance(states, time, guards);
    result.modes = selected.modes; result.requested_modes = selected.requested_modes;
    result.references = selected.references; result.nominal_raw = selected.nominal_raw;
    result.terminal_eligible = selected.terminal_eligible; result.goal_complete = selected.goal_complete;
    result.yield_complete = selected.yield_complete; result.exit_path = selected.exit_path;
    result.guard_reason = selected.guard_reason; result.execution_guard_reason = selected.execution_guard_reason;
    result.mission_complete = selected.all_goals_complete; result.waiting = selected.waiting; result.fault = selected.fault;
    // The physical receiver retains the original signed stop adapter. This
    // does not change the declared benchmark reverse reference or route gates.
    for (std::size_t i = 0; i < config.count; ++i) {
      const bool reverse = result.modes[i] == MotionMode::YIELD_REV_CRUISE || result.modes[i] == MotionMode::YIELD_REV_STOP;
      const bool residual_hold = result.modes[i] == MotionMode::YIELD_HOLD && (states[i][3] != 0.0 || states[i][4] != 0.0);
      if (residual_hold || (reverse ? states[i][3] > 0.0 : states[i][3] < 0.0)) {
        result.modes[i] = states[i][3] < 0.0 ? MotionMode::YIELD_REV_STOP : MotionMode::YIELD_BRAKE;
        result.references[i] = {0, 0};
        result.nominal_raw[i] = raw_control(states[i], {-nominal.speed_gain * states[i][3], -nominal.omega_gain * states[i][4]}, config.drives[i]);
        result.execution_guard_reason[i] = residual_hold ? "hold_has_observed_velocity_residual" : "observed_velocity_has_wrong_mode_sign";
      }
    }
  }

  ControllerConfig config;
  NativeTaskResult result{};
  NativeTaskResult initial_result{};
  PocketNominalParameters nominal{};
  std::array<Vec2, kMaxRobots> starts{};
  std::array<FixedBuffer<Vec2, kMaxTaskWaypoints>, kMaxRobots> routes{};
  std::array<bool, kMaxRobots> completed{}, braking{};
  std::unique_ptr<FleetPocketPolicy> pocket;
  double cruise_speed = 0.35, stop_tolerance = 0.0, switch_m = 0.2;
  double circulation_gain = 1.6, circulation_beta = .35;
  double lane_tracking_gain = 3.0;
  double last_time = -std::numeric_limits<double>::infinity();
  bool routes_provided = false;
  std::string unsupported;
};

NativeTaskPolicy::NativeTaskPolicy(const ControllerConfig& config) : workspace_(std::make_unique<Workspace>(config)) {}
NativeTaskPolicy::~NativeTaskPolicy() = default;
const NativeTaskResult& NativeTaskPolicy::last_result() const noexcept { return workspace_->result; }
void NativeTaskPolicy::reset() noexcept {
  auto& w = *workspace_;
  w.result = w.initial_result; w.completed.fill(false); w.braking.fill(false);
  w.last_time = -std::numeric_limits<double>::infinity();
  if (w.pocket) w.pocket->reset();
}
bool NativeTaskPolicy::supported() const noexcept { return workspace_->unsupported.empty(); }
const char* NativeTaskPolicy::unsupported_reason() const noexcept {
  return workspace_->unsupported.empty() ? nullptr : workspace_->unsupported.c_str();
}
bool NativeTaskPolicy::straight_lane_axis(std::size_t first, std::size_t second, Vec2& across) const {
  const auto& w = *workspace_;
  if (!w.unsupported.empty() || w.result.pocket_extension || first >= w.config.count ||
      second >= w.config.count || first == second) return false;
  return w.separate_straight_lanes(first, second, &across);
}
const NativeTaskResult& NativeTaskPolicy::advance(const std::array<State, kMaxRobots>& states, double time) {
  auto& workspace = *workspace_;
  if (!workspace.unsupported.empty()) throw std::invalid_argument(workspace.unsupported);
  if (!std::isfinite(time) || time < workspace.last_time) throw std::invalid_argument("Native task source time must be finite and monotonic");
  for (std::size_t i = 0; i < workspace.config.count; ++i)
    if (!finite(states[i])) throw std::invalid_argument("Native task requires finite states from every participant");
  workspace.last_time = time;
  workspace.result.guard_reason.fill(nullptr); workspace.result.execution_guard_reason.fill(nullptr);
  workspace.result.retreat_certificates.fill(NativeRouteCertificate{});
  workspace.result.exit_certificates.fill(NativeRouteCertificate{});
  workspace.result.fault = nullptr;
  if (workspace.pocket) workspace.advance_pocket(states, time);
  else workspace.advance_straight(states);
  return workspace.result;
}

std::string native_task_replay_json(const std::string& operation, const std::string& input_json) {
  const auto input = Json::parse(input_json);
  const auto config = config_from_json(input.at("config").dump());
  if (operation == "pocket_pose_certificate") {
    return pose_json(certify_native_pocket_pose(config, input.at("robot"), input.at("pocket_pose").get<Vec3>(),
      pocket_budget(input.value("budget", Json::object())), input.at("pass_envelope_top"))).dump();
  }
  if (operation == "pocket_route_certificate") {
    std::array<State, kMaxRobots> states{};
    for (std::size_t i = 0; i < config.count; ++i) states[i] = input.at("states")[i].get<State>();
    const ReversePocketPath path{input.at("start").get<Vec2>(), input.at("finish").get<Vec2>()};
    return route_json(certify_native_pocket_route(config, input.at("robot"), path, states, input.value("source_time_s", 0.0))).dump();
  }
  if (operation == "native_task") {
    auto policy = std::make_unique<NativeTaskPolicy>(config); Json steps = Json::array();
    for (const auto& step : input.at("steps")) {
      std::array<State, kMaxRobots> states{};
      for (std::size_t i = 0; i < config.count; ++i) states[i] = step.at("states")[i].get<State>();
      steps.push_back(task_json(policy->advance(states, step.at("time"))));
    }
    return Json{{"steps", steps}}.dump();
  }
  throw std::invalid_argument("Unsupported native task migration operation");
}

}  // namespace amr_control_core
