#include "amr_control_core/controller.hpp"

#include <fstream>
#include <nlohmann/json.hpp>
#include <set>

namespace amr_control_core {
namespace {
using Json = nlohmann::json;
DriveParameters drive_parameters(const Json& j) {
  DriveParameters p;
#define READ(x) p.x = j.value(#x, p.x)
  READ(b_v); READ(b_omega); READ(a_min); READ(a_max); READ(alpha_max);
  READ(damping_v_bound); READ(damping_omega_bound); READ(damping_v_slope); READ(damping_omega_slope);
  READ(residual_v_bound); READ(residual_omega_bound);
#undef READ
  if (!finite(p.net_limits()) || std::min(p.net_limits()[0], p.net_limits()[1]) <= 0.0)
    throw std::invalid_argument("Actuation must exceed damping and residual bounds");
  return p;
}
void add_rack_faces(ControllerConfig& c, const StaticRectangle& o) {
  const double x = o.state[0], y = o.state[1], hx = o.shape.half_length, hy = o.shape.half_width;
  if (o.state[2] != 0.0) return;
  c.finite_faces.push({{{-1.0, 0.0}, -(x + hx), o.label + ":east_face"}, 1, 0, y, hy, x + hx, 1.0});
  c.finite_faces.push({{{1.0, 0.0}, x - hx, o.label + ":west_face"}, 1, 0, y, hy, x - hx, -1.0});
  c.finite_faces.push({{{0.0, -1.0}, -(y + hy), o.label + ":north_face"}, 0, 1, x, hx, y + hy, 1.0});
  c.finite_faces.push({{{0.0, 1.0}, y - hy, o.label + ":south_face"}, 0, 1, x, hx, y - hy, -1.0});
}
void build_world(ControllerConfig& c, const Json& w) {
  const std::string kind = w.value("type", "corridor");
  if (kind == "rigid") {
    const std::size_t walls_begin = c.walls.size, obstacles_begin = c.obstacles.size, faces_begin = c.finite_faces.size;
    build_world(c, w.at("base"));
    const double angle = w.at("angle"), cosine = std::cos(angle), sine = std::sin(angle);
    const Vec2 translation = w.at("translation").get<Vec2>();
    if (!std::isfinite(angle) || !finite(translation)) throw std::invalid_argument("Nonfinite rigid world transform");
    auto rotate = [&](const Vec2& value) { return Vec2{cosine * value[0] - sine * value[1], sine * value[0] + cosine * value[1]}; };
    auto transform_wall = [&](Wall& wall) {
      wall.normal = rotate(wall.normal); wall.offset += dot(wall.normal, translation);
    };
    for (std::size_t i = walls_begin; i < c.walls.size; ++i) transform_wall(c.walls[i]);
    for (std::size_t i = obstacles_begin; i < c.obstacles.size; ++i) {
      auto& state = c.obstacles[i].state;
      const auto position = rotate({state[0], state[1]});
      state[0] = position[0] + translation[0]; state[1] = position[1] + translation[1]; state[2] += angle;
    }
    for (std::size_t i = faces_begin; i < c.finite_faces.size; ++i) {
      auto& face = c.finite_faces[i]; transform_wall(face.wall);
      const auto origin = rotate(face.origin); face.origin = {origin[0] + translation[0], origin[1] + translation[1]};
      for (auto& axis : face.basis) axis = rotate(axis);
    }
  } else if (kind == "warehouse") {
    const double size = w.value("size", 30.0), perimeter = w.value("perimeter_aisle", 3.6);
    const double main = w.value("main_aisle", 3.6), narrow = w.value("narrow_aisle", 1.6);
    const int blocks = w.value("blocks", 3);
    const double half = size / 2, length = (size - 2 * perimeter - (blocks - 1) * main) / blocks;
    c.walls.push({{-1, 0}, half, "west_end"}); c.walls.push({{1, 0}, half, "east_end"});
    c.walls.push({{0, -1}, half, "south_end"}); c.walls.push({{0, 1}, half, "north_end"});
    const double depth = (length - narrow) / 2;
    auto rack = [&](double x, double y, double hx, double hy, const std::string& label) {
      const StaticRectangle body{{x, y, 0.0, 0.0, 0.0}, {hx, hy}, label};
      add_rack_faces(c, body);
      if (!w.contains("bay_length") || w["bay_length"].is_null()) { c.obstacles.push(body); return; }
      const bool along_x = hx > hy;
      const double extent = 2 * (along_x ? hx : hy), bay = w.at("bay_length").get<double>();
      const int number = static_cast<int>(std::llround(extent / bay));
      if (number < 1 || std::abs(extent / bay - number) > 1e-9) throw std::invalid_argument("Unequal rack bays");
      const double h = extent / number / 2;
      for (int k = 0; k < number; ++k) {
        const double offset = -extent / 2 + (2 * k + 1) * h;
        c.obstacles.push({{x + (along_x ? offset : 0.0), y + (along_x ? 0.0 : offset), 0.0, 0.0, 0.0},
                          {along_x ? h : hx, along_x ? hy : h}, label + "_bay" + std::to_string(k)});
      }
    };
    for (int column = 0; column < blocks; ++column) for (int row = 0; row < blocks; ++row) {
      const double x0 = -half + perimeter + column * (length + main), y0 = -half + perimeter + row * (length + main);
      const double x1 = x0 + length, y1 = y0 + length;
      const std::string label = "rack_" + std::to_string(column) + std::to_string(row);
      if ((column + row) % 2 == 0) {
        rack(x0 + depth / 2, (y0 + y1) / 2, depth / 2, length / 2, label + "w");
        rack(x1 - depth / 2, (y0 + y1) / 2, depth / 2, length / 2, label + "e");
      } else {
        rack((x0 + x1) / 2, y0 + depth / 2, length / 2, depth / 2, label + "s");
        rack((x0 + x1) / 2, y1 - depth / 2, length / 2, depth / 2, label + "n");
      }
    }
  } else if (kind == "corridor") {
    const double width = w.at("width"), left = w.at("x_min"), right = w.at("x_max");
    const bool pocket = w.contains("pocket_x_min") && !w["pocket_x_min"].is_null();
    const double height = pocket ? w.at("pocket_top").get<double>() - width / 2 : 0.0;
    c.walls.push({{0, -1}, width / 2, "bottom"});
    c.walls.push({{0, 1}, width / 2 + height, "top"});
    c.walls.push({{-1, 0}, -left, "left_end"}); c.walls.push({{1, 0}, right, "right_end"});
    if (pocket) {
      const double pleft = w.at("pocket_x_min"), pright = w.at("pocket_x_max");
      const double cy = width / 2 + height / 2;
      if (pleft > left) {
        const StaticRectangle a{{(left + pleft) / 2, cy, 0, 0, 0}, {(pleft - left) / 2, height / 2}, "left_shoulder"};
        c.obstacles.push(a);
        c.finite_faces.push({{{0, 1}, width / 2, a.label + ":bottom_face"}, 0, 1, a.state[0], a.shape.half_length, width / 2, -1.0});
      }
      if (right > pright) {
        const StaticRectangle b{{(pright + right) / 2, cy, 0, 0, 0}, {(right - pright) / 2, height / 2}, "right_shoulder"};
        c.obstacles.push(b);
        c.finite_faces.push({{{0, 1}, width / 2, b.label + ":bottom_face"}, 0, 1, b.state[0], b.shape.half_length, width / 2, -1.0});
      }
    }
  } else if (kind == "intersection") {
    const double half = w.at("half_extent"), aisle = w.at("width").get<double>() / 2;
    c.walls.push({{-1, 0}, half, "west_end"}); c.walls.push({{1, 0}, half, "east_end"});
    c.walls.push({{0, -1}, half, "south_end"}); c.walls.push({{0, 1}, half, "north_end"});
    const std::array<std::array<int, 2>, 4> signs{{{1, 1}, {-1, 1}, {-1, -1}, {1, -1}}};
    const std::array<const char*, 4> labels{{"northeast_corner", "northwest_corner", "southwest_corner", "southeast_corner"}};
    for (std::size_t i = 0; i < signs.size(); ++i) {
      const int sx = signs[i][0], sy = signs[i][1];
      StaticRectangle o{{sx * (half + aisle) / 2, sy * (half + aisle) / 2, 0, 0, 0},
                         {(half - aisle) / 2, (half - aisle) / 2}, labels[i]};
      c.obstacles.push(o);
      c.finite_faces.push({{{static_cast<double>(sx), 0}, aisle, o.label + ":vertical_face"}, 1, 0,
                          o.state[1], o.shape.half_width, aisle / sx, static_cast<double>(-sx)});
      c.finite_faces.push({{{0, static_cast<double>(sy)}, aisle, o.label + ":horizontal_face"}, 0, 1,
                          o.state[0], o.shape.half_length, aisle / sy, static_cast<double>(-sy)});
    }
  } else throw std::invalid_argument("Unsupported native map: " + kind);
}
}  // namespace

void validate_sampled_wall_contract(const ControllerConfig& c) {
  if (!c.sampled_wall_braking) return;
  if (c.method != Method::Full || !c.sampled_separation || !c.corner_wall_cbf || !c.four_vertex_wall_braking ||
      c.source_speed_error != 0 || c.source_yaw_rate_error != 0 ||
      c.dispatch_delay_ns != 0 || c.execution_delay_ns != 0)
    throw std::invalid_argument("Sampled wall braking requires complete vertices, exact velocities and synchronous observations");
  const double rho = std::min(c.geometry.wall_clearance - c.wall_sampling.reserve - c.required_clearance,
    (c.geometry.pair_clearance - c.pair_sampling_reserve - c.required_clearance) / 2);
  for (std::size_t i = 0; i < c.count; ++i) {
    const double required = c.source_position_error_m + 2 * c.shapes[i].radius() *
      std::sin(std::min(c.source_yaw_error_rad, kPi) / 2) +
      std::max(c.stopping.v_max, std::abs(c.stopping.v_min)) * c.source_yaw_error_rad * c.stopping.dt;
    if (required > 0 && rho < required)
      throw std::invalid_argument("Geometric rho does not cover the declared pose error over the NET hold");
  }
}

ControllerConfig config_from_json(const std::string& bytes) {
  const auto root = Json::parse(bytes);
  const auto& common = root.at("common"); const auto& scenario = root.at("scenario");
  ControllerConfig c; c.canonical_config = root.dump();
  if (root.at("common").contains("configuration_version")) {
    const auto& version = root.at("common").at("configuration_version");
    if (!version.is_number_unsigned() && (!version.is_number_integer() || version.get<std::int64_t>() < 0))
      throw std::invalid_argument("configuration_version must be an unsigned 64-bit integer");
    c.configuration_version = version.get<std::uint64_t>();
  }
  c.count = scenario.at("initial_states").size();
  if (c.count < 2 || c.count > kMaxRobots) throw std::invalid_argument("Native fleet size outside preallocated capacity");
  const auto& shape = common.at("shape");
  const Rectangle body{shape.at("half_length"), shape.at("half_width")};
  if (body.half_length <= 0 || body.half_width <= 0) throw std::invalid_argument("Invalid body dimensions");
  const auto base_drive = common.value("drive", Json::object());
  const auto robust_control = root.value("runtime", Json::object()).value("robust_control", Json::object());
  c.angular_slew_limit_radps2 = robust_control.value("angular_slew_limit_radps2", 0.0);
  c.linear_slew_limit_mps2 = robust_control.value("linear_slew_limit_mps2", 0.0);
  if (!std::isfinite(c.angular_slew_limit_radps2) || c.angular_slew_limit_radps2 < 0)
    throw std::invalid_argument("Angular slew change must be finite and nonnegative");
  if (!std::isfinite(c.linear_slew_limit_mps2) || c.linear_slew_limit_mps2 < 0)
    throw std::invalid_argument("Linear slew change must be finite and nonnegative");
  for (std::size_t i = 0; i < c.count; ++i) {
    auto values = base_drive;
    if (scenario.contains("drive_overrides") && !scenario["drive_overrides"][i].is_null()) values.update(scenario["drive_overrides"][i]);
    c.shapes[i] = body; c.drives[i] = drive_parameters(values);
    c.drives[i].reserve_residual_in_raw_authority = robust_control.value("reserve_residual_in_raw_authority", true);
    c.goals[i] = scenario.at("goals")[i].get<Vec3>();
  }
  const auto geometry = common.value("geometry", Json::object());
#define READ_G(x) c.geometry.x = geometry.value(#x, c.geometry.x)
  READ_G(epsilon_d); READ_G(epsilon_s); READ_G(kappa); READ_G(pair_clearance); READ_G(wall_clearance);
#undef READ_G
  c.required_clearance = common.value("required_clearance_m", 0.02);
  c.wall_sampling.reserve = std::max(0.0, c.geometry.wall_clearance - c.required_clearance);
  c.pair_sampling_reserve = std::max(0.0, c.geometry.pair_clearance - c.required_clearance);
  if (common.contains("clearance_budget")) {
    const auto& b = common["clearance_budget"];
    c.required_clearance = b.value("delta_req_m", 0.02);
    c.wall_sampling.reserve = b.value("delta_num_wall_m", 0.0005);
    c.pair_sampling_reserve = b.value("delta_num_pair_m", 0.0005);
    const double rho = b.value("rho_m", 0.0);
    c.geometry.wall_clearance = c.required_clearance + c.wall_sampling.reserve + rho;
    c.geometry.pair_clearance = c.required_clearance + c.pair_sampling_reserve + 2 * rho;
  }
  const auto braking = common.value("braking", Json::object());
#define READ_B(x) c.braking.x = braking.value(#x, c.braking.x)
  READ_B(a_eff); READ_B(eta); READ_B(epsilon_h); READ_B(k2);
#undef READ_B
  const auto stopping = common.value("stopping", Json::object());
#define READ_S(x) c.stopping.x = stopping.value(#x, c.stopping.x)
  READ_S(dt); READ_S(v_max); READ_S(v_min); READ_S(omega_max); READ_S(omega_max_reverse);
  READ_S(k_v); READ_S(k_omega); READ_S(a_stop); READ_S(alpha_stop); READ_S(gamma_v); READ_S(gamma_omega);
#undef READ_S
  c.stopping.speed_tube_v = robust_control.value("speed_tube_v", 0.0);
  c.stopping.speed_tube_w = robust_control.value("speed_tube_w", 0.0);
  if (!std::isfinite(c.stopping.speed_tube_v) || !std::isfinite(c.stopping.speed_tube_w) ||
      c.stopping.speed_tube_v < 0 || c.stopping.speed_tube_w < 0)
    throw std::invalid_argument("Speed tubes must be finite and nonnegative");
  c.wall_sampling.dt = c.stopping.dt; c.wall_sampling.substeps = common.value("safety_substeps", 10);
  const auto parallel = common.value("parallel", Json::object());
  c.parallel.angle_activation = parallel.value("angle_activation", c.parallel.angle_activation);
  c.parallel.clearance_activation = parallel.value("clearance_activation", c.parallel.clearance_activation);
  c.parallel.k_omega = parallel.value("k_omega", c.parallel.k_omega);
  const auto qp = common.value("qp", Json::object());
  c.qp.control_weights = qp.value("control_weights", c.qp.control_weights);
#define READ_Q(x) c.qp.x = qp.value(#x, c.qp.x)
  READ_Q(clf_penalty); READ_Q(safety_weight); READ_Q(parallel_weight); READ_Q(slack_quadratic);
  READ_Q(brake_regularization); READ_Q(feasibility_tolerance);
#undef READ_Q
  const auto robust = common.value("robustness", Json::object());
  c.robustness.k2 = robust.value("k2", c.robustness.k2);
  c.robustness.gain_error = robust.value("gain_error", c.robustness.gain_error);
  c.robustness.drift_error = robust.value("drift_error", 0.0);
  c.robustness.temporal_lipschitz = robust.value("temporal_lipschitz", 0.0);
  if (c.robustness.k2 != c.braking.k2) throw std::invalid_argument("Robust margin and braking fixed gains differ");
  const auto nominal = common.value("nominal", Json::object());
  c.speed_gain = nominal.value("speed_gain", 3.0); c.omega_gain = nominal.value("omega_gain", 10.0);
  const auto runtime = root.value("runtime", Json::object());
  c.max_observation_age_s = runtime.value("max_observation_age_s", 0.1);
  c.dispatch_delay_ns = static_cast<std::int64_t>(std::llround(runtime.value("dispatch_delay_s", 0.0) * 1e9));
  c.execution_net_error_v = runtime.value("execution_net_error_v", c.drives[0].residual_v_bound);
  c.execution_net_error_w = runtime.value("execution_net_error_w", c.drives[0].residual_omega_bound);
  const auto observation = root.value("observation", Json::object());
  c.source_position_error_m = observation.value("position_error_m", 0.0);
  c.source_yaw_error_rad = observation.value("yaw_error_rad", 0.0);
  const double pose_age = observation.value("pose_delay_s", 0.0);
  if (pose_age != 0.0 && pose_age != c.stopping.dt && pose_age != 2 * c.stopping.dt)
    throw std::invalid_argument("Pose sensor delay must be zero, one or two control periods");
  double sensor_v = 0.0, sensor_w = 0.0;
  for (std::size_t i = 0; i < c.count; ++i) {
    sensor_v = std::max(sensor_v, std::max(c.stopping.v_max, std::abs(c.stopping.v_min)) +
      c.drives[i].residual_v_bound * c.stopping.dt);
    sensor_w = std::max(sensor_w, std::max(c.stopping.omega_max, c.stopping.omega_max_reverse) +
      c.drives[i].residual_omega_bound * c.stopping.dt);
  }
  c.source_position_error_m += sensor_v * pose_age;
  c.source_yaw_error_rad += sensor_w * pose_age;
  c.source_speed_error = runtime.value("source_speed_error", 0.0);
  c.source_yaw_rate_error = runtime.value("source_yaw_rate_error", 0.0);
  for (double bound : {c.execution_net_error_v, c.execution_net_error_w, c.source_position_error_m,
      c.source_yaw_error_rad, c.source_speed_error, c.source_yaw_rate_error})
    if (!std::isfinite(bound) || bound < 0.0) throw std::invalid_argument("Execution/source bounds must be finite and nonnegative");
  c.execution_delay_ns = static_cast<std::int64_t>(std::llround(root.value("plant", Json::object()).value("execution_delay", 0.0) * 1e9));
  const auto method = root.value("method", Json{{"name", "full_local_static_core"}});
  c.method_name = method.at("name").get<std::string>();
  if (c.method_name == "poly_robust" || c.method_name == "poly_cbf" || c.method_name == "poly_shared_reference_stop_terminal" ||
      method.value("controller", "rectangle") == "poly_cbf") {
    c.method = Method::PolyCBF; c.poly_k1 = method.value("linear_hocbf_k1", 2.0);
    c.capability_projection = method.value("capability_projection", false);
    c.sampled_separation = c.pair_braking_continuation = c.enforce_parallel = false;
    c.corner_wall_cbf = c.keep_separation_branch = false;
    if (c.robustness.drift_error != 0 || c.robustness.temporal_lipschitz != 0 || c.robustness.gain_error != Vec2{})
      throw std::invalid_argument("PolyCBF has no separately calibrated uncertainty rows");
  } else if (c.method_name == "dmpc" || c.method_name == "dmpc_core" || method.value("controller", "rectangle") == "dmpc") {
    c.method = Method::ShapeAwareDMPC;
    c.sampled_separation = c.pair_braking_continuation = c.enforce_parallel = false;
  } else {
    const std::set<std::string> supported{"full_local_static_core", "full_local_static_local", "full_rollback_core", "full_rollback_local",
      "full_pair_continuation_core", "full_pair_continuation_local", "full_sampled_core", "full_sampled_local"};
    if (!supported.count(c.method_name)) throw std::invalid_argument("Unsupported native method declaration: " + c.method_name);
    const bool current = c.method_name.find("local_static") != std::string::npos;
    const bool sampled = current || c.method_name.find("continuation") != std::string::npos || c.method_name.find("sampled") != std::string::npos;
    c.sampled_separation = method.value("sampled_separation", sampled);
    c.pair_braking_continuation = method.value("pair_braking_continuation", current || c.method_name.find("continuation") != std::string::npos);
#define READ_FLAG(x) c.x = method.value(#x, c.x)
    READ_FLAG(capability_projection); READ_FLAG(static_capability_domain); READ_FLAG(enforce_parallel);
    READ_FLAG(corner_wall_cbf); READ_FLAG(keep_separation_branch); READ_FLAG(prefer_sat);
    READ_FLAG(nonrotating_braking_candidates); READ_FLAG(four_vertex_wall_braking);
    READ_FLAG(sampled_wall_braking);
    READ_FLAG(preserve_straight_lane_separation);
    READ_FLAG(static_frozen_axis_recovery); READ_FLAG(pair_frozen_axis_recovery);
#undef READ_FLAG
    c.wall_sampling.state_assertions_in_qp = method.value("wall_state_assertions_in_qp", false);
    c.neighbor_radius = method.value("neighbor_radius", c.method_name == "full_local_static_local" ? 4.0 : std::numeric_limits<double>::infinity());
    c.finite_soft_target = method.value("terminal_finite_inward_stop_target", current);
    c.static_distance_range = method.contains("static_distance") ? method["static_distance"].value("range_m", 2.5) :
      current ? 2.5 : std::numeric_limits<double>::infinity();
    // This enables the algorithm factor; its separate F1 owner qualification
    // is unavailable to ROS. Observed zeros never activate this factor.
    c.exact_hold_responsibility = method.value("exact_hold_responsibility", current);
    if (method.contains("linear_stopping") && !method["linear_stopping"].is_null())
      throw std::invalid_argument("Native selected methods require the original nonlinear stopping law");
    if (method.contains("successor_guard") && method.at("successor_guard") != false)
      throw std::invalid_argument("successor_guard is retired; use the original implementation for that policy");
    if (method.contains("admission") || method.value("motion_coordination", false))
      throw std::invalid_argument("Native method does not implement route admission or motion coordination");
  }
  if (method.value("sampled_wall_braking", false) && c.method != Method::Full)
    throw std::invalid_argument("Sampled wall braking requires the complete rectangle filter");
  c.slew_aware_capture = method.value("slew_aware_capture", false);
  if (c.slew_aware_capture) {
    for (std::size_t i = 0; i < c.count; ++i) for (auto mode : {MotionMode::YIELD_HOLD, MotionMode::YIELD_REV_STOP})
      slew_capture_input_box({}, mode, c.drives[i], c.stopping, {},
        {c.linear_slew_limit_mps2, c.angular_slew_limit_radps2});
  }
  if (method.value("preserve_straight_lane_separation", false) &&
      (c.method != Method::Full || !c.sampled_separation || !c.pair_braking_continuation))
    throw std::invalid_argument("Straight lane separation requires Full and complete pair sampling/endpoint rows");
  if (c.acceleration_slew_enabled()) {
    const auto runtime = root.value("runtime", Json::object());
    if (!runtime.value("fleet_owner", false) ||
        !runtime.value("main_actuator_metadata", false) || runtime.value("execution_protocol", "") != "synchronous")
      throw std::invalid_argument("Acceleration slew requires synchronous native fleet execution and startup metadata");
  }
  if (c.sampled_wall_braking &&
      (observation.value("bias_y_m", 0.0) != 0 || observation.value("delay_s", 0.0) != 0))
    throw std::invalid_argument("Sampled wall braking requires complete vertices, exact velocities and synchronous observations");
  validate_sampled_wall_contract(c);
  build_world(c, scenario.at("world"));
  return c;
}

ControllerConfig load_config(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot read native configuration: " + path);
  return config_from_json(std::string(std::istreambuf_iterator<char>(stream), {}));
}
}  // namespace amr_control_core
