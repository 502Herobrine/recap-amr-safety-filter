#include "amr_control_core/replay_geometry.hpp"
#include "amr_control_core/sampling.hpp"

namespace amr_control_core {
namespace {
using Json = nlohmann::json;
GeometryParameters geometry_parameters(const Json& j) {
  GeometryParameters p;
  p.epsilon_d = j.value("epsilon_d", p.epsilon_d); p.epsilon_s = j.value("epsilon_s", p.epsilon_s);
  p.kappa = j.value("kappa", p.kappa); p.pair_clearance = j.value("pair_clearance", p.pair_clearance);
  p.wall_clearance = j.value("wall_clearance", p.wall_clearance);
  return p;
}
BrakingParameters braking_parameters(const Json& j) {
  BrakingParameters p;
  p.a_eff = j.value("a_eff", p.a_eff); p.eta = j.value("eta", p.eta);
  p.epsilon_h = j.value("epsilon_h", p.epsilon_h); p.k2 = j.value("k2", p.k2);
  p.k1 = j.value("k1", p.k1);
  return p;
}
Rectangle rectangle(const Json& j) { return {j.at("half_length"), j.at("half_width")}; }
DriveParameters drive_parameters(const Json& j) {
  DriveParameters p;
#define READ_DRIVE(x) p.x = j.value(#x, p.x)
  READ_DRIVE(b_v); READ_DRIVE(b_omega); READ_DRIVE(a_min); READ_DRIVE(a_max); READ_DRIVE(alpha_max);
  READ_DRIVE(damping_v_bound); READ_DRIVE(damping_omega_bound);
  READ_DRIVE(damping_v_slope); READ_DRIVE(damping_omega_slope);
  READ_DRIVE(residual_v_bound); READ_DRIVE(residual_omega_bound);
  READ_DRIVE(reserve_residual_in_raw_authority);
#undef READ_DRIVE
  return p;
}
StoppingParameters stopping_parameters(const Json& j) {
  StoppingParameters p;
#define READ_STOP(x) p.x = j.value(#x, p.x)
  READ_STOP(dt); READ_STOP(v_max); READ_STOP(v_min); READ_STOP(omega_max); READ_STOP(omega_max_reverse);
  READ_STOP(k_v); READ_STOP(k_omega); READ_STOP(a_stop); READ_STOP(alpha_stop);
  READ_STOP(gamma_v); READ_STOP(gamma_omega);
  READ_STOP(speed_tube_v); READ_STOP(speed_tube_w);
#undef READ_STOP
  return p;
}
InputBox input_box(const Json& j) { return {j.at("lower").get<Vec2>(), j.at("upper").get<Vec2>()}; }
Json encode_box(const InputBox& box) { return {{"lower", box.lower}, {"upper", box.upper}}; }
Json encode_geometry(const GeometryEvaluation& geo) {
  Json gradient = Json::array(), hessian = Json::array();
  for (std::size_t r = 0; r < geo.dimension; ++r) {
    gradient.push_back(geo.gradient[r]);
    Json row = Json::array();
    for (std::size_t t = 0; t < geo.dimension; ++t) row.push_back(geo.hessian[r][t]);
    hessian.push_back(row);
  }
  return {{"value", geo.value}, {"gradient", gradient}, {"hessian", hessian}};
}
Json encode_hocbf(const HOCBFEvaluation& row) {
  Json gain = Json::array();
  for (std::size_t i = 0; i < row.body_count; ++i) gain.push_back(row.gains[i]);
  return {{"h", row.h}, {"hdot", row.hdot}, {"lf2", row.lf2}, {"psi1", row.psi1},
          {"drift", row.drift}, {"gains", gain}};
}
template<std::size_t N> Json encode_rows(const FixedBuffer<AffineConstraint, N>& rows) {
  Json A = Json::array(), b = Json::array(), labels = Json::array(), families = Json::array();
  for (const auto& row : rows) {
    A.push_back(row.normal); b.push_back(row.offset); labels.push_back(row.label); families.push_back(row.family);
  }
  return {{"A", A}, {"b", b}, {"labels", labels}, {"families", families}, {"residual_convention", "A u + b >= 0"}};
}
Json encode_number(double value) {
  if (std::isfinite(value)) return value;
  if (std::isnan(value)) throw std::runtime_error("Nonfinite migration result");
  return value > 0 ? Json("inf") : Json("-inf");
}
Json encode_period(const FrozenAxisCycleRows& period) {
  Json rows = Json::array(), diagnostics = Json::array();
  for (const auto& row : period.rows) rows.push_back({{"h", row.h}, {"hdot", row.hdot}, {"lf2", row.lf2},
    {"drift", row.drift}, {"gains", row.gains}, {"required_acceleration", row.required_acceleration},
    {"acceleration_error", row.acceleration_error}, {"remainder_rate", row.remainder_rate},
    {"dt", row.dt}, {"corners", row.corners}});
  for (const auto& diag : period.diagnostics) {
    const char* reason = diag.reason == CycleGapDiagnostic::Reason::NegativeInitialGap ? "negative_initial_gap" :
      diag.reason == CycleGapDiagnostic::Reason::ClosingAtZeroGap ? "closing_at_zero_gap" : "nonfinite_acceleration_requirement";
    diagnostics.push_back({{"corners", diag.corners}, {"h", diag.h}, {"hdot", diag.hdot}, {"reason", reason}});
  }
  return {{"axis", period.axis}, {"rows", rows}, {"admissible", period.admissible}, {"diagnostics", diagnostics},
    {"minimum_h", encode_number(period.minimum_h)}, {"jerk_bounds", period.jerk_bounds},
    {"residual_transport_rates", period.residual_transport_rates}, {"acceleration_error", period.acceleration_error},
    {"dt", period.dt}, {"static_second", period.static_second}};
}
}

nlohmann::json geometry_replay_case(const std::string& op, const nlohmann::json& input) {
  if (op == "pair_geometry") {
    const auto states = input.at("states").get<std::array<State, 2>>();
    const std::array<Rectangle, 2> shapes{rectangle(input.at("shapes")[0]), rectangle(input.at("shapes")[1])};
    return encode_geometry(pair_geometry(states[0], states[1], shapes[0], shapes[1],
      geometry_parameters(input.at("geometry")), input.value("fixed_second", false)));
  }
  if (op == "wall_geometry") {
    const auto& w = input.at("wall");
    return encode_geometry(wall_geometry(input.at("state").get<State>(),
      {w.at("normal").get<Vec2>(), w.at("offset"), w.value("label", "wall")},
      rectangle(input.at("shape")), geometry_parameters(input.at("geometry"))));
  }
  if (op == "polygon_pair_geometry") {
    const auto states = input.at("states").get<std::array<State, 2>>();
    const std::array<Rectangle, 2> shapes{rectangle(input.at("shapes")[0]), rectangle(input.at("shapes")[1])};
    return encode_geometry(polygon_pair_geometry(states[0], states[1], shapes[0], shapes[1],
      input.at("kappa"), input.at("clearance")));
  }
  if (op == "polygon_wall_geometry") {
    const auto& w = input.at("wall");
    return encode_geometry(polygon_wall_geometry(input.at("state").get<State>(),
      {w.at("normal").get<Vec2>(), w.at("offset"), w.value("label", "wall")},
      rectangle(input.at("shape")), input.at("kappa"), input.at("clearance")));
  }
  if (op == "braking_hocbf") {
    const auto& j = input.at("evaluation");
    GeometryEvaluation geo;
    geo.value = j.at("value"); geo.dimension = j.at("gradient").size();
    for (std::size_t r = 0; r < geo.dimension; ++r) {
      geo.gradient[r] = j.at("gradient")[r];
      for (std::size_t t = 0; t < geo.dimension; ++t) geo.hessian[r][t] = j.at("hessian")[r][t];
    }
    std::array<Kinematics, 2> kin{};
    for (std::size_t body = 0; body < input.at("states").size(); ++body)
      kin[body] = kinematics(input.at("states")[body].get<State>(), drive_parameters(input.at("drives")[body]));
    return encode_hocbf(braking_hocbf(geo, kin, braking_parameters(input.at("braking"))));
  }
  if (op == "braking") {
    const auto p = braking_parameters(input.at("braking"));
    const double h = input.at("h");
    return {{"alpha", alpha_brk(h, p)}, {"prime", alpha_brk_prime(h, p)}};
  }
  if (op == "net_box") {
    const auto state = input.at("state").get<State>();
    const auto drive = drive_parameters(input.at("drive"));
    const auto stopping = stopping_parameters(input.at("stopping"));
    const auto box = input.contains("slew_change") ?
      slew_viable_input_box(state, motion_mode(input.at("mode").get<std::string>()), drive, stopping,
        input.at("previous_applied").get<Vec2>(), input.at("slew_change").get<Vec2>()) :
      net_input_box(state, motion_mode(input.at("mode").get<std::string>()), drive, stopping);
    const auto raw_box = actuator_box_for_net(state, box, drive);
    const auto command = box.clip({-state[3] / stopping.dt, -state[4] / stopping.dt});
    const auto raw = raw_control(state, command, drive);
    return {{"net_box", encode_box(box)}, {"raw_box", encode_box(raw_box)}, {"damping", damping(state, drive)},
            {"command", command}, {"raw_command", raw}, {"roundtrip_net", net_acceleration(state, raw, drive)}};
  }
  if (op == "net_box_rejection") {
    try {
      net_input_box(input.at("state").get<State>(), motion_mode(input.at("mode").get<std::string>()),
        drive_parameters(input.at("drive")), stopping_parameters(input.at("stopping")));
      return {{"rejected", false}};
    } catch (const std::invalid_argument&) { return {{"rejected", true}}; }
  }
  if (op == "endpoint_root") {
    return {{"required_acceleration", endpoint_acceleration_requirement(input.at("ch"), input.at("cd"),
      input.at("dt"), braking_parameters(input.at("braking")))}};
  }
  if (op == "pair_period") {
    const auto states = input.at("states").get<std::array<State, 2>>();
    const std::array<Rectangle, 2> shapes{rectangle(input.at("shapes")[0]), rectangle(input.at("shapes")[1])};
    const std::array<DriveParameters, 2> drives{drive_parameters(input.at("drives")[0]), drive_parameters(input.at("drives")[1])};
    const std::array<InputBox, 2> boxes{input_box(input.at("net_boxes")[0]), input_box(input.at("net_boxes")[1])};
    return encode_period(frozen_axis_cycle_rows(states, shapes, drives, input.at("axis").get<Vec2>(),
      input.at("clearance"), input.at("dt"), boxes, input.value("static_second", false)));
  }
  if (op == "cycle_axes") {
    const auto states = input.at("states").get<std::array<State, 2>>();
    const std::array<Rectangle, 2> shapes{rectangle(input.at("shapes")[0]), rectangle(input.at("shapes")[1])};
    const auto axes = cycle_axes(states, shapes);
    Json result = Json::array();
    for (const auto& axis : axes) result.push_back(axis);
    return {{"axes", result}};
  }
  if (op == "wall_residual_bounds") {
    const auto state = input.at("state").get<State>();
    const auto shape = rectangle(input.at("shape"));
    const auto drive = drive_parameters(input.at("drive"));
    return {{"bounds", wall_residual_bounds(state, shape, drive, input.at("axis").get<Vec2>(),
      input.at("dt"), input_box(input.at("net_box")), input.value("yaw_error_bound", 0.0))}};
  }
  if (op == "pair_endpoint" || op == "wall_endpoint") {
    const auto p = braking_parameters(input.at("braking"));
    const auto endpoint = [&]() {
      if (op == "wall_endpoint") {
        const auto state = input.at("state").get<State>();
        const auto shape = rectangle(input.at("shape"));
        const auto drive = drive_parameters(input.at("drive"));
        const auto box = input_box(input.at("net_box"));
        const auto& w = input.at("wall");
        const Wall wall{w.at("normal").get<Vec2>(), w.at("offset"), w.value("label", "wall")};
        const auto period = wall_cycle_rows(state, shape, drive, wall,
          input.at("clearance"), input.at("dt"), box, input.value("pose_error_bounds", Vec2{0, 0})[1]);
        return wall_endpoint_certificate(period, state, shape, drive, box, input.at("reserve"), p,
          input.value("pose_error_bounds", Vec2{0, 0}));
      }
      const auto states = input.at("states").get<std::array<State, 2>>();
      const std::array<Rectangle, 2> shapes{rectangle(input.at("shapes")[0]), rectangle(input.at("shapes")[1])};
      const std::array<DriveParameters, 2> drives{drive_parameters(input.at("drives")[0]), drive_parameters(input.at("drives")[1])};
      const std::array<InputBox, 2> boxes{input_box(input.at("net_boxes")[0]), input_box(input.at("net_boxes")[1])};
      const auto period = frozen_axis_cycle_rows(states, shapes, drives, input.at("axis").get<Vec2>(),
        input.at("clearance"), input.at("dt"), boxes);
      return pair_endpoint_certificate(period, states, shapes, drives, boxes, input.at("reserve"), p,
        input.value("pose_error_bounds", Vec2{0, 0}));
    }();
    Json rows = Json::array();
    for (const auto& row : endpoint.rows) {
      const auto single_row = [](const CycleSeparationRow& cycle_row) {
        return Json{{"h", cycle_row.h}, {"hdot", cycle_row.hdot}, {"lf2", cycle_row.lf2},
          {"drift", cycle_row.drift}, {"gains", cycle_row.gains},
          {"required_acceleration", cycle_row.required_acceleration},
          {"acceleration_error", cycle_row.acceleration_error}, {"remainder_rate", cycle_row.remainder_rate},
          {"dt", cycle_row.dt}, {"corners", cycle_row.corners}};
      };
      rows.push_back({{"period_row", single_row(row.period_row)}, {"allocation_row", single_row(row.allocation_row)},
        {"h_braking", row.h_braking}, {"psi_initial", row.psi_initial}, {"ch", row.ch}, {"cd", row.cd},
        {"velocity_remainder_rate", row.velocity_remainder_rate},
        {"terminal_required_nominal_acceleration", row.terminal_required_nominal_acceleration}});
    }
    Json reason = nullptr;
    if (endpoint.reason == PairEndpointCertificate::Reason::IncompletePairPeriod) reason = "incomplete_pair_period";
    if (endpoint.reason == PairEndpointCertificate::Reason::InitialBrakingNotQualified) reason = "initial_fixed_axis_braking_not_qualified";
    if (endpoint.reason == PairEndpointCertificate::Reason::IncompleteWallPeriod) reason = "incomplete_wall_period";
    const Json certificate = {{"rows", rows}, {"admissible", endpoint.admissible},
      {"minimum_initial_h", encode_number(endpoint.minimum_initial_h)},
      {"minimum_initial_psi", encode_number(endpoint.minimum_initial_psi)},
      {"velocity_remainder_rate", endpoint.velocity_remainder_rate},
      {"numerical_reserve", endpoint.numerical_reserve}, {"reason", reason}};
    if (input.contains("raw_controls")) {
      const auto values = endpoint.minimum_endpoint_lower(input.at("raw_controls").get<Gain>(), p);
      Json encoded = Json::array();
      for (double value : values) encoded.push_back(encode_number(value));
      return {{"certificate", certificate}, {"minimum_endpoint_lower", encoded}};
    }
    return certificate;
  }
  if (op == "pair_branches") {
    const auto states = input.at("states").get<std::array<State, 2>>();
    const std::array<Rectangle, 2> shapes{rectangle(input.at("shapes")[0]), rectangle(input.at("shapes")[1])};
    const std::array<DriveParameters, 2> drives{drive_parameters(input.at("drives")[0]), drive_parameters(input.at("drives")[1])};
    FixedBuffer<Wall, 128> walls{};
    for (const auto& w : input.at("walls"))
      walls.push({w.at("normal").get<Vec2>(), w.at("offset"), w.value("label", "wall")});
    const auto branches = certified_pair_branches(states, shapes, drives,
      geometry_parameters(input.at("geometry")), braking_parameters(input.at("braking")),
      walls.begin(), walls.size, input.value("include_sat", true), input.value("include_nonrotating", true),
      input.value("activation_distance", 1.0));
    Json result = Json::array();
    for (const auto& branch : branches) {
      Json rows = Json::array();
      for (const auto& row : branch.rows) rows.push_back(encode_hocbf(row));
      result.push_back({{"label", branch.label}, {"rows", rows}});
    }
    return {{"branches", result}};
  }
  if (op == "wall_rows") {
    const auto state = input.at("state").get<State>();
    const auto drive = drive_parameters(input.at("drive"));
    const auto& w = input.at("wall");
    const Wall wall{w.at("normal").get<Vec2>(), w.at("offset"), w.value("label", "wall")};
    const auto shape = rectangle(input.at("shape"));
    const auto geometry = geometry_parameters(input.at("geometry"));
    const auto braking = braking_parameters(input.at("braking"));
    const auto& p = input.at("parallel");
    const ParallelParameters parallel{p.at("angle_activation"), p.at("clearance_activation"), p.at("k_omega")};
    const auto& s = input.at("wall_sampling");
    const WallSamplingParameters sampling{s.at("dt"), s.at("substeps"), s.at("reserve"),
                                          s.at("state_assertions_in_qp")};
    const auto box = input_box(input.at("net_box"));
    const auto geo = wall_geometry(state, wall, shape, geometry);
    const auto result = corner_wall_constraints(state, drive, wall, shape, geometry, braking,
      input.value("margin", 0.0), sampling, &box, input.value("four_vertex_braking", true));
    const auto parallel_rows = parallel_wall_constraints(state, drive, wall, geo, shape, geometry, braking, parallel);
    return {{"geometry", encode_geometry(geo)}, {"wall_rows", encode_rows(result.rows)},
      {"parallel_rows", encode_rows(parallel_rows)}, {"minimum_h", result.minimum_h},
      {"minimum_psi", result.minimum_psi}, {"minimum_drift", result.minimum_drift},
      {"period", encode_period(wall_cycle_rows(state, shape, drive, wall, geometry.wall_clearance, sampling.dt, box,
        input.value("pose_error_bounds", Vec2{0, 0})[1]))}};
  }
  throw std::invalid_argument("Unknown geometry replay operation: " + op);
}
}
