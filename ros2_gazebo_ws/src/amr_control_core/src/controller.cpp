#include "amr_control_core/controller.hpp"
#include "amr_control_core/dmpc.hpp"
#include "amr_control_core/finite_target.hpp"
#include "amr_control_core/reference_stop.hpp"
#include "amr_control_core/native_task_policy.hpp"
#include "amr_control_core/exact_hold.hpp"

#include <chrono>
#include <nlohmann/json.hpp>
#include <tuple>

namespace amr_control_core {
namespace {
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }
template<typename T, std::size_t C> void append(FixedBuffer<T, C>& destination, const FixedBuffer<T, C>& source) {
  for (const auto& item : source) destination.push(item);
}
bool nonempty(const InputBox& box, const RowBuffer& rows) {
  Polygon polygon; feasible_polygon(box, rows, polygon); return polygon.size != 0;
}
double residual_margin(const HOCBFEvaluation& row, std::size_t side, const DriveParameters& drive) {
  return std::abs(row.gains[side][0] / drive.b_v) * drive.residual_v_bound +
    std::abs(row.gains[side][1] / drive.b_omega) * drive.residual_omega_bound;
}
HOCBFEvaluation period_evaluation(const CycleSeparationRow& row) {
  HOCBFEvaluation result{row.h, row.hdot, row.lf2, row.hdot, row.drift, row.gains, 2};
  result.from_cycle = true; result.required_acceleration = row.required_acceleration;
  result.acceleration_error = row.acceleration_error; result.remainder_rate = row.remainder_rate;
  result.dt = row.dt; result.corners = row.corners;
  return result;
}
EvaluationBuffer evaluations(const PairBranch& branch) {
  EvaluationBuffer result; for (const auto& row : branch.rows) result.push(row); return result;
}
RowBuffer without_walls(const RowBuffer& original) {
  RowBuffer result; for (const auto& row : original) if (row.family != "wall") result.push(row); return result;
}
struct StaticChoice {
  FrozenAxisCycleRows certificate{};
  FixedBuffer<PairEndpointRow, 4> endpoint_rows{};
  bool endpoint_required = false, endpoint_admissible = false;
  RowBuffer rows{};
  bool admitted = false;
  std::size_t redundant_rows = 0;
};
struct PairChoice {
  FrozenAxisCycleRows certificate{};
  PairEndpointCertificate endpoint{};
  AllocationBuffer allocations{};
  EvaluationBuffer retained{};
  FixedBuffer<CycleRowProof, 16> row_proofs{};
  bool admitted = false, history_axis = false;
  std::size_t redundant_rows = 0;
};
StaticChoice static_period_rows(const FrozenAxisCycleRows& certificate, const InputBox& box,
                               const RowBuffer& existing, double margin, const std::string& label) {
  StaticChoice choice; choice.certificate = certificate;
  if (!certificate.admissible) return choice;
  Polygon polygon; feasible_polygon(box, existing, polygon);
  for (std::size_t k = 0; k < certificate.rows.size; ++k) {
    const auto& row = certificate.rows[k];
    const auto& normal = row.gains[0]; const double offset = row.drift - margin;
    bool redundant = false;
    if (polygon.size) {
      const double low = polygon_minimum(polygon, normal), high = polygon_support(polygon, normal);
      const double guard = 32 * std::numeric_limits<double>::epsilon() * (1 + std::abs(offset) + std::max(std::abs(low), std::abs(high)));
      redundant = low + offset >= guard;
    }
    if (redundant) { ++choice.redundant_rows; continue; }
    choice.rows.push({normal, offset, label + ":cycle:" + std::to_string(k), "wall"});
  }
  RowBuffer complete = existing; append(complete, choice.rows);
  choice.admitted = choice.rows.size ? nonempty(box, complete) : polygon.size != 0;
  return choice;
}
StaticChoice static_wall_endpoint_rows(const FrozenAxisCycleRows& period,
  const WallEndpointCertificate& endpoint, const InputBox& box,
  const RowBuffer& existing, double margin, const std::string& label) {
  StaticChoice choice; choice.certificate = period; choice.endpoint_required = true;
  choice.endpoint_admissible = endpoint.admissible;
  for (const auto& row : endpoint.rows) choice.endpoint_rows.push(row);
  if (!period.admissible || !endpoint.admissible) return choice;
  auto strengthened = period;
  for (std::size_t k = 0; k < endpoint.rows.size; ++k)
    strengthened.rows[k] = endpoint.rows[k].allocation_row;
  auto allocated = static_period_rows(strengthened, box, existing, margin, label);
  choice.rows = allocated.rows; choice.admitted = allocated.admitted;
  choice.redundant_rows = allocated.redundant_rows;
  return choice;
}
std::int64_t sample_ns(const ControllerConfig& config) {
  return static_cast<std::int64_t>(std::llround(config.stopping.dt * 1e9));
}
Json number(double value) {
  if (std::isfinite(value)) return value;
  if (std::isnan(value)) return nullptr;
  return value > 0.0 ? Json("inf") : Json("-inf");
}
PocketNominalParameters terminal_nominal(const ControllerConfig& config) {
  PocketNominalParameters result;
  result.speed_gain = config.speed_gain; result.omega_gain = config.omega_gain;
  if (config.canonical_config.empty()) return result;
  const auto source = Json::parse(config.canonical_config);
  const auto parameters = source.at("common").value("nominal", Json::object());
  result.heading_gain = parameters.value("heading_gain", result.heading_gain);
  result.goal_position_tolerance = parameters.value("goal_position_tolerance", result.goal_position_tolerance);
  result.goal_heading_tolerance = parameters.value("goal_heading_tolerance", result.goal_heading_tolerance);
  return result;
}
RecoveryParameters declared_recovery(const ControllerConfig& config) {
  RecoveryParameters p;
  if (config.canonical_config.empty()) return p;
  const auto source = Json::parse(config.canonical_config);
  auto values = source.at("scenario").value("terminal_recovery", Json::object());
  const auto method = source.value("method", Json::object());
  const bool current = config.method_name.find("local_static") != std::string::npos;
  p.enabled = method.value("terminal_recovery", values.value("enabled", current));
  p.reverse_mode = values.value("reverse_mode", p.reverse_mode);
  p.interior_drift_share = method.value("terminal_drift_share", values.value("interior_drift_share", current ? false : p.interior_drift_share));
  p.feasible_braking = method.value("terminal_feasible_braking", values.value("feasible_braking", current));
  p.finite_inward_stop_target = method.value("terminal_finite_inward_stop_target", values.value("finite_inward_stop_target", config.finite_soft_target && current));
  p.reference_stop_release = method.value("terminal_reference_stop_release", values.value("reference_stop_release", current && config.method_name.find("_core") != std::string::npos));
  if (config.stopping.speed_tube_v > 0 || config.stopping.speed_tube_w > 0) {
    p.reference_stop_release = false;
    p.finite_inward_stop_target = false;
  }
#define READ_RECOVERY(field) p.field = values.value(#field, p.field)
  READ_RECOVERY(window_s); READ_RECOVERY(position_span_m); READ_RECOVERY(heading_span_rad);
  READ_RECOVERY(terminal_radius_m); READ_RECOVERY(behind_m); READ_RECOVERY(release_m);
  READ_RECOVERY(stop_margin_m); READ_RECOVERY(max_reverse_s); READ_RECOVERY(interior_h_m);
#undef READ_RECOVERY
  p.validate(); return p;
}
}  // namespace

State predict_held_net_state(const State& initial, const Vec2& control, double dt) {
  if (!finite(initial) || !finite(control) || !std::isfinite(dt) || dt < 0.0)
    throw std::invalid_argument("Finite held NET integration inputs required");
  // Ten-point Gauss quadrature evaluates the original compensated held NET
  // model; it supplies an audit prediction, never a replacement plant state.
  constexpr std::array<double, 10> nodes{-0.9739065285171717, -0.8650633666889845,
    -0.6794095682990244, -0.4333953941292472, -0.14887433898163122,
     0.14887433898163122, 0.4333953941292472, 0.6794095682990244,
     0.8650633666889845, 0.9739065285171717};
  constexpr std::array<double, 10> weights{0.06667134430868814, 0.1494513491505806,
    0.21908636251598204, 0.26926671930999635, 0.29552422471475287,
    0.29552422471475287, 0.26926671930999635, 0.21908636251598204,
    0.1494513491505806, 0.06667134430868814};
  State output = initial;
  for (std::size_t k = 0; k < nodes.size(); ++k) {
    const double time = (nodes[k] + 1.0) * dt / 2.0;
    const double yaw = initial[2] + initial[4] * time + 0.5 * control[1] * time * time;
    const double speed = initial[3] + control[0] * time;
    output[0] += weights[k] * speed * std::cos(yaw) * dt / 2.0;
    output[1] += weights[k] * speed * std::sin(yaw) * dt / 2.0;
  }
  output[2] += initial[4] * dt + 0.5 * control[1] * dt * dt;
  output[3] += control[0] * dt; output[4] += control[1] * dt;
  return output;
}

struct Controller::Workspace {
  ControllerConfig config;
  StepResult result{};
  FleetInput input{};
  ResponsibilityAllocator allocator;
  LexicographicQP solver;
  std::unique_ptr<NativeDMPC> dmpc;
  std::unique_ptr<NativeTaskPolicy> task;
  PocketNominalParameters nominal;
  std::unique_ptr<TerminalRecoveryPolicy> terminal;
  std::unique_ptr<FiniteTargetWorkspace> finite_target;
  std::unique_ptr<ReferenceStopWorkspace> reference_stop;
  std::unique_ptr<StepResult> original_stop;
  std::array<bool, kMaxRobots> holds{};
  std::array<FixedBuffer<StaticChoice, kMaxStaticEntities>, kMaxRobots> static_choices{};
  std::array<std::size_t, kMaxRobots> inactive_static_count{};
  std::array<RowBuffer, kMaxRobots> capability{};
  std::array<InputBox, kMaxRobots> boxes{}, net_boxes{};
  FixedBuffer<Wall, 4 * kMaxStaticEntities + kMaxStaticEntities> candidate_walls{};
  FixedBuffer<HistoryEntry, kMaxPairs> history{};
  std::int64_t history_target = -1;
  std::uint64_t history_configuration_version = 0;
  std::string commit_failure;
  bool history_was_committed = false;
  bool diagnostic_model_active = false;
  bool diagnostic_history_retired = false;
  std::int64_t last_diagnostic_source = -1;
  DiagnosticModelAssumption diagnostic_assumption{};
  struct Pending {
    std::int64_t epoch = -1, sequence = -1;
    StepResult result{};
    FleetInput input{};
    bool occupied = false, committed = false;
    bool diagnostic_resolved = false;
  };
  std::array<Pending, 8> pending{};

  explicit Workspace(const ControllerConfig& c) : config(c), solver(c.qp), nominal(terminal_nominal(c)) {
    validate_sampled_wall_contract(c);
    commit_failure.reserve(192);
    diagnostic_assumption.original_actual_commit_failure.reserve(192);
    diagnostic_assumption.reason.reserve(128);
    diagnostic_assumption.retirement_reason.reserve(128);
    if (c.method == Method::ShapeAwareDMPC) dmpc = std::make_unique<NativeDMPC>(c);
    if (!c.canonical_config.empty()) task = std::make_unique<NativeTaskPolicy>(c);
    terminal = std::make_unique<TerminalRecoveryPolicy>(declared_recovery(c), c.count, c.stopping.dt, nominal, c.stopping);
    finite_target = std::make_unique<FiniteTargetWorkspace>();
    reference_stop = std::make_unique<ReferenceStopWorkspace>(c);
    original_stop = std::make_unique<StepResult>();
    // All potentially long row labels are reserved before control starts.
    auto prepare = [](StepResult& output) {
      output.history_status.reserve(64);
      output.task_fault.reserve(192);
      for (auto& robot : output.robots) {
        robot.qualification_reason.reserve(192); robot.planner_status.reserve(192);
        robot.task_guard_reason.reserve(128); robot.task_execution_guard_reason.reserve(128);
        for (auto& row : robot.rows.values) { row.label.reserve(128); row.family.reserve(16); }
      }
      for (auto& pair : output.pairs.values) pair.selected_branch.reserve(64);
    };
    prepare(result); prepare(*original_stop); for (auto& slot : pending) prepare(slot.result);
  }
  void reset_diagnostic_report() noexcept {
    auto& d = diagnostic_assumption;
    d.committed = d.pending_resolved = d.original_candidate_qualified = false;
    d.retired = false;
    d.history_model_assumed = d.history_complete = d.actual_execution_committed = false;
    d.source_epoch_ns = d.target_epoch_ns = d.sequence = -1;
    d.count = d.history_entries = d.expected_history_entries = 0;
    d.issued_raw.fill(Vec2{}); d.model_net.fill(Vec2{});
    d.original_input_boxes.fill(InputBox{}); d.physical_raw_boxes.fill(InputBox{});
    d.original_input_box_contains_raw.fill(false); d.physical_raw_box_contains_raw.fill(false);
    d.original_actual_commit_failure.clear(); d.reason.clear(); d.retirement_reason.clear();
  }
  const Vec2* cached_axis(std::size_t first, std::size_t second) const {
    if (history_target != input.epoch_ns || history_configuration_version != config.configuration_version) return nullptr;
    for (const auto& entry : history) if (entry.first == first && entry.second == second) return &entry.axis;
    return nullptr;
  }
  GroupOptions group_options(std::size_t first, std::size_t second, const RowBuffer& prefix_i,
                             const RowBuffer& prefix_j, const std::string& label, bool include_residual) {
    GroupOptions options;
    options.priority = input.pair_priorities_provided ? input.pair_priorities[first][second] : input.priority;
    options.fixed_k2 = config.braking.k2; options.dt = config.stopping.dt;
    options.bounds_i = options.bounds_j = config.robustness; options.project = config.capability_projection;
    options.input_gains_i = config.drives[first].gains(); options.input_gains_j = config.drives[second].gains();
    if (include_residual) {
      options.residual_i = config.drives[first].residual_bounds(); options.residual_j = config.drives[second].residual_bounds();
    }
    if (!config.static_capability_domain) {
      capability[first] = without_walls(prefix_i); capability[second] = without_walls(prefix_j);
      options.capability_i = &capability[first]; options.capability_j = &capability[second];
    }
    options.label = label;
    return options;
  }
  GroupResult allocate_group(const EvaluationBuffer& e, const InputBox& bi, const InputBox& bj,
      const RowBuffer& pi, const RowBuffer& pj, const GroupOptions& options) {
    const auto started = Clock::now();
    auto value = allocator.allocate_row_group(e, bi, bj, pi, pj, options);
    result.timing.responsibility_s += seconds(started); return value;
  }
  WitnessResult allocate_witness(const EvaluationBuffer& e, const InputBox& bi, const InputBox& bj,
      const RowBuffer& pi, const RowBuffer& pj, const GroupOptions& options) {
    const auto started = Clock::now();
    auto value = allocator.allocate_witness_row_group(e, bi, bj, pi, pj, options);
    result.timing.responsibility_s += seconds(started); return value;
  }
  QPResult solve_local(std::size_t i, const RowBuffer& rows) {
    const auto& state = input.states[i]; const auto& drive = config.drives[i];
    const Vec2 net_nominal{config.speed_gain * (input.references[i][0] - state[3]),
                          config.omega_gain * (input.references[i][1] - state[4])};
    const auto nominal_raw = input.nominal_provided ? input.nominal_controls[i] : raw_control(state, net_nominal, drive);
    const Vec2 error{state[3] - input.references[i][0], state[4] - input.references[i][1]};
    const CLFConstraint clf{{error[0] * drive.b_v, error[1] * drive.b_omega},
                           dot(error, damping(state, drive)) + 0.5 * dot(error, error)};
    const auto started = Clock::now();
    auto solution = solver.solve(nominal_raw, boxes[i], rows,
      input.references_provided ? &clf : nullptr, &result.robots[i].brake_raw);
    result.timing.qp_s += seconds(started); return solution;
  }
  std::array<double, 3> qualification_tolerances() const {
    const double dt = config.stopping.dt, residual = 2e-12 / (dt * dt), gap = 1e-12;
    const double slope = config.braking.k1 > 0 ? config.braking.k1 : std::sqrt(2 * config.braking.eta * config.braking.a_eff) /
      (2 * std::sqrt(config.braking.epsilon_h));
    return {residual, gap, dt * residual + gap * slope};
  }
  bool certified_local_solution(std::size_t i, const QPResult& solution) const {
    const auto& robot = result.robots[i];
    const auto tol = qualification_tolerances();
    if (solution.tier != 1 || solution.maximum_slack != 0.0 ||
        !boxes[i].contains(solution.control, 2e-10) || solution.minimum_residual < -tol[0] ||
        !robot.static_support_nonempty || !robot.coverage_complete) return false;
    if (!config.sampled_separation) return true;
    const Gain controls{solution.control, {0.0, 0.0}};
    const double margin = config.robustness.margin(boxes[i], config.stopping.dt, config.braking.k2, 1.0);
    for (const auto& choice : static_choices[i]) {
      if (!choice.admitted || !choice.certificate.admissible ||
          choice.certificate.minimum_cycle_lower_bound(controls) < -tol[1]) return false;
      for (const auto& row : choice.certificate.rows) if (row.residual(controls) - margin < -tol[0]) return false;
      if (choice.endpoint_required) {
        if (!choice.endpoint_admissible || choice.endpoint_rows.size != 4) return false;
        for (const auto& row : choice.endpoint_rows) {
          const auto lower = row.endpoint_lower(controls, config.braking);
          if (lower[0] < -tol[1] || lower[2] < -tol[2] || row.allocation_row.residual(controls) - margin < -tol[0]) return false;
        }
      }
    }
    return true;
  }
  bool certified_pair_solution(PairResult& pair, const Gain& controls) const {
    const auto tol = qualification_tolerances();
    const auto lower = pair.endpoint.minimum_endpoint_lower(controls, config.braking);
    pair.endpoint_h = lower[0]; pair.endpoint_d = lower[1]; pair.endpoint_psi = lower[2];
    pair.minimum_residual = std::numeric_limits<double>::infinity();
    const double margin = config.robustness.margin(boxes[pair.first], config.stopping.dt, config.braking.k2) +
      config.robustness.margin(boxes[pair.second], config.stopping.dt, config.braking.k2);
    for (const auto& row : pair.endpoint.rows) pair.minimum_residual = std::min(pair.minimum_residual, row.allocation_row.residual(controls) - margin);
    return pair.admitted && pair.period.admissible && pair.endpoint.admissible && pair.endpoint.rows.size == 16 &&
      pair.period.minimum_cycle_lower_bound(controls) >= -tol[1] && pair.minimum_residual >= -tol[0] &&
      pair.endpoint_h >= -tol[1] && pair.endpoint_psi >= -tol[2];
  }
  bool inactive_static(std::size_t i, const StaticRectangle& obstacle) {
    if (!std::isfinite(config.static_distance_range)) return false;
    const auto& state = input.states[i]; const auto& drive = config.drives[i];
    const auto& shape = config.shapes[i]; const auto& box = net_boxes[i]; const double dt = config.stopping.dt;
    const Vec2 residual{drive.residual_v_bound + 2e-10, drive.residual_omega_bound + 2e-10};
    const double amplitude = std::max(std::abs(box.lower[0]), std::abs(box.upper[0])) + residual[0];
    const double travel = std::abs(state[3]) * dt + 0.5 * amplitude * dt * dt;
    const double speed = std::max({std::abs(state[3]), std::abs(state[3] + box.lower[0] * dt),
                                  std::abs(state[3] + box.upper[0] * dt)}) + residual[0] * dt;
    const double omega = std::max({std::abs(state[4]), std::abs(state[4] + box.lower[1] * dt),
                                  std::abs(state[4] + box.upper[1] * dt)}) + residual[1] * dt;
    const double corner_speed = speed + shape.radius() * omega;
    const double scale = std::sqrt(2 * config.braking.eta * config.braking.a_eff), ratio = corner_speed / scale;
    const double braking_gap = ratio * ratio + 2 * ratio * std::sqrt(config.braking.epsilon_h);
    const double range = std::max(config.static_distance_range, shape.radius() + config.geometry.wall_clearance + travel + braking_gap);
    const double distance = std::hypot(obstacle.state[0] - state[0], obstacle.state[1] - state[1]);
    const double guard = 64 * std::numeric_limits<double>::epsilon() *
      (1 + std::abs(state[0]) + std::abs(state[1]) + std::abs(obstacle.state[0]) + std::abs(obstacle.state[1]) +
       distance + range + obstacle.shape.radius());
    if (!(distance > range + obstacle.shape.radius() + guard)) return false;
    const double gap = distance - obstacle.shape.radius() - shape.radius() - config.geometry.wall_clearance - guard;
    const double cycle = gap - travel;
    const double psi = alpha_brk(cycle, config.braking) - corner_speed;
    return std::isfinite(cycle) && std::isfinite(psi) && cycle > 0.0 && psi > 0.0;
  }
  void wall_basis(std::size_t first, std::size_t second) {
    candidate_walls.clear();
    for (const auto& wall : config.walls) candidate_walls.push(wall);
    for (std::size_t i : {first, second}) for (const auto& face : config.finite_faces) {
      const auto& state = input.states[i];
      const Vec2 delta{state[0] - face.origin[0], state[1] - face.origin[1]};
      if (std::abs(dot(delta, face.basis[face.along]) - face.centre) <= face.half &&
          face.side * dot(delta, face.basis[face.across]) >= face.side * face.face)
        candidate_walls.push(face.wall);
    }
  }
  StaticChoice static_rectangle_period(std::size_t i, const StaticRectangle& obstacle,
                                       const RowBuffer& prefix, double margin) {
    const std::array<State, 2> states{input.states[i], obstacle.state};
    const std::array<Rectangle, 2> shapes{config.shapes[i], obstacle.shape};
    const std::array<DriveParameters, 2> drives{config.drives[i], config.drives[i]};
    StaticChoice best; bool present = false;
    for (const auto& axis : cycle_axes(states, shapes)) {
      const auto certificate = frozen_axis_cycle_rows(states, shapes, drives, axis,
        config.geometry.wall_clearance - config.wall_sampling.reserve, config.stopping.dt, {net_boxes[i], {}}, true);
      auto choice = static_period_rows(certificate, boxes[i], prefix, margin, obstacle.label);
      if (choice.admitted) return choice;
      if (!present || std::tie(certificate.admissible, certificate.minimum_h) >
                      std::tie(best.certificate.admissible, best.certificate.minimum_h)) { best = choice; present = true; }
    }
    return best;
  }
  InputBox source_net_box(std::size_t i) {
    auto& robot = result.robots[i];
    const Vec2 previous{input.previous_applied_acceleration[i], input.previous_applied_alpha[i]};
    const Vec2 change{config.linear_slew_limit_mps2, config.angular_slew_limit_radps2};
    const auto mode = input.modes[i];
    robot.slew_capture_active = config.slew_aware_capture &&
      (mode == MotionMode::YIELD_BRAKE || mode == MotionMode::YIELD_REV_STOP || mode == MotionMode::YIELD_HOLD);
    InputBox box;
    robot.capture_floor_radius = robot.capture_source_radius = robot.capture_target_radius = {};
    if (robot.slew_capture_active) {
      const auto capture = slew_capture_input_box(input.states[i], mode, config.drives[i], config.stopping, previous, change);
      box = capture.box; robot.capture_floor_radius = capture.floor_radius;
      robot.capture_source_radius = capture.source_radius; robot.capture_target_radius = capture.target_radius;
    } else box = slew_viable_input_box(input.states[i], mode, config.drives[i], config.stopping, previous, change);
    robot.linear_slew_active = config.linear_slew_limit_mps2 > 0;
    robot.linear_slew_limit_mps2 = config.linear_slew_limit_mps2;
    robot.linear_slew_anchor = robot.linear_slew_active ? input.previous_applied_acceleration[i] : 0.0;
    robot.angular_slew_active = config.angular_slew_limit_radps2 > 0;
    robot.angular_slew_limit_radps2 = config.angular_slew_limit_radps2;
    robot.angular_slew_anchor = robot.angular_slew_active ? input.previous_applied_alpha[i] : 0.0;
    return box;
  }

  void build_static(std::size_t i) {
    auto& robot = result.robots[i]; const auto& state = input.states[i];
    const auto& drive = config.drives[i]; const auto& shape = config.shapes[i];
    robot.rows.clear(); robot.wall_h = robot.wall_psi = robot.wall_drift = std::numeric_limits<double>::infinity();
    robot.wall_cycle_lower_bound = robot.wall_start_budget = std::numeric_limits<double>::infinity();
    robot.parallel_count = 0; static_choices[i].clear(); inactive_static_count[i] = 0;
    robot.wall_endpoint_required = config.sampled_wall_braking;
    robot.wall_endpoint_certified = false;
    robot.wall_endpoint_h = robot.wall_endpoint_d = robot.wall_endpoint_psi = std::numeric_limits<double>::infinity();
    robot.net_box = net_boxes[i] = source_net_box(i);
    robot.input_box = boxes[i] = actuator_box_for_net(state, net_boxes[i], drive);
    robot.brake_raw = raw_control(state, net_boxes[i].clip({-state[3] / config.stopping.dt, -state[4] / config.stopping.dt}), drive);
    const double margin = config.robustness.margin(boxes[i], config.stopping.dt, config.braking.k2, 1.0);
    std::size_t wall_number = 0;
    for (const auto& wall : config.walls) {
      if (config.corner_wall_cbf) {
        const auto geometry_started = Clock::now();
        auto group = corner_wall_constraints(state, drive, wall, shape, config.geometry, config.braking,
          margin, config.wall_sampling, &net_boxes[i], config.four_vertex_wall_braking);
        result.timing.geometry_s += seconds(geometry_started);
        const auto wall_rows = wall_corner_row_range(group, config.sampled_separation, config.sampled_wall_braking);
        for (std::size_t k = wall_rows.first; k < wall_rows.second; ++k) {
          auto row = group.rows[k]; row.label = "wall:c" + std::to_string(wall_number++); robot.rows.push(row);
        }
        if (config.sampled_wall_braking && (group.minimum_h < 0 || group.minimum_psi < 0)) {
          const double dt = config.stopping.dt;
          robot.rows.push({{0, 0}, std::min(group.minimum_h / (dt * dt), group.minimum_psi / dt),
            wall.label + ":initial_braking", "wall"});
        }
        robot.wall_h = std::min(robot.wall_h, group.minimum_h); robot.wall_psi = std::min(robot.wall_psi, group.minimum_psi);
        robot.wall_drift = std::min(robot.wall_drift, group.minimum_drift);
        const auto interval = wall_interval_bounds(state, drive, wall, shape, config.geometry, config.wall_sampling, &net_boxes[i]);
        robot.wall_cycle_lower_bound = std::min(robot.wall_cycle_lower_bound, *std::min_element(interval.lower.begin(), interval.lower.end()));
      } else {
        const auto geometry_started = Clock::now();
        const auto geometry = wall_geometry(state, wall, shape, config.geometry);
        const auto evaluation = braking_hocbf(geometry, state, drive, config.braking);
        result.timing.geometry_s += seconds(geometry_started);
        robot.rows.push({evaluation.gains[0], evaluation.drift - margin, wall.label, "wall"});
        robot.wall_h = std::min(robot.wall_h, evaluation.h); robot.wall_psi = std::min(robot.wall_psi, evaluation.psi1);
        robot.wall_drift = std::min(robot.wall_drift, evaluation.drift);
        if (config.enforce_parallel) for (const auto& row : parallel_wall_constraints(state, drive, wall, geometry,
            shape, config.geometry, config.braking, config.parallel)) { robot.rows.push(row); ++robot.parallel_count; }
      }
    }
    if (config.corner_wall_cbf) robot.wall_start_budget =
      2 * (config.wall_sampling.reserve + robot.wall_cycle_lower_bound) / config.wall_sampling.dt_sub() -
      std::abs(state[3]) - shape.radius() * std::abs(state[4]);
    if (config.sampled_separation) for (const auto& wall : config.walls) {
      const auto certificate = wall_cycle_rows(state, shape, drive, wall,
        config.geometry.wall_clearance - config.wall_sampling.reserve, config.stopping.dt, net_boxes[i], config.source_yaw_error_rad);
      const auto choice = config.sampled_wall_braking ? static_wall_endpoint_rows(certificate,
        wall_endpoint_certificate(certificate, state, shape, drive, net_boxes[i], config.wall_sampling.reserve, config.braking,
          {config.source_position_error_m, config.source_yaw_error_rad}),
        boxes[i], robot.rows, margin, wall.label) :
        static_period_rows(certificate, boxes[i], robot.rows, margin, wall.label);
      static_choices[i].push(choice); append(robot.rows, choice.rows);
    }
    for (const auto& obstacle : config.obstacles) {
      if (config.sampled_separation && inactive_static(i, obstacle)) { ++inactive_static_count[i]; continue; }
      auto obstacle_geometry = config.geometry; obstacle_geometry.pair_clearance = config.geometry.wall_clearance;
      const std::array<State, 2> states{state, obstacle.state};
      const std::array<Rectangle, 2> shapes{shape, obstacle.shape};
      const std::array<DriveParameters, 2> drives{drive, drive};
      wall_basis(i, i);
      const auto geometry_started = Clock::now();
      const auto branches = certified_pair_branches(states, shapes, drives, obstacle_geometry, config.braking,
        candidate_walls.values.data(), candidate_walls.size, true, config.nonrotating_braking_candidates,
        config.branch_activation_distance);
      result.timing.geometry_s += seconds(geometry_started);
      bool have_best = false, admitted_best = false;
      PairBranch best_branch; RowBuffer best_rows; StaticChoice best_choice;
      std::tuple<bool, bool, double, double> best_score;
      if (config.keep_separation_branch) for (const auto& branch : branches) {
        RowBuffer branch_rows;
        double minimum_drift = std::numeric_limits<double>::infinity(), minimum_psi = minimum_drift;
        for (std::size_t k = 0; k < branch.rows.size; ++k) {
          const auto& row = branch.rows[k];
          branch_rows.push({row.gains[0], row.drift - margin - residual_margin(row, 0, drive),
                            obstacle.label + ":" + branch.label + ":" + std::to_string(k), "wall"});
          minimum_drift = std::min(minimum_drift, row.drift); minimum_psi = std::min(minimum_psi, row.psi1);
        }
        RowBuffer prefix = robot.rows; append(prefix, branch_rows);
        bool admitted = nonempty(boxes[i], prefix); StaticChoice choice;
        if (config.sampled_separation) {
          choice = static_rectangle_period(i, obstacle, prefix, margin); append(branch_rows, choice.rows);
          admitted = admitted && choice.admitted;
        }
        const auto score = std::make_tuple(admitted, config.prefer_sat && branch.label == "sat", minimum_drift, minimum_psi);
        if (!have_best || score > best_score) {
          best_score = score; best_branch = branch; best_rows = branch_rows; best_choice = choice;
          have_best = true; admitted_best = admitted;
        }
        if (admitted && config.prefer_sat && branch.label == "sat") break;
      }
      if (config.static_frozen_axis_recovery && !admitted_best && config.nonrotating_braking_candidates) {
        std::size_t axis_number = 0;
        for (const auto& axis : cycle_axes(states, shapes)) {
          const auto branch = frozen_static_vertex_branch(state, shape, drive, obstacle.state, obstacle.shape,
            axis, config.geometry.wall_clearance, config.braking, "frozen_axis:" + std::to_string(axis_number++));
          bool state_admitted = true; RowBuffer branch_rows;
          for (std::size_t k = 0; k < branch.rows.size; ++k) {
            const auto& row = branch.rows[k]; state_admitted = state_admitted && row.h >= 0.0 && row.psi1 >= 0.0;
            branch_rows.push({row.gains[0], row.drift - margin - residual_margin(row, 0, drive),
              obstacle.label + ":" + branch.label + ":corner:" + std::to_string(k), "wall"});
          }
          if (!state_admitted) continue;
          RowBuffer prefix = robot.rows; append(prefix, branch_rows);
          if (!nonempty(boxes[i], prefix)) continue;
          const auto certificate = frozen_axis_cycle_rows(states, shapes, drives, axis,
            config.geometry.wall_clearance - config.wall_sampling.reserve, config.stopping.dt, {net_boxes[i], {}}, true);
          const auto choice = static_period_rows(certificate, boxes[i], prefix, margin, obstacle.label);
          if (!choice.admitted) continue;
          append(branch_rows, choice.rows); best_branch = branch; best_rows = branch_rows; best_choice = choice;
          have_best = admitted_best = true; break;
        }
      }
      if (have_best) {
        append(robot.rows, best_rows);
        if (config.sampled_separation) static_choices[i].push(best_choice);
        robot.wall_h = std::min(robot.wall_h, best_branch.representative().h);
        for (const auto& row : best_branch.rows) {
          robot.wall_psi = std::min(robot.wall_psi, row.psi1); robot.wall_drift = std::min(robot.wall_drift, row.drift);
        }
      } else {
        const auto evaluation = braking_hocbf(pair_geometry(state, obstacle.state, shape, obstacle.shape, obstacle_geometry, true), state, drive, config.braking);
        robot.rows.push({evaluation.gains[0], evaluation.drift - margin, obstacle.label, "wall"});
        if (config.sampled_separation) {
          const auto choice = static_rectangle_period(i, obstacle, robot.rows, margin); static_choices[i].push(choice); append(robot.rows, choice.rows);
        }
        robot.wall_h = std::min(robot.wall_h, evaluation.h); robot.wall_psi = std::min(robot.wall_psi, evaluation.psi1);
        robot.wall_drift = std::min(robot.wall_drift, evaluation.drift);
      }
    }
    robot.static_support_nonempty = nonempty(boxes[i], robot.rows);
    if (config.static_capability_domain) robot.parallel_count = robot.rows.size;
    robot.coverage_complete = !config.sampled_separation ||
      static_choices[i].size + inactive_static_count[i] == config.walls.size + config.obstacles.size;
  }

  PairChoice pair_period(std::size_t i, std::size_t j, const RowBuffer& prefix_i, const RowBuffer& prefix_j,
                        const Vec2* specific_axis = nullptr, bool specific_history = false) {
    const std::array<State, 2> states{input.states[i], input.states[j]};
    const std::array<Rectangle, 2> shapes{config.shapes[i], config.shapes[j]};
    const std::array<DriveParameters, 2> drives{config.drives[i], config.drives[j]};
    FixedBuffer<Vec2, 6> axes; std::array<bool, 6> history_axes{};
    if (specific_axis) { axes.push(*specific_axis); history_axes[0] = specific_history; }
    else {
      for (const auto& axis : cycle_axes(states, shapes)) axes.push(axis);
      if (const auto* cached = cached_axis(i, j)) {
        const Vec2 delta{states[1][0] - states[0][0], states[1][1] - states[0][1]};
        if (dot(*cached, delta) > 0.0) { history_axes[axes.size] = true; axes.push(*cached); }
      }
    }
    Polygon pi, pj; feasible_polygon(boxes[i], prefix_i, pi); feasible_polygon(boxes[j], prefix_j, pj);
    const double total_margin = config.robustness.margin(boxes[i], config.stopping.dt, config.braking.k2) +
      config.robustness.margin(boxes[j], config.stopping.dt, config.braking.k2);
    PairChoice best; bool have_best = false;
    for (std::size_t axis_number = 0; axis_number < axes.size; ++axis_number) {
      PairChoice choice; choice.history_axis = history_axes[axis_number];
      choice.certificate = frozen_axis_cycle_rows(states, shapes, drives, axes[axis_number],
        config.geometry.pair_clearance - config.pair_sampling_reserve, config.stopping.dt, {net_boxes[i], net_boxes[j]});
      if (config.pair_braking_continuation) choice.endpoint = pair_endpoint_certificate(choice.certificate, states, shapes,
        drives, {net_boxes[i], net_boxes[j]}, config.pair_sampling_reserve, config.braking,
        {config.source_position_error_m, config.source_yaw_error_rad});
      if (choice.certificate.admissible && (!config.pair_braking_continuation || choice.endpoint.admissible)) {
        const std::size_t count = config.pair_braking_continuation ? choice.endpoint.rows.size : choice.certificate.rows.size;
        for (std::size_t k = 0; k < count; ++k) {
          const auto& row = config.pair_braking_continuation ? choice.endpoint.rows[k].allocation_row : choice.certificate.rows[k];
          const double offset = row.drift - total_margin;
          bool redundant = false;
          CycleRowProof proof;
          proof.row_index = k; proof.corners = row.corners; proof.offset = offset;
          if (pi.size && pj.size) {
            const double li = polygon_minimum(pi, row.gains[0]), lj = polygon_minimum(pj, row.gains[1]);
            const double hi = polygon_support(pi, row.gains[0]), hj = polygon_support(pj, row.gains[1]);
            const double guard = 32 * std::numeric_limits<double>::epsilon() * (1 + std::abs(offset) +
              std::max(std::abs(li), std::abs(hi)) + std::max(std::abs(lj), std::abs(hj)));
            redundant = offset + li + lj >= guard;
            proof.support_available = true;
            proof.minimum_support = {li, lj}; proof.maximum_support = {hi, hj}; proof.guard = guard;
          }
          proof.redundant = redundant; choice.row_proofs.push(proof);
          if (redundant) { ++choice.redundant_rows; continue; }
          choice.retained.push(period_evaluation(row));
        }
        if (choice.retained.size) {
          auto options = group_options(i, j, prefix_i, prefix_j, "pair:" + std::to_string(i) + ":" + std::to_string(j) + ":cycle", false);
          const auto allocated = allocate_group(choice.retained, boxes[i], boxes[j], prefix_i, prefix_j, options);
          choice.allocations = allocated.allocations; choice.admitted = allocated.admitted;
        } else choice.admitted = pi.size != 0 && pj.size != 0;
      }
      if (choice.admitted) return choice;
      if (!have_best || std::tie(choice.certificate.admissible, choice.certificate.minimum_h) >
                       std::tie(best.certificate.admissible, best.certificate.minimum_h)) { best = choice; have_best = true; }
    }
    return best;
  }
  void adopt_pair(PairResult& target, const PairBranch& branch, const AllocationBuffer& ordinary, const PairChoice& choice) {
    target.representative = branch.representative(); target.selected_branch = branch.label;
    target.allocations = ordinary; append(target.allocations, choice.allocations);
    target.evaluations = evaluations(branch); append(target.evaluations, choice.retained);
    target.period = choice.certificate; target.endpoint = choice.endpoint;
    target.admitted = choice.admitted; target.history_axis = choice.history_axis;
    target.ordinary_count = ordinary.size; target.row_proofs = choice.row_proofs;
    target.period_prefix_counts = {target.original_prefix_counts[0] + ordinary.size,
                                   target.original_prefix_counts[1] + ordinary.size};
    target.complete_group = false; target.shared_witness_available = false;
    target.witness_status = WitnessResult::Status::NotAttempted;
    target.allocation_order.clear();
    for (std::size_t k = 0; k < target.allocations.size; ++k) target.allocation_order.push(k);
  }
  bool recover_pair(std::size_t i, std::size_t j, PairResult& target) {
    if (!config.pair_frozen_axis_recovery || !config.nonrotating_braking_candidates) return false;
    const auto& prefix_i = result.robots[i].rows; const auto& prefix_j = result.robots[j].rows;
    const std::array<State, 2> states{input.states[i], input.states[j]};
    const std::array<Rectangle, 2> shapes{config.shapes[i], config.shapes[j]};
    const std::array<DriveParameters, 2> drives{config.drives[i], config.drives[j]};
    FixedBuffer<Vec2, 6> axes; std::array<bool, 6> history_axes{};
    for (const auto& axis : cycle_axes(states, shapes)) axes.push(axis);
    if (const auto* cached = cached_axis(i, j)) {
      if (dot(*cached, Vec2{states[1][0] - states[0][0], states[1][1] - states[0][1]}) > 0.0) {
        history_axes[axes.size] = true; axes.push(*cached);
      }
    }
    FixedBuffer<PairBranch, 6> qualified; FixedBuffer<Vec2, 6> qualified_axes; std::array<bool, 6> qualified_history{};
    for (std::size_t k = 0; k < axes.size; ++k) {
      PairBranch branch; branch.label = history_axes[k] ? "frozen_history" : "frozen_axis:" + std::to_string(k);
      bool admitted = true;
      for (const auto& row : frozen_pair_vertex_branch(states, shapes, drives, axes[k], config.geometry.pair_clearance, config.braking)) {
        branch.rows.push(row); admitted = admitted && row.h >= 0.0 && row.psi1 >= 0.0;
      }
      if (!admitted) continue;
      qualified_history[qualified.size] = history_axes[k]; qualified.push(branch); qualified_axes.push(axes[k]);
      const auto options = group_options(i, j, prefix_i, prefix_j, "pair:" + std::to_string(i) + ":" + std::to_string(j) + ":" + branch.label, true);
      const auto group = allocate_group(evaluations(branch), boxes[i], boxes[j], prefix_i, prefix_j, options);
      if (!group.admitted) continue;
      RowBuffer after_i = prefix_i, after_j = prefix_j;
      for (const auto& allocation : group.allocations) { after_i.push(allocation.row_i); after_j.push(allocation.row_j); }
      const auto choice = pair_period(i, j, after_i, after_j, &axes[k], history_axes[k]);
      if (choice.admitted) { adopt_pair(target, branch, group.allocations, choice); return true; }
    }
    if (!config.pair_braking_continuation || !config.capability_projection) return false;
    for (int witness_pass = 0; witness_pass < 2; ++witness_pass) for (std::size_t q = 0; q < qualified.size; ++q) {
      const auto& branch = qualified[q];
      PairChoice choice; choice.history_axis = qualified_history[q];
      choice.certificate = frozen_axis_cycle_rows(states, shapes, drives, qualified_axes[q], config.geometry.pair_clearance -
        config.pair_sampling_reserve, config.stopping.dt, {net_boxes[i], net_boxes[j]});
      choice.endpoint = pair_endpoint_certificate(choice.certificate, states, shapes, drives, {net_boxes[i], net_boxes[j]},
        config.pair_sampling_reserve, config.braking, {config.source_position_error_m, config.source_yaw_error_rad});
      if (!choice.certificate.admissible || !choice.endpoint.admissible) continue;
      auto mixed = evaluations(branch); std::array<Vec2, kMaxGroupRows> extras{};
      for (std::size_t k = 0; k < branch.rows.size; ++k) extras[k] = {
        residual_margin(branch.rows[k], 0, drives[0]), residual_margin(branch.rows[k], 1, drives[1])};
      for (const auto& endpoint_row : choice.endpoint.rows) {
        const auto e = period_evaluation(endpoint_row.allocation_row); mixed.push(e); choice.retained.push(e);
      }
      auto options = group_options(i, j, prefix_i, prefix_j, "pair:" + std::to_string(i) + ":" + std::to_string(j) + ":complete_order", false);
      options.extra_margins = &extras;
      GroupResult group;
      bool accepted = false;
      std::array<std::size_t, kMaxGroupRows> accepted_order{};
      WitnessResult accepted_witness;
      for (std::size_t k = 0; k < mixed.size; ++k) accepted_order[k] = k;
      if (witness_pass == 0) {
        std::array<std::size_t, kMaxGroupRows> order{}, blockers{}; std::array<bool, kMaxGroupRows> seen{};
        std::size_t block_count = 0; for (std::size_t k = 0; k < mixed.size; ++k) order[k] = k;
        while (target.order_attempts <= qualified.size * (mixed.size + 1)) {
          options.row_order = &order; group = allocate_group(mixed, boxes[i], boxes[j], prefix_i, prefix_j, options);
          ++target.order_attempts;
          if (group.admitted) { accepted = true; accepted_order = order; break; }
          if (!nonempty(boxes[i], prefix_i) || !nonempty(boxes[j], prefix_j)) break;
          std::size_t blocker = mixed.size;
          for (std::size_t k = 0; k < mixed.size; ++k) if (!group.allocations[order[k]].interval.feasible()) { blocker = order[k]; break; }
          if (blocker == mixed.size || group.allocations[blocker].parallel_box_fallback_i ||
              group.allocations[blocker].parallel_box_fallback_j || seen[blocker]) break;
          blockers[block_count++] = blocker; seen[blocker] = true;
          std::size_t at = 0; for (std::size_t k = 0; k < block_count; ++k) order[at++] = blockers[k];
          for (std::size_t k = 0; k < mixed.size; ++k) if (!seen[k]) order[at++] = k;
        }
      } else {
        ++target.witness_attempts;
        const auto witness = allocate_witness(mixed, boxes[i], boxes[j], prefix_i, prefix_j, options);
        group = witness.group; accepted = witness.admitted;
        if (accepted) accepted_witness = witness;
      }
      if (!accepted) continue;
      target.representative = branch.representative(); target.selected_branch = branch.label;
      target.allocations = group.allocations; target.evaluations = mixed;
      target.period = choice.certificate; target.endpoint = choice.endpoint;
      target.admitted = true; target.history_axis = choice.history_axis;
      target.ordinary_count = branch.rows.size;
      target.period_prefix_counts = target.original_prefix_counts;
      target.complete_group = true;
      target.row_proofs.clear(); target.allocation_order.clear();
      for (std::size_t k = 0; k < mixed.size; ++k) target.allocation_order.push(accepted_order[k]);
      for (std::size_t k = 0; k < choice.endpoint.rows.size; ++k) {
        CycleRowProof proof; proof.row_index = k; proof.corners = choice.endpoint.rows[k].allocation_row.corners;
        target.row_proofs.push(proof);
      }
      target.shared_witness_available = witness_pass == 1;
      target.witness_status = accepted_witness.status;
      target.shared_raw_witness = accepted_witness.raw_control;
      target.witness_minimum_residual = accepted_witness.minimum_residual;
      target.witness_affine_rows = accepted_witness.affine_rows;
      target.witness_zero_drift_rows = accepted_witness.zero_drift_rows;
      return true;
    }
    return false;
  }
  bool try_straight_lane_pair(std::size_t i, std::size_t j, PairResult& target,
                             const RowBuffer& prefix_i, const RowBuffer& prefix_j) {
    Vec2 axis;
    if (!config.preserve_straight_lane_separation || !config.nonrotating_braking_candidates ||
        !input.native_task_guidance || !task || !task->straight_lane_axis(i, j, axis)) return false;
    const std::array<State, 2> states{input.states[i], input.states[j]};
    const std::array<Rectangle, 2> shapes{config.shapes[i], config.shapes[j]};
    const std::array<DriveParameters, 2> drives{config.drives[i], config.drives[j]};
    const auto geometry_started = Clock::now();
    const auto evaluation = fixed_direction_smooth_evaluation(states, shapes, drives,
      config.geometry, config.braking, axis);
    result.timing.geometry_s += seconds(geometry_started);
    if (evaluation.h < 0 || evaluation.psi1 < 0) return false;
    PairBranch branch; branch.label = "route_transverse"; branch.rows.push(evaluation);
    const auto options = group_options(i, j, prefix_i, prefix_j,
      "pair:" + std::to_string(i) + ":" + std::to_string(j) + ":route_transverse", true);
    const auto group = allocate_group(evaluations(branch), boxes[i], boxes[j], prefix_i, prefix_j, options);
    if (!group.admitted) return false;
    RowBuffer after_i = prefix_i, after_j = prefix_j;
    for (const auto& allocation : group.allocations) { after_i.push(allocation.row_i); after_j.push(allocation.row_j); }
    const auto choice = pair_period(i, j, after_i, after_j, &axis);
    if (!choice.admitted) return false;
    adopt_pair(target, branch, group.allocations, choice);
    return true;
  }

  void build_pair(std::size_t i, std::size_t j) {
    PairResult target; target.first = i; target.second = j;
    auto& prefix_i = result.robots[i].rows; auto& prefix_j = result.robots[j].rows;
    target.original_prefix_counts = {prefix_i.size, prefix_j.size};
    const std::array<State, 2> states{input.states[i], input.states[j]};
    const std::array<Rectangle, 2> shapes{config.shapes[i], config.shapes[j]};
    const std::array<DriveParameters, 2> drives{config.drives[i], config.drives[j]};
    const double distance = std::hypot(states[1][0] - states[0][0], states[1][1] - states[0][1]);
    if (try_straight_lane_pair(i, j, target, prefix_i, prefix_j)) {
      // Keep the admitted transverse route certificate through longitudinal crossing.
    } else if (distance > config.neighbor_radius) {
      const double gap = distance - shapes[0].radius() - shapes[1].radius() - config.geometry.pair_clearance;
      target.representative = {gap, 0, 0, alpha_brk(gap, config.braking), config.braking.k2 * alpha_brk(gap, config.braking), {}, 2};
      target.selected_branch = "outside_radius";
      const auto choice = pair_period(i, j, prefix_i, prefix_j);
      target.period = choice.certificate; target.endpoint = choice.endpoint; target.allocations = choice.allocations;
      target.evaluations = choice.retained; target.admitted = choice.admitted; target.history_axis = choice.history_axis;
      target.period_prefix_counts = target.original_prefix_counts; target.row_proofs = choice.row_proofs;
      for (std::size_t k = 0; k < target.allocations.size; ++k) target.allocation_order.push(k);
    } else {
      wall_basis(i, j);
      const auto geometry_started = Clock::now();
      const auto branches = certified_pair_branches(states, shapes, drives, config.geometry, config.braking,
        candidate_walls.values.data(), candidate_walls.size, true, config.nonrotating_braking_candidates, config.branch_activation_distance);
      result.timing.geometry_s += seconds(geometry_started);
      bool have_best = false; std::tuple<bool, double, double, double, double> best_score;
      for (const auto& branch : branches) {
        auto options = group_options(i, j, prefix_i, prefix_j, "pair:" + std::to_string(i) + ":" + std::to_string(j), true);
        options.exact_hold_provided = config.exact_hold_responsibility && input.deterministic_f1_plant_offline;
        options.exact_hold = {holds[i], holds[j]};
        const auto group = allocate_group(evaluations(branch), boxes[i], boxes[j], prefix_i, prefix_j, options);
        RowBuffer after_i = prefix_i, after_j = prefix_j;
        for (const auto& allocation : group.allocations) { after_i.push(allocation.row_i); after_j.push(allocation.row_j); }
        PairChoice choice;
        if (config.sampled_separation) choice = pair_period(i, j, after_i, after_j); else choice.admitted = true;
        PairResult candidate; candidate.first = i; candidate.second = j;
        candidate.original_prefix_counts = target.original_prefix_counts;
        adopt_pair(candidate, branch, group.allocations, choice);
        bool admitted = group.admitted && choice.admitted;
        double cost = std::numeric_limits<double>::infinity();
        if (admitted) {
          for (const auto& allocation : choice.allocations) { after_i.push(allocation.row_i); after_j.push(allocation.row_j); }
          const auto qi = solve_local(i, after_i), qj = solve_local(j, after_j);
          admitted = certified_local_solution(i, qi) && certified_local_solution(j, qj);
          if (config.pair_braking_continuation)
            admitted = admitted && certified_pair_solution(candidate, {qi.control, qj.control});
          else if (config.sampled_separation)
            admitted = admitted && choice.certificate.minimum_cycle_lower_bound({qi.control, qj.control}) >= -qualification_tolerances()[1];
          cost = qi.objective + qj.objective;
        }
        double drift = std::numeric_limits<double>::infinity(), psi = drift, room = drift;
        for (const auto& row : branch.rows) { drift = std::min(drift, row.drift); psi = std::min(psi, row.psi1); }
        for (const auto& allocation : group.allocations) room = std::min(room, allocation.interval.upper - allocation.interval.lower);
        for (const auto& allocation : choice.allocations) room = std::min(room, allocation.interval.upper - allocation.interval.lower);
        // Accepted candidates compare only the original joint QP cost; exact ties retain iteration order.
        const auto score = admitted ? std::make_tuple(true, -cost, 0.0, 0.0, 0.0) :
          std::make_tuple(false, 0.0, drift, psi, room);
        if (!have_best || score > best_score) { target = candidate; target.admitted = admitted; best_score = score; have_best = true; }
      }
      if (!target.admitted && config.sampled_separation) recover_pair(i, j, target);
      if (!have_best && !target.admitted) {
        PairBranch branch; branch.label = "sat_recovery";
        branch.rows.push(braking_hocbf(pair_geometry(states[0], states[1], shapes[0], shapes[1], config.geometry), states, drives, config.braking));
        auto options = group_options(i, j, prefix_i, prefix_j, "pair:" + std::to_string(i) + ":" + std::to_string(j), true);
        options.exact_hold_provided = config.exact_hold_responsibility && input.deterministic_f1_plant_offline;
        options.exact_hold = {holds[i], holds[j]};
        const auto group = allocate_group(evaluations(branch), boxes[i], boxes[j], prefix_i, prefix_j, options);
        RowBuffer after_i = prefix_i, after_j = prefix_j;
        for (const auto& allocation : group.allocations) { after_i.push(allocation.row_i); after_j.push(allocation.row_j); }
        const auto choice = pair_period(i, j, after_i, after_j); adopt_pair(target, branch, group.allocations, choice);
        target.admitted = group.admitted && choice.admitted;
      }
    }
    for (const auto& allocation : target.allocations) { prefix_i.push(allocation.row_i); prefix_j.push(allocation.row_j); }
    result.robots[i].pair_h = std::min(result.robots[i].pair_h, target.representative.h);
    result.robots[j].pair_h = std::min(result.robots[j].pair_h, target.representative.h);
    result.pairs.push(target);
  }

  void build_poly() {
    auto linear = config.braking; linear.k1 = config.poly_k1;
    for (std::size_t i = 0; i < input.count; ++i) {
      auto& robot = result.robots[i]; const auto& state = input.states[i]; const auto& drive = config.drives[i];
      robot.rows.clear(); robot.wall_h = robot.wall_psi = robot.wall_drift = std::numeric_limits<double>::infinity();
      robot.pair_h = std::numeric_limits<double>::infinity(); robot.parallel_count = 0;
      robot.net_box = net_boxes[i] = source_net_box(i);
      robot.input_box = boxes[i] = actuator_box_for_net(state, robot.net_box, drive);
      robot.brake_raw = raw_control(state, robot.net_box.clip({-state[3] / config.stopping.dt, -state[4] / config.stopping.dt}), drive);
      auto add = [&](const GeometryEvaluation& geometry, const std::string& label) {
        const auto row = braking_hocbf(geometry, state, drive, linear);
        double offset = row.drift;
        if (config.method_name == "poly_robust") offset -= residual_margin(row, 0, drive);
        robot.rows.push({row.gains[0], offset, label, "wall"});
        robot.wall_h = std::min(robot.wall_h, row.h); robot.wall_psi = std::min(robot.wall_psi, row.psi1);
        robot.wall_drift = std::min(robot.wall_drift, row.drift);
      };
      for (const auto& wall : config.walls) add(polygon_wall_geometry(state, wall, config.shapes[i], config.geometry.kappa,
        config.geometry.wall_clearance), wall.label);
      for (const auto& obstacle : config.obstacles) {
        auto geometry = polygon_pair_geometry(state, obstacle.state, config.shapes[i], obstacle.shape, config.geometry.kappa, config.geometry.wall_clearance);
        geometry.dimension = 3; add(geometry, obstacle.label);
      }
      robot.static_support_nonempty = nonempty(robot.input_box, robot.rows); robot.coverage_complete = true;
    }
    for (std::size_t i = 0; i < input.count; ++i) for (std::size_t j = i + 1; j < input.count; ++j) {
      const auto geometry = polygon_pair_geometry(input.states[i], input.states[j], config.shapes[i], config.shapes[j],
        config.geometry.kappa, config.geometry.pair_clearance);
      PairResult pair; pair.first = i; pair.second = j; pair.selected_branch = "poly_cbf";
      pair.representative = braking_hocbf(geometry, std::array<State, 2>{input.states[i], input.states[j]},
        std::array<DriveParameters, 2>{config.drives[i], config.drives[j]}, linear);
      EvaluationBuffer e; e.push(pair.representative);
      GroupOptions options; options.priority = input.pair_priorities_provided ? input.pair_priorities[i][j] : input.priority;
      options.project = config.capability_projection;
      if (config.method_name == "poly_robust") {
        options.residual_i = config.drives[i].residual_bounds(); options.residual_j = config.drives[j].residual_bounds();
        options.input_gains_i = config.drives[i].gains(); options.input_gains_j = config.drives[j].gains();
      }
      const RowBuffer empty;
      const auto group = allocate_group(e, boxes[i], boxes[j], empty, empty, options);
      pair.allocations = group.allocations; pair.admitted = group.admitted;
      // Poly's single original pair labels are retained; no Full period rows are added.
      for (auto allocation : pair.allocations) {
        allocation.row_i.label = allocation.row_j.label = "pair:" + std::to_string(i) + ":" + std::to_string(j);
        result.robots[i].rows.push(allocation.row_i); result.robots[j].rows.push(allocation.row_j);
      }
      result.robots[i].pair_h = std::min(result.robots[i].pair_h, pair.representative.h);
      result.robots[j].pair_h = std::min(result.robots[j].pair_h, pair.representative.h); result.pairs.push(pair);
    }
  }
  void construct_constraints() {
    const auto started = Clock::now();
    const double prior_geometry = result.timing.geometry_s;
    const double prior_responsibility = result.timing.responsibility_s;
    const double prior_qp = result.timing.qp_s;
    result.pairs.clear(); holds.fill(false);
    for (std::size_t i = 0; i < input.count; ++i) {
      result.robots[i].pair_h = std::numeric_limits<double>::infinity();
      result.robots[i].qualification_reason.clear();
    }
    if (config.method == Method::PolyCBF) build_poly();
    else {
      for (std::size_t i = 0; i < input.count; ++i) build_static(i);
      for (std::size_t i = 0; i < input.count; ++i)
        holds[i] = config.exact_hold_responsibility && exact_hold_f1_qualified(config, input, i, boxes[i], net_boxes[i]);
      for (std::size_t i = 0; i < input.count; ++i)
        for (std::size_t j = i + 1; j < input.count; ++j) build_pair(i, j);
    }
    for (std::size_t i = 0; i < input.count; ++i) {
      result.robots[i].common_feasible = nonempty(boxes[i], result.robots[i].rows);
      result.exact_hold_qualified[i] = holds[i];
    }
    result.timing.constraints_s += std::max(0.0, seconds(started) -
      (result.timing.geometry_s - prior_geometry) - (result.timing.responsibility_s - prior_responsibility) - (result.timing.qp_s - prior_qp));
  }
  bool static_periods_complete() const {
    if (!config.sampled_separation) return true;
    for (std::size_t i = 0; i < input.count; ++i) {
      if (!result.robots[i].coverage_complete) return false;
      for (const auto& choice : static_choices[i])
        if (!choice.admitted || !choice.certificate.admissible) return false;
    }
    return true;
  }
  bool complete_hard_domain() const {
    for (std::size_t i = 0; i < input.count; ++i)
      if (!result.robots[i].common_feasible) return false;
    if (!static_periods_complete()) return false;
    if (config.sampled_separation) for (const auto& pair : result.pairs)
      if (!pair.admitted || !pair.period.admissible) return false;
    return true;
  }
  bool reference_coverage() const {
    if (!static_periods_complete() || result.pairs.size != input.count * (input.count - 1) / 2) return false;
    return true;
  }
  bool reference_endpoints() const {
    if (!config.pair_braking_continuation) return false;
    for (const auto& pair : result.pairs)
      if (!pair.admitted || !pair.endpoint.admissible || pair.endpoint.rows.size != 16) return false;
    return true;
  }
  bool supported_reference_stop_model() const {
    if ((config.method != Method::Full && config.method != Method::PolyCBF) ||
        (config.method == Method::Full && (!config.sampled_separation || !config.pair_braking_continuation || config.braking.k1 > 0.0)) ||
        std::isfinite(config.neighbor_radius) ||
        config.wall_sampling.dt != config.stopping.dt || config.dispatch_delay_ns != 0 || config.execution_delay_ns != 0 ||
        config.robustness.gain_error != Vec2{} || config.robustness.drift_error != 0 || config.robustness.temporal_lipschitz != 0 ||
        config.source_position_error_m != 0 || config.source_yaw_error_rad != 0 || config.source_speed_error != 0 ||
        config.source_yaw_rate_error != 0 || config.execution_net_error_v != 0 || config.execution_net_error_w != 0) return false;
    for (std::size_t i = 0; i < config.count; ++i) {
      const auto& d = config.drives[i]; const auto limits = d.net_limits();
      if (d.residual_v_bound != 0 || d.residual_omega_bound != 0 ||
          config.stopping.a_stop > limits[0] / 2 || config.stopping.alpha_stop > limits[1] / 2) return false;
    }
    return true;
  }
  void apply_terminal_guidance() {
    const auto& p = terminal->parameters();
    if (!p.enabled || config.method == Method::ShapeAwareDMPC) return;
    result.terminal = {}; result.terminal.applied = true;
    const double time_s = static_cast<double>(input.epoch_ns) * 1e-9;
    for (std::size_t i = 0; i < input.count; ++i) {
      const auto override = terminal->reference(i, input.states[i], config.goals[i], input.modes[i], input.terminal_eligible[i], time_s);
      input.modes[i] = override.mode; result.terminal.robots[i].entered = override.entered;
      if (override.override_reference) {
        input.references[i] = override.reference;
        input.nominal_controls[i] = raw_control(input.states[i],
          {config.speed_gain * (override.reference[0] - input.states[i][3]), config.omega_gain * (override.reference[1] - input.states[i][4])}, config.drives[i]);
      }
    }
    if (p.interior_drift_share) {
      bool active = false, unequal = false;
      for (std::size_t i = 0; i < input.count; ++i) active = active || terminal->state().phases[i] != TerminalPhase::Idle;
      for (std::size_t i = 0; i < input.count; ++i) for (std::size_t j = i + 1; j < input.count; ++j)
        unequal = unequal || (input.pair_priorities_provided ? input.pair_priorities[i][j] : input.priority) != 0.5;
      if (active && unequal) {
        construct_constraints();
        for (const auto& pair : result.pairs) {
          if (pair.allocations.size == 0) continue;
          const auto& allocation = pair.allocations[0];
          if ((terminal->state().phases[pair.first] != TerminalPhase::Idle || terminal->state().phases[pair.second] != TerminalPhase::Idle) &&
              pair.representative.h >= p.interior_h_m && pair.representative.psi1 >= 0 && pair.representative.drift > 0 &&
              allocation.interval.lower <= 0.5 && allocation.interval.upper >= 0.5 &&
              !allocation.parallel_box_fallback_i && !allocation.parallel_box_fallback_j) {
            if (!input.pair_priorities_provided)
              for (std::size_t i = 0; i < input.count; ++i) for (std::size_t j = i + 1; j < input.count; ++j)
                input.pair_priorities[i][j] = input.priority;
            input.pair_priorities_provided = true;
            if (input.pair_priorities[pair.first][pair.second] != 0.5) {
              input.pair_priorities[pair.first][pair.second] = 0.5; ++result.terminal.shared_pairs;
            }
          }
        }
      }
    }
    if (p.reference_stop_release) {
      const auto started = Clock::now();
      std::array<bool, kMaxRobots> qualified{}; bool any = false;
      for (std::size_t i = 0; i < input.count; ++i) {
        auto& audit = result.terminal.robots[i];
        audit.reference_attempted = terminal->state().phases[i] == TerminalPhase::Reverse && input.terminal_eligible[i];
        if (!audit.reference_attempted) continue;
        if (!supported_reference_stop_model())
          throw UnsupportedControlContract("Original reference stop release requires its nominal synchronous complete-pair model");
        const auto& geometry = reference_stop->qualify(input.states[i], config.goals[i], config.shapes[i], config.stopping,
          nominal.goal_position_tolerance, config.geometry.wall_clearance);
        audit.reference_geometry_qualified = qualified[i] = geometry.qualified; any = any || qualified[i];
        audit.reference_reason = reference_stop_reason(geometry.reason); audit.static_entities_checked = geometry.static_entities.size;
        if (geometry.bounds_available) {
          audit.reference_budget = geometry.longitudinal_budget_upper; audit.angular_budget = geometry.angular_budget_upper;
          audit.position_envelope = geometry.position_envelope_upper; audit.static_margin = geometry.static_margin_lower;
        }
      }
      if (any) {
        const auto original_input = input;
        for (std::size_t i = 0; i < input.count; ++i) if (qualified[i]) input.modes[i] = MotionMode::YIELD_REV_STOP;
        construct_constraints(); ++result.terminal.reference_prechecks;
        const bool complete = complete_hard_domain(), coverage = reference_coverage(), endpoints = reference_endpoints();
        bool periods = static_periods_complete();
        for (const auto& pair : result.pairs) periods = periods && pair.admitted && pair.period.admissible;
        result.terminal.reference_periods = periods; result.terminal.reference_endpoints = endpoints;
        result.terminal.reference_coverage = coverage;
        for (std::size_t i = 0; i < input.count; ++i)
          result.terminal.robots[i].reference_precheck_nonempty = result.robots[i].common_feasible;
        const bool native_affine = config.method == Method::PolyCBF;
        if (complete && coverage && (endpoints || native_affine)) {
          for (std::size_t i = 0; i < input.count; ++i) if (qualified[i]) {
            auto& audit = result.terminal.robots[i];
            terminal->accept_reference_stop(i, input.epoch_ns / sample_ns(config), input.states[i][3] == 0 && input.states[i][4] == 0);
            input.references[i] = {}; input.nominal_controls[i] = raw_control(input.states[i],
              {-config.speed_gain * input.states[i][3], -config.omega_gain * input.states[i][4]}, config.drives[i]);
            audit.reference_accepted = true; audit.reference_reason = native_affine ?
              "native_affine_hard_domains_admitted" : "original_complete_stop_domain_admitted";
          }
        } else {
          input = original_input;
          for (std::size_t i = 0; i < input.count; ++i) if (qualified[i]) result.terminal.robots[i].reference_reason =
            !coverage ? "incomplete_original_certificate_coverage" : !periods || !endpoints ?
            "original_period_or_endpoint_not_admissible" : "original_complete_stop_domain_empty";
        }
      }
      result.terminal.reference_precheck_s = seconds(started);
    }
    if (p.feasible_braking) {
      const auto started = Clock::now();
      std::array<bool, kMaxRobots> stopped_mode{}, unavailable{}; bool requested = false, retry = false;
      for (std::size_t i = 0; i < input.count; ++i) {
        auto& audit = result.terminal.robots[i]; audit.requested_mode = input.modes[i];
        const auto phase = terminal->state().phases[i];
        stopped_mode[i] = (phase == TerminalPhase::Brake || phase == TerminalPhase::Stop) &&
          (input.modes[i] == MotionMode::YIELD_BRAKE || input.modes[i] == MotionMode::YIELD_REV_STOP);
        requested = requested || stopped_mode[i];
      }
      if (requested) {
        construct_constraints(); ++result.terminal.stop_prechecks;
        for (std::size_t i = 0; i < input.count; ++i) if (stopped_mode[i]) {
          RowBuffer static_rows;
          for (const auto& row : result.robots[i].rows) if (row.family == "wall" || row.family == "parallel") static_rows.push(row);
          unavailable[i] = !nonempty(boxes[i], static_rows); retry = retry || unavailable[i];
        }
        if (retry) {
          *original_stop = result; const auto original_input = input;
          for (std::size_t i = 0; i < input.count; ++i) if (unavailable[i])
            input.modes[i] = original_input.modes[i] == MotionMode::YIELD_REV_STOP ? MotionMode::YIELD_REV_CRUISE : MotionMode::CRUISE;
          construct_constraints(); ++result.terminal.stop_prechecks;
          if (complete_hard_domain()) {
            const FiniteTargetContext context{result.history_context_accepted, static_periods_complete()};
            for (std::size_t i = 0; i < input.count; ++i) if (unavailable[i]) {
              auto& audit = result.terminal.robots[i]; audit.stop_mode_changed = true;
              input.references[i] = {}; input.nominal_controls[i] = raw_control(input.states[i],
                {-input.states[i][3] / config.stopping.dt, -input.states[i][4] / config.stopping.dt}, config.drives[i]);
              if (p.finite_inward_stop_target) {
                const auto& target = finite_target->propose(config, original_input, input, *original_stop, result, i, context);
                audit.finite_attempted = true; audit.finite_accepted = target.accepted;
                audit.finite_reason = finite_target_reason(target.reason);
                if (target.accepted) {
                  audit.finite_lambda = target.lambda; input.references[i] = target.reference; input.nominal_controls[i] = target.nominal_raw;
                }
              }
            }
          } else {
            input = original_input;
            for (std::size_t i = 0; i < input.count; ++i) if (unavailable[i]) result.terminal.robots[i].stop_mode_rejected = true;
          }
        }
      }
      result.terminal.stop_precheck_s = seconds(started);
    }
    for (std::size_t i = 0; i < input.count; ++i) {
      auto& audit = result.terminal.robots[i];
      const auto prior = terminal->state().reference_stop_status[i];
      terminal->finish_episode(i, input.states[i][3] == 0 && input.states[i][4] == 0, input.modes[i]);
      audit.phase = terminal->state().phases[i]; audit.reference_stop_epoch = terminal->state().reference_stop_epoch[i];
      audit.reference_stop_status = terminal->state().reference_stop_status[i];
      audit.budget_invalidated = prior == ReferenceStopEpisode::Stopping && audit.reference_stop_status == ReferenceStopEpisode::Invalidated;
    }
  }
  void qualify() {
    const double dt = config.stopping.dt;
    const auto tol = qualification_tolerances();
    const double residual_tol = tol[0], gap_tol = tol[1], psi_tol = tol[2];
    bool all = true;
    for (std::size_t i = 0; i < input.count; ++i) {
      auto& robot = result.robots[i];
      robot.common_feasible = nonempty(robot.input_box, robot.rows);
      robot.algebraic_feasible = robot.input_box.contains(robot.raw_control, 1e-8) && finite(robot.raw_control);
      for (std::size_t k = 0; k < robot.solution.residuals.size; ++k)
        robot.algebraic_feasible = robot.algebraic_feasible && robot.solution.safety_slack[k] >= 0 &&
          robot.solution.residuals[k] + robot.solution.safety_slack[k] >= -1e-8;
      robot.execution_qualified = robot.tier == 1 && robot.maximum_slack == 0.0 &&
        robot.input_box.contains(robot.raw_control, 2e-10) && robot.minimum_residual >= -residual_tol &&
        robot.common_feasible && robot.static_support_nonempty && robot.coverage_complete;
      robot.qualification_reason = robot.execution_qualified ? "candidate_original_complete_domain" : "actual_command_outside_complete_domain";
      if (config.sampled_separation) {
        const Gain controls{robot.raw_control, {0.0, 0.0}};
        robot.wall_endpoint_certified = config.sampled_wall_braking;
        const double margin = config.robustness.margin(robot.input_box, dt, config.braking.k2, 1.0);
        for (const auto& choice : static_choices[i]) {
          bool admitted = choice.admitted && choice.certificate.admissible && choice.certificate.minimum_cycle_lower_bound(controls) >= -gap_tol;
          for (const auto& row : choice.certificate.rows) admitted = admitted && row.residual(controls) - margin >= -residual_tol;
          if (!admitted) { robot.execution_qualified = false; robot.qualification_reason = "actual_static_period_not_certified"; }
          if (choice.endpoint_required) {
            bool endpoint_ok = choice.endpoint_admissible && choice.endpoint_rows.size == 4;
            for (const auto& row : choice.endpoint_rows) {
              const auto lower = row.endpoint_lower(controls, config.braking);
              robot.wall_endpoint_h = std::min(robot.wall_endpoint_h, lower[0]);
              robot.wall_endpoint_d = std::min(robot.wall_endpoint_d, lower[1]);
              robot.wall_endpoint_psi = std::min(robot.wall_endpoint_psi, lower[2]);
              endpoint_ok = endpoint_ok && lower[0] >= -gap_tol && lower[2] >= -psi_tol &&
                row.allocation_row.residual(controls) - margin >= -residual_tol;
            }
            robot.wall_endpoint_certified = robot.wall_endpoint_certified && endpoint_ok;
            if (!endpoint_ok) { robot.execution_qualified = false; robot.qualification_reason = "actual_wall_endpoint_not_certified"; }
          }
        }
      }
      if (config.dispatch_delay_ns != 0 || config.execution_delay_ns != 0) {
        robot.execution_qualified = false; robot.qualification_reason = "asynchronous_source_application_requires_budget";
      }
      all = all && robot.execution_qualified;
    }
    if (config.pair_braking_continuation) for (auto& pair : result.pairs) {
      const Gain controls{result.robots[pair.first].raw_control, result.robots[pair.second].raw_control};
      const bool admitted = certified_pair_solution(pair, controls);
      all = all && admitted;
    }
    if (!all) for (std::size_t i = 0; i < input.count; ++i) {
      if (result.robots[i].execution_qualified) result.robots[i].qualification_reason = "another_fleet_entity_not_certified";
      result.robots[i].execution_qualified = false;
    }
    result.qualified = all;
  }
};

Controller::Controller(const ControllerConfig& config) {
  if (config.slew_aware_capture) {
    for (std::size_t i = 0; i < config.count; ++i) for (auto mode : {MotionMode::YIELD_HOLD, MotionMode::YIELD_REV_STOP})
      slew_capture_input_box({}, mode, config.drives[i], config.stopping, {},
        {config.linear_slew_limit_mps2, config.angular_slew_limit_radps2});
  }
  if (config.preserve_straight_lane_separation &&
      (config.method != Method::Full || !config.sampled_separation || !config.pair_braking_continuation))
    throw std::invalid_argument("Straight lane separation requires Full and complete pair sampling/endpoint rows");
  if (!std::isfinite(config.angular_slew_limit_radps2) || config.angular_slew_limit_radps2 < 0 ||
      !std::isfinite(config.linear_slew_limit_mps2) || config.linear_slew_limit_mps2 < 0)
    throw std::invalid_argument("Invalid acceleration slew configuration for native control");
  workspace_ = std::make_unique<Workspace>(config);
}
Controller::~Controller() = default;
const ControllerConfig& Controller::config() const noexcept { return workspace_->config; }
const StepResult& Controller::last_result() const noexcept { return workspace_->result; }
const std::string& Controller::last_commit_failure() const noexcept { return workspace_->commit_failure; }
void Controller::configure_terminal_recovery(const RecoveryParameters& parameters) {
  parameters.validate();
  auto& w = *workspace_;
  w.terminal = std::make_unique<TerminalRecoveryPolicy>(parameters, w.config.count, w.config.stopping.dt, w.nominal, w.config.stopping);
}
bool Controller::restore_terminal_recovery(const TerminalRecoveryState& state) { return workspace_->terminal->restore(state); }
const TerminalRecoveryState& Controller::terminal_recovery_state() const noexcept { return workspace_->terminal->state(); }
const RecoveryParameters& Controller::terminal_recovery_parameters() const noexcept { return workspace_->terminal->parameters(); }
void Controller::reset_history() noexcept {
  workspace_->history.clear(); workspace_->history_target = -1; workspace_->history_was_committed = false;
  workspace_->history_configuration_version = 0; workspace_->commit_failure.clear();
  workspace_->diagnostic_model_active = false; workspace_->last_diagnostic_source = -1;
  workspace_->diagnostic_history_retired = false;
  workspace_->reset_diagnostic_report();
  for (auto& slot : workspace_->pending) { slot.occupied = slot.committed = false; slot.epoch = -1; }
  for (auto& slot : workspace_->pending) slot.diagnostic_resolved = false;
}
void Controller::reset_session() noexcept {
  reset_history();
  auto& w = *workspace_;
  if (w.task) w.task->reset();
  w.terminal->reset();
  if (w.dmpc) w.dmpc->reset();
  w.holds.fill(false);
  w.input = FleetInput{}; w.input.count = w.config.count;
  // Retain all reserved string/matrix capacity while invalidating the last
  // command. Recovery must obtain a new qualification in the new session.
  w.result.epoch_ns = -1; w.result.sequence = 0;
  w.result.qualified = w.result.mission_complete = w.result.history_pending = false;
  w.result.history_input_epoch = w.result.history_pending_epoch = w.result.history_output_epoch = -1;
  w.result.history_input_entries.clear(); w.result.history_pending_entries.clear();
  w.result.history_context_accepted = false; w.result.history_status.clear();
  w.result.task_fault.clear(); w.result.pairs.clear();
  w.result.terminal = {}; w.result.timing = {};
  for (auto& robot : w.result.robots) {
    robot.execution_qualified = robot.algebraic_feasible = false;
    robot.task_goal_complete = robot.task_yield_complete = robot.task_exit_path = false;
    robot.qualification_reason.clear(); robot.rows.clear();
    robot.planner_accepted = false; robot.planner_status.clear();
  }
}
CommittedHistory Controller::committed_history() const {
  CommittedHistory result;
  committed_history(result);
  return result;
}
void Controller::committed_history(CommittedHistory& result) const {
  result.entries = workspace_->history; result.target_epoch_ns = workspace_->history_target;
  result.configuration_version = workspace_->history_configuration_version;
  result.actual_execution_committed = workspace_->history_was_committed && !workspace_->diagnostic_model_active;
}
bool Controller::restore_committed_history(const CommittedHistory& history) {
  auto& w = *workspace_;
  if (!history.actual_execution_committed || history.target_epoch_ns < 0 ||
      history.entries.size != w.config.count * (w.config.count - 1) / 2)
    return false;
  std::array<std::array<bool, kMaxRobots>, kMaxRobots> seen{};
  for (const auto& entry : history.entries) {
    if (entry.first >= entry.second || entry.second >= w.config.count || seen[entry.first][entry.second] ||
        !finite(entry.axis) || std::abs(dot(entry.axis, entry.axis) - 1.0) > 256 * std::numeric_limits<double>::epsilon())
      return false;
    seen[entry.first][entry.second] = true;
  }
  w.history = history.entries; w.history_target = history.target_epoch_ns;
  w.history_configuration_version = history.configuration_version; w.history_was_committed = true;
  return history.configuration_version == w.config.configuration_version;
}
bool Controller::ready_for_epoch(std::int64_t epoch) const noexcept {
  if (!workspace_->config.pair_braking_continuation) return true;
  for (const auto& slot : workspace_->pending)
    if (slot.occupied && !slot.committed && slot.epoch + sample_ns(workspace_->config) == epoch) return false;
  return true;
}
const DiagnosticModelAssumption& Controller::last_diagnostic_model_assumption() const noexcept {
  return workspace_->diagnostic_assumption;
}
bool Controller::diagnostic_ready_for_epoch(std::int64_t epoch) const noexcept {
  const auto& w = *workspace_;
  if (!w.diagnostic_model_active) return ready_for_epoch(epoch);
  if (w.diagnostic_history_retired ? epoch < w.history_target : epoch != w.history_target) return false;
  for (const auto& slot : w.pending)
    if (slot.occupied && !slot.committed && !slot.diagnostic_resolved &&
        slot.epoch + sample_ns(w.config) == epoch) return false;
  return true;
}
bool Controller::commit_diagnostic_model_assumption(std::int64_t epoch,
    const std::array<Vec2, kMaxRobots>& issued_raw, std::size_t count) {
  auto& w = *workspace_; w.reset_diagnostic_report(); auto& d = w.diagnostic_assumption;
  d.source_epoch_ns = epoch; d.count = count;
  d.original_actual_commit_failure = w.commit_failure;
  auto reject = [&](const char* reason) { d.reason = reason; return false; };
  if (epoch < 0 || count != w.config.count || w.result.epoch_ns != epoch ||
      w.result.count != count || w.result.configuration_version != w.config.configuration_version)
    return reject("diagnostic_source_or_model_mismatch");
  if (epoch <= w.last_diagnostic_source) return reject("diagnostic_duplicate_or_old_source");
  if (w.commit_failure.empty()) return reject("diagnostic_requires_recorded_actual_commit_failure");
  const auto dt = sample_ns(w.config);
  if (epoch > std::numeric_limits<std::int64_t>::max() - dt)
    return reject("diagnostic_target_epoch_overflow");
  d.original_candidate_qualified = w.result.qualified; d.sequence = w.result.sequence;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& r = w.result.robots[i]; const auto& drive = w.config.drives[i];
    d.original_input_boxes[i] = r.input_box;
    d.physical_raw_boxes[i] = {{drive.a_min, -drive.alpha_max}, {drive.a_max, drive.alpha_max}};
    d.original_input_box_contains_raw[i] = r.input_box.contains(issued_raw[i], 2e-10);
    d.physical_raw_box_contains_raw[i] = d.physical_raw_boxes[i].contains(issued_raw[i], 2e-10);
    if (!finite(issued_raw[i]) || issued_raw[i] != r.raw_control ||
        !d.physical_raw_box_contains_raw[i] || !finite(r.net_control))
      return reject("diagnostic_issued_raw_or_physical_raw_box_mismatch");
    d.issued_raw[i] = issued_raw[i]; d.model_net[i] = r.net_control;
  }
  for (const auto& slot : w.pending)
    if (slot.occupied && slot.epoch == epoch && slot.committed)
      return reject("diagnostic_candidate_already_actually_committed");
  FixedBuffer<HistoryEntry, kMaxPairs> assumed;
  std::array<std::array<bool, kMaxRobots>, kMaxRobots> seen{};
  d.expected_history_entries = w.config.pair_braking_continuation ? count * (count - 1) / 2 : 0;
  if (w.config.pair_braking_continuation) for (const auto& pair : w.result.pairs) {
    // An original failed branch may have no selected unit axis. Preserve that
    // absence as partial history; do not synthesize a witness or a certificate.
    if (pair.first >= pair.second || pair.second >= count || seen[pair.first][pair.second] ||
        !finite(pair.period.axis) || std::abs(dot(pair.period.axis, pair.period.axis) - 1.0) >
          256 * std::numeric_limits<double>::epsilon()) continue;
    seen[pair.first][pair.second] = true;
    assumed.push({pair.first, pair.second, pair.period.axis});
  }
  for (auto& slot : w.pending) if (slot.occupied && slot.epoch == epoch && !slot.committed) {
    slot.diagnostic_resolved = true; d.pending_resolved = true;
  }
  w.history = assumed; w.history_target = epoch + dt; w.history_configuration_version = w.config.configuration_version;
  w.history_was_committed = false; w.diagnostic_model_active = true; w.last_diagnostic_source = epoch;
  w.diagnostic_history_retired = false;
  d.original_candidate_qualified = w.result.qualified; d.sequence = w.result.sequence;
  d.target_epoch_ns = w.history_target; d.history_entries = assumed.size;
  d.history_model_assumed = assumed.size != 0; d.history_complete = assumed.size == d.expected_history_entries;
  d.committed = true;
  d.reason = d.history_complete ? "diagnostic_model_assumption_committed" : "diagnostic_model_assumption_partial_pair_history";
  return true;
}
bool Controller::retire_diagnostic_candidate(std::int64_t epoch) {
  auto& w = *workspace_; auto& d = w.diagnostic_assumption;
  auto reject = [&](const char* reason) { d.retirement_reason = reason; return false; };
  if (epoch < 0 || w.result.epoch_ns != epoch || w.result.count != w.config.count ||
      w.result.configuration_version != w.config.configuration_version)
    return reject("diagnostic_retirement_source_or_model_mismatch");
  if (epoch <= w.last_diagnostic_source)
    return reject("diagnostic_retirement_duplicate_or_old_source");
  if (w.commit_failure.empty())
    return reject("diagnostic_retirement_requires_recorded_actual_commit_failure");
  const auto dt = sample_ns(w.config);
  if (epoch > std::numeric_limits<std::int64_t>::max() - dt)
    return reject("diagnostic_retirement_target_epoch_overflow");
  for (const auto& slot : w.pending)
    if (slot.occupied && slot.epoch == epoch && slot.committed)
      return reject("diagnostic_retirement_candidate_already_actually_committed");
  // Preserve any assumption rejection reason and the original actual failure.
  // Retirement consumes storage only; it supplies no model history or axes.
  if (d.source_epoch_ns != epoch) w.reset_diagnostic_report();
  d.source_epoch_ns = epoch; d.sequence = w.result.sequence; d.count = w.config.count;
  d.original_candidate_qualified = w.result.qualified;
  d.original_actual_commit_failure = w.commit_failure;
  for (auto& slot : w.pending) if (slot.occupied && slot.epoch <= epoch && !slot.committed) {
    slot.diagnostic_resolved = true; d.pending_resolved = true;
  }
  w.history.clear(); w.history_target = epoch + dt; w.history_configuration_version = w.config.configuration_version;
  w.history_was_committed = false; w.diagnostic_model_active = w.diagnostic_history_retired = true;
  w.last_diagnostic_source = epoch; d.target_epoch_ns = w.history_target;
  d.history_entries = 0; d.expected_history_entries = w.config.pair_braking_continuation ?
    w.config.count * (w.config.count - 1) / 2 : 0;
  d.history_model_assumed = d.history_complete = d.actual_execution_committed = false;
  d.retired = true; d.retirement_reason = "diagnostic_candidate_retired_without_execution_grant";
  return true;
}
const StepResult& Controller::step(const FleetInput& input) {
  return step_impl(input, nullptr);
}
const StepResult& Controller::step_with_held_dmpc(const FleetInput& input, DMPCControlCycle& cycle) {
  if (workspace_->config.method != Method::ShapeAwareDMPC || !cycle.owner || cycle.now_steady_ns < 0)
    throw std::invalid_argument("Held DMPC cycle requires its initialized owner and steady clock");
  return step_impl(input, &cycle);
}
const StepResult& Controller::step_impl(const FleetInput& input, DMPCControlCycle* cycle) {
  auto& w = *workspace_; const auto& config = w.config;
  if (input.count != config.count || input.epoch_ns < 0 || !std::isfinite(input.priority) || input.priority < 0 || input.priority > 1)
    throw std::invalid_argument("Native fleet observation does not match its configuration");
  for (std::size_t i = 0; i < input.count; ++i)
    if (!finite(input.states[i]) || !finite(input.references[i]) || (input.nominal_provided && !finite(input.nominal_controls[i])))
      throw std::invalid_argument("Nonfinite native state/reference/input");
  if (config.acceleration_slew_enabled()) for (std::size_t i = 0; i < input.count; ++i) {
    if (!input.previous_applied_provided[i] ||
        (config.angular_slew_limit_radps2 > 0 && !std::isfinite(input.previous_applied_alpha[i])) ||
        (config.linear_slew_limit_mps2 > 0 && !std::isfinite(input.previous_applied_acceleration[i])) ||
        input.previous_applied_epoch_ns[i] != input.epoch_ns - sample_ns(config))
      throw UnsupportedControlContract("Acceleration slew requires the immediately preceding actual applied NET request");
  }
  w.input = input;
  auto& result = w.result; result.count = input.count; result.epoch_ns = input.epoch_ns; result.sequence = input.sequence;
  result.source_states = input.states; result.configuration_version = config.configuration_version;
  result.history_input_entries = w.history; result.history_pending_entries.clear();
  result.pairs.clear(); result.timing = {}; result.terminal = {}; result.task_fault.clear(); result.history_pending = false;
  result.mission_complete = input.mission_complete;
  result.history_input_epoch = w.history_target == input.epoch_ns ? w.history_target : -1;
  result.history_status = !w.history_was_committed ? "initial" : w.history_target != input.epoch_ns ? "epoch_mismatch" :
    w.history_configuration_version != config.configuration_version ? "configuration_version_mismatch" : "accepted_previous_epoch";
  if (w.diagnostic_model_active) result.history_status = w.history_target != input.epoch_ns ?
    "diagnostic_model_assumption_epoch_mismatch" : w.history_configuration_version != config.configuration_version ?
    "diagnostic_model_assumption_configuration_version_mismatch" : w.history.size != config.count * (config.count - 1) / 2 && config.pair_braking_continuation ?
    "diagnostic_model_assumption_partial_previous_epoch" : "diagnostic_model_assumption_previous_epoch";
  if (w.diagnostic_model_active && w.diagnostic_history_retired) result.history_status =
    input.epoch_ns < w.history_target ? "diagnostic_model_retired_source_before_target" :
    input.epoch_ns == w.history_target ? "diagnostic_model_retired_previous_epoch" : "diagnostic_model_retired_source_gap";
  result.history_context_accepted = result.history_status == "initial" || result.history_status == "accepted_previous_epoch";
  if (w.diagnostic_model_active) result.history_context_accepted = result.history_status == "diagnostic_model_assumption_previous_epoch" ||
    result.history_status == "diagnostic_model_assumption_partial_previous_epoch";
  if (w.diagnostic_model_active && w.diagnostic_history_retired) result.history_context_accepted =
    input.epoch_ns >= w.history_target;
  result.history_pending_epoch = result.history_output_epoch = -1;
  for (std::size_t i = 0; i < input.count; ++i) {
    result.robots[i].pair_h = std::numeric_limits<double>::infinity(); result.robots[i].qualification_reason.clear();
    if (!w.input.nominal_provided) w.input.nominal_controls[i] = raw_control(input.states[i],
      {config.speed_gain * (input.references[i][0] - input.states[i][3]), config.omega_gain * (input.references[i][1] - input.states[i][4])}, config.drives[i]);
  }
  if (input.native_task_guidance || input.terminal_recovery) {
    const auto guidance_start = Clock::now();
    const double before_constraints = result.timing.constraints_s;
    const double before_geometry = result.timing.geometry_s, before_responsibility = result.timing.responsibility_s;
    if (input.native_task_guidance) {
      if (!w.task) throw std::invalid_argument("The native physical task needs its registered initialization configuration");
      const auto& task = w.task->advance(input.states, static_cast<double>(input.epoch_ns) * 1e-9);
      w.input.modes = task.modes; w.input.references = task.references; w.input.nominal_controls = task.nominal_raw;
      w.input.terminal_eligible = task.terminal_eligible;
      w.input.mission_complete = result.mission_complete = task.mission_complete;
      if (task.pair_priorities_provided) {
        w.input.pair_priorities = task.pair_priorities; w.input.pair_priorities_provided = true;
      }
      if (task.fault) result.task_fault = task.fault;
      for (std::size_t i = 0; i < input.count; ++i) {
        auto& r = result.robots[i]; r.task_requested_mode = task.requested_modes[i];
        r.task_guard_reason = task.guard_reason[i] ? task.guard_reason[i] : "";
        r.task_execution_guard_reason = task.execution_guard_reason[i] ? task.execution_guard_reason[i] : "";
        r.task_goal_complete = task.goal_complete[i]; r.task_yield_complete = task.yield_complete[i]; r.task_exit_path = task.exit_path[i];
        r.retreat_evaluated = task.retreat_certificates[i].evaluated; r.retreat_clear = task.retreat_certificates[i].clear;
        r.exit_evaluated = task.exit_certificates[i].evaluated; r.exit_clear = task.exit_certificates[i].clear;
        r.retreat_clearance_lower = task.retreat_certificates[i].clearance_lower_bound_m;
        r.exit_clearance_lower = task.exit_certificates[i].clearance_lower_bound_m;
        r.pocket_pose_certified = task.pocket_pose_certificates[i].certified;
        r.pocket_wall_clearance_lower = task.pocket_pose_certificates[i].wall_clearance_lower_bound_m;
        r.pocket_pass_clearance_lower = task.pocket_pose_certificates[i].pass_envelope_clearance_lower_bound_m;
        r.route_index = task.route_indices[i];
      }
    }
    w.input.nominal_provided = w.input.references_provided = true;
    if (input.terminal_recovery && result.task_fault.empty()) w.apply_terminal_guidance();
    result.timing.guidance_s = std::max(0.0, seconds(guidance_start) -
      (result.timing.constraints_s - before_constraints) - (result.timing.geometry_s - before_geometry) -
      (result.timing.responsibility_s - before_responsibility));
  }
  result.effective_modes = w.input.modes; result.effective_references = w.input.references;
  result.effective_nominal_raw = w.input.nominal_controls;
  for (std::size_t i = 0; i < input.count; ++i) for (std::size_t j = i + 1; j < input.count; ++j)
    result.effective_priorities[i][j] = w.input.pair_priorities_provided ? w.input.pair_priorities[i][j] : w.input.priority;
  if (config.method == Method::ShapeAwareDMPC) {
    if (cycle) {
      const auto qualification_start = Clock::now();
      cycle->effective_input = w.input;
      cycle->source_status = cycle->owner->observe_source(w.input, cycle->session);
      cycle->activation_status = cycle->ready ? cycle->owner->activate(w.input, cycle->session,
        cycle->ready, cycle->jointly_ready_identity, cycle->now_steady_ns) : DMPCAsyncStatus::NoPlan;
      cycle->checked = cycle->owner->apply_held(w.input, cycle->session, result);
      result.timing.qualification_s = seconds(qualification_start);
    } else w.dmpc->step(w.input, result);
    // Planner qualification retains its own categorized tolerances and applied
    // original net box. It is never promoted to a Full zero-slack CBF certificate.
  } else {
    w.construct_constraints();
    for (std::size_t i = 0; i < input.count; ++i) {
      auto& robot = result.robots[i]; const auto& state = input.states[i]; const auto& drive = config.drives[i];
      const Vec2 net_nominal{config.speed_gain * (w.input.references[i][0] - state[3]), config.omega_gain * (w.input.references[i][1] - state[4])};
      robot.nominal_raw = w.input.nominal_provided ? w.input.nominal_controls[i] : raw_control(state, net_nominal, drive);
      robot.solution = w.solve_local(i, robot.rows);
      robot.raw_control = robot.solution.control; robot.net_control = net_acceleration(state, robot.raw_control, drive);
      robot.tier = robot.solution.tier; robot.maximum_slack = robot.solution.maximum_slack; robot.minimum_residual = robot.solution.minimum_residual;
    }
    const auto qualification_start = Clock::now(); w.qualify(); result.timing.qualification_s = seconds(qualification_start);
  }
  if (!result.task_fault.empty()) {
    result.qualified = false;
    for (std::size_t i = 0; i < input.count; ++i) {
      result.robots[i].execution_qualified = false; result.robots[i].qualification_reason = result.task_fault;
    }
  }
  if (result.qualified) {
    result.history_pending = config.pair_braking_continuation;
    result.history_pending_epoch = config.pair_braking_continuation ? input.epoch_ns + sample_ns(config) : -1;
    if (config.pair_braking_continuation)
      for (const auto& pair : result.pairs) result.history_pending_entries.push({pair.first, pair.second, pair.period.axis});
    auto& slot = w.pending[static_cast<std::uint64_t>(input.sequence > 0 ? input.sequence : input.epoch_ns / sample_ns(config)) % w.pending.size()];
    if (slot.occupied && !slot.committed && slot.epoch != input.epoch_ns && !(w.diagnostic_model_active && slot.diagnostic_resolved)) throw std::runtime_error("Unacknowledged actual execution workspace exhausted");
    slot.epoch = input.epoch_ns; slot.sequence = input.sequence; slot.result = result; slot.input = w.input;
    slot.occupied = true; slot.committed = false;
    slot.diagnostic_resolved = false;
  }
  return result;
}

bool Controller::commit_actual(std::int64_t epoch, const std::array<ExecutionEvidence, kMaxRobots>& evidence, std::size_t count) {
  auto& w = *workspace_; const auto& config = w.config;
  w.commit_failure.clear();
  auto reject = [&](const char* reason) { w.commit_failure = reason; return false; };
  Workspace::Pending* pending = nullptr;
  for (auto& candidate : w.pending) if (candidate.occupied && candidate.epoch == epoch) { pending = &candidate; break; }
  if (!pending || pending->committed || count != config.count || !pending->result.qualified)
    return reject("missing_uncommitted_qualified_candidate");
  const auto dt = sample_ns(config);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& e = evidence[i]; const auto& r = pending->result.robots[i];
    if (e.robot_id != i || e.epoch_ns != epoch || e.source_ns != epoch || e.sequence != pending->sequence ||
        !e.valid || !e.complete || e.brake || e.status != 2 || e.apply_ns != epoch + config.dispatch_delay_ns + config.execution_delay_ns ||
        e.receipt_ns < e.source_ns || e.receipt_ns > e.apply_ns || e.hold_end_ns != e.apply_ns + dt ||
        e.hold_until_ns != e.hold_end_ns || e.raw_control != r.raw_control || e.net_control != r.net_control)
      return reject("actual_source_apply_hold_or_original_command_mismatch");
    if (e.physical_fault) return reject("actual_physical_fault");
    if (!e.state_available || !finite(e.apply_state) || !finite(e.end_state))
      return reject("actual_apply_and_hold_end_states_unavailable");
  }
  // Acknowledge transport and reuse the axis at the next measured state.
  // Drive mismatch belongs to the fixed robust row and input budgets.
  pending->committed = true;
  if (config.pair_braking_continuation || w.diagnostic_model_active) {
    w.history.clear();
    if (config.pair_braking_continuation)
      for (const auto& pair : pending->result.pairs) w.history.push({pair.first, pair.second, pair.period.axis});
    // A successful pairless hold must advance an earlier diagnostic source
    // assumption too. Otherwise its old target blocks the next observation.
    w.history_target = epoch + dt;
    w.history_configuration_version = config.configuration_version; w.history_was_committed = true;
    if (w.result.epoch_ns == epoch) w.result.history_output_epoch = w.history_target;
  }
  return true;
}

std::string Controller::audit_json(const StepResult& result) {
  Json robots = Json::array(), pairs = Json::array();
  auto cycle_json = [](const CycleSeparationRow& row) {
    return Json{{"h", number(row.h)}, {"hdot", number(row.hdot)}, {"lf2", number(row.lf2)},
      {"drift", number(row.drift)}, {"gains", row.gains}, {"required_acceleration", number(row.required_acceleration)},
      {"acceleration_error", number(row.acceleration_error)}, {"remainder_rate", number(row.remainder_rate)},
      {"dt", row.dt}, {"corners", row.corners}};
  };
  auto evaluation_json = [](const HOCBFEvaluation& row) {
    return Json{{"h", number(row.h)}, {"hdot", number(row.hdot)}, {"lf2", number(row.lf2)},
      {"psi1", number(row.psi1)}, {"drift", number(row.drift)}, {"gains", row.gains},
      {"body_count", row.body_count}, {"from_cycle", row.from_cycle}, {"required_acceleration", number(row.required_acceleration)},
      {"acceleration_error", number(row.acceleration_error)}, {"remainder_rate", number(row.remainder_rate)},
      {"dt", row.dt}, {"corners", row.corners}};
  };
  auto history_json = [](const auto& entries) {
    Json output = Json::array();
    for (const auto& entry : entries) output.push_back({{"pair", {entry.first, entry.second}}, {"axis", entry.axis}});
    return output;
  };
  constexpr std::array<const char*, kPlannerResidualCategories> planner_categories{
    "dynamics_position_m", "dynamics_heading_rad", "dynamics_speed_mps", "dynamics_rate_radps",
    "geometry_m", "position_bound_m", "heading_bound_rad", "speed_bound_mps", "rate_bound_radps",
    "acceleration_bound_mps2", "angular_acceleration_bound_radps2"};
  for (std::size_t i = 0; i < result.count; ++i) {
    const auto& r = result.robots[i]; Json rows = Json::array();
    for (const auto& row : r.rows) rows.push_back({{"normal", row.normal}, {"offset", row.offset}, {"label", row.label}, {"family", row.family}});
    robots.push_back({{"raw_control", r.raw_control}, {"net_control", r.net_control}, {"nominal_raw", r.nominal_raw},
      {"input_box_lower", r.input_box.lower}, {"input_box_upper", r.input_box.upper}, {"net_box_lower", r.net_box.lower}, {"net_box_upper", r.net_box.upper},
      {"angular_slew_active", r.angular_slew_active}, {"angular_slew_anchor", r.angular_slew_anchor},
      {"angular_slew_limit_radps2", r.angular_slew_limit_radps2},
      {"linear_slew_active", r.linear_slew_active}, {"linear_slew_anchor", r.linear_slew_anchor},
      {"linear_slew_limit_mps2", r.linear_slew_limit_mps2},
      {"slew_capture_active", r.slew_capture_active}, {"capture_floor_radius", r.capture_floor_radius},
      {"capture_source_radius", r.capture_source_radius}, {"capture_target_radius", r.capture_target_radius},
      {"tier", r.tier}, {"maximum_slack", r.maximum_slack}, {"minimum_residual", r.minimum_residual}, {"algebraic_feasible", r.algebraic_feasible},
      {"execution_qualified", r.execution_qualified}, {"qualification_reason", r.qualification_reason}, {"common_feasible", r.common_feasible},
      {"static_support_nonempty", r.static_support_nonempty}, {"coverage_complete", r.coverage_complete}, {"wall_h", number(r.wall_h)},
      {"wall_endpoint_required", r.wall_endpoint_required}, {"wall_endpoint_certified", r.wall_endpoint_certified},
      {"wall_endpoint_h", number(r.wall_endpoint_h)}, {"wall_endpoint_d", number(r.wall_endpoint_d)},
      {"wall_endpoint_psi", number(r.wall_endpoint_psi)},
      {"wall_psi", number(r.wall_psi)}, {"pair_h", number(r.pair_h)}, {"wall_cycle_lower_bound", number(r.wall_cycle_lower_bound)},
      {"wall_start_budget", number(r.wall_start_budget)}, {"rows", rows}});
    robots.back()["effective_mode"] = motion_mode_name(result.effective_modes[i]);
    robots.back()["effective_reference"] = result.effective_references[i];
    robots.back()["exact_hold_qualified"] = result.exact_hold_qualified[i];
    robots.back()["task"] = {{"requested_mode", motion_mode_name(r.task_requested_mode)},
      {"guard_reason", r.task_guard_reason}, {"execution_guard_reason", r.task_execution_guard_reason},
      {"goal_complete", r.task_goal_complete}, {"yield_complete", r.task_yield_complete}, {"exit_path", r.task_exit_path},
      {"route_index", r.route_index}, {"retreat_evaluated", r.retreat_evaluated}, {"retreat_clear", r.retreat_clear},
      {"retreat_clearance_lower", number(r.retreat_clearance_lower)}, {"exit_evaluated", r.exit_evaluated},
      {"exit_clear", r.exit_clear}, {"exit_clearance_lower", number(r.exit_clearance_lower)},
      {"pocket_pose_certified", r.pocket_pose_certified}, {"pocket_wall_clearance_lower", number(r.pocket_wall_clearance_lower)},
      {"pocket_pass_clearance_lower", number(r.pocket_pass_clearance_lower)}};
    const auto& terminal = result.terminal.robots[i];
    robots.back()["terminal"] = {{"phase", terminal_phase_name(terminal.phase)}, {"entered", terminal.entered},
      {"stop_mode_changed", terminal.stop_mode_changed}, {"stop_mode_rejected", terminal.stop_mode_rejected},
      {"finite_attempted", terminal.finite_attempted}, {"finite_accepted", terminal.finite_accepted},
      {"finite_reason", terminal.finite_reason}, {"finite_lambda", number(terminal.finite_lambda)},
      {"reference_attempted", terminal.reference_attempted}, {"reference_geometry_qualified", terminal.reference_geometry_qualified},
      {"reference_accepted", terminal.reference_accepted}, {"reference_reason", terminal.reference_reason},
      {"reference_stop_epoch", terminal.reference_stop_epoch}, {"episode", reference_stop_episode_name(terminal.reference_stop_status)},
      {"budget_invalidated", terminal.budget_invalidated}, {"longitudinal_budget_upper", number(terminal.reference_budget)},
      {"angular_budget_upper", number(terminal.angular_budget)}, {"position_envelope_upper", number(terminal.position_envelope)},
      {"static_margin_lower", number(terminal.static_margin)}, {"static_entities_checked", terminal.static_entities_checked}};
    Json attempted = Json::object(), applied = Json::object(), tolerances = Json::object();
    for (std::size_t k = 0; k < planner_categories.size(); ++k) {
      attempted[planner_categories[k]] = number(r.planner_attempted[k]);
      applied[planner_categories[k]] = number(r.planner_applied[k]);
      tolerances[planner_categories[k]] = number(r.planner_tolerances[k]);
    }
    robots.back()["planner"] = {{"accepted", r.planner_accepted}, {"status", r.planner_status},
      {"attempted", attempted}, {"applied", applied}, {"tolerances", tolerances},
      {"maximum_numerical_violation", number(r.planner_maximum_violation)},
      {"ocp_seconds", number(r.ocp_seconds)}, {"safety_slack", number(r.maximum_slack)}};
  }
  for (const auto& pair : result.pairs) {
    Json allocation = Json::array(), evaluated = Json::array(), period_rows = Json::array();
    Json endpoint_rows = Json::array(), proofs = Json::array(), order = Json::array();
    for (const auto& a : pair.allocations) allocation.push_back({{"gamma_i", a.gamma_i}, {"interval", {number(a.interval.lower), number(a.interval.upper)}},
      {"margins", {a.margin_i, a.margin_j}}, {"capacity", {a.capacity_i, a.capacity_j}}, {"raw_gain_i", a.row_i.normal}, {"raw_gain_j", a.row_j.normal},
      {"offset_i", a.row_i.offset}, {"offset_j", a.row_j.offset}, {"label_i", a.row_i.label}, {"label_j", a.row_j.label},
      {"family_i", a.row_i.family}, {"family_j", a.row_j.family},
      {"parallel_box_fallback_i", a.parallel_box_fallback_i}, {"parallel_box_fallback_j", a.parallel_box_fallback_j}});
    for (const auto& e : pair.evaluations) evaluated.push_back(evaluation_json(e));
    for (const auto& row : pair.period.rows) period_rows.push_back(cycle_json(row));
    for (const auto& row : pair.endpoint.rows) endpoint_rows.push_back({{"period_row", cycle_json(row.period_row)},
      {"allocation_row", cycle_json(row.allocation_row)}, {"h_braking", number(row.h_braking)},
      {"psi_initial", number(row.psi_initial)}, {"ch", number(row.ch)}, {"cd", number(row.cd)},
      {"velocity_remainder_rate", number(row.velocity_remainder_rate)},
      {"terminal_required_nominal_acceleration", number(row.terminal_required_nominal_acceleration)}});
    for (const auto& proof : pair.row_proofs) proofs.push_back({{"row_index", proof.row_index}, {"corners", proof.corners},
      {"redundant", proof.redundant}, {"support_available", proof.support_available},
      {"minimum_support", proof.minimum_support}, {"maximum_support", proof.maximum_support},
      {"offset", number(proof.offset)}, {"guard", number(proof.guard)}});
    for (auto index : pair.allocation_order) order.push_back(index);
    pairs.push_back({{"pair", {pair.first, pair.second}}, {"axis", pair.period.axis}, {"admitted", pair.admitted}, {"history_axis", pair.history_axis},
      {"selected_branch", pair.selected_branch}, {"period_rows", pair.period.rows.size}, {"endpoint_rows", pair.endpoint.rows.size},
      {"endpoint_h", number(pair.endpoint_h)}, {"endpoint_d", number(pair.endpoint_d)}, {"endpoint_psi", number(pair.endpoint_psi)},
      {"minimum_residual", number(pair.minimum_residual)}, {"order_attempts", pair.order_attempts}, {"witness_attempts", pair.witness_attempts}, {"allocations", allocation}});
    pairs.back()["evaluations"] = evaluated;
    pairs.back()["period_certificate"] = {{"axis", pair.period.axis}, {"admissible", pair.period.admissible},
      {"dt", pair.period.dt}, {"minimum_h", number(pair.period.minimum_h)}, {"jerk_bounds", pair.period.jerk_bounds},
      {"residual_transport_rates", pair.period.residual_transport_rates}, {"acceleration_error", number(pair.period.acceleration_error)},
      {"static_second", pair.period.static_second}, {"rows", period_rows}};
    pairs.back()["endpoint_certificate"] = {{"admissible", pair.endpoint.admissible},
      {"numerical_reserve", pair.endpoint.numerical_reserve}, {"minimum_initial_h", number(pair.endpoint.minimum_initial_h)},
      {"minimum_initial_psi", number(pair.endpoint.minimum_initial_psi)}, {"velocity_remainder_rate", number(pair.endpoint.velocity_remainder_rate)},
      {"reason", static_cast<int>(pair.endpoint.reason)}, {"rows", endpoint_rows}};
    pairs.back()["prefix_acceptance"] = {{"original_prefix_counts", pair.original_prefix_counts},
      {"period_prefix_counts", pair.period_prefix_counts}, {"ordinary_count", pair.ordinary_count},
      {"complete_group", pair.complete_group}, {"row_proofs", proofs}, {"allocation_order", order},
      {"shared_witness_available", pair.shared_witness_available}, {"witness_status", static_cast<int>(pair.witness_status)},
      {"shared_raw_witness", pair.shared_raw_witness}, {"witness_minimum_residual", number(pair.witness_minimum_residual)},
      {"witness_affine_rows", pair.witness_affine_rows}, {"witness_zero_drift_rows", pair.witness_zero_drift_rows}};
  }
  Json states = Json::array(), modes = Json::array(), references = Json::array(), priorities = Json::array();
  for (std::size_t i = 0; i < result.count; ++i) {
    states.push_back(result.source_states[i]); modes.push_back(motion_mode_name(result.effective_modes[i]));
    references.push_back(result.effective_references[i]);
    Json row = Json::array();
    for (std::size_t j = 0; j < result.count; ++j) row.push_back(result.effective_priorities[i][j]);
    priorities.push_back(row);
  }
  return Json{{"schema_version", 1}, {"epoch_ns", result.epoch_ns}, {"sequence", result.sequence}, {"count", result.count}, {"robots", robots}, {"pairs", pairs},
    {"source_states", states}, {"configuration_version", result.configuration_version}, {"effective_modes", modes},
    {"effective_references", references}, {"effective_priorities", priorities},
    {"history_context_accepted", result.history_context_accepted}, {"history_status", result.history_status},
    {"history_input_entries", history_json(result.history_input_entries)}, {"history_pending_entries", history_json(result.history_pending_entries)},
    {"qualified", result.qualified}, {"mission_complete", result.mission_complete}, {"task_fault", result.task_fault},
    {"terminal_prechecks", {{"stop", result.terminal.stop_prechecks}, {"reference", result.terminal.reference_prechecks},
      {"reference_periods", result.terminal.reference_periods}, {"reference_endpoints", result.terminal.reference_endpoints},
      {"reference_coverage", result.terminal.reference_coverage}}},
    {"history_input_epoch", result.history_input_epoch}, {"history_pending_epoch", result.history_pending_epoch},
    {"history_output_epoch", result.history_output_epoch}, {"timing", {{"guidance_s", result.timing.guidance_s}, {"geometry_s", result.timing.geometry_s},
      {"constraints_s", result.timing.constraints_s}, {"responsibility_s", result.timing.responsibility_s}, {"qp_s", result.timing.qp_s},
      {"qualification_s", result.timing.qualification_s}, {"ocp_s", result.timing.ocp_s}, {"replan_round_s", result.timing.replan_round_s}, {"replanned", result.timing.replanned}}}}.dump();
}

}  // namespace amr_control_core
