#include "amr_control_core/controller.hpp"
#include "amr_control_core/dmpc.hpp"
#include "amr_control_core/replay_geometry.hpp"
#include "amr_control_core/replay_finite_target.hpp"
#include "amr_control_core/replay_reference_stop.hpp"
#include "amr_control_core/replay_constraint_snapshot.hpp"
#include "amr_control_core/native_task_policy.hpp"
#include "amr_control_core/pocket_policy.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

namespace {
using namespace amr_control_core;
using Json = nlohmann::json;

Json number(double value) {
  if (std::isfinite(value)) return value;
  if (std::isnan(value)) throw std::runtime_error("NaN in native migration output");
  return value > 0.0 ? Json("inf") : Json("-inf");
}
InputBox box(const Json& value) { return {value.at("lower").get<Vec2>(), value.at("upper").get<Vec2>()}; }
Json encode_box(const InputBox& value) { return {{"lower", value.lower}, {"upper", value.upper}}; }
AffineConstraint row(const Json& value) {
  return {value.at("normal").get<Vec2>(), value.at("offset"), value.value("label", "row"), value.value("family", "vehicle")};
}
RowBuffer rows(const Json& value) {
  RowBuffer result;
  for (const auto& item : value) result.push(row(item));
  return result;
}
Json encode_row(const AffineConstraint& value) {
  return {{"normal", value.normal}, {"offset", value.offset}, {"label", value.label}, {"family", value.family}};
}
Json encode_rows(const RowBuffer& value) {
  Json matrix = Json::array(), offset = Json::array(), labels = Json::array(), families = Json::array();
  for (const auto& item : value) {
    matrix.push_back(item.normal); offset.push_back(item.offset); labels.push_back(item.label); families.push_back(item.family);
  }
  return {{"A", matrix}, {"b", offset}, {"labels", labels}, {"families", families}, {"residual_convention", "A u + b >= 0"}};
}
Json encode_allocation(const ResponsibilityAllocation& value) {
  return {{"gamma_i", value.gamma_i}, {"interval", {number(value.interval.lower), number(value.interval.upper)}},
    {"interval_feasible", value.interval.feasible()}, {"capacity_i", value.capacity_i}, {"capacity_j", value.capacity_j},
    {"margin_i", value.margin_i}, {"margin_j", value.margin_j}, {"parallel_box_fallback_i", value.parallel_box_fallback_i},
    {"parallel_box_fallback_j", value.parallel_box_fallback_j}, {"row_i", encode_row(value.row_i)}, {"row_j", encode_row(value.row_j)}};
}
Json encode_allocations(const AllocationBuffer& value) {
  Json result = Json::array();
  for (const auto& item : value) result.push_back(encode_allocation(item));
  return result;
}
Json encode_evaluation(const HOCBFEvaluation& value) {
  Json gains = Json::array();
  for (std::size_t i = 0; i < value.body_count; ++i) gains.push_back(value.gains[i]);
  Json result{{"h", value.h}, {"hdot", value.hdot}, {"lf2", value.lf2}, {"psi1", value.psi1}, {"drift", value.drift}, {"gains", gains}};
  if (value.from_cycle) result.update({{"required_acceleration", value.required_acceleration}, {"acceleration_error", value.acceleration_error},
    {"remainder_rate", value.remainder_rate}, {"dt", value.dt}, {"corners", value.corners}});
  return result;
}
EvaluationBuffer evaluations(const Json& value) {
  EvaluationBuffer result;
  for (const auto& item : value) {
    HOCBFEvaluation evaluation;
    evaluation.h = item.value("h", 0.0); evaluation.hdot = item.value("hdot", 0.0); evaluation.lf2 = item.value("lf2", 0.0);
    evaluation.psi1 = item.value("psi1", 0.0); evaluation.drift = item.at("drift");
    evaluation.gains = item.at("gains").get<Gain>(); evaluation.body_count = 2;
    result.push(evaluation);
  }
  return result;
}
RobustnessBounds bounds(const Json& value) {
  RobustnessBounds result;
  result.k2 = value.value("k2", result.k2); result.gain_error = value.value("gain_error", result.gain_error);
  result.drift_error = value.value("drift_error", result.drift_error);
  result.temporal_lipschitz = value.value("temporal_lipschitz", result.temporal_lipschitz);
  return result;
}
QPParameters qp_parameters(const Json& value) {
  QPParameters p;
  p.control_weights = value.value("control_weights", p.control_weights);
#define READ_QP(field) p.field = value.value(#field, p.field)
  READ_QP(clf_penalty); READ_QP(safety_weight); READ_QP(parallel_weight); READ_QP(slack_quadratic);
  READ_QP(brake_regularization); READ_QP(feasibility_tolerance);
#undef READ_QP
  return p;
}
Json encode_qp(const QPResult& value, const RowBuffer& constraints) {
  Json slack = Json::array(), residual = Json::array(), labels = Json::array();
  for (std::size_t k = 0; k < constraints.size; ++k) {
    slack.push_back(value.safety_slack[k]); residual.push_back(value.residuals[k]); labels.push_back(constraints[k].label);
  }
  return {{"control", value.control}, {"tier", value.tier}, {"safety_slack", slack}, {"residuals", residual},
    {"clf_slack", value.clf_slack}, {"objective", value.objective}, {"labels", labels}, {"status", "optimal"}};
}
struct GroupInput {
  std::array<InputBox, 2> boxes{};
  std::array<RowBuffer, 2> prefixes{};
  EvaluationBuffer evaluated{};
  GroupOptions options{};
  Gain shared{};
  std::array<std::size_t, kMaxGroupRows> order{};
  std::array<Vec2, kMaxGroupRows> extras{};

  explicit GroupInput(const Json& input) {
    boxes = {box(input.at("boxes")[0]), box(input.at("boxes")[1])};
    if (input.contains("prefixes")) prefixes = {rows(input["prefixes"][0]), rows(input["prefixes"][1])};
    if (input.contains("evaluations")) evaluated = evaluations(input["evaluations"]);
    else {
      HOCBFEvaluation evaluation;
      evaluation.gains = {input.at("gain_i").get<Vec2>(), input.at("gain_j").get<Vec2>()};
      evaluation.drift = input.at("drift"); evaluation.body_count = 2; evaluated.push(evaluation);
    }
    options.priority = input.value("priority", 0.5); options.dt = input.value("dt", 0.02);
    options.fixed_k2 = input.value("fixed_k2", 2.0); options.project = input.value("project", true);
    options.label = input.value("label", "pair");
    if (input.contains("bounds")) { options.bounds_i = bounds(input["bounds"][0]); options.bounds_j = bounds(input["bounds"][1]); }
    if (input.contains("extra_margins")) {
      if (input["extra_margins"].size() == 2 && input["extra_margins"][0].is_number()) extras[0] = input["extra_margins"].get<Vec2>();
      else for (std::size_t k = 0; k < evaluated.size; ++k) extras[k] = input["extra_margins"][k].get<Vec2>();
      options.extra_margins = &extras;
    }
    if (input.contains("shared_raw_control")) { shared = input["shared_raw_control"].get<Gain>(); options.shared_raw_control = &shared; }
    if (input.contains("row_order")) {
      if (input["row_order"].size() != evaluated.size) throw std::invalid_argument("Incomplete replay row order");
      for (std::size_t k = 0; k < evaluated.size; ++k) order[k] = input["row_order"][k];
      options.row_order = &order;
    }
  }
};
Json replay_group(const std::string& operation, const Json& input) {
  auto parsed = std::make_unique<GroupInput>(input);
  ResponsibilityAllocator allocator;
  const auto& p = *parsed;
  if (operation == "responsibility") {
    auto value = allocator.allocate_row_group(p.evaluated, p.boxes[0], p.boxes[1], p.prefixes[0], p.prefixes[1], p.options).allocations[0];
    value.row_i.label = value.row_j.label = p.options.label;
    return encode_allocation(value);
  }
  if (operation == "row_group") {
    const auto value = allocator.allocate_row_group(p.evaluated, p.boxes[0], p.boxes[1], p.prefixes[0], p.prefixes[1], p.options);
    return {{"admitted", value.admitted}, {"allocations", encode_allocations(value.allocations)}};
  }
  const auto value = allocator.allocate_witness_row_group(p.evaluated, p.boxes[0], p.boxes[1], p.prefixes[0], p.prefixes[1], p.options);
  Json joint_matrix = Json::array(), joint_offset = Json::array();
  for (std::size_t side = 0; side < 2; ++side) for (const auto& item : p.prefixes[side]) {
    std::array<double, 4> gain{}; gain[2 * side] = item.normal[0]; gain[2 * side + 1] = item.normal[1];
    joint_matrix.push_back(gain); joint_offset.push_back(item.offset);
  }
  for (std::size_t k = 0; k < p.evaluated.size; ++k) {
    const auto& item = p.evaluated[k];
    const Vec2 margin{p.options.bounds_i.margin(p.boxes[0], p.options.dt, p.options.fixed_k2) + p.extras[k][0],
                      p.options.bounds_j.margin(p.boxes[1], p.options.dt, p.options.fixed_k2) + p.extras[k][1]};
    if (item.drift == 0.0) for (std::size_t side = 0; side < 2; ++side) {
      std::array<double, 4> gain{}; gain[2 * side] = item.gains[side][0]; gain[2 * side + 1] = item.gains[side][1];
      joint_matrix.push_back(gain); joint_offset.push_back(-margin[side]);
    } else {
      joint_matrix.push_back(std::array<double, 4>{item.gains[0][0], item.gains[0][1], item.gains[1][0], item.gains[1][1]});
      joint_offset.push_back(item.drift - margin[0] - margin[1]);
    }
  }
  return {{"admitted", value.admitted}, {"status", value.admitted ? "accepted" : "rejected"},
    {"affine_rows", value.affine_rows}, {"zero_drift_rows", value.zero_drift_rows}, {"joint_A", joint_matrix}, {"joint_b", joint_offset},
    {"raw_control", value.raw_control}, {"minimum_residual", number(value.minimum_residual)}, {"allocations", encode_allocations(value.group.allocations)}};
}
Json replay_qp(const Json& input) {
  LexicographicQP solver(qp_parameters(input.value("qp", Json::object())));
  const auto constraints = rows(input.at("rows"));
  CLFConstraint clf; Vec2 brake{};
  const CLFConstraint* clf_ptr = nullptr; const Vec2* brake_ptr = nullptr;
  if (input.contains("clf") && !input["clf"].is_null()) {
    clf = {input["clf"].at("normal").get<Vec2>(), input["clf"].at("offset")}; clf_ptr = &clf;
  }
  if (input.contains("brake") && !input["brake"].is_null()) { brake = input["brake"].get<Vec2>(); brake_ptr = &brake; }
  return encode_qp(solver.solve(input.at("nominal").get<Vec2>(), box(input.at("box")), constraints, clf_ptr, brake_ptr), constraints);
}

Json replay_snapshot(const Json& input, Controller* retained_controller = nullptr) {
  const auto config = config_from_json(input.at("config").dump());
  std::unique_ptr<Controller> owned_controller;
  if (!retained_controller) owned_controller = std::make_unique<Controller>(config);
  auto& controller = retained_controller ? *retained_controller : *owned_controller;
  if (controller.config().configuration_version != config.configuration_version || controller.config().canonical_config != config.canonical_config)
    throw std::invalid_argument("Replay controller configuration differs from the actual model input");
  FleetInput observed;
  observed.count = config.count;
  const std::int64_t epoch = input.at("observation_epoch");
  observed.epoch_ns = static_cast<std::int64_t>(std::llround(epoch * config.stopping.dt * 1e9));
  observed.sequence = epoch + 1;
  observed.nominal_provided = true; observed.references_provided = !input.at("references").is_null();
  observed.pair_priorities_provided = true;
  observed.terminal_recovery = input.value("terminal_recovery_pipeline", false);
  observed.native_task_guidance = input.value("native_task_guidance", false);
  observed.deterministic_f1_plant_offline = input.value("deterministic_f1_plant_offline", false);
  if (observed.deterministic_f1_plant_offline &&
      input.value("plant_source", "") != "deterministic_f1_compensated_plant_offline_fixture")
    throw std::invalid_argument("An exact F1 observation requires its explicit deterministic offline owner");
  for (std::size_t i = 0; i < observed.count; ++i) {
    observed.states[i] = input.at("states")[i].get<State>();
    observed.modes[i] = motion_mode(input.at("modes")[i].get<std::string>());
    observed.nominal_controls[i] = input.at("nominal_controls")[i].get<Vec2>();
    if (observed.references_provided) observed.references[i] = input.at("references")[i].get<Vec2>();
    if (input.contains("eligible")) observed.terminal_eligible[i] = input.at("eligible")[i];
    if (input.contains("previous_applied_alpha") || input.contains("previous_applied_acceleration")) {
      if (config.angular_slew_limit_radps2 > 0 && !input.contains("previous_applied_alpha"))
        throw std::invalid_argument("Replay requires the actual preceding angular request");
      if (config.linear_slew_limit_mps2 > 0 && !input.contains("previous_applied_acceleration"))
        throw std::invalid_argument("Replay requires the actual preceding linear request");
      if (input.contains("previous_applied_alpha")) observed.previous_applied_alpha[i] = input.at("previous_applied_alpha")[i];
      if (input.contains("previous_applied_acceleration")) observed.previous_applied_acceleration[i] = input.at("previous_applied_acceleration")[i];
      observed.previous_applied_epoch_ns[i] = input.at("previous_applied_epoch_ns")[i];
      observed.previous_applied_provided[i] = true;
    }
    for (std::size_t j = i + 1; j < observed.count; ++j) {
      const auto key = "(" + std::to_string(i) + ", " + std::to_string(j) + ")";
      observed.pair_priorities[i][j] = input.at("priorities").at(key);
    }
  }
  const auto& contract = input.at("execution_contract");
  for (std::size_t i = 0; i < config.count; ++i) {
    if (contract.at("observation_epochs")[i].get<std::int64_t>() != epoch ||
        contract.at("observation_times")[i].get<double>() != epoch * config.stopping.dt ||
        contract.at("application_times")[i].get<double>() != epoch * config.stopping.dt ||
        contract.at("hold_periods")[i].get<double>() != config.stopping.dt)
      throw std::invalid_argument("Replay requires the original common synchronous observation/apply/hold contract");
  }
  if (!input.at("history").is_null()) throw std::invalid_argument("Replay history must be reconstructed from actual prior execution evidence");
  const auto& result = controller.step(observed);
  Json raw_boxes = Json::array(), net_boxes = Json::array(), encoded_rows = Json::array(), brakes = Json::array(), solutions = Json::array();
  Json net_controls = Json::array(), raw_controls = Json::array(), wall_h = Json::array(), wall_psi = Json::array(), wall_drift = Json::array();
  Json parallel = Json::array(), support = Json::array(), common = Json::array(), cycle_lower = Json::array(), start_budget = Json::array();
  for (std::size_t i = 0; i < observed.count; ++i) {
    const auto& robot = result.robots[i];
    raw_boxes.push_back(encode_box(robot.input_box)); net_boxes.push_back(encode_box(robot.net_box)); encoded_rows.push_back(encode_rows(robot.rows));
    brakes.push_back(robot.brake_raw); solutions.push_back(encode_qp(robot.solution, robot.rows));
    net_controls.push_back(robot.net_control); raw_controls.push_back(robot.raw_control);
    wall_h.push_back(number(robot.wall_h)); wall_psi.push_back(number(robot.wall_psi)); wall_drift.push_back(number(robot.wall_drift));
    parallel.push_back(robot.parallel_count); support.push_back(robot.static_support_nonempty); common.push_back(robot.common_feasible);
    cycle_lower.push_back(number(robot.wall_cycle_lower_bound)); start_budget.push_back(number(robot.wall_start_budget));
  }
  Json groups = Json::object(), branches = Json::object(), axis_sources = Json::object(), pairs = Json::array(), certified = Json::array(), reasons = Json::array(), entries = Json::array();
  Json endpoint_h = Json::array(), endpoint_d = Json::array(), endpoint_psi = Json::array(), minimum_residual = Json::array();
  for (const auto& pair : result.pairs) {
    const auto key = "(" + std::to_string(pair.first) + ", " + std::to_string(pair.second) + ")";
    if (pair.selected_branch != "outside_radius") {
      Json group = Json::array();
      for (const auto& evaluated : pair.evaluations) group.push_back(encode_evaluation(evaluated));
      groups[key] = group;
    }
    branches[key] = pair.selected_branch; axis_sources[key] = pair.history_axis ? "history" : "current";
    pairs.push_back({pair.first, pair.second});
    const bool admitted = pair.admitted && pair.period.admissible && pair.endpoint.admissible && pair.endpoint.rows.size == 16;
    bool passed = admitted && result.qualified;
    std::string reason = admitted ? "accepted" : "complete_endpoint_candidate_not_admitted";
    if (admitted && !result.qualified) {
      const auto dt = config.stopping.dt;
      const auto slope = std::sqrt(2 * config.braking.eta * config.braking.a_eff) / (2 * std::sqrt(config.braking.epsilon_h));
      const Gain controls{result.robots[pair.first].raw_control, result.robots[pair.second].raw_control};
      if (pair.minimum_residual < -2e-12 / (dt * dt) || pair.endpoint_h < -1e-12 ||
          pair.endpoint_psi < -(2e-12 / dt + 1e-12 * slope) || pair.period.minimum_cycle_lower_bound(controls) < -1e-12)
        reason = "actual_pair_period_or_endpoint_not_certified";
      else {
        std::string problems;
        auto problem = [&](const char* value) { if (!problems.empty()) problems += ";"; problems += value; };
        bool tier = true, masks = true, domain = true, coverage = true, static_valid = true;
        for (std::size_t i = 0; i < result.count; ++i) {
          const auto& robot = result.robots[i];
          tier = tier && robot.tier == 1 && robot.maximum_slack == 0.0;
          masks = masks && robot.common_feasible && robot.static_support_nonempty;
          domain = domain && robot.input_box.contains(robot.raw_control, 2e-10) && robot.minimum_residual >= -2e-12 / (dt * dt);
          coverage = coverage && robot.coverage_complete;
          static_valid = static_valid && robot.qualification_reason != "actual_static_period_not_certified";
        }
        if (!tier) problem("actual_command_not_zero_slack_tier1_candidate");
        if (!masks) problem("incomplete_final_domain");
        if (!domain) problem("actual_command_outside_complete_domain");
        if (!coverage) problem("incomplete_physical_entity_coverage");
        if (!static_valid) problem("actual_static_period_not_certified");
        reason = problems.empty() ? "another_pair_not_certified" : problems;
      }
    }
    certified.push_back(passed); reasons.push_back(reason);
    endpoint_h.push_back(number(admitted ? pair.endpoint_h : -std::numeric_limits<double>::infinity()));
    endpoint_d.push_back(number(admitted ? pair.endpoint_d : -std::numeric_limits<double>::infinity()));
    endpoint_psi.push_back(number(admitted ? pair.endpoint_psi : -std::numeric_limits<double>::infinity()));
    minimum_residual.push_back(number(admitted ? pair.minimum_residual : -std::numeric_limits<double>::infinity()));
    if (passed) entries.push_back({{"pair", {pair.first, pair.second}}, {"axis", pair.period.axis}, {"source_epoch", epoch}, {"target_epoch", epoch + 1}});
  }
  Json effective_modes = Json::array();
  for (std::size_t i = 0; i < observed.count; ++i) effective_modes.push_back(motion_mode_name(result.effective_modes[i]));
  const Json bindings = {
    {"configuration_version", config.configuration_version}, {"observation_epoch", epoch},
    {"states", input.at("states")}, {"modes", effective_modes},
    {"raw_controls", raw_controls}, {"execution_contract", contract}
  };
  Json history = nullptr;
  if (result.qualified && config.pair_braking_continuation) history = {
    {"target_epoch", epoch + 1}, {"configuration_version", config.configuration_version}, {"entries", entries}
  };
  // The Python Poly baseline has no sampled-domain/B-history fields. Preserve
  // that optional interface in its reference projection; the independent
  // native_control_audit below still retains all actual native diagnostics.
  if (config.method == Method::PolyCBF) {
    support = nullptr; common = nullptr; cycle_lower = nullptr; start_budget = nullptr;
  }
  return {{"raw_boxes", raw_boxes}, {"rows", encoded_rows}, {"net_boxes", net_boxes}, {"brake_inputs", brakes}, {"solutions", solutions},
    {"net_controls", net_controls}, {"minimum_wall_h", wall_h}, {"minimum_wall_psi1", wall_psi}, {"minimum_wall_drift", wall_drift},
    {"parallel_counts", parallel}, {"static_support_nonempty", support}, {"common_feasible", common}, {"pair_groups", groups},
    {"selected_branches", branches}, {"wall_cycle_lower_bound", cycle_lower}, {"wall_start_budget", start_budget},
    {"continuation_commit", {{"history", history}, {"pairs", pairs}, {"certified", certified}, {"reasons", reasons},
      {"endpoint_h", endpoint_h}, {"endpoint_d", endpoint_d}, {"endpoint_psi", endpoint_psi}, {"minimum_residual", minimum_residual}}},
    {"native_binding", bindings}, {"pair_history_status", result.history_status}, {"axis_sources", axis_sources},
    {"native_control_audit", Json::parse(Controller::audit_json(result))}};
}
Json encode_terminal_record(const Controller& controller) {
  const auto& output = controller.last_result(); const auto& p = controller.terminal_recovery_parameters();
  const auto& record = output.terminal;
  Json result{{"recovery_shared_pairs", record.shared_pairs}};
  Json phases = Json::array(), entered = Json::array(), priorities = Json::array();
  Json requested = Json::array(), changed = Json::array(), rejected = Json::array();
  Json finite_attempted = Json::array(), finite_accepted = Json::array(), finite_reason = Json::array(), finite_lambda = Json::array();
  Json reference_attempted = Json::array(), geometry = Json::array(), accepted = Json::array(), reason = Json::array();
  Json budget = Json::array(), angular = Json::array(), envelope = Json::array(), margin = Json::array(), entities = Json::array();
  Json nonempty = Json::array(), epochs = Json::array(), episodes = Json::array(), retained = Json::array(), invalidated = Json::array(), invalid_reason = Json::array();
  auto optional = [](double value) { return std::isnan(value) ? Json(nullptr) : number(value); };
  for (std::size_t i = 0; i < output.count; ++i) {
    const auto& r = record.robots[i];
    phases.push_back(terminal_phase_name(r.phase)); entered.push_back(r.entered);
    requested.push_back(motion_mode_name(r.requested_mode)); changed.push_back(r.stop_mode_changed); rejected.push_back(r.stop_mode_rejected);
    finite_attempted.push_back(r.finite_attempted); finite_accepted.push_back(r.finite_accepted);
    finite_reason.push_back(r.finite_reason); finite_lambda.push_back(optional(r.finite_lambda));
    reference_attempted.push_back(r.reference_attempted); geometry.push_back(r.reference_geometry_qualified);
    accepted.push_back(r.reference_accepted); reason.push_back(r.reference_reason);
    budget.push_back(optional(r.reference_budget)); angular.push_back(optional(r.angular_budget));
    envelope.push_back(optional(r.position_envelope)); margin.push_back(optional(r.static_margin));
    entities.push_back(r.static_entities_checked); nonempty.push_back(r.reference_precheck_nonempty);
    epochs.push_back(r.reference_stop_epoch); episodes.push_back(reference_stop_episode_name(r.reference_stop_status));
    retained.push_back(r.reference_stop_status == ReferenceStopEpisode::Stopping || r.reference_stop_status == ReferenceStopEpisode::Stopped);
    invalidated.push_back(r.budget_invalidated);
    invalid_reason.push_back(r.reference_stop_status == ReferenceStopEpisode::Invalidated ? "original_stop_recovery_changed_to_running" : "");
    for (std::size_t j = i + 1; j < output.count; ++j) priorities.push_back(output.effective_priorities[i][j]);
  }
  result.update({{"recovery_phase", phases}, {"recovery_entered", entered}, {"effective_priorities", priorities}});
  if (p.feasible_braking) result.update({{"recovery_stop_requested_modes", requested}, {"recovery_stop_mode_changed", changed},
    {"recovery_stop_mode_rejected", rejected}, {"recovery_stop_prechecks", record.stop_prechecks}});
  if (p.finite_inward_stop_target) result.update({{"recovery_stop_finite_inward_attempted", finite_attempted},
    {"recovery_stop_finite_inward_accepted", finite_accepted}, {"recovery_stop_finite_inward_reason", finite_reason},
    {"recovery_stop_finite_inward_lambda", finite_lambda}});
  if (p.reference_stop_release) result.update({{"recovery_reference_stop_geometry_attempted", reference_attempted},
    {"recovery_reference_stop_geometry_qualified", geometry}, {"recovery_reference_stop_accepted", accepted},
    {"recovery_reference_stop_reason", reason}, {"recovery_reference_stop_budget_upper", budget},
    {"recovery_reference_stop_angular_budget_upper", angular}, {"recovery_reference_stop_position_envelope_upper", envelope},
    {"recovery_reference_stop_static_margin_lower", margin}, {"recovery_reference_stop_static_entities_checked", entities},
    {"recovery_reference_stop_prechecks", record.reference_prechecks}, {"recovery_reference_stop_precheck_nonempty", nonempty},
    {"recovery_reference_stop_precheck_period_admissible", record.reference_periods},
    {"recovery_reference_stop_precheck_endpoint_admissible", record.reference_endpoints},
    {"recovery_reference_stop_precheck_complete_coverage", record.reference_coverage},
    {"recovery_reference_stop_epoch", epochs}, {"recovery_reference_stop_episode_status", episodes},
    {"recovery_reference_stop_budget_retained", retained}, {"recovery_reference_stop_budget_invalidated", invalidated},
    {"recovery_reference_stop_budget_invalid_reason", invalid_reason}});
  return result;
}
Json replay_terminal_policy(const Json& input) {
  const auto config = config_from_json(input.at("config").dump());
  Controller controller(config); RecoveryParameters p; const auto& v = input.at("parameters");
#define READ_TERMINAL(field) p.field = v.value(#field, p.field)
  READ_TERMINAL(enabled); READ_TERMINAL(reverse_mode); READ_TERMINAL(interior_drift_share);
  READ_TERMINAL(feasible_braking); READ_TERMINAL(finite_inward_stop_target); READ_TERMINAL(reference_stop_release);
  READ_TERMINAL(window_s); READ_TERMINAL(position_span_m); READ_TERMINAL(heading_span_rad);
  READ_TERMINAL(terminal_radius_m); READ_TERMINAL(behind_m); READ_TERMINAL(release_m); READ_TERMINAL(stop_margin_m);
  READ_TERMINAL(max_reverse_s); READ_TERMINAL(interior_h_m);
#undef READ_TERMINAL
  controller.configure_terminal_recovery(p); TerminalRecoveryState state;
  state.reference_stop_epoch.fill(-1);
  for (std::size_t i = 0; i < config.count; ++i) {
    state.phases[i] = terminal_phase(input.at("initial_phase")[i].get<std::string>());
    state.since[i] = input.at("initial_since")[i]; state.origins[i] = input.at("initial_origin")[i].get<Vec2>();
  }
  if (!controller.restore_terminal_recovery(state)) throw std::invalid_argument("Invalid original terminal state");
  const auto epoch = input.at("observation_epoch").get<std::int64_t>();
  if (input.at("time_s").get<double>() != epoch * config.stopping.dt)
    throw std::invalid_argument("The terminal policy time differs from its original observation epoch");
  Json replay_input = input; replay_input["history"] = nullptr;
  replay_input["terminal_recovery_pipeline"] = true;
  replay_input["deterministic_f1_plant_offline"] = input.at("plant_source") == "deterministic_f1_compensated_plant_offline_fixture";
  if (!replay_input["deterministic_f1_plant_offline"].get<bool>())
    throw std::invalid_argument("Terminal fixture requires explicit original F1 owner provenance");
  auto snapshot = replay_snapshot(replay_input, &controller);
  const auto& output = controller.last_result();
  Json modes = Json::array(), references = Json::array(), raw = Json::array(), priorities = Json::object();
  Json holds = Json::array(), reasons = Json::array();
  for (std::size_t i = 0; i < config.count; ++i) {
    modes.push_back(motion_mode_name(output.effective_modes[i])); references.push_back(output.effective_references[i]);
    raw.push_back(output.effective_nominal_raw[i]); holds.push_back(output.exact_hold_qualified[i]);
    reasons.push_back(output.exact_hold_qualified[i] ? "qualified_exact_plant_hold" :
      output.effective_modes[i] != MotionMode::YIELD_HOLD ? "mode_is_not_hold" : "unqualified_actual_plant_hold");
    for (std::size_t j = i + 1; j < config.count; ++j)
      priorities["(" + std::to_string(i) + ", " + std::to_string(j) + ")"] = output.effective_priorities[i][j];
  }
  snapshot["exact_hold_qualified"] = holds; snapshot["exact_hold_reasons"] = reasons;
  return {{"modes", modes}, {"references", references}, {"raw_controls", raw}, {"priorities", priorities},
    {"record", encode_terminal_record(controller)}, {"snapshot", snapshot}};
}
Json replay_history_sequence(const Json& input) {
  Json outputs = Json::array();
  std::unique_ptr<Controller> controller;
  CommittedHistory retained_history;
  for (const auto& step : input.at("steps")) {
    const auto config = config_from_json(step.at("config").dump());
    if (!controller || controller->config().canonical_config != config.canonical_config) {
      if (controller && controller->config().configuration_version == config.configuration_version)
        throw std::invalid_argument("Changed replay configuration requires a new configuration_version");
      controller = std::make_unique<Controller>(config);
      if (step.value("reuse_previous_history", false)) controller->restore_committed_history(retained_history);
    } else if (!step.value("reuse_previous_history", false)) controller->reset_history();
    auto output = replay_snapshot(step, controller.get());
    const auto& candidate = controller->last_result();
    bool committed = false;
    if (candidate.qualified) {
      std::array<ExecutionEvidence, kMaxRobots> actual{};
      for (std::size_t i = 0; i < config.count; ++i) {
        auto& e = actual[i]; const auto& robot = candidate.robots[i];
        e.robot_id = i; e.epoch_ns = e.source_ns = e.receipt_ns = e.apply_ns = candidate.epoch_ns;
        e.sequence = candidate.sequence;
        e.hold_end_ns = e.hold_until_ns = candidate.epoch_ns + static_cast<std::int64_t>(std::llround(config.stopping.dt * 1e9));
        e.raw_control = robot.raw_control; e.net_control = robot.net_control;
        e.apply_state = step.at("states")[i].get<State>();
        e.end_state = predict_held_net_state(e.apply_state, e.net_control, config.stopping.dt);
        e.valid = e.complete = e.state_available = true; e.status = 2;
      }
      committed = controller->commit_actual(candidate.epoch_ns, actual, config.count);
      if (!committed) throw std::runtime_error("Exact held-model execution failed native history commit: " + controller->last_commit_failure());
      retained_history = controller->committed_history();
    }
    output["actual_execution_commit_succeeded"] = committed;
    output["execution_evidence_scope"] = "Offline exact held NET model, complete source/apply/hold states; no physical acceptance";
    outputs.push_back(std::move(output));
  }
  return {{"steps", outputs}};
}
Json replay(const std::string& operation, const Json& input) {
  if (operation == "responsibility" || operation == "row_group" || operation == "witness_group") return replay_group(operation, input);
  if (operation == "qp") return replay_qp(input);
  if (operation == "full_snapshot") return replay_snapshot(input);
  if (operation == "history_sequence") return replay_history_sequence(input);
  if (operation == "constraint_snapshot") return constraint_snapshot_replay(input);
  if (operation == "terminal_policy") return replay_terminal_policy(input);
  if (operation == "dmpc_graph") return dmpc_graph_replay(input);
  if (operation == "finite_target") return finite_target_replay(input);
  if (operation == "reference_stop_geometry" || operation == "reference_stop_budget" ||
      operation == "reference_stop_trigonometry" || operation == "reference_stop_root") return reference_stop_replay(operation, input);
  if (operation == "native_task" || operation == "pocket_route_certificate" || operation == "pocket_pose_certificate")
    return Json::parse(native_task_replay_json(operation, input.dump()));
  if (operation == "pocket_budget" || operation == "yield_automaton" || operation == "pocket_path" || operation == "pocket_fleet")
    return Json::parse(pocket_replay_json(operation, input.dump()));
  return geometry_replay_case(operation, input);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::filesystem::path input, output;
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      if ((argument == "--input" || argument == "--output") && i + 1 < argc) {
        (argument == "--input" ? input : output) = argv[++i];
      } else throw std::invalid_argument("Usage: native_replay --input reference.json --output native.json");
    }
    if (input.empty() || output.empty() || std::filesystem::exists(output)) throw std::invalid_argument("A new output path is required");
    std::ifstream stream(input);
    if (!stream) throw std::runtime_error("Cannot read migration input");
    const std::string input_bytes{std::istreambuf_iterator<char>(stream), {}};
    const auto source = Json::parse(input_bytes);
    if (source.at("schema_version") != 1) throw std::invalid_argument("Unsupported migration schema");
    Json cases = Json::array(); std::size_t failures = 0;
    for (const auto& item : source.at("cases")) {
      Json result{{"id", item.at("id")}, {"operation", item.at("operation")}};
      try {
        result["actual"] = replay(item.at("operation").get<std::string>(), item.at("input")); result["status"] = "ok";
      } catch (const std::exception& error) { result["status"] = "failed"; result["error"] = error.what(); ++failures; }
      cases.push_back(std::move(result));
    }
    const Json result{{"schema_version", 1}, {"implementation", "amr_control_core C++17 binary64, fast-math disabled"},
      {"cases", cases}, {"failed_operations", failures}};
    if (!output.parent_path().empty()) std::filesystem::create_directories(output.parent_path());
    std::ofstream destination(output);
    if (!destination) throw std::runtime_error("Cannot write migration output");
    destination << result.dump(2) << '\n';
    if (!destination.good()) throw std::runtime_error("Incomplete migration output write");
    std::cout << "Native replay: " << cases.size() << " operations; " << failures << " operation errors\n";
    // Save all successes and failures for the comparator even with unsupported cases.
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 2; }
}
