#include "amr_control_core/replay_finite_target.hpp"

#include <cstdio>

namespace amr_control_core {
namespace {
using Json = nlohmann::json;
double number(const Json& value) {
  if (value.is_number()) return value.get<double>();
  if (value == "inf") return std::numeric_limits<double>::infinity();
  if (value == "-inf") return -std::numeric_limits<double>::infinity();
  throw std::invalid_argument("Invalid finite-target reference scalar");
}
InputBox box(const Json& value) { return {value.at("lower").get<Vec2>(), value.at("upper").get<Vec2>()}; }
CycleSeparationRow period_row(const Json& value) {
  CycleSeparationRow row;
  row.h = number(value.at("h")); row.hdot = number(value.at("hdot")); row.lf2 = number(value.at("lf2"));
  row.drift = number(value.at("drift")); row.gains = value.at("gains").get<Gain>();
  row.required_acceleration = number(value.at("required_acceleration"));
  row.acceleration_error = number(value.at("acceleration_error")); row.remainder_rate = number(value.at("remainder_rate"));
  row.dt = number(value.at("dt")); row.corners = value.at("corners").get<std::array<int, 2>>();
  return row;
}
FrozenAxisCycleRows period(const Json& value) {
  FrozenAxisCycleRows result;
  result.axis = value.at("axis").get<Vec2>(); result.admissible = value.at("admissible");
  result.minimum_h = number(value.at("minimum_h")); result.jerk_bounds = value.at("jerk_bounds").get<Vec2>();
  result.residual_transport_rates = value.at("residual_transport_rates").get<Vec2>();
  result.acceleration_error = number(value.at("acceleration_error")); result.dt = number(value.at("dt"));
  result.static_second = value.at("static_second");
  for (const auto& row : value.at("rows")) result.rows.push(period_row(row));
  return result;
}
PairEndpointCertificate endpoint(const Json& value) {
  PairEndpointCertificate result;
  result.admissible = value.at("admissible"); result.minimum_initial_h = number(value.at("minimum_initial_h"));
  result.minimum_initial_psi = number(value.at("minimum_initial_psi"));
  result.velocity_remainder_rate = number(value.at("velocity_remainder_rate"));
  result.numerical_reserve = number(value.at("numerical_reserve"));
  for (const auto& value_row : value.at("rows")) {
    PairEndpointRow row;
    row.period_row = period_row(value_row.at("period_row")); row.allocation_row = period_row(value_row.at("allocation_row"));
    row.h_braking = number(value_row.at("h_braking")); row.psi_initial = number(value_row.at("psi_initial"));
    row.ch = number(value_row.at("ch")); row.cd = number(value_row.at("cd"));
    row.velocity_remainder_rate = number(value_row.at("velocity_remainder_rate"));
    row.terminal_required_nominal_acceleration = number(value_row.at("terminal_required_nominal_acceleration"));
    result.rows.push(row);
  }
  return result;
}
void snapshot(const Json& value, std::size_t count, std::int64_t epoch_ns, StepResult& result) {
  result.count = count; result.epoch_ns = epoch_ns;
  result.history_status = value.at("history_status");
  result.history_context_accepted = result.history_status == "initial" || result.history_status == "accepted_previous_epoch";
  for (std::size_t i = 0; i < count; ++i) {
    auto& robot = result.robots[i]; robot.input_box = box(value.at("raw_boxes")[i]);
    robot.net_box = box(value.at("net_boxes")[i]);
    robot.wall_h = number(value.at("minimum_wall_h")[i]); robot.wall_psi = number(value.at("minimum_wall_psi1")[i]);
    robot.wall_drift = number(value.at("minimum_wall_drift")[i]);
    robot.static_support_nonempty = value.at("static_support_nonempty")[i];
    robot.common_feasible = value.at("common_feasible")[i]; robot.coverage_complete = value.at("static_coverage_complete");
    const auto& rows = value.at("rows")[i];
    if (rows.at("residual_convention") != "A u + b >= 0" || rows.at("A").size() != rows.at("b").size() ||
        rows.at("A").size() != rows.at("labels").size() || rows.at("A").size() != rows.at("families").size())
      throw std::invalid_argument("Incomplete original finite-target row group");
    for (std::size_t k = 0; k < rows.at("A").size(); ++k)
      robot.rows.push({rows.at("A")[k].get<Vec2>(), number(rows.at("b")[k]), rows.at("labels")[k], rows.at("families")[k]});
  }
  for (const auto& item : value.at("pair_cycle_certificates").items()) {
    PairResult pair; int consumed = 0;
    if (std::sscanf(item.key().c_str(), "(%zu, %zu)%n", &pair.first, &pair.second, &consumed) != 2 ||
        consumed != static_cast<int>(item.key().size()))
      throw std::invalid_argument("Invalid original finite-target physical pair key");
    pair.admitted = item.value().at("admitted"); pair.period = period(item.value().at("certificate"));
    if (!item.value().at("endpoint_certificate").is_null()) pair.endpoint = endpoint(item.value().at("endpoint_certificate"));
    result.pairs.push(pair);
  }
}
Json wall_corner(const ControllerConfig& config, std::size_t wall, int corner) {
  if (wall >= config.walls.size) throw std::invalid_argument("Finite-target diagnostic wall index outside map");
  return Json::array({config.walls[wall].label, corner < 0 ? Json("smooth_support") : Json(corner)});
}
Json checks(const ControllerConfig& config, const FixedBuffer<FiniteTargetCheck, kMaximumFiniteWallJets>& values) {
  Json rows = Json::array();
  for (const auto& check : values) rows.push_back({{"wall_corner", wall_corner(config, check.wall, check.corner)},
    {"combined_frozen_endpoint_h_m", check.endpoint_h}, {"surrogate_residual_mps2", check.surrogate_residual},
    {"goal_mps2", check.goal}, {"derivative_s_inv2", check.derivative}, {"passed", check.passed}});
  return rows;
}
std::string bound(const RayBoundSource& source, const RowBuffer& rows) {
  switch (source.family) {
    case RayBoundFamily::NonnegativeLambda: return "nonnegative_lambda";
    case RayBoundFamily::RawLower: return "raw_lower:" + std::to_string(source.index);
    case RayBoundFamily::RawUpper: return "raw_upper:" + std::to_string(source.index);
    case RayBoundFamily::NetLower: return "net_lower:" + std::to_string(source.index);
    case RayBoundFamily::NetUpper: return "net_upper:" + std::to_string(source.index);
    case RayBoundFamily::Row:
      if (source.index >= rows.size) throw std::invalid_argument("Finite-target bound row outside original domain");
      return rows[source.index].label;
    case RayBoundFamily::None: return "";
  }
  return "";
}
}

Json finite_target_record(const ControllerConfig& config, const StepResult& candidate,
                          std::size_t index, const FiniteTargetResult& value) {
  Json record{{"attempted", value.attempted}, {"accepted", value.accepted}, {"reason", finite_target_reason(value.reason)}};
  if (!value.complete_row_count) return record;
  record.update({{"anchor", wall_corner(config, value.anchor_wall, value.anchor_corner)}, {"net_direction", value.direction},
    {"complete_ray_lambda_interval", value.lambda_interval},
    {"complete_ray_bound_sources", Json::array({bound(value.lower_source, candidate.robots[index].rows),
                                                bound(value.upper_source, candidate.robots[index].rows)})},
    {"complete_original_row_count", value.complete_row_count}, {"original_raw_weights", value.raw_weights}});
  if (!value.first_checks.size) return record;
  record["first_root_mapped_lambda"] = value.first_root_mapped_lambda;
  record["first_root_mapped_checks"] = checks(config, value.first_checks);
  if (value.adjacent_attempted) {
    record["adjacent_upper_lambda"] = value.adjacent_upper_lambda;
    record["adjacent_upper_checks"] = checks(config, value.adjacent_checks);
  }
  record["adjacent_binary64_mapping_step_used"] = value.adjacent_mapping_used;
  record["combined_frozen_checks"] = checks(config, value.combined_checks);
  Json roots = Json::array();
  for (const auto& root : value.roots) roots.push_back({{"wall_corner", wall_corner(config, root.wall, root.corner)},
    {"h_target_m", root.h_target}, {"base_h_m", root.base_h}, {"maximum_h_from_complete_ray_m", root.maximum_h},
    {"peak_h_bracket_m", root.peak_bracket}, {"root_h_bracket_m", root.root_bracket},
    {"root_residual_bracket_mps2", root.residual_bracket}, {"goal_mps2", root.goal}, {"root_derivative_s_inv2", root.derivative}});
  record.update({{"lambda_selected", value.lambda}, {"roots", roots}, {"nominal_net", value.nominal_net},
    {"nominal_raw", value.nominal_raw}, {"matched_reference", value.reference},
    {"minimum_original_row_residual", value.minimum_original_row_residual}, {"clf_residual", value.clf_residual}});
  return record;
}

Json finite_target_replay(const Json& input) {
  const auto config = config_from_json(input.at("config").dump());
  FleetInput original_input, candidate_input;
  original_input.count = candidate_input.count = config.count;
  const auto epoch = input.at("observation_epoch").get<std::int64_t>();
  original_input.epoch_ns = candidate_input.epoch_ns = static_cast<std::int64_t>(std::llround(epoch * config.stopping.dt * 1e9));
  for (std::size_t i = 0; i < config.count; ++i) {
    original_input.states[i] = candidate_input.states[i] = input.at("states")[i].get<State>();
    original_input.modes[i] = motion_mode(input.at("requested_modes")[i]);
    candidate_input.modes[i] = motion_mode(input.at("candidate_modes")[i]);
  }
  auto original = std::make_unique<StepResult>(), candidate = std::make_unique<StepResult>();
  snapshot(input.at("original_snapshot"), config.count, original_input.epoch_ns, *original);
  snapshot(input.at("candidate_snapshot"), config.count, candidate_input.epoch_ns, *candidate);
  FiniteTargetContext context;
  const std::string history_status = input.at("history_status");
  context.history_initial_or_accepted = history_status == "initial" || history_status == "accepted_previous_epoch";
  context.all_static_periods_admitted = input.at("static_coverage_complete");
  const auto& source = input.at("candidate_snapshot");
  for (const auto& item : source.at("static_cycle_certificates").items())
    context.all_static_periods_admitted = context.all_static_periods_admitted &&
      item.value().at("admitted").get<bool>() && item.value().at("certificate").at("admissible").get<bool>();
  for (const auto& item : source.at("inactive_static_certificates").items())
    context.all_static_periods_admitted = context.all_static_periods_admitted && item.value().at("admissible").get<bool>();
  FiniteTargetWorkspace workspace; const auto index = input.at("index").get<std::size_t>();
  const auto& result = workspace.propose(config, original_input, candidate_input, *original, *candidate, index, context);
  return Json{{"raw_nominal", result.accepted ? Json(result.nominal_raw) : Json(nullptr)},
    {"reference", result.accepted ? Json(result.reference) : Json(nullptr)},
    {"record", finite_target_record(config, *candidate, index, result)}};
}
}  // namespace amr_control_core
