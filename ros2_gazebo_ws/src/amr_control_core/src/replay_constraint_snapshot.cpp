#include "amr_control_core/replay_constraint_snapshot.hpp"
#include "amr_control_core/controller.hpp"
#include "amr_control_core/native_task_policy.hpp"

#include <map>
#include <set>
#include <vector>

namespace amr_control_core {
namespace {
constexpr double eps = 128 * std::numeric_limits<double>::epsilon();
using Json = nlohmann::json;
using States = std::array<State, 2>;
using Boxes = std::array<InputBox, 2>;
using Rows = std::array<std::vector<AffineConstraint>, 2>;

void require(bool accepted, const std::string& reason) {
  if (!accepted) throw std::invalid_argument(reason);
}
bool close(double first, double second) {
  return std::isfinite(first) && std::isfinite(second) &&
    std::abs(first - second) <= eps * std::max({1.0, std::abs(first), std::abs(second)});
}
bool same(const Json& first, const Json& second) {
  if (first.is_number() && second.is_number()) return close(first.get<double>(), second.get<double>());
  if (first.type() != second.type()) return false;
  if (first.is_array()) {
    if (first.size() != second.size()) return false;
    for (std::size_t i = 0; i < first.size(); ++i) if (!same(first[i], second[i])) return false;
    return true;
  }
  if (first.is_object()) {
    if (first.size() != second.size()) return false;
    for (const auto& item : first.items())
      if (!second.contains(item.key()) || !same(item.value(), second.at(item.key()))) return false;
    return true;
  }
  return first == second;
}
double finite_number(const Json& value, const char* name) {
  require(value.is_number() && !value.is_boolean(), std::string("nonfinite_or_untyped_") + name);
  const double result = value.get<double>();
  require(std::isfinite(result), std::string("nonfinite_") + name);
  return result;
}
Json number(double value) {
  if (std::isfinite(value)) return value;
  if (std::isnan(value)) return nullptr;
  return value > 0 ? Json("inf") : Json("-inf");
}
States states(const Json& values) {
  require(values.is_array() && values.size() == 2, "rebuild_requires_two_complete_states");
  States result;
  for (std::size_t i = 0; i < 2; ++i) {
    result[i] = values[i].get<State>();
    require(finite(result[i]), "rebuild_nonfinite_state");
  }
  return result;
}
AffineConstraint row(const Json& source) {
  AffineConstraint result{source.at("normal").get<Vec2>(), finite_number(source.at("offset"), "row_offset"),
    source.at("label").get<std::string>(), source.at("family").get<std::string>()};
  require(finite(result.normal), "nonfinite_original_row_normal");
  require(result.family == "wall" || result.family == "parallel" || result.family == "vehicle",
    "unsupported_original_row_family:" + result.family);
  return result;
}
Json row_json(const AffineConstraint& value) {
  const bool angular = value.family == "parallel";
  return {{"normal", value.normal}, {"offset", finite_number(value.offset, "rebuilt_offset")},
    {"family", value.family}, {"label", value.label},
    {"units", {{"offset", angular ? "rad/s^2" : "m/s^2"},
      {"normal", angular ? Json::array({"rad/m", "1"}) : Json::array({"1", "m/rad"})},
      {"control", Json::array({"m/s^2", "rad/s^2"})}}}};
}
Json cycle_json(const CycleSeparationRow& value) {
  return {{"h", number(value.h)}, {"hdot", number(value.hdot)}, {"lf2", number(value.lf2)},
    {"drift", number(value.drift)}, {"gains", value.gains},
    {"required_acceleration", number(value.required_acceleration)},
    {"acceleration_error", number(value.acceleration_error)}, {"remainder_rate", number(value.remainder_rate)},
    {"dt", value.dt}, {"corners", value.corners}};
}
Json period_json(const FrozenAxisCycleRows& value) {
  Json rows = Json::array();
  for (const auto& item : value.rows) rows.push_back(cycle_json(item));
  return {{"axis", value.axis}, {"admissible", value.admissible}, {"dt", value.dt},
    {"minimum_h", number(value.minimum_h)}, {"jerk_bounds", value.jerk_bounds},
    {"residual_transport_rates", value.residual_transport_rates},
    {"acceleration_error", number(value.acceleration_error)}, {"static_second", value.static_second}, {"rows", rows}};
}
Json endpoint_json(const PairEndpointCertificate& value) {
  Json rows = Json::array();
  for (const auto& item : value.rows)
    rows.push_back({{"period_row", cycle_json(item.period_row)}, {"allocation_row", cycle_json(item.allocation_row)},
      {"h_braking", number(item.h_braking)}, {"psi_initial", number(item.psi_initial)},
      {"ch", number(item.ch)}, {"cd", number(item.cd)},
      {"velocity_remainder_rate", number(item.velocity_remainder_rate)},
      {"terminal_required_nominal_acceleration", number(item.terminal_required_nominal_acceleration)}});
  return {{"admissible", value.admissible}, {"numerical_reserve", value.numerical_reserve},
    {"minimum_initial_h", number(value.minimum_initial_h)}, {"minimum_initial_psi", number(value.minimum_initial_psi)},
    {"velocity_remainder_rate", number(value.velocity_remainder_rate)}, {"reason", static_cast<int>(value.reason)}, {"rows", rows}};
}
Json evaluation_json(const HOCBFEvaluation& value) {
  return {{"h", number(value.h)}, {"hdot", number(value.hdot)}, {"lf2", number(value.lf2)},
    {"psi1", number(value.psi1)}, {"drift", number(value.drift)}, {"gains", value.gains},
    {"body_count", value.body_count}, {"from_cycle", value.from_cycle},
    {"required_acceleration", number(value.required_acceleration)}, {"acceleration_error", number(value.acceleration_error)},
    {"remainder_rate", number(value.remainder_rate)}, {"dt", value.dt}, {"corners", value.corners}};
}
HOCBFEvaluation period_evaluation(const CycleSeparationRow& value) {
  HOCBFEvaluation result{value.h, value.hdot, value.lf2, value.hdot, value.drift, value.gains, 2};
  result.from_cycle = true; result.required_acceleration = value.required_acceleration;
  result.acceleration_error = value.acceleration_error; result.remainder_rate = value.remainder_rate;
  result.dt = value.dt; result.corners = value.corners;
  return result;
}
double residual_margin(const HOCBFEvaluation& value, std::size_t i, const DriveParameters& drive) {
  return std::abs(value.gains[i][0] / drive.b_v) * drive.residual_v_bound +
    std::abs(value.gains[i][1] / drive.b_omega) * drive.residual_omega_bound;
}
const Json& unique_epoch(const Json& stream, std::int64_t epoch, int phase = -1,
                         const char* event = nullptr) {
  require(stream.is_array(), "incomplete_prior_execution_stream");
  const Json* found = nullptr;
  for (const auto& item : stream) {
    if (item.value("source_epoch_ns", std::int64_t(-1)) != epoch) continue;
    if (phase >= 0 && item.value("phase", -1) != phase) continue;
    if (event && item.value("history_event", std::string()) != event) continue;
    require(found == nullptr, "duplicate_prior_execution_epoch"); found = &item;
  }
  require(found != nullptr, "missing_prior_actual_execution_epoch");
  return *found;
}
void verify_history(const Json& input, const ControllerConfig& config, const Json& snapshot,
                    std::int64_t epoch) {
  require(snapshot.at("history_context_accepted") == true, "original_history_context_rejected");
  const auto target = snapshot.at("history_input_epoch").get<std::int64_t>();
  const auto status = snapshot.at("history_status").get<std::string>();
  const auto& entries = snapshot.at("history_input_entries");
  require(entries.is_array(), "missing_original_history_entries");
  if (status == "initial") {
    require(target == -1 && entries.empty(), "initial_history_has_uncommitted_entries");
    return;
  }
  require(status == "accepted_previous_epoch" && target == epoch && config.pair_braking_continuation,
    "unsupported_original_history_epoch_or_status");
  require(entries.size() == 1 && entries[0].at("pair") == Json::array({0, 1}), "incomplete_original_pair_history");
  const auto period = static_cast<std::int64_t>(std::llround(config.stopping.dt * 1e9));
  const auto prior = epoch - period;
  const auto& evidence = input.at("prior_execution_evidence");
  for (const char* name : {"controls", "reports", "events"})
    require(evidence.at(name).is_array() && evidence.at(name).size() == 2, "incomplete_prior_fleet_evidence");
  const Json* peer = nullptr;
  for (std::size_t i = 0; i < 2; ++i) {
    const auto& candidate = unique_epoch(evidence.at("controls")[i], prior);
    const auto& report = unique_epoch(evidence.at("reports")[i], prior, 2);
    const auto& applied = unique_epoch(evidence.at("reports")[i], prior, 1);
    const auto& event = unique_epoch(evidence.at("events")[i], prior, -1, "actual_complete_fleet_hold");
    require(candidate.at("epoch_ns") == prior && candidate.at("configuration_version") == config.configuration_version &&
      candidate.at("qualified") == true && candidate.at("history_pending_epoch") == epoch &&
      same(candidate.at("history_pending_entries"), entries), "original_history_not_bound_to_prior_candidate");
    if (peer) {
      for (const char* key : {"source_states", "robots", "pairs", "effective_modes", "effective_priorities", "history_pending_entries"})
        require(candidate.at(key) == peer->at(key), "prior_peer_snapshot_mismatch");
    }
    peer = &candidate;
    const auto& own = candidate.at("robots")[i];
    const auto sequence = candidate.at("sequence").get<std::int64_t>();
    const auto apply = prior + config.dispatch_delay_ns + config.execution_delay_ns;
    require(own.at("execution_qualified") == true && own.at("tier") == 1 && own.at("maximum_slack") == 0,
      "history_from_unqualified_prior_control");
    require(report.at("robot_id") == i && report.at("sequence") == sequence &&
      report.at("valid") == true && report.at("complete") == true && report.at("brake") == false &&
      report.at("measurement_available") == true && report.at("measurement_gap") == false &&
      report.at("physical_fault") == false && report.at("watchdog") == false &&
      report.at("apply_ns") == apply && report.at("hold_end_ns") == apply + period &&
      report.at("hold_until_ns") == apply + period && applied.at("apply_ns") == apply &&
      report.at("raw_control") == own.at("raw_control") && report.at("requested_net") == own.at("net_control"),
      "history_from_mismatched_actual_apply_hold");
    require(applied.at("robot_id") == i && applied.at("sequence") == sequence && applied.at("valid") == true &&
      applied.at("complete") == false && applied.at("brake") == false && applied.at("watchdog") == false &&
      applied.at("raw_control") == own.at("raw_control") && applied.at("requested_net") == own.at("net_control") &&
      applied.at("receipt_ns").get<std::int64_t>() >= prior && applied.at("receipt_ns").get<std::int64_t>() <= apply &&
      report.at("receipt_ns").get<std::int64_t>() >= prior && report.at("receipt_ns").get<std::int64_t>() <= apply,
      "history_from_mismatched_actual_application_phase");
    require(event.at("history_committed") == true && event.at("pair_history_committed") == true &&
      event.at("history_target_epoch_ns") == epoch && event.at("history_configuration_version") == config.configuration_version &&
      same(event.at("history_axes"), entries), "original_history_not_committed_by_actual_fleet_hold");
    const State original = candidate.at("source_states")[i].get<State>();
    const State start = report.at("apply_state").get<State>(), end = report.at("end_state").get<State>();
    require(finite(original) && finite(start) && finite(end), "prior_actual_states_unavailable");
    require(same(net_acceleration(original, own.at("raw_control").get<Vec2>(), config.drives[i]),
                 own.at("net_control").get<Vec2>()), "prior_original_raw_to_NET_mismatch");
  }
}

struct Rebuilt {
  Boxes raw{}, net{};
  Rows used{};
  std::array<std::vector<FrozenAxisCycleRows>, 2> wall_periods{};
  std::array<std::vector<WallEndpointCertificate>, 2> wall_endpoints{};
  FrozenAxisCycleRows period{};
  PairEndpointCertificate endpoint{};
  std::vector<HOCBFEvaluation> evaluations{};
  Json pairs = Json::array();
  Json geometry = Json::array();
};

Vec2 fixed_allocation_margin(const ControllerConfig& config, const HOCBFEvaluation& evaluation,
                            const Boxes& raw, bool ordinary) {
  if (config.method == Method::PolyCBF) return {};
  return {
    config.robustness.margin(raw[0], config.stopping.dt, config.braking.k2) +
      (ordinary ? residual_margin(evaluation, 0, config.drives[0]) : 0),
    config.robustness.margin(raw[1], config.stopping.dt, config.braking.k2) +
      (ordinary ? residual_margin(evaluation, 1, config.drives[1]) : 0)};
}

void verify_allocation_domains(const ControllerConfig& config, const Json& pair, const Rebuilt& rebuilt,
                               std::size_t ordinary) {
  const auto& allocations = pair.at("allocations");
  const bool poly = config.method == Method::PolyCBF;
  const bool complete = !poly && pair.at("prefix_acceptance").at("complete_group") == true;
  const bool separate_capability = !poly && !config.static_capability_domain;
  std::vector<std::size_t> order;
  if (poly) for (std::size_t k = 0; k < allocations.size(); ++k) order.push_back(k);
  else for (const auto& k : pair.at("prefix_acceptance").at("allocation_order")) order.push_back(k.get<std::size_t>());
  if (!poly && !complete) for (std::size_t k = 0; k < order.size(); ++k)
    require(order[k] == k, "original_separate_group_allocation_order_changed");
  std::array<RowBuffer, 2> prefix;
  if (!poly) for (std::size_t i = 0; i < 2; ++i) for (const auto& value : rebuilt.used[i]) prefix[i].push(value);
  std::array<Polygon, 2> actual, support;
  Polygon temp;
  bool accepted = true, prior_groups_accepted = true;
  auto reset = [&] {
    for (std::size_t i = 0; i < 2; ++i) {
      feasible_polygon(rebuilt.raw[i], prefix[i], actual[i]);
      if (separate_capability) {
        RowBuffer capability;
        for (const auto& value : prefix[i]) if (value.family != "wall") capability.push(value);
        feasible_polygon(rebuilt.raw[i], capability, support[i]);
      } else support[i] = actual[i];
    }
    accepted = actual[0].size != 0 && actual[1].size != 0;
  };
  reset();
  for (std::size_t at = 0; at < order.size(); ++at) {
    if (!poly && !complete && at == ordinary && at != 0) {
      prior_groups_accepted = prior_groups_accepted && accepted;
      reset();
    }
    const auto k = order[at];
    const auto& evaluation = rebuilt.evaluations[k];
    const auto& allocation = allocations[k];
    const Vec2 margins = fixed_allocation_margin(config, evaluation, rebuilt.raw, k < ordinary);
    Vec2 capacities;
    for (std::size_t i = 0; i < 2; ++i) {
      capacities[i] = (support[i].size ? polygon_support(support[i], evaluation.gains[i]) :
        rebuilt.raw[i].support(evaluation.gains[i])) - margins[i];
      require(allocation.at(i == 0 ? "parallel_box_fallback_i" : "parallel_box_fallback_j") == (support[i].size == 0),
        "original_responsibility_prefix_fallback_not_reproduced");
    }
    require(same(capacities, allocation.at("capacity")), "original_responsibility_prefix_capacity_not_reproduced");
    auto interval = responsibility_interval(capacities[0], capacities[1], evaluation.drift);
    if (!support[0].size || !support[1].size || (!separate_capability && !accepted)) interval = {1.0, -1.0};
    require(same(Json::array({number(interval.lower), number(interval.upper)}), allocation.at("interval")),
      "original_responsibility_interval_drift_sign_or_prefix_mismatch");
    const double gamma = finite_number(allocation.at("gamma_i"), "recorded_gamma");
    if (config.capability_projection && pair.at("admitted") == true)
      require(interval.feasible() && gamma >= interval.lower && gamma <= interval.upper,
        "recorded_gamma_outside_original_feasible_interval");
    for (std::size_t i = 0; i < 2; ++i) {
      const AffineConstraint value{evaluation.gains[i], (i == 0 ? gamma : 1 - gamma) * evaluation.drift - margins[i], "", "vehicle"};
      clip_polygon(actual[i], value.normal, value.offset, temp); actual[i] = temp;
      if (separate_capability) {
        clip_polygon(support[i], value.normal, value.offset, temp); support[i] = temp;
      } else support[i] = actual[i];
      prefix[i].push(value);
    }
    accepted = accepted && interval.feasible() && actual[0].size != 0 && actual[1].size != 0;
  }
  require(pair.at("admitted") == (prior_groups_accepted && accepted), "original_complete_pair_prefix_admission_not_reproduced");
}

InputBox source_net_box(const ControllerConfig& config, const State& state,
                       MotionMode mode, std::size_t robot, const Gain& previous) {
  const Vec2 change{config.linear_slew_limit_mps2, config.angular_slew_limit_radps2};
  if (config.slew_aware_capture && (mode == MotionMode::YIELD_BRAKE ||
      mode == MotionMode::YIELD_REV_STOP || mode == MotionMode::YIELD_HOLD))
    return slew_capture_input_box(state, mode, config.drives[robot], config.stopping,
      previous[robot], change).box;
  return slew_viable_input_box(state, mode, config.drives[robot], config.stopping,
    previous[robot], change);
}

Rebuilt rebuild(const ControllerConfig& config, const Json& snapshot, const States& original,
                const States& evaluated, const Gain& previous, bool original_pass) {
  Rebuilt result;
  const std::array<Rectangle, 2> shapes{config.shapes[0], config.shapes[1]};
  const std::array<DriveParameters, 2> drives{config.drives[0], config.drives[1]};
  std::array<MotionMode, 2> modes;
  Boxes original_net;
  for (std::size_t i = 0; i < 2; ++i) {
    modes[i] = motion_mode(snapshot.at("effective_modes")[i].get<std::string>());
    require(snapshot.at("robots")[i].at("effective_mode") == snapshot.at("effective_modes")[i], "original_effective_mode_mismatch");
    original_net[i] = source_net_box(config, original[i], modes[i], i, previous);
    result.net[i] = source_net_box(config, evaluated[i], modes[i], i, previous);
    result.raw[i] = actuator_box_for_net(evaluated[i], result.net[i], drives[i]);
    std::map<std::string, AffineConstraint> available;
    std::set<std::string> required_labels;
    RowBuffer original_static_prefix;
    std::size_t wall_index = 0;
    const double margin = config.robustness.margin(result.raw[i], config.stopping.dt, config.braking.k2, 1.0);
    auto add = [&](AffineConstraint value, bool mandatory = true) {
      require(!available.count(value.label), "ambiguous_original_static_row_label");
      if (mandatory) {
        required_labels.insert(value.label);
        if (original_pass) original_static_prefix.push(value);
      }
      available.emplace(value.label, std::move(value));
    };
    for (const auto& wall : config.walls) {
      if (config.method == Method::PolyCBF) {
        auto linear = config.braking; linear.k1 = config.poly_k1;
        const auto e = braking_hocbf(polygon_wall_geometry(evaluated[i], wall, shapes[i], config.geometry.kappa,
          config.geometry.wall_clearance), evaluated[i], drives[i], linear);
        add({e.gains[0], e.drift, wall.label, "wall"});
        result.geometry.push_back({{"robot_id", i}, {"label", wall.label}, {"evaluation", evaluation_json(e)}});
      } else if (config.corner_wall_cbf) {
        const auto origin = corner_wall_constraints(original[i], drives[i], wall, shapes[i], config.geometry,
          config.braking, config.robustness.margin(actuator_box_for_net(original[i], original_net[i], drives[i]),
            config.stopping.dt, config.braking.k2, 1.0), config.wall_sampling, &original_net[i], config.four_vertex_wall_braking);
        const int active = origin.rows.size > (config.four_vertex_wall_braking ? 4U : 1U) ? 1 : 0;
        const auto current = corner_wall_constraints(evaluated[i], drives[i], wall, shapes[i], config.geometry,
          config.braking, margin, config.wall_sampling, &result.net[i], config.four_vertex_wall_braking, active);
        require(origin.rows.size == current.rows.size, "evaluation_changed_fixed_wall_activation");
        const std::size_t braking_rows = config.four_vertex_wall_braking ? 4 : 1;
        const auto end = config.sampled_separation ? braking_rows : current.rows.size;
        for (std::size_t k = config.sampled_wall_braking ? braking_rows : 0; k < end; ++k) {
          auto value = current.rows[k]; value.label = "wall:c" + std::to_string(wall_index++); add(value);
        }
        if (config.sampled_wall_braking && (current.minimum_h < 0 || current.minimum_psi < 0))
          add({{0, 0}, std::min(current.minimum_h / (config.stopping.dt * config.stopping.dt),
            current.minimum_psi / config.stopping.dt), wall.label + ":initial_braking", "wall"});
        Json e = Json::array();
        for (std::size_t k = 0; k < current.evaluation_count; ++k) e.push_back(evaluation_json(current.evaluations[k]));
        result.geometry.push_back({{"robot_id", i}, {"label", wall.label}, {"recorded_rem_activation", active}, {"evaluations", e}});
      } else {
        const auto geo = wall_geometry(evaluated[i], wall, shapes[i], config.geometry);
        const auto e = braking_hocbf(geo, evaluated[i], drives[i], config.braking);
        add({e.gains[0], e.drift - margin, wall.label, "wall"});
        if (config.enforce_parallel) {
          const auto original_geo = wall_geometry(original[i], wall, shapes[i], config.geometry);
          const auto origin = parallel_wall_constraints(original[i], drives[i], wall, original_geo, shapes[i],
            config.geometry, config.braking, config.parallel);
          if (origin.size) for (const auto& value : parallel_wall_constraints(evaluated[i], drives[i], wall, geo,
              shapes[i], config.geometry, config.braking, config.parallel, true)) add(value);
        }
        result.geometry.push_back({{"robot_id", i}, {"label", wall.label}, {"evaluation", evaluation_json(e)}});
      }
    }
    if (config.sampled_separation) for (const auto& wall : config.walls) {
      const auto certificate = wall_cycle_rows(evaluated[i], shapes[i], drives[i], wall,
        config.geometry.wall_clearance - config.wall_sampling.reserve, config.stopping.dt, result.net[i], config.source_yaw_error_rad);
      require(certificate.admissible && certificate.rows.size == 4, "evaluation_static_period_not_defined");
      result.wall_periods[i].push_back(certificate);
      auto allocation = certificate;
      if (config.sampled_wall_braking) {
        const auto endpoint = wall_endpoint_certificate(certificate, evaluated[i], shapes[i], drives[i],
          result.net[i], config.wall_sampling.reserve, config.braking,
          {config.source_position_error_m, config.source_yaw_error_rad});
        require(endpoint.admissible && endpoint.rows.size == 4, "evaluation_wall_endpoint_not_defined");
        result.wall_endpoints[i].push_back(endpoint);
        for (std::size_t k = 0; k < endpoint.rows.size; ++k) allocation.rows[k] = endpoint.rows[k].allocation_row;
      }
      // Reproduce static_period_rows on the original domain, before this
      // wall's retained rows are appended. Evaluation states keep that set.
      Polygon original_polygon;
      if (original_pass) feasible_polygon(result.raw[i], original_static_prefix, original_polygon);
      for (std::size_t k = 0; k < allocation.rows.size; ++k) {
        const auto& value = allocation.rows[k];
        const double offset = value.drift - margin;
        bool redundant = false;
        if (original_pass && original_polygon.size) {
          const double low = polygon_minimum(original_polygon, value.gains[0]);
          const double high = polygon_support(original_polygon, value.gains[0]);
          const double guard = 32 * std::numeric_limits<double>::epsilon() *
            (1 + std::abs(offset) + std::max(std::abs(low), std::abs(high)));
          redundant = low + offset >= guard;
        }
        if (!redundant)
          add({value.gains[0], offset, wall.label + ":cycle:" + std::to_string(k), "wall"}, original_pass);
      }
    }
    for (const auto& used : snapshot.at("robots")[i].at("rows")) {
      const auto saved = row(used);
      if (saved.family == "vehicle") continue;
      const auto found = available.find(saved.label);
      require(found != available.end() && found->second.family == saved.family, "unsupported_or_changed_static_row:" + saved.label);
      result.used[i].push_back(found->second); required_labels.erase(saved.label); available.erase(found);
    }
    require(required_labels.empty(), "original_snapshot_omits_mandatory_static_row");
  }
  const auto& saved_pairs = snapshot.at("pairs");
  require(saved_pairs.is_array() && saved_pairs.size() == 1 && saved_pairs[0].at("pair") == Json::array({0, 1}),
    "incomplete_original_pair_snapshot");
  const auto& pair = saved_pairs[0];
  const auto branch = pair.at("selected_branch").get<std::string>();
  const auto& accepted = pair.at("prefix_acceptance");
  std::size_t ordinary = 0;
  if (config.method == Method::PolyCBF) {
    require(branch == "poly_cbf", "unsupported_poly_original_branch");
    auto linear = config.braking; linear.k1 = config.poly_k1;
    result.evaluations.push_back(braking_hocbf(polygon_pair_geometry(evaluated[0], evaluated[1], shapes[0], shapes[1],
      config.geometry.kappa, config.geometry.pair_clearance), evaluated, drives, linear));
    ordinary = 1;
  } else {
    require(config.sampled_separation && config.pair_braking_continuation, "unsupported_full_without_period_and_endpoint");
    const auto input_axes = cycle_axes(original, shapes);
    FixedBuffer<Vec2, 6> candidates;
    for (const auto& axis : input_axes) candidates.push(axis);
    Vec2 lane_axis{};
    const bool straight_lane = config.preserve_straight_lane_separation &&
      NativeTaskPolicy(config).straight_lane_axis(0, 1, lane_axis);
    if (straight_lane) candidates.push(lane_axis);
    const auto& entries = snapshot.at("history_input_entries");
    if (snapshot.at("history_input_epoch") == snapshot.at("epoch_ns") && entries.size() == 1)
      candidates.push(entries[0].at("axis").get<Vec2>());
    bool found = false; Vec2 fixed_axis{};
    // Identify the original supplied axis by its complete stored certificate;
    // evaluation states cannot select or reorder the original candidates.
    for (const auto& axis : candidates) {
      const auto candidate = frozen_axis_cycle_rows(original, shapes, drives, axis,
        config.geometry.pair_clearance - config.pair_sampling_reserve, config.stopping.dt, original_net);
      if (same(period_json(candidate), pair.at("period_certificate"))) {
        fixed_axis = axis; found = true; break;
      }
    }
    require(found, "original_period_axis_or_coefficients_not_reproduced");
    require(dot(fixed_axis, Vec2{evaluated[1][0] - evaluated[0][0], evaluated[1][1] - evaluated[0][1]}) >= 0,
      "evaluation_reverses_original_pair_axis_orientation");
    result.period = frozen_axis_cycle_rows(evaluated, shapes, drives, fixed_axis,
      config.geometry.pair_clearance - config.pair_sampling_reserve, config.stopping.dt, result.net);
    result.endpoint = pair_endpoint_certificate(result.period, evaluated, shapes, drives, result.net,
      config.pair_sampling_reserve, config.braking,
      {config.source_position_error_m, config.source_yaw_error_rad});
    require(result.period.admissible && result.period.rows.size == 16 && result.endpoint.admissible && result.endpoint.rows.size == 16,
      "evaluation_pair_period_or_endpoint_not_defined");
    if (branch == "route_transverse") {
      require(straight_lane && config.nonrotating_braking_candidates,
        "unqualified_original_straight_route_separator");
      result.evaluations.push_back(fixed_direction_smooth_evaluation(evaluated, shapes, drives,
        config.geometry, config.braking, lane_axis));
    } else if (branch == "sat" || branch == "sat_recovery") {
      result.evaluations.push_back(braking_hocbf(pair_geometry(evaluated[0], evaluated[1], shapes[0], shapes[1], config.geometry),
        evaluated, drives, config.braking));
    } else if (branch == "normal" || branch == "tangent" || branch == "frozen_history" || branch.rfind("frozen_axis:", 0) == 0) {
      Vec2 ordinary_axis{};
      if (branch == "normal" || branch == "tangent") {
        const auto basis = active_wall_basis(original, shapes, config.walls.values.data(), config.walls.size,
          config.branch_activation_distance);
        require(basis.size == 2, "missing_original_nonrotating_wall_basis");
        ordinary_axis = basis[branch == "normal" ? 1 : 0];
      } else if (branch == "frozen_history") {
        require(entries.size() == 1 && pair.at("history_axis") == true, "unqualified_original_history_axis_branch");
        ordinary_axis = entries[0].at("axis").get<Vec2>();
      } else {
        const auto suffix = branch.substr(12);
        require(!suffix.empty() && suffix.find_first_not_of("0123456789") == std::string::npos,
          "unsupported_original_frozen_axis_label");
        const auto index = std::stoul(suffix);
        require(index < input_axes.size, "original_frozen_axis_index_unavailable"); ordinary_axis = input_axes[index];
      }
      const Vec2 original_delta{original[1][0] - original[0][0], original[1][1] - original[0][1]};
      if (dot(ordinary_axis, original_delta) < 0) { ordinary_axis[0] = -ordinary_axis[0]; ordinary_axis[1] = -ordinary_axis[1]; }
      require(dot(ordinary_axis, Vec2{evaluated[1][0] - evaluated[0][0], evaluated[1][1] - evaluated[0][1]}) >= 0,
        "evaluation_reverses_original_branch_axis_orientation");
      for (const auto& e : frozen_pair_vertex_branch(evaluated, shapes, drives, ordinary_axis,
          config.geometry.pair_clearance, config.braking)) result.evaluations.push_back(e);
    } else require(branch == "outside_radius", "unsupported_original_full_pair_branch:" + branch);
    ordinary = result.evaluations.size();
    require(accepted.at("ordinary_count") == ordinary, "original_ordinary_prefix_count_mismatch");
    for (std::size_t i = 0; i < 2; ++i)
      require(accepted.at("original_prefix_counts")[i] == result.used[i].size(), "original_complete_static_prefix_count_mismatch");
    const bool complete = accepted.at("complete_group");
    const auto& proofs = accepted.at("row_proofs");
    require(proofs.is_array() && proofs.size() == 16, "missing_original_complete_period_row_proofs");
    std::set<std::size_t> indices;
    std::size_t proof_index = 0;
    for (const auto& proof : proofs) {
      const auto k = proof.at("row_index").get<std::size_t>();
      require(k < 16 && k == proof_index++ && indices.insert(k).second && proof.at("corners") == Json(result.endpoint.rows[k].allocation_row.corners),
        "original_period_row_proof_identity_changed");
      if (complete || proof.at("redundant") == false)
        result.evaluations.push_back(period_evaluation(result.endpoint.rows[k].allocation_row));
    }
    if (original_pass) {
      require(same(period_json(result.period), pair.at("period_certificate")) &&
        same(endpoint_json(result.endpoint), pair.at("endpoint_certificate")), "original_period_or_endpoint_coefficients_changed");
      Json evaluated_rows = Json::array();
      for (const auto& e : result.evaluations) evaluated_rows.push_back(evaluation_json(e));
      require(same(evaluated_rows, pair.at("evaluations")), "original_complete_pair_evaluations_changed");
    }
  }
  const auto& allocations = pair.at("allocations");
  require(allocations.is_array() && allocations.size() == result.evaluations.size(), "incomplete_original_allocation_group");
  if (config.method == Method::Full) {
    const auto& order = accepted.at("allocation_order"); std::set<std::size_t> seen;
    require(order.is_array() && order.size() == allocations.size(), "incomplete_original_allocation_order");
    for (const auto& index : order) require(index.is_number_unsigned() || index.is_number_integer(), "untyped_original_allocation_order");
    for (const auto& index : order) require(index.get<std::size_t>() < allocations.size() &&
      seen.insert(index.get<std::size_t>()).second, "original_allocation_order_not_complete_permutation");
    for (std::size_t i = 0; i < 2; ++i) require(accepted.at("period_prefix_counts")[i] ==
      result.used[i].size() + (accepted.at("complete_group") == true ? 0 : ordinary), "original_period_prefix_count_mismatch");
  }
  if (original_pass) verify_allocation_domains(config, pair, result, ordinary);
  Json updated = pair, allocated = Json::array();
  for (std::size_t k = 0; k < allocations.size(); ++k) {
    const auto& e = result.evaluations[k]; const auto& allocation = allocations[k];
    const double gamma = finite_number(allocation.at("gamma_i"), "recorded_gamma");
    const Vec2 margin = fixed_allocation_margin(config, e, result.raw, k < ordinary);
    if (original_pass) require(same(margin, allocation.at("margins")), "original_fixed_allocation_margin_changed");
    Json local = allocation;
    for (std::size_t i = 0; i < 2; ++i) {
      const std::string side = i == 0 ? "i" : "j";
      AffineConstraint value{e.gains[i], (i == 0 ? gamma : 1 - gamma) * e.drift - margin[i],
        allocation.at("label_" + side), allocation.at("family_" + side)};
      require(value.family == "vehicle", "unsupported_allocated_row_family");
      if (config.method == Method::PolyCBF) value.label = "pair:0:1";
      if (original_pass) require(same(value.normal, allocation.at("raw_gain_" + side)) &&
        close(value.offset, finite_number(allocation.at("offset_" + side), "recorded_pair_offset")),
        "original_pair_allocation_A_b_changed");
      result.used[i].push_back(value); local["raw_gain_" + side] = value.normal; local["offset_" + side] = value.offset;
      require(std::isfinite(value.offset) && finite(value.normal), "nonfinite_fixed_gamma_rebuilt_row");
    }
    local["margins"] = margin; allocated.push_back(local);
  }
  updated["allocations"] = allocated;
  if (config.method == Method::Full) {
    updated["period_certificate"] = period_json(result.period); updated["endpoint_certificate"] = endpoint_json(result.endpoint);
    Json evaluations = Json::array(); for (const auto& e : result.evaluations) evaluations.push_back(evaluation_json(e));
    updated["evaluations"] = evaluations;
  }
  result.pairs.push_back(updated);
  return result;
}

void verify_original(const ControllerConfig& config, const Json& snapshot, const States& original,
                     const Rebuilt& rebuilt) {
  const double dt = config.stopping.dt, residual_tol = 2e-12 / (dt * dt), gap_tol = 1e-12;
  const double slope = config.braking.k1 > 0 ? config.braking.k1 :
    std::sqrt(2 * config.braking.eta * config.braking.a_eff) / (2 * std::sqrt(config.braking.epsilon_h));
  bool qualified = true;
  Gain controls;
  for (std::size_t i = 0; i < 2; ++i) {
    const auto& own = snapshot.at("robots")[i]; controls[i] = own.at("raw_control").get<Vec2>();
    require(finite(controls[i]) && same(net_acceleration(original[i], controls[i], config.drives[i]), own.at("net_control")),
      "original_raw_to_NET_not_reproduced");
    require(same(rebuilt.raw[i].lower, own.at("input_box_lower")) && same(rebuilt.raw[i].upper, own.at("input_box_upper")) &&
      same(rebuilt.net[i].lower, own.at("net_box_lower")) && same(rebuilt.net[i].upper, own.at("net_box_upper")),
      "original_input_box_not_reproduced");
    require(own.at("rows").size() == rebuilt.used[i].size(), "original_complete_A_b_row_count_changed");
    // QPResult reports min(0, all row residuals), including a positive domain.
    double minimum = 0;
    for (std::size_t k = 0; k < rebuilt.used[i].size(); ++k) {
      const auto saved = row(own.at("rows")[k]); const auto& actual = rebuilt.used[i][k];
      require(saved.label == actual.label && saved.family == actual.family && same(saved.normal, actual.normal) && close(saved.offset, actual.offset),
        "original_complete_A_b_changed:" + std::to_string(i) + ":" + std::to_string(k));
      minimum = std::min(minimum, actual.residual(controls[i]));
    }
    require(close(minimum, finite_number(own.at("minimum_residual"), "original_minimum_residual")),
      "original_minimum_residual_not_reproduced");
    if (own.at("tier") == 1) require(own.at("algebraic_feasible") ==
      (rebuilt.raw[i].contains(controls[i], 1e-8) && minimum >= -1e-8),
      "original_Tier1_algebraic_qualification_changed");
    bool local = own.at("tier") == 1 && own.at("maximum_slack") == 0 && rebuilt.raw[i].contains(controls[i], 2e-10) &&
      minimum >= -residual_tol && own.at("common_feasible") == true && own.at("static_support_nonempty") == true &&
      own.at("coverage_complete") == true;
    if (config.sampled_separation) {
      const double margin = config.robustness.margin(rebuilt.raw[i], dt, config.braking.k2, 1.0);
      for (const auto& certificate : rebuilt.wall_periods[i]) {
        local = local && certificate.minimum_cycle_lower_bound({controls[i], {0, 0}}) >= -gap_tol;
        for (const auto& value : certificate.rows) local = local && value.residual({controls[i], {0, 0}}) - margin >= -residual_tol;
      }
      for (const auto& endpoint : rebuilt.wall_endpoints[i]) {
        const auto lower = endpoint.minimum_endpoint_lower({controls[i], {0, 0}}, config.braking);
        local = local && lower[0] >= -gap_tol && lower[2] >= -(dt * residual_tol + gap_tol * slope);
        for (const auto& value : endpoint.rows)
          local = local && value.allocation_row.residual({controls[i], {0, 0}}) - margin >= -residual_tol;
      }
    }
    if (config.dispatch_delay_ns != 0 || config.execution_delay_ns != 0) local = false;
    qualified = qualified && local;
    require(own.at("terminal").is_object() && own.at("terminal").contains("finite_accepted") &&
      own.at("terminal").contains("reference_accepted") && own.at("terminal").contains("phase"), "missing_original_terminal_context");
    require(own.at("exact_hold_qualified") == false, "unsupported_offline_exact_HOLD_factor");
  }
  if (config.pair_braking_continuation) {
    const double margin = config.robustness.margin(rebuilt.raw[0], dt, config.braking.k2) +
      config.robustness.margin(rebuilt.raw[1], dt, config.braking.k2);
    const auto lower = rebuilt.endpoint.minimum_endpoint_lower(controls, config.braking);
    bool admitted = snapshot.at("pairs")[0].at("admitted") == true && rebuilt.period.admissible && rebuilt.endpoint.admissible &&
      rebuilt.period.minimum_cycle_lower_bound(controls) >= -gap_tol && lower[0] >= -gap_tol && lower[2] >= -(dt * residual_tol + gap_tol * slope);
    for (const auto& value : rebuilt.endpoint.rows) admitted = admitted && value.allocation_row.residual(controls) - margin >= -residual_tol;
    qualified = qualified && admitted;
  }
  if (!snapshot.at("task_fault").get<std::string>().empty()) qualified = false;
  require(snapshot.at("qualified") == qualified, "original_command_qualification_not_reproduced");
  for (const auto& own : snapshot.at("robots")) require(own.at("execution_qualified") == qualified, "original_fleet_qualification_changed");
  const auto period = static_cast<std::int64_t>(std::llround(dt * 1e9));
  const bool pending = qualified && config.pair_braking_continuation;
  require(snapshot.at("history_pending_epoch") == (pending ? snapshot.at("epoch_ns").get<std::int64_t>() + period : -1),
    "original_history_pending_epoch_changed");
  const auto& entries = snapshot.at("history_pending_entries");
  require(entries.is_array() && entries.size() == (pending ? 1U : 0U), "original_history_pending_entries_incomplete");
  if (pending) require(entries[0].at("pair") == Json::array({0, 1}) && same(entries[0].at("axis"), rebuilt.period.axis),
    "original_history_pending_axis_changed");
  const auto& prefix = snapshot.at("pairs")[0].at("prefix_acceptance");
  if (prefix.at("shared_witness_available") == true) {
    const auto witness = prefix.at("shared_raw_witness").get<Gain>();
    require(finite(witness[0]) && finite(witness[1]) &&
      prefix.at("witness_status") == static_cast<int>(WitnessResult::Status::Accepted), "invalid_original_shared_raw_witness");
    for (std::size_t i = 0; i < 2; ++i) {
      require(rebuilt.raw[i].contains(witness[i], 0), "original_shared_witness_outside_original_input_box");
      for (const auto& value : rebuilt.used[i])
        require(witness_row_satisfied(value, witness[i]), "original_shared_witness_does_not_satisfy_complete_rows");
    }
  }
}
}  // namespace

nlohmann::json constraint_snapshot_replay(const nlohmann::json& input) {
  Json output{{"accepted", false}, {"rebuild_only", true}, {"solve_performed", false}, {"context_matched", false},
    {"operation", "constraint_snapshot"}, {"physical_or_task_acceptance", false}};
  try {
    require(input.at("rebuild_only") == true, "constraint_snapshot_requires_rebuild_only");
    const auto config = config_from_json(input.at("config").dump());
    require(config.count == 2 && config.method != Method::ShapeAwareDMPC &&
      input.at("config").at("scenario").at("world").value("type", std::string("corridor")) == "corridor" &&
      config.obstacles.size == 0 && config.finite_faces.size == 0, "unsupported_rebuild_task_or_planner_category");
    const auto epoch = input.at("source_epoch_ns").get<std::int64_t>();
    const auto& snapshot = input.at("recorded_snapshot");
    require(epoch >= 0 && snapshot.at("epoch_ns") == epoch && snapshot.at("count") == 2 &&
      snapshot.at("configuration_version") == config.configuration_version && snapshot.at("source_states") == input.at("original_states") &&
      snapshot.at("robots").size() == 2 && snapshot.at("effective_modes").size() == 2 &&
      snapshot.at("effective_references").size() == 2 && snapshot.at("effective_priorities").size() == 2,
      "original_snapshot_model_epoch_or_source_mismatch");
    output["source_epoch_ns"] = epoch;
    output["configuration_version"] = config.configuration_version;
    const auto original = states(input.at("original_states")), evaluated = states(input.at("evaluation_states"));
    const auto previous = input.value("previous_applied", Gain{});
    if (config.acceleration_slew_enabled()) {
      require(input.contains("previous_applied"), "missing_original_actual_request_memory");
      for (std::size_t i = 0; i < 2; ++i) {
        const auto& own = snapshot.at("robots")[i];
        if (config.linear_slew_limit_mps2 > 0)
          require(close(previous[i][0], own.at("linear_slew_anchor")), "original_linear_request_memory_mismatch");
        if (config.angular_slew_limit_radps2 > 0)
          require(close(previous[i][1], own.at("angular_slew_anchor")), "original_angular_request_memory_mismatch");
      }
    }
    verify_history(input, config, snapshot, epoch);
    const auto original_rows = rebuild(config, snapshot, original, original, previous, true);
    verify_original(config, snapshot, original, original_rows);
    output["context_matched"] = true;
    const auto rebuilt = input.at("original_states") == input.at("evaluation_states") ? original_rows :
      rebuild(config, snapshot, original, evaluated, previous, false);
    Json robots = Json::array();
    for (std::size_t i = 0; i < 2; ++i) {
      Json rows = Json::array(); for (const auto& value : rebuilt.used[i]) rows.push_back(row_json(value));
      robots.push_back({{"robot_id", i}, {"rows", rows}, {"input_box_lower", rebuilt.raw[i].lower}, {"input_box_upper", rebuilt.raw[i].upper},
        {"net_box_lower", rebuilt.net[i].lower}, {"net_box_upper", rebuilt.net[i].upper},
        {"effective_mode", snapshot.at("robots")[i].at("effective_mode")}, {"terminal", snapshot.at("robots")[i].at("terminal")},
        {"recorded_raw_control", snapshot.at("robots")[i].at("raw_control")},
        {"recorded_execution_qualified", snapshot.at("robots")[i].at("execution_qualified")}});
    }
    output["robots"] = robots; output["pairs"] = rebuilt.pairs; output["geometry"] = rebuilt.geometry;
    output["geometry_units"] = {{"h", "m"}, {"hdot", "m/s"}, {"psi1", "m/s"}, {"lf2", "m/s^2"},
      {"drift", "m/s^2"}, {"required_acceleration", "m/s^2"}};
    output["recorded_history_input_entries"] = snapshot.at("history_input_entries");
    output["recorded_effective_references"] = snapshot.at("effective_references");
    output["recorded_effective_priorities"] = snapshot.at("effective_priorities");
    output["recorded_qualified"] = snapshot.at("qualified"); output["original_qualification_verified"] = true;
    output["accepted"] = true; output["reason"] = "original_complete_rows_rebuilt_with_fixed_context";
  } catch (const std::exception& error) {
    output["reason"] = error.what();
  }
  return output;
}
}  // namespace amr_control_core
