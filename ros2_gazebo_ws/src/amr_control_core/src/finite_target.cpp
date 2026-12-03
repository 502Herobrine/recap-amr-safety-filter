#include "amr_control_core/finite_target.hpp"

#include <charconv>
#include <string_view>

namespace amr_control_core {
namespace {
using Reason = FiniteTargetReason;
constexpr double infinity = std::numeric_limits<double>::infinity();

struct WallJet {
  const Wall* wall = nullptr;
  const AffineConstraint* row = nullptr;
  std::size_t wall_index = 0;
  int corner = 0;
  double h = 0.0, hdot = 0.0, lf2 = 0.0;
  Vec2 raw_gain{};
};
struct NegativeJet {
  const WallJet* jet = nullptr;
  double original_stop_residual = 0.0;
  double support = 0.0, curvature = 0.0, goal = 0.0;
};

std::array<Vec2, 4> box_vertices(const InputBox& box) noexcept {
  return {{{box.lower[0], box.lower[1]}, {box.upper[0], box.lower[1]},
           {box.upper[0], box.upper[1]}, {box.lower[0], box.upper[1]}}};
}
double polygon_tolerance(const AffineConstraint& row, const InputBox& box) noexcept {
  const double magnitude = std::max({std::abs(box.lower[0]), std::abs(box.lower[1]),
                                     std::abs(box.upper[0]), std::abs(box.upper[1])});
  return 2e-13 * (1 + std::abs(row.offset) + std::hypot(row.normal[0], row.normal[1]) * magnitude);
}
bool canonical_corner_label(const std::string& label, std::size_t& index) noexcept {
  constexpr std::string_view prefix = "wall:c";
  if (label.size() <= prefix.size() || std::string_view(label).substr(0, prefix.size()) != prefix) return false;
  const char* first = label.data() + prefix.size();
  const char* last = label.data() + label.size();
  const auto parsed = std::from_chars(first, last, index);
  if (parsed.ec != std::errc{} || parsed.ptr != last || (last - first > 1 && *first == '0')) return false;
  return true;
}
bool binding_matches(const AffineConstraint& actual, const AffineConstraint& expected,
                     const InputBox& box) noexcept {
  const Vec2 difference{actual.normal[0] - expected.normal[0], actual.normal[1] - expected.normal[1]};
  double maximum = 0.0;
  for (const auto& vertex : box_vertices(box))
    maximum = std::max(maximum, std::abs(dot(vertex, difference) + actual.offset - expected.offset));
  return maximum <= polygon_tolerance(actual, box);
}
bool running_member(const Vec2& value, MotionMode mode, const StoppingParameters& stop) noexcept {
  const double low = mode == MotionMode::CRUISE ? 0.0 : stop.v_min;
  const double high = mode == MotionMode::CRUISE ? stop.v_max : 0.0;
  const double angular = mode == MotionMode::CRUISE ? stop.omega_max : stop.omega_max_reverse;
  return finite(value) && low <= value[0] && value[0] <= high && std::abs(value[1]) <= angular;
}
}  // namespace

const char* finite_target_reason(FiniteTargetReason reason) noexcept {
  switch (reason) {
    case Reason::Accepted: return "complete_original_domain_soft_nominal_accepted";
    case Reason::UnsupportedModel: return "unsupported_controller_drive_barrier_or_residual_model";
    case Reason::InvalidObservation: return "original_candidate_observation_or_epoch_mismatch";
    case Reason::RequestNotStop: return "request_not_original_stop_mode";
    case Reason::CandidateNotRunning: return "candidate_not_original_compatible_running_mode";
    case Reason::StopNotSingleton: return "original_two_channel_stop_not_singleton_exact_capture";
    case Reason::OriginalStaticStillAccepts: return "original_static_stop_precheck_still_accepts";
    case Reason::MissingCoverage: return "complete_original_entity_period_endpoint_or_history_coverage_missing";
    case Reason::CandidateNotAccepted: return "original_complete_running_candidate_not_accepted";
    case Reason::CornerGroupMissing: return "original_complete_corner_group_missing";
    case Reason::CornerGroupNotBound: return "original_complete_corner_group_not_bound_to_frozen_jets";
    case Reason::CornerRowsUnbound: return "original_complete_corner_group_has_unbound_rows";
    case Reason::NegativeSourceNotBound: return "original_negative_corner_source_not_bound";
    case Reason::NegativeCornerDoesNotExcludeStop: return "negative_corner_does_not_exclude_original_exact_stop";
    case Reason::NoNegativeCorner: return "no_negative_original_wall_corner";
    case Reason::MetricDirectionUndefined: return "original_raw_metric_direction_not_defined";
    case Reason::NonfiniteRayHalfspace: return "nonfinite_original_ray_halfspace";
    case Reason::ConstantRayHalfspace: return "constant_original_ray_halfspace";
    case Reason::EmptyOrUnboundedRay: return "complete_original_soft_ray_empty_or_unbounded";
    case Reason::NoCommonInwardDirection: return "negative_original_corners_have_no_common_inward_direction";
    case Reason::SurrogateBranchNotEstablished: return "strict_concave_increasing_original_surrogate_branch_not_established";
    case Reason::SurrogateGoalUnreachable: return "original_surrogate_goal_above_complete_ray_or_peak";
    case Reason::RootGateFailed: return "first_binary64_root_failed_original_surrogate_gate";
    case Reason::CombinedTargetOutsideRay: return "combined_soft_target_outside_complete_original_ray";
    case Reason::AdjacentOutsideRay: return "adjacent_binary64_soft_ray_value_outside_original_domain";
    case Reason::AdjacentGateFailed: return "adjacent_binary64_soft_ray_value_failed_original_surrogate_gate";
    case Reason::NominalOutsideBox: return "soft_nominal_not_original_raw_and_net_box_member";
    case Reason::NominalOutsideRows: return "soft_nominal_not_member_of_every_original_hard_row";
    case Reason::ReferenceOutsideRunningMode: return "soft_reference_or_endpoint_not_original_running_mode_member";
    case Reason::ClfRejected: return "matched_soft_nominal_failed_original_clf";
  }
  return "unknown_finite_target_rejection";
}

double finite_target_surrogate(double z, double h, double hdot, const BrakingParameters& braking, double dt) {
  const double endpoint_speed = 2 * (z - h) / dt - hdot;
  return (alpha_brk_prime(z, braking) + braking.k2 - 1 / dt) * endpoint_speed +
    braking.k2 * alpha_brk(z, braking);
}
double finite_target_surrogate_prime(double z, double h, double hdot, const BrakingParameters& braking, double dt) {
  const double p = 2 / dt, k = braking.k2 - 1 / dt;
  const double coefficient = std::sqrt(braking.eta * braking.a_eff / 2);
  const double chi = p * (braking.epsilon_h + h) + hdot, y = std::sqrt(z + braking.epsilon_h);
  return coefficient * ((p + 2 * braking.k2) / (2 * y) + chi / (2 * std::pow(y, 3.0))) + p * k;
}
Reason finite_target_first_root(double base, double maximum, double h, double hdot, double goal,
                               const BrakingParameters& braking, double dt, FiniteTargetRoot& result) {
  const double chi = 2 * (braking.epsilon_h + h) / dt + hdot;
  if (!std::isfinite(base) || !std::isfinite(maximum) || !std::isfinite(h) || !std::isfinite(hdot) ||
      !std::isfinite(goal) || !std::isfinite(dt) || !(dt > 0) || !(0 <= base && base <= maximum) ||
      chi < 0 || braking.k2 - 1 / dt >= 0 ||
      finite_target_surrogate_prime(base, h, hdot, braking, dt) <= 0)
    return Reason::SurrogateBranchNotEstablished;
  double peak = maximum;
  result.base_h = base; result.maximum_h = maximum; result.peak_bracket = {maximum, maximum}; result.goal = goal;
  if (finite_target_surrogate_prime(maximum, h, hdot, braking, dt) < 0) {
    double low = base, high = maximum;
    for (;;) {
      const double middle = low + (high - low) / 2;
      if (!(low < middle && middle < high)) break;
      if (finite_target_surrogate_prime(middle, h, hdot, braking, dt) > 0) low = middle;
      else high = middle;
    }
    peak = low; result.peak_bracket = {low, high};
  }
  if (finite_target_surrogate(peak, h, hdot, braking, dt) < goal) return Reason::SurrogateGoalUnreachable;
  double low = base, high = peak;
  if (finite_target_surrogate(base, h, hdot, braking, dt) >= goal) high = base;
  else for (;;) {
    const double middle = low + (high - low) / 2;
    if (!(low < middle && middle < high)) break;
    if (finite_target_surrogate(middle, h, hdot, braking, dt) < goal) low = middle;
    else high = middle;
  }
  result.h_target = high; result.root_bracket = {low, high};
  result.residual_bracket = {finite_target_surrogate(low, h, hdot, braking, dt),
                             finite_target_surrogate(high, h, hdot, braking, dt)};
  result.derivative = finite_target_surrogate_prime(high, h, hdot, braking, dt);
  if (result.derivative <= 0 || result.residual_bracket[1] < goal) return Reason::RootGateFailed;
  return Reason::Accepted;
}

struct FiniteTargetWorkspace::Scratch {
  FiniteTargetResult result{};
  FixedBuffer<WallJet, kMaximumFiniteWallJets> original_jets{}, candidate_jets{};
  FixedBuffer<NegativeJet, kMaximumFiniteWallJets> negative{};
  FixedBuffer<std::size_t, kMaxStaticEntities> active_walls{};
  std::array<const AffineConstraint*, kMaxRows> corner_rows{};
  RowBuffer static_rows{};
  Polygon polygon{};
  Scratch() {
    for (auto& row : static_rows.values) { row.label.reserve(128); row.family.reserve(16); }
  }
  Reason wall_jets(const ControllerConfig& config, const FleetInput& input, const StepResult& snapshot,
                  std::size_t index, FixedBuffer<WallJet, kMaximumFiniteWallJets>& jets) {
    jets.clear(); active_walls.clear(); corner_rows.fill(nullptr);
    std::size_t actual_count = 0;
    for (const auto& row : snapshot.robots[index].rows) {
      if (row.family != "wall" || row.label.compare(0, 6, "wall:c") != 0) continue;
      std::size_t ordinal = 0;
      if (!canonical_corner_label(row.label, ordinal) || ordinal >= corner_rows.size() || corner_rows[ordinal])
        return Reason::CornerRowsUnbound;
      corner_rows[ordinal] = &row; ++actual_count;
    }
    for (std::size_t j = 0; j < config.walls.size; ++j) {
      bool replaced = false;
      for (auto& existing : active_walls) if (config.walls[existing].label == config.walls[j].label) {
        existing = j; replaced = true; break;
      }
      if (!replaced) active_walls.push(j);
    }
    const auto& state = input.states[index]; const auto& drive = config.drives[index];
    const auto& shape = config.shapes[index]; const auto& raw_box = snapshot.robots[index].input_box;
    const auto net_box = net_input_box(state, input.modes[index], drive, config.stopping);
    const double margin = config.robustness.margin(raw_box, config.stopping.dt, config.braking.k2, 1.0);
    std::size_t offset = 0;
    for (const auto j : active_walls) {
      const auto& wall = config.walls[j];
      const auto group = corner_wall_constraints(state, drive, wall, shape, config.geometry, config.braking,
        margin, config.wall_sampling, &net_box, config.four_vertex_wall_braking);
      const auto published = wall_corner_row_range(group, config.sampled_separation, config.sampled_wall_braking);
      for (std::size_t position = published.first; position < published.second; ++position) {
        const auto ordinal = offset + position - published.first;
        if (ordinal >= corner_rows.size() || !corner_rows[ordinal]) return Reason::CornerGroupMissing;
        const auto* actual = corner_rows[ordinal];
        if (!binding_matches(*actual, group.rows[position], raw_box)) return Reason::CornerGroupNotBound;
        if (position < group.evaluation_count) {
          const auto& evaluation = group.evaluations[position];
          jets.push({&wall, actual, j, config.four_vertex_wall_braking ? static_cast<int>(position) : -1,
                     evaluation.h, evaluation.hdot, evaluation.lf2, evaluation.gains[0]});
        }
      }
      offset += published.second - published.first;
    }
    return offset == actual_count ? Reason::Accepted : Reason::CornerRowsUnbound;
  }
  Reason ray_interval(const InputBox& box, const RowBuffer& rows, const Vec2& raw0, const Vec2& raw_direction,
                      const InputBox& net_box, const Vec2& net0, const Vec2& direction) {
    double lower = 0.0, upper = infinity;
    result.lower_source = {RayBoundFamily::NonnegativeLambda, 0}; result.upper_source = {RayBoundFamily::None, 0};
    auto intersect = [&](RayBoundSource source, double intercept, double slope) {
      if (!std::isfinite(intercept) || !std::isfinite(slope)) return Reason::NonfiniteRayHalfspace;
      if (slope > 0 && -intercept / slope > lower) { lower = -intercept / slope; result.lower_source = source; }
      else if (slope < 0 && -intercept / slope < upper) { upper = -intercept / slope; result.upper_source = source; }
      else if (slope == 0 && intercept < 0) return Reason::ConstantRayHalfspace;
      return Reason::Accepted;
    };
    for (std::size_t j = 0; j < 2; ++j) {
      const std::array<RayBoundSource, 4> sources{{{RayBoundFamily::RawLower, j}, {RayBoundFamily::RawUpper, j},
                                                  {RayBoundFamily::NetLower, j}, {RayBoundFamily::NetUpper, j}}};
      const std::array<double, 4> intercepts{raw0[j] - box.lower[j], box.upper[j] - raw0[j],
                                             net0[j] - net_box.lower[j], net_box.upper[j] - net0[j]};
      const std::array<double, 4> slopes{raw_direction[j], -raw_direction[j], direction[j], -direction[j]};
      for (std::size_t k = 0; k < 4; ++k) { const auto reason = intersect(sources[k], intercepts[k], slopes[k]); if (reason != Reason::Accepted) return reason; }
    }
    for (std::size_t j = 0; j < rows.size; ++j) {
      const auto reason = intersect({RayBoundFamily::Row, j}, rows[j].residual(raw0), dot(rows[j].normal, raw_direction));
      if (reason != Reason::Accepted) return reason;
    }
    result.lambda_interval = {lower, upper};
    return lower <= upper && std::isfinite(upper) ? Reason::Accepted : Reason::EmptyOrUnboundedRay;
  }
  bool combined_checks(double lambda, const BrakingParameters& braking, double dt,
                       FixedBuffer<FiniteTargetCheck, kMaximumFiniteWallJets>& checks) {
    checks.clear(); bool all = true;
    for (const auto& item : negative) {
      const auto& jet = *item.jet;
      const double z = jet.h + jet.hdot * dt / 2 + (item.curvature + item.support * lambda) * (dt * dt) / 2;
      const double residual = finite_target_surrogate(z, jet.h, jet.hdot, braking, dt);
      const double derivative = finite_target_surrogate_prime(z, jet.h, jet.hdot, braking, dt);
      const bool passed = z >= std::max(0.0, -jet.h) && residual >= item.goal && derivative > 0;
      checks.push({jet.wall_index, jet.corner, z, residual, item.goal, derivative, passed}); all = all && passed;
    }
    return all;
  }
};

FiniteTargetWorkspace::FiniteTargetWorkspace() : scratch_(std::make_unique<Scratch>()) {}
FiniteTargetWorkspace::~FiniteTargetWorkspace() = default;
const FiniteTargetResult& FiniteTargetWorkspace::propose(
  const ControllerConfig& config, const FleetInput& original_input, const FleetInput& candidate_input,
  const StepResult& original, const StepResult& candidate, std::size_t index, const FiniteTargetContext& context) {
  auto& scratch = *scratch_; auto& record = scratch.result;
  record.attempted = true; record.accepted = false; record.reason = Reason::UnsupportedModel;
  record.roots.clear(); record.first_checks.clear(); record.adjacent_checks.clear(); record.combined_checks.clear();
  record.adjacent_mapping_used = record.adjacent_attempted = false;
  record.lambda = record.first_root_mapped_lambda = record.adjacent_upper_lambda = 0.0;
  record.anchor_wall = record.complete_row_count = 0; record.anchor_corner = 0;
  record.direction = record.lambda_interval = record.raw_weights = record.nominal_net =
    record.nominal_raw = record.reference = {};
  record.lower_source = record.upper_source = {};
  record.minimum_original_row_residual = record.clf_residual = 0.0;
  auto reject = [&](Reason reason) -> const FiniteTargetResult& { record.reason = reason; return record; };
  if (config.method != Method::Full || config.braking.k1 > 0 || !config.corner_wall_cbf ||
      !config.sampled_separation || !config.pair_braking_continuation)
    return reject(Reason::UnsupportedModel);
  for (std::size_t i = 0; i < config.count; ++i)
    if (config.drives[i].residual_v_bound != 0.0 || config.drives[i].residual_omega_bound != 0.0)
      return reject(Reason::UnsupportedModel);
  if (index >= config.count || original_input.count != config.count || candidate_input.count != config.count ||
      original.count != config.count || candidate.count != config.count ||
      original_input.epoch_ns != candidate_input.epoch_ns || original.epoch_ns != original_input.epoch_ns ||
      candidate.epoch_ns != candidate_input.epoch_ns)
    return reject(Reason::InvalidObservation);
  for (std::size_t i = 0; i < config.count; ++i)
    if (!finite(original_input.states[i]) || original_input.states[i] != candidate_input.states[i])
      return reject(Reason::InvalidObservation);
  const auto requested_mode = original_input.modes[index], candidate_mode = candidate_input.modes[index];
  if (requested_mode != MotionMode::YIELD_BRAKE && requested_mode != MotionMode::YIELD_REV_STOP)
    return reject(Reason::RequestNotStop);
  if (candidate_mode != (requested_mode == MotionMode::YIELD_BRAKE ? MotionMode::CRUISE : MotionMode::YIELD_REV_CRUISE))
    return reject(Reason::CandidateNotRunning);
  const auto& state = original_input.states[index]; const auto& drive = config.drives[index];
  const double dt = config.stopping.dt;
  const Vec2 net0{-state[3] / dt, -state[4] / dt}, raw0 = raw_control(state, net0, drive);
  const auto stop_net_box = net_input_box(state, requested_mode, drive, config.stopping);
  const auto& original_raw_box = original.robots[index].input_box;
  if (stop_net_box.lower != stop_net_box.upper || stop_net_box.lower != net0 ||
      original_raw_box.lower != original_raw_box.upper || original_raw_box.lower != raw0)
    return reject(Reason::StopNotSingleton);
  scratch.static_rows.clear();
  for (const auto& row : original.robots[index].rows)
    if (row.family == "wall" || row.family == "parallel") scratch.static_rows.push(row);
  feasible_polygon(original_raw_box, scratch.static_rows, scratch.polygon);
  if (scratch.polygon.size) return reject(Reason::OriginalStaticStillAccepts);
  if (!context.history_initial_or_accepted || !candidate.history_context_accepted ||
      (candidate.history_status != "initial" && candidate.history_status != "accepted_previous_epoch") ||
      !context.all_static_periods_admitted ||
      candidate.pairs.size != config.count * (config.count - 1) / 2)
    return reject(Reason::MissingCoverage);
  std::array<std::array<bool, kMaxRobots>, kMaxRobots> pairs{};
  for (const auto& pair : candidate.pairs) {
    if (pair.first >= pair.second || pair.second >= config.count || pairs[pair.first][pair.second] ||
        !pair.endpoint.admissible || pair.endpoint.rows.size != 16 || pair.period.rows.size != 16)
      return reject(Reason::MissingCoverage);
    pairs[pair.first][pair.second] = true;
    if (!pair.admitted || !pair.period.admissible) return reject(Reason::CandidateNotAccepted);
  }
  for (std::size_t i = 0; i < config.count; ++i) {
    if (!candidate.robots[i].coverage_complete) return reject(Reason::MissingCoverage);
    feasible_polygon(candidate.robots[i].input_box, candidate.robots[i].rows, scratch.polygon);
    if (!scratch.polygon.size) return reject(Reason::CandidateNotAccepted);
  }
  auto reason = scratch.wall_jets(config, original_input, original, index, scratch.original_jets);
  if (reason != Reason::Accepted) return reject(reason);
  reason = scratch.wall_jets(config, candidate_input, candidate, index, scratch.candidate_jets);
  if (reason != Reason::Accepted) return reject(reason);
  scratch.negative.clear();
  const NegativeJet* anchor = nullptr;
  for (const auto& jet : scratch.candidate_jets) {
    const WallJet* source = nullptr;
    for (const auto& item : scratch.original_jets)
      if (jet.wall->label == item.wall->label && jet.corner == item.corner) { source = &item; break; }
    if (!source || source->h != jet.h) return reject(Reason::NegativeSourceNotBound);
    if (jet.h >= 0) continue;
    const double residual = source->row->residual(raw0);
    if (residual >= -polygon_tolerance(*source->row, original_raw_box)) return reject(Reason::NegativeCornerDoesNotExcludeStop);
    const auto& negative = scratch.negative.push({&jet, residual, 0.0, 0.0, 0.0});
    if (!anchor || negative.original_stop_residual < anchor->original_stop_residual ||
        (negative.original_stop_residual == anchor->original_stop_residual &&
         (jet.wall->label < anchor->jet->wall->label ||
          (jet.wall->label == anchor->jet->wall->label && jet.corner < anchor->jet->corner)))) anchor = &negative;
  }
  if (!anchor) return reject(Reason::NoNegativeCorner);
  const auto gains = drive.gains(); const auto& weights = config.qp.control_weights;
  const Vec2 gradient{anchor->jet->row->normal[0] / gains[0], anchor->jet->row->normal[1] / gains[1]};
  const Vec2 inverse_metric{gains[0] * gains[0] * gradient[0] / weights[0],
                            gains[1] * gains[1] * gradient[1] / weights[1]};
  const double denominator = dot(gradient, inverse_metric);
  if (!std::isfinite(denominator) || denominator <= 0) return reject(Reason::MetricDirectionUndefined);
  const Vec2 direction{inverse_metric[0] / denominator, inverse_metric[1] / denominator};
  const Vec2 raw_direction{direction[0] / gains[0], direction[1] / gains[1]};
  const auto net_box = net_input_box(state, candidate_mode, drive, config.stopping);
  record.anchor_wall = anchor->jet->wall_index; record.anchor_corner = anchor->jet->corner;
  record.direction = direction; record.raw_weights = weights; record.complete_row_count = candidate.robots[index].rows.size;
  reason = scratch.ray_interval(candidate.robots[index].input_box, candidate.robots[index].rows, raw0,
                                raw_direction, net_box, net0, direction);
  if (reason != Reason::Accepted) return reject(reason);
  double lambda = 0.0;
  for (auto& item : scratch.negative) {
    const auto& jet = *item.jet;
    const Vec2 g{jet.row->normal[0] / gains[0], jet.row->normal[1] / gains[1]};
    item.support = dot(g, direction);
    if (!std::isfinite(item.support) || item.support <= 0) return reject(Reason::NoCommonInwardDirection);
    item.curvature = jet.lf2 - dot(g, damping(state, drive));
    item.goal = std::max(-item.original_stop_residual, config.qp.feasibility_tolerance);
    const double maximum = jet.h + jet.hdot * dt / 2 +
      (item.curvature + item.support * record.lambda_interval[1]) * (dt * dt) / 2;
    FiniteTargetRoot root; root.wall = jet.wall_index; root.corner = jet.corner;
    reason = finite_target_first_root(std::max(0.0, -jet.h), maximum, jet.h, jet.hdot, item.goal, config.braking, dt, root);
    if (reason != Reason::Accepted) return reject(reason);
    const double requirement = 2 * (root.h_target - jet.h - jet.hdot * dt / 2) / (dt * dt) - item.curvature;
    lambda = std::max(lambda, requirement / item.support); record.roots.push(root);
  }
  const auto inside_ray = [&](double value) { return record.lambda_interval[0] <= value && value <= record.lambda_interval[1]; };
  if (!inside_ray(lambda)) return reject(Reason::CombinedTargetOutsideRay);
  record.first_root_mapped_lambda = lambda;
  if (!scratch.combined_checks(lambda, config.braking, dt, record.first_checks)) {
    record.adjacent_attempted = true; record.adjacent_upper_lambda = std::nextafter(lambda, infinity);
    if (!inside_ray(record.adjacent_upper_lambda)) return reject(Reason::AdjacentOutsideRay);
    if (!scratch.combined_checks(record.adjacent_upper_lambda, config.braking, dt, record.adjacent_checks))
      return reject(Reason::AdjacentGateFailed);
    lambda = record.adjacent_upper_lambda; record.adjacent_mapping_used = true;
    record.combined_checks = record.adjacent_checks;
  } else record.combined_checks = record.first_checks;
  record.lambda = lambda;
  record.nominal_net = {net0[0] + lambda * direction[0], net0[1] + lambda * direction[1]};
  record.nominal_raw = raw_control(state, record.nominal_net, drive);
  record.reference = {dt * lambda * direction[0], dt * lambda * direction[1]};
  if (!candidate.robots[index].input_box.contains(record.nominal_raw, 0.0) || !net_box.contains(record.nominal_net, 0.0))
    return reject(Reason::NominalOutsideBox);
  record.minimum_original_row_residual = infinity;
  for (const auto& row : candidate.robots[index].rows)
    record.minimum_original_row_residual = std::min(record.minimum_original_row_residual, row.residual(record.nominal_raw));
  if (record.minimum_original_row_residual < 0) return reject(Reason::NominalOutsideRows);
  const Vec2 endpoint{state[3] + dt * record.nominal_net[0], state[4] + dt * record.nominal_net[1]};
  if (!running_member(record.reference, candidate_mode, config.stopping) || !running_member(endpoint, candidate_mode, config.stopping))
    return reject(Reason::ReferenceOutsideRunningMode);
  const Vec2 error{state[3] - record.reference[0], state[4] - record.reference[1]};
  record.clf_residual = dot(error, record.nominal_net) + dot(error, error) / 2;
  if (record.clf_residual > 0) return reject(Reason::ClfRejected);
  record.accepted = true; record.reason = Reason::Accepted; return record;
}

}  // namespace amr_control_core
