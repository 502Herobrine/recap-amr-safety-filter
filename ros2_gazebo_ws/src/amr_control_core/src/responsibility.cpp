#include "amr_control_core/responsibility.hpp"
#include "amr_control_core/exact_hold.hpp"

#include <numeric>

namespace amr_control_core {
namespace {
constexpr std::size_t kMaxJointRows = 4 * kMaxRows + 2 * kMaxGroupRows;
constexpr std::size_t kMaxLPConstraints = kMaxJointRows + 8;
using Vec4 = std::array<double, 4>;
double gain_residual_margin(const Vec2& gain, const Vec2& scale, const Vec2& residual) noexcept {
  return std::abs(gain[0] / scale[0]) * residual[0] + std::abs(gain[1] / scale[1]) * residual[1];
}
double raw_amplitude(const Gain& input) noexcept {
  return std::max({std::abs(input[0][0]), std::abs(input[0][1]), std::abs(input[1][0]), std::abs(input[1][1])});
}
}  // namespace

Vec2 circulation_direction(const Vec2& first, const Vec2& second, double h,
                           double gain, double beta, bool passable) {
  if (!finite(first) || !finite(second) || !std::isfinite(h) || !std::isfinite(gain) ||
      !std::isfinite(beta) || gain < 0.0 || beta < 0.0)
    throw std::invalid_argument("Invalid position tangential circulation input");
  const Vec2 delta{first[0] - second[0], first[1] - second[1]};
  const double distance = std::hypot(delta[0], delta[1]);
  if (!passable || distance == 0.0) return {};
  const double amplitude = gain * std::exp(-beta * h * h) / distance;
  return {-amplitude * delta[1], amplitude * delta[0]};
}

double RobustnessBounds::margin(const InputBox& box, double dt, double fixed_k2, double share) const {
  if (fixed_k2 != k2 || !std::isfinite(dt) || dt <= 0.0 || share <= 0.0 || share > 1.0)
    throw std::invalid_argument("Fixed robustness gain/sample/share mismatch");
  return gain_error[0] * std::max(std::abs(box.lower[0]), std::abs(box.upper[0])) +
    gain_error[1] * std::max(std::abs(box.lower[1]), std::abs(box.upper[1])) +
    share * drift_error + share * temporal_lipschitz * dt;
}
double ResponsibilityInterval::project(double priority) const {
  if (!feasible() || !std::isfinite(priority)) throw std::invalid_argument("Cannot project responsibility interval");
  return std::clamp(priority, lower, upper);
}
ResponsibilityInterval responsibility_interval(double ci, double cj, double drift) {
  if (!std::isfinite(ci) || !std::isfinite(cj) || !std::isfinite(drift))
    throw std::invalid_argument("Responsibility coefficients must be finite");
  if (drift < 0.0) return {1.0 + cj / drift, -ci / drift};
  if (drift > 0.0) return {-ci / drift, 1.0 + cj / drift};
  if (std::min(ci, cj) >= 0.0)
    return {-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
  return {1.0, -1.0};
}
bool witness_row_satisfied(const AffineConstraint& row, const Vec2& control) noexcept {
  const double scale = 1.0 + std::abs(row.offset) + std::hypot(row.normal[0], row.normal[1]) *
    std::max(std::abs(control[0]), std::abs(control[1]));
  return row.residual(control) >= -2e-13 * scale;
}

struct ResponsibilityAllocator::Workspace {
  Polygon actual_i{}, actual_j{}, support_i{}, support_j{}, temp{};
  std::array<Vec4, kMaxJointRows> matrix{};
  std::array<double, kMaxJointRows> offset{}, scales{};
  std::array<Vec2, kMaxGroupRows> margins{};
  // Five variables: four shifted raw controls and nonnegative normalized room.
  // Two-phase simplex stores every original inequality, including exact D=0.
  std::array<std::array<double, 7>, kMaxLPConstraints + 2> tableau{};
  std::array<int, kMaxLPConstraints> basic{};
  std::array<int, 6> nonbasic{};
  std::size_t m = 0, n = 5;
  static constexpr double epsilon = 2e-14;

  void pivot(std::size_t row, std::size_t col) noexcept {
    const double inverse = 1.0 / tableau[row][col];
    for (std::size_t i = 0; i < m + 2; ++i) if (i != row)
      for (std::size_t j = 0; j < n + 2; ++j) if (j != col)
        tableau[i][j] -= tableau[row][j] * tableau[i][col] * inverse;
    for (std::size_t j = 0; j < n + 2; ++j) if (j != col) tableau[row][j] *= inverse;
    for (std::size_t i = 0; i < m + 2; ++i) if (i != row) tableau[i][col] *= -inverse;
    tableau[row][col] = inverse;
    std::swap(basic[row], nonbasic[col]);
  }
  bool simplex(int phase) noexcept {
    const std::size_t objective = phase == 1 ? m + 1 : m;
    for (std::size_t iteration = 0; iteration < 20000; ++iteration) {
      std::size_t col = n + 1;
      for (std::size_t j = 0; j <= n; ++j) {
        if (phase == 2 && nonbasic[j] == -1) continue;
        if (col == n + 1 || tableau[objective][j] < tableau[objective][col] - epsilon ||
            (std::abs(tableau[objective][j] - tableau[objective][col]) <= epsilon && nonbasic[j] < nonbasic[col]))
          col = j;
      }
      if (col == n + 1 || tableau[objective][col] >= -epsilon) return true;
      std::size_t row = m;
      for (std::size_t i = 0; i < m; ++i) {
        if (tableau[i][col] <= epsilon) continue;
        if (row == m) { row = i; continue; }
        const double first = tableau[i][n + 1] / tableau[i][col];
        const double second = tableau[row][n + 1] / tableau[row][col];
        if (first < second - epsilon || (std::abs(first - second) <= epsilon && basic[i] < basic[row])) row = i;
      }
      if (row == m) return false;
      pivot(row, col);
    }
    return false;
  }
  int solve(std::array<double, 5>& result) noexcept {
    std::size_t row = 0;
    for (std::size_t i = 1; i < m; ++i) if (tableau[i][n + 1] < tableau[row][n + 1]) row = i;
    if (m && tableau[row][n + 1] < -epsilon) {
      pivot(row, n);
      if (!simplex(1) || tableau[m + 1][n + 1] < -epsilon || std::abs(tableau[m + 1][n + 1]) > epsilon)
        return 2;
      for (std::size_t i = 0; i < m; ++i) if (basic[i] == -1) {
        std::size_t col = 0;
        for (std::size_t j = 1; j <= n; ++j)
          if (tableau[i][j] < tableau[i][col] - epsilon ||
              (std::abs(tableau[i][j] - tableau[i][col]) <= epsilon && nonbasic[j] < nonbasic[col])) col = j;
        if (std::abs(tableau[i][col]) > epsilon) pivot(i, col);
      }
    }
    if (!simplex(2)) return 3;
    result.fill(0.0);
    for (std::size_t i = 0; i < m; ++i)
      if (basic[i] >= 0 && static_cast<std::size_t>(basic[i]) < n) result[basic[i]] = tableau[i][n + 1];
    return 0;
  }
};

ResponsibilityAllocator::ResponsibilityAllocator() : workspace_(std::make_unique<Workspace>()) {}
ResponsibilityAllocator::~ResponsibilityAllocator() = default;

GroupResult ResponsibilityAllocator::allocate_row_group(
  const EvaluationBuffer& evaluations, const InputBox& box_i, const InputBox& box_j,
  const RowBuffer& static_i, const RowBuffer& static_j, const GroupOptions& options) {
  if (!std::isfinite(options.priority) || options.priority < 0.0 || options.priority > 1.0)
    throw std::invalid_argument("Priority must lie in [0,1]");
  if (options.shared_raw_control && (!options.project || !finite((*options.shared_raw_control)[0]) ||
                                    !finite((*options.shared_raw_control)[1])))
    throw std::invalid_argument("A finite witness requires projected responsibility");
  auto& w = *workspace_;
  feasible_polygon(box_i, static_i, w.actual_i); feasible_polygon(box_j, static_j, w.actual_j);
  if (options.capability_i) feasible_polygon(box_i, *options.capability_i, w.support_i); else w.support_i = w.actual_i;
  if (options.capability_j) feasible_polygon(box_j, *options.capability_j, w.support_j); else w.support_j = w.actual_j;
  bool accepted = w.actual_i.size != 0 && w.actual_j.size != 0;
  if (options.shared_raw_control) {
    const auto& witness = *options.shared_raw_control;
    accepted = accepted && box_i.contains(witness[0], 0.0) && box_j.contains(witness[1], 0.0);
    for (const auto& row : static_i) accepted = accepted && witness_row_satisfied(row, witness[0]);
    for (const auto& row : static_j) accepted = accepted && witness_row_satisfied(row, witness[1]);
    if (options.capability_i) for (const auto& row : *options.capability_i) accepted = accepted && witness_row_satisfied(row, witness[0]);
    if (options.capability_j) for (const auto& row : *options.capability_j) accepted = accepted && witness_row_satisfied(row, witness[1]);
  }
  GroupResult result;
  result.allocations.size = evaluations.size;
  std::array<bool, kMaxGroupRows> seen{};
  for (std::size_t index = 0; index < evaluations.size; ++index) {
    const std::size_t k = options.row_order ? (*options.row_order)[index] : index;
    if (k >= evaluations.size || seen[k]) throw std::invalid_argument("Row order must be a complete permutation");
    seen[k] = true;
    const auto& evaluation = evaluations[k];
    const auto& ai = evaluation.gains[0]; const auto& aj = evaluation.gains[1];
    const Vec2 extras = options.extra_margins ? (*options.extra_margins)[k] : Vec2{0.0, 0.0};
    if (!finite(extras) || extras[0] < 0.0 || extras[1] < 0.0) throw std::invalid_argument("Invalid fixed extra margin");
    const double mi = options.bounds_i.margin(box_i, options.dt, options.fixed_k2) +
      gain_residual_margin(ai, options.input_gains_i, options.residual_i) + extras[0];
    const double mj = options.bounds_j.margin(box_j, options.dt, options.fixed_k2) +
      gain_residual_margin(aj, options.input_gains_j, options.residual_j) + extras[1];
    const double ci = (w.support_i.size ? polygon_support(w.support_i, ai) : box_i.support(ai)) - mi;
    const double cj = (w.support_j.size ? polygon_support(w.support_j, aj) : box_j.support(aj)) - mj;
    auto interval = responsibility_interval(ci, cj, evaluation.drift);
    if (!w.support_i.size || !w.support_j.size || (!options.capability_i && !options.capability_j && !accepted))
      interval = {1.0, -1.0};
    double gamma = options.project && interval.feasible() ? interval.project(options.priority) : options.priority;
    bool witness_ok = true;
    if (options.shared_raw_control && interval.feasible()) {
      const auto& witness = *options.shared_raw_control;
      const double wi = dot(ai, witness[0]) - mi, wj = dot(aj, witness[1]) - mj;
      const auto witness_interval = responsibility_interval(wi, wj, evaluation.drift);
      if (witness_interval.feasible()) gamma = interval.project(witness_interval.project(options.priority));
      else if (evaluation.drift != 0.0)
        gamma = interval.project(std::clamp(options.priority, std::min(witness_interval.lower, witness_interval.upper),
                                            std::max(witness_interval.lower, witness_interval.upper)));
      else gamma = interval.project(options.priority);
      witness_ok = std::isfinite(gamma);
      if (!witness_ok) gamma = options.priority;
    }
    if (options.exact_hold_provided)
      gamma = exact_hold_gamma(gamma, interval, evaluation.drift, box_i, box_j,
        ci, cj, mi, mj, w.support_i.size == 0, w.support_j.size == 0,
        options.project, options.exact_hold);
    auto& allocation = result.allocations[k];
    allocation.gamma_i = gamma; allocation.interval = interval;
    allocation.capacity_i = ci; allocation.capacity_j = cj; allocation.margin_i = mi; allocation.margin_j = mj;
    allocation.parallel_box_fallback_i = w.support_i.size == 0;
    allocation.parallel_box_fallback_j = w.support_j.size == 0;
    const std::string label = options.label + ":row:" + std::to_string(k);
    allocation.row_i = {ai, gamma * evaluation.drift - mi, label, "vehicle", 1.0};
    allocation.row_j = {aj, (1.0 - gamma) * evaluation.drift - mj, label, "vehicle", 1.0};
    clip_polygon(w.actual_i, allocation.row_i.normal, allocation.row_i.offset, w.temp); w.actual_i = w.temp;
    clip_polygon(w.actual_j, allocation.row_j.normal, allocation.row_j.offset, w.temp); w.actual_j = w.temp;
    if (options.capability_i) { clip_polygon(w.support_i, allocation.row_i.normal, allocation.row_i.offset, w.temp); w.support_i = w.temp; }
    else w.support_i = w.actual_i;
    if (options.capability_j) { clip_polygon(w.support_j, allocation.row_j.normal, allocation.row_j.offset, w.temp); w.support_j = w.temp; }
    else w.support_j = w.actual_j;
    if (options.shared_raw_control) witness_ok = witness_ok &&
      witness_row_satisfied(allocation.row_i, (*options.shared_raw_control)[0]) &&
      witness_row_satisfied(allocation.row_j, (*options.shared_raw_control)[1]);
    accepted = accepted && interval.feasible() && w.actual_i.size != 0 && w.actual_j.size != 0;
    if (options.shared_raw_control) accepted = accepted && witness_ok;
  }
  result.admitted = accepted;
  result.polygon_i = w.actual_i; result.polygon_j = w.actual_j;
  return result;
}

WitnessResult ResponsibilityAllocator::allocate_witness_row_group(
  const EvaluationBuffer& evaluations, const InputBox& box_i, const InputBox& box_j,
  const RowBuffer& static_i, const RowBuffer& static_j, const GroupOptions& options) {
  WitnessResult result;
  if (!options.project) { result.status = WitnessResult::Status::ProjectionDisabled; return result; }
  auto& w = *workspace_;
  feasible_polygon(box_i, static_i, w.actual_i); feasible_polygon(box_j, static_j, w.actual_j);
  for (const auto& row : options.capability_i ? *options.capability_i : RowBuffer{}) {
    clip_polygon(w.actual_i, row.normal, row.offset, w.temp); w.actual_i = w.temp;
  }
  for (const auto& row : options.capability_j ? *options.capability_j : RowBuffer{}) {
    clip_polygon(w.actual_j, row.normal, row.offset, w.temp); w.actual_j = w.temp;
  }
  if (!w.actual_i.size || !w.actual_j.size) { result.status = WitnessResult::Status::EmptyPrefix; return result; }
  std::size_t count = 0;
  auto prefix = [&](const RowBuffer& rows, std::size_t side) {
    for (const auto& row : rows) {
      if (count == kMaxJointRows) throw std::length_error("Joint witness workspace exceeded");
      w.matrix[count] = {}; w.matrix[count][2 * side] = row.normal[0]; w.matrix[count][2 * side + 1] = row.normal[1];
      w.offset[count++] = row.offset;
    }
  };
  prefix(static_i, 0); if (options.capability_i) prefix(*options.capability_i, 0);
  prefix(static_j, 1); if (options.capability_j) prefix(*options.capability_j, 1);
  for (std::size_t k = 0; k < evaluations.size; ++k) {
    const auto& e = evaluations[k];
    const Vec2 extras = options.extra_margins ? (*options.extra_margins)[k] : Vec2{};
    w.margins[k] = {
      options.bounds_i.margin(box_i, options.dt, options.fixed_k2) + gain_residual_margin(e.gains[0], options.input_gains_i, options.residual_i) + extras[0],
      options.bounds_j.margin(box_j, options.dt, options.fixed_k2) + gain_residual_margin(e.gains[1], options.input_gains_j, options.residual_j) + extras[1]};
    if (e.drift == 0.0) {
      ++result.zero_drift_rows;
      for (std::size_t side = 0; side < 2; ++side) {
        w.matrix[count] = {}; w.matrix[count][2 * side] = e.gains[side][0]; w.matrix[count][2 * side + 1] = e.gains[side][1];
        w.offset[count++] = -w.margins[k][side];
      }
    } else {
      w.matrix[count] = {e.gains[0][0], e.gains[0][1], e.gains[1][0], e.gains[1][1]};
      w.offset[count++] = e.drift - w.margins[k][0] - w.margins[k][1];
    }
  }
  result.affine_rows = count;
  const Vec4 lower{box_i.lower[0], box_i.lower[1], box_j.lower[0], box_j.lower[1]};
  const Vec4 upper{box_i.upper[0], box_i.upper[1], box_j.upper[0], box_j.upper[1]};
  double amplitude = 0.0;
  for (std::size_t i = 0; i < 4; ++i) amplitude = std::max({amplitude, std::abs(lower[i]), std::abs(upper[i])});
  w.n = 5; w.m = count + 4;
  for (std::size_t i = 0; i < w.m + 2; ++i) w.tableau[i].fill(0.0);
  for (std::size_t i = 0; i < count; ++i) {
    const double norm = std::sqrt(dot(w.matrix[i], w.matrix[i]));
    const double scale = 1.0 + std::abs(w.offset[i]) + norm * amplitude;
    w.scales[i] = scale;
    bool room = w.offset[i] != 0.0;
    for (std::size_t j = 0; j < 4; ++j) {
      w.tableau[i][j] = -w.matrix[i][j] / scale;
      room = room || w.matrix[i][j] != 0.0;
    }
    w.tableau[i][4] = room ? 1.0 : 0.0;
    w.tableau[i][6] = (w.offset[i] + dot(w.matrix[i], lower)) / scale;
  }
  for (std::size_t j = 0; j < 4; ++j) {
    w.tableau[count + j][j] = 1.0;
    w.tableau[count + j][6] = upper[j] - lower[j];
  }
  for (std::size_t i = 0; i < w.m; ++i) { w.basic[i] = static_cast<int>(w.n + i); w.tableau[i][5] = -1.0; }
  for (std::size_t j = 0; j < w.n; ++j) w.nonbasic[j] = static_cast<int>(j);
  w.nonbasic[w.n] = -1; w.tableau[w.m][4] = -1.0; w.tableau[w.m + 1][5] = 1.0;
  std::array<double, 5> solution{};
  const int status = w.solve(solution);
  if (status != 0) { result.status = status == 2 ? WitnessResult::Status::JointInfeasible : WitnessResult::Status::SolverFailed; return result; }
  result.solver_success = true;
  for (std::size_t j = 0; j < 4; ++j) result.raw_control[j / 2][j % 2] = std::clamp(lower[j] + solution[j], lower[j], upper[j]);
  const Vec4 raw{result.raw_control[0][0], result.raw_control[0][1], result.raw_control[1][0], result.raw_control[1][1]};
  result.minimum_residual = std::numeric_limits<double>::infinity();
  bool original_accepted = finite(raw);
  for (std::size_t i = 0; i < count; ++i) {
    const double residual = dot(w.matrix[i], raw) + w.offset[i];
    const double scale = 1.0 + std::abs(w.offset[i]) + std::sqrt(dot(w.matrix[i], w.matrix[i])) * raw_amplitude(result.raw_control);
    result.minimum_residual = std::min(result.minimum_residual, residual);
    original_accepted = original_accepted && residual >= -2e-13 * scale;
  }
  if (!original_accepted) { result.status = WitnessResult::Status::OriginalResidualRejected; return result; }
  GroupOptions witness_options = options; witness_options.shared_raw_control = &result.raw_control;
  result.group = allocate_row_group(evaluations, box_i, box_j, static_i, static_j, witness_options);
  for (std::size_t k = 0; k < evaluations.size; ++k)
    if (result.group.allocations[k].margin_i != w.margins[k][0] || result.group.allocations[k].margin_j != w.margins[k][1])
      throw std::logic_error("Witness changed a fixed margin");
  result.admitted = result.group.admitted;
  result.status = result.admitted ? WitnessResult::Status::Accepted : WitnessResult::Status::LocalDomainRejected;
  return result;
}

}  // namespace amr_control_core
