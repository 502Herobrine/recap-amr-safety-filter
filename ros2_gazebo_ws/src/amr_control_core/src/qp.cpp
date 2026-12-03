#include "amr_control_core/qp.hpp"

#include <functional>

namespace amr_control_core {
namespace {
using Matrix = std::array<Vec2, 2>;
Vec2 multiply(const Matrix& h, const Vec2& x) noexcept {
  return {dot(h[0], x), dot(h[1], x)};
}
double quadratic(const Vec2& x, const Matrix& h, const Vec2& f) noexcept {
  return 0.5 * dot(x, multiply(h, x)) + dot(x, f);
}
bool inside_polygon(const Vec2& x, const Polygon& polygon) noexcept {
  if (polygon.size < 3) return false;
  for (std::size_t k = 0; k < polygon.size; ++k) {
    const auto& start = polygon[k];
    const auto& end = polygon[(k + 1) % polygon.size];
    const double cross = (end[0] - start[0]) * (x[1] - start[1]) -
      (end[1] - start[1]) * (x[0] - start[0]);
    if (cross < -1e-13) return false;
  }
  return true;
}
double hard_cost(const Vec2& control, const Vec2& nominal, const QPParameters& p,
                 const CLFConstraint* clf) noexcept {
  const Vec2 error{control[0] - nominal[0], control[1] - nominal[1]};
  const double delta = clf ? std::max(0.0, dot(clf->normal, control) + clf->offset) : 0.0;
  return 0.5 * (p.control_weights[0] * error[0] * error[0] +
                p.control_weights[1] * error[1] * error[1]) +
    0.5 * p.clf_penalty * delta * delta;
}
}  // namespace

Polygon box_polygon(const InputBox& box) {
  if (!box.valid()) throw std::invalid_argument("Invalid original input box");
  Polygon result;
  // Exact stopping domains are points or segments, as in InputBox.vertices().
  result.push({box.lower[0], box.lower[1]});
  if (box.lower == box.upper) return result;
  if (box.lower[0] == box.upper[0] || box.lower[1] == box.upper[1]) {
    result.push(box.upper); return result;
  }
  result.push({box.upper[0], box.lower[1]});
  result.push({box.upper[0], box.upper[1]});
  result.push({box.lower[0], box.upper[1]});
  return result;
}

double polygon_tolerance(const Polygon& polygon, const Vec2& normal, double offset) noexcept {
  double amplitude = 0.0;
  for (const auto& point : polygon) amplitude = std::max({amplitude, std::abs(point[0]), std::abs(point[1])});
  return 2e-13 * (1.0 + std::abs(offset) + std::hypot(normal[0], normal[1]) * amplitude);
}

void clip_polygon(const Polygon& polygon, const Vec2& normal, double offset, Polygon& result) {
  if (&polygon == &result) throw std::invalid_argument("Polygon clipping requires separate workspace");
  result.clear();
  if (polygon.size == 0) return;
  std::array<double, kMaxPolygon> values{};
  const double tolerance = polygon_tolerance(polygon, normal, offset);
  double minimum = std::numeric_limits<double>::infinity();
  double maximum = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < polygon.size; ++k) {
    double value = dot(polygon[k], normal) + offset;
    if (std::abs(value) <= tolerance) value = 0.0;
    values[k] = value;
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
  }
  if (minimum >= 0.0) { result = polygon; return; }
  if (maximum < 0.0) return;
  auto append = [&result](const Vec2& point) {
    if (result.size == 0 || std::max(std::abs(point[0] - result[result.size - 1][0]),
                                    std::abs(point[1] - result[result.size - 1][1])) > 1e-14)
      result.push(point);
  };
  for (std::size_t k = 0; k < polygon.size; ++k) {
    const std::size_t next = (k + 1) % polygon.size;
    const auto& start = polygon[k];
    const auto& end = polygon[next];
    const double vs = values[k], ve = values[next];
    if (vs >= 0.0) append(start);
    if ((vs < 0.0 && ve >= 0.0) || (ve < 0.0 && vs >= 0.0)) {
      const double fraction = vs / (vs - ve);
      append({start[0] + fraction * (end[0] - start[0]), start[1] + fraction * (end[1] - start[1])});
    }
  }
  if (result.size > 1 && std::max(std::abs(result[0][0] - result[result.size - 1][0]),
                                 std::abs(result[0][1] - result[result.size - 1][1])) < 1e-14)
    --result.size;
}

void feasible_polygon(const InputBox& box, const RowBuffer& rows, Polygon& result) {
  Polygon alternate;
  result = box_polygon(box);
  for (const auto& row : rows) {
    clip_polygon(result, row.normal, row.offset, alternate);
    result = alternate;
    if (result.size == 0) return;
  }
}

double polygon_support(const Polygon& polygon, const Vec2& direction) noexcept {
  double value = -std::numeric_limits<double>::infinity();
  for (const auto& point : polygon) value = std::max(value, dot(point, direction));
  return value;
}
double polygon_minimum(const Polygon& polygon, const Vec2& direction) noexcept {
  double value = std::numeric_limits<double>::infinity();
  for (const auto& point : polygon) value = std::min(value, dot(point, direction));
  return value;
}

Vec2 minimize_quadratic(const Polygon& polygon, const Matrix& h, const Vec2& f) {
  if (polygon.size == 0) throw std::invalid_argument("Cannot minimize over empty polygon");
  Vec2 best = polygon[0];
  double best_cost = quadratic(best, h, f);
  auto consider = [&](const Vec2& candidate) {
    const double cost = quadratic(candidate, h, f);
    if (cost < best_cost) { best = candidate; best_cost = cost; }
  };
  for (std::size_t k = 1; k < polygon.size; ++k) consider(polygon[k]);
  if (polygon.size >= 3) {
    const double determinant = h[0][0] * h[1][1] - h[0][1] * h[1][0];
    if (!(determinant > 0.0) || !std::isfinite(determinant))
      throw std::invalid_argument("QP Hessian is not positive definite");
    const Vec2 stationary{(-h[1][1] * f[0] + h[0][1] * f[1]) / determinant,
                           (h[1][0] * f[0] - h[0][0] * f[1]) / determinant};
    if (inside_polygon(stationary, polygon)) consider(stationary);
  }
  for (std::size_t k = 0; k < polygon.size; ++k) {
    const auto& start = polygon[k];
    const auto& end = polygon[(k + 1) % polygon.size];
    const Vec2 direction{end[0] - start[0], end[1] - start[1]};
    const double denominator = dot(direction, multiply(h, direction));
    if (denominator > 0.0) {
      auto gradient = multiply(h, start);
      gradient[0] += f[0]; gradient[1] += f[1];
      const double fraction = std::clamp(-dot(direction, gradient) / denominator, 0.0, 1.0);
      consider({start[0] + fraction * direction[0], start[1] + fraction * direction[1]});
    }
  }
  return best;
}

struct LexicographicQP::Workspace {
  std::array<Polygon, kMaxRows + 1> polygons{};
  std::array<Matrix, kMaxRows + 1> hessians{};
  std::array<Vec2, kMaxRows + 1> linears{};
  const RowBuffer* rows = nullptr;
  const InputBox* box = nullptr;
  QPParameters parameters{};
  Vec2 brake{}, best{};
  double best_cost = std::numeric_limits<double>::infinity();

  double fallback_cost(const Vec2& control) const noexcept {
    double cost = 0.0;
    for (const auto& row : *rows) {
      const double slack = std::max(0.0, -row.residual(control));
      const double weight = row.family == "parallel" ? parameters.parallel_weight : parameters.safety_weight;
      cost += weight * slack + 0.5 * parameters.slack_quadratic * slack * slack;
    }
    const Vec2 error{control[0] - brake[0], control[1] - brake[1]};
    return cost + 0.5 * parameters.brake_regularization *
      (parameters.control_weights[0] * error[0] * error[0] + parameters.control_weights[1] * error[1] * error[1]);
  }
  void descend(std::size_t depth) {
    if (polygons[depth].size == 0) return;
    if (depth == rows->size) {
      const auto control = box->clip(minimize_quadratic(polygons[depth], hessians[depth], linears[depth]));
      const double cost = fallback_cost(control);
      if (cost < best_cost) { best = control; best_cost = cost; }
      return;
    }
    const auto& row = (*rows)[depth];
    const double minimum = polygon_minimum(polygons[depth], row.normal) + row.offset;
    const double maximum = polygon_support(polygons[depth], row.normal) + row.offset;
    const double tolerance = polygon_tolerance(polygons[depth], row.normal, row.offset);
    auto prepare = [&](bool violated) {
      hessians[depth + 1] = hessians[depth];
      linears[depth + 1] = linears[depth];
      if (violated) {
        const double weight = row.family == "parallel" ? parameters.parallel_weight : parameters.safety_weight;
        for (std::size_t i = 0; i < 2; ++i) {
          linears[depth + 1][i] += (-weight + parameters.slack_quadratic * row.offset) * row.normal[i];
          for (std::size_t j = 0; j < 2; ++j)
            hessians[depth + 1][i][j] += parameters.slack_quadratic * row.normal[i] * row.normal[j];
        }
      }
    };
    if (minimum >= -tolerance) {
      polygons[depth + 1] = polygons[depth]; prepare(false); descend(depth + 1);
    } else if (maximum <= tolerance) {
      polygons[depth + 1] = polygons[depth]; prepare(true); descend(depth + 1);
    } else {
      clip_polygon(polygons[depth], row.normal, row.offset, polygons[depth + 1]);
      prepare(false); descend(depth + 1);
      clip_polygon(polygons[depth], {-row.normal[0], -row.normal[1]}, -row.offset, polygons[depth + 1]);
      prepare(true); descend(depth + 1);
    }
  }
};

LexicographicQP::LexicographicQP(const QPParameters& parameters)
  : workspace_(std::make_unique<Workspace>()), parameters_(parameters) {
  if (!finite(parameters.control_weights) || parameters.control_weights[0] <= 0 || parameters.control_weights[1] <= 0)
    throw std::invalid_argument("QP control weights must be finite and positive");
  for (double value : {parameters.clf_penalty, parameters.safety_weight, parameters.parallel_weight,
                      parameters.slack_quadratic, parameters.brake_regularization, parameters.feasibility_tolerance})
    if (!std::isfinite(value) || value <= 0.0) throw std::invalid_argument("Invalid QP parameter");
}
LexicographicQP::~LexicographicQP() = default;
LexicographicQP::LexicographicQP(LexicographicQP&&) noexcept = default;
LexicographicQP& LexicographicQP::operator=(LexicographicQP&&) noexcept = default;

QPResult LexicographicQP::solve(const Vec2& nominal, const InputBox& box, const RowBuffer& rows,
                              const CLFConstraint* clf, const Vec2* brake) {
  if (!finite(nominal) || !box.valid()) throw std::invalid_argument("Nonfinite QP input");
  const Vec2 clipped_brake = box.clip(brake ? *brake : Vec2{0.0, 0.0});
  auto& w = *workspace_;
  feasible_polygon(box, rows, w.polygons[0]);
  const Matrix metric{{{parameters_.control_weights[0], 0.0}, {0.0, parameters_.control_weights[1]}}};
  Vec2 hard{}, linear{-parameters_.control_weights[0] * nominal[0], -parameters_.control_weights[1] * nominal[1]};
  double objective = std::numeric_limits<double>::infinity();
  if (w.polygons[0].size != 0) {
    if (!clf) {
      hard = box.clip(minimize_quadratic(w.polygons[0], metric, linear));
      objective = hard_cost(hard, nominal, parameters_, nullptr);
    } else {
      for (bool positive : {false, true}) {
        const double sign = positive ? 1.0 : -1.0;
        clip_polygon(w.polygons[0], {sign * clf->normal[0], sign * clf->normal[1]}, sign * clf->offset, w.polygons[1]);
        if (w.polygons[1].size == 0) continue;
        Matrix h = metric; Vec2 f = linear;
        if (positive) for (std::size_t i = 0; i < 2; ++i) {
          f[i] += parameters_.clf_penalty * clf->offset * clf->normal[i];
          for (std::size_t j = 0; j < 2; ++j) h[i][j] += parameters_.clf_penalty * clf->normal[i] * clf->normal[j];
        }
        const Vec2 candidate = box.clip(minimize_quadratic(w.polygons[1], h, f));
        const double cost = hard_cost(candidate, nominal, parameters_, clf);
        if (cost < objective) { hard = candidate; objective = cost; }
      }
    }
  }
  double minimum = 0.0;
  for (const auto& row : rows) minimum = std::min(minimum, row.residual(hard));
  QPResult result;
  if (std::isfinite(objective) && minimum >= -parameters_.feasibility_tolerance) {
    result.control = hard; result.tier = 1; result.objective = objective;
  } else {
    w.rows = &rows; w.box = &box; w.parameters = parameters_; w.brake = clipped_brake;
    w.best_cost = std::numeric_limits<double>::infinity();
    w.polygons[0] = box_polygon(box);
    w.hessians[0] = {{{parameters_.brake_regularization * parameters_.control_weights[0], 0.0},
                     {0.0, parameters_.brake_regularization * parameters_.control_weights[1]}}};
    w.linears[0] = {-parameters_.brake_regularization * parameters_.control_weights[0] * clipped_brake[0],
                    -parameters_.brake_regularization * parameters_.control_weights[1] * clipped_brake[1]};
    w.descend(0);
    if (!std::isfinite(w.best_cost)) throw std::runtime_error("Nonfinite input-box fallback objective");
    result.control = w.best; result.tier = 2; result.objective = w.best_cost;
  }
  result.clf_slack = clf ? std::max(0.0, dot(clf->normal, result.control) + clf->offset) : 0.0;
  for (const auto& row : rows) {
    const double residual = row.residual(result.control);
    const double slack = result.tier == 1 ? 0.0 : std::max(0.0, -residual);
    result.residuals.push(residual); result.safety_slack.push(slack);
    result.maximum_slack = std::max(result.maximum_slack, slack);
    result.minimum_residual = std::min(result.minimum_residual, residual);
  }
  return result;
}
}  // namespace amr_control_core
