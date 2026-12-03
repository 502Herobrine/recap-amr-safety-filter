#pragma once

#include "amr_control_core/types.hpp"
#include <memory>

namespace amr_control_core {

constexpr std::size_t kMaxPolygon = kMaxRows + 8;
using Polygon = FixedBuffer<Vec2, kMaxPolygon>;
Polygon box_polygon(const InputBox&);
double polygon_tolerance(const Polygon&, const Vec2&, double) noexcept;
void clip_polygon(const Polygon&, const Vec2&, double, Polygon&);
void feasible_polygon(const InputBox&, const RowBuffer&, Polygon&);
double polygon_support(const Polygon&, const Vec2&) noexcept;
double polygon_minimum(const Polygon&, const Vec2&) noexcept;
Vec2 minimize_quadratic(const Polygon&, const std::array<Vec2, 2>&, const Vec2&);

struct QPParameters {
  Vec2 control_weights{1.0, 0.3};
  double clf_penalty = 2.0;
  double safety_weight = 100.0;
  double parallel_weight = 10.0;
  double slack_quadratic = 10.0;
  double brake_regularization = 0.001;
  double feasibility_tolerance = 1e-9;
};
struct QPResult {
  Vec2 control{};
  int tier = 2;
  FixedBuffer<double, kMaxRows> safety_slack{}, residuals{};
  double clf_slack = 0.0;
  double objective = 0.0;
  double maximum_slack = 0.0;
  double minimum_residual = 0.0;
};

// The two-dimensional fallback visits the line arrangement depth first. All
// polygons and active quadratic coefficients are allocated in the constructor.
class LexicographicQP {
public:
  explicit LexicographicQP(const QPParameters& = {});
  ~LexicographicQP();
  LexicographicQP(LexicographicQP&&) noexcept;
  LexicographicQP& operator=(LexicographicQP&&) noexcept;
  LexicographicQP(const LexicographicQP&) = delete;
  LexicographicQP& operator=(const LexicographicQP&) = delete;
  QPResult solve(const Vec2&, const InputBox&, const RowBuffer&,
                 const CLFConstraint* = nullptr, const Vec2* brake = nullptr);
private:
  struct Workspace;
  std::unique_ptr<Workspace> workspace_;
  QPParameters parameters_;
};

}  // namespace amr_control_core
