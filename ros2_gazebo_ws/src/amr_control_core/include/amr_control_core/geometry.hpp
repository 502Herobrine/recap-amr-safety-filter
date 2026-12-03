#pragma once

#include "amr_control_core/types.hpp"
#include <utility>

namespace amr_control_core {

struct RadiusDerivatives { double value, first, second; };
RadiusDerivatives radius_derivatives(double angle, const Rectangle&, double epsilon);
Vec2 rotated_corner(const State&, const Rectangle&, int corner) noexcept;
std::array<Vec2, 4> corners(const State&, const Rectangle&) noexcept;
GeometryEvaluation pair_geometry(const State&, const State&, const Rectangle&, const Rectangle&,
                                const GeometryParameters&, bool fixed_second = false);
GeometryEvaluation wall_geometry(const State&, const Wall&, const Rectangle&,
                                const GeometryParameters&);
GeometryEvaluation polygon_pair_geometry(const State&, const State&, const Rectangle&, const Rectangle&,
                                         double kappa, double clearance);
GeometryEvaluation polygon_wall_geometry(const State&, const Wall&, const Rectangle&,
                                         double kappa, double clearance);
std::array<GeometryEvaluation, 4> corner_wall_geometry(const State&, const Wall&, const Rectangle&,
                                                      double clearance);
std::array<GeometryEvaluation, 16> frozen_pair_vertex_geometry(
  const std::array<State, 2>&, const std::array<Rectangle, 2>&, Vec2 axis, double clearance);
double rectangle_distance(const State&, const State&, const Rectangle&, const Rectangle&) noexcept;
double alpha_brk(double h, const BrakingParameters&);
double alpha_brk_prime(double h, const BrakingParameters&);
Vec2 damping(const State&, const DriveParameters&) noexcept;
Vec2 net_acceleration(const State&, const Vec2& raw, const DriveParameters&) noexcept;
Vec2 raw_control(const State&, const Vec2& net, const DriveParameters&) noexcept;
InputBox actuator_box_for_net(const State&, const InputBox&, const DriveParameters&);
Kinematics kinematics(const State&, const DriveParameters&) noexcept;
HOCBFEvaluation braking_hocbf(const GeometryEvaluation&, const std::array<Kinematics, 2>&,
                             const BrakingParameters&);
HOCBFEvaluation braking_hocbf(const GeometryEvaluation&, const State&, const DriveParameters&,
                             const BrakingParameters&);
HOCBFEvaluation braking_hocbf(const GeometryEvaluation&, const std::array<State, 2>&,
                             const std::array<DriveParameters, 2>&, const BrakingParameters&);
std::array<HOCBFEvaluation, 16> frozen_pair_vertex_branch(
  const std::array<State, 2>&, const std::array<Rectangle, 2>&,
  const std::array<DriveParameters, 2>&, Vec2 axis, double clearance, const BrakingParameters&);
struct PairBranch {
  std::string label;
  FixedBuffer<HOCBFEvaluation, 16> rows{};
  const HOCBFEvaluation& representative() const noexcept {
    std::size_t first = 0;
    for (std::size_t i = 1; i < rows.size; ++i) if (rows[i].h < rows[first].h) first = i;
    return rows[first];
  }
};
PairBranch frozen_static_vertex_branch(const State&, const Rectangle&, const DriveParameters&,
                                      const State& obstacle, const Rectangle& obstacle_shape,
                                      Vec2 axis, double clearance, const BrakingParameters&,
                                      const std::string& label = "frozen_axis");
FixedBuffer<Vec2, 2> active_wall_basis(const std::array<State, 2>&, const std::array<Rectangle, 2>&,
                                      const Wall* walls, std::size_t wall_count,
                                      double activation_distance = 1.0);
FixedBuffer<PairBranch, 3> certified_pair_branches(
  const std::array<State, 2>&, const std::array<Rectangle, 2>&,
  const std::array<DriveParameters, 2>&, const GeometryParameters&, const BrakingParameters&,
  const Wall* walls, std::size_t wall_count, bool include_sat = true, bool include_nonrotating = true,
  double activation_distance = 1.0, const HOCBFEvaluation* sat_evaluation = nullptr);
HOCBFEvaluation fixed_axis_smooth_evaluation(const std::array<State, 2>&,
  const std::array<Rectangle, 2>&, const std::array<DriveParameters, 2>&,
  const GeometryParameters&, const BrakingParameters&, int axis = 1);
HOCBFEvaluation fixed_direction_smooth_evaluation(const std::array<State, 2>&,
  const std::array<Rectangle, 2>&, const std::array<DriveParameters, 2>&,
  const GeometryParameters&, const BrakingParameters&, Vec2 axis);
double parallel_curvature(const Rectangle&, double epsilon_s);
double critical_angle(const Rectangle&, double epsilon_s);
struct ParallelBounds { double lower, upper, upper_v, upper_h, lower_v, lower_h; };
ParallelBounds parallel_omega_bounds(double v, double h, double curvature, const BrakingParameters&);
FixedBuffer<AffineConstraint, 2> parallel_wall_constraints(
  const State&, const DriveParameters&, const Wall&, const GeometryEvaluation&, const Rectangle&,
  const GeometryParameters&, const BrakingParameters&, const ParallelParameters&, bool force = false);
std::array<double, 9> wall_sample_array(const State&, const DriveParameters&, const Rectangle&,
                                      const WallSamplingParameters&, const InputBox* net_box = nullptr);
struct WallIntervalBounds {
  std::array<double, 4> values{}, derivatives{}, curvatures{}, lower{};
};
WallIntervalBounds wall_interval_bounds(const State&, const DriveParameters&, const Wall&,
                                       const Rectangle&, const GeometryParameters&,
                                       const WallSamplingParameters&, const InputBox* net_box = nullptr);
struct CornerWallResult {
  FixedBuffer<AffineConstraint, 10> rows{};
  std::array<HOCBFEvaluation, 4> evaluations{};
  std::size_t evaluation_count = 0;
  double minimum_h = std::numeric_limits<double>::infinity();
  double minimum_psi = std::numeric_limits<double>::infinity();
  double minimum_drift = std::numeric_limits<double>::infinity();
};
inline std::pair<std::size_t, std::size_t> wall_corner_row_range(
  const CornerWallResult& group, bool sampled_separation, bool sampled_wall_braking) noexcept {
  return {sampled_wall_braking ? group.evaluation_count : 0,
          sampled_separation ? group.evaluation_count : group.rows.size};
}
CornerWallResult corner_wall_constraints(const State&, const DriveParameters&, const Wall&,
                                         const Rectangle&, const GeometryParameters&,
                                         const BrakingParameters&, double margin,
                                         const WallSamplingParameters&, const InputBox* net_box = nullptr,
                                         bool four_vertex_braking = true,
                                         int activation_override = -1);
Vec2 stopping_magnitudes(double speed, double net_limit, double stop_rate, double gamma,
                        double dt, bool linear = false);
InputBox net_input_box(const State&, MotionMode, const DriveParameters&, const StoppingParameters&,
                      const Vec2* linear_stopping = nullptr);
// Worst velocity loss while the next requests ramp inward at the hard slew limit.
double slew_velocity_reserve(double previous, double residual, double change, double dt);
InputBox slew_viable_input_box(const State&, MotionMode, const DriveParameters&,
                              const StoppingParameters&, const Vec2& previous, const Vec2& change);
struct SlewCaptureBox {
  InputBox box{};
  Vec2 floor_radius{}, source_radius{}, target_radius{};
};
Vec2 slew_capture_floor(const DriveParameters&, const StoppingParameters&, const Vec2& change);
SlewCaptureBox slew_capture_input_box(const State&, MotionMode, const DriveParameters&,
                                     const StoppingParameters&, const Vec2& previous, const Vec2& change);
double stopping_distance_continuous(double speed, double stop_rate, double gamma);
double stopping_distance_sampled(double speed, double stop_rate, double gamma, double dt);

}  // namespace amr_control_core
