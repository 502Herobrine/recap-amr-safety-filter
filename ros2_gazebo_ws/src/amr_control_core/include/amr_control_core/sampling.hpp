#pragma once

#include "amr_control_core/geometry.hpp"

namespace amr_control_core {

struct VertexJet { double position = 0, velocity = 0, drift = 0; Vec2 gain{}; };
struct BodyBounds { double jerk = 0, residual_transport = 0, acceleration_error = 0; };
BodyBounds body_bounds(const State&, const Rectangle&, const DriveParameters&, const InputBox&, double dt);
std::array<VertexJet, 4> vertex_jets(const State&, const Rectangle&, const DriveParameters&, const Vec2& axis);
double gap_acceleration_requirement(double h, double hdot, double dt);
double harmonic_absolute_maximum(double a, double b, double lower, double upper);
std::array<double, 4> wall_residual_bounds(const State&, const Rectangle&, const DriveParameters&,
  const Vec2& axis, double dt, const InputBox&, double yaw_error_bound = 0.0);
struct CycleSeparationRow {
  double h = 0, hdot = 0, lf2 = 0, drift = 0;
  Gain gains{};
  double required_acceleration = 0, acceleration_error = 0, remainder_rate = 0, dt = 0;
  std::array<int, 2> corners{};
  double residual(const Gain& controls) const noexcept;
  double effective_acceleration(const Gain& controls) const noexcept;
  double minimum_cycle_lower_bound(const Gain& controls) const noexcept;
};
struct CycleGapDiagnostic {
  std::array<int, 2> corners{};
  double h = 0, hdot = 0;
  enum class Reason { NegativeInitialGap, ClosingAtZeroGap, NonfiniteRequirement } reason{};
};
struct FrozenAxisCycleRows {
  Vec2 axis{};
  FixedBuffer<CycleSeparationRow, 16> rows{};
  bool admissible = false;
  FixedBuffer<CycleGapDiagnostic, 16> diagnostics{};
  double minimum_h = std::numeric_limits<double>::infinity();
  Vec2 jerk_bounds{}, residual_transport_rates{};
  double acceleration_error = 0, dt = 0;
  bool static_second = false;
  double minimum_cycle_lower_bound(const Gain& controls) const noexcept;
};
FrozenAxisCycleRows frozen_axis_cycle_rows(const std::array<State, 2>&,
  const std::array<Rectangle, 2>&, const std::array<DriveParameters, 2>&, Vec2 axis,
  double clearance, double dt, const std::array<InputBox, 2>& net_boxes, bool static_second = false);
FrozenAxisCycleRows wall_cycle_rows(const State&, const Rectangle&, const DriveParameters&,
                                   const Wall&, double clearance, double dt, const InputBox& net_box,
                                   double yaw_error_bound = 0.0);
std::array<Vec2, 4> sat_axes(const std::array<State, 2>&) noexcept;
FixedBuffer<Vec2, 5> cycle_axes(const std::array<State, 2>&, const std::array<Rectangle, 2>&);
double endpoint_acceleration_requirement(double ch, double cd, double dt, const BrakingParameters&);
struct PairEndpointRow {
  CycleSeparationRow period_row{}, allocation_row{};
  double h_braking = 0, psi_initial = 0, ch = 0, cd = 0;
  double velocity_remainder_rate = 0, terminal_required_nominal_acceleration = 0;
  Vec3 endpoint_lower(const Gain& controls, const BrakingParameters&) const;
};
struct PairEndpointCertificate {
  FixedBuffer<PairEndpointRow, 16> rows{};
  bool admissible = false;
  double minimum_initial_h = -std::numeric_limits<double>::infinity();
  double minimum_initial_psi = -std::numeric_limits<double>::infinity();
  double velocity_remainder_rate = 0, numerical_reserve = 0;
  enum class Reason { None, IncompletePairPeriod, InitialBrakingNotQualified, IncompleteWallPeriod } reason = Reason::None;
  Vec3 minimum_endpoint_lower(const Gain& controls, const BrakingParameters&) const;
};
PairEndpointCertificate pair_endpoint_certificate(const FrozenAxisCycleRows&,
  const std::array<State, 2>&, const std::array<Rectangle, 2>&,
  const std::array<DriveParameters, 2>&, const std::array<InputBox, 2>&,
  double reserve, const BrakingParameters&, Vec2 pose_error_bounds = {0, 0});
// Both geometries use the same fixed-axis row layout; wall rows retain the
// (moving_corner, -1) plane metadata and identically zero second-body gains.
using WallEndpointCertificate = PairEndpointCertificate;
WallEndpointCertificate wall_endpoint_certificate(const FrozenAxisCycleRows&,
  const State&, const Rectangle&, const DriveParameters&, const InputBox&,
  double reserve, const BrakingParameters&, Vec2 pose_error_bounds = {0, 0});

}  // namespace amr_control_core
