#pragma once

#include "amr_control_core/qp.hpp"
#include <memory>

namespace amr_control_core {

constexpr std::size_t kMaxGroupRows = 64;
struct RobustnessBounds {
  double k2 = 2.0;
  Vec2 gain_error{};
  double drift_error = 0.0, temporal_lipschitz = 0.0;
  double margin(const InputBox&, double dt, double fixed_k2, double share = 0.5) const;
};
struct ResponsibilityInterval {
  double lower = 1.0, upper = -1.0;
  bool feasible() const noexcept { return lower <= upper; }
  double project(double priority) const;
};
ResponsibilityInterval responsibility_interval(double, double, double);
Vec2 circulation_direction(const Vec2&, const Vec2&, double h, double gain = 1.6,
                           double beta = 0.35, bool passable = true);
struct ResponsibilityAllocation {
  double gamma_i = 0.5;
  ResponsibilityInterval interval{};
  double capacity_i = 0.0, capacity_j = 0.0;
  double margin_i = 0.0, margin_j = 0.0;
  bool parallel_box_fallback_i = false, parallel_box_fallback_j = false;
  AffineConstraint row_i{}, row_j{};
};
using EvaluationBuffer = FixedBuffer<HOCBFEvaluation, kMaxGroupRows>;
using AllocationBuffer = FixedBuffer<ResponsibilityAllocation, kMaxGroupRows>;
struct GroupOptions {
  double priority = 0.5, fixed_k2 = 2.0, dt = 0.02;
  RobustnessBounds bounds_i{}, bounds_j{};
  Vec2 residual_i{}, residual_j{}, input_gains_i{1.0, 1.0}, input_gains_j{1.0, 1.0};
  bool project = true;
  bool exact_hold_provided = false;
  std::array<bool, 2> exact_hold{};
  const RowBuffer* capability_i = nullptr;
  const RowBuffer* capability_j = nullptr;
  const Gain* shared_raw_control = nullptr;
  const std::array<std::size_t, kMaxGroupRows>* row_order = nullptr;
  const std::array<Vec2, kMaxGroupRows>* extra_margins = nullptr;
  std::string label = "pair";
};
struct GroupResult {
  AllocationBuffer allocations{};
  bool admitted = false;
  Polygon polygon_i{}, polygon_j{};
};
struct WitnessResult {
  GroupResult group{};
  bool admitted = false, solver_success = false;
  Gain raw_control{};
  double minimum_residual = -std::numeric_limits<double>::infinity();
  std::size_t affine_rows = 0, zero_drift_rows = 0;
  enum class Status { NotAttempted, ProjectionDisabled, EmptyPrefix, JointInfeasible,
    SolverFailed, OriginalResidualRejected, LocalDomainRejected, Accepted } status = Status::NotAttempted;
};
class ResponsibilityAllocator {
public:
  ResponsibilityAllocator();
  ~ResponsibilityAllocator();
  GroupResult allocate_row_group(const EvaluationBuffer&, const InputBox&, const InputBox&,
                               const RowBuffer&, const RowBuffer&, const GroupOptions& = {});
  WitnessResult allocate_witness_row_group(const EvaluationBuffer&, const InputBox&, const InputBox&,
                                        const RowBuffer&, const RowBuffer&, const GroupOptions& = {});
private:
  struct Workspace;
  std::unique_ptr<Workspace> workspace_;
};
bool witness_row_satisfied(const AffineConstraint&, const Vec2&) noexcept;

}  // namespace amr_control_core
