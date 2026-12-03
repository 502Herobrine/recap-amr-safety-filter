#pragma once

#include "amr_control_core/controller.hpp"

#include <memory>

namespace amr_control_core {

// Supplied by the complete original constraint constructor. A missing history
// context or rejected static certificate cannot be inferred from an epoch -1.
struct FiniteTargetContext {
  bool history_initial_or_accepted = false;
  bool all_static_periods_admitted = false;
};

enum class FiniteTargetReason {
  Accepted,
  UnsupportedModel,
  InvalidObservation,
  RequestNotStop,
  CandidateNotRunning,
  StopNotSingleton,
  OriginalStaticStillAccepts,
  MissingCoverage,
  CandidateNotAccepted,
  CornerGroupMissing,
  CornerGroupNotBound,
  CornerRowsUnbound,
  NegativeSourceNotBound,
  NegativeCornerDoesNotExcludeStop,
  NoNegativeCorner,
  MetricDirectionUndefined,
  NonfiniteRayHalfspace,
  ConstantRayHalfspace,
  EmptyOrUnboundedRay,
  NoCommonInwardDirection,
  SurrogateBranchNotEstablished,
  SurrogateGoalUnreachable,
  RootGateFailed,
  CombinedTargetOutsideRay,
  AdjacentOutsideRay,
  AdjacentGateFailed,
  NominalOutsideBox,
  NominalOutsideRows,
  ReferenceOutsideRunningMode,
  ClfRejected,
};
const char* finite_target_reason(FiniteTargetReason) noexcept;

enum class RayBoundFamily { NonnegativeLambda, RawLower, RawUpper, NetLower, NetUpper, Row, None };
struct RayBoundSource {
  RayBoundFamily family = RayBoundFamily::None;
  std::size_t index = 0;
};
struct FiniteTargetRoot {
  std::size_t wall = 0;
  int corner = 0;  // -1 denotes the original smooth-support ablation.
  double h_target = 0.0, base_h = 0.0, maximum_h = 0.0;
  Vec2 peak_bracket{}, root_bracket{}, residual_bracket{};
  double goal = 0.0, derivative = 0.0;
};
struct FiniteTargetCheck {
  std::size_t wall = 0;
  int corner = 0;
  double endpoint_h = 0.0, surrogate_residual = 0.0, goal = 0.0, derivative = 0.0;
  bool passed = false;
};
constexpr std::size_t kMaximumFiniteWallJets = 4 * kMaxStaticEntities;
struct FiniteTargetResult {
  bool attempted = false, accepted = false;
  FiniteTargetReason reason = FiniteTargetReason::UnsupportedModel;
  std::size_t anchor_wall = 0;
  int anchor_corner = 0;
  Vec2 direction{}, lambda_interval{}, raw_weights{}, nominal_net{}, nominal_raw{}, reference{};
  RayBoundSource lower_source{}, upper_source{};
  std::size_t complete_row_count = 0;
  double lambda = 0.0, first_root_mapped_lambda = 0.0, adjacent_upper_lambda = 0.0;
  bool adjacent_mapping_used = false, adjacent_attempted = false;
  double minimum_original_row_residual = 0.0, clf_residual = 0.0;
  FixedBuffer<FiniteTargetRoot, kMaximumFiniteWallJets> roots{};
  FixedBuffer<FiniteTargetCheck, kMaximumFiniteWallJets> first_checks{}, adjacent_checks{}, combined_checks{};
};

// Initialize once, then reuse this scratch/result workspace for every pure
// target proposal. Calling propose never integrates or mutates state/history.
class FiniteTargetWorkspace {
public:
  FiniteTargetWorkspace();
  ~FiniteTargetWorkspace();
  FiniteTargetWorkspace(const FiniteTargetWorkspace&) = delete;
  FiniteTargetWorkspace& operator=(const FiniteTargetWorkspace&) = delete;
  const FiniteTargetResult& propose(
    const ControllerConfig&, const FleetInput& original_input, const FleetInput& candidate_input,
    const StepResult& original, const StepResult& candidate, std::size_t robot,
    const FiniteTargetContext&);
private:
  struct Scratch;
  std::unique_ptr<Scratch> scratch_;
};

// The adjacent-binary64 scalar root is exposed for independent migration
// fixtures; callers use the same strict branch and original surrogate gates.
FiniteTargetReason finite_target_first_root(double base, double maximum, double h, double hdot,
                                           double goal, const BrakingParameters&, double dt,
                                           FiniteTargetRoot&);
double finite_target_surrogate(double z, double h, double hdot, const BrakingParameters&, double dt);
double finite_target_surrogate_prime(double z, double h, double hdot, const BrakingParameters&, double dt);

}  // namespace amr_control_core
