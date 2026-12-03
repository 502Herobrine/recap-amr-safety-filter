#pragma once

#include "amr_control_core/controller.hpp"

#include <memory>

namespace amr_control_core {

struct Binary64Interval {
  double lower = 0.0;
  double upper = 0.0;
};

// The same continuous stopping law plus the last sampled capture displacement
// as the Python reference. Every arithmetic result is rounded outwards; square
// root endpoints are checked by exact binary64 integer comparisons.
Binary64Interval sampled_stopping_budget_bounds(double speed, double stop_rate,
                                                double gamma, double dt);
Binary64Interval reference_stop_root_bounds(Binary64Interval);

struct TrigonometricBounds {
  Binary64Interval cosine{1.0, 1.0};
  Binary64Interval sine{0.0, 0.0};
};

// An initialization/offline helper. Exact rational Machin and Taylor bounds
// avoid assuming a libm sine/cosine error bound. Production precomputes each
// static rectangle angle in ReferenceStopWorkspace's constructor.
TrigonometricBounds reference_stop_trigonometric_bounds(double angle);

enum class ReferenceStopReason {
  Qualified,
  UnsupportedStaticWorld,
  UnsupportedStateShapeStoppingLaw,
  InvalidGoal,
  InvalidToleranceClearance,
  OutsideReverseVelocityDomain,
  UnqualifiedNumericGeometry,
  OutsidePositionBudget,
  StaticTubeNotInside,
};
const char* reference_stop_reason(ReferenceStopReason) noexcept;

struct ReferenceStopEntity {
  bool rectangle = false;
  std::size_t index = 0;
  double center_distance_lower = 0.0;
  double protected_tube_margin_lower = 0.0;
};

struct ReferenceStopGeometry {
  bool qualified = false;
  bool bounds_available = false;
  ReferenceStopReason reason = ReferenceStopReason::UnqualifiedNumericGeometry;
  double longitudinal_budget_upper = 0.0;
  double angular_budget_upper = 0.0;
  double position_envelope_upper = 0.0;
  double static_margin_lower = 0.0;
  FixedBuffer<ReferenceStopEntity, 2 * kMaxStaticEntities> static_entities{};
};

// Pure sufficient geometry, without admitting a hard control domain or
// committing a stop/history episode. The stored complete map and static-angle
// bounds are immutable. Each qualification reuses a fixed result workspace.
class ReferenceStopWorkspace {
public:
  explicit ReferenceStopWorkspace(const ControllerConfig&);
  ~ReferenceStopWorkspace();
  ReferenceStopWorkspace(const ReferenceStopWorkspace&) = delete;
  ReferenceStopWorkspace& operator=(const ReferenceStopWorkspace&) = delete;
  const ReferenceStopGeometry& qualify(const State&, const Vec3& goal,
                                      const Rectangle&, const StoppingParameters&,
                                      double position_tolerance, double clearance);
  const ControllerConfig& config() const noexcept;
private:
  struct Scratch;
  std::unique_ptr<Scratch> scratch_;
};

}  // namespace amr_control_core
