#pragma once

// Independent CAL_ONLY monitor. It grants no NET, CBF or pointwise authority.
#include "amr_description/motor_memory.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace safe_amr::calibration {

constexpr double kC01HalfLengthM = 0.5, kC01HalfWidthM = 0.3;
constexpr double kC01XMinM = -4.0, kC01XMaxM = 4.0, kC01CorridorWidthM = 1.38;
constexpr double kC01RequiredClearanceM = 0.020;
constexpr double kC01LinkHalfHeightM = 0.25;

using Point = std::array<double, 2>;
struct GuardBody {
  std::int64_t epoch_ns = -1;
  std::array<double, 5> state{};
  std::array<double, 4> quaternion{{0, 0, 0, 1}};
  bool physical_fault = false, contact = false, tilt_fault = false, measurement_gap = false;
  bool previous_force_valid = false, raw_saturated = false, wheel_saturated = false;
};

enum class AbortCode : std::int32_t {
  None = 0, FleetIdentity = 1, Epoch = 2, MissingSample = 3,
  Nonfinite = 4, Contact = 5, Tilt = 6, RawSaturation = 7,
  WheelSaturation = 8, Clearance = 9, PhysicalFault = 10
};
inline const char* abort_reason(AbortCode code) noexcept {
  switch (code) {
    case AbortCode::FleetIdentity: return "C01_abort_fleet_identity";
    case AbortCode::Epoch: return "C01_abort_noncontiguous_physics_epoch";
    case AbortCode::MissingSample: return "C01_abort_missing_pre_force_sample";
    case AbortCode::Nonfinite: return "C01_abort_nonfinite_geometry_or_force";
    case AbortCode::Contact: return "C01_abort_physical_contact";
    case AbortCode::Tilt: return "C01_abort_original_tilt_fault";
    case AbortCode::RawSaturation: return "C01_abort_raw_saturation";
    case AbortCode::WheelSaturation: return "C01_abort_wheel_saturation";
    case AbortCode::Clearance: return "C01_abort_conservative_clearance_below_20mm";
    case AbortCode::PhysicalFault: return "C01_abort_original_physical_fault";
    default: return "C01_waiting_for_common_force_anchor";
  }
}

struct GuardDecision {
  std::int64_t epoch_ns = -1, abort_epoch_ns = -1;
  bool common_sample = false, valid = false, aborted = false;
  AbortCode code = AbortCode::None;
  // These values are evidence only when common_sample is true; valid also
  // requires phase/fault/saturation conditions. They are not Euclidean gaps.
  std::array<double, 2> wall_lower_m{}, tilt_padding_m{};
  double pair_projection_lower_m = 0.0;
};

inline std::array<Point, 4> guard_vertices(const GuardBody& body) noexcept {
  const double c = std::cos(body.state[2]), s = std::sin(body.state[2]);
  const std::array<Point, 4> local{{{-0.5, -0.3}, {0.5, -0.3}, {0.5, 0.3}, {-0.5, 0.3}}};
  std::array<Point, 4> world{};
  for (std::size_t i = 0; i < local.size(); ++i)
    world[i] = {body.state[0] + c * local[i][0] - s * local[i][1],
                body.state[1] + s * local[i][0] + c * local[i][1]};
  return world;
}

inline double guard_tilt_padding(const GuardBody& body) noexcept {
  double norm_sq = 0;
  for (const double value : body.quaternion) norm_sq += value * value;
  const double norm = std::sqrt(norm_sq);
  if (!std::isfinite(norm) || std::abs(norm - 1) > execution::kQuaternionUnitNormTolerance)
    return std::numeric_limits<double>::quiet_NaN();
  const double dot = std::abs((body.quaternion[2] * std::sin(body.state[2] / 2) +
                              body.quaternion[3] * std::cos(body.state[2] / 2)) / norm);
  const double radius = std::sqrt(kC01HalfLengthM * kC01HalfLengthM +
    kC01HalfWidthM * kC01HalfWidthM + kC01LinkHalfHeightM * kC01LinkHalfHeightM);
  return 2 * radius * std::sqrt(std::max(0.0, 1 - std::min(1.0, dot * dot)));
}

inline double guard_wall_lower(const std::array<Point, 4>& vertices, double pad) noexcept {
  double lower = std::numeric_limits<double>::infinity();
  for (const auto& p : vertices)
    lower = std::min({lower, p[0] - kC01XMinM, kC01XMaxM - p[0],
      p[1] + kC01CorridorWidthM / 2, kC01CorridorWidthM / 2 - p[1]});
  return lower - pad;
}

inline double guard_pair_projection_lower(const std::array<GuardBody, 2>& bodies,
    const std::array<std::array<Point, 4>, 2>& vertices, double pads) noexcept {
  double lower = -std::numeric_limits<double>::infinity();
  for (const auto& body : bodies) for (std::size_t axis = 0; axis < 2; ++axis) {
    const double c = std::cos(body.state[2]), s = std::sin(body.state[2]);
    const Point n = axis == 0 ? Point{c, s} : Point{-s, c};
    std::array<double, 2> lo{{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()}};
    std::array<double, 2> hi{{-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}};
    for (std::size_t robot = 0; robot < 2; ++robot) for (const auto& p : vertices[robot]) {
      const double value = n[0] * p[0] + n[1] * p[1];
      lo[robot] = std::min(lo[robot], value); hi[robot] = std::max(hi[robot], value);
    }
    lower = std::max(lower, std::max(lo[1] - hi[0], lo[0] - hi[1]) / std::hypot(n[0], n[1]));
  }
  return lower - pads;
}

inline bool guard_clearance_safe(double pair, const std::array<double, 2>& walls) noexcept {
  return std::isfinite(pair) && finite_pair(walls) && pair >= kC01RequiredClearanceM &&
    walls[0] >= kC01RequiredClearanceM && walls[1] >= kC01RequiredClearanceM;
}

class GeometryGuardLatch {
public:
  const GuardDecision& decision() const noexcept { return decision_; }
  const GuardDecision& abort(std::int64_t epoch, AbortCode code) noexcept {
    if (!decision_.aborted) {
      decision_.aborted = true; decision_.valid = false; decision_.code = code;
      decision_.abort_epoch_ns = epoch;
    }
    decision_.epoch_ns = epoch;
    return decision_;
  }
  const GuardDecision& observe(std::int64_t epoch, bool registered, bool identity_valid,
                              const std::array<GuardBody, 2>& bodies) noexcept {
    if (decision_.aborted) { decision_.epoch_ns = epoch; return decision_; }
    if (!registered) {
      if (armed_) return abort(epoch, AbortCode::MissingSample);
      decision_ = GuardDecision{}; decision_.epoch_ns = epoch; return decision_;
    }
    if (!identity_valid) return abort(epoch, AbortCode::FleetIdentity);
    if (epoch < 0 || epoch % execution::kPhysicsStepNs != 0 ||
        (last_common_ns_ >= 0 && epoch != last_common_ns_ + execution::kPhysicsStepNs))
      return abort(epoch, AbortCode::Epoch);
    decision_ = GuardDecision{}; decision_.epoch_ns = epoch; decision_.common_sample = true;
    last_common_ns_ = epoch;
    for (const auto& body : bodies) {
      if (body.epoch_ns != epoch || body.measurement_gap) return abort(epoch, AbortCode::MissingSample);
      for (double value : body.state) if (!std::isfinite(value)) return abort(epoch, AbortCode::Nonfinite);
      if (body.contact) return abort(epoch, AbortCode::Contact);
      if (body.tilt_fault) return abort(epoch, AbortCode::Tilt);
      if (body.physical_fault) return abort(epoch, AbortCode::PhysicalFault);
      if (body.raw_saturated) return abort(epoch, AbortCode::RawSaturation);
      if (body.wheel_saturated) return abort(epoch, AbortCode::WheelSaturation);
    }
    std::array<std::array<Point, 4>, 2> vertices{};
    for (std::size_t robot = 0; robot < 2; ++robot) {
      decision_.tilt_padding_m[robot] = guard_tilt_padding(bodies[robot]);
      if (!std::isfinite(decision_.tilt_padding_m[robot])) return abort(epoch, AbortCode::Nonfinite);
      vertices[robot] = guard_vertices(bodies[robot]);
      decision_.wall_lower_m[robot] = guard_wall_lower(vertices[robot], decision_.tilt_padding_m[robot]);
    }
    decision_.pair_projection_lower_m = guard_pair_projection_lower(bodies, vertices,
      decision_.tilt_padding_m[0] + decision_.tilt_padding_m[1]);
    if (!std::isfinite(decision_.pair_projection_lower_m) ||
        !finite_pair(decision_.wall_lower_m)) return abort(epoch, AbortCode::Nonfinite);
    if (!guard_clearance_safe(decision_.pair_projection_lower_m, decision_.wall_lower_m))
      return abort(epoch, AbortCode::Clearance);
    if (!bodies[0].previous_force_valid || !bodies[1].previous_force_valid) {
      // A newly spawned second plugin needs one predecessor Force record.
      // Bootstrap never publishes a C01 source; a second missing anchor aborts.
      if (armed_ || bootstrap_seen_) return abort(epoch, AbortCode::MissingSample);
      bootstrap_seen_ = true; return decision_;
    }
    armed_ = true; decision_.valid = true; return decision_;
  }
private:
  GuardDecision decision_{};
  std::int64_t last_common_ns_ = -1;
  bool armed_ = false, bootstrap_seen_ = false;
};

struct ForcePrediction {
  Pair requested_raw{}, raw{}, desired{}, memory{}, joint{};
  bool finite = false, raw_saturated = false, wheel_saturated = false;
};
inline ForcePrediction predict_legacy_force(const Pair& state_velocity, Pair reference,
    const Pair& net, const Pair& pre_memory, bool integrating, bool brake,
    double mass, double inertia, double dt) noexcept {
  ForcePrediction result;
  if (brake) reference = {};
  else if (integrating) for (std::size_t i = 0; i < 2; ++i) reference[i] += net[i] * dt;
  const double a = integrating ? net[0] : 0.0, alpha = integrating ? net[1] : 0.0;
  const double fv = -0.3 * std::tanh(0.25 * state_velocity[0] / 0.3);
  const double fw = -0.3 * std::tanh(0.2 * state_velocity[1] / 0.3);
  result.requested_raw = {a + 12 * (reference[0] - state_velocity[0]) - fv,
                         alpha + 16 * (reference[1] - state_velocity[1]) - fw};
  result.raw = {std::clamp(result.requested_raw[0], -1.8, 1.8), std::clamp(result.requested_raw[1], -1.3, 1.3)};
  result.desired = {0.12 * (mass * result.raw[0] / 2 - inertia * result.raw[1] / 0.48),
                    0.12 * (mass * result.raw[0] / 2 + inertia * result.raw[1] / 0.48)};
  const double beta = -std::expm1(-std::max(dt, 0.0) / 0.02);
  for (std::size_t i = 0; i < 2; ++i) {
    result.memory[i] = pre_memory[i] + beta * (result.desired[i] - pre_memory[i]);
    result.joint[i] = std::clamp(result.memory[i], -20.0, 20.0);
  }
  result.raw_saturated = result.raw != result.requested_raw;
  result.wheel_saturated = std::abs(result.joint[0] - result.memory[0]) > 1e-12 ||
    std::abs(result.joint[1] - result.memory[1]) > 1e-12;
  result.finite = finite_pair(result.raw) && finite_pair(result.requested_raw) && finite_pair(result.desired) &&
    finite_pair(result.memory) && finite_pair(result.joint) && mass > 0 && inertia > 0 && dt == 0.001;
  return result;
}

}  // namespace safe_amr::calibration
