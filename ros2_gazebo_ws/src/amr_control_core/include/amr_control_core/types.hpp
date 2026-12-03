#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace amr_control_core {

using Vec2 = std::array<double, 2>;
using Vec3 = std::array<double, 3>;
using Vec6 = std::array<double, 6>;
using State = std::array<double, 5>;  // world x,y,yaw, body speed,yaw rate
using Mat6 = std::array<Vec6, 6>;
using Gain = std::array<Vec2, 2>;
constexpr std::size_t kMaxRobots = 8;
constexpr std::size_t kMaxRows = 512;
constexpr double kPi = 3.141592653589793238462643383279502884;

// A well-formed observation can request a control contract for which the
// selected model has no certificate. Keep this separate from input decoding.
class UnsupportedControlContract : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

template<std::size_t N> inline double dot(const std::array<double, N>& a,
                                         const std::array<double, N>& b) noexcept {
  double result = 0.0;
  for (std::size_t i = 0; i < N; ++i) result += a[i] * b[i];
  return result;
}
template<std::size_t N> inline bool finite(const std::array<double, N>& a) noexcept {
  for (double value : a) if (!std::isfinite(value)) return false;
  return true;
}

struct InputBox {
  Vec2 lower{};
  Vec2 upper{};
  bool valid() const noexcept {
    return finite(lower) && finite(upper) && lower[0] <= upper[0] && lower[1] <= upper[1];
  }
  bool contains(const Vec2& value, double tolerance = 1e-10) const noexcept {
    return finite(value) && value[0] >= lower[0] - tolerance && value[0] <= upper[0] + tolerance &&
      value[1] >= lower[1] - tolerance && value[1] <= upper[1] + tolerance;
  }
  Vec2 clip(const Vec2& value) const noexcept {
    return {std::clamp(value[0], lower[0], upper[0]), std::clamp(value[1], lower[1], upper[1])};
  }
  double support(const Vec2& direction) const noexcept {
    return direction[0] * (direction[0] >= 0 ? upper[0] : lower[0]) +
      direction[1] * (direction[1] >= 0 ? upper[1] : lower[1]);
  }
};

struct Rectangle {
  double half_length = 0.5;
  double half_width = 0.3;
  double radius() const noexcept { return std::hypot(half_length, half_width); }
};
struct GeometryParameters {
  double epsilon_d = 0.001;
  double epsilon_s = 0.001;
  double kappa = 100.0;
  double pair_clearance = 0.02;
  double wall_clearance = 0.02;
};
struct BrakingParameters {
  double a_eff = 1.0;
  double eta = 0.9;
  double epsilon_h = 0.0001;
  double k2 = 2.0;
  double k1 = -1.0;  // positive only for the declared linear-barrier ablation
};
struct DriveParameters {
  double b_v = 1.0;
  double b_omega = 1.0;
  double a_min = -1.8;
  double a_max = 1.8;
  double alpha_max = 1.3;
  double damping_v_bound = 0.3;
  double damping_omega_bound = 0.3;
  double damping_v_slope = 0.25;
  double damping_omega_slope = 0.2;
  double residual_v_bound = 0.0;
  double residual_omega_bound = 0.0;
  bool reserve_residual_in_raw_authority = true;
  Vec2 gains() const noexcept { return {b_v, b_omega}; }
  Vec2 residual_bounds() const noexcept { return {residual_v_bound, residual_omega_bound}; }
  Vec2 net_limits() const noexcept {
    return {std::min(b_v * a_max, -b_v * a_min) - damping_v_bound -
              (reserve_residual_in_raw_authority ? residual_v_bound : 0.0),
            b_omega * alpha_max - damping_omega_bound -
              (reserve_residual_in_raw_authority ? residual_omega_bound : 0.0)};
  }
};
enum class MotionMode { CRUISE, PASS, YIELD_BRAKE, YIELD_REV_CRUISE, YIELD_REV_STOP, YIELD_HOLD };
inline const char* motion_mode_name(MotionMode mode) noexcept {
  switch (mode) {
    case MotionMode::CRUISE: return "CRUISE"; case MotionMode::PASS: return "PASS";
    case MotionMode::YIELD_BRAKE: return "YIELD_BRAKE";
    case MotionMode::YIELD_REV_CRUISE: return "YIELD_REV_CRUISE";
    case MotionMode::YIELD_REV_STOP: return "YIELD_REV_STOP";
    case MotionMode::YIELD_HOLD: return "YIELD_HOLD";
  }
  return "INVALID";
}
inline MotionMode motion_mode(const std::string& name) {
  if (name == "CRUISE") return MotionMode::CRUISE;
  if (name == "PASS") return MotionMode::PASS;
  if (name == "YIELD_BRAKE") return MotionMode::YIELD_BRAKE;
  if (name == "YIELD_REV_CRUISE") return MotionMode::YIELD_REV_CRUISE;
  if (name == "YIELD_REV_STOP") return MotionMode::YIELD_REV_STOP;
  if (name == "YIELD_HOLD") return MotionMode::YIELD_HOLD;
  throw std::invalid_argument("Unknown motion mode");
}
struct StoppingParameters {
  double dt = 0.02;
  double v_max = 0.6;
  double v_min = -0.1;
  double omega_max = 0.6;
  double omega_max_reverse = 0.5;
  double k_v = 2.0;
  double k_omega = 2.0;
  double a_stop = 0.5;
  double alpha_stop = 0.5;
  double gamma_v = 2.0;
  double gamma_omega = 2.0;
  double speed_tube_v = 0.0;
  double speed_tube_w = 0.0;
};
struct ParallelParameters {
  double angle_activation = 6.0 * kPi / 180.0;
  double clearance_activation = 0.15;
  double k_omega = 2.0;
};
struct WallSamplingParameters {
  double dt = 0.02;
  int substeps = 10;
  double reserve = 0.0005;
  bool state_assertions_in_qp = false;
  double dt_sub() const noexcept { return dt / substeps; }
};
struct Wall {
  Vec2 normal{};
  double offset = 0.0;
  std::string label = "wall";
};
struct AffineConstraint {
  Vec2 normal{};
  double offset = 0.0;
  std::string label;
  std::string family = "safety";
  double weight = 1.0;
  double residual(const Vec2& control) const noexcept { return dot(normal, control) + offset; }
};
struct CLFConstraint {
  Vec2 normal{};
  double offset = 0.0;
};
template<typename T, std::size_t Capacity> struct FixedBuffer {
  std::array<T, Capacity> values{};
  std::size_t size = 0;
  // Construct the complete workspace once. Keeping nested string/row arrays
  // out of callers' inline bodies also bounds GCC's compilation memory.
  // Copies touch only active entries and preserve the destination's reserves.
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#endif
  FixedBuffer() = default;
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#endif
  FixedBuffer(const FixedBuffer& source) : FixedBuffer() { *this = source; }
  FixedBuffer& operator=(const FixedBuffer& source) {
    if (this != &source) {
      for (std::size_t k = 0; k < source.size; ++k) values[k] = source.values[k];
      size = source.size;
    }
    return *this;
  }
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#endif
  ~FixedBuffer() = default;
  void clear() noexcept { size = 0; }
  T& push(const T& value) {
    if (size == Capacity) throw std::length_error("Control workspace capacity exceeded");
    values[size] = value;
    return values[size++];
  }
  T& operator[](std::size_t i) noexcept { return values[i]; }
  const T& operator[](std::size_t i) const noexcept { return values[i]; }
  T* begin() noexcept { return values.data(); }
  T* end() noexcept { return values.data() + size; }
  const T* begin() const noexcept { return values.data(); }
  const T* end() const noexcept { return values.data() + size; }
};
using RowBuffer = FixedBuffer<AffineConstraint, kMaxRows>;
struct GeometryEvaluation {
  double value = 0.0;
  Vec6 gradient{};
  Mat6 hessian{};
  std::size_t dimension = 3;
};
struct Kinematics {
  Vec3 qdot{};
  Vec3 drift{};
  std::array<Vec2, 3> gains{};
};
struct HOCBFEvaluation {
  double h = 0.0;
  double hdot = 0.0;
  double lf2 = 0.0;
  double psi1 = 0.0;
  double drift = 0.0;
  Gain gains{};
  std::size_t body_count = 1;
  // Period rows retain their original units and coefficients in audit records.
  bool from_cycle = false;
  double required_acceleration = 0.0, acceleration_error = 0.0, remainder_rate = 0.0, dt = 0.0;
  std::array<int, 2> corners{};
};

}  // namespace amr_control_core
