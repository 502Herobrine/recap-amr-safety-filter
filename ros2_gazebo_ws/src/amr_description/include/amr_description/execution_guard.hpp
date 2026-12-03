#pragma once

#include <array>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>

namespace safe_amr::execution {

constexpr std::int64_t kPeriodNs = 20'000'000;
constexpr std::int64_t kPhysicsStepNs = 1'000'000;
constexpr std::int64_t kStartupStableNs = 100'000'000;
constexpr double kRestLimit = 0.001;
constexpr double kQuaternionUnitNormTolerance = 1e-8;
constexpr int kStartupMotionSchemaVersion = 2;

inline void notify_physics_waiter(std::mutex& gate_mutex, std::condition_variable& changed) {
  // The command slot has its own mutex. Synchronize notification with the
  // physics wait mutex after releasing that slot, closing the check/wait gap.
  std::lock_guard<std::mutex> lock(gate_mutex);
  changed.notify_all();
}

inline bool command_watchdog_expired(bool active, std::int64_t epoch_ns,
                                    std::int64_t source_ns, double timeout_s,
                                    double wall_gap_s, bool synchronous_physics_wait) noexcept {
  return !active || epoch_ns - source_ns > std::llround(timeout_s * 1e9) ||
    (!synchronous_physics_wait && wall_gap_s > 0.5);
}

template<std::size_t Capacity>
class SourceTimestamps {
  static_assert(Capacity > 0, "Source timestamp capacity must be positive");
public:
  bool record(std::int64_t epoch_ns, std::int64_t steady_ns) noexcept {
    if (epoch_ns < 0 || epoch_ns % kPeriodNs != 0 || steady_ns < 0) return false;
    values_[static_cast<std::uint64_t>(epoch_ns / kPeriodNs) % Capacity] = {epoch_ns, steady_ns};
    return true;
  }

  std::int64_t lookup(std::int64_t epoch_ns) const noexcept {
    if (epoch_ns < 0 || epoch_ns % kPeriodNs != 0) return -1;
    const auto& value = values_[static_cast<std::uint64_t>(epoch_ns / kPeriodNs) % Capacity];
    return value.epoch_ns == epoch_ns ? value.steady_ns : -1;
  }

  void reset() noexcept { values_.fill(Timestamp{}); }

private:
  struct Timestamp { std::int64_t epoch_ns = -1, steady_ns = -1; };
  std::array<Timestamp, Capacity> values_{};
};

inline bool physical_rest(double body_v, double yaw_rate) noexcept {
  return std::isfinite(body_v) && std::isfinite(yaw_rate) &&
    std::abs(body_v) <= kRestLimit && std::abs(yaw_rate) <= kRestLimit;
}

enum class GroundWheelSupport { None, Left, Right };

inline GroundWheelSupport ground_wheel_support(const std::string& other_model,
                                               const std::string& own_collision) noexcept {
  if (other_model != "floor" && other_model != "ground_plane") return GroundWheelSupport::None;
  const bool left = own_collision.find("left_wheel") != std::string::npos;
  const bool right = own_collision.find("right_wheel") != std::string::npos;
  if (left == right) return GroundWheelSupport::None;
  return left ? GroundWheelSupport::Left : GroundWheelSupport::Right;
}

struct StartupPose {
  std::array<double, 3> position{};
  // The complete unmodified WorldPose quaternion, in xyz,w order.
  std::array<double, 4> quaternion{{0, 0, 0, 1}};
};

struct StartupMotion {
  bool valid = false, quaternion_unit = false;
  std::int64_t previous_stamp_ns = -1, dt_ns = 0;
  // R_previous^T delta_position / dt and principal Log(q_previous^-1 q_now)
  // / dt, in the previous base_link frame. Invalid values stay zero; valid
  // must be true before any of these channels can qualify startup.
  std::array<double, 6> velocity{};
};

class StartupMotionTracker {
public:
  const StartupMotion& observe(std::int64_t epoch_ns, const StartupPose& pose) noexcept {
    motion_ = StartupMotion{};
    std::array<double, 4> quaternion{};
    motion_.quaternion_unit = normalize_unit(pose.quaternion, quaternion);
    bool position_finite = true;
    for (double value : pose.position) position_finite = position_finite && std::isfinite(value);
    const bool pose_valid = position_finite && motion_.quaternion_unit;
    if (previous_seen_) {
      motion_.previous_stamp_ns = previous_epoch_ns_;
      const bool difference_fits = !(
        (previous_epoch_ns_ > 0 && epoch_ns < std::numeric_limits<std::int64_t>::min() + previous_epoch_ns_) ||
        (previous_epoch_ns_ < 0 && epoch_ns > std::numeric_limits<std::int64_t>::max() + previous_epoch_ns_));
      if (difference_fits) motion_.dt_ns = epoch_ns - previous_epoch_ns_;
      if (difference_fits && epoch_ns >= 0 && previous_epoch_ns_ >= 0 &&
          motion_.dt_ns == kPhysicsStepNs && pose_valid && previous_pose_valid_) {
        std::array<double, 3> delta{};
        for (std::size_t i = 0; i < 3; ++i) delta[i] = pose.position[i] - previous_position_[i];
        const auto first = cross(previous_quaternion_, delta);
        const auto second = cross(previous_quaternion_, first);
        const double dt = static_cast<double>(motion_.dt_ns) * 1e-9;
        std::array<double, 6> velocity{};
        for (std::size_t i = 0; i < 3; ++i)
          velocity[i] = (delta[i] - 2 * previous_quaternion_[3] * first[i] + 2 * second[i]) / dt;
        const auto product = cross(previous_quaternion_, quaternion);
        std::array<double, 3> relative{};
        double scalar = previous_quaternion_[3] * quaternion[3];
        for (std::size_t i = 0; i < 3; ++i) {
          relative[i] = previous_quaternion_[3] * quaternion[i] - quaternion[3] * previous_quaternion_[i] - product[i];
          scalar += previous_quaternion_[i] * quaternion[i];
        }
        // q and -q encode the same rotation. Choose the principal logarithm
        // before dividing by dt, including when the stored signs change.
        if (scalar < 0) {
          scalar = -scalar;
          for (double& value : relative) value = -value;
        }
        const double norm = std::hypot(relative[0], relative[1], relative[2]);
        const double factor = norm != 0 ? 2 * std::atan2(norm, scalar) / norm : 0;
        for (std::size_t i = 0; i < 3; ++i) velocity[i + 3] = factor * relative[i] / dt;
        bool finite = true;
        for (double value : velocity) finite = finite && std::isfinite(value);
        if (finite) { motion_.velocity = velocity; motion_.valid = true; }
      }
    }
    // A gap, duplicate, rollback or invalid pose cannot contribute motion.
    // Keep the immediate raw predecessor so a subsequent record starts a
    // fresh interval; invalid pose data cannot be reused as a valid anchor.
    previous_seen_ = epoch_ns >= 0;
    previous_epoch_ns_ = epoch_ns;
    previous_pose_valid_ = previous_seen_ && pose_valid;
    previous_position_ = pose.position;
    previous_quaternion_ = quaternion;
    return motion_;
  }

  void reset() noexcept {
    previous_seen_ = previous_pose_valid_ = false;
    previous_epoch_ns_ = -1;
    previous_position_.fill(0); previous_quaternion_.fill(0);
    motion_ = StartupMotion{};
  }

private:
  static bool normalize_unit(const std::array<double, 4>& raw,
                             std::array<double, 4>& normalized) noexcept {
    double squared = 0;
    for (double value : raw) {
      if (!std::isfinite(value)) return false;
      squared += value * value;
    }
    const double norm = std::sqrt(squared);
    if (!std::isfinite(norm) || std::abs(norm - 1) > kQuaternionUnitNormTolerance) return false;
    for (std::size_t i = 0; i < 4; ++i) normalized[i] = raw[i] / norm;
    return true;
  }

  template<std::size_t N, std::size_t M>
  static std::array<double, 3> cross(const std::array<double, N>& a,
                                   const std::array<double, M>& b) noexcept {
    static_assert(N >= 3 && M >= 3, "Cross product requires three components");
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  }

  bool previous_seen_ = false, previous_pose_valid_ = false;
  std::int64_t previous_epoch_ns_ = -1;
  std::array<double, 3> previous_position_{};
  std::array<double, 4> previous_quaternion_{};
  StartupMotion motion_{};
};

struct StartupSample {
  bool left_ground = false, right_ground = false, fault_free = false;
  bool motion_valid = false, quaternion_unit = false;
  // Complete pose motion in the previous base frame and both wheel rims.
  std::array<double, 6> base_velocity{};
  std::array<double, 2> rim_velocity{};
  // Original engine World/Relative six-dimensional velocities are retained.
  // Their finiteness and the Controller's Relative vx/wz rest are independent
  // requirements; no raw vertical channel is replaced with zero.
  std::array<double, 6> raw_world_velocity{}, raw_relative_velocity{};
};

inline bool startup_raw_velocity_finite(const StartupSample& sample) noexcept {
  for (double value : sample.raw_world_velocity) if (!std::isfinite(value)) return false;
  for (double value : sample.raw_relative_velocity) if (!std::isfinite(value)) return false;
  return true;
}

inline bool startup_rest(const StartupSample& sample) noexcept {
  if (!sample.motion_valid || !sample.quaternion_unit || !startup_raw_velocity_finite(sample) ||
      std::abs(sample.raw_relative_velocity[0]) > kRestLimit ||
      std::abs(sample.raw_relative_velocity[5]) > kRestLimit) return false;
  for (double value : sample.base_velocity)
    if (!std::isfinite(value) || std::abs(value) > kRestLimit) return false;
  for (double value : sample.rim_velocity)
    if (!std::isfinite(value) || std::abs(value) > kRestLimit) return false;
  return true;
}

inline bool startup_conditions(const StartupSample& sample) noexcept {
  return sample.left_ground && sample.right_ground && sample.fault_free && startup_rest(sample);
}

class StartupAdmission {
public:
  bool observe(std::int64_t epoch_ns, const StartupSample& sample) noexcept {
    if (epoch_ns < 0) { reset(); return false; }
    const bool contiguous = last_epoch_ns_ >= 0 && epoch_ns > last_epoch_ns_ &&
      epoch_ns - last_epoch_ns_ == kPhysicsStepNs;
    last_epoch_ns_ = epoch_ns;
    if (!startup_conditions(sample)) {
      stable_since_ns_ = -1; stable_ns_ = 0; admissible_ = false;
      return false;
    }
    if (!contiguous || stable_since_ns_ < 0) stable_since_ns_ = epoch_ns;
    stable_ns_ = epoch_ns - stable_since_ns_;
    // The first qualifying motion record anchors the interval. 101 complete
    // 1 ms motion records enclose 100 ms and need one additional pose anchor;
    // duplicates and missing records restart the qualification interval.
    admissible_ = stable_ns_ >= kStartupStableNs;
    return admissible_;
  }
  void reset() noexcept {
    last_epoch_ns_ = stable_since_ns_ = -1; stable_ns_ = 0; admissible_ = false;
  }
  bool admissible() const noexcept { return admissible_; }
  std::int64_t stable_ns() const noexcept { return stable_ns_; }
  std::int64_t stable_since_ns() const noexcept { return stable_since_ns_; }
private:
  std::int64_t last_epoch_ns_ = -1, stable_since_ns_ = -1, stable_ns_ = 0;
  bool admissible_ = false;
};

// A synchronous plant obtains its normal command only through the common
// physics gate, including before startup. Asynchronous plants retain theirs.
inline bool asynchronous_motion_allowed(bool synchronous_control) noexcept {
  return !synchronous_control;
}

inline bool source_publication_allowed(bool synchronous_control, bool started) noexcept {
  return !synchronous_control || started;
}

struct Timing {
  std::uint64_t sequence = 0;
  std::int64_t header_source_ns = -1, source_ns = -1;
  std::int64_t not_before_ns = -1, not_after_ns = -1, hold_until_ns = -1;
  bool qualified = false, brake = false;
};

inline bool native_contract(const Timing& timing) noexcept {
  if (!timing.sequence || timing.brake) return true;
  if (!timing.qualified || timing.source_ns < 0 || timing.header_source_ns != timing.source_ns ||
      timing.not_before_ns < timing.source_ns || timing.not_after_ns < timing.not_before_ns ||
      timing.not_before_ns > std::numeric_limits<std::int64_t>::max() - kPeriodNs) return false;
  return timing.sequence == static_cast<std::uint64_t>(timing.source_ns / kPeriodNs + 1) &&
    timing.hold_until_ns == timing.not_before_ns + kPeriodNs;
}

inline bool current_motion_session(const Timing& timing, std::int64_t publish_steady_ns,
                                   std::int64_t minimum_publish_steady_ns) noexcept {
  return !timing.sequence || timing.brake || (minimum_publish_steady_ns >= 0 &&
    publish_steady_ns >= minimum_publish_steady_ns);
}

inline bool synchronous_source(const Timing& timing, std::int64_t source_ns) noexcept {
  return timing.sequence && !timing.brake && source_ns >= 0 && source_ns % kPeriodNs == 0 &&
    timing.source_ns == source_ns && timing.not_before_ns == source_ns &&
    timing.not_after_ns == source_ns && native_contract(timing);
}

inline bool expired_or_reordered(const Timing& timing, std::int64_t epoch_ns,
                                 std::int64_t last_source_ns, std::int64_t timeout_ns) noexcept {
  return timing.header_source_ns < 0 || epoch_ns < timing.header_source_ns || timeout_ns < 0 ||
    timing.header_source_ns <= last_source_ns || epoch_ns - timing.header_source_ns > timeout_ns ||
    (timing.sequence && epoch_ns > timing.not_after_ns);
}

inline bool complete_hold(std::int64_t epoch_ns, std::int64_t hold_until_ns,
                          double measured_duration_s, bool interrupted) noexcept {
  return !interrupted && epoch_ns == hold_until_ns && std::isfinite(measured_duration_s) &&
    std::abs(measured_duration_s - 0.02) <= 1e-12;
}

// Integer wall times preserve the inclusive original 20 ms deadline.
inline bool within_deadline(std::int64_t source_steady_ns, std::int64_t finish_steady_ns) noexcept {
  return source_steady_ns >= 0 && finish_steady_ns >= source_steady_ns &&
    finish_steady_ns - source_steady_ns <= kPeriodNs;
}

inline bool legal_ground_support(const std::string& other_model,
                                 const std::string& own_collision) noexcept {
  if (other_model != "floor" && other_model != "ground_plane") return false;
  return own_collision.find("left_wheel") != std::string::npos ||
    own_collision.find("right_wheel") != std::string::npos ||
    own_collision.find("caster") != std::string::npos;
}

}  // namespace safe_amr::execution
