#pragma once

#include "amr_description/execution_guard.hpp"
#include <array>
#include <cmath>
#include <cstdint>

namespace safe_amr::calibration {

using Pair = std::array<double, 2>;
constexpr std::uint8_t kPreNextIIR = 1;
constexpr std::uint8_t kCalibrationScope = 1;

inline bool finite_pair(const Pair& value) noexcept {
  return std::isfinite(value[0]) && std::isfinite(value[1]);
}

struct ForceRecord {
  std::int64_t epoch_ns = -1;
  Pair memory{}, desired{}, joint{}, raw{}, unclipped_raw{};
  std::array<bool, 2> raw_saturated{}, wheel_saturated{};
  bool valid = false;
};

struct PreMemory {
  std::int64_t epoch_ns = -1, last_force_epoch_ns = -1, next_dt_ns = 0;
  Pair memory{};
  bool valid = false;
};

// A ready/deactivation callback may change the current session after an
// apply receipt is published and before that epoch's force row is written.
// Keep the physics epoch's session, including peer apply before its update.
class ForceSessionRecord {
public:
  void begin(std::int64_t epoch, std::uint64_t current) noexcept {
    if (epoch != epoch_) { epoch_ = epoch; generation_ = current; }
  }
  void applied(std::int64_t epoch, std::uint64_t actual) noexcept {
    epoch_ = epoch; generation_ = actual;
  }
  std::uint64_t generation() const noexcept { return generation_; }
private:
  std::int64_t epoch_ = -1;
  std::uint64_t generation_ = 0;
};

// Only the physics thread writes this buffer. A source copies PreMemory before
// commit_force, so later IIR updates cannot mutate an already published source.
class MemoryPhaseBuffer {
public:
  const ForceRecord& last_force() const noexcept { return last_; }

  PreMemory before_next(std::int64_t epoch_ns, const Pair& internal_memory) const noexcept {
    PreMemory result;
    result.epoch_ns = epoch_ns;
    result.last_force_epoch_ns = last_.epoch_ns;
    result.memory = internal_memory;
    if (epoch_ns >= execution::kPhysicsStepNs && last_.epoch_ns >= 0 && epoch_ns > last_.epoch_ns)
      result.next_dt_ns = epoch_ns - last_.epoch_ns;
    result.valid = last_.valid && finite_pair(internal_memory) && internal_memory == last_.memory &&
      result.next_dt_ns == execution::kPhysicsStepNs;
    return result;
  }

  void commit_force(std::int64_t epoch_ns, const Pair& memory, const Pair& desired,
                    const Pair& joint, const Pair& raw, const Pair& unclipped_raw,
                    const std::array<bool, 2>& raw_saturated,
                    const std::array<bool, 2>& wheel_saturated) noexcept {
    last_ = {epoch_ns, memory, desired, joint, raw, unclipped_raw,
             raw_saturated, wheel_saturated,
             epoch_ns >= 0 && finite_pair(memory) && finite_pair(desired) &&
               finite_pair(joint) && finite_pair(raw) && finite_pair(unclipped_raw)};
  }

  void reset() noexcept { last_ = ForceRecord{}; }

private:
  ForceRecord last_{};
};

// Structural calibration timing preserves the original period/window/deadline.
// It deliberately has a different authority type: qualified=false, no history.
inline bool calibration_timing(const execution::Timing& timing) noexcept {
  if (!timing.sequence || timing.qualified || timing.source_ns < 0 ||
      timing.header_source_ns != timing.source_ns || timing.source_ns % execution::kPeriodNs != 0 ||
      timing.not_before_ns != timing.source_ns || timing.not_after_ns != timing.source_ns ||
      timing.source_ns > std::numeric_limits<std::int64_t>::max() - execution::kPeriodNs) return false;
  return timing.sequence == static_cast<std::uint64_t>(timing.source_ns / execution::kPeriodNs + 1) &&
    timing.hold_until_ns == timing.source_ns + execution::kPeriodNs;
}

inline bool c01_pulse(std::uint8_t axis, double signed_value) noexcept {
  if (!std::isfinite(signed_value)) return false;
  const double magnitude = std::abs(signed_value);
  return axis == 0 ? (magnitude == 0.02 || magnitude == 0.05 || magnitude == 0.08) :
    axis == 1 && (magnitude == 0.01 || magnitude == 0.03 || magnitude == 0.05);
}

inline bool c01_intent(std::uint8_t axis, double pulse, bool inactive_or_stopping,
                       bool brake, const Pair& net) noexcept {
  if (!c01_pulse(axis, pulse) || !finite_pair(net)) return false;
  if (inactive_or_stopping) return brake && net == Pair{};
  Pair expected{}; expected[axis] = pulse;
  return !brake && net == expected;
}

inline bool source_apply_binding(const PreMemory& source, const PreMemory& apply,
                                 std::uint8_t phase) noexcept {
  return phase == kPreNextIIR && source.valid && apply.valid &&
    source.epoch_ns == apply.epoch_ns && source.last_force_epoch_ns == apply.last_force_epoch_ns &&
    source.next_dt_ns == execution::kPhysicsStepNs && apply.next_dt_ns == execution::kPhysicsStepNs &&
    source.memory == apply.memory;
}

}  // namespace safe_amr::calibration
