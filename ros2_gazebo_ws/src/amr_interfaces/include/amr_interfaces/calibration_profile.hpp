#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace amr_interfaces::calibration_profile {

enum class Transition : std::uint8_t { Same = 0, Reversal = 1, Zero = 2, Brake = 3 };
constexpr std::size_t kWarmHolds = 10, kProfileHolds = 11;
constexpr std::int64_t kHoldNs = 20'000'000;
using Pair = std::array<double, 2>;

inline bool valid_c02(std::uint8_t axis, double pulse, std::uint8_t transition) noexcept {
  return transition <= 3 && std::isfinite(pulse) &&
    ((axis == 0 && std::abs(pulse) == 0.05) || (axis == 1 && std::abs(pulse) == 0.03));
}

struct Intent { Pair net{}; bool brake = true; };
inline Intent c02_intent(std::uint8_t axis, double pulse, std::uint8_t transition,
                         std::size_t index, bool active) noexcept {
  Intent result;
  if (!valid_c02(axis, pulse, transition) || !active || index >= kProfileHolds) return result;
  if (index == kWarmHolds && transition == static_cast<std::uint8_t>(Transition::Brake)) return result;
  result.brake = false;
  result.net[axis] = index < kWarmHolds || transition == 0 ? pulse : transition == 1 ? -pulse : 0.0;
  return result;
}

// The physics owner advances this schedule only on actual apply. Receipt
// cannot advance it. A CAL stop ends the sequence; later motion is refused.
class C02Schedule {
public:
  bool permits(std::int64_t source, std::uint8_t axis, double pulse, std::uint8_t transition,
               bool active, bool brake, const Pair& net) const noexcept {
    if (!valid_c02(axis, pulse, transition) || source < 0 || source % kHoldNs) return false;
    if (!active) return brake && net == Pair{};
    if (brake) return net == Pair{};
    if (stopped_ || index_ >= kProfileHolds || (anchor_ >= 0 &&
        (source < anchor_ || source - anchor_ != static_cast<std::int64_t>(index_) * kHoldNs))) return false;
    const auto expected = c02_intent(axis, pulse, transition, index_, true);
    return !expected.brake && net == expected.net;
  }
  void applied(std::int64_t source, bool active, bool brake) noexcept {
    if (!active) return;
    if (brake) { stopped_ = true; return; }
    if (anchor_ < 0) anchor_ = source;
    ++index_;
  }
  std::size_t index() const noexcept { return index_; }
private:
  std::int64_t anchor_ = -1;
  std::size_t index_ = 0;
  bool stopped_ = false;
};

}  // namespace amr_interfaces::calibration_profile
