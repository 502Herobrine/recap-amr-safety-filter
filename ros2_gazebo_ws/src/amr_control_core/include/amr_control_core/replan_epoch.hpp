#pragma once

#include "amr_control_core/types.hpp"
#include <cstdint>

namespace amr_control_core {

// A planning phase belongs to the common source epoch. A lost observation is
// a broken hold contract, so it cannot silently shift a local call counter.
class ReplanEpochSchedule {
public:
  ReplanEpochSchedule(std::int64_t hold_ns, std::size_t stride)
  : hold_ns_(hold_ns), stride_(stride) {
    if (hold_ns <= 0 || stride == 0)
      throw std::invalid_argument("Positive DMPC hold period and planning stride required");
  }

  bool advance(std::int64_t source_ns) {
    if (source_ns < 0) throw std::invalid_argument("Negative DMPC source epoch");
    if (origin_ns_ < 0) {
      origin_ns_ = previous_ns_ = source_ns;
      return true;
    }
    if (source_ns - previous_ns_ != hold_ns_)
      throw UnsupportedControlContract("DMPC requires consecutive common source epochs before plan activation");
    previous_ns_ = source_ns;
    return static_cast<std::uint64_t>((source_ns - origin_ns_) / hold_ns_) % stride_ == 0;
  }

  void reset() noexcept { origin_ns_ = previous_ns_ = -1; }
  std::int64_t origin_ns() const noexcept { return origin_ns_; }
  std::int64_t previous_ns() const noexcept { return previous_ns_; }

private:
  std::int64_t hold_ns_, origin_ns_ = -1, previous_ns_ = -1;
  std::size_t stride_;
};

}  // namespace amr_control_core
