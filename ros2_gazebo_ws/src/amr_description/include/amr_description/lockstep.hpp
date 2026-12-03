#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>

namespace safe_amr::lockstep {

enum class Outcome { Released, Interrupted, Timeout };

// Called on the physics thread before integrating the source epoch. Receipt
// callbacks notify with this same mutex after updating their command slots.
template<class Ready, class Interrupted, class Advance>
Outcome cycle(std::condition_variable& changed, std::unique_lock<std::mutex>& lock,
              std::chrono::steady_clock::time_point deadline, Ready ready,
              Interrupted interrupted, Advance advance) {
  const bool received = changed.wait_until(lock, deadline, [&] {
    return interrupted() || ready();
  });
  if (interrupted()) return Outcome::Interrupted;
  if (!received) return Outcome::Timeout;
  advance();
  return Outcome::Released;
}

}  // namespace safe_amr::lockstep
