#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

namespace distributed_controller {
inline constexpr auto kDiagnosticAuditWaitLimit = std::chrono::seconds(5);
inline constexpr auto kDiagnosticAuditWaitStep = std::chrono::milliseconds(1);

struct AuditBackpressureStatistics {
  std::uint64_t waits = 0;
  double total_wait_s = 0.0, max_wait_s = 0.0;
};

// One executor producer, one independent diagnostics consumer. No mutex is
// held while yielding; acquire tail pairs with the consumer's release store.
template<class Running, class Now, class Sleep, class Duration>
bool audit_slot_available(std::uint64_t head, const std::atomic<std::uint64_t>& tail,
                         std::uint64_t capacity, bool diagnostic,
                         const std::atomic<bool>& failed, const std::atomic<bool>& stop,
                         Running running, AuditBackpressureStatistics& stats,
                         std::uint64_t& peak, Now now, Sleep sleep, Duration limit) {
  const auto occupancy = [&] {
    const auto value = head - tail.load(std::memory_order_acquire);
    peak = std::max(peak, std::min(value, capacity));
    return value;
  };
  if (failed.load(std::memory_order_acquire)) return false;
  if (occupancy() < capacity) return true;
  if (!diagnostic) return false;
  const auto begin = now();
  ++stats.waits;
  bool available = false;
  for (;;) {
    if (failed.load(std::memory_order_acquire) || stop.load(std::memory_order_acquire) || !running()) break;
    if (now() - begin >= limit) break;
    if (occupancy() < capacity) { available = true; break; }
    sleep();
  }
  const auto elapsed = std::chrono::duration<double>(now() - begin).count();
  stats.total_wait_s += elapsed;
  stats.max_wait_s = std::max(stats.max_wait_s, elapsed);
  return available;
}
}  // namespace distributed_controller
