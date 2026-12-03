#pragma once

#include "amr_control_core/controller.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace distributed_controller {

constexpr std::int64_t kControlPeriodNs = 20'000'000;
constexpr double kControlDeadlineS = 0.02;

enum class TransportFault : std::uint8_t {
  None, Malformed, Reordered, FutureSource, Expired, Deadline,
  Unqualified, ExecutionMismatch, LogCapacity, ClockReset, PhysicalFault, TaskFault,
  UnsupportedContract, ControllerFailure, PublicationFailure
};

inline const char* fault_name(TransportFault reason) noexcept {
  switch (reason) {
    case TransportFault::None: return "accepted";
    case TransportFault::Malformed: return "malformed_observation";
    case TransportFault::Reordered: return "reordered_observation";
    case TransportFault::FutureSource: return "future_observation";
    case TransportFault::Expired: return "expired_observation";
    case TransportFault::Deadline: return "control_deadline";
    case TransportFault::Unqualified: return "unqualified_actual_command";
    case TransportFault::ExecutionMismatch: return "actual_execution_mismatch";
    case TransportFault::LogCapacity: return "unrecorded_control_frame";
    case TransportFault::ClockReset: return "simulation_clock_reset";
    case TransportFault::PhysicalFault: return "actual_physical_fault";
    case TransportFault::TaskFault: return "native_task_fault";
    case TransportFault::UnsupportedContract: return "unsupported_execution_contract";
    case TransportFault::ControllerFailure: return "native_controller_failure";
    case TransportFault::PublicationFailure: return "native_publication_failure";
  }
  return "unknown_transport_fault";
}

inline TransportFault time_gate(std::int64_t source_ns, std::int64_t last_source_ns,
                               std::int64_t now_ns, double since_receipt_s,
                               double maximum_age_s) noexcept {
  if (source_ns < 0 || !std::isfinite(since_receipt_s) || since_receipt_s < 0 ||
      !std::isfinite(maximum_age_s) || maximum_age_s <= 0) return TransportFault::Malformed;
  if (source_ns <= last_source_ns) return TransportFault::Reordered;
  if (now_ns < source_ns) return TransportFault::FutureSource;
  if (static_cast<double>(now_ns - source_ns) * 1e-9 > maximum_age_s ||
      since_receipt_s > maximum_age_s) return TransportFault::Expired;
  if (since_receipt_s > kControlDeadlineS) return TransportFault::Deadline;
  return TransportFault::None;
}

inline bool observation_watchdog_expired(std::int64_t source_ns, std::int64_t now_ns,
                                        double maximum_age_s, double wall_gap_s,
                                        bool synchronous_physics_wait) noexcept {
  if (source_ns < 0) return false;
  return static_cast<double>(now_ns - source_ns) * 1e-9 > maximum_age_s ||
    (!synchronous_physics_wait && wall_gap_s > 0.5);
}

// Sequence follows the shared source time rather than a local callback counter.
// Missing an observation therefore cannot give peers different command identities.
inline std::int64_t source_sequence(std::int64_t epoch_ns) noexcept {
  return epoch_ns / kControlPeriodNs + 1;
}

// A diagnostic complete hold can describe a real late application. It does
// not restore the original execution qualification lost at the source gate.
template<class Report> inline bool original_execution_valid(const Report& report) noexcept {
  return report.valid && (!report.diagnostic_execution ||
    (report.diagnostic_original20ms_gate_passed && report.source_steady_ns >= 0 &&
     report.apply_steady_ns >= report.source_steady_ns &&
     report.apply_steady_ns - report.source_steady_ns <= kControlPeriodNs));
}

// The retained source/publication times belong to the original command.
// A late terminal arrival or hold-end after reset cannot renew an old source,
// even when simulation time returns to the same epoch and sequence.
inline bool current_execution_session(std::int64_t source_steady_ns,
                                      std::int64_t publish_steady_ns,
                                      std::int64_t session_barrier_ns) noexcept {
  return session_barrier_ns >= 0 && source_steady_ns >= session_barrier_ns &&
    publish_steady_ns >= source_steady_ns;
}

class ExecutionJoin {
public:
  static constexpr std::size_t kCapacity = 16;
  struct Entry {
    std::int64_t epoch_ns = -1;
    std::int64_t sequence = -1;
    std::array<amr_control_core::ExecutionEvidence, amr_control_core::kMaxRobots> evidence{};
    std::array<bool, amr_control_core::kMaxRobots> seen{};
    bool consumed = false;
  };

  explicit ExecutionJoin(std::size_t count) : count_(count) {
    if (!count || count > amr_control_core::kMaxRobots) {
      throw std::invalid_argument("ExecutionJoin has an invalid robot count");
    }
  }

  void reset() noexcept { for (auto& entry : entries_) entry = Entry{}; }

  bool incompatible(const amr_control_core::ExecutionEvidence& value) const noexcept {
    if (value.robot_id >= count_ || value.epoch_ns < 0 || value.sequence <= 0) return true;
    const auto& entry = entries_[static_cast<std::uint64_t>(value.sequence) % kCapacity];
    return entry.sequence == value.sequence && entry.epoch_ns != value.epoch_ns;
  }

  // Only terminal physics acknowledgements participate. An apply notification
  // cannot supply evidence for motion that has not yet been held.
  bool add(const amr_control_core::ExecutionEvidence& value) noexcept {
    if (value.robot_id >= count_ || value.epoch_ns < 0 || value.sequence <= 0 ||
        value.status != 2 || !value.complete || incompatible(value)) return false;
    auto& entry = entries_[static_cast<std::uint64_t>(value.sequence) % kCapacity];
    if (entry.sequence != value.sequence || entry.epoch_ns != value.epoch_ns) {
      entry = Entry{};
      entry.sequence = value.sequence;
      entry.epoch_ns = value.epoch_ns;
    }
    if (entry.consumed) return false;
    if (entry.seen[value.robot_id]) {
      // A repeated terminal report may not overwrite a prior rejected hold.
      // The first final report is the physical record for this command.
      return false;
    }
    entry.evidence[value.robot_id] = value;
    entry.seen[value.robot_id] = true;
    for (std::size_t i = 0; i < count_; ++i) if (!entry.seen[i]) return false;
    return true;
  }

  Entry* take(std::int64_t sequence) noexcept {
    auto& entry = entries_[static_cast<std::uint64_t>(sequence) % kCapacity];
    if (entry.sequence != sequence || entry.consumed) return nullptr;
    for (std::size_t i = 0; i < count_; ++i) if (!entry.seen[i]) return nullptr;
    entry.consumed = true;
    return &entry;
  }

private:
  std::size_t count_;
  std::array<Entry, kCapacity> entries_{};
};

}  // namespace distributed_controller
