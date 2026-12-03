#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace amr_interfaces::diagnostic_execution {
constexpr std::int64_t kControlNs = 20'000'000;
constexpr std::size_t kMaxFleet = 8;

// The strict MAIN transport keeps its original NET and raw bounds. Explicit
// diagnostic transport measures finite NET requests at the original physical
// raw box, including the native raw-boundary candidate. The actuator's force,
// effort, saturation and watchdog paths remain authoritative and unchanged.
inline bool command_input_domain(const std::array<double, 2>& raw,
    const std::array<double, 2>& net, bool explicit_diagnostic_packet) noexcept {
  for (double value : raw) if (!std::isfinite(value)) return false;
  for (double value : net) if (!std::isfinite(value)) return false;
  const double raw_tolerance = explicit_diagnostic_packet ? 2e-10 : 1e-8;
  if (std::abs(raw[0]) > 1.8 + raw_tolerance || std::abs(raw[1]) > 1.3 + raw_tolerance) return false;
  return explicit_diagnostic_packet || (std::abs(net[0]) <= 1.5 + 1e-8 && std::abs(net[1]) <= 1.0 + 1e-8);
}
enum class Code : std::uint8_t {
  Disabled, Accepted, CalibrationIgnored, ParameterMismatch, Shape,
  SourceMismatch, PublicationOrder
};
inline const char* name(Code code) noexcept {
  switch (code) {
    case Code::Disabled: return "diagnostic_disabled";
    case Code::Accepted: return "diagnostic_same_source_shape_accepted";
    case Code::CalibrationIgnored: return "diagnostic_calibration_ignored";
    case Code::ParameterMismatch: return "diagnostic_node_plugin_parameter_mismatch";
    case Code::Shape: return "diagnostic_original_synchronous_shape_rejected";
    case Code::SourceMismatch: return "diagnostic_original_source_mismatch";
    case Code::PublicationOrder: return "diagnostic_publication_order_rejected";
  }
  return "unknown_diagnostic_transport";
}
struct View {
  std::int64_t header_ns = -1, source_ns = -1, not_before_ns = -1, not_after_ns = -1, hold_until_ns = -1;
  std::int64_t receipt_steady_ns = -1, publish_steady_ns = -1;
  std::uint64_t sequence = 0;
  bool diagnostic = false, original_qualified = false, brake = true;
};
// This accepts only the original source/time/20ms shape. Qualification remains
// the original recorded bit; diagnostic transport never changes it to true.
inline bool original_synchronous_shape(const View& v) noexcept {
  return v.source_ns >= 0 && v.source_ns <= std::numeric_limits<std::int64_t>::max() - kControlNs &&
    v.source_ns % kControlNs == 0 && v.header_ns == v.source_ns &&
    v.sequence == static_cast<std::uint64_t>(v.source_ns / kControlNs + 1) &&
    !v.brake && v.not_before_ns == v.source_ns && v.not_after_ns == v.source_ns &&
    v.hold_until_ns == v.source_ns + kControlNs;
}
inline Code validate(const View* commands, std::size_t count, bool plugin_enabled,
    bool synchronous, bool calibration_only, std::int64_t source_ns, std::int64_t source_steady_ns) noexcept {
  if (calibration_only) return Code::CalibrationIgnored;
  if (!commands || !count || count > kMaxFleet) return Code::Shape;
  for (std::size_t i = 0; i < count; ++i)
    if (commands[i].diagnostic != plugin_enabled) return Code::ParameterMismatch;
  if (!plugin_enabled) return Code::Disabled;
  if (!synchronous) return Code::Shape;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& c = commands[i];
    if (!original_synchronous_shape(c)) return Code::Shape;
    if (c.source_ns != source_ns) return Code::SourceMismatch;
    if (source_steady_ns < 0 || c.receipt_steady_ns < source_steady_ns ||
        c.publish_steady_ns < c.receipt_steady_ns) return Code::PublicationOrder;
  }
  return Code::Accepted;
}
template<class Message> View view(const Message& m) noexcept {
  return {static_cast<std::int64_t>(m.header.stamp.sec) * 1'000'000'000 + m.header.stamp.nanosec,
    m.source_epoch_ns, m.not_before_ns, m.not_after_ns, m.hold_until_ns,
    m.receipt_steady_ns, m.publish_steady_ns, m.sequence, m.diagnostic_execution, m.qualified, m.brake};
}
}  // namespace amr_interfaces::diagnostic_execution
