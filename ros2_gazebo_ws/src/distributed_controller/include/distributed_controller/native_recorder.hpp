#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace distributed_controller {

inline constexpr char kRecordingReadinessTopic[] = "/fleet/recording_readiness";
inline constexpr std::size_t kRecorderDeclarationCapacity = 32 * 1024;

inline std::vector<std::string> recorder_required_topics(std::size_t count) {
  std::vector<std::string> topics;
  topics.reserve(6 * count + 2);
  for (std::size_t i = 0; i < count; ++i) {
    const std::string prefix = "/amr_" + std::to_string(i) + "/";
    for (const auto* name : {"controller_metrics", "execution_metrics", "ground_truth",
                             "net_command", "emergency_stop", "execution_report"}) {
      topics.push_back(prefix + name);
    }
  }
  topics.emplace_back("/fleet/observation");
  topics.emplace_back("/fleet/events");
  return topics;
}

class RecorderContract {
public:
  RecorderContract() {
    declaration_.reserve(kRecorderDeclarationCapacity);
    recorder_id_.reserve(32);
  }

  // Configuration version and output directory are fixed before activation.
  void configure(std::uint64_t configuration_version, const std::filesystem::path& output,
                 std::size_t count, double maximum_age_s) {
    if (output.empty() || count == 0 || !std::isfinite(maximum_age_s) || maximum_age_s <= 0 ||
        maximum_age_s * 1e9 > static_cast<double>(std::numeric_limits<std::int64_t>::max())) {
      throw std::invalid_argument("Invalid recorder contract directory, fleet or declaration age");
    }
    identity_ = {{"configuration_version", configuration_version},
                 {"output_directory", std::filesystem::weakly_canonical(std::filesystem::absolute(output)).string()}};
    required_topics_ = recorder_required_topics(count);
    maximum_age_ns_ = static_cast<std::int64_t>(std::llround(maximum_age_s * 1e9));
    reset();
  }

  void reset() noexcept {
    valid_ = ready_ = false;
    declared_steady_ns_ = received_steady_ns_ = -1;
    declaration_.clear();
    recorder_id_.clear();
  }

  // A separate metadata subscription invokes this parser, never the control
  // callback. A malformed or mismatched declaration revokes its prior state.
  bool observe(const std::string& text, std::int64_t received_steady_ns) {
    reset();
    try {
      if (text.empty() || text.size() > kRecorderDeclarationCapacity) return false;
      const auto value = nlohmann::json::parse(text);
      if (!value.is_object() || !value.contains("schema_version") ||
          !value.at("schema_version").is_number_integer() || value.at("schema_version") != 2 ||
          value.value("kind", std::string{}) != "recording_readiness" ||
          value.value("publisher_match_api", std::string{}) != "rcl_subscription_get_publisher_count" ||
          !value.contains("ready") || !value.at("ready").is_boolean() ||
          !value.contains("recorder_id") || !value.at("recorder_id").is_string() ||
          !value.contains("steady_ns") || !value.at("steady_ns").is_number_integer()) return false;
      const auto id = value.at("recorder_id").get<std::string>();
      if (id.size() != 32 || id.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
      if (!value.contains("configuration_version") || !value.at("configuration_version").is_number_integer()) return false;
      for (const auto* field : {"configuration_version", "output_directory"}) {
        if (!value.contains(field) || value.at(field) != identity_.at(field)) return false;
      }
      const auto declared = value.at("steady_ns").get<std::int64_t>();
      if (declared < 0 || received_steady_ns < declared) return false;
      if (!value.contains("publisher_matches") || !value.at("publisher_matches").is_object()) return false;
      const auto& matches = value.at("publisher_matches");
      if (matches.size() != required_topics_.size()) return false;
      const bool ready = value.at("ready").get<bool>();
      bool all_matched = true;
      for (const auto& topic : required_topics_) {
        if (!matches.contains(topic) || !matches.at(topic).is_number_integer() || matches.at(topic) < 0) {
          return false;
        }
        if (matches.at(topic) < 1) all_matched = false;
      }
      if (ready && !all_matched) return false;
      declaration_ = text;
      recorder_id_ = id;
      declared_steady_ns_ = declared;
      received_steady_ns_ = received_steady_ns;
      ready_ = ready;
      valid_ = true;
      return true;
    } catch (const nlohmann::json::exception&) {
      reset();
      return false;
    }
  }

  // This steady-clock check and reader snapshot are part of qualification and
  // publishing. A retained transient-local message cannot cross activation.
  bool binding_valid(std::int64_t now_ns, std::int64_t session_barrier_ns) const noexcept {
    return current_identity_valid(now_ns, session_barrier_ns) &&
      now_ns - declared_steady_ns_ <= maximum_age_ns_;
  }

  // Diagnostic continuation may distinguish an old heartbeat from a missing,
  // revoked or replaced recorder. This does not grant the original age gate.
  bool current_identity_valid(std::int64_t now_ns, std::int64_t session_barrier_ns) const noexcept {
    return valid_ && ready_ && session_barrier_ns >= 0 && declared_steady_ns_ >= session_barrier_ns &&
      received_steady_ns_ >= declared_steady_ns_ && now_ns >= received_steady_ns_;
  }

  const std::string& declaration() const noexcept { return declaration_; }
  const std::string& recorder_id() const noexcept { return recorder_id_; }
  std::int64_t declared_steady_ns() const noexcept { return declared_steady_ns_; }
  std::int64_t received_steady_ns() const noexcept { return received_steady_ns_; }
  const nlohmann::json& identity() const noexcept { return identity_; }

private:
  nlohmann::json identity_ = nlohmann::json::object();
  std::vector<std::string> required_topics_;
  std::string declaration_, recorder_id_;
  std::int64_t maximum_age_ns_ = -1, declared_steady_ns_ = -1, received_steady_ns_ = -1;
  bool valid_ = false, ready_ = false;
};

// The exact declaration and DDS reader counts which admitted this lifecycle
// session are retained separately from later command-qualification snapshots.
// An updated heartbeat while an observation waits for /clock cannot replace
// the original admission evidence.
class RecorderAdmission {
public:
  RecorderAdmission() {
    declaration_.reserve(kRecorderDeclarationCapacity);
    recorder_id_.reserve(32);
  }

  void reset() noexcept {
    declaration_.clear();
    recorder_id_.clear();
    received_steady_ns_ = snapshot_steady_ns_ = -1;
    net_readers_ = emergency_readers_ = recorder_publishers_ = 0;
    valid_ = false;
  }

  bool capture(const RecorderContract& contract, std::size_t net_readers, std::size_t emergency_readers,
               std::size_t recorder_publishers, std::int64_t snapshot_steady_ns,
               std::int64_t session_barrier_steady_ns) {
    reset();
    if (net_readers < 2 || emergency_readers < 2 || recorder_publishers != 1 ||
        !contract.binding_valid(snapshot_steady_ns, session_barrier_steady_ns)) return false;
    declaration_ = contract.declaration();
    recorder_id_ = contract.recorder_id();
    received_steady_ns_ = contract.received_steady_ns();
    snapshot_steady_ns_ = snapshot_steady_ns;
    net_readers_ = net_readers;
    emergency_readers_ = emergency_readers;
    recorder_publishers_ = recorder_publishers;
    valid_ = true;
    return true;
  }

  bool valid() const noexcept { return valid_; }
  const std::string& declaration() const noexcept { return declaration_; }
  const std::string& recorder_id() const noexcept { return recorder_id_; }
  std::int64_t received_steady_ns() const noexcept { return received_steady_ns_; }
  std::int64_t snapshot_steady_ns() const noexcept { return snapshot_steady_ns_; }
  std::size_t net_readers() const noexcept { return net_readers_; }
  std::size_t emergency_readers() const noexcept { return emergency_readers_; }
  std::size_t recorder_publishers() const noexcept { return recorder_publishers_; }

private:
  std::string declaration_, recorder_id_;
  std::int64_t received_steady_ns_ = -1, snapshot_steady_ns_ = -1;
  std::size_t net_readers_ = 0, emergency_readers_ = 0, recorder_publishers_ = 0;
  bool valid_ = false;
};

struct RecorderRuntimeReadiness {
  bool original_binding_valid = false;
  bool transport_ready = false;
  bool same_admitted_identity = false;
  bool diagnostic_freshness_bypassed = false;
  bool runtime_ready = false;
};

inline RecorderRuntimeReadiness recorder_runtime_readiness(
    const RecorderContract& contract, const RecorderAdmission& admission,
    std::size_t command_readers, std::size_t emergency_readers, std::size_t recorder_publishers,
    std::int64_t now_ns, std::int64_t session_barrier_ns, bool admitted, bool diagnostic) noexcept {
  RecorderRuntimeReadiness result;
  result.original_binding_valid = contract.binding_valid(now_ns, session_barrier_ns);
  result.transport_ready = command_readers >= 2 && emergency_readers >= 2 && recorder_publishers == 1;
  result.same_admitted_identity = !admitted ||
    (admission.valid() && contract.recorder_id() == admission.recorder_id());
  result.diagnostic_freshness_bypassed = diagnostic && admitted && result.transport_ready &&
    result.same_admitted_identity && !result.original_binding_valid &&
    contract.current_identity_valid(now_ns, session_barrier_ns);
  result.runtime_ready = result.transport_ready && result.same_admitted_identity &&
    (result.original_binding_valid || result.diagnostic_freshness_bypassed);
  return result;
}

// These are the checks actually invoked immediately before each motion write.
// The original admission and prepublication snapshot remain separate evidence.
struct RecorderPublicationCheck {
  std::int64_t check_steady_ns = -1, declared_steady_ns = -1, received_steady_ns = -1;
  std::int64_t log_check_steady_ns = -1;
  std::size_t command_readers = 0, emergency_readers = 0;
  std::size_t fleet_minimum_command_readers = 0, fleet_minimum_emergency_readers = 0;
  std::size_t recorder_publishers = 0;
  bool checked = false, recorder_checked = false, transport_ready = false;
  bool original_binding_valid = false, same_admitted_identity = false, original_gate_passed = false;
  bool diagnostic_freshness_bypassed = false, recorder_ready = false;
  bool log_checked = false, log_ready = false, publication_ready = false;
};

template<class LogNow>
inline RecorderPublicationCheck recorder_publication_readiness(
    const RecorderContract& contract, const RecorderAdmission& admission,
    std::size_t command_readers, std::size_t emergency_readers,
    std::size_t fleet_minimum_command_readers, std::size_t fleet_minimum_emergency_readers,
    std::size_t recorder_publishers, std::int64_t now_ns, std::int64_t session_barrier_ns,
    bool admitted, bool diagnostic, bool require_recorder, const std::atomic<bool>& consumer_failed,
    LogNow&& log_now) {
  RecorderPublicationCheck result;
  result.checked = true;
  result.check_steady_ns = now_ns;
  result.command_readers = command_readers;
  result.emergency_readers = emergency_readers;
  const auto minimum = require_recorder ? 2u : 1u;
  result.transport_ready = command_readers >= minimum && emergency_readers >= minimum;
  bool dependencies_ready = result.transport_ready;
  if (require_recorder) {
    result.recorder_checked = true;
    result.fleet_minimum_command_readers = fleet_minimum_command_readers;
    result.fleet_minimum_emergency_readers = fleet_minimum_emergency_readers;
    result.recorder_publishers = recorder_publishers;
    result.declared_steady_ns = contract.declared_steady_ns();
    result.received_steady_ns = contract.received_steady_ns();
    const auto recorder = recorder_runtime_readiness(contract, admission,
      fleet_minimum_command_readers, fleet_minimum_emergency_readers, recorder_publishers,
      now_ns, session_barrier_ns, admitted, diagnostic);
    result.original_binding_valid = recorder.original_binding_valid;
    result.same_admitted_identity = recorder.same_admitted_identity;
    result.original_gate_passed = result.transport_ready && recorder.transport_ready &&
      recorder.original_binding_valid && recorder.same_admitted_identity;
    result.diagnostic_freshness_bypassed = result.transport_ready && recorder.diagnostic_freshness_bypassed;
    result.recorder_ready = recorder.runtime_ready;
    dependencies_ready = dependencies_ready && recorder.runtime_ready;
  }
  // Recheck the consumer after all recorder/DDS work, including when the
  // heartbeat was diagnostically continued. A log failure grants no bypass.
  result.log_check_steady_ns = log_now();
  result.log_checked = true;
  result.log_ready = !consumer_failed.load(std::memory_order_acquire);
  result.publication_ready = dependencies_ready && result.log_ready;
  return result;
}

template<std::size_t Capacity>
struct RecorderPublicationAudit {
  std::array<RecorderPublicationCheck, Capacity> checks{};
  std::size_t check_count = 0, recorder_check_count = 0, log_check_count = 0;
  std::size_t diagnostic_freshness_bypass_check_count = 0;
  bool original_gate_passed = false, diagnostic_freshness_bypassed = false, log_ready = false;

  bool record(std::size_t robot, const RecorderPublicationCheck& check) noexcept {
    if (robot >= Capacity || !check.checked || checks[robot].checked) return false;
    checks[robot] = check;
    ++check_count;
    if (check.recorder_checked) {
      original_gate_passed = recorder_check_count == 0 ? check.original_gate_passed :
        original_gate_passed && check.original_gate_passed;
      ++recorder_check_count;
      diagnostic_freshness_bypassed = diagnostic_freshness_bypassed || check.diagnostic_freshness_bypassed;
      if (check.diagnostic_freshness_bypassed) ++diagnostic_freshness_bypass_check_count;
    }
    if (check.log_checked) {
      log_ready = log_check_count == 0 ? check.log_ready : log_ready && check.log_ready;
      ++log_check_count;
    }
    return check.publication_ready;
  }
};

}  // namespace distributed_controller
