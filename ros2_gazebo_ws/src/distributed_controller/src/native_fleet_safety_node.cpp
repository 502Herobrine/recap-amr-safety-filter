#include "amr_control_core/controller.hpp"
#include "distributed_controller/native_recorder.hpp"
#include "distributed_controller/native_transport.hpp"
#include "distributed_controller/native_fleet_execution.hpp"
#include "distributed_controller/native_audit.hpp"
#include <amr_interfaces/main_actuator_metadata.hpp>
#include <amr_interfaces/msg/execution_report.hpp>
#include <amr_interfaces/msg/fleet_observation.hpp>
#include <amr_interfaces/msg/net_command.hpp>
#include <lifecycle_msgs/msg/state.hpp>
#include <lifecycle_msgs/msg/transition.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nlohmann/json.hpp>
#include <rclcpp/create_publisher.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/int64.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string_view>
#include <thread>

namespace distributed_controller {
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
using Observation = amr_interfaces::msg::FleetObservation;
using Command = amr_interfaces::msg::NetCommand;
using Report = amr_interfaces::msg::ExecutionReport;
namespace core = amr_control_core;
namespace main_metadata = amr_interfaces::main_metadata;

static std::atomic<bool> stop_requested{false};
static void stop_signal(int) { stop_requested.store(true, std::memory_order_relaxed); }
static std::int64_t steady_ns(Clock::time_point t) noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}
static double seconds(Clock::duration dt) noexcept {
  return std::chrono::duration<double>(dt).count();
}
static std::int64_t stamp_ns(const builtin_interfaces::msg::Time& stamp) noexcept {
  return static_cast<std::int64_t>(stamp.sec) * 1'000'000'000 + stamp.nanosec;
}

// A complete native snapshot is copied into an initialized SPSC queue. JSON,
// disk I/O and diagnostic DDS publishing run on the consumer thread.
struct AuditFrame {
  core::StepResult result{};
  std::int64_t stamp_ns = -1, receipt_ns = -1, publish_ns = -1, command_stamp_ns = -1;
  std::int64_t receipt_steady_ns = -1, publish_steady_ns = -1;
  std::int64_t planned_apply_ns = -1, hold_until_ns = -1;
  std::uint64_t cycle = 0;
  std::uint64_t session_generation = 0;
  std::int64_t session_barrier_steady_ns = -1;
  std::int64_t recorder_received_steady_ns = -1;
  std::int64_t recorder_snapshot_steady_ns = -1;
  std::int64_t recorder_admission_received_steady_ns = -1, recorder_admission_snapshot_steady_ns = -1;
  std::size_t net_command_reader_count = 0, emergency_stop_reader_count = 0;
  std::size_t recorder_publisher_count = 0;
  std::size_t recorder_admission_net_command_reader_count = 0, recorder_admission_emergency_stop_reader_count = 0;
  std::size_t recorder_admission_publisher_count = 0;
  double observation_age_s = 0.0, decode_s = 0.0, publish_s = 0.0;
  double callback_s = 0.0, receipt_to_command_s = 0.0, guidance_s = 0.0;
  double main_metadata_decode_s = 0.0, main_metadata_setter_s = 0.0;
  main_metadata::FleetMetadata actuator_metadata{};
  bool main_actuator_metadata = false, command_source_actuator_metadata_present = false, dmpc_method = false;
  bool diagnostic_execution = false, original_candidate_qualified = false, diagnostic_rejection_bypassed = false;
  bool diagnostic_input_history_model_assumed = false, diagnostic_input_history_retired = false;
  DiagnosticTerminalSnapshot diagnostic_terminal_before_step{}, diagnostic_terminal_after_publication{};
  bool original_ready_for_source = false, diagnostic_ready_for_source = false;
  std::int64_t diagnostic_input_history_source_ns = -1;
  double diagnostic_continuation_s = 0.0;
  bool source_timing_available = false, source20ms_missed = false;
  std::array<FleetRobotPublication, core::kMaxRobots> publications{};
  RecorderPublicationAudit<core::kMaxRobots> recorder_publication{};
  std::size_t motion_publication_count = 0;
  bool partial_motion_braked = false;
  std::array<core::MotionMode, core::kMaxRobots> fleet_modes{};
  FleetReaderCounts admission_readers{};
  FleetDMPCCycleAudit dmpc{};
  std::int64_t common_source_steady_ns = -1, all_publish_done_steady_ns = -1;
  bool has_result = false, mission_complete = false, noise_active = false;
  bool deadline_missed = false, command_brake = true, history_committed = false;
  bool stale_observation = false, expired_motion_rejected = false;
  bool injected_deadline_probe = false;
  bool require_recorder = true, recorder_binding_valid = false, recorder_readiness_lost = false;
  bool recorder_admission_binding_valid = false;
  bool diagnostic_recorder_freshness_bypassed = false;
  core::MotionMode mode = core::MotionMode::CRUISE;
  TransportFault fault = TransportFault::None;
  double control_hold_s = 0.02;
  std::string error, method_name, recorder_identity_json, recorder_admission_identity_json;
};

enum class ExecutionEvent : std::uint8_t { FleetHold, RejectedEvidence, PhysicalFault, DiagnosticModelAssumption, DiagnosticRetirement };
struct ExecutionAuditFrame {
  std::int64_t stamp_ns = -1, source_epoch_ns = -1, sequence = -1;
  std::int64_t apply_ns = -1, hold_end_ns = -1;
  std::uint32_t reported_robot_id = 0;
  std::uint8_t phase = 0;
  ExecutionEvent event = ExecutionEvent::RejectedEvidence;
  bool committed = false, measurement_available = false, physical_fault = false;
  bool pair_history_committed = false;
  std::int64_t history_target_epoch_ns = -1;
  core::FixedBuffer<core::HistoryEntry, core::kMaxPairs> history_entries{};
  std::uint64_t history_configuration_version = 0;
  std::uint64_t session_generation = 0;
  std::int64_t session_barrier_steady_ns = -1;
  std::array<char, 384> reason{};
  std::size_t reason_size = 0;
  std::array<core::ExecutionEvidence, core::kMaxRobots> fleet_evidence{};
  std::size_t fleet_evidence_count = 0;
  core::ExecutionEvidence reported_evidence{};
  std::array<bool, core::kMaxRobots> fleet_seen{}, original_robot_qualified{};
  std::array<std::array<char, 256>, core::kMaxRobots> original_qualification_reasons{};
  std::array<std::size_t, core::kMaxRobots> original_qualification_reason_sizes{};
  bool original_fleet_qualified = false, original_report_qualified = false;
  bool original_candidate_available = false, original_actual_commit_attempted = false;
  bool reported_measurement_gap = false, reported_watchdog = false;
  std::int64_t reported_source_steady_ns = -1, reported_publish_steady_ns = -1;
  std::int64_t reported_apply_steady_ns = -1, reported_hold_end_steady_ns = -1;
  core::Vec2 reported_measured_net_mean{};
  fleet_planner::Identity planner{};
  bool planner_command = false, planner_gate_checked = false, planner_gate_accepted = false;
  bool diagnostic_execution = false, diagnostic_model_assumed = false;
  bool diagnostic_history_complete = false, diagnostic_pending_resolved = false;
  bool diagnostic_retired = false, diagnostic_actual_execution_committed = false;
  std::int64_t diagnostic_assumption_source_ns = -1, diagnostic_assumption_target_ns = -1, diagnostic_assumption_sequence = -1;
  std::size_t diagnostic_assumption_count = 0, diagnostic_history_entry_count = 0, diagnostic_expected_history_entry_count = 0;
  std::array<core::Vec2, core::kMaxRobots> diagnostic_issued_raw{}, diagnostic_model_net{};
  std::array<core::InputBox, core::kMaxRobots> diagnostic_original_input_boxes{}, diagnostic_physical_raw_boxes{};
  std::array<bool, core::kMaxRobots> diagnostic_original_box_contains_raw{}, diagnostic_physical_box_contains_raw{};
  std::array<char, 384> original_actual_failure{}, diagnostic_assumption_reason{}, diagnostic_retirement_reason{};
  std::size_t original_actual_failure_size = 0, diagnostic_assumption_reason_size = 0, diagnostic_retirement_reason_size = 0;
  bool diagnostic_same_epoch_apply = false, diagnostic_original20ms_gate_passed = false, diagnostic_source20ms_missed = false;
  double diagnostic_gate_wall_wait_s = 0.0;
  std::uint8_t diagnostic_gate_code = 0;
  double diagnostic_continuation_s = 0.0, original_actual_commit_s = 0.0;
  DiagnosticTerminalSnapshot diagnostic_terminal{};
};

class NativeFleetSafetyNode final : public rclcpp_lifecycle::LifecycleNode {
  friend struct NativeFleetAuditTestAccess;
public:
  explicit NativeFleetSafetyNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
  : LifecycleNode("safety_filter_fleet", options), frames_(new AuditFrame[kAuditCapacity]) {
    declare_parameter("config", "", descriptor("Installed fixed experiment JSON", true));
    declare_parameter("output_dir", "", descriptor("New physical run directory", true));
    declare_parameter("require_recorder", true, descriptor("Require matched recorder for this configuration for every car", true));
    declare_parameter("fleet_owner", true, descriptor("This executable owns one common measured fleet source", true));
    declare_parameter("main_actuator_metadata", false, descriptor("Optional MAIN PRE diagnostics and original common-source provenance", true));
    declare_parameter("diagnostic_execution", false, descriptor("Explicit task/timing diagnostic; original certification failures remain recorded", true));
    declare_parameter("autostart", true, descriptor("Configure and activate at startup", true));
    config_path_ = get_parameter("config").as_string();
    output_dir_ = get_parameter("output_dir").as_string();
    if (!output_dir_.empty()) output_dir_ = std::filesystem::weakly_canonical(std::filesystem::absolute(output_dir_)).string();
    require_recorder_ = get_parameter("require_recorder").as_bool();
    main_actuator_metadata_ = get_parameter("main_actuator_metadata").as_bool();
    diagnostic_execution_ = get_parameter("diagnostic_execution").as_bool();
    autostart_ = get_parameter("autostart").as_bool();
    // Count, ROS channels, audit strings and command buffers are initialized
    // before activation. Algorithm/solver/worker graphs are configured once.
    config_ = core::load_config(config_path_);
    fleet_count_ = config_.count;
    admission_readers_.count = fleet_count_;
    for (std::size_t i = 0; i < fleet_count_; ++i) {
      const auto prefix = "/amr_" + std::to_string(i) + "/";
      commands_[i].header.frame_id = "amr_" + std::to_string(i) + "/base_link";

      brake_commands_[i].header.frame_id = commands_[i].header.frame_id;
      brake_commands_[i].brake = true; brake_commands_[i].qualified = false;
      brake_commands_[i].history_epoch = -1;
      auto qos = rclcpp::QoS(1).reliable().lifespan(rclcpp::Duration::from_seconds(0.1));
      command_pubs_[i] = create_publisher<Command>(prefix + "net_command", qos);
      emergency_pubs_[i] = rclcpp::create_publisher<Command>(*this, prefix + "emergency_stop", rclcpp::QoS(128).reliable());
      metric_pubs_[i] = rclcpp::create_publisher<std_msgs::msg::String>(
        *this, prefix + "controller_metrics", rclcpp::QoS(1000).reliable().transient_local());
      ready_pubs_[i] = rclcpp::create_publisher<std_msgs::msg::Bool>(
        *this, prefix + "ready", rclcpp::QoS(128).reliable().transient_local());
      truth_subs_[i] = create_subscription<nav_msgs::msg::Odometry>(prefix + "ground_truth", rclcpp::SensorDataQoS(),
        [this, i](nav_msgs::msg::Odometry::ConstSharedPtr message) {
          if (!enabled_ || message->header.frame_id != "world") return;
          truth_[i] = {stamp_ns(message->header.stamp), message->twist.twist.linear.x, message->twist.twist.angular.z};
        });
    }
    event_pub_ = rclcpp::create_publisher<std_msgs::msg::String>(*this, "/fleet/events", rclcpp::QoS(100).reliable());
    epoch_complete_pub_ = rclcpp::create_publisher<std_msgs::msg::Int64>(*this, "/fleet/control_epoch_complete", rclcpp::QoS(1).reliable().transient_local());
    recorder_sub_ = create_subscription<std_msgs::msg::String>(kRecordingReadinessTopic,
      rclcpp::QoS(1).reliable().transient_local(), [this](std_msgs::msg::String::ConstSharedPtr message) {
        if (!require_recorder_ || !controller_) return;
        if (recorder_contract_.observe(message->data, steady_ns(Clock::now())))
          last_recorder_identity_json_ = recorder_contract_.declaration();
      });
    observation_sub_ = create_subscription<Observation>("/fleet/observation", rclcpp::QoS(1).reliable(),
      [this](Observation::ConstSharedPtr message) { receive(std::move(message)); });
    reset_service_ = create_service<std_srvs::srv::Trigger>("~/reset_fault",
      [this](const std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        reset_fault(*response);
      });
    pending_timer_ = create_wall_timer(std::chrono::milliseconds(1), [this] { process_pending(); });
    ready_timer_ = create_wall_timer(std::chrono::milliseconds(10), [this] { announce_ready(); });
    watchdog_timer_ = create_wall_timer(std::chrono::milliseconds(10), [this] { watchdog(); });
    last_recorder_identity_json_.reserve(kRecorderDeclarationCapacity);
    for (std::size_t i = 0; i < kAuditCapacity; ++i) preallocate_frame(frames_[i]);
    diagnostics_ = std::thread([this] { diagnostics_loop(); });
  }

  ~NativeFleetSafetyNode() override {
    shutdown_safely();
    consumer_stop_.store(true, std::memory_order_release);
    if (diagnostics_.joinable()) diagnostics_.join();
    write_status();
  }

  bool autostart() const noexcept { return autostart_; }

  void shutdown_safely() noexcept {
    if (enabled_) {
      publish_stop_outputs();
    }
    enabled_ = false;
    pending_.reset();
    reset_execution_session();
  }

protected:
  CallbackReturn on_configure(const rclcpp_lifecycle::State&) override {
    try {
      recorder_admission_.reset();
      const auto configured = core::load_config(config_path_);
      if (configured.count != fleet_count_) throw std::invalid_argument("Fleet count changed after ROS channel initialization");
      config_ = configured;
      if (require_recorder_) recorder_contract_.configure(config_.configuration_version, output_dir_,
        config_.count, config_.max_observation_age_s);
      std::ifstream input(config_path_); const Json source = Json::parse(input);
      const auto runtime = source.at("runtime");
      clock_mode_ = runtime.value("clock_mode", "source_deadline");
      if (!get_parameter("fleet_owner").as_bool()) throw std::invalid_argument("The fleet executable requires fleet_owner=true");
      stop_tolerance_ = runtime.value("stop_tolerance", 0.001);
      metadata_policy_.enabled = main_actuator_metadata_; metadata_policy_.fleet_count = config_.count;
      metadata_policy_.synchronous_common_source = runtime.value("execution_protocol", "asynchronous") == "synchronous";
      if (diagnostic_execution_ && (!main_actuator_metadata_ || !metadata_policy_.synchronous_common_source ||
          config_.dispatch_delay_ns || config_.execution_delay_ns))
        throw std::invalid_argument("Diagnostic execution requires MAIN metadata and the original same-source synchronous zero-delay task shape");
      const auto probe = runtime.value("deadline_probe", Json::object());
      probe_work_s_ = probe.value("work_s", 0.0); probe_speed_ = probe.value("speed_trigger", std::numeric_limits<double>::infinity());
      if (!std::isfinite(stop_tolerance_) || stop_tolerance_ < 0 || stop_tolerance_ > 0.001 ||
          !std::isfinite(probe_work_s_) || probe_work_s_ < 0)
        throw std::invalid_argument("Invalid original stop resolution or deadline probe");
      controller_ = std::make_unique<core::Controller>(config_);
      execution_join_ = std::make_unique<ExecutionJoin>(fleet_count_);
      if (config_.method == core::Method::ShapeAwareDMPC && !diagnostic_execution_) {
        // Exactly one initialized planner worker owns the whole joint OCP.
        dmpc_link_ = std::make_unique<FleetDMPCLink>(config_, core::dmpc_session(
          session_generation_ + 1, steady_ns(Clock::now()), config_.configuration_version));
      }
      for (std::size_t i = 0; i < fleet_count_; ++i) report_subs_[i] = create_subscription<Report>(
        "/amr_" + std::to_string(i) + "/execution_report", rclcpp::QoS(128).reliable(),
        [this, i](Report::ConstSharedPtr report) { receive_report(*report, i); });
      input_.count = fleet_count_; input_.native_task_guidance = true; input_.terminal_recovery = true;
      input_.previous_applied_provided.fill(false);
      input_.deterministic_f1_plant_offline = false;
      latched_fault_ = TransportFault::None; last_source_ns_ = -1; last_observation_wall_ = Clock::now();
      return CallbackReturn::SUCCESS;
    } catch (const std::exception& error) {
      RCLCPP_ERROR(get_logger(), "Native fleet configuration failed: %s", error.what());
      dmpc_link_.reset(); controller_.reset(); return CallbackReturn::FAILURE;
    }
  }

  CallbackReturn on_activate(const rclcpp_lifecycle::State&) override {
    if (!controller_) return CallbackReturn::FAILURE;
    for (std::size_t i = 0; i < fleet_count_; ++i) command_pubs_[i]->on_activate();
    reset_execution_session();
    if (dmpc_link_) dmpc_link_->start();
    enabled_ = true;
    ready_announced_ = false;
    last_source_ns_ = -1;
    last_observation_wall_ = Clock::now();
    latched_fault_ = TransportFault::None;
    publish_ready(false);
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_deactivate(const rclcpp_lifecycle::State&) override {
    issue_brake();
    enabled_ = false;
    pending_.reset();
    publish_ready(false);
    for (std::size_t i = 0; i < fleet_count_; ++i) command_pubs_[i]->on_deactivate();
    reset_execution_session();
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_cleanup(const rclcpp_lifecycle::State&) override {
    shutdown_safely();
    for (auto& subscription : report_subs_) subscription.reset();
    dmpc_link_.reset();
    controller_.reset();
    execution_join_.reset();
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_shutdown(const rclcpp_lifecycle::State&) override {
    shutdown_safely();
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_error(const rclcpp_lifecycle::State&) override {
    publish_stop_outputs();
    enabled_ = false;
    pending_.reset();
    reset_execution_session();
    return CallbackReturn::SUCCESS;
  }

private:
  void publish_stop_outputs() noexcept {
    try { issue_brake(); }
    catch (const std::exception& error) {
      RCLCPP_ERROR(get_logger(), "Brake publication failed: %s", error.what());
    } catch (...) {
      RCLCPP_ERROR(get_logger(), "Brake publication failed with an unknown exception");
    }
    try { publish_ready(false); }
    catch (const std::exception& error) {
      RCLCPP_ERROR(get_logger(), "Ready withdrawal failed: %s", error.what());
    } catch (...) {
      RCLCPP_ERROR(get_logger(), "Ready withdrawal failed with an unknown exception");
    }
  }

  static constexpr std::size_t kAuditCapacity = 16;
  static constexpr std::size_t kExecutionAuditCapacity = 64;
  TransportFault latch_fault(TransportFault value) noexcept {
    if (latched_fault_ == TransportFault::None || value == TransportFault::PhysicalFault) latched_fault_ = value;
    if (diagnostic_execution_ && value != TransportFault::None) diagnostic_terminal_barrier_.fault();
    return latched_fault_;
  }
  void reset_execution_session() noexcept {
    // Lifecycle stop accounts every accepted job, including an outcome that
    // the bounded worker could not deliver. Original identities are retained.
    if (dmpc_link_) {
      try { dmpc_link_->stop_and_account([this](const FleetDMPCOutcomeAudit& audit) { record_worker_outcome(audit); }); }
      catch (const std::exception& error) {
        consumer_failed_.store(true, std::memory_order_release);
        RCLCPP_ERROR(get_logger(), "Worker shutdown accounting failed: %s", error.what());
      } catch (...) {
        consumer_failed_.store(true, std::memory_order_release);
        RCLCPP_ERROR(get_logger(), "Worker shutdown accounting failed with an unknown exception");
      }
    }
    if (controller_) controller_->reset_session();
    if (execution_join_) execution_join_->reset();
    command_ledger_.reset(); diagnostic_terminal_barrier_.reset(); pending_.reset();
    input_.previous_applied_provided.fill(false);
    session_barrier_steady_ns_ = steady_ns(Clock::now()); ++session_generation_;
    if (dmpc_link_) {
      try { dmpc_link_->reset_session(core::dmpc_session(session_generation_, session_barrier_steady_ns_, config_.configuration_version)); }
      catch (const std::exception& error) {
        consumer_failed_.store(true, std::memory_order_release);
        RCLCPP_ERROR(get_logger(), "Worker session reset failed: %s", error.what());
      } catch (...) {
        consumer_failed_.store(true, std::memory_order_release);
        RCLCPP_ERROR(get_logger(), "Worker session reset failed with an unknown exception");
      }
    }
    truth_.fill(FleetTruth{}); last_source_ns_ = received_sim_ns_ = last_clock_ns_ = -1;
    received_wall_ = last_observation_wall_ = Clock::now(); ready_announced_ = false;
    recorder_contract_.reset(); recorder_admission_.reset(); recorder_readiness_lost_ = false;
    admission_readers_ = {}; admission_readers_.count = fleet_count_;
    probe_done_ = false; input_.mission_complete = false;
    diagnostic_continuation_target_ns_ = -1; diagnostic_continuation_s_ = 0.0;
    last_diagnostic_publication_wall_ = Clock::now();
    metadata_policy_.expected_plant_sessions.fill(main_metadata::SessionExpectation{});
    metadata_views_.fill(main_metadata::PlantView{});
  }

  static rcl_interfaces::msg::ParameterDescriptor descriptor(const char* text, bool read_only) {
    rcl_interfaces::msg::ParameterDescriptor value;
    value.description = text;
    value.read_only = read_only;
    return value;
  }

  static void preallocate_frame(AuditFrame& frame) {
    frame.error.reserve(256);
    frame.method_name.reserve(128);
    frame.recorder_identity_json.reserve(kRecorderDeclarationCapacity);
    frame.recorder_admission_identity_json.reserve(kRecorderDeclarationCapacity);
    frame.result.task_fault.reserve(192);
    frame.result.history_status.reserve(64);
    for (auto& robot : frame.result.robots) {
      robot.qualification_reason.reserve(256);
      robot.planner_status.reserve(256);
      robot.task_guard_reason.reserve(128);
      robot.task_execution_guard_reason.reserve(128);
      for (auto& row : robot.rows.values) { row.label.reserve(96); row.family.reserve(16); }
    }
    for (auto& pair : frame.result.pairs.values) {
      pair.selected_branch.reserve(96);
      for (auto& allocation : pair.allocations.values) {
        allocation.row_i.label.reserve(96);
        allocation.row_i.family.reserve(16);
        allocation.row_j.label.reserve(96);
        allocation.row_j.family.reserve(16);
      }
    }
  }

  void publish_ready(bool state) {
    std_msgs::msg::Bool message; message.data = state;
    for (std::size_t i = 0; i < fleet_count_; ++i) ready_pubs_[i]->publish(message);
  }

  FleetReaderCounts reader_snapshot() const {
    FleetReaderCounts readers; readers.count = fleet_count_;
    for (std::size_t i = 0; i < fleet_count_; ++i) {
      readers.command[i] = command_pubs_[i]->get_subscription_count();
      readers.emergency[i] = emergency_pubs_[i]->get_subscription_count();
    }
    return readers;
  }

  bool recording_dependencies_ready() const {
    const auto readers = reader_snapshot();
    if (!readers.all_at_least(require_recorder_ ? 2 : 1)) return false;
    return !require_recorder_ || recorder_runtime_readiness(recorder_contract_, recorder_admission_,
      readers.minimum_command(), readers.minimum_emergency(), recorder_sub_->get_publisher_count(),
      steady_ns(Clock::now()), session_barrier_steady_ns_, ready_announced_, diagnostic_execution_).runtime_ready;
  }

  bool publication_dependencies_ready(AuditFrame& frame, std::size_t robot) const {
    const auto command_readers = command_pubs_[robot]->get_subscription_count();
    const auto emergency_readers = emergency_pubs_[robot]->get_subscription_count();
    const auto readers = require_recorder_ ? reader_snapshot() : FleetReaderCounts{};
    const auto recorder_publishers = require_recorder_ ? recorder_sub_->get_publisher_count() : 0;
    const auto check = recorder_publication_readiness(recorder_contract_, recorder_admission_,
      command_readers, emergency_readers, readers.minimum_command(), readers.minimum_emergency(),
      recorder_publishers, steady_ns(Clock::now()), session_barrier_steady_ns_, ready_announced_,
      diagnostic_execution_, require_recorder_, consumer_failed_, [] { return steady_ns(Clock::now()); });
    frame.diagnostic_recorder_freshness_bypassed = frame.diagnostic_recorder_freshness_bypassed ||
      check.diagnostic_freshness_bypassed;
    frame.diagnostic_rejection_bypassed = frame.diagnostic_rejection_bypassed || check.diagnostic_freshness_bypassed;
    return frame.recorder_publication.record(robot, check);
  }

  void capture_recorder_snapshot(AuditFrame& frame) {
    const auto readers = reader_snapshot(); frame.require_recorder = require_recorder_;
    for (std::size_t i = 0; i < fleet_count_; ++i) {
      frame.publications[i].command_readers = readers.command[i];
      frame.publications[i].emergency_readers = readers.emergency[i];
    }
    frame.net_command_reader_count = readers.minimum_command();
    frame.emergency_stop_reader_count = readers.minimum_emergency();
    frame.recorder_publisher_count = recorder_sub_->get_publisher_count();
    frame.recorder_snapshot_steady_ns = steady_ns(Clock::now());
    const auto recorder_readiness = recorder_runtime_readiness(recorder_contract_, recorder_admission_,
      frame.net_command_reader_count, frame.emergency_stop_reader_count, frame.recorder_publisher_count,
      frame.recorder_snapshot_steady_ns, session_barrier_steady_ns_, ready_announced_, diagnostic_execution_);
    frame.recorder_binding_valid = frame.recorder_publisher_count == 1 &&
      recorder_readiness.original_binding_valid && recorder_readiness.same_admitted_identity;
    frame.diagnostic_recorder_freshness_bypassed = require_recorder_ && recorder_readiness.diagnostic_freshness_bypassed;
    frame.recorder_received_steady_ns = recorder_contract_.received_steady_ns();
    frame.recorder_identity_json = recorder_contract_.declaration(); frame.recorder_readiness_lost = recorder_readiness_lost_;
    frame.recorder_admission_binding_valid = recorder_admission_.valid();
    frame.recorder_admission_identity_json = recorder_admission_.declaration();
    frame.recorder_admission_received_steady_ns = recorder_admission_.received_steady_ns();
    frame.recorder_admission_snapshot_steady_ns = recorder_admission_.snapshot_steady_ns();
    frame.recorder_admission_net_command_reader_count = recorder_admission_.net_readers();
    frame.recorder_admission_emergency_stop_reader_count = recorder_admission_.emergency_readers();
    frame.recorder_admission_publisher_count = recorder_admission_.recorder_publishers();
    frame.admission_readers = admission_readers_;
  }

  void revoke_recording_readiness(bool brake = true) {
    if (!ready_announced_ || recorder_readiness_lost_) return;
    publish_ready(false);
    ready_announced_ = false;
    recorder_readiness_lost_ = true;
    ++recorder_readiness_losses_;
    if (latched_fault_ == TransportFault::None) latch_fault(TransportFault::LogCapacity);
    pending_.reset();
    if (controller_) controller_->reset_history();
    if (brake) issue_brake();
  }

  void announce_ready() {
    if (!enabled_) return;
    const bool dependencies_ready = recording_dependencies_ready();
    if (require_recorder_ && ready_announced_ && !dependencies_ready) {
      revoke_recording_readiness();
      return;
    }
    if (!ready_announced_ && !recorder_readiness_lost_ && dependencies_ready &&
        (clock_mode_ == "lockstep" || get_clock()->now().nanoseconds() > 0)) {
      if (require_recorder_) {
        const auto readers = reader_snapshot();
        const auto net_readers = readers.minimum_command();
        const auto emergency_readers = readers.minimum_emergency();
        const auto recorder_publishers = recorder_sub_->get_publisher_count();
        const auto snapshot_steady_ns = steady_ns(Clock::now());
        if (!recorder_admission_.capture(recorder_contract_, net_readers, emergency_readers,
                                         recorder_publishers, snapshot_steady_ns, session_barrier_steady_ns_)) return;
        admission_readers_ = readers;
      }
      publish_ready(true);
      ready_announced_ = true;
    }
  }

  std::int64_t issue_brake(AuditFrame* frame = nullptr) {
    const auto stamp = get_clock()->now().nanoseconds();
    std::exception_ptr failure;
    for (std::size_t i = 0; i < fleet_count_; ++i) {
      try {
        auto& command = brake_commands_[i];
        const auto now = get_clock()->now().nanoseconds();
        command.header.stamp = rclcpp::Time(now);
        command.source_epoch_ns = last_source_ns_ >= 0 ? last_source_ns_ : now;
        command.sequence = source_sequence(command.source_epoch_ns);
        command.receipt_ns = now; command.receipt_steady_ns = steady_ns(Clock::now());
        command.not_before_ns = now; command.not_after_ns = now + std::llround(config_.max_observation_age_s * 1e9);
        command.hold_until_ns = now + kControlPeriodNs;
        // Brake packets never inherit a retained worker token or MAIN metadata.
        fleet_planner::write_identity(command, {}, false);
        command.diagnostic_execution = diagnostic_execution_;
        main_metadata::write_command_metadata(command, {});
        command.publish_ns = get_clock()->now().nanoseconds(); command.publish_steady_ns = steady_ns(Clock::now());
        if (frame) {
          auto& p = frame->publications[i];
          p.brake_publish_ns = command.publish_ns; p.brake_publish_steady_ns = command.publish_steady_ns;
        }
        emergency_pubs_[i]->publish(command);
        if (frame) {
          auto& p = frame->publications[i]; p.brake_published = true; p.brake_done_steady_ns = steady_ns(Clock::now());
        }
      } catch (...) { if (!failure) failure = std::current_exception(); }
    }
    if (failure) std::rethrow_exception(failure);
    return stamp;
  }

  void receive(Observation::ConstSharedPtr message) {
    if (!enabled_) return;
    const auto receipt_wall = Clock::now();
    const auto receipt_sim_ns = get_clock()->now().nanoseconds();
    if (require_recorder_ && (!ready_announced_ || !recording_dependencies_ready())) {
      if (ready_announced_) {
        revoke_recording_readiness();
        complete_epoch(stamp_ns(message->header.stamp));
      } else {
        // An asynchronous source may arrive before recorder admission. Keep
        // physical braking, without running a candidate or latching startup.
        if (!recorder_readiness_lost_) ++pre_admission_brakes_;
        issue_brake();
      }
      return;
    }
    if (pending_) ++replaced_pending_;
    pending_ = std::move(message);
    received_wall_ = receipt_wall;
    // The synchronous plant remains at the bound source epoch during delivery;
    // the independently delivered /clock cache can still show the prior tick.
    received_sim_ns_ = metadata_policy_.synchronous_common_source ? stamp_ns(pending_->header.stamp) : receipt_sim_ns;
    last_observation_wall_ = received_wall_;
    process_pending();
  }

  void process_pending() {
    if (!enabled_ || !pending_ || !controller_) return;
    // Faulted execution is a stop state; a later snapshot cannot re-enter the
    // controller or turn absent post-fault PRE metadata into a new motion path.
    if (latched_fault_ != TransportFault::None) {
      const auto epoch = stamp_ns(pending_->header.stamp);
      pending_.reset(); issue_brake();
      complete_epoch(epoch);
      return;
    }
    if (require_recorder_ && (!ready_announced_ || !recording_dependencies_ready())) {
      const auto epoch = stamp_ns(pending_->header.stamp);
      revoke_recording_readiness();
      pending_.reset();
      complete_epoch(epoch);
      return;
    }
    const auto source_ns = stamp_ns(pending_->header.stamp);
    if (diagnostic_execution_ && diagnostic_terminal_barrier_.waiting_for_prior_source(source_ns)) {
      diagnostic_terminal_barrier_.record_blocked_source(source_ns, steady_ns(received_wall_), steady_ns(Clock::now()));
      return;
    }
    // /clock may trail the observation by one DDS delivery. The original age
    // and twenty millisecond wall deadline remain active while waiting.
    if (!diagnostic_execution_ && get_clock()->now().nanoseconds() < source_ns &&
        seconds(Clock::now() - received_wall_) < kControlDeadlineS) return;
    const bool original_ready_for_source = controller_->ready_for_epoch(source_ns);
    const bool diagnostic_ready_for_source = diagnostic_execution_ && controller_->diagnostic_ready_for_epoch(source_ns);
    const bool ready_for_source = diagnostic_execution_ ? diagnostic_ready_for_source : original_ready_for_source;
    if (!ready_for_source && (diagnostic_execution_ ||
        seconds(Clock::now() - received_wall_) + pending_->guidance_s < kControlDeadlineS)) return;
    const auto begin = Clock::now();
    const auto message = std::move(pending_);
    const auto head = producer_head_.load(std::memory_order_relaxed);
    // begin includes any audit wait in callback wall time. The wait has its own
    // statistics; receipt/source deadlines continue to use the original times.
    if (!audit_slot(head, consumer_tail_, kAuditCapacity, max_control_ring_occupancy_)) {
      ++lost_frames_;
      latch_fault(TransportFault::LogCapacity);
      issue_brake();
      controller_->reset_history();
      complete_epoch(source_ns);
      return;
    }
    auto& frame = frames_[head % kAuditCapacity];
    frame.has_result = false;
    frame.method_name = config_.method_name;
    frame.control_hold_s = config_.stopping.dt;
    frame.mode = core::MotionMode::CRUISE;
    frame.error.clear();
    frame.decode_s = frame.publish_s = frame.callback_s = frame.receipt_to_command_s = 0.0;
    frame.main_metadata_decode_s = frame.main_metadata_setter_s = 0.0;
    frame.main_actuator_metadata = main_actuator_metadata_;
    frame.dmpc_method = config_.method == core::Method::ShapeAwareDMPC;
    frame.diagnostic_execution = diagnostic_execution_; frame.original_candidate_qualified = false;
    frame.diagnostic_terminal_before_step = diagnostic_terminal_barrier_.snapshot();
    frame.original_ready_for_source = original_ready_for_source; frame.diagnostic_ready_for_source = diagnostic_ready_for_source;
    const auto& prior_diagnostic = controller_->last_diagnostic_model_assumption();
    frame.diagnostic_input_history_model_assumed = diagnostic_execution_ && prior_diagnostic.committed &&
      prior_diagnostic.target_epoch_ns == source_ns;
    frame.diagnostic_input_history_retired = diagnostic_execution_ && prior_diagnostic.retired &&
      source_ns >= prior_diagnostic.target_epoch_ns;
    frame.diagnostic_input_history_source_ns = frame.diagnostic_input_history_model_assumed || frame.diagnostic_input_history_retired ?
      prior_diagnostic.source_epoch_ns : -1;
    frame.diagnostic_rejection_bypassed = false; frame.source_timing_available = frame.source20ms_missed = false;
    frame.diagnostic_continuation_s = diagnostic_continuation_target_ns_ == source_ns ? diagnostic_continuation_s_ : 0.0;
    frame.publications.fill(FleetRobotPublication{}); frame.fleet_modes.fill(core::MotionMode::CRUISE);
    frame.recorder_publication = {}; frame.motion_publication_count = 0; frame.partial_motion_braked = false;
    frame.dmpc = {}; frame.common_source_steady_ns = frame.all_publish_done_steady_ns = -1;
    frame.command_source_actuator_metadata_present = false;
    frame.actuator_metadata = main_metadata::FleetMetadata{};
    frame.actuator_metadata.code = main_actuator_metadata_ ? main_metadata::Code::Missing : main_metadata::Code::Disabled;
    frame.planned_apply_ns = frame.hold_until_ns = -1;
    frame.cycle = ++cycles_;
    frame.session_generation = session_generation_;
    frame.session_barrier_steady_ns = session_barrier_steady_ns_;
    capture_recorder_snapshot(frame);
    frame.stamp_ns = source_ns;
    frame.receipt_ns = received_sim_ns_;
    frame.receipt_steady_ns = steady_ns(received_wall_);
    frame.guidance_s = message->guidance_s;
    frame.noise_active = message->noise_active;
    frame.mission_complete = message->mission_complete;
    frame.observation_age_s = (get_clock()->now().nanoseconds() - source_ns) * 1e-9;
    frame.stale_observation = source_ns <= last_source_ns_;
    frame.expired_motion_rejected = false;
    frame.injected_deadline_probe = false;
    frame.history_committed = false;
    frame.fault = time_gate(source_ns, last_source_ns_, get_clock()->now().nanoseconds(),
                            seconds(Clock::now() - received_wall_), config_.max_observation_age_s);
    TransportFault failure_origin = TransportFault::Malformed;
    try {
      if (message->header.frame_id != "world" || message->states.size() != input_.count * 5 ||
          message->modes.size() != input_.count || message->references.size() != input_.count * 2 ||
          !std::isfinite(message->priority) || !std::isfinite(message->guidance_s) || message->guidance_s < 0) {
        throw std::invalid_argument("Atomic native observation shape, frame or policy timing is invalid");
      }
      for (std::size_t i = 0; i < input_.count; ++i) {
        std::copy_n(message->states.begin() + i * 5, 5, input_.states[i].begin());
        std::copy_n(message->references.begin() + i * 2, 2, input_.references[i].begin());
        if (!core::finite(input_.states[i]) || !core::finite(input_.references[i])) {
          throw std::invalid_argument("Native observation contains a nonfinite state/reference");
        }
        input_.modes[i] = core::motion_mode(message->modes[i]);
      }
      frame.fleet_modes = input_.modes;
      input_.epoch_ns = source_ns;
      input_.sequence = source_sequence(source_ns);
      input_.priority = message->priority;
      input_.mission_complete = message->mission_complete;
      if (main_actuator_metadata_) {
        const auto metadata_begin = Clock::now();
        // Only the metadata allowlist is read here. FleetInput remains derived
        // from the declared (possibly noisy) states/references above.
        if (message->observation_scope != Observation::MAIN) {
          frame.actuator_metadata.code = main_metadata::Code::Scope;
        } else if (message->plants.size() > metadata_views_.size()) {
          frame.actuator_metadata.code = main_metadata::Code::Shape;
        } else {
          for (std::size_t i = 0; i < message->plants.size(); ++i)
            metadata_views_[i] = main_metadata::plant_view(message->plants[i]);
          main_metadata::decode_fleet(metadata_views_.data(), message->plants.size(), source_ns,
            metadata_policy_, frame.actuator_metadata);
          if (frame.actuator_metadata.ready) {
            for (std::size_t i = 0; i < frame.actuator_metadata.count; ++i) {
              if (frame.actuator_metadata.robots[i].source_steady_ns < session_barrier_steady_ns_) {
                frame.actuator_metadata = main_metadata::FleetMetadata{};
                frame.actuator_metadata.code = main_metadata::Code::Session;
                break;
              }
            }
          }
          if (frame.actuator_metadata.ready && frame.fault == TransportFault::None) {
            // Pin plugin lifecycle provenance on an originally timing-accepted
            // observation. It is independent of this node's lifecycle counter.
            for (std::size_t i = 0; i < frame.actuator_metadata.count; ++i) {
              const auto& m = frame.actuator_metadata.robots[i];
              metadata_policy_.expected_plant_sessions[i] = {true, m.session_generation, m.session_barrier_steady_ns};
            }
          }
        }
        frame.main_metadata_decode_s = seconds(Clock::now() - metadata_begin);
      }
      if (frame.actuator_metadata.ready && metadata_policy_.synchronous_common_source) {
        frame.common_source_steady_ns = frame.actuator_metadata.robots[0].source_steady_ns;
        frame.source_timing_available = frame.common_source_steady_ns >= session_barrier_steady_ns_ &&
          frame.common_source_steady_ns <= frame.receipt_steady_ns;
      }
      if (main_actuator_metadata_ && metadata_policy_.synchronous_common_source && !frame.actuator_metadata.ready)
        throw core::UnsupportedControlContract("Synchronous MAIN execution requires complete original source metadata");
      if (config_.acceleration_slew_enabled() && last_source_ns_ == -1) {
        if (!frame.actuator_metadata.ready || message->plants.size() != fleet_count_)
          throw core::UnsupportedControlContract("Initial acceleration slew anchor requires native startup admission");
        for (std::size_t i = 0; i < fleet_count_; ++i) {
          const auto& plant = message->plants[i];
          if (!plant.startup_admitted || plant.last_command_sequence != 0)
            throw core::UnsupportedControlContract("Initial acceleration slew anchor requires the admitted uncommanded rest start");
          input_.previous_applied_alpha[i] = 0.0;
          input_.previous_applied_acceleration[i] = 0.0;
          input_.previous_applied_epoch_ns[i] = source_ns - kControlPeriodNs;
          input_.previous_applied_provided[i] = true;
        }
      }
      const auto decoded = Clock::now();
      frame.decode_s = seconds(decoded - begin);
      // Reject stale snapshots before entering a continuation/history pipeline.
      // Their complete decoded inputs are still retained in the source log.
      const bool original_source_order = source_ns > last_source_ns_ && source_ns >= 0 && source_ns % kControlPeriodNs == 0;
      const bool diagnostic_source_accepted = diagnostic_execution_ && original_source_order &&
        (frame.fault == TransportFault::None || frame.fault == TransportFault::Deadline || frame.fault == TransportFault::Expired ||
         (frame.fault == TransportFault::FutureSource && frame.source_timing_available));
      if ((frame.fault == TransportFault::None || diagnostic_source_accepted) &&
          (!diagnostic_execution_ || diagnostic_terminal_barrier_.permits_core_step(source_ns))) {
        failure_origin = TransportFault::ControllerFailure;
        if (dmpc_link_) {
          // An absent/asynchronous metadata packet cannot be replaced by
          // receipt time or presumed to share the original plugin source.
          if (frame.actuator_metadata.ready && metadata_policy_.synchronous_common_source) {
            frame.common_source_steady_ns = frame.actuator_metadata.robots[0].source_steady_ns;
          }
          dmpc_link_->poll(source_ns, [this](const FleetDMPCOutcomeAudit& audit) { record_worker_outcome(audit); });
          frame.result = dmpc_link_->step(*controller_, input_, frame.common_source_steady_ns,
            steady_ns(Clock::now()), frame.dmpc);
          if (frame.common_source_steady_ns < session_barrier_steady_ns_)
            frame.dmpc.prepare = core::DMPCAsyncStatus::MissingCommonSource;
        } else {
          frame.result = controller_->step(input_);
        }
        frame.has_result = true;
        frame.original_candidate_qualified = complete_fleet_qualification(frame.result, fleet_count_);
        frame.fleet_modes = frame.result.effective_modes;
        frame.mission_complete = frame.result.mission_complete;
        if (!complete_fleet_qualification(frame.result, fleet_count_)) frame.fault = TransportFault::Unqualified;
        if (dmpc_link_ && frame.common_source_steady_ns < session_barrier_steady_ns_) {
          frame.fault = TransportFault::UnsupportedContract;
          frame.error = "MissingCommonSource: explicit synchronous original plugin source metadata is required";
        }
        if (!frame.result.task_fault.empty()) {
          frame.error = frame.result.task_fault;
          frame.fault = latch_fault(TransportFault::TaskFault);
        }
      }
      failure_origin = TransportFault::PublicationFailure;
      bool probe_trigger = false;
      for (std::size_t i = 0; i < fleet_count_; ++i) probe_trigger = probe_trigger || input_.states[i][3] >= probe_speed_;
      if (probe_work_s_ > 0 && !probe_done_ && probe_trigger) {
        const auto until = Clock::now() + std::chrono::duration<double>(probe_work_s_);
        while (Clock::now() < until) std::atomic_signal_fence(std::memory_order_seq_cst);
        probe_done_ = true;
        frame.injected_deadline_probe = true;
      }
      const auto late = time_gate(source_ns, last_source_ns_, get_clock()->now().nanoseconds(),
                                  seconds(Clock::now() - received_wall_) + frame.guidance_s,
                                  config_.max_observation_age_s);
      if (late != TransportFault::None) frame.fault = late;
      frame.expired_motion_rejected = frame.fault == TransportFault::Expired ||
        frame.fault == TransportFault::Reordered || frame.fault == TransportFault::FutureSource;
      if (latched_fault_ != TransportFault::None) frame.fault = latched_fault_;
      if (config_.method == core::Method::Full && frame.has_result && !frame.original_candidate_qualified)
        frame.fault = latch_fault(TransportFault::Unqualified);
      if (!diagnostic_execution_ && (frame.fault == TransportFault::Deadline || frame.fault == TransportFault::Expired ||
          frame.fault == TransportFault::Reordered || frame.fault == TransportFault::FutureSource)) {
        latch_fault(frame.fault);
      }
      // Capture the current DDS readers and cached byte-bound declaration
      // before actual publication; diagnostics never reads the graph later.
      capture_recorder_snapshot(frame);
      if (require_recorder_ && (!ready_announced_ ||
          (!frame.recorder_binding_valid && !frame.diagnostic_recorder_freshness_bypassed) ||
          frame.net_command_reader_count < 2 || frame.emergency_stop_reader_count < 2)) {
        revoke_recording_readiness(false);
        frame.recorder_readiness_lost = recorder_readiness_lost_;
        frame.error = "Matched recorder readiness was lost before command publication";
        frame.fault = latched_fault_ == TransportFault::None ? TransportFault::LogCapacity : latched_fault_;
      }
      const auto publish_begin = Clock::now();
      const bool diagnostic_certificate_rejection = diagnostic_execution_ && frame.has_result && original_source_order &&
        latched_fault_ == TransportFault::None && (frame.fault == TransportFault::None || frame.fault == TransportFault::Unqualified ||
          frame.fault == TransportFault::Deadline || frame.fault == TransportFault::Expired ||
          (frame.fault == TransportFault::FutureSource && frame.source_timing_available));
      frame.diagnostic_rejection_bypassed = (diagnostic_certificate_rejection &&
        (frame.fault != TransportFault::None || !frame.original_candidate_qualified)) ||
        frame.diagnostic_recorder_freshness_bypassed;
      frame.command_brake = frame.fault != TransportFault::None && !diagnostic_certificate_rejection;
      if (frame.command_brake) {
        frame.command_stamp_ns = issue_brake(&frame); controller_->reset_history();
      } else {
        const auto publication = publish_complete_fleet(frame.result, fleet_count_, frame.receipt_steady_ns,
          frame.guidance_s, [] { return steady_ns(Clock::now()); },
          [this, &frame](std::size_t i) { return publication_dependencies_ready(frame, i); },
          [this, &frame, &message, source_ns](std::size_t i) {
            const auto& robot = frame.result.robots[i]; auto& command = commands_[i]; auto& p = frame.publications[i];
            command.header.stamp = message->header.stamp; command.source_epoch_ns = source_ns;
            command.sequence = input_.sequence; command.receipt_ns = received_sim_ns_;
            command.receipt_steady_ns = frame.receipt_steady_ns;
            command.not_before_ns = source_ns + config_.dispatch_delay_ns + config_.execution_delay_ns;
            command.not_after_ns = command.not_before_ns; command.hold_until_ns = command.not_before_ns + kControlPeriodNs;
            command.raw_control = robot.raw_control; command.acceleration = robot.net_control;
            command.qualified = robot.execution_qualified; command.history_epoch = frame.result.history_input_epoch;
            command.diagnostic_execution = diagnostic_execution_;
            command.brake = false;
            const auto setter_begin = Clock::now();
            main_metadata::write_command_metadata(command, main_actuator_metadata_ ?
              main_metadata::bind_command_metadata(frame.actuator_metadata, i) : main_metadata::CommandMetadata{});
            fleet_planner::write_identity(command, frame.dmpc.active_identity, dmpc_link_ != nullptr);
            p.source_metadata_present = command.source_actuator_metadata_present;
            p.metadata_setter_s = seconds(Clock::now() - setter_begin);
            frame.main_metadata_setter_s += p.metadata_setter_s;
            frame.command_source_actuator_metadata_present = frame.command_source_actuator_metadata_present || p.source_metadata_present;
            command.publish_ns = get_clock()->now().nanoseconds(); command.publish_steady_ns = steady_ns(Clock::now());
            p.motion_publish_ns = command.publish_ns; p.motion_publish_steady_ns = command.publish_steady_ns;
            command_pubs_[i]->publish(command);
            p.motion_published = true; p.motion_done_steady_ns = steady_ns(Clock::now());
          }, diagnostic_execution_, &config_);
        if (publication != TransportFault::None) {
          frame.fault = latch_fault(publication);
          if (publication == TransportFault::LogCapacity) revoke_recording_readiness(false);
          frame.command_brake = true; frame.command_stamp_ns = issue_brake(&frame); controller_->reset_history();
        } else {
          frame.command_stamp_ns = source_ns;
          frame.planned_apply_ns = commands_[0].not_before_ns; frame.hold_until_ns = commands_[0].hold_until_ns;
          FleetPlannerCommandLedger::Entry entry;
          entry.source_epoch_ns = source_ns; entry.sequence = input_.sequence; entry.count = fleet_count_;
          entry.published_complete = true; entry.certificate_qualified = frame.original_candidate_qualified;
          entry.diagnostic = diagnostic_execution_; entry.planner = dmpc_link_ != nullptr; entry.identity = frame.dmpc.active_identity;
          for (std::size_t i = 0; i < fleet_count_; ++i) {
            entry.publish_steady_ns[i] = frame.publications[i].motion_publish_steady_ns;
            entry.issued_raw[i] = commands_[i].raw_control; entry.requested_net[i] = commands_[i].acceleration;
          }
          if (!command_ledger_.record(entry)) throw std::runtime_error("Complete fleet publication could not be bound to actual report ledger");
          if (diagnostic_execution_ && !diagnostic_terminal_barrier_.begin_complete_publication(source_ns,
              static_cast<std::uint64_t>(input_.sequence), fleet_count_, steady_ns(Clock::now())))
            throw std::runtime_error("Complete diagnostic publication could not acquire its real terminal source barrier");
        }
      }
      auto finished = Clock::now();
      frame.publish_s = seconds(finished - publish_begin);
      frame.publish_ns = get_clock()->now().nanoseconds();
      frame.publish_steady_ns = steady_ns(finished);
      frame.receipt_to_command_s = seconds(finished - received_wall_);
      if (!diagnostic_execution_ && frame.receipt_to_command_s + frame.guidance_s > kControlDeadlineS && !frame.command_brake) {
        const auto brake_publish_begin = Clock::now();
        frame.command_stamp_ns = issue_brake(&frame);
        finished = Clock::now();
        frame.publish_s += seconds(finished - brake_publish_begin);
        frame.publish_ns = get_clock()->now().nanoseconds();
        frame.publish_steady_ns = steady_ns(finished);
        frame.command_brake = true;
        frame.fault = latch_fault(TransportFault::Deadline);
        controller_->reset_history();
      }
      last_source_ns_ = std::max(source_ns, last_source_ns_);
    } catch (const std::exception& error) {
      frame.error = error.what();
      frame.fault = latch_fault(dynamic_cast<const core::UnsupportedControlContract*>(&error) ?
        TransportFault::UnsupportedContract : failure_origin);
      frame.command_stamp_ns = issue_brake(&frame);
      frame.command_brake = true;
      frame.publish_ns = get_clock()->now().nanoseconds();
      frame.publish_steady_ns = steady_ns(Clock::now());
      controller_->reset_history();
    }
    // Frame copy, actual qualification and publishing are inside the deadline.
    const auto finished = Clock::now();
    frame.callback_s = seconds(finished - begin);
    frame.receipt_to_command_s = seconds(finished - received_wall_);
    frame.deadline_missed = frame.receipt_to_command_s + frame.guidance_s > kControlDeadlineS;
    if (!diagnostic_execution_ && frame.deadline_missed && !frame.command_brake) {
      const auto brake_publish_begin = Clock::now();
      frame.command_stamp_ns = issue_brake(&frame);
      const auto brake_published = Clock::now();
      frame.publish_s += seconds(brake_published - brake_publish_begin);
      frame.publish_ns = get_clock()->now().nanoseconds();
      frame.publish_steady_ns = steady_ns(brake_published);
      frame.command_brake = true;
      frame.fault = latch_fault(TransportFault::Deadline);
      controller_->reset_history();
      frame.callback_s = seconds(Clock::now() - begin);
      frame.receipt_to_command_s = seconds(Clock::now() - received_wall_);
    }
    frame.all_publish_done_steady_ns = steady_ns(Clock::now());
    frame.callback_s = seconds(Clock::now() - begin);
    frame.receipt_to_command_s = (frame.all_publish_done_steady_ns - frame.receipt_steady_ns) * 1e-9;
    frame.deadline_missed = fleet_deadline_missed(frame.receipt_steady_ns, frame.all_publish_done_steady_ns, frame.guidance_s);
    if (!diagnostic_execution_ && frame.deadline_missed && !frame.command_brake) {
      const auto brake_begin = Clock::now();
      frame.command_stamp_ns = issue_brake(&frame); frame.command_brake = true;
      frame.fault = latch_fault(TransportFault::Deadline); controller_->reset_history();
      frame.publish_s += seconds(Clock::now() - brake_begin);
      frame.all_publish_done_steady_ns = steady_ns(Clock::now());
      frame.receipt_to_command_s = (frame.all_publish_done_steady_ns - frame.receipt_steady_ns) * 1e-9;
      frame.callback_s = seconds(Clock::now() - begin);
    }
    if (frame.command_brake && source_ns >= 0) command_ledger_.revoke(static_cast<std::uint64_t>(source_sequence(source_ns)));
    frame.source20ms_missed = !frame.source_timing_available ||
      frame.all_publish_done_steady_ns - frame.common_source_steady_ns > kControlPeriodNs;
    for (std::size_t i = 0; i < fleet_count_; ++i) if (frame.publications[i].motion_published) ++frame.motion_publication_count;
    frame.partial_motion_braked = frame.command_brake && frame.motion_publication_count > 0 &&
      frame.motion_publication_count < fleet_count_;
    diagnostic_recorder_freshness_bypass_checks_ += frame.recorder_publication.diagnostic_freshness_bypass_check_count;
    if (frame.diagnostic_recorder_freshness_bypassed && !frame.command_brake) ++diagnostic_recorder_freshness_bypasses_;
    if (frame.recorder_publication.diagnostic_freshness_bypassed && frame.partial_motion_braked)
      ++diagnostic_recorder_freshness_bypass_partial_brakes_;
    if (frame.recorder_publication.diagnostic_freshness_bypassed && frame.command_brake && frame.motion_publication_count == 0)
      ++diagnostic_recorder_freshness_bypass_rejected_without_motion_;
    if (diagnostic_execution_ && !frame.command_brake) last_diagnostic_publication_wall_ = Clock::now();
    frame.diagnostic_terminal_after_publication = diagnostic_terminal_barrier_.snapshot();
    max_control_ring_occupancy_ = std::max(max_control_ring_occupancy_,
      head + 1 - consumer_tail_.load(std::memory_order_acquire));
    producer_head_.store(head + 1, std::memory_order_release);
    // The physics barrier receives this after complete fleet publication and
    // ledger recording, including explicit fault braking.
    complete_epoch(source_ns);
  }

  void receive_report(const Report& report, std::size_t topic_robot_id) {
    if (!enabled_ || !controller_ || !execution_join_) return;
    if (report.robot_id != topic_robot_id || report.robot_id >= fleet_count_ || report.header.frame_id != "world") {
      latch_fault(TransportFault::ExecutionMismatch);
      record_execution_event(report, ExecutionEvent::RejectedEvidence, false, "execution_report_topic_identity_mismatch");
      controller_->reset_history(); issue_brake(); return;
    }
    if (report.phase >= 1 && report.phase <= 3 &&
        !current_execution_session(report.source_steady_ns, report.publish_steady_ns,
                                   session_barrier_steady_ns_)) {
      record_execution_event(report, ExecutionEvent::RejectedEvidence, false,
                             "execution_evidence_outside_active_session");
      return;
    }
    if (report.physical_fault) {
      if (latched_fault_ != TransportFault::PhysicalFault) {
        latch_fault(TransportFault::PhysicalFault);
        record_execution_event(report, ExecutionEvent::PhysicalFault, false, report.reason);
        controller_->reset_history();
        issue_brake();
      }
      return;
    }
    if ((report.phase == 1 || report.phase == 2) && !command_ledger_.matches(report)) {
      latch_fault(TransportFault::ExecutionMismatch);
      record_execution_event(report, ExecutionEvent::RejectedEvidence, false, "actual_report_does_not_match_complete_fleet_publication");
      controller_->reset_history(); issue_brake(); return;
    }
    core::ExecutionEvidence evidence;
    evidence.robot_id = report.robot_id;
    evidence.epoch_ns = evidence.source_ns = report.source_epoch_ns;
    evidence.sequence = report.sequence;
    evidence.receipt_ns = report.receipt_ns;
    evidence.apply_ns = report.apply_ns;
    evidence.hold_end_ns = report.hold_end_ns;
    evidence.hold_until_ns = report.hold_until_ns;
    evidence.raw_control = report.raw_control;
    evidence.net_control = report.requested_net;
    evidence.maximum_net_error = report.maximum_net_error;
    evidence.apply_state = report.apply_state;
    evidence.end_state = report.end_state;
    evidence.state_available = report.phase == 2 && report.complete &&
      report.measurement_available && !report.measurement_gap;
    evidence.valid = original_execution_valid(report);
    evidence.complete = report.complete;
    evidence.brake = report.brake || report.watchdog;
    evidence.physical_fault = report.physical_fault;
    evidence.status = report.phase;
    if (execution_join_->incompatible(evidence) || !core::finite(evidence.raw_control) ||
        !core::finite(evidence.net_control) || !core::finite(evidence.maximum_net_error) ||
        evidence.maximum_net_error[0] < 0 || evidence.maximum_net_error[1] < 0) {
      latch_fault(TransportFault::ExecutionMismatch);
      record_execution_event(report, ExecutionEvent::RejectedEvidence, false,
                             "incompatible_or_nonfinite_execution_evidence");
      controller_->reset_history();
      issue_brake();
      return;
    }
    if (report.phase == 3 || (report.phase == 2 &&
        ((!report.valid && !diagnostic_execution_) || !report.complete || !evidence.state_available))) {
      latch_fault(TransportFault::ExecutionMismatch);
      const std::string_view reason = report.phase == 3 ? std::string_view(report.reason) :
        !report.complete ? "incomplete_actual_hold" :
        !evidence.state_available ? "missing_actual_apply_end_measurement" : "invalid_actual_hold";
      record_execution_event(report, ExecutionEvent::RejectedEvidence, false, reason);
      controller_->reset_history();
      issue_brake();
      return;
    }
    // Command memory is distinct from safety/history certification: a real
    // same-epoch apply remains the slew anchor even when the safety rows fail.
    if (config_.acceleration_slew_enabled() && !evidence.brake &&
        (report.phase == 1 || (report.phase == 2 && report.complete)) &&
        report.apply_ns == report.source_epoch_ns && report.apply_reference_reset_observed &&
        (!input_.previous_applied_provided[report.robot_id] ||
         report.source_epoch_ns >= input_.previous_applied_epoch_ns[report.robot_id])) {
      input_.previous_applied_alpha[report.robot_id] = report.requested_net[1];
      input_.previous_applied_acceleration[report.robot_id] = report.requested_net[0];
      input_.previous_applied_epoch_ns[report.robot_id] = report.source_epoch_ns;
      input_.previous_applied_provided[report.robot_id] = true;
    }
    if (diagnostic_execution_) diagnostic_terminal_barrier_.observe_terminal(evidence, steady_ns(Clock::now()));
    if (execution_join_->add(evidence)) {
      auto* entry = execution_join_->take(evidence.sequence);
      if (entry) {
        const auto actual_commit_begin = Clock::now();
        const bool committed = controller_->commit_actual(entry->epoch_ns, entry->evidence, config_.count);
        original_actual_commit_s_ = seconds(Clock::now() - actual_commit_begin);
        record_execution_event(report, ExecutionEvent::FleetHold, committed,
                               committed ? std::string_view{} : controller_->last_commit_failure(), entry);
        if (diagnostic_execution_ && !committed) {
          const auto* command = command_ledger_.find(static_cast<std::uint64_t>(entry->sequence), entry->epoch_ns);
          const auto assumption_begin = Clock::now();
          const bool assumed = command && controller_->commit_diagnostic_model_assumption(entry->epoch_ns,
            command->issued_raw, fleet_count_);
          diagnostic_continuation_s_ = seconds(Clock::now() - assumption_begin);
          const auto& assumption = controller_->last_diagnostic_model_assumption();
          diagnostic_continuation_target_ns_ = assumption.target_epoch_ns;
          record_execution_event(report, ExecutionEvent::DiagnosticModelAssumption, false,
            assumed ? std::string_view{} : std::string_view(assumption.reason), entry);
          if (!assumed) {
            const auto retirement_begin = Clock::now();
            const bool retired = controller_->retire_diagnostic_candidate(entry->epoch_ns);
            diagnostic_continuation_s_ += seconds(Clock::now() - retirement_begin);
            diagnostic_continuation_target_ns_ = controller_->last_diagnostic_model_assumption().target_epoch_ns;
            record_execution_event(report, ExecutionEvent::DiagnosticRetirement, false,
              controller_->last_diagnostic_model_assumption().retirement_reason, entry);
            if (!retired) { latch_fault(TransportFault::ExecutionMismatch); issue_brake(); }
          }
        } else if (!diagnostic_execution_ && !committed) {
          if (latched_fault_ != TransportFault::LogCapacity) latch_fault(TransportFault::ExecutionMismatch);
          issue_brake();
          controller_->reset_history();
        }
        if (diagnostic_execution_ && latched_fault_ == TransportFault::None &&
            !diagnostic_terminal_barrier_.resolve_actual_join(entry->epoch_ns,
              static_cast<std::uint64_t>(entry->sequence), fleet_count_, steady_ns(Clock::now()))) {
          latch_fault(TransportFault::ExecutionMismatch);
          record_execution_event(report, ExecutionEvent::RejectedEvidence, false,
                                 "diagnostic_complete_join_does_not_match_pending_publication", entry);
          issue_brake();
        }
      }
    }
  }

  void record_execution_event(const Report& report, ExecutionEvent event, bool committed,
                              std::string_view reason, const ExecutionJoin::Entry* joined = nullptr) {
    const auto head = execution_producer_head_.load(std::memory_order_relaxed);
    if (!audit_slot(head, execution_consumer_tail_, kExecutionAuditCapacity, max_execution_ring_occupancy_)) {
      ++lost_execution_events_;
      latch_fault(TransportFault::LogCapacity);
      controller_->reset_history();
      issue_brake();
      complete_epoch(report.source_epoch_ns);
      return;
    }
    auto& frame = execution_frames_[head % kExecutionAuditCapacity];
    frame.stamp_ns = get_clock()->now().nanoseconds();
    frame.diagnostic_terminal = diagnostic_terminal_barrier_.snapshot();
    frame.session_generation = session_generation_;
    frame.session_barrier_steady_ns = session_barrier_steady_ns_;
    frame.source_epoch_ns = report.source_epoch_ns;
    frame.sequence = static_cast<std::int64_t>(report.sequence);
    frame.apply_ns = report.apply_ns;
    frame.hold_end_ns = report.hold_end_ns;
    frame.reported_robot_id = report.robot_id;
    frame.phase = report.phase;
    frame.event = event;
    frame.committed = committed;
    frame.pair_history_committed = false;
    frame.history_target_epoch_ns = -1;
    frame.history_entries.clear();
    frame.history_configuration_version = 0;
    if (committed && controller_) {
      controller_->committed_history(history_snapshot_);
      frame.pair_history_committed = history_snapshot_.actual_execution_committed;
      frame.history_target_epoch_ns = history_snapshot_.target_epoch_ns;
      frame.history_entries = history_snapshot_.entries;
      frame.history_configuration_version = history_snapshot_.configuration_version;
    }
    frame.measurement_available = report.measurement_available;
    frame.physical_fault = report.physical_fault;
    frame.fleet_evidence_count = joined ? fleet_count_ : 0;
    frame.fleet_seen.fill(false);
    if (joined) { frame.fleet_evidence = joined->evidence; frame.fleet_seen = joined->seen; }
    auto& reported = frame.reported_evidence;
    reported.robot_id = report.robot_id; reported.epoch_ns = reported.source_ns = report.source_epoch_ns;
    reported.sequence = static_cast<std::int64_t>(report.sequence); reported.receipt_ns = report.receipt_ns;
    reported.apply_ns = report.apply_ns; reported.hold_end_ns = report.hold_end_ns; reported.hold_until_ns = report.hold_until_ns;
    reported.raw_control = report.raw_control; reported.net_control = report.requested_net;
    reported.maximum_net_error = report.maximum_net_error; reported.apply_state = report.apply_state; reported.end_state = report.end_state;
    reported.state_available = report.phase == 2 && report.complete && report.measurement_available && !report.measurement_gap;
    reported.valid = report.valid; reported.complete = report.complete; reported.brake = report.brake || report.watchdog;
    reported.physical_fault = report.physical_fault; reported.status = report.phase;
    frame.original_report_qualified = report.original_qualified;
    frame.reported_measurement_gap = report.measurement_gap; frame.reported_watchdog = report.watchdog;
    frame.reported_source_steady_ns = report.source_steady_ns; frame.reported_publish_steady_ns = report.publish_steady_ns;
    frame.reported_apply_steady_ns = report.apply_steady_ns; frame.reported_hold_end_steady_ns = report.hold_end_steady_ns;
    frame.reported_measured_net_mean = report.measured_net_mean;
    const auto& original = controller_->last_result();
    frame.original_candidate_available = original.epoch_ns == report.source_epoch_ns && original.count == fleet_count_;
    frame.original_fleet_qualified = frame.original_candidate_available && original.qualified;
    frame.original_robot_qualified.fill(false); frame.original_qualification_reason_sizes.fill(0);
    if (frame.original_candidate_available) for (std::size_t i = 0; i < fleet_count_; ++i) {
      frame.original_robot_qualified[i] = original.robots[i].execution_qualified;
      const auto& reason_text = original.robots[i].qualification_reason;
      const auto size = std::min(reason_text.size(), frame.original_qualification_reasons[i].size());
      frame.original_qualification_reason_sizes[i] = size;
      std::copy_n(reason_text.data(), size, frame.original_qualification_reasons[i].data());
    }
    frame.original_actual_commit_attempted = event == ExecutionEvent::FleetHold ||
      event == ExecutionEvent::DiagnosticModelAssumption || event == ExecutionEvent::DiagnosticRetirement;
    const auto& actual_failure = controller_->last_commit_failure();
    frame.original_actual_failure_size = frame.original_actual_commit_attempted ?
      std::min(actual_failure.size(), frame.original_actual_failure.size()) : 0;
    std::copy_n(actual_failure.data(), frame.original_actual_failure_size, frame.original_actual_failure.data());
    frame.planner = fleet_planner::read_identity(report); frame.planner_command = report.planner_command;
    frame.planner_gate_checked = report.planner_gate_checked; frame.planner_gate_accepted = report.planner_gate_accepted;
    frame.diagnostic_execution = diagnostic_execution_ && report.diagnostic_execution;
    frame.diagnostic_model_assumed = event == ExecutionEvent::DiagnosticModelAssumption &&
      controller_->last_diagnostic_model_assumption().committed;
    frame.diagnostic_history_complete = event == ExecutionEvent::DiagnosticModelAssumption &&
      controller_->last_diagnostic_model_assumption().history_complete;
    frame.diagnostic_pending_resolved = event == ExecutionEvent::DiagnosticModelAssumption &&
      controller_->last_diagnostic_model_assumption().pending_resolved;
    const bool continuation_event = event == ExecutionEvent::DiagnosticModelAssumption || event == ExecutionEvent::DiagnosticRetirement;
    frame.diagnostic_continuation_s = continuation_event ? diagnostic_continuation_s_ : 0.0;
    frame.original_actual_commit_s = event == ExecutionEvent::FleetHold ? original_actual_commit_s_ : 0.0;
    frame.diagnostic_retired = frame.diagnostic_actual_execution_committed = false;
    frame.diagnostic_assumption_source_ns = frame.diagnostic_assumption_target_ns = frame.diagnostic_assumption_sequence = -1;
    frame.diagnostic_assumption_count = frame.diagnostic_history_entry_count = frame.diagnostic_expected_history_entry_count = 0;
    frame.diagnostic_assumption_reason_size = frame.diagnostic_retirement_reason_size = 0;
    frame.diagnostic_same_epoch_apply = report.diagnostic_same_epoch_apply;
    frame.diagnostic_original20ms_gate_passed = report.diagnostic_original20ms_gate_passed;
    frame.diagnostic_source20ms_missed = report.diagnostic_source20ms_missed;
    frame.diagnostic_gate_wall_wait_s = report.diagnostic_gate_wall_wait_s; frame.diagnostic_gate_code = report.diagnostic_gate_code;
    if (continuation_event) {
      const auto& assumption = controller_->last_diagnostic_model_assumption();
      frame.diagnostic_model_assumed = assumption.committed;
      frame.diagnostic_history_complete = assumption.history_complete;
      frame.diagnostic_pending_resolved = assumption.pending_resolved;
      frame.diagnostic_retired = assumption.retired;
      frame.diagnostic_actual_execution_committed = assumption.actual_execution_committed;
      frame.diagnostic_assumption_source_ns = assumption.source_epoch_ns;
      frame.diagnostic_assumption_target_ns = assumption.target_epoch_ns;
      frame.diagnostic_assumption_sequence = assumption.sequence; frame.diagnostic_assumption_count = assumption.count;
      frame.diagnostic_history_entry_count = assumption.history_entries;
      frame.diagnostic_expected_history_entry_count = assumption.expected_history_entries;
      frame.diagnostic_issued_raw = assumption.issued_raw; frame.diagnostic_model_net = assumption.model_net;
      frame.diagnostic_original_input_boxes = assumption.original_input_boxes;
      frame.diagnostic_physical_raw_boxes = assumption.physical_raw_boxes;
      frame.diagnostic_original_box_contains_raw = assumption.original_input_box_contains_raw;
      frame.diagnostic_physical_box_contains_raw = assumption.physical_raw_box_contains_raw;
      frame.diagnostic_assumption_reason_size = std::min(assumption.reason.size(), frame.diagnostic_assumption_reason.size());
      std::copy_n(assumption.reason.data(), frame.diagnostic_assumption_reason_size, frame.diagnostic_assumption_reason.data());
      frame.diagnostic_retirement_reason_size = std::min(assumption.retirement_reason.size(), frame.diagnostic_retirement_reason.size());
      std::copy_n(assumption.retirement_reason.data(), frame.diagnostic_retirement_reason_size, frame.diagnostic_retirement_reason.data());
      frame.history_target_epoch_ns = assumption.target_epoch_ns;
      controller_->committed_history(history_snapshot_);
      frame.history_entries = history_snapshot_.entries;
      frame.history_configuration_version = history_snapshot_.configuration_version;
      frame.pair_history_committed = false;
    }
    frame.reason_size = std::min(reason.size(), frame.reason.size());
    if (frame.reason_size) std::copy_n(reason.data(), frame.reason_size, frame.reason.data());
    max_execution_ring_occupancy_ = std::max(max_execution_ring_occupancy_,
      head + 1 - execution_consumer_tail_.load(std::memory_order_acquire));
    execution_producer_head_.store(head + 1, std::memory_order_release);
  }

  void watchdog() {
    if (!enabled_ || !ready_announced_) return;
    const auto now = get_clock()->now().nanoseconds();
    if (last_clock_ns_ >= 0 && now < last_clock_ns_) {
      latch_fault(TransportFault::ClockReset);
      issue_brake();
      publish_ready(false);
      reset_execution_session();
      return;
    }
    last_clock_ns_ = now;
    // A synchronous Gazebo barrier pauses physical time while waiting for the
    // current result. Feedback age follows that physical clock; the measured
    // wall delay is retained in the control timing records.
    const bool physics_wait = diagnostic_execution_ && metadata_policy_.synchronous_common_source;
    const double wall_gap = seconds(Clock::now() -
      (diagnostic_execution_ ? last_diagnostic_publication_wall_ : last_observation_wall_));
    if (observation_watchdog_expired(last_source_ns_, now, config_.max_observation_age_s,
                                     wall_gap, physics_wait)) {
      if (latched_fault_ == TransportFault::None) latch_fault(TransportFault::Expired);
      issue_brake();
      controller_->reset_history();
    }
  }

  void reset_fault(std_srvs::srv::Trigger::Response& response) {
    const auto now = get_clock()->now().nanoseconds();
    const bool physics_rest = fleet_physical_rest(truth_, fleet_count_, now, config_.max_observation_age_s, stop_tolerance_);
    const bool fresh_qualified = controller_ && complete_fleet_qualification(controller_->last_result(), fleet_count_) &&
      last_source_ns_ >= 0 && now >= last_source_ns_ && (now - last_source_ns_) * 1e-9 <= config_.max_observation_age_s;
    if (!enabled_ || !physics_rest || !fresh_qualified || lost_frames_ || lost_execution_events_ || lost_worker_events_ ||
        consumer_failed_.load(std::memory_order_acquire)) {
      response.success = false;
      response.message = "Recovery requires active fleet owner, every car at fresh physical rest, fresh full-fleet qualification, and no missing audit record";
      return;
    }
    reset_execution_session(); latched_fault_ = TransportFault::None; pending_.reset();
    if (dmpc_link_) dmpc_link_->start();
    publish_ready(false); ready_announced_ = false;
    response.success = true;
    response.message = "Whole fleet reset from fresh actual rest and complete qualification; original plugin gate awaits all ready topics";
  }

  Json frame_json(const AuditFrame& frame, std::size_t robot_id_) const {
    Json output;
    if (frame.has_result) output = Json::parse(core::Controller::audit_json(frame.result));
    if (!output.is_object()) output = Json::object();
    const auto& robot = frame.result.robots[robot_id_];
    output["robot_id"] = robot_id_;
    output["backend"] = "amr_control_core_cpp17_double";
    output["method"] = frame.method_name;
    output["stamp_ns"] = frame.stamp_ns;
    output["source_epoch_ns"] = frame.stamp_ns;
    output["receipt_ns"] = frame.receipt_ns;
    const auto& p = frame.publications[robot_id_];
    output["publish_ns"] = frame.command_brake ? p.brake_publish_ns : p.motion_publish_ns;
    output["receipt_steady_ns"] = frame.receipt_steady_ns;
    output["publish_steady_ns"] = frame.command_brake ? p.brake_publish_steady_ns : p.motion_publish_steady_ns;
    output["fleet_owner"] = true; output["fleet_count"] = fleet_count_;
    output["has_result"] = frame.has_result;
    output["fleet_compute_identity"] = {{"session_generation", frame.session_generation}, {"source_epoch_ns", frame.stamp_ns}};
    output["shared_compute_span_count"] = 1;
    output["all_publish_done_steady_ns"] = frame.all_publish_done_steady_ns;
    output["motion_publish_ns"] = p.motion_publish_ns; output["motion_publish_steady_ns"] = p.motion_publish_steady_ns;
    output["motion_publish_done_steady_ns"] = p.motion_done_steady_ns; output["motion_published"] = p.motion_published;
    output["brake_publish_ns"] = p.brake_publish_ns; output["brake_publish_steady_ns"] = p.brake_publish_steady_ns;
    output["brake_publish_done_steady_ns"] = p.brake_done_steady_ns; output["brake_published"] = p.brake_published;
    output["dmpc_common_source_steady_ns"] = frame.common_source_steady_ns;
    output["dmpc_control_cycle"] = dmpc_cycle_json(frame.dmpc);
    output["diagnostic_execution"] = frame.diagnostic_execution;
    output["diagnostic_result_eligible_for_safety_acceptance"] = !frame.diagnostic_execution;
    output["original_candidate_qualified"] = frame.original_candidate_qualified;
    output["original_ready_for_source"] = frame.original_ready_for_source;
    output["diagnostic_ready_for_source"] = frame.diagnostic_ready_for_source;
    output["diagnostic_terminal_before_step"] = terminal_snapshot_json(frame.diagnostic_terminal_before_step);
    output["diagnostic_terminal_after_publication"] = terminal_snapshot_json(frame.diagnostic_terminal_after_publication);
    output["diagnostic_rejection_bypassed"] = frame.diagnostic_rejection_bypassed;
    output["diagnostic_continuation_s"] = frame.diagnostic_continuation_s;
    output["diagnostic_input_history_model_assumed"] = frame.diagnostic_input_history_model_assumed;
    output["diagnostic_input_history_retired"] = frame.diagnostic_input_history_retired;
    output["diagnostic_input_history_source_epoch_ns"] = frame.diagnostic_input_history_source_ns;
    output["history_input_source"] = frame.diagnostic_input_history_model_assumed ? "diagnostic_model_assumed" :
      frame.diagnostic_input_history_retired ? "diagnostic_retired_without_axes" : "original_controller_history";
    output["source_timing_available"] = frame.source_timing_available;
    output["common_source_steady_ns"] = frame.common_source_steady_ns;
    output["source_to_receipt_s"] = frame.source_timing_available ?
      Json((frame.receipt_steady_ns - frame.common_source_steady_ns) * 1e-9) : Json(nullptr);
    output["source_to_fleet_publish_done_s"] = frame.source_timing_available ?
      Json((frame.all_publish_done_steady_ns - frame.common_source_steady_ns) * 1e-9) : Json(nullptr);
    output["source20ms_missed"] = frame.source20ms_missed;
    output["planned_apply_ns"] = frame.planned_apply_ns;
    output["hold_until_ns"] = frame.hold_until_ns;
    output["command_stamp_ns"] = frame.command_stamp_ns;
    output["cycle_index"] = frame.cycle;
    output["session_generation"] = frame.session_generation;
    output["session_barrier_steady_ns"] = frame.session_barrier_steady_ns;
    output["require_recorder"] = frame.require_recorder;
    output["recorder_binding_valid"] = frame.recorder_binding_valid;
    output["diagnostic_recorder_freshness_bypassed"] = frame.diagnostic_recorder_freshness_bypassed;
    const auto& recorder_publication = frame.recorder_publication;
    output["original_recorder_publication_gate_checked"] = recorder_publication.recorder_check_count != 0;
    output["original_recorder_publication_gate_passed"] = recorder_publication.recorder_check_count == 0 ? Json(nullptr) :
      Json(frame.recorder_binding_valid && frame.net_command_reader_count >= 2 && frame.emergency_stop_reader_count >= 2 &&
        recorder_publication.original_gate_passed);
    output["recorder_publication_check_count"] = recorder_publication.check_count;
    output["recorder_publication_recorder_check_count"] = recorder_publication.recorder_check_count;
    output["recorder_publication_freshness_bypass_check_count"] = recorder_publication.diagnostic_freshness_bypass_check_count;
    output["publication_log_checked"] = recorder_publication.log_check_count != 0;
    output["publication_log_ready"] = recorder_publication.log_check_count == 0 ? Json(nullptr) : Json(recorder_publication.log_ready);
    output["motion_publication_count"] = frame.motion_publication_count;
    output["partial_motion_braked"] = frame.partial_motion_braked;
    Json publication_checks = Json::array();
    for (std::size_t i = 0; i < fleet_count_; ++i) {
      const auto& check = recorder_publication.checks[i];
      publication_checks.push_back({{"robot_id", i}, {"checked", check.checked}, {"recorder_checked", check.recorder_checked},
        {"check_steady_ns", check.check_steady_ns}, {"declared_steady_ns", check.declared_steady_ns},
        {"received_steady_ns", check.received_steady_ns}, {"command_readers", check.command_readers},
        {"emergency_readers", check.emergency_readers}, {"fleet_minimum_command_readers", check.fleet_minimum_command_readers},
        {"fleet_minimum_emergency_readers", check.fleet_minimum_emergency_readers}, {"recorder_publishers", check.recorder_publishers},
        {"transport_ready", check.checked ? Json(check.transport_ready) : Json(nullptr)},
        {"original_binding_valid", check.recorder_checked ? Json(check.original_binding_valid) : Json(nullptr)},
        {"same_admitted_identity", check.recorder_checked ? Json(check.same_admitted_identity) : Json(nullptr)},
        {"original_gate_passed", check.recorder_checked ? Json(check.original_gate_passed) : Json(nullptr)},
        {"diagnostic_freshness_bypassed", check.recorder_checked ? Json(check.diagnostic_freshness_bypassed) : Json(nullptr)},
        {"recorder_ready", check.recorder_checked ? Json(check.recorder_ready) : Json(nullptr)},
        {"log_checked", check.log_checked}, {"log_check_steady_ns", check.log_check_steady_ns},
        {"log_ready", check.log_checked ? Json(check.log_ready) : Json(nullptr)},
        {"publication_ready", check.checked ? Json(check.publication_ready) : Json(nullptr)}});
    }
    output["recorder_publication_checks"] = std::move(publication_checks);
    output["net_command_reader_count"] = p.command_readers;
    output["emergency_stop_reader_count"] = p.emergency_readers;
    output["recorder_publisher_count"] = frame.recorder_publisher_count;
    output["recorder_received_steady_ns"] = frame.recorder_received_steady_ns;
    output["recorder_snapshot_steady_ns"] = frame.recorder_snapshot_steady_ns;
    output["recorder_identity"] = frame.recorder_identity_json.empty() ? Json(nullptr) :
      Json::parse(frame.recorder_identity_json);
    output["recorder_readiness_lost"] = frame.recorder_readiness_lost;
    output["recorder_admission_binding_valid"] = frame.recorder_admission_binding_valid;
    output["recorder_admission_identity"] = frame.recorder_admission_identity_json.empty() ? Json(nullptr) :
      Json::parse(frame.recorder_admission_identity_json);
    output["recorder_admission_received_steady_ns"] = frame.recorder_admission_received_steady_ns;
    output["recorder_admission_snapshot_steady_ns"] = frame.recorder_admission_snapshot_steady_ns;
    output["recorder_admission_net_command_reader_count"] = frame.recorder_admission_net_command_reader_count;
    output["recorder_admission_emergency_stop_reader_count"] = frame.recorder_admission_emergency_stop_reader_count;
    output["recorder_admission_publisher_count"] = frame.recorder_admission_publisher_count;
    output["cold_start"] = frame.cycle <= 10;
    output["mission_complete"] = frame.mission_complete;
    output["noise_active"] = frame.noise_active;
    output["observation_age_s"] = frame.observation_age_s;
    output["decode_s"] = frame.decode_s;
    output["main_actuator_metadata"] = frame.main_actuator_metadata;
    output["main_actuator_metadata_ready"] = frame.actuator_metadata.ready;
    output["main_actuator_metadata_code"] = main_metadata::code_name(frame.actuator_metadata.code);
    output["command_source_actuator_metadata_present"] = p.source_metadata_present;
    output["main_actuator_metadata_decode_s"] = frame.main_metadata_decode_s;
    output["main_actuator_metadata_setter_s"] = p.metadata_setter_s;
    output["fleet_metadata_setter_sum_s"] = frame.main_metadata_setter_s;
    output["main_actuator_metadata_authority"] = {
      {"model_support_granted", false}, {"command_qualification_granted", false}, {"history_granted", false},
      {"independent_gain_supported", false}, {"pointwise_supported", false}, {"finite_supported", false}};
    Json metadata_rows = Json::array();
    if (frame.actuator_metadata.ready) {
      for (std::size_t i = 0; i < frame.actuator_metadata.count; ++i) {
        const auto& m = frame.actuator_metadata.robots[i];
        metadata_rows.push_back({{"robot_id", m.robot_id}, {"fleet_count", m.fleet_count},
          {"plant_model_version", m.model_version}, {"plant_session_generation", m.session_generation},
          {"epoch_ns", m.epoch_ns}, {"sample_steady_ns", m.sample_steady_ns}, {"source_steady_ns", m.source_steady_ns},
          {"session_barrier_steady_ns", m.session_barrier_steady_ns},
          {"memory_phase", m.memory_phase}, {"memory_valid", m.memory_valid}, {"memory_last_force_epoch_ns", m.last_force_epoch_ns},
          {"next_force_epoch_ns", m.next_force_epoch_ns}, {"next_force_dt_ns", m.next_force_dt_ns},
          {"motor_memory_pre_nm", m.motor_memory_pre_nm}, {"reference_pre_valid", m.reference_pre_valid},
          {"reference_pre_phase", m.reference_pre_phase}, {"reference_pre_epoch_ns", m.reference_pre_epoch_ns},
          {"servo_reference_pre", m.servo_reference_pre}, {"last_command_sequence", m.last_command_sequence},
          {"last_command_source_epoch_ns", m.last_command_source_epoch_ns},
          {"last_desired_torque_nm", m.last_desired_torque_nm}, {"last_joint_torque_nm", m.last_joint_torque_nm},
          {"last_raw_request", m.last_raw_request}, {"last_unclipped_raw_request", m.last_unclipped_raw_request},
          {"last_raw_saturated", m.last_raw_saturated}, {"last_wheel_saturated", m.last_wheel_saturated},
          {"motor_time_constant_s", m.motor_time_constant_s}, {"next_iir_beta", m.next_iir_beta},
          {"assembled_mass_kg", m.assembled_mass_kg}, {"assembled_yaw_inertia_kg_m2", m.assembled_yaw_inertia_kg_m2},
          {"wheel_radius_m", m.wheel_radius_m}, {"wheel_separation_m", m.wheel_separation_m},
          {"wheel_effort_limit_nm", m.wheel_effort_limit_nm}});
      }
    }
    output["main_actuator_metadata_rows"] = std::move(metadata_rows);
    output["publish_s"] = frame.publish_s;
    output["callback_s"] = frame.callback_s;
    output["receipt_to_command_s"] = frame.receipt_to_command_s;
    output["native_deadline_missed"] = frame.receipt_to_command_s > kControlDeadlineS;
    output["guidance_s"] = frame.guidance_s + (frame.has_result ? frame.result.timing.guidance_s : 0.0);
    output["receipt_plus_upstream_guidance_s"] = frame.receipt_to_command_s + frame.guidance_s;
    output["full_online_chain_s"] = frame.diagnostic_execution ? output["source_to_fleet_publish_done_s"] :
      Json(frame.receipt_to_command_s + frame.guidance_s);
    output["deadline_missed"] = frame.deadline_missed || (frame.diagnostic_execution && frame.source20ms_missed);
    output["receipt_plus_upstream_deadline_missed"] = frame.receipt_to_command_s + frame.guidance_s > kControlDeadlineS;
    output["full_online_chain_deadline_missed"] = frame.diagnostic_execution ? frame.source20ms_missed :
      frame.receipt_to_command_s + frame.guidance_s > kControlDeadlineS;
    output["command_brake"] = frame.command_brake;
    output["safety_hold"] = frame.command_brake;
    output["original_certification_rejected"] = frame.fault != TransportFault::None || !frame.original_candidate_qualified;
    output["fault_reason"] = fault_name(frame.fault);
    output["expired_motion_rejected"] = frame.expired_motion_rejected;
    output["stale_observation"] = frame.stale_observation;
    output["pair_continuation_history_committed"] = frame.history_committed;
    output["injected_deadline_probe"] = frame.injected_deadline_probe;
    switch (frame.fleet_modes[robot_id_]) {
      case core::MotionMode::CRUISE: output["mode"] = "CRUISE"; break;
      case core::MotionMode::PASS: output["mode"] = "PASS"; break;
      case core::MotionMode::YIELD_BRAKE: output["mode"] = "YIELD_BRAKE"; break;
      case core::MotionMode::YIELD_REV_CRUISE: output["mode"] = "YIELD_REV_CRUISE"; break;
      case core::MotionMode::YIELD_REV_STOP: output["mode"] = "YIELD_REV_STOP"; break;
      case core::MotionMode::YIELD_HOLD: output["mode"] = "YIELD_HOLD"; break;
    }
    if (frame.has_result) {
      output["task_policy_implementation"] = "amr_control_core_cpp17_double";
      output["effective_reference"] = frame.result.effective_references[robot_id_];
      output["effective_nominal_raw"] = frame.result.effective_nominal_raw[robot_id_];
      output["task_fault"] = frame.result.task_fault;
      output["tier"] = robot.tier;
      output["slack"] = robot.maximum_slack;
      output["algebraic_feasible"] = robot.algebraic_feasible;
      output["execution_qualified"] = robot.execution_qualified;
      output["raw"] = robot.raw_control;
      output["net"] = robot.net_control;
      output["input_box_lower"] = robot.input_box.lower;
      output["input_box_upper"] = robot.input_box.upper;
      const auto& drive = config_.drives[robot_id_];
      const core::InputBox physical{{drive.a_min, -drive.alpha_max}, {drive.a_max, drive.alpha_max}};
      output["physical_raw_box_lower"] = physical.lower; output["physical_raw_box_upper"] = physical.upper;
      output["physical_raw_box_contains_raw"] = physical.valid() && physical.contains(robot.raw_control, 2e-10);
      output["original_input_box_contains_raw"] = robot.input_box.contains(robot.raw_control, 2e-10);
      output["original_qualification_reason"] = robot.qualification_reason;
      output["minimum_relaxed_residual"] = robot.minimum_residual;
      output["wall_h"] = std::isfinite(robot.wall_h) ? Json(robot.wall_h) : Json(nullptr);
      output["pair_h"] = std::isfinite(robot.pair_h) ? Json(robot.pair_h) : Json(nullptr);
      output["wall_cycle_budget_m"] = robot.wall_cycle_lower_bound;
      output["wall_start_budget_mps"] = robot.wall_start_budget;
      output["qp_s"] = frame.result.timing.qp_s;
      output["constraints_s"] = frame.result.timing.constraints_s;
      output["geometry_s"] = frame.result.timing.geometry_s;
      output["responsibility_s"] = frame.result.timing.responsibility_s;
      output["qualification_s"] = frame.result.timing.qualification_s;
      output["filter_s"] = frame.result.timing.guidance_s + frame.result.timing.geometry_s +
        frame.result.timing.constraints_s + frame.result.timing.responsibility_s +
        frame.result.timing.qp_s + frame.result.timing.qualification_s;
      output["dmpc_single_car_ocp_s"] = robot.ocp_seconds;
      output["dmpc_fleet_ocp_sum_s"] = frame.result.timing.ocp_s;
      output["dmpc_replan_round_s"] = frame.result.timing.replan_round_s;
      output["dmpc_replanning"] = frame.result.timing.replanned;
      output["dmpc_control_hold_s"] = frame.control_hold_s;
      output["dmpc_planning_period_s"] = 0.1;
      output["dmpc_worker_authoritative_count"] = frame.dmpc_method && !frame.diagnostic_execution ? 1 : 0;
      output["dmpc_timing_scope"] = frame.diagnostic_execution ?
        "real original synchronous NativeDMPC OCP inside the shared fleet callback; original 100ms replan/20ms hold" :
        "current 20ms held apply; actual asynchronous OCP timings are in fleet_native_dmpc_worker.jsonl";
      output["dmpc_planner"] = output.at("robots").at(robot_id_).at("planner");
      output["pair_continuation_history_input_epoch"] = frame.result.history_input_epoch;
      output["pair_continuation_history_pending_epoch"] = frame.result.history_pending_epoch;
    } else {
      output["error"] = frame.error.empty() ? fault_name(frame.fault) : frame.error;
    }
    if (!frame.error.empty()) output["error"] = frame.error;
    return output;
  }

  static Json planner_identity_json(const fleet_planner::Identity& p) {
    return {{"schema_version", p.schema}, {"fleet_count", p.fleet_count}, {"owner_session_generation", p.session_generation},
      {"owner_session_barrier_steady_ns", p.session_barrier_steady_ns}, {"job", p.job}, {"phase_origin_ns", p.phase_origin_ns},
      {"planning_source_ns", p.planning_source_ns}, {"target_activation_ns", p.target_activation_ns}, {"valid_until_ns", p.valid_until_ns},
      {"source_steady_ns", p.source_steady_ns}, {"enqueued_steady_ns", p.enqueued_steady_ns},
      {"worker_begin_steady_ns", p.worker_begin_steady_ns}, {"worker_end_steady_ns", p.worker_end_steady_ns},
      {"result_ready_steady_ns", p.result_ready_steady_ns}, {"deadline_steady_ns", p.deadline_steady_ns},
      {"configuration_version", p.configuration_version}, {"jointly_ready", p.jointly_ready}};
  }
  static Json evidence_json(const core::ExecutionEvidence& e) {
    return {{"robot_id", e.robot_id}, {"source_epoch_ns", e.source_ns}, {"epoch_ns", e.epoch_ns}, {"sequence", e.sequence},
      {"receipt_ns", e.receipt_ns}, {"apply_ns", e.apply_ns}, {"hold_end_ns", e.hold_end_ns}, {"hold_until_ns", e.hold_until_ns},
      {"raw_control", e.raw_control}, {"requested_net", e.net_control}, {"maximum_net_error", e.maximum_net_error},
      {"apply_state", e.apply_state}, {"end_state", e.end_state}, {"state_available", e.state_available},
      {"valid", e.valid}, {"complete", e.complete}, {"brake", e.brake}, {"physical_fault", e.physical_fault}, {"phase", e.status}};
  }
  static Json terminal_snapshot_json(const DiagnosticTerminalSnapshot& s) {
    Json seen = Json::array(); for (std::size_t i = 0; i < s.fleet_count; ++i) seen.push_back(s.terminal_seen[i]);
    return {{"source_epoch_ns", s.source_epoch_ns}, {"sequence", s.sequence}, {"fleet_count", s.fleet_count},
      {"waiting", s.waiting}, {"faulted", s.faulted}, {"terminal_seen", seen}, {"terminal_count", s.terminal_count},
      {"publication_done_steady_ns", s.publication_done_steady_ns}, {"last_terminal_steady_ns", s.last_terminal_steady_ns},
      {"resolved_steady_ns", s.resolved_steady_ns}, {"blocked_source_epoch_ns", s.blocked_source_epoch_ns},
      {"blocked_receipt_steady_ns", s.blocked_receipt_steady_ns}, {"first_blocked_steady_ns", s.first_blocked_steady_ns}};
  }
  static Json dmpc_cycle_json(const FleetDMPCCycleAudit& audit) {
    return {{"source_status", core::dmpc_async_status(audit.source)}, {"activation_status", core::dmpc_async_status(audit.activation)},
      {"held_status", core::dmpc_async_status(audit.held)}, {"prepare_status", core::dmpc_async_status(audit.prepare)},
      {"submit_status", core::dmpc_async_status(audit.submit)}, {"attempted_job", audit.attempted_job},
      {"phase_origin_ns", audit.phase_origin_ns}, {"requested_activation_ns", audit.requested_activation_ns},
      {"actual_enqueue_steady_ns", audit.actual_enqueue_steady_ns}, {"job_submitted", audit.job_submitted},
      {"held_qualified", audit.held_qualified}, {"active_identity", planner_identity_json(audit.active_identity)}};
  }
  void record_worker_outcome(const FleetDMPCOutcomeAudit& audit) {
    const auto head = worker_producer_head_.load(std::memory_order_relaxed);
    const auto tail = worker_consumer_tail_.load(std::memory_order_acquire);
    if (consumer_failed_.load(std::memory_order_acquire) || head - tail >= kWorkerAuditCapacity) {
      ++lost_worker_events_; latch_fault(TransportFault::LogCapacity);
      if (controller_) controller_->reset_history();
      if (enabled_) issue_brake();
      return;
    }
    worker_frames_[head % kWorkerAuditCapacity] = audit;
    worker_producer_head_.store(head + 1, std::memory_order_release);
  }
  static Json worker_json(const FleetDMPCOutcomeAudit& audit) {
    const auto& outcome = audit.outcome; const auto& request = outcome.requested_identity;
    Json output = {{"kind", "authoritative_fleet_worker_outcome"}, {"worker_count", 1},
      {"session_generation", request.session.generation}, {"session_barrier_steady_ns", request.session.barrier_steady_ns},
      {"configuration_version", request.session.configuration_version}, {"job", request.job},
      {"phase_origin_ns", audit.phase_origin_ns}, {"planning_source_ns", request.planning_source_ns},
      {"target_activation_ns", request.target_activation_ns}, {"valid_until_ns", request.valid_until_ns},
      {"source_steady_ns", audit.source_steady_ns}, {"enqueued_steady_ns", audit.enqueued_steady_ns},
      {"worker_entry_steady_ns", outcome.worker_entry_steady_ns}, {"result_ready_steady_ns", outcome.result_ready_steady_ns},
      {"result_status", core::dmpc_async_status(outcome.result.status)}, {"owner_acceptance", core::dmpc_async_status(audit.owner_acceptance)},
      {"lifecycle_undelivered", audit.lifecycle_undelivered}, {"failure", std::string(outcome.failure.data())},
      {"motion_pass", false}};
    if (outcome.result.plan) {
      const auto& plan = *outcome.result.plan;
      output["worker_begin_steady_ns"] = plan.worker_begin_steady_ns(); output["worker_end_steady_ns"] = plan.worker_end_steady_ns();
      output["deadline_steady_ns"] = plan.deadline_steady_ns(); output["planning_deadline_missed"] = plan.planning_deadline_missed();
      output["dmpc_replan_round_s"] = plan.replan_round_seconds();
      Json cars = Json::array();
      for (std::size_t i = 0; i < plan.target().count; ++i) {
        const auto& d = plan.diagnostic(i);
        cars.push_back({{"robot_id", i}, {"tier", plan.tier(i)}, {"ocp_s", d.ocp_seconds}, {"accepted", d.accepted},
          {"status", d.status}, {"attempted_residuals", d.attempted}, {"applied_residuals", d.applied}, {"tolerances", d.tolerances},
          {"original_neighbor_count", plan.original_problem(i).neighbors}, {"original_parameter_count", plan.original_problem(i).count}});
      }
      output["robots"] = std::move(cars);
    }
    return output;
  }

  void diagnostics_loop() noexcept {
    std::array<std::ofstream, core::kMaxRobots> controls, executions;
    std::ofstream workers;
    try {
      if (!output_dir_.empty()) {
        std::filesystem::create_directories(output_dir_);
        for (std::size_t i = 0; i < fleet_count_; ++i) {
          const auto prefix = std::filesystem::path(output_dir_) / ("amr_" + std::to_string(i));
          const auto control_path = prefix.string() + "_native_control.jsonl";
          const auto execution_path = prefix.string() + "_native_execution.jsonl";
          if (std::filesystem::exists(control_path) || std::filesystem::exists(execution_path))
            throw std::runtime_error("Native per-car fleet log already exists");
          controls[i].open(control_path); executions[i].open(execution_path);
          if (!controls[i] || !executions[i]) throw std::runtime_error("Cannot open native per-car fleet logs");
        }
        const auto path = std::filesystem::path(output_dir_) / "fleet_native_dmpc_worker.jsonl";
        if (std::filesystem::exists(path)) throw std::runtime_error("Fleet worker log already exists");
        workers.open(path); if (!workers) throw std::runtime_error("Cannot open authoritative worker log");
      }
      for (;;) {
        const auto tail = consumer_tail_.load(std::memory_order_relaxed), head = producer_head_.load(std::memory_order_acquire);
        const auto etail = execution_consumer_tail_.load(std::memory_order_relaxed), ehead = execution_producer_head_.load(std::memory_order_acquire);
        const auto wtail = worker_consumer_tail_.load(std::memory_order_relaxed), whead = worker_producer_head_.load(std::memory_order_acquire);
        if (tail == head && etail == ehead && wtail == whead) {
          if (consumer_stop_.load(std::memory_order_acquire)) break;
          std::this_thread::sleep_for(std::chrono::milliseconds(1)); continue;
        }
        if (tail != head) {
          auto& frame = frames_[tail % kAuditCapacity];
          for (std::size_t i = 0; i < fleet_count_; ++i) {
            const auto encoded = frame_json(frame, i).dump();
            if (controls[i]) {
              controls[i] << encoded << '\n';
              // A runner must observe a failed cycle while the node is alive.
              if (!frame.has_result || !frame.error.empty() || !frame.original_candidate_qualified ||
                  std::any_of(frame.result.robots.begin(), frame.result.robots.begin() + frame.result.count,
                    [](const auto& robot) { return robot.tier == 2; })) controls[i].flush();
            }
            std_msgs::msg::String message; message.data = encoded;
            if (rclcpp::ok(get_node_base_interface()->get_context())) metric_pubs_[i]->publish(message);
            ++published_metrics_by_robot_[i];
          }
          frame.dmpc.previous_active.reset(); frame.dmpc.retired_ready.reset();
          ++published_metrics_; consumer_tail_.store(tail + 1, std::memory_order_release);
        }
        if (etail != ehead) {
          const auto& frame = execution_frames_[etail % kExecutionAuditCapacity];
          const auto* event_name = frame.event == ExecutionEvent::FleetHold ? "actual_complete_fleet_hold" :
            frame.event == ExecutionEvent::PhysicalFault ? "physical_execution_fault" :
            frame.event == ExecutionEvent::DiagnosticModelAssumption ? "diagnostic_model_assumed_continuation" :
            frame.event == ExecutionEvent::DiagnosticRetirement ? "diagnostic_candidate_retirement" : "rejected_execution_evidence";
          Json axes = Json::array(); for (const auto& entry : frame.history_entries) axes.push_back({{"pair", {entry.first, entry.second}}, {"axis", entry.axis}});
          bool complete_hold = frame.fleet_evidence_count == fleet_count_;
          Json seen = Json::array();
          for (std::size_t i = 0; i < fleet_count_; ++i) {
            seen.push_back(frame.fleet_seen[i]); complete_hold = complete_hold && frame.fleet_seen[i] && frame.fleet_evidence[i].complete;
          }
          auto reported = evidence_json(frame.reported_evidence);
          reported["source_steady_ns"] = frame.reported_source_steady_ns;
          reported["publish_steady_ns"] = frame.reported_publish_steady_ns;
          reported["apply_steady_ns"] = frame.reported_apply_steady_ns;
          reported["hold_end_steady_ns"] = frame.reported_hold_end_steady_ns;
          reported["measured_net_mean"] = frame.reported_measured_net_mean;
          reported["original_qualified"] = frame.original_report_qualified;
          reported["measurement_gap"] = frame.reported_measurement_gap; reported["watchdog"] = frame.reported_watchdog;
          reported["diagnostic_same_epoch_apply"] = frame.diagnostic_same_epoch_apply;
          reported["diagnostic_original20ms_gate_passed"] = frame.diagnostic_original20ms_gate_passed;
          reported["diagnostic_source20ms_missed"] = frame.diagnostic_source20ms_missed;
          reported["diagnostic_gate_wall_wait_s"] = frame.diagnostic_gate_wall_wait_s;
          reported["diagnostic_gate_code"] = frame.diagnostic_gate_code;
          for (std::size_t i = 0; i < fleet_count_; ++i) {
            const auto& e = frame.fleet_evidence[i];
            Json record{{"robot_id", i}, {"fleet_owner", true}, {"fleet_count", fleet_count_}, {"stamp_ns", frame.stamp_ns},
              {"session_generation", frame.session_generation}, {"session_barrier_steady_ns", frame.session_barrier_steady_ns},
              {"source_epoch_ns", frame.source_epoch_ns}, {"history_event", event_name}, {"history_committed", frame.committed},
              {"sequence", frame.sequence}, {"reported_robot_id", frame.reported_robot_id}, {"report_phase", frame.phase},
              {"apply_ns", frame.fleet_evidence_count ? e.apply_ns : frame.apply_ns},
              {"hold_end_ns", frame.fleet_evidence_count ? e.hold_end_ns : frame.hold_end_ns},
              {"fleet_evidence_count", frame.fleet_evidence_count}, {"measurement_available", frame.measurement_available},
              {"physical_fault", frame.physical_fault}, {"pair_history_committed", frame.pair_history_committed},
              {"history_target_epoch_ns", frame.history_target_epoch_ns},
              {"history_configuration_version", frame.history_configuration_version},
              {"history_axes", axes}, {"history_failure_reason", std::string(frame.reason.data(), frame.reason_size)},
              {"planner_command", frame.planner_command}, {"planner_identity", planner_identity_json(frame.planner)},
              {"planner_gate_checked", frame.planner_gate_checked}, {"planner_gate_accepted", frame.planner_gate_accepted},
              {"diagnostic_execution", frame.diagnostic_execution}, {"diagnostic_model_assumed", frame.diagnostic_model_assumed},
              {"diagnostic_history_complete", frame.diagnostic_history_complete}, {"diagnostic_pending_resolved", frame.diagnostic_pending_resolved},
              {"diagnostic_continuation_s", frame.diagnostic_continuation_s}, {"original_actual_commit_s", frame.original_actual_commit_s}};
            record["actual_fleet_hold_complete"] = complete_hold; record["actual_fleet_hold_seen"] = seen;
            record["diagnostic_terminal_barrier"] = terminal_snapshot_json(frame.diagnostic_terminal);
            record["actual_hold"] = frame.fleet_evidence_count ? evidence_json(e) : Json(nullptr);
            record["reported_evidence"] = reported;
            record["original_candidate_available"] = frame.original_candidate_available;
            record["original_fleet_qualified"] = frame.original_fleet_qualified;
            record["original_robot_qualified"] = frame.original_robot_qualified[i];
            record["original_qualification_reason"] = std::string(frame.original_qualification_reasons[i].data(),
              frame.original_qualification_reason_sizes[i]);
            record["original_actual_commit_attempted"] = frame.original_actual_commit_attempted;
            record["original_actual_commit_result"] = frame.committed;
            record["original_actual_commit_failure"] = std::string(frame.original_actual_failure.data(), frame.original_actual_failure_size);
            const auto& original_box = frame.diagnostic_original_input_boxes[i]; const auto& physical_box = frame.diagnostic_physical_raw_boxes[i];
            record["diagnostic_continuation"] = {
              {"model_assumed", frame.diagnostic_model_assumed}, {"retired", frame.diagnostic_retired},
              {"actual_execution_committed", frame.diagnostic_actual_execution_committed},
              {"source_epoch_ns", frame.diagnostic_assumption_source_ns}, {"target_epoch_ns", frame.diagnostic_assumption_target_ns},
              {"sequence", frame.diagnostic_assumption_sequence}, {"count", frame.diagnostic_assumption_count},
              {"history_entries", frame.diagnostic_history_entry_count}, {"expected_history_entries", frame.diagnostic_expected_history_entry_count},
              {"issued_raw", frame.diagnostic_assumption_count ? Json(frame.diagnostic_issued_raw[i]) : Json(nullptr)},
              {"model_net", frame.diagnostic_assumption_count ? Json(frame.diagnostic_model_net[i]) : Json(nullptr)},
              {"original_input_box_lower", frame.diagnostic_assumption_count ? Json(original_box.lower) : Json(nullptr)},
              {"original_input_box_upper", frame.diagnostic_assumption_count ? Json(original_box.upper) : Json(nullptr)},
              {"physical_raw_box_lower", frame.diagnostic_assumption_count ? Json(physical_box.lower) : Json(nullptr)},
              {"physical_raw_box_upper", frame.diagnostic_assumption_count ? Json(physical_box.upper) : Json(nullptr)},
              {"original_input_box_contains_raw", frame.diagnostic_original_box_contains_raw[i]},
              {"physical_raw_box_contains_raw", frame.diagnostic_physical_box_contains_raw[i]},
              {"assumption_reason", std::string(frame.diagnostic_assumption_reason.data(), frame.diagnostic_assumption_reason_size)},
              {"retirement_reason", std::string(frame.diagnostic_retirement_reason.data(), frame.diagnostic_retirement_reason_size)}};
            const auto encoded = record.dump();
            if (executions[i]) executions[i] << encoded << '\n';
            if (i == 0) { std_msgs::msg::String message; message.data = encoded;
              if (rclcpp::ok(get_node_base_interface()->get_context())) event_pub_->publish(message); }
          }
          ++published_execution_events_; execution_consumer_tail_.store(etail + 1, std::memory_order_release);
        }
        if (wtail != whead) {
          auto& frame = worker_frames_[wtail % kWorkerAuditCapacity];
          const auto encoded = worker_json(frame).dump(); if (workers) workers << encoded << '\n';
          std_msgs::msg::String message; message.data = encoded;
          if (rclcpp::ok(get_node_base_interface()->get_context())) event_pub_->publish(message);
          frame.outcome.result.plan.reset(); ++published_worker_events_;
          worker_consumer_tail_.store(wtail + 1, std::memory_order_release);
        }
        for (std::size_t i = 0; i < fleet_count_; ++i)
          if ((controls[i].is_open() && controls[i].bad()) || (executions[i].is_open() && executions[i].bad()))
            throw std::runtime_error("Native per-car audit write failed");
        if (workers.is_open() && workers.bad()) throw std::runtime_error("Authoritative worker audit write failed");
      }
      for (std::size_t i = 0; i < fleet_count_; ++i) { if (controls[i]) controls[i].flush(); if (executions[i]) executions[i].flush(); }
      if (workers) workers.flush();
    } catch (const std::exception& error) {
      diagnostics_error_ = error.what(); consumer_failed_.store(true, std::memory_order_release);
    }
  }

  void write_status() noexcept {
    try {
      if (output_dir_.empty()) return;
      for (std::size_t i = 0; i < fleet_count_; ++i) {
        const auto path = std::filesystem::path(output_dir_) / ("amr_" + std::to_string(i) + "_controller_status.json");
        std::ofstream stream(path);
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        stream << Json{{"backend", "amr_control_core_cpp17_double"}, {"robot_id", i}, {"fleet_owner", true}, {"fleet_count", fleet_count_},
          {"controller_count", 1}, {"worker_count", dmpc_link_ ? 1 : 0}, {"cycles", cycles_}, {"model_canonical_json", config_.canonical_config},
          {"configuration_version", config_.configuration_version}, {"session_generation", session_generation_}, {"session_barrier_steady_ns", session_barrier_steady_ns_},
          {"require_recorder", require_recorder_}, {"main_actuator_metadata", main_actuator_metadata_},
          {"diagnostic_execution", diagnostic_execution_}, {"diagnostic_result_eligible_for_safety_acceptance", !diagnostic_execution_},
          {"main_actuator_metadata_model_support_granted", false}, {"exact_F1_plant_authority", false},
          {"recorder_contract_identity", recorder_contract_.identity()}, {"recorder_readiness_losses", recorder_readiness_losses_},
          {"diagnostic_recorder_freshness_bypasses", diagnostic_recorder_freshness_bypasses_},
          {"diagnostic_recorder_freshness_bypass_checks", diagnostic_recorder_freshness_bypass_checks_},
          {"diagnostic_recorder_freshness_bypass_partial_brakes", diagnostic_recorder_freshness_bypass_partial_brakes_},
          {"diagnostic_recorder_freshness_bypass_rejected_without_motion", diagnostic_recorder_freshness_bypass_rejected_without_motion_},
          {"pre_admission_brakes", pre_admission_brakes_}, {"last_recorder_identity", last_recorder_identity_json_.empty() ? Json(nullptr) : Json::parse(last_recorder_identity_json_)},
          {"replaced_pending_observations", replaced_pending_}, {"unpublished_metrics", producer_head_.load() - consumer_tail_.load()},
          {"published_metrics", published_metrics_by_robot_[i]}, {"published_fleet_compute_rounds", published_metrics_}, {"missing_control_frames", lost_frames_},
          {"unpublished_execution_events", execution_producer_head_.load() - execution_consumer_tail_.load()},
          {"published_execution_events", published_execution_events_}, {"missing_execution_events", lost_execution_events_},
          {"max_control_ring_occupancy", max_control_ring_occupancy_},
          {"max_execution_ring_occupancy", max_execution_ring_occupancy_},
          {"audit_backpressure_waits", audit_backpressure_.waits},
          {"total_audit_backpressure_wait_s", audit_backpressure_.total_wait_s},
          {"max_audit_backpressure_wait_s", audit_backpressure_.max_wait_s},
          {"unpublished_worker_events", worker_producer_head_.load() - worker_consumer_tail_.load()},
          {"published_worker_events", published_worker_events_}, {"missing_worker_events", lost_worker_events_},
          {"diagnostics_error", diagnostics_error_}, {"deactivated_before_shutdown", !enabled_}, {"latched_fault", fault_name(latched_fault_)}}.dump(2) << '\n';
        stream.close();
      }
    } catch (const std::exception& error) {
      RCLCPP_ERROR(get_logger(), "Controller status write failed: %s", error.what());
    } catch (...) {
      RCLCPP_ERROR(get_logger(), "Controller status write failed with an unknown exception");
    }
  }

  static constexpr std::size_t kWorkerAuditCapacity = 64;
  void complete_epoch(std::int64_t epoch) {
    std_msgs::msg::Int64 complete; complete.data = epoch; epoch_complete_pub_->publish(complete);
  }
  bool audit_slot(std::uint64_t head, const std::atomic<std::uint64_t>& tail,
                  std::uint64_t capacity, std::uint64_t& peak) {
    return audit_slot_available(head, tail, capacity, diagnostic_execution_, consumer_failed_, consumer_stop_,
      [this] { return !stop_requested.load(std::memory_order_relaxed) &&
        rclcpp::ok(get_node_base_interface()->get_context()); }, audit_backpressure_, peak,
      [] { return Clock::now(); }, [] { std::this_thread::sleep_for(kDiagnosticAuditWaitStep); },
      kDiagnosticAuditWaitLimit);
  }
  AuditBackpressureStatistics audit_backpressure_{};
  std::uint64_t max_control_ring_occupancy_ = 0, max_execution_ring_occupancy_ = 0;
  core::ControllerConfig config_{};
  std::unique_ptr<core::Controller> controller_;
  std::unique_ptr<FleetDMPCLink> dmpc_link_;
  core::FleetInput input_{};
  std::array<main_metadata::PlantView, main_metadata::kMaxRobots> metadata_views_{};
  main_metadata::DecodePolicy metadata_policy_{};
  std::unique_ptr<ExecutionJoin> execution_join_;
  FleetPlannerCommandLedger command_ledger_;
  std::unique_ptr<AuditFrame[]> frames_;
  std::array<ExecutionAuditFrame, kExecutionAuditCapacity> execution_frames_{};
  std::array<FleetDMPCOutcomeAudit, kWorkerAuditCapacity> worker_frames_{};
  std::thread diagnostics_;
  std::atomic<std::uint64_t> producer_head_{0}, consumer_tail_{0}, execution_producer_head_{0}, execution_consumer_tail_{0};
  std::atomic<std::uint64_t> worker_producer_head_{0}, worker_consumer_tail_{0};
  std::atomic<bool> consumer_stop_{false}, consumer_failed_{false};
  std::string config_path_, output_dir_, diagnostics_error_, last_recorder_identity_json_;
  std::string clock_mode_ = "source_deadline";
  RecorderContract recorder_contract_; RecorderAdmission recorder_admission_; FleetReaderCounts admission_readers_;
  std::size_t fleet_count_ = 0;
  bool autostart_ = true, enabled_ = false, ready_announced_ = false, probe_done_ = false;
  bool require_recorder_ = true, recorder_readiness_lost_ = false, main_actuator_metadata_ = false, diagnostic_execution_ = false;
  std::uint64_t cycles_ = 0, replaced_pending_ = 0, lost_frames_ = 0, published_metrics_ = 0;
  std::uint64_t lost_execution_events_ = 0, published_execution_events_ = 0, lost_worker_events_ = 0, published_worker_events_ = 0;
  std::array<std::uint64_t, core::kMaxRobots> published_metrics_by_robot_{};
  std::uint64_t recorder_readiness_losses_ = 0, pre_admission_brakes_ = 0;
  std::uint64_t diagnostic_recorder_freshness_bypasses_ = 0;
  std::uint64_t diagnostic_recorder_freshness_bypass_checks_ = 0;
  std::uint64_t diagnostic_recorder_freshness_bypass_partial_brakes_ = 0;
  std::uint64_t diagnostic_recorder_freshness_bypass_rejected_without_motion_ = 0;
  TransportFault latched_fault_ = TransportFault::None;
  double stop_tolerance_ = 0.001, probe_work_s_ = 0.0, probe_speed_ = std::numeric_limits<double>::infinity();
  std::array<FleetTruth, core::kMaxRobots> truth_{};
  std::int64_t last_source_ns_ = -1, received_sim_ns_ = -1, last_clock_ns_ = -1;
  std::uint64_t session_generation_ = 0; std::int64_t session_barrier_steady_ns_ = -1;
  std::int64_t diagnostic_continuation_target_ns_ = -1;
  DiagnosticTerminalBarrier diagnostic_terminal_barrier_{};
  double diagnostic_continuation_s_ = 0.0, original_actual_commit_s_ = 0.0;
  Clock::time_point last_diagnostic_publication_wall_{Clock::now()};
  Clock::time_point received_wall_{Clock::now()}, last_observation_wall_{Clock::now()};
  Observation::ConstSharedPtr pending_;
  std::array<Command, core::kMaxRobots> commands_{}, brake_commands_{};
  std::array<rclcpp_lifecycle::LifecyclePublisher<Command>::SharedPtr, core::kMaxRobots> command_pubs_{};
  std::array<rclcpp::Publisher<Command>::SharedPtr, core::kMaxRobots> emergency_pubs_{};
  std::array<rclcpp::Publisher<std_msgs::msg::String>::SharedPtr, core::kMaxRobots> metric_pubs_{};
  std::array<rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr, core::kMaxRobots> ready_pubs_{};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr event_pub_;
  rclcpp::Publisher<std_msgs::msg::Int64>::SharedPtr epoch_complete_pub_;
  rclcpp::Subscription<Observation>::SharedPtr observation_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr recorder_sub_;
  std::array<rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr, core::kMaxRobots> truth_subs_{};
  std::array<rclcpp::Subscription<Report>::SharedPtr, core::kMaxRobots> report_subs_{};
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_service_;
  rclcpp::TimerBase::SharedPtr pending_timer_, ready_timer_, watchdog_timer_;
  core::CommittedHistory history_snapshot_{};
};

}  // namespace distributed_controller

int main(int argc, char** argv) {
  rclcpp::init(argc, argv, rclcpp::InitOptions{}, rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT, distributed_controller::stop_signal);
  std::signal(SIGTERM, distributed_controller::stop_signal);
  int status = 0;
  auto node = std::make_shared<distributed_controller::NativeFleetSafetyNode>();
  try {
    if (node->autostart()) {
      node->trigger_transition(lifecycle_msgs::msg::Transition::TRANSITION_CONFIGURE);
      if (node->get_current_state().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
        throw std::runtime_error("Native safety filter configuration failed");
      }
      node->trigger_transition(lifecycle_msgs::msg::Transition::TRANSITION_ACTIVATE);
      if (node->get_current_state().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
        throw std::runtime_error("Native safety filter activation failed");
      }
    }
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node->get_node_base_interface());
    while (rclcpp::ok() && !distributed_controller::stop_requested.load(std::memory_order_relaxed)) {
      executor.spin_once(std::chrono::milliseconds(10));
    }
    node->shutdown_safely();
    executor.remove_node(node->get_node_base_interface());
  } catch (const std::exception& error) {
    RCLCPP_ERROR(node->get_logger(), "Native controller failed: %s", error.what());
    node->shutdown_safely();
    status = 1;
  }
  node.reset();
  if (rclcpp::ok()) rclcpp::shutdown();
  return status;
}
