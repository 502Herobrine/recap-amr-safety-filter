#include "amr_control_core/controller.hpp"
#include "distributed_controller/native_recorder.hpp"
#include "distributed_controller/native_transport.hpp"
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
  bool main_actuator_metadata = false, command_source_actuator_metadata_present = false;
  bool has_result = false, mission_complete = false, noise_active = false;
  bool deadline_missed = false, command_brake = true, history_committed = false;
  bool stale_observation = false, expired_motion_rejected = false;
  bool injected_deadline_probe = false;
  bool require_recorder = true, recorder_binding_valid = false, recorder_readiness_lost = false;
  bool recorder_admission_binding_valid = false;
  core::MotionMode mode = core::MotionMode::CRUISE;
  TransportFault fault = TransportFault::None;
  double control_hold_s = 0.02;
  std::string error, method_name, recorder_identity_json, recorder_admission_identity_json;
};

enum class ExecutionEvent : std::uint8_t { FleetHold, RejectedEvidence, PhysicalFault };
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
};

class NativeSafetyNode final : public rclcpp_lifecycle::LifecycleNode {
public:
  explicit NativeSafetyNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
  : LifecycleNode("safety_filter", options), frames_(new AuditFrame[kAuditCapacity]) {
    declare_parameter("config", "", descriptor("Installed fixed experiment JSON", true));
    declare_parameter("robot_id", 0, descriptor("Index in the shared fleet observation", true));
    declare_parameter("output_dir", "", descriptor("New physical run directory", true));
    declare_parameter("require_recorder", true, descriptor("Require a matched recorder for this configuration before motion", true));
    declare_parameter("main_actuator_metadata", false, descriptor("Optional MAIN actuator PRE/provenance diagnostics; no control authority", true));
    declare_parameter("autostart", true, descriptor("Configure and activate at startup", true));
    config_path_ = get_parameter("config").as_string();
    output_dir_ = get_parameter("output_dir").as_string();
    if (!output_dir_.empty()) {
      output_dir_ = std::filesystem::weakly_canonical(std::filesystem::absolute(output_dir_)).string();
    }
    require_recorder_ = get_parameter("require_recorder").as_bool();
    main_actuator_metadata_ = get_parameter("main_actuator_metadata").as_bool();
    const auto id = get_parameter("robot_id").as_int();
    if (id < 0 || id >= static_cast<std::int64_t>(core::kMaxRobots)) {
      throw std::invalid_argument("robot_id is outside the native workspace");
    }
    robot_id_ = static_cast<std::size_t>(id);
    autostart_ = get_parameter("autostart").as_bool();
    frame_id_ = "amr_" + std::to_string(robot_id_) + "/base_link";
    command_.header.frame_id = frame_id_;

    brake_command_.header.frame_id = frame_id_;
    brake_command_.brake = true;
    brake_command_.qualified = false;
    brake_command_.history_epoch = -1;
    auto command_qos = rclcpp::QoS(1).reliable().lifespan(rclcpp::Duration::from_seconds(0.1));
    command_pub_ = create_publisher<Command>("net_command", command_qos);
    // rclcpp::create_publisher returns an ordinary Publisher. This emergency
    // channel remains live during inactive/error/shutdown lifecycle states.
    emergency_pub_ = rclcpp::create_publisher<Command>(*this, "emergency_stop", rclcpp::QoS(128).reliable());
    metric_pub_ = rclcpp::create_publisher<std_msgs::msg::String>(
      *this, "controller_metrics", rclcpp::QoS(1000).reliable().transient_local());
    ready_pub_ = rclcpp::create_publisher<std_msgs::msg::Bool>(
      *this, "ready", rclcpp::QoS(128).reliable().transient_local());
    event_pub_ = rclcpp::create_publisher<std_msgs::msg::String>(
      *this, "/fleet/events", rclcpp::QoS(100).reliable());
    recorder_sub_ = create_subscription<std_msgs::msg::String>(
      kRecordingReadinessTopic, rclcpp::QoS(1).reliable().transient_local(),
      [this](std_msgs::msg::String::ConstSharedPtr message) {
        if (!require_recorder_ || !controller_) return;
        if (recorder_contract_.observe(message->data, steady_ns(Clock::now()))) {
          last_recorder_identity_json_ = recorder_contract_.declaration();
        }
      });
    observation_sub_ = create_subscription<Observation>(
      "/fleet/observation", rclcpp::QoS(1).reliable(),
      [this](Observation::ConstSharedPtr msg) { receive(std::move(msg)); });
    truth_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "ground_truth", rclcpp::SensorDataQoS(),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
        if (!enabled_ || msg->header.frame_id != "world") return;
        truth_stamp_ = stamp_ns(msg->header.stamp);
        true_speed_ = msg->twist.twist.linear.x;
        true_yaw_rate_ = msg->twist.twist.angular.z;
      });
    reset_service_ = create_service<std_srvs::srv::Trigger>(
      "~/reset_fault", [this](const std_srvs::srv::Trigger::Request::SharedPtr,
                            std_srvs::srv::Trigger::Response::SharedPtr response) { reset_fault(*response); });
    pending_timer_ = create_wall_timer(std::chrono::milliseconds(1), [this] { process_pending(); });
    ready_timer_ = create_wall_timer(std::chrono::milliseconds(10), [this] { announce_ready(); });
    watchdog_timer_ = create_wall_timer(std::chrono::milliseconds(10), [this] { watchdog(); });
    last_recorder_identity_json_.reserve(kRecorderDeclarationCapacity);
    for (std::size_t i = 0; i < kAuditCapacity; ++i) preallocate_frame(frames_[i]);
    diagnostics_ = std::thread([this] { diagnostics_loop(); });
  }

  ~NativeSafetyNode() override {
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
      config_ = core::load_config(config_path_);
      if (robot_id_ >= config_.count) throw std::invalid_argument("Local robot absent from configuration");
      if (require_recorder_) {
        recorder_contract_.configure(config_.configuration_version, output_dir_, config_.count,
                                     config_.max_observation_age_s);
      }
      std::ifstream input(config_path_);
      const Json source = Json::parse(input);
      stop_tolerance_ = source.at("runtime").value("stop_tolerance", 0.001);
      const auto runtime = source.at("runtime");
      metadata_policy_.enabled = main_actuator_metadata_;
      metadata_policy_.fleet_count = config_.count;
      metadata_policy_.synchronous_common_source = runtime.value("execution_protocol", "asynchronous") == "synchronous";
      const auto probe = runtime.value("deadline_probe", Json::object());
      probe_work_s_ = probe.value("work_s", 0.0);
      probe_speed_ = probe.value("speed_trigger", std::numeric_limits<double>::infinity());
      if (!std::isfinite(stop_tolerance_) || stop_tolerance_ < 0 || stop_tolerance_ > 0.001 ||
          !std::isfinite(probe_work_s_) || probe_work_s_ < 0) {
        throw std::invalid_argument("Invalid native stop resolution or deadline probe");
      }
      controller_ = std::make_unique<core::Controller>(config_);
      execution_join_ = std::make_unique<ExecutionJoin>(config_.count);
      for (std::size_t i = 0; i < config_.count; ++i) {
        report_subs_[i] = create_subscription<Report>(
          "/amr_" + std::to_string(i) + "/execution_report", rclcpp::QoS(128).reliable(),
          [this](Report::ConstSharedPtr report) { receive_report(*report); });
      }
      input_.count = config_.count;
      input_.native_task_guidance = true;
      input_.terminal_recovery = true;
      input_.deterministic_f1_plant_offline = false;
      latched_fault_ = TransportFault::None;
      last_source_ns_ = -1;
      last_observation_wall_ = Clock::now();
      return CallbackReturn::SUCCESS;
    } catch (const std::exception& error) {
      RCLCPP_ERROR(get_logger(), "Native configuration failed: %s", error.what());
      controller_.reset();
      return CallbackReturn::FAILURE;
    }
  }

  CallbackReturn on_activate(const rclcpp_lifecycle::State&) override {
    if (!controller_) return CallbackReturn::FAILURE;
    command_pub_->on_activate();
    reset_execution_session();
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
    command_pub_->on_deactivate();
    reset_execution_session();
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_cleanup(const rclcpp_lifecycle::State&) override {
    shutdown_safely();
    for (auto& subscription : report_subs_) subscription.reset();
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
  void reset_execution_session() noexcept {
    if (controller_) controller_->reset_session();
    if (execution_join_) execution_join_->reset();
    pending_.reset();
    session_barrier_steady_ns_ = steady_ns(Clock::now());
    ++session_generation_;
    truth_stamp_ = last_source_ns_ = received_sim_ns_ = last_clock_ns_ = -1;
    true_speed_ = true_yaw_rate_ = std::numeric_limits<double>::quiet_NaN();
    received_wall_ = last_observation_wall_ = Clock::now();
    ready_announced_ = false;
    recorder_contract_.reset();
    recorder_admission_.reset();
    recorder_readiness_lost_ = false;
    probe_done_ = false;
    input_.mission_complete = false;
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
    std_msgs::msg::Bool message;
    message.data = state;
    ready_pub_->publish(message);
  }

  bool recording_dependencies_ready() const {
    const std::size_t required_readers = require_recorder_ ? 2 : 1;
    if (command_pub_->get_subscription_count() < required_readers ||
        emergency_pub_->get_subscription_count() < required_readers) return false;
    return !require_recorder_ || (recorder_sub_->get_publisher_count() == 1 &&
      recorder_contract_.binding_valid(steady_ns(Clock::now()), session_barrier_steady_ns_) &&
      (!ready_announced_ || (recorder_admission_.valid() &&
                            recorder_contract_.recorder_id() == recorder_admission_.recorder_id())));
  }

  void capture_recorder_snapshot(AuditFrame& frame) {
    frame.require_recorder = require_recorder_;
    frame.net_command_reader_count = command_pub_->get_subscription_count();
    frame.emergency_stop_reader_count = emergency_pub_->get_subscription_count();
    frame.recorder_publisher_count = recorder_sub_->get_publisher_count();
    frame.recorder_snapshot_steady_ns = steady_ns(Clock::now());
    frame.recorder_binding_valid = frame.recorder_publisher_count == 1 &&
      recorder_contract_.binding_valid(frame.recorder_snapshot_steady_ns, session_barrier_steady_ns_) &&
      (!ready_announced_ || (recorder_admission_.valid() &&
                            recorder_contract_.recorder_id() == recorder_admission_.recorder_id()));
    frame.recorder_received_steady_ns = recorder_contract_.received_steady_ns();
    frame.recorder_identity_json = recorder_contract_.declaration();
    frame.recorder_readiness_lost = recorder_readiness_lost_;
    frame.recorder_admission_binding_valid = recorder_admission_.valid();
    frame.recorder_admission_identity_json = recorder_admission_.declaration();
    frame.recorder_admission_received_steady_ns = recorder_admission_.received_steady_ns();
    frame.recorder_admission_snapshot_steady_ns = recorder_admission_.snapshot_steady_ns();
    frame.recorder_admission_net_command_reader_count = recorder_admission_.net_readers();
    frame.recorder_admission_emergency_stop_reader_count = recorder_admission_.emergency_readers();
    frame.recorder_admission_publisher_count = recorder_admission_.recorder_publishers();
  }

  void revoke_recording_readiness(bool brake = true) {
    if (!ready_announced_ || recorder_readiness_lost_) return;
    publish_ready(false);
    ready_announced_ = false;
    recorder_readiness_lost_ = true;
    ++recorder_readiness_losses_;
    if (latched_fault_ == TransportFault::None) latched_fault_ = TransportFault::LogCapacity;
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
        get_clock()->now().nanoseconds() > 0) {
      if (require_recorder_) {
        const auto net_readers = command_pub_->get_subscription_count();
        const auto emergency_readers = emergency_pub_->get_subscription_count();
        const auto recorder_publishers = recorder_sub_->get_publisher_count();
        const auto snapshot_steady_ns = steady_ns(Clock::now());
        if (!recorder_admission_.capture(recorder_contract_, net_readers, emergency_readers,
                                         recorder_publishers, snapshot_steady_ns, session_barrier_steady_ns_)) return;
      }
      publish_ready(true);
      ready_announced_ = true;
    }
  }

  std::int64_t issue_brake() {
    const auto now = get_clock()->now().nanoseconds();
    brake_command_.header.stamp = rclcpp::Time(now);
    brake_command_.source_epoch_ns = last_source_ns_ >= 0 ? last_source_ns_ : now;
    brake_command_.sequence = last_source_ns_ >= 0 ? source_sequence(last_source_ns_) : source_sequence(now);
    brake_command_.receipt_ns = now;
    brake_command_.receipt_steady_ns = steady_ns(Clock::now());
    brake_command_.publish_ns = now;
    brake_command_.publish_steady_ns = brake_command_.receipt_steady_ns;
    brake_command_.not_before_ns = now;
    brake_command_.not_after_ns = now + std::llround(config_.max_observation_age_s * 1e9);
    brake_command_.hold_until_ns = now + kControlPeriodNs;
    emergency_pub_->publish(brake_command_);
    return now;
  }

  void receive(Observation::ConstSharedPtr message) {
    if (!enabled_) return;
    const auto receipt_wall = Clock::now();
    const auto receipt_sim_ns = get_clock()->now().nanoseconds();
    if (require_recorder_ && (!ready_announced_ || !recording_dependencies_ready())) {
      if (ready_announced_) {
        revoke_recording_readiness();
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
    if (require_recorder_ && (!ready_announced_ || !recording_dependencies_ready())) {
      revoke_recording_readiness();
      pending_.reset();
      return;
    }
    const auto source_ns = stamp_ns(pending_->header.stamp);
    // /clock may trail the observation by one DDS delivery. The original age
    // and twenty millisecond wall deadline remain active while waiting.
    if (get_clock()->now().nanoseconds() < source_ns &&
        seconds(Clock::now() - received_wall_) < kControlDeadlineS) return;
    if (!controller_->ready_for_epoch(source_ns) &&
        seconds(Clock::now() - received_wall_) + pending_->guidance_s < kControlDeadlineS) return;
    const auto begin = Clock::now();
    const auto message = std::move(pending_);
    const auto head = producer_head_.load(std::memory_order_relaxed);
    const auto tail = consumer_tail_.load(std::memory_order_acquire);
    if (consumer_failed_.load(std::memory_order_acquire) || head - tail >= kAuditCapacity) {
      ++lost_frames_;
      latched_fault_ = TransportFault::LogCapacity;
      issue_brake();
      controller_->reset_history();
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
      frame.mode = input_.modes[robot_id_];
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
      const auto decoded = Clock::now();
      frame.decode_s = seconds(decoded - begin);
      // Reject stale snapshots before entering a continuation/history pipeline.
      // Their complete decoded inputs are still retained in the source log.
      if (frame.fault == TransportFault::None) {
        failure_origin = TransportFault::ControllerFailure;
        frame.result = controller_->step(input_);
        frame.has_result = true;
        frame.mode = frame.result.effective_modes[robot_id_];
        frame.mission_complete = frame.result.mission_complete;
        if (!frame.result.robots[robot_id_].execution_qualified) frame.fault = TransportFault::Unqualified;
        if (!frame.result.task_fault.empty()) {
          frame.error = frame.result.task_fault;
          frame.fault = latched_fault_ = TransportFault::TaskFault;
        }
      }
      failure_origin = TransportFault::PublicationFailure;
      if (probe_work_s_ > 0 && !probe_done_ && input_.states[robot_id_][3] >= probe_speed_) {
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
      if (frame.fault == TransportFault::Deadline || frame.fault == TransportFault::Expired ||
          frame.fault == TransportFault::Reordered || frame.fault == TransportFault::FutureSource) {
        latched_fault_ = frame.fault;
      }
      // Capture the current DDS readers and cached byte-bound declaration
      // before actual publication; diagnostics never reads the graph later.
      capture_recorder_snapshot(frame);
      if (require_recorder_ && (!ready_announced_ || !frame.recorder_binding_valid ||
          frame.net_command_reader_count < 2 || frame.emergency_stop_reader_count < 2)) {
        revoke_recording_readiness(false);
        frame.recorder_readiness_lost = recorder_readiness_lost_;
        frame.error = "Matched recorder readiness was lost before command publication";
        frame.fault = latched_fault_ == TransportFault::None ? TransportFault::LogCapacity : latched_fault_;
      }
      const auto publish_begin = Clock::now();
      frame.command_brake = frame.fault != TransportFault::None;
      if (frame.command_brake) {
        frame.command_stamp_ns = issue_brake();
        controller_->reset_history();
      } else {
        const auto& result = frame.result.robots[robot_id_];
        command_.header.stamp = message->header.stamp;
        command_.source_epoch_ns = source_ns;
        command_.sequence = input_.sequence;
        command_.receipt_ns = received_sim_ns_;
        command_.receipt_steady_ns = frame.receipt_steady_ns;
        command_.publish_ns = get_clock()->now().nanoseconds();
        command_.publish_steady_ns = steady_ns(Clock::now());
        command_.not_before_ns = source_ns + config_.dispatch_delay_ns + config_.execution_delay_ns;
        command_.not_after_ns = command_.not_before_ns;
        command_.hold_until_ns = command_.not_before_ns + kControlPeriodNs;
        command_.raw_control = result.raw_control;
        command_.acceleration = result.net_control;
        command_.qualified = result.execution_qualified;
        command_.history_epoch = frame.result.history_input_epoch;
        command_.brake = false;
        if (main_actuator_metadata_) {
          const auto metadata_begin = Clock::now();
          // Missing/refused metadata clears reused source fields; it never
          // changes NET/raw, timing, qualification or history acceptance.
          main_metadata::write_command_metadata(command_,
            main_metadata::bind_command_metadata(frame.actuator_metadata, robot_id_));
          frame.command_source_actuator_metadata_present = command_.source_actuator_metadata_present;
          frame.main_metadata_setter_s = seconds(Clock::now() - metadata_begin);
        }
        command_pub_->publish(command_);
        frame.command_stamp_ns = source_ns;
        frame.planned_apply_ns = command_.not_before_ns;
        frame.hold_until_ns = command_.hold_until_ns;
      }
      auto finished = Clock::now();
      frame.publish_s = seconds(finished - publish_begin);
      frame.publish_ns = get_clock()->now().nanoseconds();
      frame.publish_steady_ns = steady_ns(finished);
      frame.receipt_to_command_s = seconds(finished - received_wall_);
      if (frame.receipt_to_command_s + frame.guidance_s > kControlDeadlineS && !frame.command_brake) {
        const auto brake_publish_begin = Clock::now();
        frame.command_stamp_ns = issue_brake();
        finished = Clock::now();
        frame.publish_s += seconds(finished - brake_publish_begin);
        frame.publish_ns = get_clock()->now().nanoseconds();
        frame.publish_steady_ns = steady_ns(finished);
        frame.command_brake = true;
        frame.fault = latched_fault_ = TransportFault::Deadline;
        controller_->reset_history();
      }
      last_source_ns_ = std::max(source_ns, last_source_ns_);
    } catch (const std::exception& error) {
      frame.error = error.what();
      frame.fault = latched_fault_ = dynamic_cast<const core::UnsupportedControlContract*>(&error) ?
        TransportFault::UnsupportedContract : failure_origin;
      frame.command_stamp_ns = issue_brake();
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
    if (frame.deadline_missed && !frame.command_brake) {
      const auto brake_publish_begin = Clock::now();
      frame.command_stamp_ns = issue_brake();
      const auto brake_published = Clock::now();
      frame.publish_s += seconds(brake_published - brake_publish_begin);
      frame.publish_ns = get_clock()->now().nanoseconds();
      frame.publish_steady_ns = steady_ns(brake_published);
      frame.command_brake = true;
      frame.fault = latched_fault_ = TransportFault::Deadline;
      controller_->reset_history();
      frame.callback_s = seconds(Clock::now() - begin);
      frame.receipt_to_command_s = seconds(Clock::now() - received_wall_);
    }
    producer_head_.store(head + 1, std::memory_order_release);
  }

  void receive_report(const Report& report) {
    if (!enabled_ || !controller_ || !execution_join_) return;
    if (report.phase >= 1 && report.phase <= 3 &&
        !current_execution_session(report.source_steady_ns, report.publish_steady_ns,
                                   session_barrier_steady_ns_)) {
      record_execution_event(report, ExecutionEvent::RejectedEvidence, false,
                             "execution_evidence_outside_active_session");
      return;
    }
    if (report.physical_fault) {
      if (latched_fault_ != TransportFault::PhysicalFault) {
        latched_fault_ = TransportFault::PhysicalFault;
        record_execution_event(report, ExecutionEvent::PhysicalFault, false, report.reason);
        controller_->reset_history();
        issue_brake();
      }
      return;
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
    evidence.valid = report.valid;
    evidence.complete = report.complete;
    evidence.brake = report.brake || report.watchdog;
    evidence.physical_fault = report.physical_fault;
    evidence.status = report.phase;
    if (execution_join_->incompatible(evidence) || !core::finite(evidence.raw_control) ||
        !core::finite(evidence.net_control) || !core::finite(evidence.maximum_net_error) ||
        evidence.maximum_net_error[0] < 0 || evidence.maximum_net_error[1] < 0) {
      latched_fault_ = TransportFault::ExecutionMismatch;
      record_execution_event(report, ExecutionEvent::RejectedEvidence, false,
                             "incompatible_or_nonfinite_execution_evidence");
      controller_->reset_history();
      issue_brake();
      return;
    }
    if (report.phase == 3 || (report.phase == 2 &&
        (!report.valid || !report.complete || !evidence.state_available))) {
      latched_fault_ = TransportFault::ExecutionMismatch;
      const std::string_view reason = report.phase == 3 ? std::string_view(report.reason) :
        !report.complete ? "incomplete_actual_hold" :
        !evidence.state_available ? "missing_actual_apply_end_measurement" : "invalid_actual_hold";
      record_execution_event(report, ExecutionEvent::RejectedEvidence, false, reason);
      controller_->reset_history();
      issue_brake();
      return;
    }
    if (execution_join_->add(evidence)) {
      auto* entry = execution_join_->take(evidence.sequence);
      if (entry) {
        const bool committed = controller_->commit_actual(entry->epoch_ns, entry->evidence, config_.count);
        record_execution_event(report, ExecutionEvent::FleetHold, committed,
                               committed ? std::string_view{} : controller_->last_commit_failure());
        if (!committed) {
          if (latched_fault_ != TransportFault::LogCapacity) latched_fault_ = TransportFault::ExecutionMismatch;
          issue_brake();
          controller_->reset_history();
        }
      }
    }
  }

  void record_execution_event(const Report& report, ExecutionEvent event, bool committed,
                              std::string_view reason) {
    const auto head = execution_producer_head_.load(std::memory_order_relaxed);
    const auto tail = execution_consumer_tail_.load(std::memory_order_acquire);
    if (consumer_failed_.load(std::memory_order_acquire) || head - tail >= kExecutionAuditCapacity) {
      ++lost_execution_events_;
      latched_fault_ = TransportFault::LogCapacity;
      controller_->reset_history();
      issue_brake();
      return;
    }
    auto& frame = execution_frames_[head % kExecutionAuditCapacity];
    frame.stamp_ns = get_clock()->now().nanoseconds();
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
    frame.reason_size = std::min(reason.size(), frame.reason.size());
    if (frame.reason_size) std::copy_n(reason.data(), frame.reason_size, frame.reason.data());
    execution_producer_head_.store(head + 1, std::memory_order_release);
  }

  void watchdog() {
    if (!enabled_ || !ready_announced_) return;
    const auto now = get_clock()->now().nanoseconds();
    if (last_clock_ns_ >= 0 && now < last_clock_ns_) {
      latched_fault_ = TransportFault::ClockReset;
      issue_brake();
      publish_ready(false);
      reset_execution_session();
      return;
    }
    last_clock_ns_ = now;
    // The plugin owns the physical command watchdog. This node adds the same
    // source-age rejection when the atomic stream disappears; neither limit
    // is extended to make a trajectory pass.
    if (last_source_ns_ >= 0 && ((now - last_source_ns_) * 1e-9 > config_.max_observation_age_s ||
        seconds(Clock::now() - last_observation_wall_) > 0.5)) {
      if (latched_fault_ == TransportFault::None) latched_fault_ = TransportFault::Expired;
      issue_brake();
      controller_->reset_history();
    }
  }

  void reset_fault(std_srvs::srv::Trigger::Response& response) {
    const auto now = get_clock()->now().nanoseconds();
    const bool physics_rest = truth_stamp_ >= 0 && now >= truth_stamp_ &&
      (now - truth_stamp_) * 1e-9 <= config_.max_observation_age_s &&
      std::isfinite(true_speed_) && std::isfinite(true_yaw_rate_) &&
      std::abs(true_speed_) <= stop_tolerance_ && std::abs(true_yaw_rate_) <= stop_tolerance_;
    const bool fresh_qualified = controller_ && controller_->last_result().qualified &&
      last_source_ns_ >= 0 && now >= last_source_ns_ &&
      (now - last_source_ns_) * 1e-9 <= config_.max_observation_age_s;
    if (!enabled_ || !physics_rest || !fresh_qualified || lost_frames_ || lost_execution_events_) {
      response.success = false;
      response.message = "Recovery requires an active node, fresh complete command qualification, "
                         "physical rest, and no missing audit frame";
      return;
    }
    reset_execution_session();
    latched_fault_ = TransportFault::None;
    pending_.reset();
    // Each peer must explicitly leave and re-enter the ready set. The plugin
    // also requires actual fleet rest before releasing a faulted physics gate.
    publish_ready(false);
    ready_announced_ = false;
    response.success = true;
    response.message = "Local fault cleared from fresh physical rest; fleet execution awaits every peer reset";
  }

  Json frame_json(const AuditFrame& frame) const {
    Json output;
    if (frame.has_result) output = Json::parse(core::Controller::audit_json(frame.result));
    if (!output.is_object()) output = Json::object();
    const auto& robot = frame.result.robots[robot_id_];
    output["robot_id"] = robot_id_;
    output["has_result"] = frame.has_result;
    output["backend"] = "amr_control_core_cpp17_double";
    output["method"] = frame.method_name;
    output["stamp_ns"] = frame.stamp_ns;
    output["source_epoch_ns"] = frame.stamp_ns;
    output["receipt_ns"] = frame.receipt_ns;
    output["publish_ns"] = frame.publish_ns;
    output["receipt_steady_ns"] = frame.receipt_steady_ns;
    output["publish_steady_ns"] = frame.publish_steady_ns;
    output["planned_apply_ns"] = frame.planned_apply_ns;
    output["hold_until_ns"] = frame.hold_until_ns;
    output["command_stamp_ns"] = frame.command_stamp_ns;
    output["cycle_index"] = frame.cycle;
    output["session_generation"] = frame.session_generation;
    output["session_barrier_steady_ns"] = frame.session_barrier_steady_ns;
    output["require_recorder"] = frame.require_recorder;
    output["recorder_binding_valid"] = frame.recorder_binding_valid;
    output["net_command_reader_count"] = frame.net_command_reader_count;
    output["emergency_stop_reader_count"] = frame.emergency_stop_reader_count;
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
    output["command_source_actuator_metadata_present"] = frame.command_source_actuator_metadata_present;
    output["main_actuator_metadata_decode_s"] = frame.main_metadata_decode_s;
    output["main_actuator_metadata_setter_s"] = frame.main_metadata_setter_s;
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
    output["full_online_chain_s"] = frame.receipt_to_command_s + frame.guidance_s;
    output["deadline_missed"] = frame.deadline_missed;
    output["full_online_chain_deadline_missed"] = frame.receipt_to_command_s + frame.guidance_s > kControlDeadlineS;
    output["command_brake"] = frame.command_brake;
    output["safety_hold"] = frame.fault != TransportFault::None;
    output["fault_reason"] = fault_name(frame.fault);
    output["expired_motion_rejected"] = frame.expired_motion_rejected;
    output["stale_observation"] = frame.stale_observation;
    output["pair_continuation_history_committed"] = frame.history_committed;
    output["injected_deadline_probe"] = frame.injected_deadline_probe;
    switch (frame.mode) {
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
      output["dmpc_planner"] = output.at("robots").at(robot_id_).at("planner");
      output["pair_continuation_history_input_epoch"] = frame.result.history_input_epoch;
      output["pair_continuation_history_pending_epoch"] = frame.result.history_pending_epoch;
    } else {
      output["error"] = frame.error.empty() ? fault_name(frame.fault) : frame.error;
    }
    if (!frame.error.empty()) output["error"] = frame.error;
    return output;
  }

  void diagnostics_loop() noexcept {
    std::ofstream stream, execution_stream;
    try {
      if (!output_dir_.empty()) {
        std::filesystem::create_directories(output_dir_);
        const auto path = std::filesystem::path(output_dir_) /
          ("amr_" + std::to_string(robot_id_) + "_native_control.jsonl");
        if (std::filesystem::exists(path)) throw std::runtime_error("Native log already exists");
        stream.open(path);
        if (!stream) throw std::runtime_error("Cannot open native raw log");
        const auto execution_path = std::filesystem::path(output_dir_) /
          ("amr_" + std::to_string(robot_id_) + "_native_execution.jsonl");
        if (std::filesystem::exists(execution_path)) throw std::runtime_error("Native execution log already exists");
        execution_stream.open(execution_path);
        if (!execution_stream) throw std::runtime_error("Cannot open native execution log");
      }
      for (;;) {
        const auto tail = consumer_tail_.load(std::memory_order_relaxed);
        const auto head = producer_head_.load(std::memory_order_acquire);
        const auto execution_tail = execution_consumer_tail_.load(std::memory_order_relaxed);
        const auto execution_head = execution_producer_head_.load(std::memory_order_acquire);
        if (tail == head && execution_tail == execution_head) {
          if (consumer_stop_.load(std::memory_order_acquire)) break;
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }
        if (tail != head) {
          const auto encoded = frame_json(frames_[tail % kAuditCapacity]).dump();
          if (stream) {
            stream << encoded << '\n';
            const auto& frame = frames_[tail % kAuditCapacity];
            if (!frame.has_result || !frame.error.empty()) stream.flush();
          }
          std_msgs::msg::String message;
          message.data = encoded;
          if (rclcpp::ok(get_node_base_interface()->get_context())) metric_pub_->publish(message);
          ++published_metrics_;
          consumer_tail_.store(tail + 1, std::memory_order_release);
        }
        if (execution_tail != execution_head) {
          const auto& frame = execution_frames_[execution_tail % kExecutionAuditCapacity];
          const char* event_name = frame.event == ExecutionEvent::FleetHold ? "actual_complete_fleet_hold" :
            frame.event == ExecutionEvent::PhysicalFault ? "physical_execution_fault" : "rejected_execution_evidence";
          Json history_axes = Json::array();
          for (const auto& entry : frame.history_entries) {
            history_axes.push_back({{"pair", {entry.first, entry.second}}, {"axis", entry.axis}});
          }
          const auto encoded = Json{{"robot_id", robot_id_}, {"stamp_ns", frame.stamp_ns},
            {"session_generation", frame.session_generation},
            {"session_barrier_steady_ns", frame.session_barrier_steady_ns},
            {"source_epoch_ns", frame.source_epoch_ns}, {"history_event", event_name},
            {"history_committed", frame.committed}, {"sequence", frame.sequence},
            {"reported_robot_id", frame.reported_robot_id}, {"report_phase", frame.phase},
            {"apply_ns", frame.apply_ns}, {"hold_end_ns", frame.hold_end_ns},
            {"measurement_available", frame.measurement_available}, {"physical_fault", frame.physical_fault},
            {"pair_history_committed", frame.pair_history_committed},
            {"history_target_epoch_ns", frame.history_target_epoch_ns},
            {"history_configuration_version", frame.history_configuration_version},
            {"history_axes", history_axes},
            {"history_failure_reason", std::string(frame.reason.data(), frame.reason_size)}}.dump();
          if (execution_stream) execution_stream << encoded << '\n';
          std_msgs::msg::String message;
          message.data = encoded;
          if (rclcpp::ok(get_node_base_interface()->get_context())) event_pub_->publish(message);
          ++published_execution_events_;
          execution_consumer_tail_.store(execution_tail + 1, std::memory_order_release);
        }
      }
      if (stream) stream.flush();
      if (execution_stream) execution_stream.flush();
    } catch (const std::exception& error) {
      diagnostics_error_ = error.what();
      consumer_failed_.store(true, std::memory_order_release);
    }
  }

  void write_status() noexcept {
    try {
      if (output_dir_.empty()) return;
      const auto path = std::filesystem::path(output_dir_) /
        ("amr_" + std::to_string(robot_id_) + "_controller_status.json");
      std::ofstream stream(path);
      stream.exceptions(std::ios::badbit | std::ios::failbit);
      stream << Json{{"backend", "amr_control_core_cpp17_double"}, {"cycles", cycles_},
                     {"model_canonical_json", config_.canonical_config},
                     {"configuration_version", config_.configuration_version},
                     {"session_generation", session_generation_},
                     {"session_barrier_steady_ns", session_barrier_steady_ns_},
                     {"require_recorder", require_recorder_},
                     {"main_actuator_metadata", main_actuator_metadata_},
                     {"main_actuator_metadata_model_support_granted", false},
                     {"recorder_contract_identity", recorder_contract_.identity()},
                     {"recorder_readiness_losses", recorder_readiness_losses_},
                     {"pre_admission_brakes", pre_admission_brakes_},
                     {"last_recorder_identity", last_recorder_identity_json_.empty() ? Json(nullptr) :
                       Json::parse(last_recorder_identity_json_)},
                     {"replaced_pending_observations", replaced_pending_},
                     {"unpublished_metrics", producer_head_.load() - consumer_tail_.load()},
                     {"published_metrics", published_metrics_}, {"missing_control_frames", lost_frames_},
                     {"unpublished_execution_events", execution_producer_head_.load() - execution_consumer_tail_.load()},
                     {"published_execution_events", published_execution_events_},
                     {"missing_execution_events", lost_execution_events_},
                     {"diagnostics_error", diagnostics_error_},
                     {"deactivated_before_shutdown", !enabled_},
                     {"latched_fault", fault_name(latched_fault_)}}.dump(2) << '\n';
      stream.close();
    } catch (const std::exception& error) {
      RCLCPP_ERROR(get_logger(), "Controller status write failed: %s", error.what());
    } catch (...) {
      RCLCPP_ERROR(get_logger(), "Controller status write failed with an unknown exception");
    }
  }

  core::ControllerConfig config_{};
  std::unique_ptr<core::Controller> controller_;
  core::FleetInput input_{};
  std::array<main_metadata::PlantView, main_metadata::kMaxRobots> metadata_views_{};
  main_metadata::DecodePolicy metadata_policy_{};
  std::unique_ptr<ExecutionJoin> execution_join_;
  std::unique_ptr<AuditFrame[]> frames_;
  std::array<ExecutionAuditFrame, kExecutionAuditCapacity> execution_frames_{};
  std::thread diagnostics_;
  std::atomic<std::uint64_t> producer_head_{0}, consumer_tail_{0};
  std::atomic<std::uint64_t> execution_producer_head_{0}, execution_consumer_tail_{0};
  std::atomic<bool> consumer_stop_{false}, consumer_failed_{false};
  std::string config_path_, output_dir_, frame_id_, diagnostics_error_;
  std::string last_recorder_identity_json_;
  RecorderContract recorder_contract_;
  RecorderAdmission recorder_admission_;
  std::size_t robot_id_ = 0;
  bool autostart_ = true, enabled_ = false, ready_announced_ = false, probe_done_ = false;
  bool require_recorder_ = true, recorder_readiness_lost_ = false;
  bool main_actuator_metadata_ = false;
  std::uint64_t cycles_ = 0, replaced_pending_ = 0, lost_frames_ = 0, published_metrics_ = 0;
  std::uint64_t lost_execution_events_ = 0, published_execution_events_ = 0;
  std::uint64_t recorder_readiness_losses_ = 0, pre_admission_brakes_ = 0;
  TransportFault latched_fault_ = TransportFault::None;
  double stop_tolerance_ = 0.001, true_speed_ = 0.0, true_yaw_rate_ = 0.0;
  double probe_work_s_ = 0.0, probe_speed_ = std::numeric_limits<double>::infinity();
  std::int64_t last_source_ns_ = -1, received_sim_ns_ = -1, last_clock_ns_ = -1, truth_stamp_ = -1;
  std::uint64_t session_generation_ = 0;
  std::int64_t session_barrier_steady_ns_ = -1;
  Clock::time_point received_wall_{Clock::now()}, last_observation_wall_{Clock::now()};
  Observation::ConstSharedPtr pending_;
  Command command_, brake_command_;
  rclcpp_lifecycle::LifecyclePublisher<Command>::SharedPtr command_pub_;
  rclcpp::Publisher<Command>::SharedPtr emergency_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr metric_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr ready_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr event_pub_;
  rclcpp::Subscription<Observation>::SharedPtr observation_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr recorder_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr truth_sub_;
  std::array<rclcpp::Subscription<Report>::SharedPtr, core::kMaxRobots> report_subs_;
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
  auto node = std::make_shared<distributed_controller::NativeSafetyNode>();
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
