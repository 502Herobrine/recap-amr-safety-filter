// Independent calibration collector with fixed cold and warm pulse profiles.
#include <amr_interfaces/calibration_profile.hpp>
#include "distributed_controller/calibration_reader.hpp"
#include "amr_control_core/geometry.hpp"
#include <amr_interfaces/msg/fleet_observation.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nlohmann/json.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <lifecycle_msgs/msg/transition.hpp>
#include <lifecycle_msgs/msg/state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <memory>
#include <thread>

namespace distributed_controller::calibration {
using Json = nlohmann::json;
using Steady = std::chrono::steady_clock;
using Observation = amr_interfaces::msg::FleetObservation;
using Net = amr_interfaces::msg::NetCommand;
static std::atomic<bool> stop_requested{false};
static void signal_stop(int) { stop_requested.store(true, std::memory_order_relaxed); }
static std::int64_t steady_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Steady::now().time_since_epoch()).count();
}

static Json sample_json(const Sample& s) {
  return {{"stamp_ns", epoch(s.header.stamp)}, {"robot_id", s.robot_id}, {"fleet_count", s.fleet_count},
    {"frame_id", s.header.frame_id}, {"session_generation", s.session_generation},
    {"session_barrier_steady_ns", s.session_barrier_steady_ns}, {"sample_steady_ns", s.sample_steady_ns},
    {"source_steady_ns", s.source_steady_ns}, {"plant_model_version", s.plant_model_version},
    {"calibration_session_id", s.calibration_session_id}, {"calibration_profile_id", s.calibration_profile_id},
    {"execution_scope", s.execution_scope}, {"memory_phase", s.memory_phase}, {"memory_valid", s.memory_valid},
    {"memory_last_force_epoch_ns", s.memory_last_force_epoch_ns}, {"next_force_epoch_ns", s.next_force_epoch_ns},
    {"next_force_dt_ns", s.next_force_dt_ns}, {"motor_memory_pre_nm", s.motor_memory_pre_nm},
    {"last_desired_torque_nm", s.last_desired_torque_nm}, {"last_joint_torque_nm", s.last_joint_torque_nm},
    {"last_raw_request", s.last_raw_request}, {"last_unclipped_raw_request", s.last_unclipped_raw_request},
    {"last_raw_saturated", s.last_raw_saturated}, {"last_wheel_saturated", s.last_wheel_saturated},
    {"last_command_sequence", s.last_command_sequence}, {"last_command_source_epoch_ns", s.last_command_source_epoch_ns},
    {"motor_time_constant_s", s.motor_time_constant_s}, {"next_iir_beta", s.next_iir_beta},
    {"assembled_mass_kg", s.assembled_mass_kg}, {"assembled_yaw_inertia_kg_m2", s.assembled_yaw_inertia_kg_m2},
    {"wheel_radius_m", s.wheel_radius_m}, {"wheel_separation_m", s.wheel_separation_m},
    {"wheel_effort_limit_nm", s.wheel_effort_limit_nm}, {"state", s.state}, {"pose_se3", s.pose_se3},
    {"raw_world_twist", s.raw_world_twist}, {"raw_relative_twist", s.raw_relative_twist},
    {"pose_increment_valid", s.pose_increment_valid}, {"pose_previous_epoch_ns", s.pose_previous_epoch_ns},
    {"pose_increment_dt_ns", s.pose_increment_dt_ns}, {"pose_increment_velocity", s.pose_increment_velocity},
    {"rim_velocity_m_s", s.rim_velocity_m_s}, {"wheel_slip_m_s", s.wheel_slip_m_s},
    {"left_ground_support", s.left_ground_support}, {"right_ground_support", s.right_ground_support},
    {"ground_contacts", s.ground_contacts}, {"body_contacts", s.body_contacts}, {"peer_contacts", s.peer_contacts},
    {"wall_contacts", s.wall_contacts}, {"physical_fault", s.physical_fault}, {"measurement_gap", s.measurement_gap},
    {"startup_motion_schema_version", s.startup_motion_schema_version}, {"startup_admitted", s.startup_admitted},
    {"startup_admission_ns", s.startup_admission_ns}, {"startup_stable_ns", s.startup_stable_ns},
    {"independent_gain_supported", s.independent_gain_supported}, {"pointwise_supported", s.pointwise_supported},
    {"finite_supported", s.finite_supported}, {"c01_guard_observed", s.c01_guard_observed},
    {"c01_guard_epoch_ns", s.c01_guard_epoch_ns}, {"c01_guard_valid", s.c01_guard_valid},
    {"c01_guard_pair_projection_lower_m", s.c01_guard_pair_projection_lower_m},
    {"c01_guard_wall_lower_m", s.c01_guard_wall_lower_m}, {"c01_guard_tilt_padding_m", s.c01_guard_tilt_padding_m},
    {"c01_abort", s.c01_abort}, {"c01_abort_code", s.c01_abort_code}, {"c01_abort_epoch_ns", s.c01_abort_epoch_ns}};
}

static Json command_json(const Command& request) {
  const auto& c = request.command;
  return {{"stamp_ns", epoch(c.header.stamp)}, {"frame_id", c.header.frame_id}, {"sequence", c.sequence},
    {"source_epoch_ns", c.source_epoch_ns}, {"receipt_ns", c.receipt_ns}, {"receipt_steady_ns", c.receipt_steady_ns},
    {"publish_ns", c.publish_ns}, {"publish_steady_ns", c.publish_steady_ns}, {"not_before_ns", c.not_before_ns},
    {"not_after_ns", c.not_after_ns}, {"hold_until_ns", c.hold_until_ns}, {"raw_control", c.raw_control},
    {"net", c.acceleration}, {"brake", c.brake}, {"qualified", c.qualified}, {"history_epoch", c.history_epoch},
    {"execution_scope", c.execution_scope}, {"plant_model_version", c.plant_model_version},
    {"plant_session_generation", c.plant_session_generation}, {"source_plant_epoch_ns", c.source_plant_epoch_ns},
    {"source_memory_last_force_epoch_ns", c.source_memory_last_force_epoch_ns}, {"source_memory_phase", c.source_memory_phase},
    {"source_motor_memory_pre_nm", c.source_motor_memory_pre_nm}, {"calibration_session_id", request.calibration_session_id},
    {"calibration_profile_id", request.profile_id}, {"active_robot_id", request.active_robot_id},
    {"axis", request.axis}, {"signed_pulse", request.signed_pulse}};
}

static Json report_json(const Report& r) {
  return {{"stamp_ns", epoch(r.header.stamp)}, {"robot_id", r.robot_id}, {"sequence", r.sequence},
    {"source_epoch_ns", r.source_epoch_ns}, {"receipt_ns", r.receipt_ns}, {"publish_ns", r.publish_ns},
    {"planned_apply_ns", r.planned_apply_ns}, {"apply_ns", r.apply_ns}, {"hold_until_ns", r.hold_until_ns},
    {"hold_end_ns", r.hold_end_ns}, {"source_steady_ns", r.source_steady_ns},
    {"command_receipt_steady_ns", r.command_receipt_steady_ns}, {"publish_steady_ns", r.publish_steady_ns},
    {"apply_steady_ns", r.apply_steady_ns}, {"hold_end_steady_ns", r.hold_end_steady_ns},
    {"raw_control", r.raw_control}, {"requested_net", r.requested_net}, {"measured_net_mean", r.measured_net_mean},
    {"maximum_net_error", r.maximum_net_error}, {"apply_state", r.apply_state}, {"end_state", r.end_state},
    {"measurement_available", r.measurement_available}, {"ground_contacts", r.ground_contacts},
    {"body_contacts", r.body_contacts}, {"peer_contacts", r.peer_contacts}, {"wall_contacts", r.wall_contacts},
    {"roll", r.roll}, {"pitch", r.pitch}, {"wheel_saturated", r.wheel_saturated}, {"maximum_abs_slip", r.maximum_abs_slip},
    {"measurement_gap", r.measurement_gap}, {"physical_contact_fault", r.physical_contact_fault}, {"motor_fault", r.motor_fault},
    {"tilt_fault", r.tilt_fault}, {"physical_fault", r.physical_fault}, {"physics_fault_code", r.physics_fault_code},
    {"phase", r.phase}, {"valid", r.valid}, {"complete", r.complete}, {"brake", r.brake}, {"watchdog", r.watchdog},
    {"history_epoch", r.history_epoch}, {"reason", r.reason}, {"execution_scope", r.execution_scope},
    {"original_qualified", r.original_qualified}, {"plant_model_version", r.plant_model_version},
    {"calibration_session_id", r.calibration_session_id}, {"calibration_profile_id", r.calibration_profile_id},
    {"plant_session_generation", r.plant_session_generation}, {"source_memory_last_force_epoch_ns", r.source_memory_last_force_epoch_ns},
    {"source_motor_memory_pre_nm", r.source_motor_memory_pre_nm}, {"apply_memory_phase", r.apply_memory_phase},
    {"apply_memory_last_force_epoch_ns", r.apply_memory_last_force_epoch_ns}, {"apply_motor_memory_pre_nm", r.apply_motor_memory_pre_nm},
    {"source_apply_memory_bound", r.source_apply_memory_bound}, {"independent_gain_supported", r.independent_gain_supported},
    {"pointwise_supported", r.pointwise_supported}, {"finite_supported", r.finite_supported},
    {"c01_guard_observed", r.c01_guard_observed}, {"c01_guard_epoch_ns", r.c01_guard_epoch_ns},
    {"c01_guard_valid", r.c01_guard_valid}, {"c01_guard_pair_projection_lower_m", r.c01_guard_pair_projection_lower_m},
    {"c01_guard_wall_lower_m", r.c01_guard_wall_lower_m}, {"c01_guard_tilt_padding_m", r.c01_guard_tilt_padding_m},
    {"c01_abort", r.c01_abort}, {"c01_abort_code", r.c01_abort_code}, {"c01_abort_epoch_ns", r.c01_abort_epoch_ns}};
}

enum class FrameKind { SampleReceived, Fleet, Command, Report, Truth, Fault, Lifecycle };
struct Frame {
  FrameKind kind = FrameKind::Fault;
  std::array<Sample, kFleet> fleet{};
  Command request{};
  Report report{};
  std::array<double, 7> truth_pose{};
  std::array<double, 6> truth_twist{};
  std::int64_t stamp_ns = -1, receipt_steady_ns = -1, publish_return_steady_ns = -1;
  std::uint32_t robot_id = 0;
  std::array<char, 192> reason{};
};

static void reserve_frame(Frame& f) {
  for (auto& s : f.fleet) reserve_sample(s);
  auto& c = f.request.command;
  c.header.frame_id.reserve(64); c.calibration_session_id.reserve(32); c.calibration_profile_id.reserve(192);
  f.request.calibration_session_id.reserve(32); f.request.profile_id.reserve(192);
  f.report.header.frame_id.reserve(64); f.report.reason.reserve(256); f.report.calibration_session_id.reserve(32); f.report.calibration_profile_id.reserve(192);
}

static void reserve_request(Command& request) {
  request.command.header.frame_id.reserve(64);
  request.command.calibration_session_id.reserve(32); request.command.calibration_profile_id.reserve(192);
  request.calibration_session_id.reserve(32); request.profile_id.reserve(192);
}

// Single executor producer / single writer consumer, initialized before ready.
class TraceQueue {
public:
  static constexpr std::size_t kCapacity = 16384;
  TraceQueue() : frames_(new Frame[kCapacity]) { for (std::size_t i = 0; i < kCapacity; ++i) reserve_frame(frames_[i]); }
  bool push(const Frame& frame) {
    const auto head = head_.load(std::memory_order_relaxed);
    const auto next = (head + 1) % kCapacity;
    if (next == tail_.load(std::memory_order_acquire)) return false;
    frames_[head] = frame; head_.store(next, std::memory_order_release); return true;
  }
  bool pop(Frame& frame) {
    const auto tail = tail_.load(std::memory_order_relaxed);
    if (tail == head_.load(std::memory_order_acquire)) return false;
    frame = frames_[tail]; tail_.store((tail + 1) % kCapacity, std::memory_order_release); return true;
  }
private:
  std::unique_ptr<Frame[]> frames_;
  std::atomic<std::size_t> head_{0}, tail_{0};
};

class MotorCalibrationNode final : public rclcpp_lifecycle::LifecycleNode {
public:
  explicit MotorCalibrationNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
  : LifecycleNode("motor_calibration", options) {
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.description = "Immutable explicit C01 calibration configuration"; descriptor.read_only = true;
    declare_parameter("config", "", descriptor);
    descriptor.description = "New independent calibration evidence directory";
    declare_parameter("output_dir", "", descriptor);
    reserve_frame(frame_);
    fault_reason_.reserve(256);
    for (std::size_t i = 0; i < kFleet; ++i) {
      reserve_request(requests_[i]); reserve_request(pulse_requests_[i]); reserve_request(terminal_requests_[i]);
      requests_[i].command.header.frame_id = "amr_" + std::to_string(i) + "/base_link";
    }
    for (auto& sample : pulse_sources_) reserve_sample(sample);
    for (auto& sample : terminal_sources_) reserve_sample(sample);
    for (auto& fleet : profile_sources_) for (auto& sample : fleet) reserve_sample(sample);
    for (auto& fleet : profile_requests_) for (auto& request : fleet) reserve_request(request);
  }

  ~MotorCalibrationNode() override { shutdown_safely(); }
  bool finished() const noexcept { return done_; }
  int exit_status() const noexcept { return done_ && fault_reason_.empty() && hold_received_ && terminal_ack_complete_ && !writer_failed_.load() ? 0 : 2; }

  void shutdown_safely() {
    if (closing_.exchange(true)) return;
    // The terminal CAL apply can arrive before the corresponding /clock
    // callback. Its acknowledged physical source is the latest known epoch.
    shutdown_epoch_ns_ = std::max(get_clock()->now().nanoseconds(), finished_epoch_ns_);
    shutdown_steady_ns_ = steady_ns();
    if (queue_) {
      frame_.kind = FrameKind::Lifecycle; frame_.stamp_ns = shutdown_epoch_ns_; frame_.receipt_steady_ns = shutdown_steady_ns_;
      frame_.reason.fill(0); const std::string action = "shutdown_safely";
      std::copy(action.begin(), action.end(), frame_.reason.begin());
      if (!queue_->push(frame_)) writer_failed_.store(true, std::memory_order_release);
    }
    enabled_ = false;
    if (rclcpp::ok()) {
      try {
        for (std::size_t i = 0; i < kFleet; ++i) {
          if (ready_[i]) ready_[i]->publish(std_msgs::msg::Bool().set__data(false));
          if (emergency_[i]) {
            Net brake; brake.header.frame_id = "amr_" + std::to_string(i) + "/base_link";
            brake.header.stamp = rclcpp::Time(shutdown_epoch_ns_); brake.brake = true; brake.qualified = false; brake.history_epoch = -1;
            brake.receipt_ns = brake.publish_ns = shutdown_epoch_ns_;
            brake.receipt_steady_ns = brake.publish_steady_ns = steady_ns(); emergency_[i]->publish(brake);
          }
        }
      } catch (const std::exception& error) { if (fault_reason_.empty()) fault_reason_ = error.what(); }
    }
    writer_stop_.store(true, std::memory_order_release);
    if (writer_.joinable()) writer_.join();
    if (!output_.empty()) {
      const auto path = std::filesystem::path(output_) / "collector_result.json";
      if (!std::filesystem::exists(path)) {
        std::ofstream result(path);
        result << Json{{"schema_version", 1}, {"scope", c02_ ? "C02_calibration_collector_only" : "C01_calibration_collector_only"},
          {"profile_holds_issued", profile_issued_}, {"measured_holds_received", profile_received_},
          {"transition_brake_ack_received", transition_brake_ack_},
          {"collector_complete", done_ && fault_reason_.empty() && !writer_failed_.load()},
          {"activation_clock_epoch_ns", activation_epoch_ns_}, {"activation_steady_ns", activation_steady_ns_},
          {"precondition_anchor_source", "on_activate_ROS_clock_independent_of_GT"},
          {"precondition_timeout_ns", kPreconditionNs}, {"outer_wall_timeout_ns", kOuterWallNs},
          {"finished_sim_epoch_ns", finished_epoch_ns_}, {"finished_steady_ns", finished_steady_ns_},
          {"shutdown_sim_epoch_ns", shutdown_epoch_ns_}, {"shutdown_steady_ns", shutdown_steady_ns_},
          {"C01_abort_seen", c01_abort_seen_}, {"C01_abort_code", c01_abort_code_}, {"C01_abort_epoch_ns", c01_abort_epoch_ns_},
          {"fault_stop_observation_only", aborting_}, {"fault_started_sim_epoch_ns", abort_started_epoch_ns_},
          {"fault_started_steady_ns", abort_started_steady_ns_}, {"fault_sampled_rest_100ms", abort_rest_observed_},
          {"profile_horizon_anchor", "on_activate_ROS_clock"}, {"profile_horizon_ns", 5'000'000'000},
          {"reported_timed_hold_received", hold_received_}, {"pulse_source_epoch_ns", pulse_epoch_ns_},
          {"terminal_cal_brake_apply_ack_complete", terminal_ack_complete_}, {"terminal_brake_source_epoch_ns", terminal_epoch_ns_},
          {"terminal_brake_source_steady_ns", terminal_steady_ns_}, {"terminal_brake_ack_received", terminal_seen_},
          {"terminal_brake_ack_steady_ns", terminal_ack_steady_ns_}, {"terminal_brake_ack_budget_ns", kPeriodNs},
          {"fault_reason", fault_reason_}, {"writer_failed", writer_failed_.load()},
          {"maximum_measured_1ms_NET_error", maximum_net_error_},
          {"original_control_contract_status", "not_granted_cal_only"}, {"original_history_committed", false},
          {"raw_physics_audit_required", true}, {"C01_physical_excitation_passed", nullptr},
          {"candidate", nullptr}, {"independent_gain_supported", false}, {"pointwise_supported", false}, {"finite_supported", false},
          {"main_task_passed", false}, {"online_performance_acceptance", false}}.dump(2) << '\n';
      }
    }
  }

protected:
  CallbackReturn on_configure(const rclcpp_lifecycle::State&) override {
    try {
      const auto config_path = get_parameter("config").as_string();
      output_ = get_parameter("output_dir").as_string();
      std::ifstream input(config_path); if (!input) throw std::runtime_error("Missing calibration config");
      input >> config_;
      c02_ = config_.at("scope") == "stage3_C02_calibration_only_v1";
      if ((!c02_ && config_.at("scope") != "stage3_C01_calibration_only_v1") || !config_.at("calibration_only").get<bool>() ||
          config_.at("profile").at("preconditioning_holds") != (c02_ ? 10 : 0) || config_.at("limits").at("hold_s") != 0.02 ||
          config_.at("limits").at("profile_simulation_horizon_s") != 5.0 ||
          config_.at("limits").at("precondition_timeout_s") != 3.0 ||
          config_.at("limits").at("outer_wall_timeout_s") != 180.0 ||
          config_.at("execution_protocol") != "synchronous" || output_.empty())
        throw std::runtime_error("Only the fixed C01/C02 calibration profiles are implemented");
      identity_.model_version = config_.at("plant_model_version"); identity_.session_id = config_.at("calibration_session_id");
      identity_.profile_id = config_.at("profile").at("id"); identity_.active_robot = config_.at("profile").at("active_robot_id");
      identity_.axis = config_.at("profile").at("axis"); identity_.signed_pulse = config_.at("profile").at("signed_pulse");
      if (c02_) {
        transition_ = config_.at("profile").at("transition_code").get<std::uint8_t>();
        if (!amr_interfaces::calibration_profile::valid_c02(identity_.axis, identity_.signed_pulse, transition_) ||
            config_.at("profile").at("hold_count") != 1)
          throw std::runtime_error("C02 requires its fixed warm amplitude and transition");
      }
      if (identity_.active_robot >= kFleet || identity_.axis > 1 || identity_.model_version == 0 ||
          identity_.session_id.empty()) throw std::runtime_error("Malformed calibration identity");
      const auto path = std::filesystem::path(output_) / "telemetry.jsonl";
      if (std::filesystem::exists(path)) throw std::runtime_error("Refusing to overwrite calibration telemetry");
      stream_.open(path); if (!stream_) throw std::runtime_error("Cannot open calibration telemetry");
      queue_ = std::make_unique<TraceQueue>();
      writer_ = std::thread([this] {
        try { write_loop(); }
        catch (const std::exception&) { writer_failed_.store(true, std::memory_order_release); }
      });
      observation_ = rclcpp::create_publisher<Observation>(*this, "/fleet/calibration_observation", rclcpp::QoS(128).reliable());
      observation_message_.header.frame_id = "world"; observation_message_.states.resize(kFleet * 5);
      observation_message_.references.resize(kFleet * 2); observation_message_.modes = {"CRUISE", "CRUISE"};
      observation_message_.plants.resize(kFleet); for (auto& sample : observation_message_.plants) reserve_sample(sample);
      observation_message_.observation_scope = Observation::CAL_ONLY;
      for (std::size_t i = 0; i < kFleet; ++i) {
        const auto prefix = "/amr_" + std::to_string(i) + "/";
        commands_[i] = rclcpp::create_publisher<Command>(*this, prefix + "calibration_command", rclcpp::QoS(128).reliable());
        emergency_[i] = rclcpp::create_publisher<Net>(*this, prefix + "emergency_stop", rclcpp::QoS(128).reliable());
        ready_[i] = rclcpp::create_publisher<std_msgs::msg::Bool>(*this, prefix + "ready", rclcpp::QoS(128).reliable().transient_local());
        samples_[i] = create_subscription<Sample>(prefix + "plant_sample", rclcpp::QoS(128).reliable(),
          [this, i](Sample::ConstSharedPtr sample) { receive_sample(i, *sample); });
        reports_[i] = create_subscription<Report>(prefix + "execution_report", rclcpp::QoS(128).reliable(),
          [this, i](Report::ConstSharedPtr report) { receive_report(i, *report); });
        truths_[i] = create_subscription<nav_msgs::msg::Odometry>(prefix + "ground_truth", rclcpp::SensorDataQoS(),
          [this, i](nav_msgs::msg::Odometry::ConstSharedPtr truth) { receive_truth(i, *truth); });
      }
      timer_ = create_wall_timer(std::chrono::milliseconds(2), [this] { supervise(); });
      return CallbackReturn::SUCCESS;
    } catch (const std::exception& error) { fault_reason_ = error.what(); return CallbackReturn::FAILURE; }
  }

  CallbackReturn on_activate(const rclcpp_lifecycle::State&) override {
    activation_epoch_ns_ = get_clock()->now().nanoseconds(); activation_steady_ns_ = steady_ns();
    frame_.kind = FrameKind::Lifecycle; frame_.stamp_ns = activation_epoch_ns_; frame_.receipt_steady_ns = activation_steady_ns_;
    frame_.reason.fill(0); const std::string action = "on_activate_precondition_clock_anchor";
    std::copy(action.begin(), action.end(), frame_.reason.begin());
    if (!record()) return CallbackReturn::FAILURE;
    enabled_ = true; return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State&) override { shutdown_safely(); return CallbackReturn::SUCCESS; }
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State&) override { shutdown_safely(); return CallbackReturn::SUCCESS; }
  CallbackReturn on_error(const rclcpp_lifecycle::State&) override { shutdown_safely(); return CallbackReturn::SUCCESS; }

private:
  bool dependencies_ready() const {
    for (std::size_t i = 0; i < kFleet; ++i)
      if (commands_[i]->get_subscription_count() != 1 || emergency_[i]->get_subscription_count() < 1 ||
          ready_[i]->get_subscription_count() < kFleet || samples_[i]->get_publisher_count() != 1 ||
          reports_[i]->get_publisher_count() != 1 || truths_[i]->get_publisher_count() != 1) return false;
    return !writer_failed_.load(std::memory_order_acquire);
  }

  void fault(const char* reason) {
    if (fault_reason_.empty()) fault_reason_ = reason;
    if (aborting_) {
      // Capacity/writer loss prevents further reviewable observation. Brake
      // remains active and the unsuccessful run closes without a stop claim.
      if (std::string(reason).find("trace") != std::string::npos || std::string(reason).find("writer") != std::string::npos) {
        done_ = true; finished_epoch_ns_ = get_clock()->now().nanoseconds(); finished_steady_ns_ = steady_ns();
      }
      return;
    }
    aborting_ = true; abort_started_epoch_ns_ = get_clock()->now().nanoseconds(); abort_started_steady_ns_ = steady_ns();
    fault_rest_since_ns_.fill(-1); enabled_ = false;
    frame_.kind = FrameKind::Fault; frame_.receipt_steady_ns = steady_ns();
    frame_.reason.fill(0); std::copy_n(reason, std::min(std::char_traits<char>::length(reason), frame_.reason.size() - 1), frame_.reason.begin());
    if (queue_) queue_->push(frame_);
    for (std::size_t i = 0; i < kFleet; ++i) {
      if (ready_[i]) ready_[i]->publish(std_msgs::msg::Bool().set__data(false));
      if (emergency_[i]) {
        Net brake; brake.header.frame_id = "amr_" + std::to_string(i) + "/base_link";
        brake.header.stamp = get_clock()->now(); brake.brake = true; brake.qualified = false; brake.history_epoch = -1;
        brake.publish_ns = brake.receipt_ns = get_clock()->now().nanoseconds();
        brake.publish_steady_ns = brake.receipt_steady_ns = steady_ns(); emergency_[i]->publish(brake);
      }
    }
  }

  bool record() { if (queue_->push(frame_)) return true; fault("calibration_trace_capacity_exhausted"); return false; }

  void supervise() {
    if (done_) return;
    if (aborting_) {
      const auto now = get_clock()->now().nanoseconds();
      if (outer_wall_expired(activation_steady_ns_, steady_ns()) || now < activation_epoch_ns_ ||
          now - activation_epoch_ns_ > 5'000'000'000 || writer_failed_.load(std::memory_order_acquire)) {
        finished_epoch_ns_ = now; finished_steady_ns_ = steady_ns(); done_ = true;
      }
      return;
    }
    if (!enabled_) return;
    if (writer_failed_.load(std::memory_order_acquire)) { fault("calibration_evidence_writer_failure"); return; }
    if (outer_wall_expired(activation_steady_ns_, steady_ns())) { fault("C01_outer_wall_timeout_180s"); return; }
    if (terminal_pending_ && terminal_ack_expired(terminal_steady_ns_, steady_ns())) {
      fault("C01_terminal_brake_apply_ack_deadline_20ms"); return;
    }
    if (!announced_ && dependencies_ready()) {
      for (auto& publisher : ready_) publisher->publish(std_msgs::msg::Bool().set__data(true));
      announced_ = true;
    } else if (announced_ && !dependencies_ready()) { fault("calibration_dependency_lost"); return; }
    const auto now = get_clock()->now().nanoseconds();
    if (now < activation_epoch_ns_) { fault("C01_precondition_clock_rollback"); return; }
    if (precondition_expired(activation_epoch_ns_, now, pulse_sent_)) {
      fault(first_physics_ns_ < 0 ? "C01_startup_missing_GT_or_precondition_timeout_3s" : "C01_startup_precondition_timeout_3s");
      return;
    }
    if (now - activation_epoch_ns_ > 5'000'000'000)
      fault("C01_profile_horizon_exceeded_5s");
  }

  void receive_truth(std::size_t robot, const nav_msgs::msg::Odometry& truth) {
    if (!enabled_ && !aborting_) return;
    const auto stamp = epoch(truth.header.stamp);
    if (first_physics_ns_ < 0) first_physics_ns_ = stamp;
    frame_.kind = FrameKind::Truth; frame_.robot_id = static_cast<std::uint32_t>(robot);
    frame_.stamp_ns = stamp; frame_.receipt_steady_ns = steady_ns();
    const auto& p = truth.pose.pose.position; const auto& q = truth.pose.pose.orientation;
    frame_.truth_pose = {p.x, p.y, p.z, q.x, q.y, q.z, q.w};
    const auto& linear = truth.twist.twist.linear; const auto& angular = truth.twist.twist.angular;
    frame_.truth_twist = {linear.x, linear.y, linear.z, angular.x, angular.y, angular.z};
    if (!record()) return;
    const auto previous_stamp = truth_previous_epoch_ns_[robot];
    const auto& previous = truth_previous_pose_[robot];
    bool rest = aborting_ && previous_stamp >= 0 && stamp - previous_stamp == 2'000'000 &&
      std::isfinite(truth.twist.twist.linear.x) && std::isfinite(truth.twist.twist.angular.z) &&
      std::abs(truth.twist.twist.linear.x) <= 0.001 && std::abs(truth.twist.twist.angular.z) <= 0.001;
    double displacement_sq = 0, dot = 0, norm_sq = 0;
    for (std::size_t i = 0; i < 7; ++i) rest = rest && std::isfinite(frame_.truth_pose[i]);
    for (std::size_t i = 0; i < 3; ++i) displacement_sq += std::pow(frame_.truth_pose[i] - previous[i], 2);
    for (std::size_t i = 3; i < 7; ++i) {
      dot += frame_.truth_pose[i] * previous[i]; norm_sq += frame_.truth_pose[i] * frame_.truth_pose[i];
    }
    rest = rest && std::abs(std::sqrt(norm_sq) - 1.0) <= 1e-8 &&
      std::sqrt(displacement_sq) / 0.002 <= 0.001 &&
      2 * std::acos(std::clamp(std::abs(dot), 0.0, 1.0)) / 0.002 <= 0.001;
    if (!rest) fault_rest_since_ns_[robot] = -1;
    else if (fault_rest_since_ns_[robot] < 0) fault_rest_since_ns_[robot] = stamp;
    truth_previous_epoch_ns_[robot] = stamp; truth_previous_pose_[robot] = frame_.truth_pose;
    if (aborting_ && fault_rest_since_ns_[0] >= 0 && fault_rest_since_ns_[1] >= 0 &&
        std::abs(truth_previous_epoch_ns_[0] - truth_previous_epoch_ns_[1]) <= 2'000'000 &&
        truth_previous_epoch_ns_[0] - fault_rest_since_ns_[0] >= 100'000'000 &&
        truth_previous_epoch_ns_[1] - fault_rest_since_ns_[1] >= 100'000'000) {
      abort_rest_observed_ = true; finished_epoch_ns_ = stamp; finished_steady_ns_ = steady_ns(); done_ = true;
    }
  }

  void receive_sample(std::size_t robot, const Sample& sample) {
    if ((!enabled_ && !aborting_) || !announced_) return;
    const auto receipt = steady_ns();
    frame_.kind = FrameKind::SampleReceived; frame_.fleet[0] = sample;
    frame_.robot_id = static_cast<std::uint32_t>(robot); frame_.receipt_steady_ns = receipt;
    if (!record()) return;
    if (sample.c01_abort) {
      c01_abort_seen_ = true; c01_abort_code_ = sample.c01_abort_code; c01_abort_epoch_ns_ = sample.c01_abort_epoch_ns;
      fault("C01_abort_physics_monitor"); return;
    }
    if (aborting_) return;
    if (sample.robot_id != robot) { fault("plant_topic_robot_identity_mismatch"); return; }
    if (terminal_pending_) { fault("C01_terminal_ack_missing_before_next_or_duplicate_source"); return; }
    const auto inserted = reader_.add(sample, identity_);
    if (inserted == Insert::Refused) { fault("invalid_or_nonatomic_PRE_NEXT_IIR_source"); return; }
    if (inserted != Insert::Complete) return;
    const auto& fleet = reader_.complete();
    const auto source = epoch(fleet[0].header.stamp);
    if (receipt < fleet[0].source_steady_ns || receipt - fleet[0].source_steady_ns > kPeriodNs) {
      fault("C01_source_receipt_deadline_20ms"); return;
    }
    observation_message_.header.stamp = fleet[0].header.stamp;
    for (std::size_t i = 0; i < kFleet; ++i) {
      std::copy(fleet[i].state.begin(), fleet[i].state.end(), observation_message_.states.begin() + i * 5);
      observation_message_.plants[i] = fleet[i];
    }
    observation_->publish(observation_message_);
    frame_.kind = FrameKind::Fleet; frame_.fleet = fleet; frame_.stamp_ns = source;
    frame_.receipt_steady_ns = receipt; if (!record()) return;
    if (!pulse_sent_ && (std::abs(fleet[0].state[3]) > 0.001 || std::abs(fleet[0].state[4]) > 0.001 ||
                        std::abs(fleet[1].state[3]) > 0.001 || std::abs(fleet[1].state[4]) > 0.001)) {
      fault("C01_first_admitted_source_not_at_original_rest"); return;
    }
    for (std::size_t i = 0; i < kFleet; ++i) {
      auto& request = requests_[i]; auto& command = request.command;
      request.calibration_session_id = identity_.session_id; request.profile_id = identity_.profile_id;
      request.active_robot_id = identity_.active_robot; request.axis = identity_.axis; request.signed_pulse = identity_.signed_pulse;
      command.header.stamp = fleet[i].header.stamp;
      command.sequence = static_cast<std::uint64_t>(source / kPeriodNs + 1);
      command.source_epoch_ns = command.source_plant_epoch_ns = source;
      command.receipt_ns = get_clock()->now().nanoseconds(); command.receipt_steady_ns = receipt;
      command.not_before_ns = command.not_after_ns = source; command.hold_until_ns = source + kPeriodNs;
      if (c02_) {
        const auto intent = amr_interfaces::calibration_profile::c02_intent(
          identity_.axis, identity_.signed_pulse, transition_, profile_issued_, i == identity_.active_robot);
        command.brake = intent.brake; command.acceleration = intent.net;
      } else {
        command.brake = pulse_sent_ || i != identity_.active_robot;
        command.acceleration = {}; if (!command.brake) command.acceleration[identity_.axis] = identity_.signed_pulse;
      }
      command.raw_control = command.brake ? std::array<double, 2>{} :
        amr_control_core::raw_control(fleet[i].state, command.acceleration, amr_control_core::DriveParameters{});
      command.qualified = false; command.history_epoch = -1; command.execution_scope = Net::CAL_ONLY;
      command.plant_model_version = identity_.model_version; command.plant_session_generation = fleet[i].session_generation;
      command.source_memory_phase = Sample::PRE_NEXT_IIR;
      command.source_memory_last_force_epoch_ns = fleet[i].memory_last_force_epoch_ns;
      command.source_motor_memory_pre_nm = fleet[i].motor_memory_pre_nm;
      command.calibration_session_id = identity_.session_id; command.calibration_profile_id = identity_.profile_id;
      command.publish_ns = get_clock()->now().nanoseconds(); command.publish_steady_ns = steady_ns();
      if (command.publish_steady_ns - fleet[0].source_steady_ns > kPeriodNs) { fault("C01_publish_deadline_20ms"); return; }
      commands_[i]->publish(request);
      frame_.kind = FrameKind::Command; frame_.request = request; frame_.robot_id = static_cast<std::uint32_t>(i);
      frame_.publish_return_steady_ns = steady_ns(); if (!record()) return;
      if (frame_.publish_return_steady_ns - fleet[0].source_steady_ns > kPeriodNs) { fault("C01_publish_return_deadline_20ms"); return; }
    }
    if (c02_ && profile_issued_ < amr_interfaces::calibration_profile::kProfileHolds) {
      profile_sources_[profile_issued_] = fleet; profile_requests_[profile_issued_] = requests_;
      ++profile_issued_;
    }
    if (!pulse_sent_) { pulse_sources_ = fleet; pulse_requests_ = requests_; pulse_epoch_ns_ = source; pulse_sent_ = true; }
    if (hold_received_) {
      bool rest = true;
      for (const auto& s : fleet) {
        rest = rest && std::abs(s.state[3]) <= 0.001 && std::abs(s.state[4]) <= 0.001 && s.pose_increment_valid;
        for (double v : s.pose_increment_velocity) rest = rest && std::abs(v) <= 0.001;
      }
      if (!rest) rest_source_since_ns_ = -1;
      else if (rest_source_since_ns_ < 0) rest_source_since_ns_ = source;
      else if (source - rest_source_since_ns_ >= 100'000'000) {
        // Both requests have already passed the original publication checks.
        // Keep ready active until their actual CAL_ONLY brake applies arrive.
        terminal_sources_ = fleet; terminal_requests_ = requests_; terminal_seen_.fill(false);
        terminal_epoch_ns_ = source; terminal_steady_ns_ = fleet[0].source_steady_ns; terminal_pending_ = true;
      }
    }
  }

  void receive_report(std::size_t robot, const Report& report) {
    if (!enabled_ && !aborting_) return;
    frame_.kind = FrameKind::Report; frame_.report = report; frame_.robot_id = static_cast<std::uint32_t>(robot);
    frame_.receipt_steady_ns = steady_ns(); if (!record()) return;
    if (report.c01_abort) {
      c01_abort_seen_ = true; c01_abort_code_ = report.c01_abort_code; c01_abort_epoch_ns_ = report.c01_abort_epoch_ns;
      fault("C01_abort_physics_monitor"); return;
    }
    if (aborting_) return;
    if (report.robot_id != robot || report.physical_fault || report.measurement_gap ||
        report.phase == 3 || report.phase == 5 || (report.phase == 4 && !report.valid)) {
      fault("C01_physical_or_timing_failure"); return;
    }
    if (terminal_pending_ && report.phase == 4 && report.source_epoch_ns == terminal_epoch_ns_) {
      const auto confirmation_steady = steady_ns();
      if (terminal_seen_[robot] || !terminal_brake_ack_matches(report, terminal_requests_[robot], terminal_sources_[robot],
                                                            identity_, confirmation_steady)) {
        fault("C01_terminal_brake_apply_ack_binding_failure"); return;
      }
      terminal_seen_[robot] = true; terminal_ack_steady_ns_[robot] = confirmation_steady;
      if (terminal_seen_[0] && terminal_seen_[1]) {
        const auto completion_steady = steady_ns();
        if (terminal_ack_expired(terminal_steady_ns_, completion_steady)) {
          fault("C01_terminal_brake_apply_ack_deadline_20ms"); return;
        }
        finished_epoch_ns_ = terminal_epoch_ns_; finished_steady_ns_ = completion_steady;
        terminal_ack_complete_ = true; terminal_pending_ = false; done_ = true;
      }
      return;
    }
    if (c02_ && robot == identity_.active_robot && report.phase == 4 && profile_issued_ == 11 && transition_ == 3 &&
        report.source_epoch_ns == epoch(profile_sources_[10][robot].header.stamp)) {
      if (transition_brake_ack_ || !terminal_brake_ack_matches(report, profile_requests_[10][robot],
          profile_sources_[10][robot], identity_, frame_.receipt_steady_ns)) {
        fault("C02_transition_brake_ack_binding_failure"); return;
      }
      transition_brake_ack_ = true; hold_received_ = profile_received_ == 10;
      return;
    }
    if (c02_ && report.phase == 2 && robot == identity_.active_robot) {
      std::size_t index = profile_issued_;
      for (std::size_t k = 0; k < profile_issued_; ++k)
        if (epoch(profile_sources_[k][robot].header.stamp) == report.source_epoch_ns) { index = k; break; }
      if (index == profile_issued_ || profile_seen_[index] ||
          !report_matches(report, profile_requests_[index][robot], profile_sources_[index][robot])) {
        fault("C02_actual_apply_hold_memory_binding_failure"); return;
      }
      profile_seen_[index] = true; ++profile_received_;
      for (std::size_t k = 0; k < 2; ++k) maximum_net_error_[k] = std::max(maximum_net_error_[k], report.maximum_net_error[k]);
      hold_received_ = profile_received_ == (transition_ == 3 ? 10 : 11) && (transition_ != 3 || transition_brake_ack_);
      return;
    }
    if (!c02_ && report.phase == 2 && robot == identity_.active_robot) {
      if (!pulse_sent_ || hold_received_ || !report_matches(report, pulse_requests_[robot], pulse_sources_[robot])) {
        fault("C01_actual_apply_hold_memory_binding_failure"); return;
      }
      hold_received_ = true; maximum_net_error_ = report.maximum_net_error;
    }
  }

  void write_loop() {
    Frame frame; reserve_frame(frame);
    while (true) {
      if (!queue_->pop(frame)) {
        if (writer_stop_.load(std::memory_order_acquire)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1)); continue;
      }
      Json row{{"scope", "calibration_only"}, {"receipt_steady_ns", frame.receipt_steady_ns}};
      if (frame.kind == FrameKind::SampleReceived)
        row.update({{"kind", "plant_sample_received"}, {"topic_robot_id", frame.robot_id}, {"sample", sample_json(frame.fleet[0])}});
      else if (frame.kind == FrameKind::Fleet)
        row.update({{"kind", "calibration_observation"}, {"stamp_ns", frame.stamp_ns},
          {"plants", {sample_json(frame.fleet[0]), sample_json(frame.fleet[1])}}});
      else if (frame.kind == FrameKind::Command) {
        row.update(command_json(frame.request)); row["kind"] = "calibration_command";
        row["robot_id"] = frame.robot_id; row["publish_return_steady_ns"] = frame.publish_return_steady_ns;
      } else if (frame.kind == FrameKind::Report) {
        row.update(report_json(frame.report)); row["kind"] = "execution_report";
        row["original_control_contract_status"] = "not_granted_cal_only";
      } else if (frame.kind == FrameKind::Truth)
        row.update({{"kind", "ground_truth"}, {"robot_id", frame.robot_id}, {"stamp_ns", frame.stamp_ns},
                    {"pose_se3", frame.truth_pose}, {"available_odom_twist", frame.truth_twist}});
      else if (frame.kind == FrameKind::Lifecycle)
        row.update({{"kind", "collector_lifecycle"}, {"action", frame.reason.data()}, {"stamp_ns", frame.stamp_ns},
          {"precondition_timeout_ns", kPreconditionNs}, {"outer_wall_timeout_ns", kOuterWallNs}});
      else row.update({{"kind", "calibration_fault"}, {"reason", frame.reason.data()}});
      stream_ << row.dump() << '\n';
      if (!stream_) { writer_failed_.store(true, std::memory_order_release); break; }
    }
    stream_.flush(); if (!stream_) writer_failed_.store(true, std::memory_order_release);
  }

  Json config_;
  Identity identity_;
  FleetReader reader_;
  Frame frame_;
  std::unique_ptr<TraceQueue> queue_;
  std::ofstream stream_;
  std::thread writer_;
  std::atomic<bool> writer_stop_{false}, writer_failed_{false}, closing_{false};
  std::string output_, fault_reason_;
  bool enabled_ = false, announced_ = false, done_ = false, pulse_sent_ = false, hold_received_ = false;
  bool terminal_pending_ = false, terminal_ack_complete_ = false;
  bool c02_ = false, transition_brake_ack_ = false;
  std::uint8_t transition_ = 0;
  std::size_t profile_issued_ = 0, profile_received_ = 0;
  std::array<bool, 11> profile_seen_{};
  std::array<std::array<Sample, kFleet>, 11> profile_sources_{};
  std::array<std::array<Command, kFleet>, 11> profile_requests_{};
  std::int64_t terminal_epoch_ns_ = -1, terminal_steady_ns_ = -1;
  std::array<bool, kFleet> terminal_seen_{};
  std::array<std::int64_t, kFleet> terminal_ack_steady_ns_{{-1, -1}};
  std::array<Sample, kFleet> terminal_sources_{};
  std::array<Command, kFleet> terminal_requests_{};
  std::int64_t first_physics_ns_ = -1, pulse_epoch_ns_ = -1, rest_source_since_ns_ = -1;
  std::int64_t activation_epoch_ns_ = -1, activation_steady_ns_ = -1, finished_epoch_ns_ = -1, finished_steady_ns_ = -1;
  std::int64_t shutdown_epoch_ns_ = -1, shutdown_steady_ns_ = -1, c01_abort_epoch_ns_ = -1;
  std::int32_t c01_abort_code_ = 0;
  bool c01_abort_seen_ = false;
  bool aborting_ = false, abort_rest_observed_ = false;
  std::int64_t abort_started_epoch_ns_ = -1, abort_started_steady_ns_ = -1;
  std::array<std::int64_t, kFleet> truth_previous_epoch_ns_{{-1, -1}}, fault_rest_since_ns_{{-1, -1}};
  std::array<std::array<double, 7>, kFleet> truth_previous_pose_{};
  std::array<double, 2> maximum_net_error_{};
  std::array<Sample, kFleet> pulse_sources_{};
  std::array<Command, kFleet> requests_{}, pulse_requests_{};
  Observation observation_message_;
  rclcpp::Publisher<Observation>::SharedPtr observation_;
  std::array<rclcpp::Publisher<Command>::SharedPtr, kFleet> commands_;
  std::array<rclcpp::Publisher<Net>::SharedPtr, kFleet> emergency_;
  std::array<rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr, kFleet> ready_;
  std::array<rclcpp::Subscription<Sample>::SharedPtr, kFleet> samples_;
  std::array<rclcpp::Subscription<Report>::SharedPtr, kFleet> reports_;
  std::array<rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr, kFleet> truths_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace distributed_controller::calibration

int main(int argc, char** argv) {
  namespace cal = distributed_controller::calibration;
  rclcpp::init(argc, argv, rclcpp::InitOptions{}, rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT, cal::signal_stop); std::signal(SIGTERM, cal::signal_stop);
  int status = 2;
  auto node = std::make_shared<cal::MotorCalibrationNode>();
  try {
    node->trigger_transition(lifecycle_msgs::msg::Transition::TRANSITION_CONFIGURE);
    if (node->get_current_state().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE)
      throw std::runtime_error("Calibration configure failed");
    node->trigger_transition(lifecycle_msgs::msg::Transition::TRANSITION_ACTIVATE);
    rclcpp::executors::SingleThreadedExecutor executor; executor.add_node(node->get_node_base_interface());
    while (rclcpp::ok() && !cal::stop_requested.load() && !node->finished()) executor.spin_once(std::chrono::milliseconds(2));
    node->shutdown_safely(); status = node->exit_status(); executor.remove_node(node->get_node_base_interface());
  } catch (const std::exception& error) { RCLCPP_ERROR(node->get_logger(), "%s", error.what()); node->shutdown_safely(); }
  node.reset(); if (rclcpp::ok()) rclcpp::shutdown(); return status;
}
