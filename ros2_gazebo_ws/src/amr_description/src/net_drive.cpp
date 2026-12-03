// Gazebo Classic wheel-torque plant and an explicitly timed shared physics gate.
#include "amr_description/execution_guard.hpp"
#include "amr_description/motor_memory.hpp"
#include "amr_description/calibration_geometry_guard.hpp"
#include <amr_interfaces/main_actuator_metadata.hpp>
#include <amr_interfaces/fleet_planner_token.hpp>
#include <amr_interfaces/diagnostic_execution.hpp>
#include <amr_interfaces/calibration_profile.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

#include <amr_interfaces/msg/execution_report.hpp>
#include <amr_description/lockstep.hpp>
#include <std_msgs/msg/int64.hpp>
#include <amr_interfaces/msg/calibration_command.hpp>
#include <amr_interfaces/msg/net_command.hpp>
#include <amr_interfaces/msg/plant_sample.hpp>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>

namespace safe_amr {
using Steady = std::chrono::steady_clock;
using Command = amr_interfaces::msg::NetCommand;
using ExecutionReport = amr_interfaces::msg::ExecutionReport;
using PlantSample = amr_interfaces::msg::PlantSample;
using CalibrationCommand = amr_interfaces::msg::CalibrationCommand;
namespace main_metadata = amr_interfaces::main_metadata;
namespace fleet_planner = amr_interfaces::fleet_planner;
namespace diagnostic = amr_interfaces::diagnostic_execution;
constexpr std::size_t kMaxFleet = 8;
constexpr std::size_t kSourceTimestampCapacity = 128;
constexpr std::int64_t kPeriodNs = 20'000'000;
constexpr double kDeadlineS = 0.02;
static std::int64_t steady_ns(Steady::time_point value) noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(value.time_since_epoch()).count();
}
static std::int64_t stamp_ns(const builtin_interfaces::msg::Time& stamp) noexcept {
  return static_cast<std::int64_t>(stamp.sec) * 1'000'000'000 + stamp.nanosec;
}
struct JsonNumber { double value; };
static std::ostream& operator<<(std::ostream& stream, JsonNumber number) {
  if (std::isfinite(number.value)) stream << number.value;
  else stream << "null";
  return stream;
}
static execution::Timing command_timing(const Command& command) noexcept {
  return {command.sequence, stamp_ns(command.header.stamp), command.source_epoch_ns,
          command.not_before_ns, command.not_after_ns, command.hold_until_ns,
          command.qualified, command.brake};
}

class NetDrive;
struct SharedPhysicsGate {
  std::mutex mutex;
  std::condition_variable changed;
  std::array<NetDrive*, kMaxFleet> drives{};
  std::array<bool, kMaxFleet> ready{}, reset_seen{};
  std::array<fleet_planner::CommandView, kMaxFleet> planner_commands{};
  std::array<diagnostic::View, kMaxFleet> diagnostic_commands{};
  std::size_t count = 2;
  std::int64_t last_epoch_ns = -1;
  bool started = false, fault = false, observation_ready = false;
  double last_wait_s = 0.0;
  std::uint64_t deadlines = 0;
  bool original_source20ms_gate_passed = false;
  std::ofstream lockstep_trace;
  std::int64_t completed_epoch_ns = -1;
  calibration::GeometryGuardLatch c01_geometry_guard;
  std::int64_t last_c01_sample_epoch_ns = -1, last_c01_force_check_epoch_ns = -1;
  bool all_registered() const noexcept;
  bool all_ready() const noexcept;
  bool all_settled() const noexcept;
  void run(std::int64_t epoch_ns);
  void record_lockstep_release(std::int64_t epoch_ns);
  void halt_lockstep(std::int64_t epoch_ns, const char* reason);
  void set_ready(std::size_t id, bool value);
  void reset_fault_if_ready();
  void set_observation_ready(bool value) {
    std::lock_guard<std::mutex> lock(mutex);
    observation_ready = value;
    reset_fault_if_ready();
    changed.notify_all();
  }
  void physical_brake(std::int64_t epoch_ns, int code, const char* reason);
  void calibration_sample_guard(std::int64_t epoch_ns);
  void calibration_force_guard(std::int64_t epoch_ns);
  void calibration_abort(std::int64_t epoch_ns, calibration::AbortCode code);
  void calibration_commit_guard(const calibration::GuardDecision& decision);
};

static std::mutex registry_mutex;
static std::map<const gazebo::physics::World*, std::weak_ptr<SharedPhysicsGate>> gate_registry;

class NetDrive final : public gazebo::ModelPlugin {
public:
  ~NetDrive() override {
    update_.reset();
    if (gate_) {
      std::lock_guard<std::mutex> lock(gate_->mutex);
      if (gate_->drives[id_] == this) gate_->drives[id_] = nullptr;
      gate_->ready[id_] = false;
      gate_->changed.notify_all();
    }
    if (trace_) trace_.flush();
    if (report_trace_) report_trace_.flush();
  }

  void Load(gazebo::physics::ModelPtr model, sdf::ElementPtr sdf) override {
    model_ = std::move(model);
    world_ = model_->GetWorld();
    node_ = gazebo_ros::Node::Get(sdf);
    base_ = model_->GetLink("base_link");
    left_ = model_->GetJoint("left_wheel_joint");
    right_ = model_->GetJoint("right_wheel_joint");
    if (!base_ || !left_ || !right_) throw std::runtime_error("Invalid physical AMR links or wheel joints");
    name_ = model_->GetName();
    id_ = static_cast<std::size_t>(sdf->Get<int>("robot_id", 0).first);
    count_ = static_cast<std::size_t>(sdf->Get<int>("fleet_count", 2).first);
    synchronous_ = sdf->Get<bool>("synchronous_control", false).first;
    lag_ = sdf->Get<double>("motor_time_constant", 0.02).first;
    delay_ = sdf->Get<double>("execution_delay", 0.0).first;
    timeout_ = sdf->Get<double>("command_timeout", 0.12).first;
    radius_ = sdf->Get<double>("wheel_radius", 0.12).first;
    separation_ = sdf->Get<double>("wheel_separation", 0.48).first;
    calibration_only_ = sdf->Get<bool>("calibration_only", false).first;
    diagnostic_execution_ = sdf->Get<bool>("diagnostic_execution", false).first;
    clock_mode_ = sdf->Get<std::string>("clock_mode", "source_deadline").first;
    if (clock_mode_ != "source_deadline" && clock_mode_ != "lockstep")
      throw std::runtime_error("Unknown physical clock contract");
    if (clock_mode_ == "lockstep" && (!diagnostic_execution_ || !synchronous_))
      throw std::runtime_error("Lockstep requires the shared same-source execution entry");
    if (diagnostic_execution_ && (!synchronous_ || calibration_only_))
      throw std::runtime_error("Diagnostic execution requires the explicit MAIN synchronous physical task");
    plant_model_version_ = sdf->Get<std::uint64_t>("plant_model_version", 0).first;
    calibration_session_id_ = sdf->Get<std::string>("calibration_session_id", "").first;
    calibration_profile_id_ = sdf->Get<std::string>("calibration_profile_id", "").first;
    calibration_active_robot_ = sdf->Get<int>("calibration_active_robot", -1).first;
    calibration_axis_ = sdf->Get<int>("calibration_axis", -1).first;
    calibration_pulse_ = sdf->Get<double>("calibration_pulse", 0.0).first;
    calibration_kind_ = sdf->Get<int>("calibration_kind", 1).first;
    calibration_transition_ = sdf->Get<int>("calibration_transition", 0).first;
    if (id_ >= count_ || !count_ || count_ > kMaxFleet || !std::isfinite(lag_) ||
        !std::isfinite(delay_) || !std::isfinite(timeout_) || lag_ < 0 || delay_ < 0 ||
        timeout_ < 0.02 || delay_ >= timeout_ || !std::isfinite(radius_) || !std::isfinite(separation_) ||
        radius_ <= 0 || separation_ <= 0 ||
        (synchronous_ && delay_ != 0)) {
      throw std::runtime_error("Invalid drive dimensions, lag, delay or native execution protocol");
    }
    if (calibration_only_ && (!synchronous_ || count_ != 2 || delay_ != 0.0 || lag_ != 0.02 ||
        timeout_ != 0.12 || radius_ != 0.12 || separation_ != 0.48 ||
        calibration_active_robot_ < 0 || calibration_active_robot_ >= 2 ||
        calibration_axis_ < 0 || calibration_axis_ > 1 ||
        (calibration_kind_ == 1 ? calibration_transition_ != 0 || !calibration::c01_pulse(static_cast<std::uint8_t>(calibration_axis_), calibration_pulse_) :
         calibration_kind_ != 2 || calibration_transition_ < 0 || calibration_transition_ > 3 || !amr_interfaces::calibration_profile::valid_c02(
           static_cast<std::uint8_t>(calibration_axis_), calibration_pulse_, static_cast<std::uint8_t>(calibration_transition_))) ||
        plant_model_version_ == 0 || calibration_session_id_.empty() ||
        calibration_profile_id_.empty() || calibration_profile_id_.size() > 192 ||
        calibration_profile_id_.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-/.") != std::string::npos)) {
      throw std::runtime_error("C01 calibration requires its fixed physical model and explicit session/profile");
    }
    effort_l_ = left_->GetEffortLimit(0);
    effort_r_ = right_->GetEffortLimit(0);
    velocity_l_ = left_->GetVelocityLimit(0);
    velocity_r_ = right_->GetVelocityLimit(0);
    if (!std::isfinite(effort_l_) || !std::isfinite(effort_r_) || effort_l_ <= 0 || effort_r_ <= 0) {
      throw std::runtime_error("Wheel effort limits must be finite and positive");
    }
    if (calibration_only_ && (effort_l_ != 20.0 || effort_r_ != 20.0))
      throw std::runtime_error("C01 cannot change the original20Nm wheel effort domain");
    // Include actual wheel masses and lumped fixed links in the assembled plant.
    mass_ = inertia_ = 0;
    const auto base_pose = base_->WorldPose();
    const auto yaw_axis = base_pose.Rot().RotateVector(ignition::math::Vector3d::UnitZ);
    for (const auto& link : model_->GetLinks()) {
      const double mass = link->GetInertial()->Mass();
      const auto displacement = link->WorldCoGPose().Pos() - base_pose.Pos();
      const auto tensor = link->WorldInertiaMatrix();
      const double along = displacement.Dot(yaw_axis);
      mass_ += mass;
      inertia_ += yaw_axis.Dot(tensor * yaw_axis) + mass * (displacement.SquaredLength() - along * along);
    }
    if (!(mass_ > 0 && inertia_ > 0) || !std::isfinite(mass_) || !std::isfinite(inertia_)) {
      throw std::runtime_error("The assembled AMR has invalid mass or yaw inertia");
    }
    left_->SetProvideFeedback(true);
    right_->SetProvideFeedback(true);
    world_->Physics()->GetContactManager()->SetNeverDropContacts(true);
    const auto trace_directory = sdf->Get<std::string>("trace_directory", "").first;
    if (!trace_directory.empty()) open_traces(trace_directory);
    const auto receive = [this](Command::ConstSharedPtr command) { receive_command(*command); };
    command_sub_ = node_->create_subscription<Command>("net_command", rclcpp::QoS(1).reliable(), receive);
    emergency_sub_ = node_->create_subscription<Command>("emergency_stop", rclcpp::QoS(128).reliable(), receive);
    if (calibration_only_)
      calibration_sub_ = node_->create_subscription<CalibrationCommand>(
        "calibration_command", rclcpp::QoS(128).reliable(),
        [this](CalibrationCommand::ConstSharedPtr command) { receive_calibration(*command); });
    plants_ = node_->create_publisher<PlantSample>("plant_sample", rclcpp::QoS(128).reliable());
    plant_sample_.header.frame_id = published_plant_.header.frame_id = "world";

    plant_sample_.calibration_session_id.reserve(32); published_plant_.calibration_session_id.reserve(32);
    plant_sample_.calibration_profile_id.reserve(192); published_plant_.calibration_profile_id.reserve(192);
    const auto source_qos = synchronous_ && diagnostic_execution_ ?
      rclcpp::QoS(128).reliable() : rclcpp::QoS(rclcpp::SensorDataQoS());
    odom_ = node_->create_publisher<nav_msgs::msg::Odometry>("odom", source_qos);
    truth_ = node_->create_publisher<nav_msgs::msg::Odometry>("ground_truth", rclcpp::SensorDataQoS());
    joints_ = node_->create_publisher<sensor_msgs::msg::JointState>("joint_states", 5);
    metrics_ = node_->create_publisher<std_msgs::msg::String>("execution_metrics", 100);
    reports_ = node_->create_publisher<ExecutionReport>("execution_report", rclcpp::QoS(128).reliable());
    if (synchronous_) {
      {
        std::lock_guard<std::mutex> registry_lock(registry_mutex);
        auto& weak = gate_registry[world_.get()];
        gate_ = weak.lock();
        if (!gate_) { gate_ = std::make_shared<SharedPhysicsGate>(); gate_->count = count_; weak = gate_; }
      }
      {
        std::lock_guard<std::mutex> lock(gate_->mutex);
        if (gate_->count != count_ || gate_->drives[id_]) throw std::runtime_error("Duplicate or inconsistent synchronous fleet");
        for (const auto* drive : gate_->drives)
          if (drive && (calibration_only_ || drive->calibration_only_) && drive->calibration_only_ != calibration_only_)
            throw std::runtime_error("CAL_ONLY requires an independent homogeneous physical fleet");
        if (clock_mode_ == "lockstep" && id_ == 0 && !trace_directory.empty()) {
          const auto path = std::filesystem::path(trace_directory) / "lockstep.jsonl";
          if (std::filesystem::exists(path)) throw std::runtime_error("Lockstep record already exists");
          gate_->lockstep_trace.open(path);
          gate_->lockstep_trace.precision(17);
          if (!gate_->lockstep_trace) throw std::runtime_error("Cannot record lockstep cycles");
        }
        gate_->drives[id_] = this;
      }
      for (std::size_t i = 0; i < count_; ++i) {
        ready_subs_[i] = node_->create_subscription<std_msgs::msg::Bool>(
          "/amr_" + std::to_string(i) + "/ready", rclcpp::QoS(128).reliable().transient_local(),
          [weak = std::weak_ptr<SharedPhysicsGate>(gate_), i](std_msgs::msg::Bool::ConstSharedPtr message) {
            if (const auto gate = weak.lock()) gate->set_ready(i, message->data);
          });
      }
      if (diagnostic_execution_ && id_ == 0) {
        if (clock_mode_ == "lockstep") {
          epoch_complete_sub_ = node_->create_subscription<std_msgs::msg::Int64>(
            "/fleet/control_epoch_complete", rclcpp::QoS(1).reliable().transient_local(),
            [weak = std::weak_ptr<SharedPhysicsGate>(gate_)](std_msgs::msg::Int64::ConstSharedPtr message) {
              if (auto gate = weak.lock()) {
                std::lock_guard<std::mutex> lock(gate->mutex);
                gate->completed_epoch_ns = message->data;
                gate->changed.notify_all();
              }
            });
        }
        observation_ready_sub_ = node_->create_subscription<std_msgs::msg::Bool>(
          "/fleet/observation_ready", rclcpp::QoS(1).reliable().transient_local(),
          [weak = std::weak_ptr<SharedPhysicsGate>(gate_)](std_msgs::msg::Bool::ConstSharedPtr message) {
            if (const auto gate = weak.lock()) gate->set_observation_ready(message->data);
          });
      }
    }
    update_ = gazebo::event::Events::ConnectWorldUpdateBegin(
      std::bind(&NetDrive::update, this, std::placeholders::_1));
  }

private:
  friend struct SharedPhysicsGate;
  struct QueuedEmergency { Command command; Steady::time_point wall; std::int64_t receipt_ns; };
  std::int64_t source_timestamp(std::int64_t epoch_ns) const noexcept {
    return source_timestamps_.lookup(epoch_ns);
  }

  void open_traces(const std::string& directory) {
    std::filesystem::create_directories(directory);
    const auto physics_path = std::filesystem::path(directory) / (name_ + "_physics.csv");
    const auto report_path = std::filesystem::path(directory) / (name_ + "_execution.jsonl");
    if (std::filesystem::exists(physics_path) || std::filesystem::exists(report_path)) {
      throw std::runtime_error("Refusing to overwrite physical execution evidence");
    }
    trace_.open(physics_path); report_trace_.open(report_path);
    if (!trace_ || !report_trace_) throw std::runtime_error("Cannot open native physics evidence");
    // Original numeric columns remain an unchanged prefix for historical readers.
    trace_ << "stamp_ns,x,y,z,qx,qy,qz,qw,v,omega,vx,vy,vz,wx,wy,wz,"
      << "a,alpha,raw_v,raw_w,ref_v,ref_w,torque_l,torque_r,"
      << "command_stamp_ns,watchdog,brake,integrating,receipt_ns,applied_ns,"
      << "sequence,source_epoch_ns,publish_ns,planned_apply_ns,hold_until_ns,hold_end_ns,"
      << "controller_raw_v,controller_raw_w,requested_net_a,requested_net_alpha,"
      << "measured_a,measured_alpha,net_error_a,net_error_alpha,"
      << "measured_interval_source_ns,measured_requested_a,measured_requested_alpha,"
      << "requested_torque_l,requested_torque_r,motor_torque_l,motor_torque_r,"
      << "joint_torque_l,joint_torque_r,reaction_torque_l,reaction_torque_r,"
      << "effort_limit_l,effort_limit_r,wheel_velocity_l,wheel_velocity_r,"
      << "wheel_velocity_limit_l,wheel_velocity_limit_r,slip_l,slip_r,"
      << "raw_saturated_v,raw_saturated_w,wheel_saturated_l,wheel_saturated_r,"
      << "ground_contacts,body_contacts,peer_contacts,wall_contacts,roll,pitch,"
      << "synchronous_control,barrier_wait_s,barrier_deadlines,fault_code,rejected_commands,"
      << "assembled_mass,assembled_yaw_inertia,physics_steady_ns,source_steady_ns,"
      << "command_receipt_steady_ns,command_publish_steady_ns,apply_steady_ns,hold_end_steady_ns,"
      << "left_ground_support,right_ground_support,startup_rest,startup_stable_ns,startup_admitted,"
      << "startup_admission_ns,startup_stable_at_admission_ns,startup_first_physics_ns,startup_elapsed_ns,task_elapsed_ns,"
      << "rim_velocity_l,rim_velocity_r,"
      << "startup_motion_schema_version,startup_motion_valid,startup_motion_previous_stamp_ns,startup_motion_dt_ns,"
      << "startup_motion_vx,startup_motion_vy,startup_motion_vz,startup_motion_wx,startup_motion_wy,startup_motion_wz,"
      << "raw_relative_vx,raw_relative_vy,raw_relative_vz,raw_relative_wx,raw_relative_wy,raw_relative_wz,"
      << "startup_raw_velocity_finite,startup_quaternion_unit,"
      << "plant_sample_schema_version,memory_phase,memory_valid,memory_last_force_epoch_ns,next_force_epoch_ns,next_force_dt_ns,"
      << "motor_memory_pre_l,motor_memory_pre_r,last_desired_torque_l,last_desired_torque_r,last_joint_torque_l,last_joint_torque_r,"
      << "plant_session_generation,plant_model_version,execution_scope,original_qualified,calibration_session_id,calibration_profile_id,"
      << "source_apply_memory_bound,apply_memory_last_force_epoch_ns,apply_motor_memory_pre_l,apply_motor_memory_pre_r,"
      << "independent_gain_supported,pointwise_supported,finite_supported,"
      << "c01_guard_schema_version,c01_guard_epoch_ns,c01_guard_common_sample,c01_guard_valid,"
      << "c01_guard_pair_projection_lower_m,c01_guard_wall0_lower_m,c01_guard_wall1_lower_m,"
      << "c01_guard_tilt0_padding_m,c01_guard_tilt1_padding_m,c01_abort,c01_abort_code,c01_abort_epoch_ns,"
      << "actuator_metadata_schema_version,reference_pre_phase,reference_pre_valid,reference_pre_epoch_ns,servo_reference_pre_v,servo_reference_pre_w,"
      << "source_actuator_metadata_present,source_actuator_metadata_bound,source_memory_phase,source_reference_pre_valid,source_reference_pre_phase,"
      << "source_reference_pre_epoch_ns,source_servo_reference_pre_v,source_servo_reference_pre_w,source_session_barrier_steady_ns,"
      << "source_last_command_sequence,source_last_command_source_epoch_ns,apply_memory_valid,apply_reference_pre_valid,apply_reference_pre_phase,"
      << "apply_reference_pre_epoch_ns,apply_servo_reference_pre_v,apply_servo_reference_pre_w,apply_servo_reference_initial_v,apply_servo_reference_initial_w,"
      << "source_apply_reference_pre_equal,apply_reference_reset_observed,actuator_model_version_present,main_metadata_binding_code,"
      << "planner_command,planner_identity_schema_version,planner_fleet_count,planner_owner_session_generation,planner_owner_session_barrier_steady_ns,"
      << "planner_job,planner_phase_origin_ns,planner_planning_source_ns,planner_target_activation_ns,planner_valid_until_ns,"
      << "planner_source_steady_ns,planner_enqueued_steady_ns,planner_worker_begin_steady_ns,planner_worker_end_steady_ns,"
      << "planner_result_ready_steady_ns,planner_deadline_steady_ns,planner_configuration_version,"
      << "planner_jointly_ready,planner_gate_checked,planner_gate_accepted,planner_gate_epoch_ns,planner_gate_sequence,planner_gate_code,"
      << "diagnostic_execution,diagnostic_same_epoch_apply,diagnostic_original20ms_gate_passed,diagnostic_source20ms_missed,diagnostic_gate_wall_wait_s,diagnostic_gate_code\n"
      << std::setprecision(17);
    report_trace_ << std::setprecision(17);
  }

  static bool finite_command(const Command& command) noexcept {
    return std::isfinite(command.acceleration[0]) && std::isfinite(command.acceleration[1]) &&
      std::isfinite(command.raw_control[0]) && std::isfinite(command.raw_control[1]);
  }

  void receive_command(const Command& command) {
    const auto wall = Steady::now();
    const auto epoch = physics_epoch_ns_.load(std::memory_order_acquire);
    const bool original_input_finite = finite_command(command) && std::abs(command.acceleration[0]) <= 1.5 + 1e-8 &&
      std::abs(command.acceleration[1]) <= 1.0 + 1e-8 && std::abs(command.raw_control[0]) <= 1.8 + 1e-8 &&
      std::abs(command.raw_control[1]) <= 1.3 + 1e-8 && command.header.frame_id == name_ + "/base_link";
    const bool explicit_diagnostic_packet = !calibration_only_ && diagnostic_execution_ &&
      command.diagnostic_execution && !command.brake;
    const bool finite = explicit_diagnostic_packet ? diagnostic::command_input_domain(command.raw_control,
      command.acceleration, true) && command.header.frame_id == name_ + "/base_link" : original_input_finite;
    const bool scope_valid = command.execution_scope == Command::MAIN && (!calibration_only_ || command.brake);
    const bool planner_transport_valid = calibration_only_ || !command.planner_command || synchronous_;
    const bool diagnostic_match = command.brake || calibration_only_ || command.diagnostic_execution == diagnostic_execution_;
    const bool diagnostic_shape = !calibration_only_ && diagnostic_execution_ && command.diagnostic_execution &&
      synchronous_ && diagnostic::original_synchronous_shape(diagnostic::view(command));
    const bool native_valid = scope_valid && planner_transport_valid && diagnostic_match &&
      (execution::native_contract(command_timing(command)) || diagnostic_shape);
    queue_received(command, wall, epoch, finite, native_valid,
                   !scope_valid ? "motion_requires_explicit_calibration_transport" :
                   !planner_transport_valid ? "planner_requires_original_shared_20ms_source_gate" :
                   !diagnostic_match ? "diagnostic_node_plugin_parameter_mismatch" : nullptr);
  }
  void queue_received(const Command& command, Steady::time_point wall, std::int64_t epoch,
                      bool finite, bool native_valid, const char* explicit_reason = nullptr) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!finite || !native_valid) {
        ++rejected_commands_; rejected_pending_ = true; fault_code_ = 2;
        rejected_command_ = command; rejected_received_ns_ = epoch;
        rejection_reason_ = explicit_reason ? explicit_reason :
          finite ? "invalid_native_execution_contract" : "invalid_net_command";
      } else if (!execution::current_motion_session(command_timing(command), command.publish_steady_ns,
                                                    minimum_motion_publish_steady_ns_.load(std::memory_order_acquire))) {
        ++rejected_commands_;
        stale_command_ = command; stale_wall_ = wall; stale_received_ns_ = epoch; stale_pending_ = true;
      } else if (command.brake && command.execution_scope != Command::CAL_ONLY) {
        // Every emergency keeps its own FIFO receipt epoch.
        if (emergency_queue_.size() < 128) emergency_queue_.push_back({command, wall, epoch});
        else { rejected_pending_ = true; rejected_command_ = command; rejection_reason_ = "emergency_fifo_overflow"; }
      } else {
        pending_ = command; pending_wall_ = wall; pending_received_ns_ = epoch; pending_new_ = true;
      }
    }
    if (gate_) execution::notify_physics_waiter(gate_->mutex, gate_->changed);
  }

  void receive_calibration(const CalibrationCommand& request) {
    const auto wall = Steady::now();
    const auto epoch = physics_epoch_ns_.load(std::memory_order_acquire);
    const auto& command = request.command;
    bool bound = false, c02_schedule_valid = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const double fv = -0.3 * std::tanh(0.25 * published_plant_.state[3] / 0.3);
      const double fw = -0.3 * std::tanh(0.2 * published_plant_.state[4] / 0.3);
      const std::array<double, 2> nominal_raw{command.acceleration[0] - fv, command.acceleration[1] - fw};
      bound = published_plant_.memory_valid && command.source_plant_epoch_ns == stamp_ns(published_plant_.header.stamp) &&
        command.source_epoch_ns == command.source_plant_epoch_ns &&
        command.plant_model_version == published_plant_.plant_model_version &&
        command.plant_session_generation == published_plant_.session_generation &&
        command.source_memory_phase == PlantSample::PRE_NEXT_IIR &&
        command.source_memory_last_force_epoch_ns == published_plant_.memory_last_force_epoch_ns &&
        command.source_motor_memory_pre_nm == published_plant_.motor_memory_pre_nm &&
        (command.brake || command.raw_control == nominal_raw) &&
        command.publish_steady_ns >= published_plant_.source_steady_ns &&
        execution::within_deadline(published_plant_.source_steady_ns, command.publish_steady_ns);
      c02_schedule_valid = c02_schedule_.permits(command.source_epoch_ns, request.axis, request.signed_pulse,
        static_cast<std::uint8_t>(calibration_transition_), static_cast<int>(id_) == calibration_active_robot_,
        command.brake, command.acceleration);
    }
    const bool inactive_or_stopping = static_cast<int>(id_) != calibration_active_robot_ || command.brake;
    const bool valid = calibration_only_ && !c01_abort_latched_.load(std::memory_order_acquire) &&
      command.execution_scope == Command::CAL_ONLY && !command.qualified &&
      command.history_epoch == -1 && request.calibration_session_id == calibration_session_id_ &&
      request.profile_id == calibration_profile_id_ && command.calibration_session_id == request.calibration_session_id &&
      command.calibration_profile_id == request.profile_id && request.active_robot_id == static_cast<std::uint32_t>(calibration_active_robot_) &&
      request.axis == static_cast<std::uint8_t>(calibration_axis_) && request.signed_pulse == calibration_pulse_ &&
      calibration::calibration_timing(command_timing(command)) && bound &&
      (calibration_kind_ == 1 ?
       calibration::c01_intent(request.axis, request.signed_pulse, inactive_or_stopping, command.brake, command.acceleration) :
       c02_schedule_valid) &&
      (!command.brake || command.raw_control == std::array<double, 2>{}) &&
      (calibration_kind_ == 2 || !calibration_pulse_applied_.load(std::memory_order_acquire) || command.brake);
    const bool finite = finite_command(command) && std::abs(command.acceleration[0]) <= 1.5 + 1e-8 &&
      std::abs(command.acceleration[1]) <= 1.0 + 1e-8 && std::abs(command.raw_control[0]) <= 1.8 + 1e-8 &&
      std::abs(command.raw_control[1]) <= 1.3 + 1e-8 && command.header.frame_id == name_ + "/base_link";
    queue_received(command, wall, epoch, finite, valid, valid ? nullptr : "invalid_C01_calibration_binding");
  }

  void sample_startup(std::int64_t epoch_ns, const ignition::math::Pose3d& pose,
                      const ignition::math::Vector3d& linear, const ignition::math::Vector3d& angular,
                      double wl, double wr) {
    execution::StartupPose full_pose;
    full_pose.position = {pose.Pos().X(), pose.Pos().Y(), pose.Pos().Z()};
    full_pose.quaternion = {pose.Rot().X(), pose.Rot().Y(), pose.Rot().Z(), pose.Rot().W()};
    startup_motion_sample_ = startup_motion_tracker_.observe(epoch_ns, full_pose);
    startup_sample_.motion_valid = startup_motion_sample_.valid;
    startup_sample_.quaternion_unit = startup_motion_sample_.quaternion_unit;
    startup_sample_.base_velocity = startup_motion_sample_.velocity;
    const auto world_linear = base_->WorldLinearVel(), world_angular = base_->WorldAngularVel();
    startup_sample_.raw_world_velocity = {world_linear.X(), world_linear.Y(), world_linear.Z(),
      world_angular.X(), world_angular.Y(), world_angular.Z()};
    // vx/wz are the exact unmodified values consumed in the source state.
    startup_sample_.raw_relative_velocity = {sampled_state_[3], linear.Y(), linear.Z(),
      angular.X(), angular.Y(), sampled_state_[4]};
    startup_sample_.rim_velocity = {radius_ * wl, radius_ * wr};
    startup_sample_.left_ground = left_ground_support_; startup_sample_.right_ground = right_ground_support_;
    for (double value : full_pose.position) motor_fault_ = motor_fault_ || !std::isfinite(value);
    for (double value : full_pose.quaternion) motor_fault_ = motor_fault_ || !std::isfinite(value);
    motor_fault_ = motor_fault_ || !execution::startup_raw_velocity_finite(startup_sample_);
    for (double value : startup_sample_.rim_velocity) motor_fault_ = motor_fault_ || !std::isfinite(value);
    startup_sample_.fault_free = !physical_fault_now();
    startup_admission_.observe(epoch_ns, startup_sample_);
  }

  void sample_plant(std::int64_t epoch_ns, bool refresh_duplicate_startup = false) {
    if (epoch_ns == sampled_epoch_ns_) {
      // SharedPhysicsGate may request the same cached Begin sample. An actual
      // duplicate UpdateBegin must instead invalidate its startup increment,
      // while retaining the existing NET/hold measurement cache.
      if (refresh_duplicate_startup) {
        sample_startup(epoch_ns, base_->WorldPose(), base_->RelativeLinearVel(), base_->RelativeAngularVel(),
                       left_->GetVelocity(0), right_->GetVelocity(0));
        // A second actual Begin has no new PRE. Shared gate cache reuse does.
        plant_sample_.reference_pre_valid = false;
        main_begin_pre_valid_ = false;
      }
      return;
    }
    const auto pose = base_->WorldPose();
    const double v = base_->RelativeLinearVel().X(), omega = base_->RelativeAngularVel().Z();
    const double dt = sampled_epoch_ns_ >= 0 ? (epoch_ns - sampled_epoch_ns_) * 1e-9 : 0;
    measurement_gap_ = sampled_epoch_ns_ >= 0 && epoch_ns - sampled_epoch_ns_ != 1'000'000;
    measured_a_ = dt > 0 ? (v - sampled_state_[3]) / dt : 0;
    measured_alpha_ = dt > 0 ? (omega - sampled_state_[4]) / dt : 0;
    const bool previous_integrating = active_ && !command_.brake && !force_brake_ &&
      epoch_ns > applied_ns_ && epoch_ns <= command_.hold_until_ns;
    measured_interval_source_ns_ = previous_integrating ? command_.source_epoch_ns : -1;
    measured_requested_ = previous_integrating ? command_.acceleration : std::array<double, 2>{0, 0};
    sampled_state_ = {pose.Pos().X(), pose.Pos().Y(), pose.Rot().Yaw(), v, omega};
    sampled_epoch_ns_ = epoch_ns;
    if (startup_first_physics_ns_ < 0) startup_first_physics_ns_ = epoch_ns;
    sampled_steady_ns_ = steady_ns(Steady::now());
    physics_epoch_ns_.store(epoch_ns, std::memory_order_release);
    physical_v_.store(v, std::memory_order_release); physical_w_.store(omega, std::memory_order_release);
    ground_contacts_ = body_contacts_ = peer_contacts_ = wall_contacts_ = 0;
    left_ground_support_ = right_ground_support_ = false;
    const auto manager = world_->Physics()->GetContactManager();
    const auto& contacts = manager->GetContacts();
    for (std::size_t i = 0; i < manager->GetContactCount(); ++i) {
      const auto contact = contacts[i];
      if (!contact || !contact->collision1 || !contact->collision2) continue;
      const auto first = contact->collision1->GetLink()->GetModel()->GetName();
      const auto second = contact->collision2->GetLink()->GetModel()->GetName();
      if (first != name_ && second != name_) continue;
      const auto other = first == name_ ? second : first;
      if (other == name_) continue;
      const auto own = first == name_ ? contact->collision1 : contact->collision2;
      if (execution::legal_ground_support(other, own->GetName())) {
        ++ground_contacts_;
        const auto support = execution::ground_wheel_support(other, own->GetName());
        left_ground_support_ = left_ground_support_ || support == execution::GroundWheelSupport::Left;
        right_ground_support_ = right_ground_support_ || support == execution::GroundWheelSupport::Right;
        continue;
      }
      ++body_contacts_;
      if (other.rfind("amr_", 0) == 0) ++peer_contacts_;
      else if (other != "floor" && other != "ground_plane") ++wall_contacts_;
    }
    contact_fault_ = body_contacts_ > 0;
    roll_ = pose.Rot().Roll(); pitch_ = pose.Rot().Pitch();
    tilt_fault_ = !std::isfinite(roll_) || !std::isfinite(pitch_) ||
      std::abs(roll_) >= 1.5707963267948966 || std::abs(pitch_) >= 1.5707963267948966;
    motor_fault_ = !std::isfinite(torque_l_) || !std::isfinite(torque_r_);
    for (const auto value : sampled_state_) motor_fault_ = motor_fault_ || !std::isfinite(value);
    const double wl = left_->GetVelocity(0), wr = right_->GetVelocity(0);
    slip_ = {radius_ * wl - (v - omega * separation_ / 2),
             radius_ * wr - (v + omega * separation_ / 2)};
    motor_fault_ = motor_fault_ || !std::isfinite(wl) || !std::isfinite(wr);
    const auto linear = base_->RelativeLinearVel(), angular = base_->RelativeAngularVel();
    sample_startup(epoch_ns, pose, linear, angular, wl, wr);
    capture_pre_plant(epoch_ns, pose);
    if (active_ && !command_.brake && !hold_closed_ && dt > 0 && epoch_ns <= command_.hold_until_ns) {
      measured_integral_[0] += measured_a_ * dt; measured_integral_[1] += measured_alpha_ * dt;
      measured_duration_ += dt;
      maximum_net_error_[0] = std::max(maximum_net_error_[0], std::abs(measured_a_ - command_.acceleration[0]));
      maximum_net_error_[1] = std::max(maximum_net_error_[1], std::abs(measured_alpha_ - command_.acceleration[1]));
      hold_measurement_gap_ = hold_measurement_gap_ || measurement_gap_;
      hold_ground_contacts_ = std::max(hold_ground_contacts_, ground_contacts_);
      hold_body_contacts_ = std::max(hold_body_contacts_, body_contacts_);
      hold_peer_contacts_ = std::max(hold_peer_contacts_, peer_contacts_);
      hold_wall_contacts_ = std::max(hold_wall_contacts_, wall_contacts_);
      maximum_abs_slip_[0] = std::max(maximum_abs_slip_[0], std::abs(slip_[0]));
      maximum_abs_slip_[1] = std::max(maximum_abs_slip_[1], std::abs(slip_[1]));
    }
  }

  void capture_pre_plant(std::int64_t epoch_ns, const ignition::math::Pose3d& pose) {
    const auto memory = motor_memory_.before_next(epoch_ns, {torque_l_, torque_r_});
    const auto& last = motor_memory_.last_force();
    plant_sample_.header.stamp = rclcpp::Time(epoch_ns);
    plant_sample_.robot_id = static_cast<std::uint32_t>(id_); plant_sample_.fleet_count = static_cast<std::uint32_t>(count_);
    plant_sample_.sample_steady_ns = sampled_steady_ns_; plant_sample_.source_steady_ns = -1;
    plant_sample_.plant_model_version = plant_model_version_;
    plant_sample_.calibration_session_id = calibration_session_id_;
    plant_sample_.calibration_profile_id = calibration_profile_id_;
    plant_sample_.execution_scope = calibration_only_ ? PlantSample::CAL_ONLY : PlantSample::MAIN;
    plant_sample_.memory_phase = PlantSample::PRE_NEXT_IIR; plant_sample_.memory_valid = memory.valid;
    plant_sample_.memory_last_force_epoch_ns = memory.last_force_epoch_ns;
    plant_sample_.next_force_epoch_ns = epoch_ns; plant_sample_.next_force_dt_ns = memory.next_dt_ns;
    plant_sample_.motor_memory_pre_nm = memory.memory;
    const auto reference_pre = main_metadata::capture_pre_reference(
      epoch_ns, {ref_v_, ref_w_}, memory.valid,
      main_metadata::CaptureStage::BeforeApplyAndIntegration);
    main_metadata::write_pre_reference(plant_sample_, reference_pre);
    main_begin_pre_valid_ = reference_pre.valid;
    plant_sample_.last_desired_torque_nm = last.desired; plant_sample_.last_joint_torque_nm = last.joint;
    plant_sample_.last_raw_request = last.raw; plant_sample_.last_unclipped_raw_request = last.unclipped_raw;
    plant_sample_.last_raw_saturated = last.raw_saturated; plant_sample_.last_wheel_saturated = last.wheel_saturated;
    plant_sample_.last_command_sequence = command_.sequence; plant_sample_.last_command_source_epoch_ns = last_source_ns_;
    plant_sample_.motor_time_constant_s = lag_;
    plant_sample_.next_iir_beta = lag_ > 0 ? -std::expm1(-std::max(memory.next_dt_ns * 1e-9, 0.0) / lag_) : 1.0;
    plant_sample_.assembled_mass_kg = mass_; plant_sample_.assembled_yaw_inertia_kg_m2 = inertia_;
    plant_sample_.wheel_radius_m = radius_; plant_sample_.wheel_separation_m = separation_;
    plant_sample_.wheel_effort_limit_nm = {effort_l_, effort_r_};
    plant_sample_.state = sampled_state_;
    plant_sample_.pose_se3 = {pose.Pos().X(), pose.Pos().Y(), pose.Pos().Z(), pose.Rot().X(), pose.Rot().Y(), pose.Rot().Z(), pose.Rot().W()};
    plant_sample_.raw_world_twist = startup_sample_.raw_world_velocity;
    plant_sample_.raw_relative_twist = startup_sample_.raw_relative_velocity;
    plant_sample_.pose_increment_valid = startup_motion_sample_.valid;
    plant_sample_.pose_previous_epoch_ns = startup_motion_sample_.previous_stamp_ns;
    plant_sample_.pose_increment_dt_ns = startup_motion_sample_.dt_ns;
    plant_sample_.pose_increment_velocity = startup_motion_sample_.velocity;
    plant_sample_.rim_velocity_m_s = startup_sample_.rim_velocity; plant_sample_.wheel_slip_m_s = slip_;
    plant_sample_.left_ground_support = left_ground_support_; plant_sample_.right_ground_support = right_ground_support_;
    plant_sample_.ground_contacts = ground_contacts_; plant_sample_.body_contacts = body_contacts_;
    plant_sample_.peer_contacts = peer_contacts_; plant_sample_.wall_contacts = wall_contacts_;
    plant_sample_.physical_fault = physical_fault_now() || physical_fault_latched_;
    plant_sample_.measurement_gap = measurement_gap_;
    plant_sample_.startup_motion_schema_version = execution::kStartupMotionSchemaVersion;
    plant_sample_.startup_admitted = startup_admission_ns_ >= 0;
    plant_sample_.startup_admission_ns = startup_admission_ns_; plant_sample_.startup_stable_ns = startup_admission_.stable_ns();
    plant_sample_.independent_gain_supported = plant_sample_.pointwise_supported = plant_sample_.finite_supported = false;
  }

  void capture_c01_guard(const calibration::GuardDecision& decision) {
    c01_guard_ = decision;
    plant_sample_.c01_guard_observed = decision.common_sample;
    plant_sample_.c01_guard_epoch_ns = decision.epoch_ns;
    plant_sample_.c01_guard_valid = decision.valid;
    plant_sample_.c01_guard_pair_projection_lower_m = decision.pair_projection_lower_m;
    plant_sample_.c01_guard_wall_lower_m = decision.wall_lower_m;
    plant_sample_.c01_guard_tilt_padding_m = decision.tilt_padding_m;
    plant_sample_.c01_abort = decision.aborted;
    plant_sample_.c01_abort_code = static_cast<std::int32_t>(decision.code);
    plant_sample_.c01_abort_epoch_ns = decision.abort_epoch_ns;
  }

  bool physical_fault_now() const noexcept {
    return contact_fault_ || motor_fault_ || tilt_fault_ || measurement_gap_;
  }

  main_metadata::Metadata actual_main_pre(std::int64_t epoch_ns) const noexcept {
    main_metadata::Metadata pre;
    const auto memory = motor_memory_.before_next(epoch_ns, {torque_l_, torque_r_});
    const auto reference = main_metadata::capture_pre_reference(
      epoch_ns, {ref_v_, ref_w_}, memory.valid && main_begin_pre_valid_,
      main_metadata::CaptureStage::BeforeApplyAndIntegration);
    pre.model_version = plant_model_version_; pre.ready = plant_model_version_ != 0;
    pre.robot_id = static_cast<std::uint32_t>(id_); pre.fleet_count = static_cast<std::uint32_t>(count_);
    pre.session_generation = plant_session_generation_.load(std::memory_order_acquire);
    pre.session_barrier_steady_ns = minimum_motion_publish_steady_ns_.load(std::memory_order_acquire);
    pre.epoch_ns = pre.next_force_epoch_ns = epoch_ns;
    pre.last_force_epoch_ns = memory.last_force_epoch_ns; pre.next_force_dt_ns = memory.next_dt_ns;
    pre.memory_phase = PlantSample::PRE_NEXT_IIR; pre.memory_valid = memory.valid;
    pre.motor_memory_pre_nm = memory.memory;
    pre.reference_pre_valid = reference.valid; pre.reference_pre_phase = reference.phase;
    pre.reference_pre_epoch_ns = reference.epoch_ns; pre.servo_reference_pre = reference.reference;
    pre.last_command_sequence = command_.sequence; pre.last_command_source_epoch_ns = last_source_ns_;
    return pre;
  }

  bool current_main_apply(const Command& command) const noexcept {
    return active_ && &command == &command_ && command.execution_scope == Command::MAIN &&
      main_apply_identity_.sequence == command.sequence &&
      main_apply_identity_.source_epoch_ns == command.source_epoch_ns &&
      main_apply_identity_.publish_steady_ns == command.publish_steady_ns &&
      main_apply_pre_.session_generation == plant_session_generation_.load(std::memory_order_acquire) &&
      main_apply_pre_.session_barrier_steady_ns == minimum_motion_publish_steady_ns_.load(std::memory_order_acquire);
  }
  void stop_for_physical_fault(std::int64_t epoch_ns) {
    if (!physical_fault_now()) return;
    const int code = contact_fault_ ? 7 : motor_fault_ ? 8 : tilt_fault_ ? 9 : 10;
    const char* reason = contact_fault_ ? "physical_illegal_contact" : motor_fault_ ? "nonfinite_physical_plant" :
      tilt_fault_ ? "physical_overturn" : "missing_1ms_physics_sample";
    if (gate_) gate_->physical_brake(epoch_ns, code, reason);
    else { physical_fault_latched_ = true; gate_brake(epoch_ns, code, reason); }
  }

  ExecutionReport report_for(const Command& command, std::uint8_t phase, std::int64_t epoch_ns) const {
    ExecutionReport report;
    report.header.stamp = rclcpp::Time(epoch_ns); report.header.frame_id = "world";
    report.robot_id = id_; report.sequence = command.sequence;
    report.source_epoch_ns = command.sequence ? command.source_epoch_ns : stamp_ns(command.header.stamp);
    report.receipt_ns = received_ns_; report.publish_ns = command.publish_ns;
    report.planned_apply_ns = command.not_before_ns; report.apply_ns = applied_ns_;
    report.hold_until_ns = command.hold_until_ns; report.hold_end_ns = hold_end_ns_;
    report.source_steady_ns = active_ && &command == &command_ ?
      active_source_steady_ns_ : source_timestamp(report.source_epoch_ns);
    report.command_receipt_steady_ns = steady_ns(received_wall_);
    report.publish_steady_ns = command.publish_steady_ns;
    report.apply_steady_ns = apply_steady_ns_;
    report.hold_end_steady_ns = hold_end_steady_ns_;
    report.raw_control = command.raw_control; report.requested_net = command.acceleration;
    report.measured_net_mean = {measured_duration_ > 0 ? measured_integral_[0] / measured_duration_ : 0,
                                measured_duration_ > 0 ? measured_integral_[1] / measured_duration_ : 0};
    report.maximum_net_error = maximum_net_error_; report.apply_state = apply_state_; report.end_state = sampled_state_;
    report.measurement_available = phase == 2;
    report.ground_contacts = phase == 2 ? hold_ground_contacts_ : ground_contacts_;
    report.body_contacts = phase == 2 ? hold_body_contacts_ : body_contacts_;
    report.peer_contacts = phase == 2 ? hold_peer_contacts_ : peer_contacts_;
    report.wall_contacts = phase == 2 ? hold_wall_contacts_ : wall_contacts_;
    report.roll = roll_; report.pitch = pitch_;
    report.wheel_saturated = phase == 2 ? hold_wheel_saturated_ : wheel_saturated_;
    report.maximum_abs_slip = phase == 2 ? maximum_abs_slip_ : std::array<double, 2>{std::abs(slip_[0]), std::abs(slip_[1])};
    report.measurement_gap = phase == 2 ? hold_measurement_gap_ : measurement_gap_;
    report.physical_contact_fault = contact_fault_ || (phase == 2 && hold_body_contacts_ > 0);
    report.motor_fault = motor_fault_; report.tilt_fault = tilt_fault_;
    report.physical_fault = physical_fault_latched_ || report.physical_contact_fault ||
      report.motor_fault || report.tilt_fault || report.measurement_gap;
    report.physics_fault_code = fault_code_.load(std::memory_order_acquire);
    if (phase == 0 || phase == 3) {
      report.measured_net_mean = report.maximum_net_error = {0, 0};
      report.apply_state = report.end_state = {0, 0, 0, 0, 0};
    }
    report.phase = phase; report.brake = command.brake || force_brake_; report.watchdog = watchdog_;
    report.history_epoch = command.history_epoch;
    report.execution_scope = command.execution_scope; report.original_qualified = command.qualified;
    report.plant_model_version = command.plant_model_version;
    report.calibration_session_id = command.calibration_session_id; report.calibration_profile_id = command.calibration_profile_id;
    report.plant_session_generation = command.plant_session_generation;
    report.source_memory_last_force_epoch_ns = command.source_memory_last_force_epoch_ns;
    report.source_motor_memory_pre_nm = command.source_motor_memory_pre_nm;
    report.apply_memory_phase = PlantSample::PRE_NEXT_IIR;
    report.apply_memory_last_force_epoch_ns = apply_memory_.last_force_epoch_ns;
    report.apply_motor_memory_pre_nm = apply_memory_.memory;
    report.source_apply_memory_bound = source_apply_memory_bound_;
    report.source_actuator_metadata_present = command.execution_scope == Command::MAIN && command.source_actuator_metadata_present;
    report.source_memory_phase = command.source_memory_phase;
    report.source_reference_pre_valid = command.source_reference_pre_valid;
    report.source_reference_pre_phase = command.source_reference_pre_phase;
    report.source_reference_pre_epoch_ns = command.source_reference_pre_epoch_ns;
    report.source_servo_reference_pre = command.source_servo_reference_pre;
    if (command.execution_scope == Command::MAIN) {
      // Pending/rejected packets must not inherit an earlier command's PRE.
      report.apply_memory_phase = 0; report.apply_memory_last_force_epoch_ns = -1;
      report.apply_motor_memory_pre_nm = {0, 0}; report.source_apply_memory_bound = false;
      report.apply_reference_pre_epoch_ns = -1;
      if (current_main_apply(command)) {
        report.source_actuator_metadata_bound = main_apply_binding_.source_packet_bound;
        report.apply_memory_valid = main_apply_pre_.memory_valid;
        report.apply_memory_phase = main_apply_pre_.memory_phase;
        report.apply_memory_last_force_epoch_ns = main_apply_pre_.last_force_epoch_ns;
        report.apply_motor_memory_pre_nm = main_apply_pre_.motor_memory_pre_nm;
        report.apply_reference_pre_valid = main_apply_pre_.reference_pre_valid;
        report.apply_reference_pre_phase = main_apply_pre_.reference_pre_phase;
        report.apply_reference_pre_epoch_ns = main_apply_pre_.reference_pre_epoch_ns;
        report.apply_servo_reference_pre = main_apply_pre_.servo_reference_pre;
        report.apply_servo_reference_initial = main_apply_binding_.apply_servo_reference_initial;
        report.source_apply_memory_bound = main_apply_binding_.source_apply_memory_bound;
        report.source_apply_reference_pre_equal = main_apply_binding_.source_apply_reference_pre_equal;
        report.apply_reference_reset_observed = main_apply_binding_.apply_reference_reset_observed;
        report.actuator_model_version_present = main_apply_binding_.model_version_present;
      }
    }
    report.independent_gain_supported = report.pointwise_supported = report.finite_supported = false;
    report.c01_guard_observed = c01_guard_.common_sample;
    report.c01_guard_epoch_ns = c01_guard_.epoch_ns; report.c01_guard_valid = c01_guard_.valid;
    report.c01_guard_pair_projection_lower_m = c01_guard_.pair_projection_lower_m;
    report.c01_guard_wall_lower_m = c01_guard_.wall_lower_m;
    report.c01_guard_tilt_padding_m = c01_guard_.tilt_padding_m;
    report.c01_abort = c01_guard_.aborted; report.c01_abort_code = static_cast<std::int32_t>(c01_guard_.code);
    report.c01_abort_epoch_ns = c01_guard_.abort_epoch_ns;
    // CAL_ONLY never consumes planner/diagnostic fields from an embedded
    // command. MAIN echoes real immutable-job identity and the pre-apply gate.
    const bool main = !calibration_only_ && command.execution_scope == Command::MAIN;
    const auto planner = main && command.planner_command ? fleet_planner::read_identity(command) : fleet_planner::Identity{};
    fleet_planner::write_identity(report, planner, main && command.planner_command);
    report.planner_gate_checked = planner_gate_checked_ && planner_gate_epoch_ns_ == command.source_epoch_ns &&
      planner_gate_sequence_ == command.sequence;
    report.planner_gate_epoch_ns = report.planner_gate_checked ? planner_gate_epoch_ns_ : -1;
    report.planner_gate_code = static_cast<std::uint8_t>(report.planner_gate_checked ? planner_gate_code_ : fleet_planner::Code::NonPlanner);
    report.planner_gate_accepted = report.planner_gate_checked && planner_gate_code_ == fleet_planner::Code::Accepted;
    report.diagnostic_execution = main && diagnostic_execution_ && command.diagnostic_execution;
    report.diagnostic_same_epoch_apply = report.diagnostic_execution && active_ && &command == &command_ &&
      applied_ns_ == command.source_epoch_ns;
    const bool diagnostic_checked = diagnostic_gate_epoch_ns_ == command.source_epoch_ns && diagnostic_gate_sequence_ == command.sequence;
    report.diagnostic_original20ms_gate_passed = diagnostic_checked && diagnostic_original20ms_gate_passed_;
    report.diagnostic_source20ms_missed = report.diagnostic_execution && diagnostic_checked && !diagnostic_original20ms_gate_passed_;
    report.diagnostic_gate_wall_wait_s = diagnostic_checked ? diagnostic_gate_wall_wait_s_ : 0.0;
    report.diagnostic_gate_code = static_cast<std::uint8_t>(diagnostic_checked ? diagnostic_gate_code_ : diagnostic::Code::Disabled);
    return report;
  }
  void publish_report(const ExecutionReport& report) {
    reports_->publish(report);
    if (!report_trace_) return;
    report_trace_ << "{\"stamp_ns\":" << rclcpp::Time(report.header.stamp).nanoseconds()
      << ",\"robot_id\":" << report.robot_id << ",\"sequence\":" << report.sequence
      << ",\"source_epoch_ns\":" << report.source_epoch_ns << ",\"receipt_ns\":" << report.receipt_ns
      << ",\"publish_ns\":" << report.publish_ns << ",\"planned_apply_ns\":" << report.planned_apply_ns
      << ",\"apply_ns\":" << report.apply_ns << ",\"hold_until_ns\":" << report.hold_until_ns
      << ",\"hold_end_ns\":" << report.hold_end_ns << ",\"raw_control\":[" << JsonNumber{report.raw_control[0]} << ',' << JsonNumber{report.raw_control[1]}
      << "],\"requested_net\":[" << JsonNumber{report.requested_net[0]} << ',' << JsonNumber{report.requested_net[1]}
      << "],\"measured_net_mean\":[" << JsonNumber{report.measured_net_mean[0]} << ',' << JsonNumber{report.measured_net_mean[1]}
      << "],\"maximum_net_error\":[" << JsonNumber{report.maximum_net_error[0]} << ',' << JsonNumber{report.maximum_net_error[1]} << "],\"apply_state\":[";
    for (std::size_t i = 0; i < 5; ++i) report_trace_ << (i ? "," : "") << JsonNumber{report.apply_state[i]};
    report_trace_ << "],\"end_state\":[";
    for (std::size_t i = 0; i < 5; ++i) report_trace_ << (i ? "," : "") << JsonNumber{report.end_state[i]};
    report_trace_ << "],\"phase\":" << static_cast<int>(report.phase) << ",\"valid\":" << (report.valid ? "true" : "false")
      << ",\"complete\":" << (report.complete ? "true" : "false") << ",\"brake\":" << (report.brake ? "true" : "false")
      << ",\"watchdog\":" << (report.watchdog ? "true" : "false") << ",\"history_epoch\":" << report.history_epoch
      << ",\"source_steady_ns\":" << report.source_steady_ns
      << ",\"command_receipt_steady_ns\":" << report.command_receipt_steady_ns
      << ",\"publish_steady_ns\":" << report.publish_steady_ns
      << ",\"apply_steady_ns\":" << report.apply_steady_ns
      << ",\"hold_end_steady_ns\":" << report.hold_end_steady_ns
      << ",\"measurement_available\":" << (report.measurement_available ? "true" : "false")
      << ",\"ground_contacts\":" << report.ground_contacts << ",\"body_contacts\":" << report.body_contacts
      << ",\"peer_contacts\":" << report.peer_contacts << ",\"wall_contacts\":" << report.wall_contacts
      << ",\"roll\":" << JsonNumber{report.roll} << ",\"pitch\":" << JsonNumber{report.pitch}
      << ",\"wheel_saturated\":[" << (report.wheel_saturated[0] ? "true" : "false") << ',' << (report.wheel_saturated[1] ? "true" : "false")
      << "],\"maximum_abs_slip\":[" << JsonNumber{report.maximum_abs_slip[0]} << ',' << JsonNumber{report.maximum_abs_slip[1]} << ']'
      << ",\"measurement_gap\":" << (report.measurement_gap ? "true" : "false")
      << ",\"physical_contact_fault\":" << (report.physical_contact_fault ? "true" : "false")
      << ",\"motor_fault\":" << (report.motor_fault ? "true" : "false")
      << ",\"tilt_fault\":" << (report.tilt_fault ? "true" : "false")
      << ",\"physical_fault\":" << (report.physical_fault ? "true" : "false")
      << ",\"physics_fault_code\":" << report.physics_fault_code
      << ",\"nonfinite_command\":" << (std::isfinite(report.raw_control[0]) && std::isfinite(report.raw_control[1]) &&
        std::isfinite(report.requested_net[0]) && std::isfinite(report.requested_net[1]) ? "false" : "true")
      << ",\"execution_scope\":" << static_cast<int>(report.execution_scope)
      << ",\"original_qualified\":" << (report.original_qualified ? "true" : "false")
      << ",\"plant_model_version\":" << report.plant_model_version
      << ",\"calibration_session_id\":\"" << report.calibration_session_id << "\""
      << ",\"calibration_profile_id\":\"" << report.calibration_profile_id << "\""
      << ",\"plant_session_generation\":" << report.plant_session_generation
      << ",\"source_memory_last_force_epoch_ns\":" << report.source_memory_last_force_epoch_ns
      << ",\"source_motor_memory_pre_nm\":[" << JsonNumber{report.source_motor_memory_pre_nm[0]} << ',' << JsonNumber{report.source_motor_memory_pre_nm[1]} << ']'
      << ",\"apply_memory_phase\":" << static_cast<int>(report.apply_memory_phase)
      << ",\"apply_memory_last_force_epoch_ns\":" << report.apply_memory_last_force_epoch_ns
      << ",\"apply_motor_memory_pre_nm\":[" << JsonNumber{report.apply_motor_memory_pre_nm[0]} << ',' << JsonNumber{report.apply_motor_memory_pre_nm[1]} << ']'
      << ",\"source_apply_memory_bound\":" << (report.source_apply_memory_bound ? "true" : "false")
      << ",\"independent_gain_supported\":false,\"pointwise_supported\":false,\"finite_supported\":false"
      << ",\"c01_guard_observed\":" << (report.c01_guard_observed ? "true" : "false")
      << ",\"c01_guard_epoch_ns\":" << report.c01_guard_epoch_ns
      << ",\"c01_guard_valid\":" << (report.c01_guard_valid ? "true" : "false")
      << ",\"c01_guard_pair_projection_lower_m\":" << JsonNumber{report.c01_guard_pair_projection_lower_m}
      << ",\"c01_guard_wall_lower_m\":[" << JsonNumber{report.c01_guard_wall_lower_m[0]} << ',' << JsonNumber{report.c01_guard_wall_lower_m[1]} << ']'
      << ",\"c01_guard_tilt_padding_m\":[" << JsonNumber{report.c01_guard_tilt_padding_m[0]} << ',' << JsonNumber{report.c01_guard_tilt_padding_m[1]} << ']'
      << ",\"c01_abort\":" << (report.c01_abort ? "true" : "false")
      << ",\"c01_abort_code\":" << report.c01_abort_code << ",\"c01_abort_epoch_ns\":" << report.c01_abort_epoch_ns
      << ",\"actuator_metadata_schema_version\":" << (report.source_actuator_metadata_present ? main_metadata::kMetadataSchema : 0)
      << ",\"source_actuator_metadata_present\":" << (report.source_actuator_metadata_present ? "true" : "false")
      << ",\"source_actuator_metadata_bound\":" << (report.source_actuator_metadata_bound ? "true" : "false")
      << ",\"source_memory_phase\":" << static_cast<int>(report.source_memory_phase)
      << ",\"source_reference_pre_valid\":" << (report.source_reference_pre_valid ? "true" : "false")
      << ",\"source_reference_pre_phase\":" << static_cast<int>(report.source_reference_pre_phase)
      << ",\"source_reference_pre_epoch_ns\":" << report.source_reference_pre_epoch_ns
      << ",\"source_servo_reference_pre\":[" << JsonNumber{report.source_servo_reference_pre[0]} << ',' << JsonNumber{report.source_servo_reference_pre[1]} << ']'
      << ",\"apply_memory_valid\":" << (report.apply_memory_valid ? "true" : "false")
      << ",\"apply_reference_pre_valid\":" << (report.apply_reference_pre_valid ? "true" : "false")
      << ",\"apply_reference_pre_phase\":" << static_cast<int>(report.apply_reference_pre_phase)
      << ",\"apply_reference_pre_epoch_ns\":" << report.apply_reference_pre_epoch_ns
      << ",\"apply_servo_reference_pre\":[" << JsonNumber{report.apply_servo_reference_pre[0]} << ',' << JsonNumber{report.apply_servo_reference_pre[1]} << ']'
      << ",\"apply_servo_reference_initial\":[" << JsonNumber{report.apply_servo_reference_initial[0]} << ',' << JsonNumber{report.apply_servo_reference_initial[1]} << ']'
      << ",\"source_apply_reference_pre_equal\":" << (report.source_apply_reference_pre_equal ? "true" : "false")
      << ",\"apply_reference_reset_observed\":" << (report.apply_reference_reset_observed ? "true" : "false")
      << ",\"actuator_model_version_present\":" << (report.actuator_model_version_present ? "true" : "false")
      << ",\"planner_command\":" << (report.planner_command ? "true" : "false")
      << ",\"planner_identity_schema_version\":" << report.planner_identity_schema_version
      << ",\"planner_fleet_count\":" << report.planner_fleet_count
      << ",\"planner_owner_session_generation\":" << report.planner_owner_session_generation
      << ",\"planner_owner_session_barrier_steady_ns\":" << report.planner_owner_session_barrier_steady_ns
      << ",\"planner_job\":" << report.planner_job << ",\"planner_phase_origin_ns\":" << report.planner_phase_origin_ns
      << ",\"planner_planning_source_ns\":" << report.planner_planning_source_ns
      << ",\"planner_target_activation_ns\":" << report.planner_target_activation_ns
      << ",\"planner_valid_until_ns\":" << report.planner_valid_until_ns
      << ",\"planner_source_steady_ns\":" << report.planner_source_steady_ns
      << ",\"planner_enqueued_steady_ns\":" << report.planner_enqueued_steady_ns
      << ",\"planner_worker_begin_steady_ns\":" << report.planner_worker_begin_steady_ns
      << ",\"planner_worker_end_steady_ns\":" << report.planner_worker_end_steady_ns
      << ",\"planner_result_ready_steady_ns\":" << report.planner_result_ready_steady_ns
      << ",\"planner_deadline_steady_ns\":" << report.planner_deadline_steady_ns
      << ",\"planner_configuration_version\":" << report.planner_configuration_version
      << ",\"planner_jointly_ready\":" << (report.planner_jointly_ready ? "true" : "false")
      << ",\"planner_gate_checked\":" << (report.planner_gate_checked ? "true" : "false")
      << ",\"planner_gate_accepted\":" << (report.planner_gate_accepted ? "true" : "false")
      << ",\"planner_gate_epoch_ns\":" << report.planner_gate_epoch_ns
      << ",\"planner_gate_code\":" << static_cast<int>(report.planner_gate_code)
      << ",\"diagnostic_execution\":" << (report.diagnostic_execution ? "true" : "false")
      << ",\"diagnostic_same_epoch_apply\":" << (report.diagnostic_same_epoch_apply ? "true" : "false")
      << ",\"diagnostic_original20ms_gate_passed\":" << (report.diagnostic_original20ms_gate_passed ? "true" : "false")
      << ",\"diagnostic_source20ms_missed\":" << (report.diagnostic_source20ms_missed ? "true" : "false")
      << ",\"diagnostic_gate_wall_wait_s\":" << JsonNumber{report.diagnostic_gate_wall_wait_s}
      << ",\"diagnostic_gate_code\":" << static_cast<int>(report.diagnostic_gate_code)
      << ",\"reason\":\"" << report.reason << "\"}\n";
  }
  void close_hold(std::int64_t epoch_ns, const char* interruption = nullptr) {
    if (!active_ || hold_closed_ || command_.brake) return;
    hold_end_ns_ = epoch_ns;
    hold_end_steady_ns_ = steady_ns(Steady::now());
    auto report = report_for(command_, 2, epoch_ns);
    report.complete = execution::complete_hold(epoch_ns, command_.hold_until_ns, measured_duration_, interruption != nullptr);
    report.valid = report.complete && (timing_valid_ ||
      (diagnostic_execution_ && command_.diagnostic_execution && applied_ns_ == command_.source_epoch_ns)) &&
      !force_brake_ && !watchdog_ &&
      std::isfinite(maximum_net_error_[0]) && std::isfinite(maximum_net_error_[1]);
    report.reason = report.valid ? "actual_complete_hold" : interruption ? interruption : "incomplete_actual_hold";
    publish_report(report); hold_closed_ = true;
  }

  bool pending_matches(std::int64_t source_ns) {
    std::lock_guard<std::mutex> lock(mutex_);
    return pending_new_ && (pending_.execution_scope == Command::CAL_ONLY ?
      calibration_only_ && calibration::calibration_timing(command_timing(pending_)) && pending_.source_epoch_ns == source_ns :
      (diagnostic_execution_ && pending_.diagnostic_execution ?
        diagnostic::original_synchronous_shape(diagnostic::view(pending_)) && pending_.source_epoch_ns == source_ns :
        execution::synchronous_source(command_timing(pending_), source_ns)));
  }
  bool copy_pending_gate_views(std::int64_t source_ns, fleet_planner::CommandView& planner,
                               diagnostic::View& diagnostic) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (calibration_only_ || !pending_new_ || pending_.source_epoch_ns != source_ns) return false;
    planner = fleet_planner::view(pending_); diagnostic = amr_interfaces::diagnostic_execution::view(pending_);
    return true;
  }
  void record_pending_gate(std::int64_t source_ns, fleet_planner::Code planner, diagnostic::Code diagnostic,
                           bool original_source20ms_gate_passed, double wall_wait_s) {
    std::lock_guard<std::mutex> lock(mutex_);
    planner_gate_checked_ = true; planner_gate_epoch_ns_ = source_ns;
    planner_gate_sequence_ = pending_new_ ? pending_.sequence : 0; planner_gate_code_ = planner;
    diagnostic_gate_epoch_ns_ = source_ns; diagnostic_gate_sequence_ = planner_gate_sequence_;
    diagnostic_gate_code_ = diagnostic; diagnostic_original20ms_gate_passed_ = original_source20ms_gate_passed;
    diagnostic_gate_wall_wait_s_ = wall_wait_s;
  }
  bool emergency_pending() {
    std::lock_guard<std::mutex> lock(mutex_);
    return !emergency_queue_.empty() || rejected_pending_;
  }
  bool lockstep_brake_pending(std::int64_t source_wall_ns) {
    std::lock_guard<std::mutex> lock(mutex_);
    return !emergency_queue_.empty() && emergency_queue_.back().command.publish_steady_ns >= source_wall_ns;
  }
  void apply_lockstep_brake(std::int64_t epoch_ns) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto emergency = emergency_queue_.back();
    emergency_queue_.clear();
    pending_new_ = false; force_brake_ = false;
    apply_command(emergency.command, emergency.wall, emergency.receipt_ns, epoch_ns, true);
  }
  void begin_motion_session(std::int64_t barrier_ns) {
    minimum_motion_publish_steady_ns_.store(barrier_ns, std::memory_order_release);
    ++plant_session_generation_;
    std::lock_guard<std::mutex> lock(mutex_);
    main_sources_.reset();
    if (pending_new_ && !execution::current_motion_session(command_timing(pending_), pending_.publish_steady_ns, barrier_ns)) {
      stale_command_ = pending_; stale_wall_ = pending_wall_; stale_received_ns_ = pending_received_ns_;
      stale_pending_ = true; pending_new_ = false; ++rejected_commands_;
    }
  }
  void reject_pending(std::int64_t epoch_ns, const char* reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pending_new_) {
      auto report = report_for(pending_, 3, epoch_ns);
      report.receipt_ns = pending_received_ns_; report.valid = report.complete = false; report.reason = reason;
      publish_report(report); pending_new_ = false; ++rejected_commands_;
    }
  }
  void apply_command(Command command, Steady::time_point received_wall, std::int64_t receipt_ns,
                     std::int64_t epoch_ns, bool timing_valid) {
    if (active_ && !hold_closed_ && !command_.brake) close_hold(epoch_ns, "motion_interrupted_before_hold_end");
    // Copy old real reference/memory/identity before command replacement/reset.
    // The actual application epoch may be a 1ms tick, not a source 20ms tick.
    main_apply_pre_ = actual_main_pre(epoch_ns);
    force_session_.applied(epoch_ns, main_apply_pre_.session_generation);
    command_ = std::move(command);
    if (command_.sequence == 0) {
      command_.source_epoch_ns = stamp_ns(command_.header.stamp);
      command_.not_before_ns = command_.not_after_ns = epoch_ns; command_.hold_until_ns = epoch_ns + kPeriodNs;
    }
    last_source_ns_ = command_.source_epoch_ns; received_wall_ = received_wall; received_ns_ = receipt_ns;
    applied_ns_ = epoch_ns; hold_end_ns_ = -1; active_ = true; hold_closed_ = false; timing_valid_ = timing_valid;
    apply_memory_ = motor_memory_.before_next(epoch_ns, {torque_l_, torque_r_});
    const calibration::PreMemory source_memory{command_.source_plant_epoch_ns, command_.source_memory_last_force_epoch_ns,
      execution::kPhysicsStepNs, command_.source_motor_memory_pre_nm, command_.source_memory_phase == PlantSample::PRE_NEXT_IIR};
    source_apply_memory_bound_ = command_.plant_model_version == plant_model_version_ &&
      command_.plant_session_generation == plant_session_generation_ &&
      calibration::source_apply_binding(source_memory, apply_memory_, command_.source_memory_phase);
    if (command_.execution_scope == Command::CAL_ONLY && !command_.brake)
      calibration_pulse_applied_.store(true, std::memory_order_release);
    if (command_.execution_scope == Command::CAL_ONLY && calibration_kind_ == 2)
      c02_schedule_.applied(epoch_ns, static_cast<int>(id_) == calibration_active_robot_, command_.brake);
    apply_steady_ns_ = steady_ns(Steady::now()); hold_end_steady_ns_ = -1;
    active_source_steady_ns_ = source_timestamp(command_.source_epoch_ns);
    measured_integral_ = maximum_net_error_ = {0, 0}; measured_duration_ = 0; apply_state_ = sampled_state_;
    maximum_abs_slip_ = {0, 0}; hold_wheel_saturated_ = {false, false}; hold_measurement_gap_ = false;
    hold_ground_contacts_ = hold_body_contacts_ = hold_peer_contacts_ = hold_wall_contacts_ = 0;
    ref_v_ = command_.brake ? 0 : sampled_state_[3]; ref_w_ = command_.brake ? 0 : sampled_state_[4]; watchdog_ = false;
    main_apply_identity_ = {static_cast<std::uint32_t>(id_), static_cast<std::uint32_t>(count_),
      stamp_ns(command_.header.stamp), command_.source_epoch_ns, command_.sequence, command_.publish_steady_ns};
    main_apply_binding_ = main_metadata::ApplyBinding{};
    if (command_.execution_scope == Command::MAIN) {
      main_apply_binding_ = main_metadata::bind_actual_apply(main_apply_identity_,
        main_metadata::read_command_metadata(command_, static_cast<std::uint32_t>(id_), static_cast<std::uint32_t>(count_)),
        main_sources_, main_apply_pre_, command_.brake, {sampled_state_[3], sampled_state_[4]}, {ref_v_, ref_w_});
      source_apply_memory_bound_ = main_apply_binding_.source_apply_memory_bound;
    }
    auto report = report_for(command_, command_.brake ? 4 : 1, epoch_ns);
    report.valid = timing_valid; report.complete = false;
    report.reason = command_.brake ? "explicit_emergency_brake" : timing_valid ? "actual_apply" : "asynchronous_apply_outside_contract";
    publish_report(report);
  }
  bool apply_synchronous(std::int64_t epoch_ns, bool original_gate_timing_valid = true) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pending_.execution_scope == Command::CAL_ONLY) {
      if (c01_abort_latched_.load(std::memory_order_acquire)) return false;
      const auto actual = motor_memory_.before_next(epoch_ns, {torque_l_, torque_r_});
      const calibration::PreMemory source{pending_.source_plant_epoch_ns, pending_.source_memory_last_force_epoch_ns,
        execution::kPhysicsStepNs, pending_.source_motor_memory_pre_nm, published_plant_.memory_valid};
      if (!calibration::source_apply_binding(source, actual, pending_.source_memory_phase) ||
          pending_.plant_model_version != plant_model_version_ || pending_.plant_session_generation != plant_session_generation_) {
        auto report = report_for(pending_, 3, epoch_ns); report.valid = report.complete = false;
        report.reason = "actual_apply_memory_differs_from_calibration_source";
        publish_report(report); pending_new_ = false; ++rejected_commands_;
        force_brake_ = true; fault_code_ = 2; return false;
      }
    }
    auto receipt = report_for(pending_, 0, pending_received_ns_);
    receipt.receipt_ns = pending_received_ns_; receipt.apply_ns = receipt.hold_end_ns = -1;
    receipt.command_receipt_steady_ns = steady_ns(pending_wall_);
    receipt.valid = original_gate_timing_valid; receipt.complete = false; receipt.reason = "command_received"; publish_report(receipt);
    force_brake_ = false; fault_code_ = 0; physical_fault_latched_ = false;
    apply_command(pending_, pending_wall_, pending_received_ns_, epoch_ns, original_gate_timing_valid); pending_new_ = false;
    return true;
  }
  void gate_brake(std::int64_t epoch_ns, int code, const char* reason) {
    close_hold(epoch_ns, reason); force_brake_ = true; fault_code_ = code; ref_v_ = ref_w_ = 0;
    auto report = report_for(command_, code == 4 ? 5 : 4, epoch_ns);
    report.valid = report.complete = false; report.brake = true; report.reason = reason; publish_report(report);
  }
  void process_asynchronous(std::int64_t epoch_ns, bool allow_motion = true) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stale_pending_) {
      auto report = report_for(stale_command_, 3, epoch_ns);
      report.receipt_ns = stale_received_ns_; report.command_receipt_steady_ns = steady_ns(stale_wall_);
      report.valid = report.complete = false; report.reason = "command_outside_active_physics_session";
      publish_report(report); stale_pending_ = false;
    }
    if (rejected_pending_) {
      auto report = report_for(rejected_command_, 3, epoch_ns);
      report.receipt_ns = rejected_received_ns_; report.valid = report.complete = false; report.reason = rejection_reason_;
      publish_report(report); rejected_pending_ = false; force_brake_ = true;
    }
    const auto delay_ns = std::llround(delay_ * 1e9);
    if (!emergency_queue_.empty() && epoch_ns >= emergency_queue_.front().receipt_ns + delay_ns) {
      const auto emergency = emergency_queue_.front(); emergency_queue_.pop_front(); force_brake_ = false;
      apply_command(emergency.command, emergency.wall, emergency.receipt_ns, epoch_ns, true);
    } else if (allow_motion && execution::asynchronous_motion_allowed(synchronous_) &&
               pending_new_ && epoch_ns >= pending_received_ns_ + delay_ns) {
      const bool native = pending_.sequence > 0;
      const bool invalid = physical_fault_latched_ || execution::expired_or_reordered(
        command_timing(pending_), epoch_ns, last_source_ns_, std::llround(timeout_ * 1e9));
      if (invalid) {
        auto report = report_for(pending_, 3, epoch_ns);
        report.receipt_ns = pending_received_ns_; report.valid = report.complete = false;
        report.reason = physical_fault_latched_ ? "physical_fault_requires_explicit_recovery" : "expired_or_reordered_command";
        publish_report(report); pending_new_ = false; ++rejected_commands_; force_brake_ = true; fault_code_ = 2;
      } else if (!native || epoch_ns >= pending_.not_before_ns) {
        auto receipt = report_for(pending_, 0, pending_received_ns_);
        receipt.receipt_ns = pending_received_ns_; receipt.apply_ns = receipt.hold_end_ns = -1;
        receipt.command_receipt_steady_ns = steady_ns(pending_wall_);
        receipt.valid = true; receipt.complete = false; receipt.reason = "command_received"; publish_report(receipt);
        const bool valid = !native || epoch_ns == pending_.not_before_ns; force_brake_ = false;
        apply_command(pending_, pending_wall_, pending_received_ns_, epoch_ns, valid); pending_new_ = false;
      }
    }
  }

  void publish_sample(std::int64_t epoch_ns, bool source, std::int64_t source_wall_ns = -1) {
    if (last_truth_ns_ != epoch_ns) {
      nav_msgs::msg::Odometry output;
      output.header.stamp = rclcpp::Time(epoch_ns); output.header.frame_id = "world"; output.child_frame_id = name_ + "/base_link";
      const auto pose = base_->WorldPose();
      output.pose.pose.position.x = pose.Pos().X(); output.pose.pose.position.y = pose.Pos().Y(); output.pose.pose.position.z = pose.Pos().Z();
      output.pose.pose.orientation.x = pose.Rot().X(); output.pose.pose.orientation.y = pose.Rot().Y();
      output.pose.pose.orientation.z = pose.Rot().Z(); output.pose.pose.orientation.w = pose.Rot().W();
      output.twist.twist.linear.x = sampled_state_[3]; output.twist.twist.linear.y = base_->RelativeLinearVel().Y();
      output.twist.twist.angular.z = sampled_state_[4]; truth_->publish(output); last_sample_message_ = output; last_truth_ns_ = epoch_ns;
    }
    if (source && execution::source_publication_allowed(synchronous_, gate_ && gate_->started) &&
        last_source_published_ns_ != epoch_ns) {
      source_steady_ns_ = source_wall_ns >= 0 ? source_wall_ns : steady_ns(Steady::now());
      source_timestamps_.record(epoch_ns, source_steady_ns_);
      plant_sample_.source_steady_ns = source_steady_ns_;
      plant_sample_.session_generation = plant_session_generation_;
      plant_sample_.session_barrier_steady_ns = minimum_motion_publish_steady_ns_.load(std::memory_order_acquire);
      plant_sample_.startup_admitted = startup_admission_ns_ >= 0; plant_sample_.startup_admission_ns = startup_admission_ns_;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        published_plant_ = plant_sample_;
        if (!calibration_only_) {
          main_metadata::Metadata source_metadata;
          const auto code = main_metadata::decode_one(main_metadata::plant_view(published_plant_), count_, epoch_ns,
            main_metadata::SessionExpectation{}, source_metadata);
          if (code == main_metadata::Code::Ready) main_sources_.record(source_metadata);
        }
      }
      plants_->publish(plant_sample_);
      odom_->publish(last_sample_message_); last_source_published_ns_ = epoch_ns;
      sensor_msgs::msg::JointState joints;
      joints.header = last_sample_message_.header; joints.name = {"left_wheel_joint", "right_wheel_joint"};
      joints.position = {left_->Position(0), right_->Position(0)}; joints.velocity = {left_->GetVelocity(0), right_->GetVelocity(0)}; joints_->publish(joints);
    }
  }

  void update(const gazebo::common::UpdateInfo& info) {
    const auto epoch_ns = static_cast<std::int64_t>(std::llround(info.simTime.Double() * 1e9));
    force_session_.begin(epoch_ns, plant_session_generation_.load(std::memory_order_acquire));
    // The shared gate may have sampled another drive before its own Begin
    // callback. Only the previous actual callback identifies a duplicate.
    const bool duplicate_update = epoch_ns == last_update_ns_;
    const double dt = last_update_ns_ >= 0 ? (epoch_ns - last_update_ns_) * 1e-9 : 0.001;
    if (epoch_ns <= last_update_ns_ || dt > 0.1) {
      std::lock_guard<std::mutex> lock(mutex_);
      close_hold(epoch_ns, "simulation_clock_reset_or_physics_gap");
      active_ = false; pending_new_ = false; emergency_queue_.clear(); force_brake_ = true; fault_code_ = 6; last_source_ns_ = -1;
      minimum_motion_publish_steady_ns_.store(steady_ns(Steady::now()), std::memory_order_release);
      source_timestamps_.reset(); last_source_published_ns_ = last_truth_ns_ = -1;
      startup_admission_.reset();
      motor_memory_.reset(); ++plant_session_generation_;
      main_sources_.reset(); main_apply_pre_ = main_metadata::Metadata{};
      main_apply_binding_ = main_metadata::ApplyBinding{}; main_begin_pre_valid_ = false;
    }
    last_update_ns_ = epoch_ns; sample_plant(epoch_ns, duplicate_update);
    if (calibration_only_ && gate_) {
      if (duplicate_update) gate_->calibration_abort(epoch_ns, calibration::AbortCode::Epoch);
      gate_->calibration_sample_guard(epoch_ns);
    }
    stop_for_physical_fault(epoch_ns);
    if (synchronous_ && epoch_ns % kPeriodNs == 0) gate_->run(epoch_ns);
    process_asynchronous(epoch_ns, execution::asynchronous_motion_allowed(synchronous_));
    if (calibration_only_ && gate_) gate_->calibration_force_guard(epoch_ns);
    if (active_ && !hold_closed_ && epoch_ns >= command_.hold_until_ns) close_hold(epoch_ns);
    const bool previous_watchdog = watchdog_;
    watchdog_ = execution::command_watchdog_expired(active_, epoch_ns, last_source_ns_, timeout_,
      std::chrono::duration<double>(Steady::now() - received_wall_).count(), synchronous_ && diagnostic_execution_);
    const bool brake = watchdog_ || command_.brake || force_brake_;
    if (watchdog_ && !previous_watchdog && active_) gate_brake(epoch_ns, 4, "physical_command_watchdog");
    const bool integrating = !brake && active_ && epoch_ns < command_.hold_until_ns;
    const double a = integrating ? command_.acceleration[0] : 0, alpha = integrating ? command_.acceleration[1] : 0;
    if (brake) ref_v_ = ref_w_ = 0;
    else if (integrating) { ref_v_ += a * dt; ref_w_ += alpha * dt; }
    // A nonfinite plant sample is retained in the truth/report and faults the
    // run. Keep the torque command itself finite while the plant is disabled.
    const double v = std::isfinite(sampled_state_[3]) ? sampled_state_[3] : 0;
    const double omega = std::isfinite(sampled_state_[4]) ? sampled_state_[4] : 0;
    const double fv = -0.3 * std::tanh(0.25 * v / 0.3), fw = -0.3 * std::tanh(0.2 * omega / 0.3);
    const double requested_raw_v = a + 12 * (ref_v_ - v) - fv, requested_raw_w = alpha + 16 * (ref_w_ - omega) - fw;
    const double raw_v = std::clamp(requested_raw_v, -1.8, 1.8), raw_w = std::clamp(requested_raw_w, -1.3, 1.3);
    const double desired_l = radius_ * (mass_ * raw_v / 2 - inertia_ * raw_w / separation_);
    const double desired_r = radius_ * (mass_ * raw_v / 2 + inertia_ * raw_w / separation_);
    const double blend = lag_ > 0 ? -std::expm1(-std::max(dt, 0.0) / lag_) : 1;
    if (!std::isfinite(torque_l_)) torque_l_ = 0;
    if (!std::isfinite(torque_r_)) torque_r_ = 0;
    torque_l_ += blend * (desired_l - torque_l_); torque_r_ += blend * (desired_r - torque_r_);
    const double applied_l = left_->CheckAndTruncateForce(0, std::clamp(torque_l_, -effort_l_, effort_l_));
    const double applied_r = right_->CheckAndTruncateForce(0, std::clamp(torque_r_, -effort_r_, effort_r_));
    wheel_saturated_ = {std::abs(applied_l - torque_l_) > 1e-12, std::abs(applied_r - torque_r_) > 1e-12};
    if (integrating && !hold_closed_) for (std::size_t i = 0; i < 2; ++i) {
      hold_wheel_saturated_[i] = hold_wheel_saturated_[i] || wheel_saturated_[i];
    }
    left_->SetForce(0, applied_l); right_->SetForce(0, applied_r);
    motor_memory_.commit_force(epoch_ns, {torque_l_, torque_r_}, {desired_l, desired_r}, {applied_l, applied_r},
      {raw_v, raw_w}, {requested_raw_v, requested_raw_w},
      {requested_raw_v != raw_v, requested_raw_w != raw_w}, wheel_saturated_);
    base_->AddRelativeForce(ignition::math::Vector3d(mass_ * fv, 0, 0)); base_->AddRelativeTorque(ignition::math::Vector3d(0, 0, inertia_ * fw));
    write_physics(epoch_ns, a, alpha, raw_v, raw_w, desired_l, desired_r, applied_l, applied_r,
                  requested_raw_v != raw_v, requested_raw_w != raw_w, watchdog_, brake, integrating);
    if (epoch_ns % 2'000'000 == 0) publish_sample(epoch_ns, epoch_ns % kPeriodNs == 0 && !synchronous_);
    if (epoch_ns % kPeriodNs == 0) {
      std::ostringstream encoded;
      encoded << "{\"stamp_ns\":" << epoch_ns << ",\"watchdog\":" << (watchdog_ ? "true" : "false")
        << ",\"raw\":[" << raw_v << ',' << raw_w << "],\"tracking_error\":[" << ref_v_ - v << ',' << ref_w_ - omega
        << "],\"command_age_s\":" << (active_ ? (epoch_ns - last_source_ns_) * 1e-9 : -1)
        << ",\"synchronous_control\":" << (synchronous_ ? "true" : "false") << ",\"barrier_wait_s\":" << (gate_ ? gate_->last_wait_s : 0)
        << ",\"barrier_deadlines\":" << (gate_ ? gate_->deadlines : 0) << ",\"fault_code\":" << fault_code_
        << ",\"rejected_commands\":" << rejected_commands_
        << ",\"left_ground_support\":" << (left_ground_support_ ? "true" : "false")
        << ",\"right_ground_support\":" << (right_ground_support_ ? "true" : "false")
        << ",\"startup_rest\":" << (execution::startup_rest(startup_sample_) ? "true" : "false")
        << ",\"startup_stable_ns\":" << startup_admission_.stable_ns()
        << ",\"startup_admitted\":" << (startup_admission_ns_ >= 0 ? "true" : "false")
        << ",\"startup_admission_ns\":" << startup_admission_ns_
        << ",\"startup_motion_schema_version\":" << execution::kStartupMotionSchemaVersion
        << ",\"startup_motion_valid\":" << (startup_motion_sample_.valid ? "true" : "false")
        << ",\"startup_motion_previous_stamp_ns\":" << startup_motion_sample_.previous_stamp_ns
        << ",\"startup_motion_dt_ns\":" << startup_motion_sample_.dt_ns
        << ",\"startup_raw_velocity_finite\":" << (execution::startup_raw_velocity_finite(startup_sample_) ? "true" : "false")
        << ",\"startup_quaternion_unit\":" << (startup_motion_sample_.quaternion_unit ? "true" : "false")
        << ",\"startup_elapsed_ns\":" << (startup_first_physics_ns_ >= 0 ?
          (startup_admission_ns_ >= 0 ? startup_admission_ns_ : epoch_ns) - startup_first_physics_ns_ : -1)
        << ",\"task_elapsed_ns\":" << (startup_admission_ns_ >= 0 ? epoch_ns - startup_admission_ns_ : -1);
      constexpr std::array<const char*, 6> channels{{"vx", "vy", "vz", "wx", "wy", "wz"}};
      for (std::size_t i = 0; i < channels.size(); ++i) {
        encoded << ",\"startup_motion_" << channels[i] << "\":" << JsonNumber{startup_motion_sample_.velocity[i]}
                << ",\"raw_relative_" << channels[i] << "\":" << JsonNumber{startup_sample_.raw_relative_velocity[i]};
      }
      encoded << '}';
      std_msgs::msg::String metrics; metrics.data = encoded.str(); metrics_->publish(metrics);
    }
  }

  void write_physics(std::int64_t epoch_ns, double a, double alpha, double raw_v, double raw_w,
                     double desired_l, double desired_r, double applied_l, double applied_r,
                     bool raw_sat_v, bool raw_sat_w, bool watchdog, bool brake, bool integrating) {
    if (!trace_) return;
    const auto pose = base_->WorldPose(); const auto linear = base_->WorldLinearVel(), angular = base_->WorldAngularVel();
    const double wl = left_->GetVelocity(0), wr = right_->GetVelocity(0);
    const auto wrench_l = left_->GetForceTorque(0), wrench_r = right_->GetForceTorque(0);
    const auto axis_l = left_->GetChild()->WorldPose().Rot().RotateVectorReverse(left_->GlobalAxis(0));
    const auto axis_r = right_->GetChild()->WorldPose().Rot().RotateVectorReverse(right_->GlobalAxis(0));
    const double reaction_l = wrench_l.body2Torque.Dot(axis_l), reaction_r = wrench_r.body2Torque.Dot(axis_r);
    trace_ << epoch_ns << ',' << pose.Pos().X() << ',' << pose.Pos().Y() << ',' << pose.Pos().Z() << ','
      << pose.Rot().X() << ',' << pose.Rot().Y() << ',' << pose.Rot().Z() << ',' << pose.Rot().W() << ','
      << sampled_state_[3] << ',' << sampled_state_[4] << ',' << linear.X() << ',' << linear.Y() << ',' << linear.Z() << ','
      << angular.X() << ',' << angular.Y() << ',' << angular.Z() << ',' << a << ',' << alpha << ',' << raw_v << ',' << raw_w << ','
      << ref_v_ << ',' << ref_w_ << ',' << torque_l_ << ',' << torque_r_ << ',' << (active_ ? last_source_ns_ : -1) << ','
      << watchdog << ',' << brake << ',' << integrating << ',' << (active_ ? received_ns_ : -1) << ',' << (active_ ? applied_ns_ : -1) << ','
      << command_.sequence << ',' << command_.source_epoch_ns << ',' << command_.publish_ns << ',' << command_.not_before_ns << ','
      << command_.hold_until_ns << ',' << hold_end_ns_ << ',' << command_.raw_control[0] << ',' << command_.raw_control[1] << ','
      << command_.acceleration[0] << ',' << command_.acceleration[1] << ',' << measured_a_ << ',' << measured_alpha_ << ','
      << measured_a_ - measured_requested_[0] << ',' << measured_alpha_ - measured_requested_[1] << ','
      << measured_interval_source_ns_ << ',' << measured_requested_[0] << ',' << measured_requested_[1] << ',' << desired_l << ',' << desired_r << ','
      << torque_l_ << ',' << torque_r_ << ',' << left_->GetForce(0) << ',' << right_->GetForce(0) << ',' << reaction_l << ',' << reaction_r << ','
      << effort_l_ << ',' << effort_r_ << ',' << wl << ',' << wr << ',' << velocity_l_ << ',' << velocity_r_ << ','
      << radius_ * wl - (sampled_state_[3] - sampled_state_[4] * separation_ / 2) << ','
      << radius_ * wr - (sampled_state_[3] + sampled_state_[4] * separation_ / 2) << ',' << raw_sat_v << ',' << raw_sat_w << ','
      << (std::abs(applied_l - torque_l_) > 1e-12) << ',' << (std::abs(applied_r - torque_r_) > 1e-12) << ','
      << ground_contacts_ << ',' << body_contacts_ << ',' << peer_contacts_ << ',' << wall_contacts_ << ',' << roll_ << ',' << pitch_ << ','
      << synchronous_ << ',' << (gate_ ? gate_->last_wait_s : 0) << ',' << (gate_ ? gate_->deadlines : 0) << ',' << fault_code_ << ','
      << rejected_commands_ << ',' << mass_ << ',' << inertia_ << ',' << sampled_steady_ns_ << ','
      << active_source_steady_ns_ << ',' << steady_ns(received_wall_) << ',' << command_.publish_steady_ns << ','
      << apply_steady_ns_ << ',' << hold_end_steady_ns_ << ',' << left_ground_support_ << ',' << right_ground_support_ << ','
      << execution::startup_rest(startup_sample_) << ',' << startup_admission_.stable_ns() << ',' << (startup_admission_ns_ >= 0) << ','
      << startup_admission_ns_ << ',' << startup_stable_at_admission_ns_ << ',' << startup_first_physics_ns_ << ','
      << (startup_first_physics_ns_ >= 0 ? (startup_admission_ns_ >= 0 ? startup_admission_ns_ : epoch_ns) - startup_first_physics_ns_ : -1) << ','
      << (startup_admission_ns_ >= 0 ? epoch_ns - startup_admission_ns_ : -1) << ','
      << startup_sample_.rim_velocity[0] << ',' << startup_sample_.rim_velocity[1] << ','
      << execution::kStartupMotionSchemaVersion << ',' << startup_motion_sample_.valid << ','
      << startup_motion_sample_.previous_stamp_ns << ',' << startup_motion_sample_.dt_ns;
    for (double value : startup_motion_sample_.velocity) trace_ << ',' << value;
    for (double value : startup_sample_.raw_relative_velocity) trace_ << ',' << value;
    trace_ << ',' << execution::startup_raw_velocity_finite(startup_sample_) << ','
           << startup_motion_sample_.quaternion_unit << ','
           << 1 << ',' << static_cast<int>(plant_sample_.memory_phase) << ',' << plant_sample_.memory_valid << ','
           << plant_sample_.memory_last_force_epoch_ns << ',' << plant_sample_.next_force_epoch_ns << ',' << plant_sample_.next_force_dt_ns << ','
           << plant_sample_.motor_memory_pre_nm[0] << ',' << plant_sample_.motor_memory_pre_nm[1] << ','
           << plant_sample_.last_desired_torque_nm[0] << ',' << plant_sample_.last_desired_torque_nm[1] << ','
           << plant_sample_.last_joint_torque_nm[0] << ',' << plant_sample_.last_joint_torque_nm[1] << ','
           << force_session_.generation() << ',' << plant_model_version_ << ',' << static_cast<int>(command_.execution_scope) << ','
           << command_.qualified << ',' << command_.calibration_session_id << ',' << command_.calibration_profile_id << ','
           << source_apply_memory_bound_ << ',' << apply_memory_.last_force_epoch_ns << ','
            << apply_memory_.memory[0] << ',' << apply_memory_.memory[1] << ",0,0,0,"
            << (calibration_only_ ? 1 : 0) << ',' << c01_guard_.epoch_ns << ',' << c01_guard_.common_sample << ',' << c01_guard_.valid << ','
            << c01_guard_.pair_projection_lower_m << ',' << c01_guard_.wall_lower_m[0] << ',' << c01_guard_.wall_lower_m[1] << ','
            << c01_guard_.tilt_padding_m[0] << ',' << c01_guard_.tilt_padding_m[1] << ',' << c01_guard_.aborted << ','
            << static_cast<std::int32_t>(c01_guard_.code) << ',' << c01_guard_.abort_epoch_ns;
    const bool current_apply = current_main_apply(command_);
    trace_ << ',' << plant_sample_.actuator_metadata_schema_version << ',' << static_cast<int>(plant_sample_.reference_pre_phase)
      << ',' << plant_sample_.reference_pre_valid << ',' << plant_sample_.reference_pre_epoch_ns
      << ',' << plant_sample_.servo_reference_pre[0] << ',' << plant_sample_.servo_reference_pre[1]
      << ',' << (command_.execution_scope == Command::MAIN && command_.source_actuator_metadata_present)
      << ',' << (current_apply && main_apply_binding_.source_packet_bound) << ',' << static_cast<int>(command_.source_memory_phase)
      << ',' << command_.source_reference_pre_valid << ',' << static_cast<int>(command_.source_reference_pre_phase)
      << ',' << command_.source_reference_pre_epoch_ns << ',' << command_.source_servo_reference_pre[0] << ',' << command_.source_servo_reference_pre[1]
      << ',' << command_.source_session_barrier_steady_ns << ',' << command_.source_last_command_sequence << ',' << command_.source_last_command_source_epoch_ns
      << ',' << (current_apply && main_apply_pre_.memory_valid) << ',' << (current_apply && main_apply_pre_.reference_pre_valid)
      << ',' << (current_apply ? static_cast<int>(main_apply_pre_.reference_pre_phase) : 0)
      << ',' << (current_apply ? main_apply_pre_.reference_pre_epoch_ns : -1)
      << ',' << (current_apply ? main_apply_pre_.servo_reference_pre[0] : 0) << ',' << (current_apply ? main_apply_pre_.servo_reference_pre[1] : 0)
      << ',' << (current_apply ? main_apply_binding_.apply_servo_reference_initial[0] : 0)
      << ',' << (current_apply ? main_apply_binding_.apply_servo_reference_initial[1] : 0)
      << ',' << (current_apply && main_apply_binding_.source_apply_reference_pre_equal)
      << ',' << (current_apply && main_apply_binding_.apply_reference_reset_observed)
      << ',' << (current_apply && main_apply_binding_.model_version_present)
      << ',' << main_metadata::code_name(current_apply ? main_apply_binding_.code : main_metadata::Code::Missing);
    const bool main_planner = !calibration_only_ && command_.execution_scope == Command::MAIN && command_.planner_command;
    const auto planner = main_planner ? fleet_planner::read_identity(command_) : fleet_planner::Identity{};
    trace_ << ',' << main_planner << ',' << planner.schema << ',' << planner.fleet_count
      << ',' << planner.session_generation << ',' << planner.session_barrier_steady_ns
      << ',' << planner.job << ',' << planner.phase_origin_ns << ',' << planner.planning_source_ns
      << ',' << planner.target_activation_ns << ',' << planner.valid_until_ns
      << ',' << planner.source_steady_ns << ',' << planner.enqueued_steady_ns
      << ',' << planner.worker_begin_steady_ns << ',' << planner.worker_end_steady_ns
      << ',' << planner.result_ready_steady_ns << ',' << planner.deadline_steady_ns
      << ',' << planner.configuration_version
      << ',' << planner.jointly_ready << ',' << planner_gate_checked_
      << ',' << (planner_gate_checked_ && planner_gate_code_ == fleet_planner::Code::Accepted)
      << ',' << planner_gate_epoch_ns_ << ',' << planner_gate_sequence_ << ',' << static_cast<int>(planner_gate_code_)
      << ',' << diagnostic_execution_
      << ',' << (diagnostic_execution_ && active_ && command_.diagnostic_execution && applied_ns_ == command_.source_epoch_ns)
      << ',' << diagnostic_original20ms_gate_passed_
      << ',' << (diagnostic_execution_ && diagnostic_gate_epoch_ns_ >= 0 && !diagnostic_original20ms_gate_passed_)
      << ',' << diagnostic_gate_wall_wait_s_ << ',' << static_cast<int>(diagnostic_gate_code_) << '\n';
    if (epoch_ns % 1'000'000'000 == 0) { trace_.flush(); report_trace_.flush(); }
  }

  gazebo::physics::ModelPtr model_;
  gazebo::physics::WorldPtr world_;
  gazebo::physics::LinkPtr base_;
  gazebo::physics::JointPtr left_, right_;
  gazebo::event::ConnectionPtr update_;
  gazebo_ros::Node::SharedPtr node_;
  rclcpp::Subscription<Command>::SharedPtr command_sub_, emergency_sub_;
  rclcpp::Subscription<CalibrationCommand>::SharedPtr calibration_sub_;
  std::array<rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr, kMaxFleet> ready_subs_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr observation_ready_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_, truth_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joints_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr metrics_;
  rclcpp::Publisher<ExecutionReport>::SharedPtr reports_;
  rclcpp::Publisher<PlantSample>::SharedPtr plants_;
  std::shared_ptr<SharedPhysicsGate> gate_;
  std::mutex mutex_;
  std::ofstream trace_, report_trace_;
  std::deque<QueuedEmergency> emergency_queue_;
  execution::SourceTimestamps<kSourceTimestampCapacity> source_timestamps_{};
  calibration::MemoryPhaseBuffer motor_memory_{};
  calibration::PreMemory apply_memory_{};
  main_metadata::SourceRing main_sources_{};
  main_metadata::Metadata main_apply_pre_{};
  main_metadata::CommandIdentity main_apply_identity_{};
  main_metadata::ApplyBinding main_apply_binding_{};
  bool main_begin_pre_valid_ = false;
  PlantSample plant_sample_{}, published_plant_{};
  bool source_apply_memory_bound_ = false, calibration_only_ = false, diagnostic_execution_ = false;
  bool planner_gate_checked_ = false, diagnostic_original20ms_gate_passed_ = false;
  std::int64_t planner_gate_epoch_ns_ = -1, diagnostic_gate_epoch_ns_ = -1;
  std::uint64_t planner_gate_sequence_ = 0, diagnostic_gate_sequence_ = 0;
  fleet_planner::Code planner_gate_code_ = fleet_planner::Code::NonPlanner;
  diagnostic::Code diagnostic_gate_code_ = diagnostic::Code::Disabled;
  double diagnostic_gate_wall_wait_s_ = 0.0;
  std::atomic<bool> calibration_pulse_applied_{false};
  std::atomic<bool> c01_abort_latched_{false};
  calibration::GuardDecision c01_guard_{};
  std::atomic<std::uint64_t> plant_session_generation_{0};
  calibration::ForceSessionRecord force_session_;
  std::uint64_t plant_model_version_ = 0;
  std::string calibration_session_id_, calibration_profile_id_;
  int calibration_active_robot_ = -1, calibration_axis_ = -1;
  double calibration_pulse_ = 0.0;
  int calibration_kind_ = 1, calibration_transition_ = 0;
  amr_interfaces::calibration_profile::C02Schedule c02_schedule_;
  execution::StartupAdmission startup_admission_{};
  execution::StartupMotionTracker startup_motion_tracker_{};
  execution::StartupMotion startup_motion_sample_{};
  execution::StartupSample startup_sample_{};
  Command pending_, command_, rejected_command_, stale_command_;
  Steady::time_point pending_wall_{Steady::now()}, received_wall_{Steady::now()}, stale_wall_{Steady::now()};
  std::atomic<std::int64_t> minimum_motion_publish_steady_ns_{steady_ns(Steady::now())};
  std::atomic<std::int64_t> physics_epoch_ns_{0};
  std::atomic<double> physical_v_{0}, physical_w_{0};
  bool pending_new_ = false, active_ = false, synchronous_ = false, force_brake_ = false;
  bool hold_closed_ = true, timing_valid_ = false, watchdog_ = true, rejected_pending_ = false;
  bool stale_pending_ = false;
  std::size_t id_ = 0, count_ = 2;
  std::string name_, rejection_reason_;
  std::int64_t last_update_ns_ = -1, last_source_ns_ = -1, applied_ns_ = -1, received_ns_ = -1;
  std::int64_t pending_received_ns_ = -1, hold_end_ns_ = -1, sampled_epoch_ns_ = -1, rejected_received_ns_ = -1;
  std::int64_t stale_received_ns_ = -1;
  std::int64_t last_truth_ns_ = -1, last_source_published_ns_ = -1;
  std::int64_t measured_interval_source_ns_ = -1;
  std::int64_t sampled_steady_ns_ = -1, source_steady_ns_ = -1, apply_steady_ns_ = -1, hold_end_steady_ns_ = -1;
  std::int64_t active_source_steady_ns_ = -1;
  std::int64_t startup_first_physics_ns_ = -1, startup_admission_ns_ = -1, startup_stable_at_admission_ns_ = -1;
  std::array<double, 5> sampled_state_{}, apply_state_{};
  std::array<double, 2> measured_integral_{}, maximum_net_error_{};
  std::array<double, 2> measured_requested_{};
  std::array<double, 2> slip_{}, maximum_abs_slip_{};
  std::array<bool, 2> wheel_saturated_{}, hold_wheel_saturated_{};
  std::uint32_t ground_contacts_ = 0, body_contacts_ = 0, peer_contacts_ = 0, wall_contacts_ = 0;
  std::uint32_t hold_ground_contacts_ = 0, hold_body_contacts_ = 0, hold_peer_contacts_ = 0, hold_wall_contacts_ = 0;
  bool measurement_gap_ = false, hold_measurement_gap_ = false;
  bool left_ground_support_ = false, right_ground_support_ = false;
  bool contact_fault_ = false, motor_fault_ = false, tilt_fault_ = false, physical_fault_latched_ = false;
  double roll_ = 0, pitch_ = 0;
  nav_msgs::msg::Odometry last_sample_message_;
  double measured_duration_ = 0, measured_a_ = 0, measured_alpha_ = 0;
  double ref_v_ = 0, ref_w_ = 0, torque_l_ = 0, torque_r_ = 0;
  double lag_ = 0.02, delay_ = 0, timeout_ = 0.12, mass_ = 0, inertia_ = 0, radius_ = 0.12, separation_ = 0.48;
  double effort_l_ = 20, effort_r_ = 20, velocity_l_ = 20, velocity_r_ = 20;
  std::string clock_mode_;
  rclcpp::Subscription<std_msgs::msg::Int64>::SharedPtr epoch_complete_sub_;
  std::atomic<int> fault_code_{0};
  std::atomic<std::uint64_t> rejected_commands_{0};
};

bool SharedPhysicsGate::all_registered() const noexcept {
  for (std::size_t i = 0; i < count; ++i) if (!drives[i]) return false;
  return true;
}

void SharedPhysicsGate::calibration_commit_guard(const calibration::GuardDecision& decision) {
  for (std::size_t i = 0; i < count; ++i) if (drives[i] && drives[i]->calibration_only_) {
    drives[i]->capture_c01_guard(decision);
    if (!decision.valid) drives[i]->force_brake_ = true;
    if (decision.aborted && !drives[i]->c01_abort_latched_.exchange(true, std::memory_order_acq_rel)) {
      drives[i]->reject_pending(decision.epoch_ns, calibration::abort_reason(decision.code));
      drives[i]->gate_brake(decision.epoch_ns, 11, calibration::abort_reason(decision.code));
    }
  }
  changed.notify_all();
}

void SharedPhysicsGate::calibration_abort(std::int64_t epoch_ns, calibration::AbortCode code) {
  std::lock_guard<std::mutex> lock(mutex);
  calibration_commit_guard(c01_geometry_guard.abort(epoch_ns, code));
}

void SharedPhysicsGate::calibration_sample_guard(std::int64_t epoch_ns) {
  std::lock_guard<std::mutex> lock(mutex);
  if (last_c01_sample_epoch_ns == epoch_ns) return;
  last_c01_sample_epoch_ns = epoch_ns;
  const bool registered = count == 2 && all_registered();
  std::array<calibration::GuardBody, 2> bodies{};
  bool identity_valid = registered;
  if (registered) {
    for (std::size_t i = 0; i < 2; ++i) {
      auto* drive = drives[i]; drive->sample_plant(epoch_ns);
      identity_valid = identity_valid && drive->calibration_only_ && drive->synchronous_ &&
        drive->plant_model_version_ == drives[0]->plant_model_version_ &&
        drive->calibration_session_id_ == drives[0]->calibration_session_id_ &&
        drive->calibration_profile_id_ == drives[0]->calibration_profile_id_ &&
        drive->calibration_active_robot_ == drives[0]->calibration_active_robot_ &&
        drive->calibration_axis_ == drives[0]->calibration_axis_ && drive->calibration_pulse_ == drives[0]->calibration_pulse_ &&
        drive->calibration_kind_ == drives[0]->calibration_kind_ && drive->calibration_transition_ == drives[0]->calibration_transition_;
      auto& body = bodies[i]; body.epoch_ns = drive->sampled_epoch_ns_; body.state = drive->sampled_state_;
      const auto& pose = drive->plant_sample_.pose_se3; body.quaternion = {pose[3], pose[4], pose[5], pose[6]};
      body.physical_fault = drive->physical_fault_now(); body.contact = drive->body_contacts_ > 0;
      body.tilt_fault = drive->tilt_fault_; body.measurement_gap = drive->measurement_gap_;
      body.previous_force_valid = drive->motor_memory_.before_next(epoch_ns, {drive->torque_l_, drive->torque_r_}).valid;
      const auto& force = drive->motor_memory_.last_force();
      body.raw_saturated = force.raw_saturated[0] || force.raw_saturated[1];
      body.wheel_saturated = force.wheel_saturated[0] || force.wheel_saturated[1];
    }
  }
  calibration_commit_guard(c01_geometry_guard.observe(epoch_ns, registered, identity_valid, bodies));
}

void SharedPhysicsGate::calibration_force_guard(std::int64_t epoch_ns) {
  std::lock_guard<std::mutex> lock(mutex);
  if (last_c01_force_check_epoch_ns == epoch_ns) return;
  last_c01_force_check_epoch_ns = epoch_ns;
  const auto& decision = c01_geometry_guard.decision();
  if (!decision.valid || !all_registered()) { calibration_commit_guard(decision); return; }
  // Called after the common20ms apply and before either robot's SetForce.
  // This predicts only the unchanged coded tracking/IIR saturation; it is
  // not a physical NET/pointwise predictor or an inverse actuator adapter.
  for (std::size_t i = 0; i < count; ++i) {
    auto* drive = drives[i];
    const bool watchdog = !drive->active_ || epoch_ns - drive->last_source_ns_ > std::llround(drive->timeout_ * 1e9) ||
      std::chrono::duration<double>(Steady::now() - drive->received_wall_).count() > 0.5;
    const bool brake = watchdog || drive->command_.brake || drive->force_brake_;
    const bool integrating = !brake && drive->active_ && epoch_ns < drive->command_.hold_until_ns;
    const auto prediction = calibration::predict_legacy_force({drive->sampled_state_[3], drive->sampled_state_[4]},
      {drive->ref_v_, drive->ref_w_}, drive->command_.acceleration, {drive->torque_l_, drive->torque_r_},
      integrating, brake, drive->mass_, drive->inertia_, 0.001);
    if (!prediction.finite || prediction.raw_saturated || prediction.wheel_saturated) {
      calibration_commit_guard(c01_geometry_guard.abort(epoch_ns, !prediction.finite ? calibration::AbortCode::Nonfinite :
        prediction.raw_saturated ? calibration::AbortCode::RawSaturation : calibration::AbortCode::WheelSaturation));
      return;
    }
  }
}
bool SharedPhysicsGate::all_ready() const noexcept {
  for (std::size_t i = 0; i < count; ++i) if (!ready[i]) return false;
  if (drives[0] && drives[0]->diagnostic_execution_ && !observation_ready) return false;
  return true;
}
bool SharedPhysicsGate::all_settled() const noexcept {
  for (std::size_t i = 0; i < count; ++i)
    if (!drives[i] || !drives[i]->startup_admission_.admissible()) return false;
  return true;
}
void SharedPhysicsGate::reset_fault_if_ready() {
  if (fault && all_ready() && all_registered()) {
    bool stopped = true, all_reset = true;
    for (std::size_t i = 0; i < count; ++i) {
      all_reset = all_reset && reset_seen[i];
      stopped = stopped && execution::physical_rest(drives[i]->physical_v_.load(), drives[i]->physical_w_.load());
    }
    if (stopped && all_reset) { fault = false; reset_seen.fill(false); }
  }
}
void SharedPhysicsGate::set_ready(std::size_t id, bool value) {
  std::lock_guard<std::mutex> lock(mutex);
  if (id >= count) return;
  ready[id] = value;
  if (!value && drives[id]) drives[id]->begin_motion_session(steady_ns(Steady::now()));
  if (!value && started && !fault) { fault = true; reset_seen.fill(false); }
  if (!value && fault) reset_seen[id] = true;
  reset_fault_if_ready();
  changed.notify_all();
}
void SharedPhysicsGate::physical_brake(std::int64_t epoch_ns, int code, const char* reason) {
  std::lock_guard<std::mutex> lock(mutex);
  bool already_reported = fault;
  for (std::size_t i = 0; i < count; ++i) if (drives[i]) {
    already_reported = already_reported && drives[i]->physical_fault_latched_;
  }
  if (already_reported) return;
  if (!fault) reset_seen.fill(false);
  fault = true;
  for (std::size_t i = 0; i < count; ++i) if (drives[i]) {
    drives[i]->physical_fault_latched_ = true;
    drives[i]->gate_brake(epoch_ns, code, reason);
  }
  changed.notify_all();
}
void SharedPhysicsGate::halt_lockstep(std::int64_t epoch_ns, const char* reason) {
  if (drives[0]->clock_mode_ != "lockstep") return;
  if (lockstep_trace) lockstep_trace << "{\"source_epoch_ns\":" << epoch_ns
    << ",\"event_steady_ns\":" << steady_ns(Steady::now())
    << ",\"released\":false,\"waited\":true,\"wait_s\":" << last_wait_s
    << ",\"reason\":\"" << reason << "\"}\n" << std::flush;
  drives[0]->world_->SetPaused(true);
}

void SharedPhysicsGate::record_lockstep_release(std::int64_t epoch_ns) {
  if (drives[0]->clock_mode_ == "lockstep" && lockstep_trace) {
    lockstep_trace << "{\"source_epoch_ns\":" << epoch_ns
      << ",\"event_steady_ns\":" << steady_ns(Steady::now())
      << ",\"next_source_epoch_ns\":" << epoch_ns + kPeriodNs
      << ",\"released\":true,\"waited\":true,\"wait_s\":" << last_wait_s
      << ",\"all_commands_received\":true,\"all_commands_applied\":true,\"original20ms_passed\":"
      << (original_source20ms_gate_passed ? "true" : "false") << ",\"commands\":[";
    for (std::size_t i = 0; i < count; ++i) {
      if (i) lockstep_trace << ',';
      lockstep_trace << "{\"robot_id\":" << i << ",\"source_epoch_ns\":" << drives[i]->command_.source_epoch_ns
        << ",\"brake\":" << (drives[i]->command_.brake ? "true" : "false")
        << ",\"sequence\":" << drives[i]->command_.sequence
        << ",\"publish_steady_ns\":" << drives[i]->command_.publish_steady_ns
        << ",\"apply_steady_ns\":" << drives[i]->apply_steady_ns_ << '}';
    }
    lockstep_trace << "]}\n" << std::flush;
  }
}

void SharedPhysicsGate::run(std::int64_t epoch_ns) {
  std::unique_lock<std::mutex> lock(mutex);
  if (last_epoch_ns == epoch_ns || !all_registered()) return;
  last_epoch_ns = epoch_ns;
  for (std::size_t i = 0; i < count; ++i) drives[i]->sample_plant(epoch_ns);
  if (drives[0]->calibration_only_ && (!c01_geometry_guard.decision().valid ||
      c01_geometry_guard.decision().epoch_ns != epoch_ns)) {
    calibration_commit_guard(c01_geometry_guard.decision());
    return;
  }
  for (std::size_t i = 0; i < count; ++i) if (drives[i]->physical_fault_now()) {
    if (!fault || !drives[i]->physical_fault_latched_) {
      if (!fault) reset_seen.fill(false);
      fault = true;
      for (std::size_t j = 0; j < count; ++j) {
        drives[j]->physical_fault_latched_ = true;
        drives[j]->gate_brake(epoch_ns, 7, "fleet_physical_fault_before_source");
      }
    }
    break;
  }
  if (!all_ready()) {
    if (started) for (std::size_t i = 0; i < count; ++i) drives[i]->gate_brake(epoch_ns, 3, "fleet_deactivated");
    if (started) halt_lockstep(epoch_ns, "controller_deactivated");
    return;
  }
  if (fault) {
    halt_lockstep(epoch_ns, "physical_or_execution_fault");
    for (std::size_t i = 0; i < count; ++i) {
      drives[i]->gate_brake(epoch_ns, 1, "synchronous_fault_latched");
      // Fresh plant samples make the explicit rest/qualification recovery
      // condition reachable. No pending motion is released in this branch.
      drives[i]->publish_sample(epoch_ns, started);
    }
    return;
  }
  if (!started && !all_settled()) return;
  const auto begin = Steady::now(); const auto deadline = begin + std::chrono::nanoseconds(kPeriodNs);
  for (std::size_t i = 0; i < count; ++i) drives[i]->source_steady_ns_ = steady_ns(begin);
  if (!started) for (std::size_t i = 0; i < count; ++i) {
    drives[i]->startup_admission_ns_ = epoch_ns;
    drives[i]->startup_stable_at_admission_ns_ = drives[i]->startup_admission_.stable_ns();
    drives[i]->begin_motion_session(steady_ns(begin));
  }
  started = true;
  // Complete the last physical hold before publishing the next source. The
  // following wait occurs before physics integration at this unchanged epoch.
  for (std::size_t i = 0; i < count; ++i) drives[i]->close_hold(epoch_ns);
  for (std::size_t i = 0; i < count; ++i) drives[i]->publish_sample(epoch_ns, true, steady_ns(begin));
  bool interrupted = false;
  const auto available = [this, epoch_ns, begin, &interrupted]() {
    if (!all_ready() || !all_registered()) { interrupted = true; return true; }
    if (drives[0]->clock_mode_ == "lockstep") {
      if (completed_epoch_ns != epoch_ns) return false;
      for (std::size_t i = 0; i < count; ++i)
        if (!drives[i]->pending_matches(epoch_ns) && !drives[i]->lockstep_brake_pending(steady_ns(begin))) return false;
      return true;
    }
    for (std::size_t i = 0; i < count; ++i) if (drives[i]->emergency_pending()) { interrupted = true; return true; }
    for (std::size_t i = 0; i < count; ++i) if (!drives[i]->pending_matches(epoch_ns)) return false;
    return true;
  };
  const bool diagnostic_mode = drives[0]->diagnostic_execution_;
  bool received = false;
  if (diagnostic_mode) {
    // Diagnostic wall time is spent at this unchanged physics source. The
    // original 20ms deadline is still measured; it does not become a pass.
    const auto outcome = lockstep::cycle(changed, lock, begin + std::chrono::seconds(30),
      available, [&] { return interrupted; }, [] {});
    received = outcome == lockstep::Outcome::Released;
  } else {
    received = changed.wait_until(lock, deadline, available);
  }
  last_wait_s = std::chrono::duration<double>(Steady::now() - begin).count();
  original_source20ms_gate_passed = execution::within_deadline(steady_ns(begin), steady_ns(Steady::now()));
  if (!received || interrupted || (!diagnostic_mode && !original_source20ms_gate_passed)) {
    if (!received || !execution::within_deadline(steady_ns(begin), steady_ns(Steady::now()))) ++deadlines;
    fault = true;
    for (std::size_t i = 0; i < count; ++i) {
      if (!drives[i]) continue;
      drives[i]->reject_pending(epoch_ns, interrupted ? "fleet_emergency_interrupted_gate" : "synchronous_20ms_deadline");
      drives[i]->gate_brake(epoch_ns, interrupted ? 2 : 1, interrupted ? "fleet_emergency_interrupted_gate" : "synchronous_20ms_deadline");
    }
    halt_lockstep(epoch_ns, interrupted ? "controller_exit" : "controller_wall_timeout");
    return;
  }
  if (diagnostic_mode && !original_source20ms_gate_passed) ++deadlines;
  if (drives[0]->clock_mode_ == "lockstep") {
    bool brake_cycle = false;
    for (std::size_t i = 0; i < count; ++i) brake_cycle = brake_cycle || drives[i]->lockstep_brake_pending(steady_ns(begin));
    if (brake_cycle) {
      for (std::size_t i = 0; i < count; ++i) {
        if (drives[i]->lockstep_brake_pending(steady_ns(begin))) drives[i]->apply_lockstep_brake(epoch_ns);
        else if (!drives[i]->apply_synchronous(epoch_ns, original_source20ms_gate_passed)) {
          fault = true;
          for (std::size_t j = 0; j < count; ++j) drives[j]->gate_brake(epoch_ns, 2, "lockstep_apply_failure");
          halt_lockstep(epoch_ns, "command_apply_failure");
          return;
        }
      }
      last_wait_s = std::chrono::duration<double>(Steady::now() - begin).count();
      record_lockstep_release(epoch_ns);
      return;
    }
  }
  fleet_planner::Code planner_code = fleet_planner::Code::NonPlanner;
  diagnostic::Code diagnostic_code = diagnostic::Code::Disabled;
  const bool calibration_only = drives[0]->calibration_only_;
  if (calibration_only) {
    // Both validators return before reading a planner/diagnostic wire field.
    planner_code = fleet_planner::validate(nullptr, count, epoch_ns, steady_ns(Steady::now()), true);
    diagnostic_code = diagnostic::validate(nullptr, count, false, true, true, epoch_ns, steady_ns(begin));
  } else {
    bool copied = true, consistent_parameters = true;
    for (std::size_t i = 0; i < count; ++i) {
      copied = drives[i]->copy_pending_gate_views(epoch_ns, planner_commands[i], diagnostic_commands[i]) && copied;
      consistent_parameters = consistent_parameters && drives[i]->diagnostic_execution_ == diagnostic_mode;
    }
    planner_code = copied ? fleet_planner::validate(planner_commands.data(), count, epoch_ns,
      steady_ns(Steady::now())) : fleet_planner::Code::SourceMismatch;
    diagnostic_code = copied && consistent_parameters ? diagnostic::validate(diagnostic_commands.data(), count,
      diagnostic_mode, true, false, epoch_ns, steady_ns(begin)) : diagnostic::Code::ParameterMismatch;
  }
  for (std::size_t i = 0; i < count; ++i)
    drives[i]->record_pending_gate(epoch_ns, planner_code, diagnostic_code, original_source20ms_gate_passed, last_wait_s);
  const bool planner_valid = planner_code == fleet_planner::Code::Accepted || planner_code == fleet_planner::Code::NonPlanner ||
    planner_code == fleet_planner::Code::CalibrationIgnored;
  const bool diagnostic_valid = diagnostic_code == diagnostic::Code::Accepted || diagnostic_code == diagnostic::Code::Disabled ||
    diagnostic_code == diagnostic::Code::CalibrationIgnored;
  if (!planner_valid || !diagnostic_valid) {
    fault = true; reset_seen.fill(false);
    const char* reason = !planner_valid ? fleet_planner::name(planner_code) : diagnostic::name(diagnostic_code);
    for (std::size_t i = 0; i < count; ++i) {
      drives[i]->reject_pending(epoch_ns, reason); drives[i]->gate_brake(epoch_ns, 2, reason);
    }
    halt_lockstep(epoch_ns, reason);
    return;
  }
  // Token/shape validation is part of the original source-to-apply budget.
  // Re-read the real clock after those checks and before the first actuator
  // command. A diagnostic late apply records this miss without changing any
  // original timing-valid or qualified flag.
  const bool preapply_within_original20ms = execution::within_deadline(steady_ns(begin), steady_ns(Steady::now()));
  if (original_source20ms_gate_passed && !preapply_within_original20ms) ++deadlines;
  original_source20ms_gate_passed = preapply_within_original20ms;
  last_wait_s = std::chrono::duration<double>(Steady::now() - begin).count();

  for (std::size_t i = 0; i < count; ++i)
    drives[i]->record_pending_gate(epoch_ns, planner_code, diagnostic_code, original_source20ms_gate_passed, last_wait_s);
  if (!diagnostic_mode && !original_source20ms_gate_passed) {
    fault = true; reset_seen.fill(false);
    for (std::size_t i = 0; i < count; ++i) {
      drives[i]->reject_pending(epoch_ns, "synchronous_20ms_preapply_validation_deadline");
      drives[i]->gate_brake(epoch_ns, 1, "synchronous_20ms_preapply_validation_deadline");
    }
    return;
  }
  for (std::size_t i = 0; i < count; ++i) if (!drives[i]->apply_synchronous(epoch_ns,
      diagnostic_mode ? original_source20ms_gate_passed : true)) {
    fault = true; reset_seen.fill(false);
    for (std::size_t j = 0; j < count; ++j)
      drives[j]->gate_brake(epoch_ns, 2, "fleet_calibration_actual_memory_binding_failure");
    halt_lockstep(epoch_ns, "command_apply_failure");
    return;
  }
  last_wait_s = std::chrono::duration<double>(Steady::now() - begin).count();
  record_lockstep_release(epoch_ns);
  if (!execution::within_deadline(steady_ns(begin), steady_ns(Steady::now()))) {
    if (original_source20ms_gate_passed) ++deadlines;
    original_source20ms_gate_passed = false;
    if (!diagnostic_mode) { fault = true; reset_seen.fill(false); }
    for (std::size_t i = 0; i < count; ++i) {
      drives[i]->timing_valid_ = false;
      drives[i]->diagnostic_original20ms_gate_passed_ = false;
      drives[i]->diagnostic_gate_wall_wait_s_ = last_wait_s;
      if (!diagnostic_mode) drives[i]->gate_brake(epoch_ns, 1, "synchronous_20ms_apply_publish_deadline");
    }
  }
}

GZ_REGISTER_MODEL_PLUGIN(NetDrive);
}  // namespace safe_amr
