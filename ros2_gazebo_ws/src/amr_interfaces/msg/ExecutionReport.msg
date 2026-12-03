# Native physics acknowledgement. header.stamp is the report physics time.
std_msgs/Header header
uint32 robot_id
uint64 sequence
int64 source_epoch_ns
int64 receipt_ns
int64 publish_ns
int64 planned_apply_ns
int64 apply_ns
int64 hold_until_ns
# Actual end of a completed hold, or the interruption/rejection time.
int64 hold_end_ns
# Same-host monotonic wall times; simulation pause cannot erase these intervals.
int64 source_steady_ns
int64 command_receipt_steady_ns
int64 publish_steady_ns
int64 apply_steady_ns
int64 hold_end_steady_ns
float64[2] raw_control
float64[2] requested_net
float64[2] measured_net_mean
float64[2] maximum_net_error
# Direct plugin plant states at application and actual hold termination.
# World [x,y,yaw,body_v,yaw_rate]; these are not quantized observations.
float64[5] apply_state
float64[5] end_state
# Physical classification is independent of the original timing-valid bit.
# Saturation, slip and finite model residuals are recorded without becoming a
# hardware-fault latch. Contacts, nonfinite plant data and missing ticks brake.
bool measurement_available
uint32 ground_contacts
uint32 body_contacts
uint32 peer_contacts
uint32 wall_contacts
float64 roll
float64 pitch
bool[2] wheel_saturated
float64[2] maximum_abs_slip
bool measurement_gap
bool physical_contact_fault
bool motor_fault
bool tilt_fault
bool physical_fault
int32 physics_fault_code
# receipt=0, apply=1, hold_end=2, rejected=3, brake=4, watchdog=5.
uint8 phase
bool valid
bool complete
bool brake
bool watchdog
int64 history_epoch
string reason
# Phase-correct source and actual-apply memory. Original valid/complete fields
# retain their timing meaning; original qualification is reported separately.
uint8 execution_scope
bool original_qualified
uint64 plant_model_version
string calibration_session_id
string calibration_profile_id
uint64 plant_session_generation
int64 source_memory_last_force_epoch_ns
float64[2] source_motor_memory_pre_nm
uint8 apply_memory_phase
int64 apply_memory_last_force_epoch_ns
float64[2] apply_motor_memory_pre_nm
bool source_apply_memory_bound
bool independent_gain_supported
bool pointwise_supported
bool finite_supported
bool c01_guard_observed
int64 c01_guard_epoch_ns
bool c01_guard_valid
float64 c01_guard_pair_projection_lower_m
float64[2] c01_guard_wall_lower_m
float64[2] c01_guard_tilt_padding_m
bool c01_abort
int32 c01_abort_code
int64 c01_abort_epoch_ns

# Optional MAIN metadata diagnostics, separate from original valid/qualified.
bool source_actuator_metadata_present
bool source_actuator_metadata_bound
uint8 source_memory_phase
bool source_reference_pre_valid
uint8 source_reference_pre_phase
int64 source_reference_pre_epoch_ns
float64[2] source_servo_reference_pre
# Actual old internal reference before replacing the command and before reset.
bool apply_memory_valid
bool apply_reference_pre_valid
uint8 apply_reference_pre_phase
int64 apply_reference_pre_epoch_ns
float64[2] apply_servo_reference_pre
# Original actual-speed/zero initialization, before first NET*dt integration.
float64[2] apply_servo_reference_initial
bool source_apply_reference_pre_equal
bool apply_reference_reset_observed
# Presence of an actual declared token, never model/gain/pointwise support.
bool actuator_model_version_present

# Echoed authoritative planner identity; checked before actual fleet apply.
# These fields do not replace original valid/complete/NET evidence.
bool planner_command
uint32 planner_identity_schema_version
uint32 planner_fleet_count
uint64 planner_owner_session_generation
int64 planner_owner_session_barrier_steady_ns
uint64 planner_job
int64 planner_phase_origin_ns
int64 planner_planning_source_ns
int64 planner_target_activation_ns
int64 planner_valid_until_ns
int64 planner_source_steady_ns
int64 planner_enqueued_steady_ns
int64 planner_worker_begin_steady_ns
int64 planner_worker_end_steady_ns
int64 planner_result_ready_steady_ns
int64 planner_deadline_steady_ns
uint64 planner_configuration_version
bool planner_jointly_ready
bool planner_gate_checked
bool planner_gate_accepted
int64 planner_gate_epoch_ns
uint8 planner_gate_code

# Diagnostic execution cannot count as an original execution-contract pass.
bool diagnostic_execution
bool diagnostic_same_epoch_apply
bool diagnostic_original20ms_gate_passed
bool diagnostic_source20ms_missed
float64 diagnostic_gate_wall_wait_s
uint8 diagnostic_gate_code
