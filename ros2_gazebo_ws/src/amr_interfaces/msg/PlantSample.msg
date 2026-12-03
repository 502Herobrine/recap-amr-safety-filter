# One direct plugin sample, captured before this robot's next IIR update.
# Kinematics are diagnostic/calibration information; main control continues
# to consume only the declared observed states in FleetObservation.
uint8 PRE_NEXT_IIR=1
uint8 MAIN=0
uint8 CAL_ONLY=1
std_msgs/Header header
uint32 robot_id
uint32 fleet_count
uint64 session_generation
int64 session_barrier_steady_ns
int64 sample_steady_ns
int64 source_steady_ns
uint64 plant_model_version
string calibration_session_id
string calibration_profile_id
uint8 execution_scope
uint8 memory_phase
bool memory_valid
int64 memory_last_force_epoch_ns
int64 next_force_epoch_ns
int64 next_force_dt_ns
# Internal IIR memory, not the truncated joint output; units Nm.
float64[2] motor_memory_pre_nm
float64[2] last_desired_torque_nm
float64[2] last_joint_torque_nm
float64[2] last_raw_request
float64[2] last_unclipped_raw_request
bool[2] last_raw_saturated
bool[2] last_wheel_saturated
uint64 last_command_sequence
int64 last_command_source_epoch_ns
float64 motor_time_constant_s
float64 next_iir_beta
float64 assembled_mass_kg
float64 assembled_yaw_inertia_kg_m2
float64 wheel_radius_m
float64 wheel_separation_m
float64[2] wheel_effort_limit_nm
# Direct [x,y,yaw,body_v,yaw_rate], not a noise-free replacement for main states.
float64[5] state
# Direct WorldPose [x,y,z,qx,qy,qz,qw].
float64[7] pose_se3
float64[6] raw_world_twist
float64[6] raw_relative_twist
bool pose_increment_valid
int64 pose_previous_epoch_ns
int64 pose_increment_dt_ns
float64[6] pose_increment_velocity
float64[2] rim_velocity_m_s
float64[2] wheel_slip_m_s
bool left_ground_support
bool right_ground_support
uint32 ground_contacts
uint32 body_contacts
uint32 peer_contacts
uint32 wall_contacts
bool physical_fault
bool measurement_gap
int32 startup_motion_schema_version
bool startup_admitted
int64 startup_admission_ns
int64 startup_stable_ns
# These are authority flags, not inferred from measured 1ms means.
bool independent_gain_supported
bool pointwise_supported
bool finite_supported
# CAL_ONLY every1ms common geometry monitor; no NET/pointwise authority.
bool c01_guard_observed
int64 c01_guard_epoch_ns
bool c01_guard_valid
float64 c01_guard_pair_projection_lower_m
float64[2] c01_guard_wall_lower_m
float64[2] c01_guard_tilt_padding_m
bool c01_abort
int32 c01_abort_code
int64 c01_abort_epoch_ns

# MAIN optional actuator metadata schema2. Captured with motor PRE at Begin,
# before command apply/reset and before reference integration, never at publish.
uint32 actuator_metadata_schema_version
uint8 reference_pre_phase
bool reference_pre_valid
int64 reference_pre_epoch_ns
# Real internal [ref_v (m/s), ref_w (rad/s)] before the next integration.
float64[2] servo_reference_pre
