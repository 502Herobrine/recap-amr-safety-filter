# Source observation stamp, used to reject late or reordered commands.
std_msgs/Header header
# Held NET acceleration [m/s^2, rad/s^2], after damping compensation.
float64[2] acceleration
# Brake requests bounded local stopping; zero acceleration alone means coast.
bool brake
# Native controller execution contract. Zero sequence denotes a legacy command.
uint64 sequence
# Equal to header.stamp, shared by all commands produced from one observation.
int64 source_epoch_ns
int64 receipt_ns
int64 receipt_steady_ns
int64 publish_ns
int64 publish_steady_ns
# A native motion command may only begin in this declared application window.
int64 not_before_ns
int64 not_after_ns
# End of the certified hold; applying late must not silently shift this endpoint.
int64 hold_until_ns
float64[2] raw_control
bool qualified
# Old accepted history consumed by this candidate; -1 means unavailable.
int64 history_epoch
# Metadata is informational on the unchanged MAIN path. CAL_ONLY is available
# only through CalibrationCommand, never by setting qualified=true.
uint8 MAIN=0
uint8 CAL_ONLY=1
uint8 execution_scope
uint64 plant_model_version
uint64 plant_session_generation
int64 source_plant_epoch_ns
int64 source_memory_last_force_epoch_ns
uint8 source_memory_phase
float64[2] source_motor_memory_pre_nm
string calibration_session_id
string calibration_profile_id

# Optional MAIN source provenance only; does not change qualified/history/timing.
bool source_actuator_metadata_present
uint32 source_actuator_metadata_schema_version
int64 source_session_barrier_steady_ns
bool source_reference_pre_valid
uint8 source_reference_pre_phase
int64 source_reference_pre_epoch_ns
float64[2] source_servo_reference_pre
uint64 source_last_command_sequence
int64 source_last_command_source_epoch_ns

# Explicit common fleet DMPC owner: one immutable joint plan and its actual
# worker/job provenance. Per-command source/apply/20ms hold gates still apply.
# Non-planner MAIN and CAL_ONLY never gain planning or history authority.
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

# Explicit diagnostic node+plugin mode. Original qualified remains unchanged.
# Only the original same-source synchronous 20ms command shape is executable.
bool diagnostic_execution
