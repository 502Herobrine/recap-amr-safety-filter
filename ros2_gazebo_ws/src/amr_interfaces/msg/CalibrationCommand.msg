# Explicit independent calibration transport; this is not a Tier-1 command.
# command.qualified must be false and history_epoch must be -1.
# The plugin accepts this topic only with its immutable calibration_only flag.
NetCommand command
string calibration_session_id
string profile_id
uint32 active_robot_id
uint8 axis
float64 signed_pulse
