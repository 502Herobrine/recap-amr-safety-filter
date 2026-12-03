# One atomic world-frame observation shared by all configured local safety filters.
# Header stamp is the source physics time, never the delayed publication time.
std_msgs/Header header
# Robot-major [x(m), y(m), yaw(rad), body_v(m/s), yaw_rate(rad/s)].
# MAIN pose_delay_s trials use historical x/y/yaw with current exact twist.
# /fleet/events records pose acquisition epoch separately from this control tick.
float64[] states
# Robot-major [v_reference, omega_reference].
float64[] references
string[] modes
# Share assigned to robot 0 in two-car trials; cascades use configured ranks.
float64 priority
bool mission_complete
# Delayed-noise trials identify the predeclared clean lead-in and noisy phase.
bool noise_active
# Time spent in the shared upstream task policy, counted in full-chain reports.
float64 guidance_s
# Optional typed plant metadata. The calibration entry uses a separate topic;
# a main controller must not use these direct poses in place of observed states.
uint8 MAIN=0
uint8 CAL_ONLY=1
uint8 observation_scope
PlantSample[] plants
