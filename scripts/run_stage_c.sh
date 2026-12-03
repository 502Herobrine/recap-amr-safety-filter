#!/usr/bin/env bash
set -eo pipefail
stage_c_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$stage_c_root"
unset LD_PRELOAD AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH GAZEBO_PLUGIN_PATH LD_LIBRARY_PATH PYTHONPATH
source /opt/ros/humble/setup.bash
source .venv/bin/activate
source ros2_gazebo_ws/install/local_setup.bash
export PYTHONPATH="$PWD/ros2_gazebo_ws/src/distributed_controller:$PYTHONPATH:$PWD"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GAZEBO_MODEL_DATABASE_URI=''
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-90}" GAZEBO_MASTER_URI="${GAZEBO_MASTER_URI:-http://127.0.0.1:11380}"
exec python -B scripts/stage_c_pilot.py "$@"
