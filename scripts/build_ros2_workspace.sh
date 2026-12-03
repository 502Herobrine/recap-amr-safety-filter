#!/usr/bin/env bash
set -eo pipefail
stage3_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$stage3_root"
source /opt/ros/humble/setup.bash
if [[ ! -x .venv/bin/python ]]; then
  /usr/bin/python3 -m venv --system-site-packages .venv
fi
source .venv/bin/activate
python -c 'import sys; assert sys.version_info[:2] == (3, 10), "Humble requires Python 3.10"'
python -m pip install -r ros2_gazebo_ws/requirements.txt
export CMAKE_BUILD_PARALLEL_LEVEL=1
export MAKEFLAGS=-j1
nice -n 10 python -m colcon --log-base ros2_gazebo_ws/log build \
  --base-paths ros2_gazebo_ws/src --build-base ros2_gazebo_ws/build \
  --install-base ros2_gazebo_ws/install --symlink-install \
  --parallel-workers 1 \
  --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  "-DPython3_EXECUTABLE=$stage3_root/.venv/bin/python" \
  "-DPYTHON_EXECUTABLE=$stage3_root/.venv/bin/python"
