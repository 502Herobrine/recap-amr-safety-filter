#!/usr/bin/env bash
# Build and run the native C++ 2–8 AMR fleet control-step scalability benchmark.
set -eo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$REPO_ROOT/results/scalability}"
cd "$REPO_ROOT"

if [[ ! -x ros2_gazebo_ws/build/amr_control_core/benchmark_scalability_native ]]; then
  echo "Building ROS 2 / C++ workspace first..."
  bash scripts/build_ros2_workspace.sh
fi

export LD_LIBRARY_PATH="$REPO_ROOT/ros2_gazebo_ws/build/amr_control_core:${LD_LIBRARY_PATH:-}"
mkdir -p "$OUT_DIR"
taskset -c 0 "$REPO_ROOT/ros2_gazebo_ws/build/amr_control_core/benchmark_scalability_native" \
  "$REPO_ROOT/configs/stage_c_native_full.json" "$OUT_DIR"
echo "Scalability benchmark complete -> $OUT_DIR/scalability_summary.json"
