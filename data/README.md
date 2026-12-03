# Benchmark Summary Data (`data/`)

- `benchmark_results.json`: Compact single-source-of-truth summary of all physical parameters, Python Studies A–E metrics (2,704 runs), ROS 2 / Gazebo physical outcomes (2,154 runs), CPU-pinned latency quantiles (240 runs), and native C++ $N \in \{2,4,6,8\}$ scalability timings reported in the manuscript.
- `gazebo_scene_s920106.jpg` & `gazebo_scene_s920106.json`: Overhead Gazebo Classic 11 rendering and logged true poses for the median-clearance In-Budget Near-Wall run (`s920106`) used in Fig. 5(a).

## Full Frozen Summary Dataset (Zenodo)

The complete per-task audited summary archive (`recap-amr-benchmark-dataset-v1.tar.gz`, ~2.9 MB compressed) containing all 2,154 Gazebo physical-outcome task summaries, all 240 CPU-pinned timing task summaries, the full 2,704-run Python study summary, responsibility-projection activation statistics, native C++ scalability records, and protocol SHA-256 digests is archived on Zenodo:

- **DOI:** [https://doi.org/10.5281/zenodo.24775508](https://doi.org/10.5281/zenodo.24775508) (`10.5281/zenodo.24775508`)

Use `scripts/verify_dataset_reproduction.py` to independently recompute every cell in `benchmark_results.json` from the Zenodo archive.
