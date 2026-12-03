# RECAP: Certified Distributed Safety Filtering for Rectangular Differential-Drive Mobile Robots in Narrow Corridors

Official code repository accompanying the manuscript *"RECAP: Certified Distributed Safety Filtering for Rectangular Differential-Drive Mobile Robots in Narrow Corridors"*.

**Author:** Tong Hu (`t_hu@stu.cqu.edu.cn`), College of Mechanical and Vehicle Engineering, Chongqing University, Chongqing 400044, China.

**Benchmark Dataset (Zenodo):** [https://doi.org/10.5281/zenodo.24775508](https://doi.org/10.5281/zenodo.24775508) (`10.5281/zenodo.24775508`).

---

## Overview

**RECAP** (**Re**ctangular **C**ertificates with **A**llocated **P**airwise responsibility) is a distributed two-tier quadratic-program safety filter for rectangular differential-drive autonomous mobile robots (AMRs) sharing narrow aisles under finite acceleration bounds, sampled actuation ($\Delta t = 20\text{ ms}$), and bounded localization error. It integrates:

1. **Certified Rectangular Pair Geometry**: Smooth Separating-Axis Theorem (SAT) certificates combined with vertex-pair barrier rows on an $\mathrm{SE}(2)$-equivariant non-rotating wall basis, bounding yaw sensitivity independently of inter-robot separation.
2. **Four-Vertex Wall Braking & Sampled-Data Bounds**: Globally $C^1$-extended square-root braking barriers and closed-form directional sampled-data remainders certifying continuous-time clearance over each $20\text{ ms}$ zero-order hold under bounded pose error.
3. **Full-Real Responsibility Allocation**: Closed-form projection onto the exact feasible responsibility interval over each robot's static support polygon (wall-constrained admissible input set), paired with multirow witness recovery.

### Key Validated Results

| Benchmark | Protocol | RECAP Outcome |
| --- | --- | --- |
| Python Numerical Studies A–E | 2,704 runs (single-factor ablations, width sweep $1.30\text{–}2.40\text{ m}$, 4-AMR crossing, $\mathrm{SE}(2)$ equivariance) | 25/25 hard-certified in Studies A, B, D; 25/25 across $1.38\text{–}2.40\text{ m}$ (24/25 at $1.30\text{ m}$); 26/26 exact $\mathrm{SE}(2)$ equivariance |
| ROS 2 / Gazebo Primary Profiles | 598 runs (Narrow + In-Budget Near-Wall, 1 kHz ODE physics, 20 ms motor lag) | 598/598 (100%) zero-slack certified completions, 0 contacts (pooled 95% violation upper bound 0.50%) |
| ROS 2 / Gazebo Out-of-Budget Stress | 60 runs ($30\text{ mm}$, $1.5^\circ$ wall bias beyond $3.98\text{ mm}$ budget) | 47/60 certified completions + 13/60 fail-safe brakes; **0/60 uncertified motion commands** (min clearance $47.38\text{ mm}$) |
| Real-Time C++ Performance | 240 CPU-pinned Gazebo timing runs + $N \in \{2,4,6,8\}$ native fleet steps | **3.94 ms** P99 cycle latency within 20 ms period; **3.41 ms** P99 fleet step for 8 interacting AMRs (28 pairs) |

---

## Repository Structure

```text
recap-amr-safety-filter/
├── python_sim/          # Core RECAP filter, 2nd-order diff-drive dynamics, baselines (Poly-CBF, DMPC, Disk-HOCBF, NH-ORCA), Studies A–E harness
├── ros2_gazebo_ws/src/  # Native C++ ROS 2 Humble / Gazebo Classic 11 packages (amr_control_core, amr_description, amr_interfaces, distributed_controller, warehouse_worlds)
├── configs/             # Frozen JSON protocols, seed manifests, and SHA-256 digests
├── data/                # Single-source-of-truth benchmark summary (benchmark_results.json) & Gazebo scene snapshot
├── scripts/             # Reproducible entry points for Studies A–E, theoretical claim checks, C++ scalability, dataset verification, and figure plotting
└── tests/               # Unit and integration tests covering geometry, sampled-data bounds, responsibility allocation, and baselines
```

---

## Quick Start (Python Simulation & Verification)

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,plots]"
# Optional acceleration and DMPC baseline dependencies:
# pip install -e ".[full]"
```

### 1. Run Unit Tests & Mathematical Claim Verification

```bash
pytest -q
python scripts/verify_theory_claims.py
```

### 2. Run Numerical Studies (Quick Smoke Test or Full 2,704-Run Suite)

```bash
# Fast smoke check (~10 s): Study A (RECAP, w/o Non-rot., Poly-CBF) + Study E SE(2) equivariance
python scripts/run_python_studies.py --quick --workers 4

# Full manuscript reproduction (requires optional `.[full]` extras for CasADi/IPOPT DMPC and Numba)
python scripts/run_python_studies.py --studies all --seeds 25 --workers 4
```

### 3. Verify Frozen Zenodo Dataset & Reproduce Figures

Download the frozen benchmark summary archive (`recap-amr-benchmark-dataset-v1.tar.gz`, ~2.9 MB) from Zenodo, then run:

```bash
# Independently recompute and verify every metric against data/benchmark_results.json
python scripts/verify_dataset_reproduction.py --dataset /path/to/recap-amr-benchmark-dataset-v1.tar.gz

# Reproduce manuscript quantitative figures (Figs. 3–5)
python scripts/reproduce_figures.py --out results/figures --dataset /path/to/recap-amr-benchmark-dataset-v1.tar.gz
```

---

## Native C++ / ROS 2 Humble / Gazebo Classic 11 Reproduction

Tested on Ubuntu 22.04 with ROS 2 Humble Hawksbill, Gazebo Classic 11.10.2, `gazebo_ros_pkgs` 3.9.0, and Python 3.10.

### 1. Build the Five ROS 2 Packages

```bash
bash scripts/build_ros2_workspace.sh
```

### 2. Run the Native C++ 2–8 AMR Scalability Benchmark (Table 4 Panel B)

```bash
bash scripts/run_scalability_bench.sh results/scalability
```

### 3. Run Single-Task or Batch Gazebo Rigid-Body Experiments (Table 3 & Table 4 Panel A)

```bash
# Example: inspect available protocol options for narrow / nearwall_main / nearwall_over
bash scripts/run_stage_c.sh --help
```

---

## License

This project is released under the [MIT License](LICENSE).

## Citation

If you find this repository or benchmark dataset useful in your research, please cite:

```bibtex
@misc{hu2026recap_dataset,
  author    = {Hu, Tong},
  title     = {{RECAP}: Frozen Benchmark Summary Dataset for Rectangular Differential-Drive Multi-AMR Safety Filtering in Narrow Corridors},
  publisher = {Zenodo},
  version   = {1.0.0},
  year      = {2026},
  doi       = {10.5281/zenodo.24775508},
  url       = {https://doi.org/10.5281/zenodo.24775508}
}
```
