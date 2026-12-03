#!/usr/bin/env python3
"""Standalone figure reproduction script (no external styling dependencies).

Reproduces key quantitative figures from the RECAP manuscript directly from
`data/benchmark_results.json` (plus optional extracted Zenodo summary dataset for
the per-run Gazebo clearance distribution in Fig. 5b):
  - Fig. 3 (Study A standard instance: trajectories, swept clearance, Tier-2 counts)
  - Fig. 4 (Native C++ Gazebo latency & 2–8 AMR scalability)
  - Fig. 5 (Gazebo physical scene & per-run minimum swept clearance distribution)

Usage:
    python scripts/reproduce_figures.py --out results/figures [--dataset /path/to/dataset]
"""
from __future__ import annotations

import argparse
import json
import math
import tarfile
import tempfile
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"
C_YELLOW = "#F0E442"


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def corners(x: float, y: float, theta: float, hl: float, hw: float) -> np.ndarray:
    v = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    return np.array([x, y]) + v @ R.T


def plot_fig3_study_a(ssot: dict, out_dir: Path) -> None:
    """Reproduce Fig. 3 by running the deterministic Study A standard instance for RECAP and Poly-CBF."""
    from python_sim.benchmarks.fleet import METHODS, run_trial
    from python_sim.benchmarks.mainline_recovery import common_config, scenario
    from python_sim.benchmarks.stage_one import load_config

    phys = ssot["physical_parameters"]
    hl, hw = phys["robot_half_length_m"], phys["robot_half_width_m"]
    w_corr = ssot["python_benchmarks"]["frozen_studies"]["A"]["width_m"]
    half_w = w_corr / 2.0
    req_mm = phys["pair_clearance_margin_m"] * 1000.0

    base_raw = load_config(ROOT / "configs/mainline_recovery_v3_section8.json")
    scene = scenario(base_raw, w_corr, 12.0)
    scene["trace"] = "compact"
    scene.pop("profile_control_chain", None)
    base_cfg = {"common": common_config(base_raw), "scenario": scene}

    traces = {}
    for m in ("full_local_static_core", "poly_cbf"):
        cfg = deepcopy(base_cfg)
        cfg["method"] = {"name": m, **deepcopy(METHODS[m])}
        traces[m] = run_trial(cfg)

    ours, poly = traces["full_local_static_core"], traces["poly_cbf"]
    states = np.asarray(ours.arrays["states"])
    times = np.asarray(ours.arrays["times"])
    tc = times[1:]
    tp = np.asarray(poly.arrays["times"])[1:]

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.3, 1.0, 1.15]})

    # (a) Trajectories & footprints
    ax = axs[0]
    for sgn in (-1.0, 1.0):
        ax.axhline(sgn * half_w, color="#222222", lw=1.2)
    ax.plot(states[:, 0, 0], states[:, 0, 1], color=C_BLUE, lw=1.3, label="AMR 1 (RECAP)")
    ax.plot(states[:, 1, 0], states[:, 1, 1], color=C_GREEN, lw=1.3, label="AMR 2 (RECAP)")
    for idx in np.linspace(0, len(times) - 1, 5, dtype=int):
        for r, col in ((0, C_BLUE), (1, C_GREEN)):
            ax.add_patch(Polygon(corners(states[idx, r, 0], states[idx, r, 1], states[idx, r, 2], hl, hw),
                                 closed=True, fc=col, ec=col, alpha=0.18, lw=0.7))
    ax.set_xlim(-3.7, 3.7)
    ax.set_ylim(-half_w - 0.14, half_w + 0.14)
    ax.set_xlabel("Corridor $x$ (m)")
    ax.set_ylabel("Lateral $y$ (m)")
    ax.set_title("(a) Study A passage ($W = 1.38$ m)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)

    # (b) Swept clearance lower bounds
    ax = axs[1]
    ax.plot(tc, np.asarray(ours.arrays["pair_clearance_lower_bound"]) * 1000.0, color=C_RED, label="RECAP pair")
    ax.plot(tc, np.asarray(ours.arrays["wall_clearance_lower_bound"]) * 1000.0, color=C_SKY, label="RECAP wall")
    ax.plot(tp, np.asarray(poly.arrays["wall_clearance_lower_bound"]) * 1000.0, color=C_PURPLE, ls="--", label="Poly-CBF wall")
    ax.axhline(req_mm, color="#222222", ls=":", lw=0.9)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Swept clearance LB (mm)")
    ax.set_ylim(0, 140)
    ax.set_title("(b) Continuous clearance", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1)

    # (c) Study A Tier-2 solves summary from SSOT
    ax = axs[2]
    rows_a = ssot["python_benchmarks"]["frozen_studies"]["A"]["rows"]
    keys = [("full", "RECAP", C_BLUE), ("nonrot", "w/o Non-rot.", C_ORANGE),
            ("wall", "w/o 4-vert.", C_RED), ("poly", "Poly-CBF", C_PURPLE)]
    xs = np.arange(len(keys))
    vals = [rows_a[k]["tier2"] for k, _, _ in keys]
    bars = ax.bar(xs, vals, color=[c for _, _, c in keys], edgecolor="#222222", lw=0.6)
    for b, (k, _, _) in zip(bars, keys):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 40,
                f"{rows_a[k]['hard']}/25", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xs, [lbl for _, lbl, _ in keys], rotation=18, ha="right")
    ax.set_ylabel("Total Tier-2 solves (25 seeds)")
    ax.set_title("(c) Hard-certified runs", loc="left")

    fig.tight_layout()
    fig.savefig(out_dir / "Figure_3_study_a.pdf")
    plt.close(fig)


def plot_fig4_timing_scalability(ssot: dict, out_dir: Path) -> None:
    """Reproduce Fig. 4 directly from data/benchmark_results.json."""
    phys = ssot["physical_parameters"]
    gz = ssot["gazebo_stage_d_confirmation"]["cells"]
    scale = ssot["native_core_scalability"]["groups"]

    fig, (ax_gz, ax_sc) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.08, 1.0]})

    methods = [("full", "RECAP"), ("poly", "Poly-CBF"), ("poly_robust", "Poly-rob."), ("dmpc", "DMPC*")]
    x = np.arange(len(methods), dtype=float)
    w = 0.35
    for off, fam, lbl, col in ((-w / 2, "narrow", "Narrow P50/P99", C_BLUE),
                               (w / 2, "nearwall_main", "In-Budget P50/P99", C_ORANGE)):
        p50 = [gz[f"{fam}_{m}"]["task_median_p50_ms"] for m, _ in methods]
        p99 = [gz[f"{fam}_{m}"]["task_median_p99_ms"] for m, _ in methods]
        ax_gz.bar(x + off, p50, width=w * 0.9, color=col, edgecolor="#222222", lw=0.6, label=lbl)
        ax_gz.errorbar(x + off, p50, yerr=[np.zeros(len(p50)), np.maximum(0, np.array(p99) - np.array(p50))],
                       fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.8)
    ax_gz.axhline(phys["budget_ms"], color=C_GREEN, ls="--", lw=1.0, label="20 ms period")
    ax_gz.axhline(phys["replan_ms"], color=C_RED, ls=":", lw=1.0, label="100 ms DMPC*")
    ax_gz.set_yscale("log")
    ax_gz.set_ylim(1.2, 1300)
    ax_gz.set_xticks(x, [lbl for _, lbl in methods])
    ax_gz.set_ylabel("Cycle latency (ms)")
    ax_gz.set_title("(a) Gazebo closed-loop latency", loc="left")
    ax_gz.legend(loc="upper left", ncol=2, fontsize=6.8)

    fleets = ["2", "4", "6", "8"]
    xf = np.arange(len(fleets), dtype=float)
    p50_s = [scale[n]["steady"]["step_ms"][0] for n in fleets]
    p99_s = [scale[n]["steady"]["step_ms"][1] for n in fleets]
    max_s = [scale[n]["steady"]["step_ms"][2] for n in fleets]
    ax_sc.plot(xf, p50_s, "o-", color=C_BLUE, label="Fleet P50")
    ax_sc.plot(xf, p99_s, "s-", color=C_ORANGE, label="Fleet P99")
    ax_sc.plot(xf, max_s, "^--", color=C_RED, label="Fleet Max")
    ax_sc.set_xticks(xf, [f"N={n}\n({scale[n]['active_pairs']} pairs)" for n in fleets])
    ax_sc.set_ylabel("Steady-state step time (ms)")
    ax_sc.set_ylim(0, max(max_s) * 1.2)
    ax_sc.set_title("(b) Native C++ fleet scalability", loc="left")
    ax_sc.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "Figure_4_timing_scalability.pdf")
    plt.close(fig)


def plot_fig5_gazebo_physical(ssot: dict, dataset_path: Path, out_dir: Path) -> None:
    """Reproduce Fig. 5 using the Zenodo per-run summary dataset + data/gazebo_scene_s920106.jpg."""
    with tempfile.TemporaryDirectory() as td:
        if dataset_path.is_file() and dataset_path.name.endswith((".tar.gz", ".tgz")):
            with tarfile.open(dataset_path, "r:gz") as tf:
                tf.extractall(td)
            ds_root = Path(td)
            subs = [p for p in ds_root.iterdir() if p.is_dir()]
            if len(subs) == 1 and (subs[0] / "gazebo_physical_summaries").is_dir():
                ds_root = subs[0]
        else:
            ds_root = dataset_path

        cells = defaultdict(list)
        for p in sorted((ds_root / "gazebo_physical_summaries").glob("*_summary.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            cells[f"{r['profile']}_{r['method']}"].append(
                (r["minimum_true_swept_clearance_m"] * 1000.0, bool(r["physical_contact"]))
            )

    fig, (ax_img, ax_box) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.05, 1.35]})
    img = mpimg.imread(ROOT / "data/gazebo_scene_s920106.jpg")
    ax_img.imshow(img[28:668])
    ax_img.axis("off")
    ax_img.set_title("(a) Gazebo In-Budget Near-Wall", loc="left")

    profiles = [("narrow", "Narrow"), ("nearwall_main", "In-Budget"), ("nearwall_over", "Out-of-Budget")]
    methods = [("full", "RECAP", C_BLUE), ("poly_robust", "Poly-rob.", C_ORANGE),
               ("poly", "Poly-CBF", C_PURPLE), ("dmpc", "DMPC", C_GREEN)]
    rng = np.random.default_rng(0)
    width, gap = 0.18, 0.30
    centers = []
    for pi, (pkey, plab) in enumerate(profiles):
        base = pi * (len(methods) * width + gap)
        for mi, (mkey, mlab, col) in enumerate(methods):
            vals = np.array([v for v, _ in cells[f"{pkey}_{mkey}"]])
            hits = np.array([c for _, c in cells[f"{pkey}_{mkey}"]], bool)
            x = base + mi * width
            ax_box.boxplot(vals, positions=[x], widths=width * 0.7, showfliers=False,
                           boxprops=dict(color=col, lw=0.9), medianprops=dict(color=col, lw=1.2),
                           whiskerprops=dict(color=col, lw=0.7), capprops=dict(color=col, lw=0.7))
            jx = x + rng.uniform(-0.05, 0.05, len(vals))
            ax_box.scatter(jx[~hits], vals[~hits], s=2.0, color=col, alpha=0.45, lw=0)
            ax_box.scatter(jx[hits], vals[hits], s=10, marker="x", color=C_RED, lw=0.7)
        centers.append(base + (len(methods) - 1) * width / 2)
    ax_box.axhline(20.0, color="#222222", ls="--", lw=0.8)
    ax_box.axhline(0.0, color=C_RED, lw=0.8)
    ax_box.set_xticks(centers, [lab for _, lab in profiles])
    ax_box.set_ylabel("Min. true swept clearance (mm)")
    ax_box.set_ylim(-40, 340)
    ax_box.set_title("(b) All 2,154 Gazebo runs", loc="left")
    for _, lab, col in methods:
        ax_box.plot([], [], color=col, lw=1.5, label=lab)
    ax_box.legend(loc="upper right", ncol=2, fontsize=6.6)

    fig.tight_layout()
    fig.savefig(out_dir / "Figure_5_gazebo_physical.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/figures")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional Zenodo summary dataset (.tar.gz or folder) for Fig. 5")
    args = parser.parse_args()

    configure_style()
    args.out.mkdir(parents=True, exist_ok=True)
    ssot = json.loads((ROOT / "data/benchmark_results.json").read_text(encoding="utf-8"))

    plot_fig3_study_a(ssot, args.out)
    plot_fig4_timing_scalability(ssot, args.out)
    if args.dataset is not None:
        plot_fig5_gazebo_physical(ssot, args.dataset, args.out)
    print(f"Saved figures to {args.out}")


if __name__ == "__main__":
    main()
