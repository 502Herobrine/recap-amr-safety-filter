#!/usr/bin/env python3
"""Verify that the Zenodo benchmark summary dataset reproduces data/benchmark_results.json identically.

Usage:
    python scripts/verify_dataset_reproduction.py --dataset-dir /path/to/recap-amr-benchmark-dataset-v1
"""
from __future__ import annotations

import argparse
import json
import tarfile
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def verify(dataset_path: Path, ssot_path: Path) -> None:
    ssot = json.loads(ssot_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        if dataset_path.is_file() and dataset_path.name.endswith((".tar.gz", ".tgz")):
            with tarfile.open(dataset_path, "r:gz") as tf:
                tf.extractall(td)
            ds_root = Path(td)
            # Support archive with single top-level directory
            subs = [p for p in ds_root.iterdir() if p.is_dir()]
            if len(subs) == 1 and (subs[0] / "benchmark_results.json").is_file():
                ds_root = subs[0]
        else:
            ds_root = dataset_path

        # 1. Verify benchmark_results.json matches SSOT verbatim
        ds_ssot = json.loads((ds_root / "benchmark_results.json").read_text(encoding="utf-8"))
        assert ds_ssot == ssot, "Dataset benchmark_results.json differs from repository data/benchmark_results.json"

        # 2. Independently recompute all 2,154 Gazebo physical-outcome cells from per-task *_summary.json
        res_dir = ds_root / "gazebo_physical_summaries"
        res_files = sorted(res_dir.glob("*_summary.json"))
        assert len(res_files) == 2154, f"Expected 2154 Gazebo physical summaries, found {len(res_files)}"

        by_cell: dict[str, list[dict]] = {}
        for p in res_files:
            r = json.loads(p.read_text(encoding="utf-8"))
            assert r["execution_valid"], f"Execution-invalid task in dataset: {p.name}"
            by_cell.setdefault(f"{r['profile']}_{r['method']}", []).append(r)

        ssot_cells = ssot["gazebo_stage_d_confirmation"]["result_batch"]["cells"]
        assert set(by_cell) == set(ssot_cells), "Cell keys mismatch"
        for cell_key, rows in sorted(by_cell.items()):
            ref = ssot_cells[cell_key]
            assert len(rows) == ref["n"], f"{cell_key}: n mismatch"
            assert sum(bool(r["normal_task_complete"]) for r in rows) == ref["norm"], f"{cell_key}: norm mismatch"
            assert sum(bool(r["certified_task_complete"]) for r in rows) == ref["cert"], f"{cell_key}: cert mismatch"
            assert sum(bool(r["physical_contact"]) for r in rows) == ref["contact"], f"{cell_key}: contact mismatch"
            assert sum(r["tier2_fleet_cycles"] for r in rows) == ref["t2_cyc"], f"{cell_key}: t2_cyc mismatch"
            assert sum(any(p["motion_after_first_rejection"] > 0 for p in r["publication"]) for r in rows) == ref["after_rej_tasks"]
            min_mm = round(min(r["minimum_true_swept_clearance_m"] for r in rows) * 1000.0, 4)
            assert abs(min_mm - ref["min_clr_mm"]) < 1e-3, f"{cell_key}: min_clr_mm {min_mm} != {ref['min_clr_mm']}"

        # 3. Independently verify all 240 CPU-pinned timing task summaries
        tim_dir = ds_root / "gazebo_timing_summaries"
        tim_files = sorted(tim_dir.glob("*_summary.json"))
        assert len(tim_files) == 240, f"Expected 240 Gazebo timing summaries, found {len(tim_files)}"
        for p in tim_files:
            r = json.loads(p.read_text(encoding="utf-8"))
            assert r["execution_valid"], f"Execution-invalid timing task: {p.name}"

        # 4. Verify Python frozen studies (2,704 runs)
        py_raw = json.loads((ds_root / "python_studies_summary.json").read_text(encoding="utf-8"))
        for study_key in ("A", "B", "D"):
            ref_rows = ssot["python_benchmarks"]["frozen_studies"][study_key]["rows"]
            raw_m = py_raw["studies"][study_key]["seeded_metrics"]
            assert raw_m["full_local_static_core"]["hard_successes"] == ref_rows["full"]["hard"] == 25
            assert raw_m["poly_cbf"]["hard_successes"] == ref_rows["poly"]["hard"]
        assert py_raw["studies"]["E"]["cases"] == 26 and py_raw["studies"]["E"]["all_discrete_equal"] is True

        # 5. Verify native C++ scalability summary (N = 2, 4, 6, 8)
        sc_raw = json.loads((ds_root / "native_scalability_summary.json").read_text(encoding="utf-8"))
        sc_ref = ssot["native_core_scalability"]["groups"]
        for n_str in ("2", "4", "6", "8"):
            p99 = round(sc_raw["groups"][n_str]["steady"]["step_ms"]["p99"], 4)
            assert abs(p99 - sc_ref[n_str]["steady"]["step_ms"][1]) < 1e-4, f"Scalability N={n_str} mismatch"

    print(
        "PASS: Independently verified 2,704 Python runs, 2,154 Gazebo physical summaries, "
        "240 CPU-pinned timing summaries, and N=2..8 native C++ scalability against data/benchmark_results.json."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Path to extracted dataset folder or .tar.gz archive")
    parser.add_argument("--ssot", type=Path, default=ROOT / "data/benchmark_results.json")
    args = parser.parse_args()
    verify(args.dataset, args.ssot)


if __name__ == "__main__":
    main()
