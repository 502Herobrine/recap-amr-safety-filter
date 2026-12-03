"""Scan real backup admission near one wall, retaining all rejected cases/times.

The finite world retains the other walls, far from the trajectory. Grid values
refer to the smooth wall certificate h (clearance above the configured safety
margin), not raw vertex clearance. This is a deterministic candidate-policy
scan, not an estimate of the probability that any safe backup exists.
"""

from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from python_sim.backup import BackupAdmissionChecker
from python_sim.core.smooth_sat_cbf import wall_geometry
from python_sim.dynamics.diff_drive_2nd_order import State

from .latency import environment, statistics
from .stage_one import ExperimentResult, load_config, make_filter
from .world import CorridorWorld


def state_at_wall_gap(controller, gap: float, speed: float, omega: float, theta=0.0):
    """Construct the requested top-wall h, recording rather than masking roundoff."""
    top = next(w for w in controller.walls if w.label == "top")
    at_origin = wall_geometry([0, 0, theta], top, controller.shapes[0], controller.geometry)
    state = State(0, at_origin.value - gap, theta, speed, omega)
    actual = wall_geometry(state.q, top, controller.shapes[0], controller.geometry).value
    return state, actual


def scan_boundary(common=None, *, points=21, repeats=3, warmup=10, progress=None):
    if points < 2 or repeats < 1 or warmup < 0:
        raise ValueError("Require at least two grid points, positive repeats, nonnegative warmup")
    common = deepcopy(load_config()["common"] if common is None else common)
    world = CorridorWorld(-10, 10, 1.6)
    c = make_filter(common, world, 1)
    substeps = common.get("safety_substeps", 10)
    checker = BackupAdmissionChecker(c, substeps=substeps)
    hs, vs, omegas = np.linspace(0, 0.06, points), np.linspace(0, 0.6, points), [-0.05, 0, 0.05]
    parameters = np.array([(h, v, w) for w in omegas for v in vs for h in hs])
    states, actual_h = zip(*(state_at_wall_gap(c, *p) for p in parameters), strict=True)
    for _ in range(warmup):
        checker.assess([states[-1]])
    measured, cpu = np.empty((len(states), repeats)), np.empty((len(states), repeats))
    accepted, geometry, rows, stop_times, min_h, residual, wall_bound, horizon_steps = (
        [] for _ in range(8)
    )
    reasons, witnesses = [], {}
    for k, state in enumerate(states):
        for repeat in range(repeats):
            cpu_start, wall_start = time.thread_time_ns(), time.perf_counter_ns()
            admission = checker.assess([state])
            measured[k, repeat] = (time.perf_counter_ns() - wall_start) / 1e6
            cpu[k, repeat] = (time.thread_time_ns() - cpu_start) / 1e6
        m = admission.metrics
        accepted.append(admission.accepted)
        geometry.append(m["geometry_verified"])
        rows.append(m["backup_common_feasible"])
        stop_times.append(m["stop_time_s"])
        min_h.append(m["minimum_sampled_h"])
        residual.append(m["minimum_backup_constraint_residual"])
        wall_bound.append(m["wall_clearance_lower_bound_m"])
        horizon_steps.append(len(admission.arrays["controls"]))
        codes = sorted({issue.code for issue in admission.issues})
        reasons.append("|".join(codes))
        category = "accepted" if admission.accepted else "+".join(codes)
        if category not in witnesses:
            witnesses[category] = {
                "index": k,
                "requested_h_v_omega": parameters[k],
                "initial_state": state.as_array(),
                "summary": admission.summary(),
            }
        if progress is not None and (k + 1) % points**2 == 0:
            progress(k + 1, len(states))
    arrays = {
        "parameters_h_v_omega": parameters,
        "initial_states": np.array([s.as_array() for s in states]),
        "actual_initial_h": np.array(actual_h),
        "accepted": np.array(accepted),
        "geometry_verified": np.array(geometry),
        "common_feasible": np.array(rows),
        "stop_time_s": np.array(stop_times),
        "prediction_steps_including_hold": np.array(horizon_steps),
        "minimum_h": np.array(min_h),
        "minimum_residual": np.array(residual),
        "wall_clearance_lower_bound": np.array(wall_bound),
        "reason_codes": np.array(reasons),
        "wall_ms": measured,
        "thread_cpu_ms": cpu,
    }
    summary = {
        "schema_version": 1,
        "environment": environment(),
        "grid_states": len(states),
        "repeats": repeats,
        "warmup": warmup,
        "accepted": int(np.sum(accepted)),
        "rejected": int(np.sum(~arrays["accepted"])),
        "geometry_safe_but_control_infeasible": int(
            np.sum(arrays["geometry_verified"] & ~arrays["common_feasible"])
        ),
        "wall_ms": statistics(measured, 10),
        "thread_cpu_ms": statistics(cpu, 10),
        "thread_clock_resolution_s": time.get_clock_info("thread_time").resolution,
        "timing_scope": "entire fresh admission including diagnostics; no plant/QP/cached decision",
        "no_samples_censored": True,
        "roundoff_in_initial_h_max": float(
            np.max(abs(arrays["actual_initial_h"] - parameters[:, 0]))
        ),
        "witnesses": witnesses,
        "scope": "finite deterministic grid of the current candidate policy; rejection does not prove all backups infeasible",
    }
    configuration = {
        "common": common,
        "world": asdict(world),
        "points_per_axis": points,
        "hs": hs,
        "vs": vs,
        "omegas": omegas,
        "theta": 0,
        "substeps": substeps,
        "repeats": repeats,
    }
    return ExperimentResult(summary, arrays, configuration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/backup_boundary"))
    parser.add_argument("--points", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    result = scan_boundary(
        points=args.points,
        repeats=args.repeats,
        progress=lambda n, total: print(f"boundary {n}/{total}", flush=True),
    )
    result.save(args.output)
    from .stage_one import _json_default

    evidence = {
        "summary": result.summary,
        "configuration": result.configuration,
        "files": ["summary.json", "config.json", "trace.npz"],
    }
    (args.output / "evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False, default=_json_default, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(
        f"accepted={result.summary['accepted']}/{result.summary['grid_states']}, "
        f"geometry-only={result.summary['geometry_safe_but_control_infeasible']}, "
        f"wall max={result.summary['wall_ms']['max']:.3f} ms"
    )
    if args.plot:
        from .plot_backup_boundary import plot_boundary

        plot_boundary(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
