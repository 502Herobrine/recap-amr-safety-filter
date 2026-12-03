"""Independent QP-descent, hybrid-dwell and finite-task condition checks.

These numerical probes accompany explicit conditional proofs. They retain
boundary counterexamples and do not promote an observed trajectory to a
universal convergence, robust safety or hard real-time theorem.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from python_sim.controller import tracking_clf
from python_sim.core._polytope import feasible_polygon
from python_sim.core.smooth_sat_cbf import pair_geometry
from python_sim.core.sqrt_stopping_automaton import MotionMode, YieldAutomaton
from python_sim.dynamics.diff_drive_2nd_order import State

from .nominal import NominalParameters, nominal_net_acceleration, nominal_reference
from .stage_one import ExperimentResult, load_config, make_filter
from .verification import blocked_retreat_probe, parallel_stop_conflict_probe
from .world import CorridorWorld


def pair_at_gap(c, gap, *, y=0.0):
    """Approach h=gap from above, without snapping a floating h to zero."""
    shape = c.shapes[0]
    lo, hi = 2 * shape.half_length, 2 * shape.half_length + gap + 2
    for _ in range(64):
        d = (lo + hi) / 2
        h = pair_geometry([-d / 2, y, 0], [d / 2, y, math.pi], *c.shapes, c.geometry).value
        if h < gap:
            lo = d
        else:
            hi = d
    return [State(-hi / 2, y, 0), State(hi / 2, y, math.pi)]


def circulation_inputs(c, states, parameters):
    h = pair_geometry(states[0].q, states[1].q, *c.shapes, c.geometry).value
    goals = [[3.2, states[0].y, 0], [-3.2, states[1].y, math.pi]]
    references = [
        nominal_reference(
            s,
            goals[i],
            0.25,
            parameters,
            c.stopping,
            neighbors=[(states[1 - i], h)],
            circulate=True,
        )
        for i, s in enumerate(states)
    ]
    raw = [
        d.raw_control(s.nu, nominal_net_acceleration(s, ref, parameters))
        for d, s, ref in zip(c.drives, states, references, strict=True)
    ]
    return raw, references


def equilibrium_probe(c, states, parameters):
    raw, refs = circulation_inputs(c, states, parameters)
    modes = [MotionMode.CRUISE] * 2
    f = c.filter(states, modes, raw, refs)
    robots = []
    for s, d, u, ref, box, rows, solution in zip(
        states, c.drives, raw, refs, f.boxes, f.rows, f.solutions, strict=True
    ):
        clf = tracking_clf(s, d, ref)
        gradient = (
            -c.solver.metric @ u + c.solver.parameters.clf_penalty * max(0, clf.offset) * clf.normal
        )
        polygon = feasible_polygon(box, rows)
        zero_feasible = box.contains([0, 0]) and all(r.offset >= -1e-12 for r in rows)
        values = polygon @ gradient
        direction = np.array([0.0, np.sign(ref[1])])
        extent = min(0.1, box.upper[1] if direction[1] > 0 else -box.lower[1])
        for row in rows:
            slope = row.normal @ direction
            if slope < 0:
                extent = min(extent, row.offset / -slope)
        witness = max(0, extent) * direction / 2
        robots.append(
            {
                "zero_feasible": zero_feasible,
                "cost_gradient_at_zero": gradient,
                "minimum_directional_derivative_over_polytope": float(values.min()),
                "polytope_descent_witness": polygon[int(values.argmin())],
                "pure_angular_witness": witness,
                "pure_angular_directional_derivative": float(gradient @ witness),
                "filtered_control": solution.control,
                "tier": solution.tier,
            }
        )
    return {
        "states": [s.as_array() for s in states],
        "h": f.pairs[0, 1].h,
        "robots": robots,
    }


def circulation_scan(common=None):
    common = load_config()["common"] if common is None else common
    base = make_filter(common, CorridorWorld(-4, 4, 3.6))
    nominal = NominalParameters(**common.get("nominal", {}))
    gaps = [1e-12, 1e-6, 1e-4, 1e-3, 0.01, 0.05, 0.2, 0.5]
    widths, gains = [1.28, 1.6, 2.4, 3.6], [0.0, 0.2, 0.8, 1.6]
    states_by_gap = [pair_at_gap(base, h) for h in gaps]
    records, witnesses = [], {}
    for width in widths:
        c = make_filter(common, CorridorWorld(-4, 4, width))
        for h, states in zip(gaps, states_by_gap, strict=True):
            for gain in gains:
                probe = equilibrium_probe(c, states, replace(nominal, circulation_gain=gain))
                robots = probe["robots"]
                angular = max(abs(r["filtered_control"][1]) for r in robots)
                descent = max(r["pure_angular_directional_derivative"] for r in robots)
                records.append(
                    [
                        width,
                        h,
                        gain,
                        probe["h"],
                        angular,
                        descent,
                    ]
                )
                if width == widths[-1] and gain == gains[-1] and h in (gaps[0], 0.05):
                    witnesses["boundary" if h == gaps[0] else "positive_gap"] = probe
    a = np.asarray(records)
    active = a[:, 2] > 0
    return (
        {
            "samples": len(a),
            "positive_circulation_samples": int(active.sum()),
            "all_active_have_angular_descent_witness": bool(np.all(a[active, 5] < -1e-8)),
            "all_active_qps_have_nonzero_angular_control": bool(np.all(a[active, 4] > 1e-4)),
            "witnesses": witnesses,
            "scope": "QP non-equilibrium under a feasible descent direction; finite input-state grid",
        },
        {"circulation_grid": a},
        {
            "widths": widths,
            "gaps": gaps,
            "gains": gains,
            "columns": [
                "width",
                "requested_h",
                "circulation_gain",
                "actual_h",
                "maximum_angular_control",
                "maximum_angular_directional_derivative",
            ],
        },
    )


def hybrid_cycle_probe():
    automaton, s = YieldAutomaton([0, 0, 0]), State(0, 0, 0)
    for _ in range(1000):
        automaton.advance(s, 0, pass_requested=True, peer_cleared=True)
    same_time = len(automaton.events)
    for k in range(1, 1001):
        for _ in range(6):
            automaton.advance(
                s, k / 100, yield_requested=k % 3 == 0, pass_requested=True, peer_cleared=True
            )
    dwells, entered = [], 0
    for event in automaton.events:
        if event.previous in (MotionMode.PASS.value, MotionMode.YIELD_HOLD.value):
            dwells.append(event.time - entered)
        entered = event.time
    bound = 5 * (math.floor(10 / automaton.budget.dwell_time) + 1)
    return {
        "duplicate_time_calls": 1000,
        "duplicate_time_switches": same_time,
        "total_calls": 7000,
        "horizon_s": 10,
        "switches": len(automaton.events),
        "all_six_modes_visited": {e.current for e in automaton.events}
        == {m.value for m in MotionMode},
        "minimum_return_cycle_dwell_s": min(dwells),
        "bound_no_emergencies": bound,
        "bound_satisfied": len(automaton.events) <= bound,
        "scope": "all automaton cycles; emergency/goal-control changes counted separately at the sampling rate",
    }


def liveness_audit(exp3):
    s, a = exp3.summary, exp3.arrays
    common = exp3.configuration["common"]
    scenario = exp3.configuration["experiments"]["exp3"]
    events = s["yield_events"]
    hold = next(e["time"] for e in events if e["current"] == "YIELD_HOLD")
    release = next(e["time"] for e in events if e["previous"] == "YIELD_HOLD")
    dt, accel_bound, speed_floor = s["dt_s"], 4.0, 0.05
    lo, hi = round((hold + accel_bound) / dt), round(release / dt)
    passing = a["states"][lo : hi + 1, 1]
    observed_floor = float(passing[:, 3].min())
    # Forward speed alone does not establish progress along the corridor.
    # On each ZOH interval v and omega are affine. Bound heading variation
    # from the nearest endpoint, then project the nonnegative speed onto -x.
    heading_bound = float(
        np.max(abs(np.arctan2(np.sin(passing[:, 2] - math.pi), np.cos(passing[:, 2] - math.pi))))
        + dt * np.max(abs(passing[:, 4])) / 2
    )
    progress_bound = observed_floor * math.cos(heading_bound) if heading_bound < math.pi / 2 else 0
    dwell = common["pocket_budget"]["dwell_time"]
    ready = (a["times"] >= hold + dwell) & (
        a["states"][:, 1, 0] <= scenario["pocket_pose"][0] - scenario["clear_distance"]
    )
    release_delay = release - float(a["times"][np.flatnonzero(ready)[0]])
    hold_index = round(hold / dt)
    preemptions = int(np.count_nonzero(a["control_source"] != "qp"))
    grant_delay = float(np.flatnonzero(a["references"][hold_index:, 1, 0] > 0)[0] * dt)
    return {
        "A1": {
            "required_dwell_s": common["pocket_budget"]["dwell_time"],
            "observed_hold_s": release - hold,
            "backup_preemptions": preemptions,
        },
        "A2": {
            "yield_time_s": hold - events[0]["time"],
            "assumed_upper_bound_s": 30,
            "hard_feasible_observed": s["tier2_solves"] == 0,
            "within_bound": hold - events[0]["time"] <= 30,
        },
        "A3_plus": {
            "pocket_certified": s["pocket_certificate"]["certified"],
            "retreat_certified": s["path_certificate"]["clear"],
            "waiting_edges_by_service_epoch": [[[1, 0]], [[0, 1]], []],
            "epochs": [[0, hold], [hold, release], [release, s["simulated_time_s"]]],
            "nonpreemptive_service_observed": preemptions == 0,
            "pass_grant_delay_s": grant_delay,
            "release_after_eligible_sample_s": release_delay,
            "dispatch_delay_bound_s": dt,
            "dispatch_condition_met": 0 <= grant_delay <= dt and 0 <= release_delay <= dt,
            "scope": "explicit two-vehicle reservation schedule; not a general DAG scheduler",
        },
        "A4": {
            "acceleration_bound_s": accel_bound,
            "speed_floor_m_s": speed_floor,
            "observed_minimum_speed_after_acceleration_m_s": observed_floor,
            "continuous_heading_error_bound_rad": heading_bound,
            "continuous_longitudinal_progress_lower_bound_m_s": progress_bound,
            "minimum_interval_average_progress_m_s": float(np.min(-np.diff(passing[:, 0]) / dt)),
            "speed_condition_met": progress_bound >= speed_floor,
            "post_time_s": s["simulated_time_s"] - release,
            "assumed_post_bound_s": 60,
            "pass_length_bound_m": float(
                a["states"][round(hold / dt), 1, 0]
                - scenario["pocket_pose"][0]
                + scenario["clear_distance"]
            ),
        },
        "A5": {
            "finite_tasks": 2,
            "yield_quota": 1,
            "observed_yield_cycles": sum(e["current"] == "YIELD_BRAKE" for e in events),
        },
        "goals_reached": bool(s["success"]),
        "scope": "finite-trajectory audit of explicit sufficient assumptions; bounds are not proved for all initial states",
    }


def run_system_checks(results):
    common = results["exp1"].configuration["common"]
    circulation, arrays, grid = circulation_scan(common)
    summary = {
        "schema_version": 2,
        "circulation": circulation,
        "hybrid_cycles": hybrid_cycle_probe(),
        "liveness_assumptions": liveness_audit(results["exp3"]),
        "geometry_only_counterexample": parallel_stop_conflict_probe(common),
        "blocked_third_vehicle": blocked_retreat_probe(results["exp3"].configuration),
    }
    return ExperimentResult(summary, arrays, {"common": common, "circulation_grid": grid})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Directory containing completed exp1/exp3 records",
    )
    parser.add_argument("--output", type=Path, default=Path("results/system_checks"))
    args = parser.parse_args()
    results = {name: ExperimentResult.load(args.results / name) for name in ("exp1", "exp3")}
    if not all(r.summary["success"] for r in results.values()):
        parser.error("Completed Exp 1/Exp 3 task records are required")
    result = run_system_checks(results)
    result.save(args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
