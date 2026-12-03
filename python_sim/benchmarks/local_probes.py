"""Fixed-grid local probes for Lemma 2 (Ablation-2) and Lemma 3 (Ablation-5).

Every grid point is retained and reported; nothing is resampled or selected on
outcomes. The probes measure local mechanisms, not task completion.

* ``stopping`` (Lemma 3): one robot enters YIELD_REV_STOP exactly at the pocket
  trigger boundary (|v| <= |v_min|, |omega| <= omega_trigger, pose errors at the
  triggers). One explicit admissible policy is applied on each channel of the
  method's stopping box -- smallest magnitude (slowest), midpoint or largest
  magnitude (fastest) -- through the exact compensated plant. The real
  YieldAutomaton decides HOLD or the out-of-pose fault; the run continues after
  that decision so the residual drift of the linear map is measured.
* ``barrier_map`` (Lemma 2, part 2): static first-level membership
  psi1 = hdot + alpha(h) >= 0 for a straight approach to a static body
  (hdot = -v), C1 braking map versus linear maps k1*h, against exact sampled
  stopping distances under declared deceleration models.
* ``barrier_loop`` (Lemma 2, closed loop): robot 0 in CRUISE with a constant
  forward speed reference approaches robot 1 parked in YIELD_HOLD in a straight
  corridor; Full and Ablation-2, guarded and unguarded, on a gap x speed grid,
  with the explicit rectangle oracle on every 2 ms sample.

python -m python_sim.benchmarks.local_probes --protocol configs/local_probes.json --output results/<new>
python -m python_sim.benchmarks.local_probes --output results/<probe> --audit-only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from python_sim.core.smooth_sat_cbf import BrakingParameters, LinearBarrierParameters, alpha_brk
from python_sim.core.sqrt_stopping_automaton import (
    MotionMode,
    PocketBudget,
    StoppingParameters,
    YieldAutomaton,
    net_input_box,
    stopping_distance_sampled,
)
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State

from . import fleet
from .records import write_json
from .methods import declared_methods
from .nominal import NominalParameters, nominal_net_acceleration
from .stage_one import ROOT, _json_default
from .world import CorridorWorld

SCHEMA_VERSION = 1
POLICIES = ("slowest", "midpoint", "fastest")
PLACEMENTS = ("aligned", "centered")
# Starts sit strictly inside the inclusive trigger tests, independent of rounding.
TRIGGER_SHRINK = 1 - 1e-9
SMALL_SPEED = 1e-3
LOOP_ARRAYS = (
    "states",
    "controls",
    "modes",
    "control_source",
    "candidate_tiers",
    "candidate_max_slack",
    "net_accelerations",
    "pair_h",
    "pair_psi1",
    "pair_drift",
    "pair_gamma",
    "pair_interval",
    "pair_interval_feasible",
    "pair_clearance",
    "pair_clearance_lower_bound",
    "wall_clearance_lower_bound",
)


def load_common(protocol):
    return json.loads((ROOT / protocol["common_from"]).read_text(encoding="utf-8"))["common"]


# --------------------------------------------------------------------------- Lemma 3


def channel_value(lower, upper, policy):
    """Net acceleration of one channel: smallest/largest magnitude or the midpoint."""
    if policy == "midpoint":
        return 0.5 * (lower + upper)
    small, large = sorted((float(lower), float(upper)), key=abs)
    return small if policy == "slowest" else large


def stopping_case(common, method, speed, omega, placement, policy, horizon_s, *, options=None):
    options = fleet.method_options({"name": method}) if options is None else options
    stop = StoppingParameters(**common["stopping"])
    drive = DifferentialDrive(DriveParameters(**common.get("drive", {})))
    budget = PocketBudget(**common.get("pocket_budget", {}))
    linear = options.get("linear_stopping")
    gains = None if linear is None else tuple(float(g) for g in linear["gains"])
    tolerance = fleet.stop_tolerance(options)
    substeps = common.get("safety_substeps", 10)
    if not (stop.v_min <= speed < 0 and 0 <= omega <= budget.omega_trigger):
        raise ValueError("Stopping starts must reverse inside the Lemma 3 trigger domain")
    if placement not in PLACEMENTS or policy not in POLICIES:
        raise ValueError("Unknown placement or policy")
    # aligned: both pose errors grow with the remaining motion (worst case of the
    # triangle bound); centered: the remaining motion first reduces them.
    sign = 1.0 if placement == "aligned" else -1.0
    theta = sign * budget.heading_trigger * TRIGGER_SHRINK
    motion = -np.array([math.cos(theta), math.sin(theta)])  # reversing displacement
    position = sign * budget.position_trigger * TRIGGER_SHRINK * motion
    automaton = YieldAutomaton([0.0, 0.0, 0.0], stop, budget, stop_tolerance=tolerance)
    rest = State(*position, theta, 0.0, 0.0)
    automaton.advance(rest, 0.0, yield_requested=True)
    automaton.advance(rest, stop.dt, route_clear=True)
    state = State(*position, theta, speed, omega)
    mode = automaton.advance(state, 2 * stop.dt)
    if mode != MotionMode.YIELD_REV_STOP:
        raise ValueError("The probe start must satisfy the Lemma 3 trigger")
    rows, decision = [state.as_array()], None
    for k in range(round(horizon_s / stop.dt)):
        box = net_input_box(state, mode, drive, stop, linear_stopping=gains)
        net = [channel_value(box.lower[c], box.upper[c], policy) for c in range(2)]
        state = drive.step(state, drive.raw_control(state.nu, net), stop.dt, substeps).state
        mode = automaton.advance(state, (k + 3) * stop.dt)
        rows.append(state.as_array())
        if decision is None and (mode == MotionMode.YIELD_HOLD or automaton.fault):
            decision = (k + 1, "hold" if mode == MotionMode.YIELD_HOLD else "fault")
    trajectory = np.array(rows)
    speeds, rates = np.abs(trajectory[:, 3]), np.abs(trajectory[:, 4])
    # Within one held sample each velocity channel is affine and never changes
    # sign (stopping boxes stop at zero), so the trapezoid rule is exact.
    path = np.concatenate(([0.0], np.cumsum(0.5 * stop.dt * (speeds[1:] + speeds[:-1]))))
    turn = np.concatenate(([0.0], np.cumsum(0.5 * stop.dt * (rates[1:] + rates[:-1]))))
    errors = np.array([automaton.pose_errors(State(*row)) for row in rows])
    exact = np.flatnonzero((trajectory[:, 3] == 0) & (trajectory[:, 4] == 0))
    small = np.flatnonzero((speeds <= SMALL_SPEED) & (rates <= SMALL_SPEED))
    index = decision[0] if decision else None
    distance_budget = stopping_distance_sampled(abs(speed), stop.a_stop, stop.gamma_v, stop.dt)
    angle_budget = stopping_distance_sampled(omega, stop.alpha_stop, stop.gamma_omega, stop.dt)
    return {
        "method": method,
        "speed": speed,
        "omega": omega,
        "placement": placement,
        "policy": policy,
        "stop_tolerance": tolerance,
        "outcome": decision[1] if decision else "undecided",
        "fault": automaton.fault,
        "decision_step": index,
        "position_error_at_decision_m": None if index is None else float(errors[index, 0]),
        "heading_error_at_decision_deg": None if index is None else math.degrees(errors[index, 1]),
        "position_error_final_m": float(errors[-1, 0]),
        "heading_error_final_deg": math.degrees(errors[-1, 1]),
        "position_error_max_m": float(errors[:, 0].max()),
        "heading_error_max_deg": math.degrees(errors[:, 1].max()),
        "path_length_m": float(path[-1]),
        "rotation_deg": math.degrees(turn[-1]),
        "path_length_to_decision_m": None if index is None else float(path[index]),
        "rotation_to_decision_deg": None if index is None else math.degrees(turn[index]),
        "drift_after_decision_m": None if index is None else float(path[-1] - path[index]),
        "distance_budget_m": distance_budget,
        "rotation_budget_deg": math.degrees(angle_budget),
        "within_distance_budget": bool(path[-1] <= distance_budget),
        "within_rotation_budget": bool(turn[-1] <= angle_budget),
        "exact_zero_step": int(exact[0]) if exact.size else None,
        "small_speed_step": int(small[0]) if small.size else None,
        "final_speed": float(trajectory[-1, 3]),
        "final_omega": float(trajectory[-1, 4]),
        "horizon_steps": len(rows) - 1,
    }


def stopping_probe(common, spec):
    rows = [
        stopping_case(
            common,
            method,
            speed,
            omega,
            placement,
            policy,
            spec["horizon_s"],
            options=spec["method_declarations"][method],
        )
        for method in spec["methods"]
        for speed in spec["speeds"]
        for omega in spec["omegas"]
        for placement in spec["placements"]
        for policy in spec["policies"]
    ]
    budget = PocketBudget(**common.get("pocket_budget", {}))
    stop = StoppingParameters(**common["stopping"])
    distance, angle = budget.totals(stop)
    summary = {}
    for method in spec["methods"]:
        own = [r for r in rows if r["method"] == method]
        summary[method] = {
            "cases": len(own),
            "holds": sum(r["outcome"] == "hold" for r in own),
            "faults": sum(r["outcome"] == "fault" for r in own),
            "undecided": sum(r["outcome"] == "undecided" for r in own),
            "exact_zero_cases": sum(r["exact_zero_step"] is not None for r in own),
            "distance_budget_violations": sum(not r["within_distance_budget"] for r in own),
            "rotation_budget_violations": sum(not r["within_rotation_budget"] for r in own),
            "maximum_position_error_m": max(r["position_error_max_m"] for r in own),
            "maximum_heading_error_deg": max(r["heading_error_max_deg"] for r in own),
            "maximum_steps_to_exact_zero": max(
                (r["exact_zero_step"] for r in own if r["exact_zero_step"] is not None),
                default=None,
            ),
            "maximum_steps_to_small_speed": max(
                (r["small_speed_step"] for r in own if r["small_speed_step"] is not None),
                default=None,
            ),
            "maximum_drift_after_decision_m": max(
                (
                    r["drift_after_decision_m"]
                    for r in own
                    if r["drift_after_decision_m"] is not None
                ),
                default=None,
            ),
        }
    return {
        "lemma3_budget": {
            "position_total_m": distance,
            "heading_total_deg": math.degrees(angle),
            "position_tolerance_m": budget.position_tolerance,
            "heading_tolerance_deg": math.degrees(budget.heading_tolerance),
        },
        "summary": summary,
        "cases": rows,
    }


# --------------------------------------------------------------------------- Lemma 2


def sampled_stop(speed, deceleration, dt, limit=1_000_000):
    """Exact zero-order-hold straight stop: (distance, samples) with a(v) capped at v/dt."""
    v, distance, steps = float(speed), 0.0, 0
    while v > 0:
        if steps == limit:
            raise ValueError("Stopping recursion did not terminate")
        a = min(deceleration(v), v / dt)
        distance += v * dt - 0.5 * a * dt * dt
        v = 0.0 if a >= v / dt else v - a * dt
        steps += 1
    return distance, steps


def deceleration_models(common):
    drive = DriveParameters(**common.get("drive", {}))
    stop = StoppingParameters(**common["stopping"])
    braking = BrakingParameters(**common["braking"])
    limit = float(drive.net_limits[0])
    return {
        "a_eff": lambda v: braking.a_eff,  # the constant-deceleration model of Lemma 2
        "actuator_net_limit": lambda v: limit,  # guaranteed compensated net braking
        "cruise_box": lambda v: min(limit, stop.k_v * v),  # CRUISE legal box, v_low = 0
        "brake_box_max": lambda v: min(limit, stop.gamma_v * math.sqrt(v)),  # YIELD_BRAKE
    }


def barrier_maps(common, spec):
    base = BrakingParameters(**common["braking"])
    maps = {"sqrt": base}
    for k1 in spec["linear_k1"]:
        maps[f"linear_k1_{k1:g}"] = LinearBarrierParameters(**vars(base), k1=float(k1))
    return maps


def certified_gap(speed, parameters):
    """Smallest h with alpha(h) >= v, the boundary of psi1 >= 0 at hdot = -v."""
    if isinstance(parameters, LinearBarrierParameters):
        return float(speed / parameters.k1)
    root = speed / math.sqrt(2 * parameters.eta * parameters.a_eff) + math.sqrt(
        parameters.epsilon_h
    )
    return float(root * root - parameters.epsilon_h)


def barrier_map(common, spec):
    stop = StoppingParameters(**common["stopping"])
    clearance = common["geometry"]["pair_clearance"]
    gaps = np.round(np.arange(0.0, spec["h_max"] + spec["h_step"] / 2, spec["h_step"]), 12)
    speeds = np.round(
        np.arange(spec["v_step"], stop.v_max + spec["v_step"] / 2, spec["v_step"]), 12
    )
    models = deceleration_models(common)
    distances = {
        name: np.array([sampled_stop(v, model, stop.dt)[0] for v in speeds])
        for name, model in models.items()
    }
    maps = barrier_maps(common, spec)
    report = {}
    for name, parameters in maps.items():
        alpha = np.array([alpha_brk(h, parameters) for h in gaps])
        certified = alpha[:, None] - speeds[None, :] >= 0
        boundary = np.array([certified_gap(v, parameters) for v in speeds])
        entry = {"certified_cells": int(certified.sum()), "models": {}}
        for model, distance in distances.items():
            stops = distance[None, :] <= gaps[:, None]
            unsound = certified & ~stops
            overrun = np.where(unsound, distance[None, :] - gaps[:, None], -np.inf)
            unsound_speeds = speeds[np.any(unsound, axis=0)]
            entry["models"][model] = {
                "unsound_cells": int(unsound.sum()),
                "conservative_cells": int((~certified & stops).sum()),
                "contact_cells": int(
                    (certified & (distance[None, :] > gaps[:, None] + clearance)).sum()
                ),
                "unsound_speed_range": [float(unsound_speeds.min()), float(unsound_speeds.max())]
                if unsound_speeds.size
                else None,
                "maximum_overrun_m": float(overrun.max()) if unsound.any() else 0.0,
                # Boundary comparison per speed: positive means the certified
                # boundary gap is shorter than the stop needs.
                "maximum_boundary_shortfall_m": float(np.max(distance - boundary)),
            }
        report[name] = entry
    return {
        "grid": {
            "h_m": [float(gaps[0]), float(gaps[-1]), spec["h_step"], len(gaps)],
            "v_mps": [float(speeds[0]), float(speeds[-1]), spec["v_step"], len(speeds)],
        },
        "pair_clearance_m": clearance,
        "maps": report,
        "curves": {
            "speeds_mps": speeds.tolist(),
            "certified_gap_m": {
                name: [certified_gap(v, p) for v in speeds] for name, p in maps.items()
            },
            "stop_distance_m": {name: d.tolist() for name, d in distances.items()},
        },
    }


def loop_case(common, spec, method, gap, speed, *, options=None):
    options = fleet.method_options({"name": method}) if options is None else options
    world = CorridorWorld(**spec["world"])
    controller = fleet.make_controller(common, world, 2, options)
    stop, substeps = controller.stopping, common.get("safety_substeps", 10)
    shape = controller.shapes[0]
    if controller.shapes[1] != shape or not 0 < speed <= stop.v_max or gap <= 0:
        raise ValueError("The approach probe needs equal bodies, a legal speed and a gap")
    states = [
        State(-(2 * shape.half_length + gap), 0.0, 0.0, speed, 0.0),
        State(0.0, 0.0, 0.0, 0.0, 0.0),
    ]
    priorities = fleet.resolve_priorities(spec["priorities"], 2)
    pairs = fleet.pair_indices(2)
    modes = [MotionMode.CRUISE, MotionMode.YIELD_HOLD]
    nominal = NominalParameters(**common["nominal"])
    references = np.array([[spec["reference_speed"], 0.0], [0.0, 0.0]])
    admission, failure = fleet.assess_initial_backup(controller, states, priorities, substeps)
    arrays = {key: [] for key in LOOP_ARRAYS}
    arrays["states"].append([s.as_array() for s in states])
    for k in range(round(spec["horizon_s"] / stop.dt)) if failure is None else ():
        raw = np.array(
            [
                drive.raw_control(s.nu, nominal_net_acceleration(s, r, nominal))
                for drive, s, r in zip(controller.drives, states, references, strict=True)
            ]
        )
        decision = fleet.filter_cycle(
            controller, states, modes, raw, references, priorities, k
        )
        steps = [
            drive.step(state, u, stop.dt, substeps)
            for drive, state, u in zip(controller.drives, states, decision.controls, strict=True)
        ]
        physical = fleet.physical_interval(steps, world, controller.shapes, pairs)
        candidate = decision.filtered
        pair = decision.constraints.pairs[(0, 1)]
        allocation = decision.constraints.allocations[(0, 1)]
        states = [step.state for step in steps]
        for key, value in (
            ("states", [s.as_array() for s in states]),
            ("controls", decision.controls),
            ("modes", [m.value for m in decision.modes]),
            ("control_source", decision.source),
            (
                "candidate_tiers",
                [s.tier for s in candidate.solutions],
            ),
            (
                "candidate_max_slack",
                [s.maximum_slack for s in candidate.solutions],
            ),
            ("net_accelerations", [step.net_acceleration for step in steps]),
            ("pair_h", pair.h),
            ("pair_psi1", pair.psi1),
            ("pair_drift", pair.drift),
            ("pair_gamma", allocation.gamma_i),
            ("pair_interval", [allocation.interval.lower, allocation.interval.upper]),
            ("pair_interval_feasible", allocation.interval.feasible),
            ("pair_clearance", physical["pair_clearance"][0]),
            ("pair_clearance_lower_bound", physical["pair_clearance_lower_bound"][0]),
            ("wall_clearance_lower_bound", physical["wall_clearance_lower_bound"]),
        ):
            arrays[key].append(value)
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    return loop_summary(arrays, common, spec, method, gap, speed, admission, failure), arrays


def loop_summary(a, common, spec, method, gap, speed, admission, failure):
    n = len(a["control_source"])
    geometry = common["geometry"]
    clearance = a["pair_clearance"]
    near = np.flatnonzero(clearance <= spec["near_gap_m"]) if n else np.zeros(0, dtype=int)
    tiers = a["candidate_tiers"] if n else np.zeros((0, 2))
    return {
        "method": method,
        "gap_m": gap,
        "speed_mps": speed,
        "admitted": failure is None,
        "initial_minimum_backup_residual": None
        if admission is None
        else float(admission.metrics["minimum_backup_constraint_residual"]),
        "control_steps": n,
        "initial_pair_h": float(a["pair_h"][0]) if n else None,
        "initial_pair_psi1": float(a["pair_psi1"][0]) if n else None,
        "minimum_pair_psi1": float(a["pair_psi1"].min()) if n else None,
        "minimum_pair_h": float(a["pair_h"].min()) if n else None,
        "initial_pair_drift": float(a["pair_drift"][0]) if n else None,
        "empty_interval_steps": int(np.sum(~a["pair_interval_feasible"])) if n else 0,
        "first_empty_interval_s": float(
            np.flatnonzero(~a["pair_interval_feasible"])[0] * spec["dt"]
        )
        if n and not a["pair_interval_feasible"].all()
        else None,
        "strongest_braking_mps2": float(-a["net_accelerations"][:, 0, 0].min()) if n else None,
        "physical_collision": bool(n and clearance.min() <= 0),
        "clearance_certified": bool(
            n
            and a["pair_clearance_lower_bound"].min() >= geometry["pair_clearance"]
            and a["wall_clearance_lower_bound"].min() >= geometry["wall_clearance"]
        ),
        "minimum_pair_clearance_m": float(clearance.min()) if n else None,
        "minimum_pair_clearance_lower_bound_m": float(a["pair_clearance_lower_bound"].min())
        if n
        else None,
        "final_pair_clearance_m": float(clearance[-1]) if n else None,
        "final_speed_mps": float(a["states"][-1, 0, 3]),
        "time_to_near_gap_s": float((near[0] + 1) * spec["dt"]) if near.size else None,
        "candidate_tier2_steps": int(np.sum(np.any(tiers == 2, axis=1))) if n else 0,
        "candidate_maximum_slack": float(np.nanmax(a["candidate_max_slack"]))
        if n and np.isfinite(a["candidate_max_slack"]).any()
        else 0.0,
    }


def loop_cases(spec):
    return [
        (gap, speed, method)
        for gap in spec["gaps"]
        for speed in spec["speeds"]
        for method in spec["methods"]
    ]


def case_name(gap, speed):
    return f"gap_{gap:g}_speed_{speed:g}"


def _loop_task(output, common, spec, gap, speed, method):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    summary, arrays = loop_case(
        common, spec, method, gap, speed, options=spec["method_declarations"][method]
    )
    if output is not None:
        directory = Path(output) / "barrier_loop" / case_name(gap, speed)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / f"{method}.npz", **arrays)
    return summary


def loop_aggregate(rows, methods):
    result = {}
    for method in methods:
        own = [r for r in rows if r["method"] == method]
        admitted = [r for r in own if r["admitted"]]
        result[method] = {
            "cases": len(own),
            "admitted": len(admitted),
            "physical_collisions": sum(r["physical_collision"] for r in admitted),
            "clearance_not_certified": sum(not r["clearance_certified"] for r in admitted),
            "cases_with_tier2": sum(r["candidate_tier2_steps"] > 0 for r in admitted),
            "maximum_slack": max((r["candidate_maximum_slack"] for r in admitted), default=0.0),
            "minimum_pair_clearance_m": min(
                (r["minimum_pair_clearance_m"] for r in admitted), default=None
            ),
            "cases_reaching_near_gap": sum(r["time_to_near_gap_s"] is not None for r in admitted),
            "cases_with_empty_interval": sum(r["empty_interval_steps"] > 0 for r in admitted),
        }
    return result


# --------------------------------------------------------------------------- driver


def validate(protocol):
    if protocol.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unknown local probe schema")
    for key in ("stopping", "barrier_map", "barrier_loop"):
        if key not in protocol:
            raise ValueError(f"Missing probe section: {key}")
    for method in protocol["stopping"]["methods"] + protocol["barrier_loop"]["methods"]:
        if method not in declared_methods(protocol, names=[method]):
            raise ValueError(f"Unknown method: {method}")


def run_probes(output, protocol, *, workers=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Probe output must be new or empty; previous attempts are retained")
    protocol = deepcopy(protocol)
    names = protocol["stopping"]["methods"] + protocol["barrier_loop"]["methods"]
    declarations = declared_methods(protocol, names=names)
    for key in ("stopping", "barrier_loop"):
        protocol[key]["method_declarations"] = declarations
    validate(protocol)
    common = load_common(protocol)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "protocol": protocol,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        ),
    }
    write_json(output / "manifest.json", manifest)
    try:
        write_json(output / "stopping.json", stopping_probe(common, protocol["stopping"]))
        write_json(output / "barrier_map.json", barrier_map(common, protocol["barrier_map"]))
        spec = {**protocol["barrier_loop"], "dt": common["stopping"]["dt"]}
        cases = loop_cases(spec)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(
                pool.map(
                    _loop_task,
                    *zip(*[(str(output), common, spec, *case) for case in cases], strict=True),
                )
            )
        write_json(
            output / "barrier_loop.json",
            {"summary": loop_aggregate(rows, spec["methods"]), "cases": rows},
        )
        manifest.update(
            status="complete",
        )
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output / "manifest.json", manifest)


def _replay_task(output, common, spec, gap, speed, method):
    summary, arrays = loop_case(
        common, spec, method, gap, speed, options=spec["method_declarations"][method]
    )
    stored = np.load(Path(output) / "barrier_loop" / case_name(gap, speed) / f"{method}.npz")
    same = set(stored.files) == set(arrays) and all(
        np.array_equal(stored[key], arrays[key], equal_nan=arrays[key].dtype.kind == "f")
        for key in arrays
    )
    return summary, bool(same)


def audit_probes(output, *, workers=None):
    """Recompute every artifact; closed-loop arrays must match bit for bit."""
    output = Path(output)
    if (output / "audit.json").exists():
        raise ValueError("An audit report already exists; audits never overwrite")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    protocol, common = manifest["protocol"], load_common(manifest["protocol"])
    issues = []
    if manifest["status"] != "complete":
        issues.append("manifest status is not complete")

    def same(name, value):
        stored = json.loads((output / name).read_text(encoding="utf-8"))
        return stored == json.loads(json.dumps(value, allow_nan=False, default=_json_default))

    if not same("stopping.json", stopping_probe(common, protocol["stopping"])):
        issues.append("stopping probe differs on recomputation")
    if not same("barrier_map.json", barrier_map(common, protocol["barrier_map"])):
        issues.append("barrier map differs on recomputation")
    spec = {**protocol["barrier_loop"], "dt": common["stopping"]["dt"]}
    cases = loop_cases(spec)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        replayed = list(
            pool.map(
                _replay_task,
                *zip(*[(str(output), common, spec, *case) for case in cases], strict=True),
            )
        )
    stored = json.loads((output / "barrier_loop.json").read_text(encoding="utf-8"))
    for (summary, equal), row in zip(replayed, stored["cases"], strict=True):
        if not equal:
            issues.append(
                f"arrays differ: {case_name(row['gap_m'], row['speed_mps'])}/{row['method']}"
            )
        if json.loads(json.dumps(summary, default=_json_default)) != row:
            issues.append(
                f"summary differs: {case_name(row['gap_m'], row['speed_mps'])}/{row['method']}"
            )
    report = {"status": "fail" if issues else "pass", "replayed": len(cases), "issues": issues}
    write_json(output / "audit.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.audit_only:
        if args.protocol is None:
            parser.error("--protocol is required unless --audit-only is given")
        protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
        run_probes(args.output, protocol, workers=args.workers)
    else:
        report = audit_probes(args.output, workers=args.workers)
        print(json.dumps(report))


if __name__ == "__main__":
    main()
