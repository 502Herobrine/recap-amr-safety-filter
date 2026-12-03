"""Reproducible, guard-free mainline development grid with independent plant audit.

Run each group in a fresh directory; a wall-clock interruption is an incomplete
batch, never a controller failure. The JSON manifest precedes all observations.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
import subprocess
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

from python_sim import acceleration
from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.core.sqrt_stopping_automaton import (
    MotionMode,
    StoppingParameters,
    net_input_box,
    saturation_covering_gains,
)
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State

from .fleet import replay_trial, run_trial
from .fleet_study import check_physical
from .methods import declared_methods
from .stage_one import ROOT, _json_default, load_config
from .world import CorridorWorld, rectangle_vertices, swept_clearance_bounds

DEFAULT_PROTOCOL = ROOT / "configs/mainline_recovery.json"


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default)
        + "\n",
        encoding="utf-8",
    )


def common_config(protocol):
    common = deepcopy(load_config(ROOT / protocol["common_from"])["common"])
    for key, values in protocol["common_overrides"].items():
        common[key].update(values)
    if "required_clearance_m" in protocol:  # audited task clearance below the controller's
        common["required_clearance_m"] = protocol["required_clearance_m"]
    return common


def scenario(protocol, width, error=0.0):
    # Aligned cases start on the shared right-hand lanes: a fully executable
    # straight witness exists independently of every tested safety controller.
    offset = width / 4
    lateral = offset if error == 0 else 0.0
    lane_offset = 1e-12 if error == 0 else offset
    angle = math.radians(error)
    return {
        "name": "mainline_width",
        "world": {
            "type": "corridor",
            "x_min": -4.0,
            "x_max": 4.0,
            "width": width,
        },
        "initial_states": [[-3, -lateral, angle, 0.15, 0], [3, lateral, math.pi - angle, 0.15, 0]],
        "goals": [[3.2, -lateral, 0], [-3.2, lateral, math.pi]],
        "routes": [[], []],
        "route_classes": [["narrow"], ["narrow"]],
        "route_lanes": {
            "narrow_offset": lane_offset,
            "wide_offset": lane_offset,
            "ramp_m": 2.0,
            "wide_circulation": False,
        },
        "waypoint_switch_m": 0.1,
        "cruise_speed": protocol["cruise_speed_mps"],
        "max_time": protocol["horizon_s"],
        "priorities": {"mode": "uniform", "value": 0.5},
        "stagnation_window_s": 5.0,
        "stagnation_position_span_m": 0.01,
        "stagnation_goal_progress_m": 0.01,
        "profile_control_chain": True,
    }


def cases(protocol, group):
    if group == "width":
        for width, error in itertools.product(protocol["widths_m"], protocol["heading_errors_deg"]):
            yield f"width_{width:.2f}_heading_{error:g}", scenario(protocol, width, error)
    elif group == "wall":
        spec = protocol["wall_probe"]
        for clearance, omega in itertools.product(
            spec["clearances_m"], spec["angular_rates_radps"]
        ):
            scene = scenario(protocol, 1.6)
            y = 0.8 - 0.3 - clearance
            scene.update(
                name="mainline_wall",
                max_time=spec["horizon_s"],
                initial_states=[[-2, y, 0, 0.35, omega], [2, -0.4, math.pi, 0, 0]],
                goals=[[1, y, 0], [2, -0.4, math.pi]],
            )
            # The parked peer already occupies its goal: no nonzero route
            # segment exists, so use the common direct goal reference.
            for key in ("routes", "route_classes", "route_lanes", "waypoint_switch_m"):
                scene.pop(key)
            # Without lanes, peer circulation would steer the mover towards
            # the wall; v2 protocols declare it off for every method.
            if not spec.get("peer_circulation", True):
                scene["peer_circulation"] = False
            yield f"wall_{clearance:.3f}_omega_{omega:g}", scene
    elif group == "asymmetric":
        spec = protocol["asymmetric_probe"]
        # Optional second robot actuator variants: null keeps the shared drive.
        variants = spec.get("second_drive_overrides", {"shared": None})
        for priority, speed, (label, drive) in itertools.product(
            spec["priorities"], spec["initial_speeds_mps"], variants.items()
        ):
            scene = scenario(protocol, spec["width_m"], 25.0)
            scene["name"] = "mainline_asymmetric"
            scene["initial_states"][0][3] = speed
            scene["priorities"]["value"] = priority
            case_id = f"priority_{priority:g}_speed_{speed:g}"
            if "second_drive_overrides" in spec:
                scene["drive_overrides"] = [None, drive]
                case_id += f"_drive_{label}"
            yield case_id, scene
    else:
        raise ValueError(f"Unknown group: {group}")


def straight_witness(common, scene):
    """Independent explicit straight motion with saturated endpoint capture.

    Only claimed when initial/goal lanes coincide and headings are aligned.
    No tested filter, smooth SAT, stopping box, or responsibility is consulted.
    """
    initial = np.asarray(scene["initial_states"])
    goals = np.asarray(scene["goals"])
    if (
        not np.array_equal(initial[:, 1], goals[:, 1])
        or not np.array_equal(initial[:, 2], goals[:, 2])
        or np.any(initial[:, 4])
    ):
        return {"status": "unconfirmed", "reason": "straight_witness_not_applicable"}, {}
    drive, shape = DifferentialDrive(), Rectangle(**common["shape"])
    dt, horizon = common["stopping"]["dt"], scene["max_time"]
    states, history, controls = [State(*s) for s in initial], [initial], []
    minimum = math.inf
    max_input = 0.0
    for _ in range(round(horizon / dt)):
        if all(abs(s.x - g[0]) < 0.04 and s.v == 0 for s, g in zip(states, goals, strict=True)):
            break
        steps, raw = [], []
        for s, g in zip(states, goals, strict=True):
            remaining = abs(g[0] - s.x)
            # Stop well before the 5 cm goal tolerance; acceleration and capture
            # are physical actuator commands, not a CBF sufficient condition.
            target = 0.0 if remaining <= 0.025 + s.v**2 / 3 + s.v * dt else scene["cruise_speed"]
            net = np.array([np.clip((target - s.v) / dt, -1.5, 1.5), 0.0])
            raw.append(drive.raw_control(s.nu, net))
            steps.append(drive.step(s, raw[-1], dt, common["safety_substeps"]))
            max_input = max(max_input, float(np.max(np.abs(steps[-1].actuator_inputs))))
        pair, wall = swept_clearance_bounds(
            steps,
            CorridorWorld(**{k: v for k, v in scene["world"].items() if k != "type"}),
            [shape, shape],
        )
        minimum = min(minimum, min(pair.values()), float(np.min(wall)))
        controls.append(raw)
        states = [s.state for s in steps]
        history.append([s.as_array() for s in states])
    reached = all(abs(s.x - g[0]) < 0.05 and s.v == 0 for s, g in zip(states, goals, strict=True))
    return {
        "status": "verified" if reached and minimum >= 0.02 else "unconfirmed",
        "minimum_swept_clearance_m": minimum,
        "reached": reached,
        "maximum_absolute_raw_input": max_input,
        "duration_s": len(controls) * dt,
    }, {
        "states": np.asarray(history),
        "controls": np.asarray(controls),
    }


def stop_rollout(common, speed, omega, policy):
    drive = DifferentialDrive()
    stop = StoppingParameters(**common["stopping"])
    if policy == "full_legacy_max":
        stop = StoppingParameters(**{**vars(stop), "gamma_v": 2.0, "gamma_omega": 2.0})
    state = State(0, 0, 0, speed, omega)
    dense, history, controls = [], [state.as_array()], []
    max_raw, stopped = 0.0, None
    steps_needed = math.ceil((2 + common.get("hold_s", 10)) / stop.dt)
    for k in range(steps_needed):
        net = np.clip(
            -state.nu / stop.dt, -drive.parameters.net_limits, drive.parameters.net_limits
        )
        if policy != "satcut":
            net = net_input_box(state, MotionMode.YIELD_REV_STOP, drive, stop).clip(net)
        control = drive.raw_control(state.nu, net)
        step = drive.step(state, control, stop.dt, common["safety_substeps"])
        max_raw = max(max_raw, float(np.max(np.abs(step.actuator_inputs))))
        dense.append(step.states)
        controls.append(control)
        state = step.state
        history.append(state.as_array())
        if state.v == 0 and state.omega == 0 and stopped is None:
            stopped = (k + 1) * stop.dt
    dense = np.concatenate(dense)
    shape = Rectangle(**common["shape"])
    rear_extent = -rectangle_vertices(dense[:, :3], shape)[..., 0].min()
    remainder = (
        float(np.max(abs(dense[:, 3]) + shape.radius * abs(dense[:, 4])))
        * stop.dt
        / common["safety_substeps"]
        / 2
    )
    return {
        "stop_time_s": stopped,
        "rear_extent_m": rear_extent,
        "sweep_remainder_m": remainder,
        "maximum_absolute_raw_input": max_raw,
        "position_error_m": float(np.linalg.norm(state.q[:2])),
        "heading_error_rad": abs(state.theta),
        "exact_rest": state.v == 0 and state.omega == 0,
        "hold_drift_m": float(
            np.max(
                np.linalg.norm(np.asarray(history)[round(2 / stop.dt) :, :2] - state.q[:2], axis=1)
            )
        ),
    }, {
        "states": np.asarray(history),
        "controls": np.asarray(controls),
    }


def stopping_grid(protocol, common, output):
    rows, spec = [], protocol["stopping_probe"]
    common = {**common, "hold_s": spec["hold_s"]}
    for speed, omega in itertools.product(spec["reverse_speeds_mps"], spec["angular_rates_radps"]):
        runs = {}
        for method in ("full_legacy_max", "full_calibrated_max", "satcut"):
            value, arrays = stop_rollout(common, speed, omega, method)
            runs[method] = value
            path = output / f"v_{speed:g}_w_{omega:g}_{method}.npz"
            np.savez_compressed(path, **arrays)
        reference = runs["satcut"]
        excursion = max(0, reference["rear_extent_m"] + reference["sweep_remainder_m"] - 0.5)
        for factor in spec["wall_factors"]:
            wall = 0.5 + 0.02 + factor * excursion
            for method, value in runs.items():
                bound = wall - value["rear_extent_m"] - value["sweep_remainder_m"]
                rows.append(
                    {
                        "speed": speed,
                        "omega": omega,
                        "factor": factor,
                        "method": method,
                        "rear_wall_coordinate_m": -wall,
                        "reference_witness_verified": factor >= 1,
                        "wall_clearance_lower_bound_m": bound,
                        **value,
                        "success": bool(
                            bound >= 0.02 - 1e-12
                            and value["exact_rest"]
                            and value["position_error_m"] <= 0.05
                            and value["heading_error_rad"] <= math.radians(5)
                            and value["hold_drift_m"] <= 1e-12
                        ),
                    }
                )
    return rows


def run(protocol, output, group, *, methods=None, case_limit=None, protocol_path=None):
    declarations = declared_methods(protocol, names=methods or protocol["methods"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    common = common_config(protocol)
    protocol_path = Path(protocol_path or DEFAULT_PROTOCOL).resolve()
    manifest = {
        "protocol": protocol,
        "protocol_file": str(protocol_path),
        "group": group,
        "methods": methods or protocol["methods"],
        "case_limit": case_limit,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "environment": acceleration.environment(),
        "platform": platform.platform(),
        "calibration_thresholds": saturation_covering_gains(
            DifferentialDrive(), common["stopping"]["dt"]
        ),
        "status": "running",
    }
    write_json(output / "manifest.json", manifest)
    rows = []
    try:
        if group == "stopping":
            rows = stopping_grid(protocol, common, output)
        else:
            selected = list(cases(protocol, group))[:case_limit]
            # Exclude a separate cold run, then discard it. Tail timings also
            # exclude the first warmup_steps from every measured trace.
            warm = deepcopy(selected[0][1])
            warm["max_time"] = 0.02 * protocol["warmup_steps"]
            for method in manifest["methods"]:
                run_trial(
                    {
                        "common": common,
                        "scenario": warm,
                        "method": {"name": method, **declarations[method]},
                    }
                )
            for case_id, scene in selected:
                witness, trace = straight_witness(common, scene)
                if trace:
                    np.savez_compressed(output / f"{case_id}_witness.npz", **trace)
                for method in manifest["methods"]:
                    if time.perf_counter() - started > protocol["budget_seconds"]:
                        raise TimeoutError(
                            "Batch wall-clock budget exceeded; remaining cells unobserved"
                        )

                    def deadline_progress(*args):
                        if time.perf_counter() - started > protocol["budget_seconds"]:
                            raise TimeoutError("Batch wall-clock budget exceeded during trial")

                    if declarations[method].get("controller") == "dmpc" and any(
                        scene.get("drive_overrides") or []
                    ):
                        # The DMPC implementation rejects per-robot drive limits;
                        # keep the cell as explicitly unobserved, not as a failure.
                        rows.append(
                            {
                                "case_id": case_id,
                                "method": method,
                                "termination": "not_applicable",
                                "reason": "DMPC implementation assumes one shared drive limit",
                                "success": None,
                            }
                        )
                        write_json(output / "results.json", rows)
                        continue
                    manifest["active_cell"] = {"case_id": case_id, "method": method}
                    write_json(output / "manifest.json", manifest)
                    trial = run_trial(
                        {
                            "common": common,
                            "scenario": scene,
                            "method": {"name": method, **declarations[method]},
                        },
                        progress=deadline_progress,
                    )
                    path = output / case_id / method
                    trial.save(path)
                    audited = check_physical(trial)
                    # Full deterministic replay on the first cell of every
                    # method; all remaining cells get plant/actuator/oracle replay.
                    if case_id == selected[0][0]:
                        replay_trial(trial)
                    a, s = trial.arrays, trial.summary
                    warm_n = protocol["warmup_steps"]
                    # step_seconds also contains plant + audit; do not call it
                    # control latency. Separate controller and complete loop.
                    measured = a["controller_seconds"][warm_n:] * 1000
                    chain = a.get("control_chain_seconds", np.array([]))[warm_n:] * 1000
                    replan_events = np.any(np.isfinite(a["qp_seconds"]), axis=1)
                    replan_events[:warm_n] = False
                    replan_ms = a["controller_seconds"][replan_events] * 1000
                    row = {
                        "case_id": case_id,

                        "witness": witness,
                        "audited_steps": audited,
                        **s,
                        "warm_controller_ms": dict(
                            zip(
                                ("p50", "p95", "p99", "max"),
                                np.percentile(measured, [50, 95, 99, 100]).tolist(),
                                strict=True,
                            )
                        )
                        if measured.size
                        else None,
                        "warm_controller_over_20ms": int(np.sum(measured > 20)),
                        "warm_control_chain_ms": timing_summary(chain),
                        "warm_control_chain_over_20ms": int(np.sum(chain > 20)),
                        "dmpc_replanning_ms": timing_summary(replan_ms)
                        if declarations[method].get("controller") == "dmpc"
                        else None,
                        "penalized_time_s": s["simulated_time_s"]
                        if s["success"]
                        else scene["max_time"],
                    }
                    rows.append(row)
                    write_json(output / "results.json", rows)
                    print(
                        f"{case_id} {method}: {s['termination']} t={s['simulated_time_s']:.2f}s",
                        flush=True,
                    )
        manifest["status"] = "complete"
        manifest.pop("active_cell", None)
    except BaseException as error:
        manifest.update(status="incomplete", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["wall_seconds"] = time.perf_counter() - started
        write_json(output / "results.json", rows)
        write_json(output / "manifest.json", manifest)
    return rows


def timing_summary(milliseconds):
    if not len(milliseconds):
        return None
    return dict(
        zip(
            ("p50", "p95", "p99", "max"),
            np.percentile(milliseconds, [50, 95, 99, 100]).tolist(),
            strict=True,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--group", choices=("width", "wall", "asymmetric", "stopping"), required=True
    )
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--case-limit", type=int)
    args = parser.parse_args()
    run(
        load_config(args.protocol),
        args.output,
        args.group,
        methods=args.methods,
        case_limit=args.case_limit,
        protocol_path=args.protocol,
    )


if __name__ == "__main__":
    main()
