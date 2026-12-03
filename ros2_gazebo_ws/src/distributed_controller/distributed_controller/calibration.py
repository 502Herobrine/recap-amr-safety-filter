"""Physical-chain calibration and explicit, falsifiable operating envelopes.

Measured extrema describe the recorded excitation. The reserved envelope is
checked on separate validation runs; it is never labelled a universal bound
from Monte Carlo samples. Frozen Lemma 3 functions are reused verbatim.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np

from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.core.sqrt_stopping_automaton import (
    PocketBudget,
    StoppingParameters,
    stopping_distance_sampled,
)

from .physical_audit import columns, load_physics, pose_envelope


def telemetry_rows(directory):
    with (Path(directory) / "telemetry.jsonl").open() as stream:
        for line in stream:
            yield json.loads(line)


def _legacy_physical_measurements(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    config = manifest["config"]
    count = len(config["scenario"]["initial_states"])
    shape = Rectangle(**config["common"]["shape"])
    traces = [load_physics(directory / f"amr_{i}_physics.csv") for i in range(count)]
    measurements = []
    for trace in traces:
        # Startup drop/contact settling is retained in the physical audit.
        # Identification includes every subsequent command and watchdog stop.
        active = trace["command_stamp_ns"][:-1] >= 0
        fresh = active & (trace["watchdog"][:-1] == 0)
        actual = np.diff(columns(trace, "v omega"), axis=0) / 0.001
        requested = columns(trace, "a alpha")[:-1]
        if not np.any(active):
            raise ValueError("Calibration needs active motor commands")
        residual = actual - requested
        cumulative = np.vstack([np.zeros(2), np.cumsum(residual * 0.001, axis=0)])
        yaw = pose_envelope(trace, shape)[0][:, 2]
        slip = -trace["vx"] * np.sin(yaw) + trace["vy"] * np.cos(yaw)
        valid_windows = np.flatnonzero(
            np.convolve(active.astype(int), np.ones(20, int), "valid") == 20
        )
        velocity_error_20ms = cumulative[valid_windows + 20] - cumulative[valid_windows]
        measurements.append(
            {
                "active_intervals": int(sum(active)),
                "net_model_residual_max": np.max(
                    abs(actual[active] - requested[active]), axis=0
                ).tolist(),
                "actual_acceleration_max": np.max(abs(actual[active]), axis=0).tolist(),
                "integrated_model_velocity_error_20ms_max": np.max(
                    abs(velocity_error_20ms), axis=0
                ).tolist(),
                "velocity_max": np.max(abs(columns(trace, "v omega")), axis=0).tolist(),
                "lateral_slip_max_m_s": float(
                    np.max(
                        abs(
                            -trace["vx"] * np.sin(pose_envelope(trace, shape)[0][:, 2])
                            + trace["vy"] * np.cos(pose_envelope(trace, shape)[0][:, 2])
                        )
                    )
                ),
                "lateral_slip_acceleration_max_m_s2": float(
                    np.max(abs(np.diff(slip)[active]) / 0.001)
                ),
                "execution_source_age_max_s": float(
                    np.max(
                        (trace["stamp_ns"][:-1][fresh] - trace["command_stamp_ns"][:-1][fresh])
                        * 1e-9
                    )
                ),
                "raw_input_max": np.max(abs(columns(trace, "raw_v raw_w")), axis=0).tolist(),
            }
        )
        if "receipt_ns" in trace.dtype.names:
            selected = trace[:-1][fresh]
            measurements[-1]["source_to_receipt_age_max_s"] = float(
                np.max(selected["receipt_ns"] - selected["command_stamp_ns"]) * 1e-9
            )
            measurements[-1]["receipt_to_application_s"] = [
                float(v)
                for v in (
                    np.min(selected["applied_ns"] - selected["receipt_ns"]) * 1e-9,
                    np.max(selected["applied_ns"] - selected["receipt_ns"]) * 1e-9,
                )
            ]
    observations, timings, modes = [], [], [[] for _ in range(count)]
    for row in telemetry_rows(directory):
        if row["kind"] == "observation":
            observations.append(row)
        if row["kind"] == "controller_metrics":
            timings.append(row)
            if "mode" in row:
                modes[row["robot_id"]].append(row)
    error_max = np.zeros(4)
    for row in observations:
        for i, state in enumerate(np.reshape(row["states"], (count, 5))):
            trace = traces[i]
            index = int(np.searchsorted(trace["stamp_ns"], row["stamp_ns"]))
            if index == len(trace) or trace["stamp_ns"][index] != row["stamp_ns"]:
                raise ValueError("Observation source epoch absent from native trace")
            truth = trace[index]
            qx, qy, qz, qw = (truth[k] for k in ("qx", "qy", "qz", "qw"))
            yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            errors = [
                np.linalg.norm(state[:2] - [truth["x"], truth["y"]]),
                abs(math.atan2(math.sin(state[2] - yaw), math.cos(state[2] - yaw))),
                abs(state[3] - truth["v"]),
                abs(state[4] - truth["omega"]),
            ]
            error_max = np.maximum(error_max, errors)
    stop = StoppingParameters(**config["common"]["stopping"])
    events = []
    holds = []
    native_stops = []
    for i, trace in enumerate(traces):
        braking = (trace["command_stamp_ns"] >= 0) & (trace["brake"] == 1)
        edges = np.diff(np.r_[False, braking, False].astype(int))
        for begin, limit in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        ):
            if limit - begin < 100:
                continue
            rest = np.max(abs(columns(trace[begin:limit], "v omega")), axis=1) <= 0.001
            captures = np.flatnonzero(
                np.convolve(rest.astype(int), np.ones(100, int), "valid") == 100
            )
            if not len(captures):
                continue
            end = begin + int(captures[0])
            segment = trace[begin : end + 1]
            motion = np.array(
                [
                    np.sum(np.linalg.norm(np.diff(columns(segment, "x y"), axis=0), axis=1)),
                    np.sum(abs(segment["omega"])) * 0.001,
                ]
            )
            ideal = np.array(
                [
                    stopping_distance_sampled(
                        trace["v"][begin], stop.a_stop, stop.gamma_v, stop.dt
                    ),
                    stopping_distance_sampled(
                        trace["omega"][begin], stop.alpha_stop, stop.gamma_omega, stop.dt
                    ),
                ]
            )
            native_stops.append(
                {
                    "robot": i,
                    "start_ns": int(trace["stamp_ns"][begin]),
                    "capture_s": (end - begin) * 0.001,
                    "confirmed_rest_s": 0.1,
                    "distance_m": float(motion[0]),
                    "angle_rad": float(motion[1]),
                    "start_speed": [float(trace["v"][begin]), float(trace["omega"][begin])],
                    "physical_overrun": np.maximum(0, motion - ideal).tolist(),
                }
            )
    stopping_modes = {"YIELD_BRAKE", "YIELD_REV_STOP", "YIELD_HOLD"}
    for i, robot_modes in enumerate(modes):
        prior = None
        for mode_index, row in enumerate(robot_modes):
            mode = row["mode"]
            if mode in stopping_modes and prior not in stopping_modes:
                trace = traces[i]
                begin = int(np.searchsorted(trace["stamp_ns"], row["stamp_ns"]))
                next_motion = next(
                    (
                        r["stamp_ns"]
                        for r in robot_modes[mode_index + 1 :]
                        if r["mode"] not in stopping_modes
                    ),
                    trace["stamp_ns"][-1] + 1,
                )
                limit = int(np.searchsorted(trace["stamp_ns"], next_motion))
                # Stop only counts after 100 consecutive native epochs at rest.
                rest = np.max(abs(columns(trace[begin:limit], "v omega")), axis=1) <= 0.001
                captures = (
                    np.flatnonzero(np.convolve(rest.astype(int), np.ones(100, int), "valid") == 100)
                    if len(rest) >= 100
                    else []
                )
                if len(captures):
                    end = begin + int(captures[0])
                    segment = trace[begin : end + 1]
                    distance = float(
                        np.sum(np.linalg.norm(np.diff(columns(segment, "x y"), axis=0), axis=1))
                    )
                    angle = float(np.sum(abs(segment["omega"])) * 0.001)
                    nominal = [
                        stopping_distance_sampled(
                            trace["v"][begin], stop.a_stop, stop.gamma_v, stop.dt
                        ),
                        stopping_distance_sampled(
                            trace["omega"][begin], stop.alpha_stop, stop.gamma_omega, stop.dt
                        ),
                    ]
                    events.append(
                        {
                            "robot": i,
                            "mode": mode,
                            "start_ns": row["stamp_ns"],
                            "capture_s": (trace["stamp_ns"][end] - row["stamp_ns"]) * 1e-9,
                            "confirmed_rest_s": 0.1,
                            "start_speed": [float(trace["v"][begin]), float(trace["omega"][begin])],
                            "distance_m": distance,
                            "angle_rad": angle,
                            "lemma3_ideal_budget": nominal,
                            "physical_overrun": np.maximum(
                                0, np.array([distance, angle]) - nominal
                            ).tolist(),
                        }
                    )
                else:
                    events.append(
                        {
                            "robot": i,
                            "mode": mode,
                            "start_ns": row["stamp_ns"],
                            "capture_s": None,
                            "reason": "no_sustained_stop_before_next_motion_or_trace_end",
                        }
                    )
            prior = mode
        # Every reported HOLD interval is checked against native unquantized
        # poses, including all interleaved contact motion.
        for mode_index, row in enumerate(robot_modes):
            if row["mode"] != "YIELD_HOLD" or (
                mode_index and robot_modes[mode_index - 1]["mode"] == "YIELD_HOLD"
            ):
                continue
            trace = traces[i]
            until = next(
                (r["stamp_ns"] for r in robot_modes[mode_index + 1 :] if r["mode"] != "YIELD_HOLD"),
                trace["stamp_ns"][-1],
            )
            begin = int(np.searchsorted(trace["stamp_ns"], row["stamp_ns"]))
            end = int(np.searchsorted(trace["stamp_ns"], until, side="right"))
            segment = trace[begin:end]
            if not len(segment):
                continue
            poses = pose_envelope(segment, shape)[0]
            yaw_drift = np.arctan2(
                np.sin(poses[:, 2] - poses[0, 2]), np.cos(poses[:, 2] - poses[0, 2])
            )
            holds.append(
                {
                    "robot": i,
                    "start_ns": row["stamp_ns"],
                    "duration_s": (until - row["stamp_ns"]) * 1e-9,
                    "position_drift_max_m": float(
                        np.max(np.linalg.norm(poses[:, :2] - poses[0, :2], axis=1))
                    ),
                    "heading_drift_max_rad": float(np.max(abs(yaw_drift))),
                    "true_speed_max": np.max(abs(columns(segment, "v omega")), axis=0).tolist(),
                }
            )
    return {
        "schema_version": 1,
        "source_directory": str(directory),
        "model_measurement_scope": "all native epochs after the first command, including watchdog braking",
        "robots": measurements,
        "observation_error_max": dict(
            zip(("position_m", "yaw_rad", "v_m_s", "omega_rad_s"), error_max.tolist(), strict=True)
        ),
        "successful_source_age_max_s": max(
            (
                r.get("observation_age_s", 0)
                for r in timings
                if "error" not in r and not r.get("expired_motion_rejected", False)
            ),
            default=0,
        ),
        "rejected_source_age_max_s": max(
            (
                r.get("observation_age_s", 0)
                for r in timings
                if "error" in r or r.get("expired_motion_rejected", False)
            ),
            default=0,
        ),
        "control_errors": sum("error" in r for r in timings),
        "stopping_events": events,
        "hold_events": holds,
        "native_brake_stops": native_stops,
    }


def calibrate_envelope(directories, config):
    """Reserve physical operating bounds from identification runs.

    The caller must validate this fixed envelope on separate physical runs.
    Noise bounds are enforced by the injector; empirical plant bounds have
    a 25% reserve and are explicit admission assumptions, checked by the audit.
    """
    native = [_native_directory(d) for d in directories]
    if any(native):
        if not all(native):
            raise ValueError("Cannot combine legacy and native physical identifications")
        return _native_calibrate_envelope(directories, config)
    measurements = [physical_measurements(d) for d in directories]
    robots = [r for m in measurements for r in m["robots"]]
    stops = [
        s
        for m in measurements
        for s in m["stopping_events"] + m["native_brake_stops"]
        if s.get("capture_s") is not None
    ]
    if not stops or not any(m["hold_events"] for m in measurements):
        raise ValueError("Identification requires sustained physical stops and HOLD intervals")

    def maximum(key):
        return np.max([r[key] for r in robots], axis=0)

    # Round outward, after reserving 25%, to auditable decimal bounds.
    def reserve(value, scale):
        return (np.ceil(np.asarray(value) * 1.25 * scale) / scale).tolist()

    observed = {
        "model_acceleration_error": maximum("net_model_residual_max").tolist(),
        "acceleration": maximum("actual_acceleration_max").tolist(),
        "velocity": maximum("velocity_max").tolist(),
        "model_velocity_error_20ms": maximum("integrated_model_velocity_error_20ms_max").tolist(),
        "slip_m_s": float(maximum("lateral_slip_max_m_s")),
        "source_to_execution_age_s": float(maximum("execution_source_age_max_s")),
        "stop_overrun": np.max([s["physical_overrun"] for s in stops], axis=0).tolist(),
    }
    envelope = {
        "position_m": 0.03,
        "yaw_rad": math.radians(1.5),
        "rest_quantization": config["runtime"]["stop_tolerance"],
        "model_acceleration_error": reserve(observed["model_acceleration_error"], 10),
        "acceleration": reserve(observed["acceleration"], 10),
        "velocity": reserve(observed["velocity"], 10),
        "model_velocity_error_20ms": reserve(observed["model_velocity_error_20ms"], 1000),
        "slip_m_s": reserve(observed["slip_m_s"], 10000),
        "source_to_execution_age_s": max(0.15, reserve(observed["source_to_execution_age_s"], 100)),
        "stop_overrun": reserve(observed["stop_overrun"], 1000),
    }
    budget = reserve_stopping_budget(
        config,
        position_bound=envelope["position_m"],
        yaw_bound=envelope["yaw_rad"],
        age_bound=envelope["source_to_execution_age_s"],
        overrun=envelope["stop_overrun"],
        acceleration_bound=envelope["acceleration"],
        velocity_bound=envelope["velocity"],
    )
    return {
        "schema_version": 1,
        "scope": "Gazebo ODE wheel-torque chain; fixed measured operating envelope with 25% reserve; held-out audit required",
        "identification": measurements,
        "measured_maxima": observed,
        "envelope": envelope,
        "stopping_budget": budget,
    }


def _legacy_constraint_error_measurements(
    directory,
    *,
    noise_seed=41,
    stride=1,
    position=0.03,
    yaw=math.pi / 120,
    recorded=False,
    noise_mode=None,
):
    """Identify fixed-k2 affine row errors on physical excitation, with bounded noise.

    The permanent corner rows and smooth SAT rows are evaluated before
    responsibility allocation. The full physical acceleration residual is
    projected onto each row's gains; branch selection is audited separately.
    Offline injection covers every selected identification epoch. Recorded
    replay uses the saved states, including the original activation schedule.
    """
    from python_sim.core._jit_geometry import fast_corner_wall_rows
    from python_sim.core.smooth_sat_cbf import (
        GeometryEvaluation,
        braking_hocbf,
        pair_geometry,
        wall_sample_array,
    )
    from python_sim.dynamics.diff_drive_2nd_order import State

    from .runtime import BoundedNoise, build_filter, quantize_rest

    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    config = deepcopy(manifest["config"])
    config["common"]["robustness"].update(gain_error=[0, 0], drift_error=0, temporal_lipschitz=0)
    controller = build_filter(config)
    count = len(config["scenario"]["initial_states"])
    traces = [load_physics(directory / f"amr_{i}_physics.csv") for i in range(count)]
    poses = [pose_envelope(t, controller.shapes[i])[0] for i, t in enumerate(traces)]
    mode = config["observation"].get("noise_mode", BoundedNoise.LEGACY)
    if not recorded and noise_mode is not None:
        mode = noise_mode
    noise = BoundedNoise(noise_seed, position, yaw, mode=mode)

    def rows(states):
        result = [[] for _ in states]
        braking = np.array(list(vars(controller.braking).values()))
        for i, state in enumerate(states):
            p = controller.drives[i].parameters
            drive = np.array(
                [
                    p.b_v,
                    p.b_omega,
                    p.damping_v_bound,
                    p.damping_omega_bound,
                    p.damping_v_slope,
                    p.damping_omega_slope,
                ]
            )
            shape = controller.shapes[i]
            # Each wall contributes exactly its four permanent corner rows.
            # Optional remainder rows have different units and no robust-margin
            # subtraction; their activation must not shift corner identities.
            for wall in controller.walls:
                a, b, *_ = fast_corner_wall_rows(
                    state.q,
                    state.nu,
                    drive,
                    np.array([shape.half_length, shape.half_width]),
                    np.array([[*wall.normal, wall.offset]]),
                    controller.geometry.wall_clearance,
                    braking,
                    0.0,
                    False,
                    wall_sample_array(state, controller.drives[i], shape, controller.wall_sampling),
                )
                result[i].extend(zip(a, b, strict=True))
            for obstacle in controller.obstacles:
                geo = pair_geometry(
                    state.q, obstacle.pose, shape, obstacle.shape, controller.obstacle_geometry
                )
                local = GeometryEvaluation(geo.value, geo.gradient[:3], geo.hessian[:3, :3])
                evaluation = braking_hocbf(
                    local, [state], [controller.drives[i]], controller.braking
                )
                result[i].append((evaluation.gains[0], evaluation.drift))
        for i in range(count):
            for j in range(i + 1, count):
                geo = pair_geometry(
                    states[i].q,
                    states[j].q,
                    controller.shapes[i],
                    controller.shapes[j],
                    controller.geometry,
                )
                evaluation = braking_hocbf(
                    geo,
                    [states[i], states[j]],
                    [controller.drives[i], controller.drives[j]],
                    controller.braking,
                )
                for k, index in enumerate((i, j)):
                    result[index].append((evaluation.gains[k], evaluation.drift))
        return result

    gain, drift, model, temporal = np.zeros(2), 0.0, 0.0, 0.0
    previous = None
    compared, activation_changes = 0, 0
    observations = [r for r in telemetry_rows(directory) if r["kind"] == "observation"]
    for row in observations[::stride]:
        indices = [int(np.searchsorted(t["stamp_ns"], row["stamp_ns"])) for t in traces]
        if any(k + 20 >= len(t) for k, t in zip(indices, traces, strict=True)):
            continue
        states = [
            State(*p[k], t["v"][k], t["omega"][k])
            for p, t, k in zip(poses, traces, indices, strict=True)
        ]
        true = quantize_rest(states, config["runtime"]["stop_tolerance"])
        measured = (
            [State(*s) for s in np.reshape(row["states"], (count, 5))]
            if recorded
            else quantize_rest(
                noise.apply(states, source_epoch_ns=row["stamp_ns"], robot_ids=range(count))
                if noise.mode == BoundedNoise.INDEXED
                else noise.apply(states),
                config["runtime"]["stop_tolerance"],
            )
        )
        snapshots = [rows(s) for s in (true, measured)]
        if previous is not None:
            delta_t = (row["stamp_ns"] - previous[0]) * 1e-9
            for old, new in zip(previous[1], snapshots[0], strict=True):
                for (a0, b0), (a1, b1) in zip(old, new, strict=True):
                    temporal = max(
                        temporal, float(abs(a1 - a0) @ [1.8, 1.3] + abs(b1 - b0)) / delta_t
                    )
        previous = row["stamp_ns"], snapshots[0]
        for i in range(count):
            native, observed_rows = [snap[i] for snap in snapshots]
            t, k = traces[i], indices[i]
            dv = np.diff(columns(t[k : k + 21], "v omega"), axis=0) / 0.001
            error = np.max(abs(dv - columns(t[k : k + 20], "a alpha")), axis=0)
            for (a, b), (a_hat, b_hat) in zip(native, observed_rows, strict=True):
                gain = np.maximum(gain, abs(a - a_hat))
                drift = max(drift, abs(b - b_hat))
                model = max(model, float(abs(a) @ error))
                compared += 1
    return {
        "source_directory": str(directory),
        "noise_seed": config["observation"].get("seed") if recorded else noise_seed,
        "noise_mode": mode,
        "noise_index_fields": ["seed", "robot_id", "source_epoch_ns"]
        if mode == BoundedNoise.INDEXED
        else None,
        "observation_source": "recorded"
        if recorded
        else "seeded bounded injection on identification truth",
        "observation_stride": stride,
        "compared_rows": compared,
        "activation_changes": activation_changes,
        "gain_error": gain.tolist(),
        "drift_error": drift,
        "projected_model_error": model,
        "temporal_lipschitz": temporal,
        "position_bound_m": position,
        "yaw_bound_rad": yaw,
        "fixed_k2": config["common"]["braking"]["k2"],
    }


def fixed_robustness_from_measurements(rows, age_bound, dt=0.02):
    """Freeze k2, reserve coefficient bounds, then compute margins (Prop. 2).

    Temporal reserve covers the accepted source age plus one ZOH period. These
    empirical row bounds must be checked independently before certification.
    """
    if any(r.get("identified") is False or r.get("robust_margin_eligible") is False for r in rows):
        raise ValueError("Rejected or dimensionally incomplete native row measurements cannot define a robust margin")
    gains = {r["fixed_k2"] for r in rows}
    if len(gains) != 1 or not rows or age_bound < 0 or dt <= 0:
        raise ValueError("Row measurements must share a fixed gain and valid time budget")
    gain_error = 1.25 * np.max([r["gain_error"] for r in rows], axis=0)
    drift_error = 1.25 * max(r["drift_error"] + 2 * r["projected_model_error"] for r in rows)
    temporal = 1.25 * max(r["temporal_lipschitz"] for r in rows) * (age_bound + dt) / dt
    bounds = dict(
        k2=gains.pop(),
        gain_error=gain_error.tolist(),
        drift_error=drift_error,
        temporal_lipschitz=temporal,
    )
    from python_sim.core.decoupled_responsibility import RobustnessBounds
    from python_sim.core.types import InputBox

    box = InputBox([-1.8, -1.3], [1.8, 1.3])
    model = RobustnessBounds(**bounds)
    return {
        "bounds": bounds,
        "input_amplitude": [1.8, 1.3],
        "source_age_budget_s": age_bound,
        "pair_margin_upper": model.margin(box, dt, fixed_k2=model.k2),
        "wall_margin_upper": model.margin(box, dt, fixed_k2=model.k2, share=1),
        "scope": "fixed reserved identification envelope; a positive geometric trajectory audit is required even when Tier-2 remains algebraically feasible",
    }


def check_physical_envelope(measured, envelope):
    """Every declared physical bound is an acceptance condition on a held-out run."""
    checks = {}
    errors = measured["observation_error_max"]
    checks["position"] = errors["position_m"] <= envelope["position_m"] + 1e-12
    checks["yaw"] = errors["yaw_rad"] <= envelope["yaw_rad"] + 1e-12
    checks["quantization"] = (
        max(errors["v_m_s"], errors["omega_rad_s"]) <= envelope["rest_quantization"] + 1e-12
    )
    for i, robot in enumerate(measured["robots"]):
        for field, limit in (
            ("net_model_residual_max", "model_acceleration_error"),
            ("actual_acceleration_max", "acceleration"),
            ("velocity_max", "velocity"),
            ("integrated_model_velocity_error_20ms_max", "model_velocity_error_20ms"),
            ("lateral_slip_max_m_s", "slip_m_s"),
            ("execution_source_age_max_s", "source_to_execution_age_s"),
        ):
            checks[f"robot_{i}:{limit}"] = bool(
                robot[field] is not None
                and np.all(np.asarray(robot[field]) <= np.asarray(envelope[limit]) + 1e-12)
            )
        if measured.get("controller_implementation") == _NATIVE_IMPLEMENTATION:
            for field, limit in (
                ("integrated_model_velocity_endpoint_error_20ms_max", "model_velocity_endpoint_error_20ms"),
                ("maximum_body_error_between_1ms_m", "body_hold_pose_error_m"),
            ):
                checks[f"robot_{i}:{limit}"] = bool(
                    robot.get(field) is not None and limit in envelope
                    and np.all(np.asarray(robot[field]) <= np.asarray(envelope[limit]) + 1e-12))
            checks[f"robot_{i}:measured_native_holds"] = robot["calibration_excitation_holds"] > 0
            checks[f"robot_{i}:wheel_slip"] = bool("wheel_slip_m_s" in envelope and np.all(
                np.asarray([wheel["maximum_abs_slip_m_s"] for wheel in robot["wheel_end"]["wheels"]])
                <= np.asarray(envelope["wheel_slip_m_s"]) + 1e-12))
    if measured.get("controller_implementation") == _NATIVE_IMPLEMENTATION:
        checks["native:original_actual_execution_contracts"] = measured["native_execution"]["all_execution_contracts_passed"]
    captured = [
        s
        for s in measured["stopping_events"] + measured["native_brake_stops"]
        if s.get("capture_s") is not None
    ]
    checks["stop_overrun"] = bool(captured) and all(
        np.all(np.asarray(s["physical_overrun"]) <= np.asarray(envelope["stop_overrun"]) + 1e-12)
        for s in captured
    )
    return {"checks": checks, "passed": all(checks.values())}


def reserve_stopping_budget(
    config, *, position_bound, yaw_bound, age_bound, overrun, acceleration_bound=None,
    velocity_bound=None,
):
    """Add physical-chain allowances outside the frozen two-channel formula."""
    values = np.asarray([position_bound, yaw_bound, age_bound, *overrun], dtype=float)
    if values.shape != (5,) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Calibration allowances must be finite and nonnegative")
    stop = StoppingParameters(**config["common"]["stopping"])
    budget = PocketBudget(**config["common"].get("pocket_budget", {}))
    ideal = np.array(budget.totals(stop))
    quantization = config["runtime"]["stop_tolerance"]
    rates = np.array([abs(stop.v_min), budget.omega_trigger]) + quantization
    # Physical acceleration includes motor response and model mismatch; using
    # only the commanded net limits would undercount the delay remainder.
    if acceleration_bound is None:
        acceleration_bound = (
            config.get("calibration", {}).get("envelope", {}).get("acceleration", [1.5, 1.0])
        )
    acceleration = np.asarray(acceleration_bound, dtype=float)
    if (
        acceleration.shape != (2,)
        or not np.isfinite(acceleration).all()
        or np.any(acceleration < 0)
    ):
        raise ValueError("Physical acceleration bounds must be finite and nonnegative")
    latency = rates * age_bound + 0.5 * acceleration * age_bound**2
    # Delay can increase the speed at which braking starts. Charging only its
    # displacement, then braking from the old sampled speed, omits this term.
    capture_rates = rates + acceleration * age_bound
    if velocity_bound is None:
        velocity_bound = config.get("calibration", {}).get("envelope", {}).get("velocity")
    if velocity_bound is not None:
        velocity_bound = np.asarray(velocity_bound, dtype=float)
        if (velocity_bound.shape != (2,) or not np.isfinite(velocity_bound).all()
                or np.any(velocity_bound < rates)):
            raise ValueError("Velocity bounds must cover both quantized trigger rates")
        capture_rates = np.minimum(capture_rates, velocity_bound)
    delayed_stop = np.array([
        budget.position_trigger + stopping_distance_sampled(
            capture_rates[0], stop.a_stop, stop.gamma_v, stop.dt
        ),
        budget.heading_trigger + stopping_distance_sampled(
            capture_rates[1], stop.alpha_stop, stop.gamma_omega, stop.dt
        ),
    ])
    rate_remainder = delayed_stop - ideal
    extra = np.array([position_bound, yaw_bound]) + latency + rate_remainder + np.asarray(overrun)
    total = ideal + extra
    return {
        "lemma3_ideal": ideal.tolist(),
        "observation": [position_bound, yaw_bound],
        "latency_remainder": latency.tolist(),
        "quantized_trigger_rates": rates.tolist(),
        "braking_start_rate_bounds": capture_rates.tolist(),
        "quantization_and_latency_stop_remainder": rate_remainder.tolist(),
        "physical_acceleration_bound": acceleration.tolist(),
        "physical_overrun_reserve": list(overrun),
        "required_tolerances": total.tolist(),
        "configured_tolerances": [budget.position_tolerance, budget.heading_tolerance],
        "fits_configured_budget": bool(
            np.all(total <= [budget.position_tolerance, budget.heading_tolerance])
        ),
    }


# The legacy functions above retain their original measurement and row-adapter
# semantics. Native evidence is joined directly, without a LocalFilter adapter.
_NATIVE_IMPLEMENTATION = "amr_control_core_cpp17_double"
_NATIVE_PERIOD_NS = 20_000_000
_NATIVE_PERIOD_S = 0.02


def _native_directory(directory):
    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    return (
        manifest.get("controller_implementation") == _NATIVE_IMPLEMENTATION
        or manifest.get("config", {}).get("runtime", {}).get("implementation") == "cpp"
    )


def physical_measurements(directory):
    """Dispatch by the recorded implementation; native failures never fall back."""
    if _native_directory(directory):
        return native_physical_measurements(directory)
    return _legacy_physical_measurements(directory)


def _native_json_rows(path):
    def reject(value):
        raise ValueError(f"Nonfinite JSON number in {path}: {value}")

    result = []
    with Path(path).open() as stream:
        for index, line in enumerate(stream, 1):
            row = json.loads(line, parse_constant=reject)
            if not isinstance(row, dict):
                raise ValueError(f"Non-object native log row: {path}:{index}")
            result.append(row)
    return result


def _native_vector(value, length, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"Invalid native {name}")
    return result


def _native_roundoff(*values):
    return 128 * np.finfo(float).eps * max(
        [1.0, *(float(np.max(abs(np.asarray(value)))) for value in values)]
    )


def _native_drives(config):
    from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters

    count = len(config["scenario"]["initial_states"])
    overrides = config["scenario"].get("drive_overrides", [None] * count)
    if len(overrides) != count:
        raise ValueError("Native physical drive overrides omit a robot")
    result = []
    for override in overrides:
        parameters = {**config["common"].get("drive", {}), **(override or {})}
        result.append(DifferentialDrive(DriveParameters(**parameters)))
    return result


def _native_states(trace, shape):
    poses, tilt, travel = pose_envelope(trace, shape)
    return np.column_stack([poses, columns(trace, "v omega")]), tilt, travel


def _native_interval(trace, begin, end):
    first, last = np.searchsorted(trace["stamp_ns"], [begin, end])
    if (first >= len(trace) or last >= len(trace)
            or trace["stamp_ns"][first] != begin or trace["stamp_ns"][last] != end):
        raise ValueError("Actual native apply/hold endpoint is absent from 1ms physics")
    if last < first or last - first != (end - begin) // 1_000_000:
        raise ValueError("Incomplete 1ms native apply/hold interval")
    return int(first), int(last)


def _native_epoch_map(rows, name, *, predicate=lambda row: True):
    result, duplicates = {}, []
    for row in rows:
        if not predicate(row):
            continue
        source = row.get("source_epoch_ns", row.get("stamp_ns"))
        if isinstance(source, bool) or not isinstance(source, int) or source < 0:
            raise ValueError(f"Invalid source epoch in {name}")
        if source in result:
            duplicates.append(source)
        else:
            result[source] = row
    return result, duplicates


def _native_wheel_measurements(directory, robot, trace, manifest):
    """Request, motor state, joint input and reaction remain distinct signals."""
    import xml.etree.ElementTree as ET

    name = f"amr_{robot}.urdf"
    path = Path(directory) / name
    if not path.is_file():
        raise ValueError("Native wheel calibration requires the recorded robot description")
    plugins = [plugin for plugin in ET.parse(path).getroot().iter("plugin")
               if "amr_net_drive" in plugin.get("filename", "")]
    if len(plugins) != 1:
        raise ValueError("Native robot description must identify one physical wheel plugin")
    plugin = plugins[0]
    physical = {key: float(plugin.findtext(key)) for key in
                ("wheel_radius", "wheel_separation", "motor_time_constant")}
    if not np.isfinite(list(physical.values())).all() or min(
            physical["wheel_radius"], physical["wheel_separation"]) <= 0 or physical["motor_time_constant"] < 0:
        raise ValueError("Invalid recorded wheel dimensions or motor lag")
    if physical["motor_time_constant"] != manifest["config"]["plant"]["motor_time_constant"]:
        raise ValueError("Recorded physical motor lag differs from the native profile")
    active = trace["command_stamp_ns"] >= 0
    if not np.any(active):
        active = np.ones(len(trace), dtype=bool)
    mass, inertia = trace["assembled_mass"], trace["assembled_yaw_inertia"]
    if np.any(mass <= 0) or np.any(inertia <= 0) or np.ptp(mass) != 0 or np.ptp(inertia) != 0:
        raise ValueError("Invalid or changing recorded assembled mass/inertia")
    wheels = []
    for side in ("l", "r"):
        requested = trace[f"requested_torque_{side}"]
        motor = trace[f"motor_torque_{side}"]
        joint = trace[f"joint_torque_{side}"]
        reaction = trace[f"reaction_torque_{side}"]
        x, y = requested[1:] - motor[:-1], np.diff(motor)
        excited = active[1:] & (abs(x) > _native_roundoff(x, y))
        fitted_beta = fitted_lag = fitted_error = None
        if np.any(excited):
            fitted_beta = float(np.dot(x[excited], y[excited]) / np.dot(x[excited], x[excited]))
            if 0 < fitted_beta <= 1:
                fitted_lag = 0.0 if fitted_beta == 1 else -0.001 / math.log1p(-fitted_beta)
            fitted_error = float(np.max(abs(y[excited] - fitted_beta * x[excited])))
        tau = physical["motor_time_constant"]
        declared_beta = -math.expm1(-0.001 / tau) if tau > 0 else 1.0
        wheels.append({
            "side": side, "units": "Nm except slip (m/s) and motor lag (s)",
            "requested_torque_abs_max_Nm": float(np.max(abs(requested[active]))),
            "motor_torque_abs_max_Nm": float(np.max(abs(motor[active]))),
            "joint_input_torque_abs_max_Nm": float(np.max(abs(joint[active]))),
            "reaction_torque_abs_max_Nm": float(np.max(abs(reaction[active]))),
            "request_to_motor_difference_abs_max_Nm": float(np.max(abs(requested[active] - motor[active]))),
            "motor_to_joint_difference_abs_max_Nm": float(np.max(abs(motor[active] - joint[active]))),
            "joint_to_reaction_difference_abs_max_Nm": float(np.max(abs(joint[active] - reaction[active]))),
            "effort_limit_Nm": float(np.min(trace[f"effort_limit_{side}"])),
            "joint_effort_exceedance_count": int(np.sum(abs(joint[active]) > trace[f"effort_limit_{side}"][active] + _native_roundoff(joint))),
            "saturated_1ms_samples": int(np.sum(trace[f"wheel_saturated_{side}"][active] != 0)),
            "saturated_fraction": float(np.mean(trace[f"wheel_saturated_{side}"][active] != 0)),
            "maximum_abs_slip_m_s": float(np.max(abs(trace[f"slip_{side}"][active]))),
            "motor_lag_excitation_samples": int(np.sum(excited)),
            "identified_motor_beta": fitted_beta, "identified_motor_time_constant_s": fitted_lag,
            "identified_motor_update_error_abs_max_Nm": fitted_error,
            "declared_motor_update_error_abs_max_Nm": float(np.max(abs(y - declared_beta * x))),
        })
    radius, separation = physical["wheel_radius"], physical["wheel_separation"]
    inverse = np.column_stack([
        (trace["joint_torque_l"] + trace["joint_torque_r"]) / (radius * mass),
        (trace["joint_torque_r"] - trace["joint_torque_l"]) * separation / (2 * radius * inertia),
    ])
    return {"robot_description": name, "physical_parameters": physical,
            "assembled_mass_kg": float(mass[0]), "assembled_yaw_inertia_kg_m2": float(inertia[0]),
            "wheels": wheels, "joint_input_equivalent_raw_abs_max": np.max(abs(inverse[active]), axis=0).tolist(),
            "joint_input_equivalent_raw_units": ["m/s^2", "rad/s^2"],
            "inner_raw_abs_max": np.max(abs(columns(trace, "raw_v raw_w")[active]), axis=0).tolist(),
            "inner_raw_saturation_samples": np.sum(columns(trace, "raw_saturated_v raw_saturated_w")[active] != 0, axis=0).tolist(),
            "torque_interpretation": "joint input is GetForce after SetForce; reaction is the separately recorded joint feedback. Neither replaces the outer native raw command."}


def _native_rest_and_stops(trace, states, stop, modes):
    """Measured sustained rest is distinct from an exact-HOLD authorization."""
    active = trace["command_stamp_ns"] >= 0
    rest = active & (np.max(abs(states[:, 3:]), axis=1) <= 0.001)
    changes = np.diff(np.r_[False, rest, False].astype(int))
    holds = []
    for first, last in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True):
        if last - first < 101:
            continue
        poses = states[first:last, :3]
        angle = np.arctan2(np.sin(poses[:, 2] - poses[0, 2]), np.cos(poses[:, 2] - poses[0, 2]))
        holds.append({"kind": "measured_sustained_rest", "start_ns": int(trace["stamp_ns"][first]),
                      "duration_s": (last - first - 1) * 0.001,
                      "position_drift_max_m": float(np.max(np.linalg.norm(poses[:, :2] - poses[0, :2], axis=1))),
                      "heading_drift_max_rad": float(np.max(abs(angle))),
                      "true_speed_max": np.max(abs(states[first:last, 3:]), axis=0).tolist(),
                      "physical_rest_tolerance": 0.001, "exact_hold_authority": False})

    requests = []
    braking = active & (trace["brake"] != 0)
    edges = np.diff(np.r_[False, braking, False].astype(int))
    for first, last in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        requests.append((int(first), int(last), "physical_brake"))
    prior = None
    stopping = {"YIELD_BRAKE", "YIELD_REV_STOP", "YIELD_HOLD"}
    for index, (apply, mode) in enumerate(modes):
        if mode in stopping and prior not in stopping:
            until = next((at for at, following in modes[index + 1:] if following not in stopping),
                         int(trace["stamp_ns"][-1]) + 1)
            first = int(np.searchsorted(trace["stamp_ns"], apply))
            last = int(np.searchsorted(trace["stamp_ns"], until))
            requests.append((first, last, mode))
        prior = mode
    events, native = [], []
    for first, last, mode in requests:
        if first >= len(trace) or last - first < 101:
            continue
        captures = np.flatnonzero(np.convolve(rest[first:last].astype(int), np.ones(101, int), "valid") == 101)
        result = {"mode": mode, "start_ns": int(trace["stamp_ns"][first]),
                  "start_speed": states[first, 3:].tolist(), "confirmed_rest_s": 0.1,
                  "capture_s": None}
        if len(captures):
            end = first + int(captures[0])
            position = float(np.sum(np.linalg.norm(np.diff(states[first:end + 1, :2], axis=0), axis=1)))
            heading = float(np.sum(abs(np.diff(np.unwrap(states[first:end + 1, 2])))))
            ideal = [stopping_distance_sampled(states[first, 3], stop.a_stop, stop.gamma_v, stop.dt),
                     stopping_distance_sampled(states[first, 4], stop.alpha_stop, stop.gamma_omega, stop.dt)]
            result.update(capture_s=(end - first) * 0.001, distance_m=position, angle_rad=heading,
                          lemma3_ideal_budget=ideal, physical_overrun=np.maximum(0, np.array([position, heading]) - ideal).tolist())
        else:
            result["reason"] = "no_sustained_stop_before_next_motion_or_trace_end"
        (native if mode == "physical_brake" else events).append(result)
    return holds, events, native


def native_physical_measurements(directory):
    """Join original controls, publications, actual reports and every 1ms hold.

    A complete measured excitation can identify a residual which violated the
    old bound. It remains a rejected execution contract, never a passing task.
    """
    from python_sim.dynamics.diff_drive_2nd_order import State

    from .native_execution_audit import audit_actual_hold, audit_application_phase

    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("controller_implementation") != _NATIVE_IMPLEMENTATION:
        raise ValueError("Native calibration requires the recorded native implementation manifest")
    config = manifest["config"]
    if config["common"]["stopping"]["dt"] != _NATIVE_PERIOD_S:
        raise ValueError("Native calibration retains the original20ms hold")
    count = len(config["scenario"]["initial_states"])
    shape = Rectangle(**config["common"]["shape"])
    drives = _native_drives(config)
    telemetry = _native_json_rows(directory / "telemetry.jsonl")
    observations, duplicate_observations = _native_epoch_map(
        telemetry, "shared observation", predicate=lambda row: row.get("kind") == "observation")
    record_files = {"manifest.json", "telemetry.jsonl"}
    traces, fleet_states, tilts, travels, controls, events, reports = [], [], [], [], [], [], []
    failures = [{"reason": "duplicate_shared_observation", "source_epoch_ns": source}
                for source in duplicate_observations]
    duplicate_controls = []
    required = {
        "controller_raw_v", "controller_raw_w", "requested_net_a", "requested_net_alpha",
        "measured_interval_source_ns", "measured_requested_a", "measured_requested_alpha",
        "requested_torque_l", "requested_torque_r", "motor_torque_l", "motor_torque_r",
        "joint_torque_l", "joint_torque_r", "reaction_torque_l", "reaction_torque_r",
        "effort_limit_l", "effort_limit_r", "wheel_saturated_l", "wheel_saturated_r", "slip_l", "slip_r",
        "raw_saturated_v", "raw_saturated_w", "assembled_mass", "assembled_yaw_inertia",
        "source_epoch_ns", "sequence", "body_contacts", "peer_contacts", "wall_contacts",
    }
    for robot in range(count):
        path = directory / f"amr_{robot}_physics.csv"
        trace = load_physics(path)
        if not required.issubset(trace.dtype.names):
            raise ValueError(f"Native physical columns missing: {sorted(required - set(trace.dtype.names))}")
        state, tilt, travel = _native_states(trace, shape)
        traces.append(trace); fleet_states.append(state); tilts.append(tilt); travels.append(travel)
        record_files.add(path.name)
        streams = []
        for suffix in ("native_control", "native_execution", "execution"):
            path = directory / f"amr_{robot}_{suffix}.jsonl"
            if not path.is_file():
                raise ValueError(f"Original native calibration artifact missing: {path.name}")
            record_files.add(path.name)
            streams.append(_native_json_rows(path))
        control, duplicates = _native_epoch_map(streams[0], "native control")
        for source in duplicates:
            failures.append({"robot_id": robot, "source_epoch_ns": source, "reason": "duplicate_native_control_epoch"})
        duplicate_controls.append(set(duplicates)); controls.append(control)
        events.append(streams[1]); reports.append(streams[2])

    peer_consistent = {}
    semantic_keys = ("epoch_ns", "sequence", "count", "source_states", "configuration_version", "robots", "pairs", "qualified",
                     "effective_modes", "effective_references", "effective_priorities", "history_input_epoch",
                     "history_pending_epoch", "history_input_entries", "history_pending_entries")
    for source in sorted(set().union(*(set(local) for local in controls))):
        snapshots = [local.get(source) for local in controls]
        records = [{key: row.get(key) for key in semantic_keys} for row in snapshots if row is not None]
        peer_consistent[source] = len(records) == count and all(record == records[0] for record in records[1:])
        if not peer_consistent[source]:
            failures.append({"source_epoch_ns": source, "reason": "peer_native_snapshot_mismatch"})

    error_max = np.zeros(4)
    for source, observation in observations.items():
        observed = np.asarray(observation["states"], dtype=float)
        if observed.shape != (count * 5,) or not np.isfinite(observed).all():
            raise ValueError("Invalid shared native observation")
        for robot, measured in enumerate(observed.reshape(count, 5)):
            index, _ = _native_interval(traces[robot], source, source)
            truth = fleet_states[robot][index]
            error_max = np.maximum(error_max, [np.linalg.norm(measured[:2] - truth[:2]),
                abs(math.remainder(float(measured[2] - truth[2]), 2 * math.pi)),
                abs(measured[3] - truth[3]), abs(measured[4] - truth[4])])

    robots, all_holds, rest_events, stop_events, native_stops = [], [], [], [], []
    for robot, trace in enumerate(traces):
        publication, duplicate_publications = _native_epoch_map(
            [row for row in telemetry if row.get("robot_id") == robot], "motion publication",
            predicate=lambda row: row.get("kind") == "command" and row.get("brake") is False)
        phases = {}
        for report in reports[robot]:
            source = report.get("source_epoch_ns")
            if isinstance(source, bool) or not isinstance(source, int) or source < 0:
                raise ValueError("Invalid native execution-report epoch")
            phases.setdefault(source, {}).setdefault(report.get("phase"), []).append(report)
        history, duplicate_history = _native_epoch_map(events[robot], "native history", predicate=lambda row:
            row.get("history_event") == "actual_complete_fleet_hold")
        holds, modes = [], []
        for source in sorted(set(controls[robot]) | set(phases)):
            local, stages = controls[robot].get(source), phases.get(source, {})
            if local is not None and local.get("command_brake", True):
                continue
            if local is None or len(local.get("robots", [])) != count or source not in observations:
                failures.append({"robot_id": robot, "source_epoch_ns": source, "reason": "missing_original_candidate_or_observation"})
                continue
            own = local["robots"][robot]
            raw = _native_vector(own["raw_control"], 2, "raw command")
            net = _native_vector(own["net_control"], 2, "NET command")
            row_errors = []
            candidate = {"source_epoch_ns": source, "raw": raw.tolist(), "net": net.tolist(),
                         "session_generation": local.get("session_generation", 0),
                         "session_barrier_steady_ns": local.get("session_barrier_steady_ns", -1),
                         "receipt_steady_ns": local.get("receipt_steady_ns", -1),
                         "publish_steady_ns": local.get("publish_steady_ns", -1)}
            if (local.get("backend") != _NATIVE_IMPLEMENTATION or local.get("epoch_ns") != source
                    or local.get("sequence") != source // _NATIVE_PERIOD_NS + 1 or local.get("robot_id") != robot):
                row_errors.append("original_native_candidate_binding_mismatch")
            if not peer_consistent.get(source) or source in duplicate_controls[robot] or source in duplicate_observations:
                row_errors.append("original_peer_or_observation_epoch_not_unique")
            if (len(stages.get(1, [])) != 1 or len(stages.get(2, [])) != 1
                    or source in duplicate_publications):
                row_errors.append("nonunique_or_missing_actual_apply_hold")
            terminal = stages.get(2, [None])[0]
            applied = stages.get(1, [None])[0]
            command = publication.get(source)
            if terminal is None or applied is None:
                holds.append({"robot_id": robot, "source_epoch_ns": source, "contract_valid": False,
                              "calibration_excitation_valid": False, "failures": row_errors})
                continue
            row_errors.extend(audit_application_phase(applied, terminal, candidate, robot, config, command))
            begin, end = int(terminal["apply_ns"]), int(terminal["hold_end_ns"])
            try:
                first, last = _native_interval(trace, begin, end)
            except ValueError as error:
                row_errors.append(str(error)); first = last = None
            if begin != applied.get("apply_ns") or end - begin != _NATIVE_PERIOD_NS:
                row_errors.append("actual_apply_hold_duration_mismatch")
            if not (terminal.get("sequence") == local["sequence"] and terminal.get("raw_control") == raw.tolist()
                    and terminal.get("requested_net") == net.tolist() and terminal.get("complete") is True
                    and terminal.get("robot_id") == robot and applied.get("robot_id") == robot):
                row_errors.append("actual_execution_does_not_match_original_command")
            if not (command and command.get("qualified") is True and command.get("raw_control") == raw.tolist()
                    and command.get("net") == net.tolist() and command.get("sequence") == local["sequence"]
                    and command.get("not_before_ns") == applied.get("apply_ns")
                    and command.get("hold_until_ns") == terminal.get("hold_end_ns")):
                row_errors.append("original_publication_not_bound_to_actual_apply_hold")
            if not (own.get("execution_qualified") is True and own.get("tier") == 1 and own.get("maximum_slack") == 0
                    and own.get("algebraic_feasible") is True):
                row_errors.append("original_native_command_was_not_qualified_Tier1")
            measured = np.asarray(observations[source]["states"], dtype=float).reshape(count, 5)[robot]
            lower = _native_vector(own["input_box_lower"], 2, "original lower input box")
            upper = _native_vector(own["input_box_upper"], 2, "original upper input box")
            box_violation = np.maximum(lower - raw, raw - upper)
            if np.any(box_violation > _native_roundoff(lower, upper, raw)):
                row_errors.append("original_raw_outside_recorded_input_box")
            expected_net = drives[robot].net_acceleration(State(*measured), raw)
            if np.any(abs(expected_net - net) > _native_roundoff(expected_net, net)):
                row_errors.append("original_observation_raw_to_NET_mismatch")
            result = {"robot_id": robot, "source_epoch_ns": source, "apply_ns": begin, "hold_end_ns": end,
                      "session_generation": candidate["session_generation"],
                      "session_barrier_steady_ns": candidate["session_barrier_steady_ns"],
                      "raw_control": raw.tolist(), "requested_net": net.tolist(),
                      "original_input_box_lower": lower.tolist(), "original_input_box_upper": upper.tolist(),
                      "raw_to_NET_difference": (expected_net - net).tolist(),
                      "original_mode": own.get("effective_mode"), "terminal": own.get("terminal"),
                      "history_event": history.get(source), "contract_valid": False,
                      "calibration_excitation_valid": False, "failures": row_errors}
            if first is not None and last - first == 20:
                segment = trace[first:last + 1]
                states = fleet_states[robot][first:last + 1]
                times = np.arange(21) * 0.001
                actual = np.diff(states[:, 3:], axis=0) / 0.001
                residual = actual - net
                prefix = states[:, 3:] - states[0, 3:] - times[:, None] * net
                predicted = drives[robot].held_trajectory(State(*states[0]), net, times)
                position = np.linalg.norm(states[:, :2] - predicted[:, :2], axis=1)
                heading = abs(np.arctan2(np.sin(states[:, 2] - predicted[:, 2]), np.cos(states[:, 2] - predicted[:, 2])))
                body = position + shape.radius * heading + tilts[robot][first:last + 1]
                nominal_travel = np.linalg.norm(np.diff(predicted[:, :2], axis=0), axis=1) + shape.radius * abs(np.diff(predicted[:, 2]))
                remainder = 0.5 * (travels[robot][first:last] + nominal_travel)
                result.update(
                    maximum_NET_residual=np.max(abs(residual), axis=0).tolist(),
                    maximum_prefix_velocity_error=np.max(abs(prefix), axis=0).tolist(),
                    endpoint_velocity_error=prefix[-1].tolist(),
                    maximum_position_error_m=float(np.max(position)), maximum_heading_error_rad=float(np.max(heading)),
                    maximum_body_error_1ms_m=float(np.max(body)),
                    body_error_between_1ms_upper_m=float(np.max(np.maximum(body[:-1], body[1:]) + remainder)),
                    prefix_time_s=times.tolist(), prefix_velocity_errors=prefix.tolist(),
                    wheel_saturated=np.any(columns(segment[1:], "wheel_saturated_l wheel_saturated_r") != 0, axis=0).tolist(),
                    maximum_abs_wheel_slip_m_s=np.max(abs(columns(segment[1:], "slip_l slip_r")), axis=0).tolist())
                if not (np.all(segment["measured_interval_source_ns"][1:] == source)
                        and np.all(columns(segment[1:], "measured_requested_a measured_requested_alpha") == net)
                        and np.all(columns(segment[:-1], "controller_raw_v controller_raw_w") == raw)
                        and np.all(columns(segment[:-1], "requested_net_a requested_net_alpha") == net)):
                    row_errors.append("1ms_original_command_or_measured_interval_binding_mismatch")
                recorded_start = _native_vector(terminal.get("apply_state"), 5, "reported apply state")
                recorded_end = _native_vector(terminal.get("end_state"), 5, "reported hold end state")
                if np.any(abs(recorded_start - states[0]) > _native_roundoff(recorded_start, states[0])) or np.any(
                        abs(recorded_end - states[-1]) > _native_roundoff(recorded_end, states[-1])):
                    row_errors.append("reported_apply_hold_states_differ_from_direct_physics")
                if terminal.get("physical_fault") or terminal.get("measurement_gap") or np.any(
                        columns(segment[1:], "body_contacts peer_contacts wall_contacts") > 0):
                    row_errors.append("physical_fault_during_calibration_hold")
                contract_errors, _ = audit_actual_hold(terminal, candidate, measured, trace, drives[robot], config)
                row_errors.extend(reason for reason in contract_errors
                                  if reason == "actual_command_source_or_publication_outside_active_session"
                                  and reason not in row_errors)
                result["calibration_excitation_valid"] = not row_errors
                if source in duplicate_history or not history.get(source, {}).get("history_committed"):
                    contract_errors.append("actual_hold_not_committed_by_original_execution_qualification")
                if history.get(source) and not (
                        history[source].get("session_generation") == candidate["session_generation"]
                        and history[source].get("session_barrier_steady_ns") == candidate["session_barrier_steady_ns"]):
                    contract_errors.append("actual_hold_history_session_does_not_match_original_candidate")
                row_errors.extend(reason for reason in contract_errors if reason not in row_errors)
                result["contract_valid"] = not row_errors
            sim_times = [source, local.get("receipt_ns", -1), local.get("publish_ns", -1),
                         applied.get("receipt_ns", -1), begin, end]
            wall_times = [terminal.get("source_steady_ns", -1), local.get("receipt_steady_ns", -1),
                          (command or {}).get("publish_steady_ns", -1), applied.get("command_receipt_steady_ns", -1),
                          applied.get("apply_steady_ns", -1), terminal.get("hold_end_steady_ns", -1)]
            publish_start = (command or {}).get("publish_steady_ns", -1)
            publish_return = local.get("publish_steady_ns", -1)
            result.update(command_publish_start_steady_ns=publish_start,
                          frame_publish_return_steady_ns=publish_return,
                          node_publication_span_s=(publish_return - publish_start) * 1e-9
                          if 0 <= publish_start <= publish_return else None)
            for clock, values in (("simulation", sim_times), ("wall", wall_times)):
                valid = all(isinstance(value, int) and value >= 0 for value in values) and all(
                    left <= right for left, right in zip(values, values[1:]))
                result[f"{clock}_timing_valid"] = valid
                result[f"{clock}_timestamps_ns"] = values
                result[f"{clock}_stage_ages_s"] = [(right - left) * 1e-9 for left, right in zip(values, values[1:])] if valid else None
                if not valid:
                    row_errors.append(f"{clock}_source_receipt_publish_apply_hold_order_invalid")
                    result["contract_valid"] = False
                    result["calibration_excitation_valid"] = False
            modes.append((begin, own.get("effective_mode")))
            holds.append(result)
        selected = [hold for hold in holds if hold["calibration_excitation_valid"]]
        def maximum(key):
            return np.max([hold[key] for hold in selected], axis=0).tolist() if selected else None
        active = trace["command_stamp_ns"][:-1] >= 0
        actual = np.diff(columns(trace, "v omega"), axis=0) / 0.001
        yaw = fleet_states[robot][:, 2]
        lateral = -trace["vx"] * np.sin(yaw) + trace["vy"] * np.cos(yaw)
        wheels = _native_wheel_measurements(directory, robot, trace, manifest)
        rest, stops, brake = _native_rest_and_stops(trace, fleet_states[robot], StoppingParameters(**config["common"]["stopping"]), sorted(modes))
        for group in (rest, stops, brake):
            for item in group:
                item["robot"] = robot
        rest_events.extend(rest); stop_events.extend(stops); native_stops.extend(brake)
        all_holds.extend(holds)
        robots.append({
            "active_intervals": int(np.sum(active)), "net_model_residual_max": maximum("maximum_NET_residual"),
            "integrated_model_velocity_error_20ms_max": maximum("maximum_prefix_velocity_error"),
            "integrated_model_velocity_endpoint_error_20ms_max": np.max([abs(np.asarray(h["endpoint_velocity_error"])) for h in selected], axis=0).tolist() if selected else None,
            "actual_acceleration_max": np.max(abs(actual[active]), axis=0).tolist() if np.any(active) else None,
            "velocity_max": np.max(abs(columns(trace, "v omega")), axis=0).tolist(),
            "lateral_slip_max_m_s": float(np.max(abs(lateral))),
            "lateral_slip_acceleration_max_m_s2": float(np.max(abs(np.diff(lateral)) / 0.001)),
            "execution_source_age_max_s": max(((h["apply_ns"] - h["source_epoch_ns"]) * 1e-9 for h in selected), default=None),
            "raw_input_max": np.max([abs(np.asarray(h["raw_control"])) for h in selected], axis=0).tolist() if selected else None,
            "maximum_body_error_between_1ms_m": maximum("body_error_between_1ms_upper_m"),
            "calibration_excitation_holds": len(selected), "accepted_execution_holds": sum(h["contract_valid"] for h in holds),
            "rejected_execution_holds": sum(not h["contract_valid"] for h in holds), "wheel_end": wheels,
        })
    return {
        "schema_version": 2, "source_directory": str(directory), "controller_implementation": _NATIVE_IMPLEMENTATION,
        "record_files": sorted(record_files),
        "robots": robots,
        "observation_error_max": dict(zip(("position_m", "yaw_rad", "v_m_s", "omega_rad_s"), error_max.tolist(), strict=True)),
        "model_measurement_scope": "Complete directly joined actual20ms native command holds; all refusals retained. Braking and lateral/wheel slip are separate measurements.",
        "model_velocity_error_scope": "Maximum over every1ms prefix of each actual hold, not only the20ms endpoint",
        "stopping_events": stop_events, "hold_events": rest_events, "native_brake_stops": native_stops,
        "native_execution": {"holds": all_holds, "failures": failures, "peer_snapshot_consistent": peer_consistent,
            "calibration_excitation_holds": sum(h["calibration_excitation_valid"] for h in all_holds),
            "accepted_execution_holds": sum(h["contract_valid"] for h in all_holds),
            "rejected_execution_holds": sum(not h["contract_valid"] for h in all_holds),
            "all_execution_contracts_passed": bool(all_holds) and not failures and all(h["contract_valid"] for h in all_holds)},
        "physical_or_task_acceptance": False,
    }


def _native_calibrate_envelope(directories, config):
    measurements = [native_physical_measurements(directory) for directory in directories]
    robots = [robot for measured in measurements for robot in measured["robots"]]
    if not robots or any(robot["calibration_excitation_holds"] == 0 for robot in robots):
        raise ValueError("Native identification requires complete measured excitation holds for every robot")
    manifests = [json.loads((Path(directory) / "manifest.json").read_text()) for directory in directories]
    versions = [(manifest["config"]["common"].get("configuration_version", 0),
                 manifest["config"]["plant"].get("plant_model_version", 0),
                 manifest["config"]["plant"]["motor_time_constant"])
                for manifest in manifests]
    if any(version != versions[0] for version in versions[1:]):
        raise ValueError("Native identification mixes physical/controller versions or motor conditions")
    def physical_contract(source):
        return {
            "configuration_version": source["common"].get("configuration_version", 0),
            "drive": source["common"].get("drive", {}),
            "drive_overrides": source["scenario"].get("drive_overrides"),
            "shape": source["common"]["shape"],
            "stopping": source["common"]["stopping"],
            "world": source["scenario"]["world"],
            "plant": source["plant"],
        }
    if any(physical_contract(manifest["config"]) != physical_contract(config)
           for manifest in manifests):
        raise ValueError("Native identification physical/drive contract differs from the requested configuration")
    stops = [stop for measured in measurements for stop in measured["stopping_events"] + measured["native_brake_stops"]
             if stop.get("capture_s") is not None]
    if not stops or not any(measured["hold_events"] for measured in measurements):
        raise ValueError("Native identification requires measured sustained physical stops and rest")
    def maximum(key):
        return np.max([robot[key] for robot in robots], axis=0)
    def reserve(value, scale):
        return (np.ceil(np.asarray(value) * 1.25 * scale) / scale).tolist()
    observed = {"model_acceleration_error": maximum("net_model_residual_max").tolist(),
        "acceleration": maximum("actual_acceleration_max").tolist(), "velocity": maximum("velocity_max").tolist(),
        "model_velocity_error_20ms": maximum("integrated_model_velocity_error_20ms_max").tolist(),
        "model_velocity_endpoint_error_20ms": maximum("integrated_model_velocity_endpoint_error_20ms_max").tolist(),
        "slip_m_s": float(maximum("lateral_slip_max_m_s")),
        "wheel_slip_m_s": np.max([[wheel["maximum_abs_slip_m_s"] for wheel in robot["wheel_end"]["wheels"]] for robot in robots], axis=0).tolist(),
        "source_to_execution_age_s": float(maximum("execution_source_age_max_s")),
        "body_hold_pose_error_m": float(maximum("maximum_body_error_between_1ms_m")),
        "stop_overrun": np.max([stop["physical_overrun"] for stop in stops], axis=0).tolist()}
    envelope = {"position_m": 0.03, "yaw_rad": math.radians(1.5),
        "rest_quantization": max(config["runtime"].get("source_speed_error", 0), config["runtime"].get("source_yaw_rate_error", 0)),
        "model_acceleration_error": reserve(observed["model_acceleration_error"], 1000),
        "acceleration": reserve(observed["acceleration"], 1000), "velocity": reserve(observed["velocity"], 1000),
        "model_velocity_error_20ms": reserve(observed["model_velocity_error_20ms"], 1_000_000),
        "model_velocity_endpoint_error_20ms": reserve(observed["model_velocity_endpoint_error_20ms"], 1_000_000),
        "slip_m_s": reserve(observed["slip_m_s"], 1_000_000),
        "wheel_slip_m_s": reserve(observed["wheel_slip_m_s"], 1_000_000),
        "source_to_execution_age_s": reserve(observed["source_to_execution_age_s"], 1_000_000),
        "body_hold_pose_error_m": reserve(observed["body_hold_pose_error_m"], 1_000_000),
        "stop_overrun": reserve(observed["stop_overrun"], 1_000_000)}
    radius = Rectangle(**config["common"]["shape"]).radius
    error = envelope["model_velocity_error_20ms"]
    budget = reserve_stopping_budget(config, position_bound=envelope["position_m"], yaw_bound=envelope["yaw_rad"],
        age_bound=envelope["source_to_execution_age_s"], overrun=envelope["stop_overrun"],
        acceleration_bound=envelope["acceleration"], velocity_bound=envelope["velocity"])
    return {"schema_version": 2, "scope": "Native current-version measured operating envelope with25% outward reserve; independent physical confirmation required",
        "identification": measurements, "measured_maxima": observed, "envelope": envelope, "stopping_budget": budget,
        "rho_inputs": {"hold_period_s": _NATIVE_PERIOD_S,
            "velocity_prefix_rho_m": (error[0] + radius * error[1]) * _NATIVE_PERIOD_S,
            "lateral_slip_hold_rho_m": envelope["slip_m_s"] * _NATIVE_PERIOD_S,
            "direct_body_hold_error_rho_m": envelope["body_hold_pose_error_m"],
            "source_age_scope": "Actual source to apply; actual hold and all wall stages reported separately",
            "velocity_error_scope": "Every1ms prefix of actual holds; endpoint error retained separately",
            "rho_rule": "Use a declared body-motion bound covering prefix residual, lateral slip and between-step/tilt error; endpoint cancellation alone cannot define rho"},
        "execution_contracts_passed_in_identification": all(measured["native_execution"]["all_execution_contracts_passed"] for measured in measurements),
        "online_deadline_s": _NATIVE_PERIOD_S, "physical_hold_s": _NATIVE_PERIOD_S,
        "physical_or_task_acceptance": False}


def constraint_error_measurements(
    directory, *, noise_seed=41, stride=1, position=0.03, yaw=math.pi / 120,
    recorded=False, noise_mode=None, native_replay=None,
):
    """Use the native rebuild protocol for cpp; keep the original legacy adapter."""
    if not _native_directory(directory):
        return _legacy_constraint_error_measurements(
            directory, noise_seed=noise_seed, stride=stride, position=position,
            yaw=yaw, recorded=recorded, noise_mode=noise_mode)
    return _native_constraint_error_measurements(
        directory, noise_seed=noise_seed, stride=stride, position=position,
        yaw=yaw, recorded=recorded, noise_mode=noise_mode, native_replay=native_replay)


def _native_original_replay_configuration(manifest):
    """Use the recorded node input before runtime-only manifest enrichment."""
    source = manifest.get("configuration_source", manifest["config"])
    if not isinstance(source, dict):
        raise ValueError("Native original replay configuration source must be an object")
    config = manifest["config"]
    if (source.get("common", {}).get("configuration_version", 0)
            != config["common"].get("configuration_version", 0)
            or source.get("plant", {}).get("motor_time_constant")
            != config["plant"].get("motor_time_constant")):
        raise ValueError("Native original replay configuration differs from the recorded model")
    return deepcopy(source), {
        "scope": "recorded_native_node_input",
        "manifest_enrichment_used_as_native_input": False,
    }


def _native_constraint_error_measurements(
    directory, *, noise_seed, stride, position, yaw, recorded, noise_mode, native_replay,
):
    """Rebuild the recorded family, axis and rows; refusals produce no bound.

    The native operation must rebuild exactly the original used rows without
    solving a new QP or selecting a different family. All output/input bytes
    are saved, including operation failures and dimension/branch refusals.
    """
    import subprocess
    import uuid

    from python_sim.dynamics.diff_drive_2nd_order import State

    from .runtime import BoundedNoise

    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("Native identification stride must be a positive integer")
    if native_replay is None or not Path(native_replay).is_file():
        raise ValueError("Native --row-errors requires an explicit installed native_replay with the constraint_snapshot operation")
    directory, binary = Path(directory), Path(native_replay).resolve()
    manifest = json.loads((directory / "manifest.json").read_text())
    config = manifest["config"]
    replay_config, configuration_identity = _native_original_replay_configuration(manifest)
    measured = native_physical_measurements(directory)
    count = len(config["scenario"]["initial_states"])
    shape, drives = Rectangle(**config["common"]["shape"]), _native_drives(config)
    observations, duplicates = _native_epoch_map(
        _native_json_rows(directory / "telemetry.jsonl"), "shared observation",
        predicate=lambda row: row.get("kind") == "observation")
    if duplicates:
        raise ValueError("Native row measurement has duplicate shared observations")
    controls = [_native_epoch_map(_native_json_rows(directory / f"amr_{robot}_native_control.jsonl"), "native control")[0]
                for robot in range(count)]
    reports = [_native_json_rows(directory / f"amr_{robot}_execution.jsonl") for robot in range(count)]
    events = [_native_json_rows(directory / f"amr_{robot}_native_execution.jsonl") for robot in range(count)]
    traces = [load_physics(directory / f"amr_{robot}_physics.csv") for robot in range(count)]
    states = [_native_states(trace, shape)[0] for trace in traces]
    mode = config["observation"].get("noise_mode", BoundedNoise.INDEXED)
    if not recorded and noise_mode is not None:
        mode = noise_mode
    if mode != BoundedNoise.INDEXED:
        raise ValueError("Native row identification requires explicit source_epoch_v1 noise")
    noise = BoundedNoise(noise_seed, position, yaw, mode=mode)
    cases, epochs = [], []
    refusals = []
    for source in sorted(observations)[::stride]:
        originals = [local.get(source) for local in controls]
        if any(row is None or len(row.get("robots", [])) != count for row in originals):
            refusals.append({"source_epoch_ns": source, "reason": "missing_original_complete_snapshot"})
            continue
        current = originals[0]
        # Each node's full used snapshot must refer to the same epoch and rows.
        snapshot_values = lambda row: {key: row.get(key) for key in
            ("epoch_ns", "sequence", "source_states", "configuration_version", "robots", "pairs", "qualified",
             "effective_modes", "effective_references", "effective_priorities", "history_input_epoch",
             "history_input_entries", "history_pending_epoch", "history_pending_entries")}
        if any(snapshot_values(row) != snapshot_values(current) for row in originals[1:]):
            refusals.append({"source_epoch_ns": source, "reason": "peer_original_snapshot_mismatch"})
            continue
        original_states = np.asarray(observations[source]["states"], dtype=float).reshape(count, 5)
        truth = []
        for robot in range(count):
            index, _ = _native_interval(traces[robot], source, source)
            truth.append(states[robot][index].tolist())
        noisy = original_states.tolist() if recorded else [state.as_array().tolist() for state in noise.apply(
            [State(*state) for state in truth], source_epoch_ns=source, robot_ids=range(count))]
        prior_epoch = source - _NATIVE_PERIOD_NS
        context = {"config": replay_config, "source_epoch_ns": source,
            "original_states": original_states.tolist(), "recorded_snapshot": current,
            "prior_execution_evidence": {
                "controls": [[local[prior_epoch]] if prior_epoch in local else [] for local in controls],
                "reports": [[row for row in stream if row.get("source_epoch_ns") == prior_epoch] for stream in reports],
                "events": [[row for row in stream if row.get("source_epoch_ns") == prior_epoch] for stream in events]},
            "rebuild_only": True}
        for kind, values in (("original", original_states.tolist()), ("truth", truth), ("observed", noisy)):
            cases.append({"id": f"epoch/{source}/{kind}", "operation": "constraint_snapshot",
                          "input": {**context, "evaluation_states": values}})
        epochs.append((source, current))
    bundle = directory / f"native_row_rebuild_{uuid.uuid4().hex}"
    bundle.mkdir()
    input_path, output_path = bundle / "input.json", bundle / "native.json"
    input_path.write_text(json.dumps({"schema_version": 1, "cases": cases}, indent=2, allow_nan=False) + "\n")
    requests = {case["id"]: case["input"] for case in cases}
    command = [str(binary), "--input", str(input_path), "--output", str(output_path)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        completed = subprocess.CompletedProcess(command, 126, "", str(error))
        refusals.append({"reason": "native_rebuild_process_unavailable", "error": str(error)})
    (bundle / "stdout.log").write_text(completed.stdout)
    (bundle / "stderr.log").write_text(completed.stderr)
    try:
        output = json.loads(output_path.read_text()) if output_path.is_file() else {}
        if not isinstance(output, dict):
            raise ValueError("native_rebuild_output_not_object")
    except (ValueError, TypeError) as error:
        output = {}
        refusals.append({"reason": "native_rebuild_malformed_output", "error": str(error)})
    items = output.get("cases", [])
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        refusals.append({"reason": "native_rebuild_malformed_cases"})
        items = []
    actual = {item.get("id"): item for item in items}
    if (completed.returncode != 0 or set(actual) != set(requests) or len(items) != len(cases)):
        refusals.append({"reason": "native_rebuild_process_or_case_mismatch", "returncode": completed.returncode})
    groups, compared, previous, activation_changes = {}, 0, {}, 0
    measured_holds = {(hold["robot_id"], hold["source_epoch_ns"]): hold
                      for hold in measured["native_execution"]["holds"] if hold.get("calibration_excitation_valid")}
    def typed_rows(snapshot):
        result = {}
        robots = snapshot.get("robots", [])
        if len(robots) != count:
            raise ValueError("native_rebuild_missing_robots")
        for robot, own in enumerate(robots):
            for index, row in enumerate(own.get("rows", [])):
                normal = _native_vector(row.get("normal"), 2, "rebuilt row normal")
                offset = row.get("offset")
                if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not math.isfinite(offset):
                    raise ValueError("native_rebuild_nonfinite_offset")
                units = row.get("units")
                unit_normal = {"m/s^2": ["1", "m/rad"], "rad/s^2": ["rad/m", "1"]}
                if (not isinstance(units, dict) or units.get("offset") not in unit_normal
                        or units.get("normal") != unit_normal[units["offset"]]
                        or units.get("control") != ["m/s^2", "rad/s^2"]):
                    raise ValueError("native_rebuild_missing_row_units")
                if not isinstance(row.get("family"), str) or not isinstance(row.get("label"), str):
                    raise ValueError("native_rebuild_missing_original_family_label")
                result[(robot, index, row["family"], row["label"])] = (normal, float(offset), units)
        if not result:
            raise ValueError("native_rebuild_missing_complete_rows")
        return result
    for source, original in epochs:
        rebuilt = []
        try:
            for kind in ("original", "truth", "observed"):
                record = actual.get(f"epoch/{source}/{kind}", {})
                value = record.get("actual", {})
                requested = requests[f"epoch/{source}/{kind}"]
                if not (record.get("operation") == "constraint_snapshot" and record.get("status") == "ok" and value.get("accepted") is True
                        and value.get("rebuild_only") is True and value.get("solve_performed") is False
                        and value.get("context_matched") is True and value.get("source_epoch_ns") == source
                        and type(value.get("configuration_version")) is int
                        and value["configuration_version"] == requested["config"]["common"].get("configuration_version", 0)):
                    raise ValueError(value.get("reason") or record.get("error") or "native_rebuild_not_original_context")
                rebuilt.append(value)
            original_rows, true_rows, observed_rows = [typed_rows(value) for value in rebuilt]
            used = {(robot, index, row["family"], row["label"]): row for robot, own in enumerate(original["robots"])
                    for index, row in enumerate(own.get("rows", []))}
            if set(used) != set(original_rows) or set(true_rows) != set(original_rows) or set(observed_rows) != set(original_rows):
                activation_changes += 1
                raise ValueError("native_rebuild_changed_original_row_family_or_order")
            original_pairs = original.get("pairs", [])
            pair_key = lambda pairs: [(pair.get("pair"), pair.get("selected_branch"), pair.get("axis"), pair.get("history_axis")) for pair in pairs]
            if any(pair_key(value.get("pairs", [])) != pair_key(original_pairs) for value in rebuilt):
                activation_changes += 1
                raise ValueError("native_rebuild_changed_original_pair_branch_or_axis")
            for robot, own in enumerate(original["robots"]):
                for key in ("input_box_lower", "input_box_upper", "effective_mode", "terminal"):
                    if rebuilt[0]["robots"][robot].get(key) != own.get(key):
                        raise ValueError(f"native_original_rebuild_changed_{key}")
            for identity, (a0, b0, units) in original_rows.items():
                recorded_row = used[identity]
                a_used = _native_vector(recorded_row["normal"], 2, "recorded normal")
                b_used = float(recorded_row["offset"])
                if np.any(abs(a0 - a_used) > _native_roundoff(a0, a_used)) or abs(b0 - b_used) > _native_roundoff(b0, b_used):
                    raise ValueError("native_original_rebuild_changed_used_A_or_b")
                a, b, true_units = true_rows[identity]
                ahat, bhat, observed_units = observed_rows[identity]
                if units != true_units or units != observed_units:
                    raise ValueError("native_rebuild_changed_original_units")
                unit_key = json.dumps(units, sort_keys=True)
                group = groups.setdefault(unit_key, {"units": units, "gain_error": np.zeros(2), "drift_error": 0.0,
                    "projected_model_error": 0.0, "temporal_lipschitz": 0.0, "rows": 0})
                group["gain_error"] = np.maximum(group["gain_error"], abs(a - ahat))
                group["drift_error"] = max(group["drift_error"], abs(b - bhat)); group["rows"] += 1
                robot = identity[0]
                hold = measured_holds.get((robot, source))
                if hold is None:
                    raise ValueError("native_row_epoch_lacks_directly_measured_actual_hold")
                raw_residual = np.asarray(hold["maximum_NET_residual"]) / drives[robot].parameters.gains
                group["projected_model_error"] = max(group["projected_model_error"], float(abs(a) @ raw_residual))
                if identity in previous:
                    at, prior_a, prior_b, prior_units = previous[identity]
                    if prior_units != units or source <= at:
                        raise ValueError("native_temporal_row_identity_or_time_changed")
                    amplitude = np.maximum(abs(np.asarray(original["robots"][robot]["input_box_lower"])),
                                           abs(np.asarray(original["robots"][robot]["input_box_upper"])))
                    change = float(abs(a - prior_a) @ amplitude + abs(b - prior_b)) / ((source - at) * 1e-9)
                    group["temporal_lipschitz"] = max(group["temporal_lipschitz"], change)
                previous[identity] = (source, a, b, units)
                compared += 1
        except (ValueError, KeyError, TypeError) as error:
            refusals.append({"source_epoch_ns": source, "reason": str(error)})
    by_units = [{**group, "gain_error": group["gain_error"].tolist()} for group in groups.values()]
    primitive = [group for group in by_units if group["units"]["offset"] == "m/s^2"]
    eligible = not refusals and len(primitive) == 1 and compared > 0
    report = {"schema_version": 2, "source_directory": str(directory), "controller_implementation": _NATIVE_IMPLEMENTATION,
        "noise_seed": config["observation"].get("seed") if recorded else noise_seed,
        "noise_mode": mode, "noise_index_fields": ["seed", "robot_id", "source_epoch_ns"],
        "observation_source": "recorded" if recorded else "source-indexed bounded injection on unquantized native truth",
        "observation_stride": stride, "selected_epochs": len(epochs), "compared_rows": compared,
        "activation_changes": activation_changes, "by_units": by_units, "identified": not refusals and compared > 0,
        "robust_margin_eligible": eligible, "refusals": refusals,
        "gain_error": primitive[0]["gain_error"] if eligible else None,
        "drift_error": primitive[0]["drift_error"] if eligible else None,
        "projected_model_error": primitive[0]["projected_model_error"] if eligible else None,
        "temporal_lipschitz": primitive[0]["temporal_lipschitz"] if eligible else None,
        "position_bound_m": position, "yaw_bound_rad": yaw, "fixed_k2": config["common"]["braking"]["k2"],
        "native_replay": str(binary),
        "configuration_identity": configuration_identity,
        "rebuild_bundle": str(bundle),
        "physical_or_task_acceptance": False}
    (bundle / "measurement.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
