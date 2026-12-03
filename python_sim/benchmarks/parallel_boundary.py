"""Fixed 27-case wall-boundary probe and a moving-boundary counterexample.

These two-second constant-demand probes measure local controller
responses, not task completion or population safety. Every fixed case is
retained, including initial admission failures. No outcome-based resampling.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np

from python_sim.core.smooth_sat_cbf import (
    braking_hocbf,
    parallel_curvature,
    parallel_omega_bounds,
    parallel_wall_constraints,
    wall_geometry,
)
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from python_sim.backup import BackupSupervisor, GuardUnavailable

from ._parallel_diagnostics import attach_diagnostics, audit_diagnostics
from .records import write_json
from .exp1_comparison import ABLATION_METHODS
from .stage_one import ROOT, ExperimentResult, _json_default, load_config, make_filter
from .world import CorridorWorld, rectangle_distance, swept_clearance_bounds

DEFAULT_PROTOCOL = ROOT / "configs/parallel_boundary.json"


def controller(configuration, method):
    if method not in ABLATION_METHODS:
        raise ValueError("Boundary probes require Full or Ablation-1")
    return make_filter(
        configuration["common"],
        CorridorWorld(**configuration["experiments"]["exp1"]["world"]),
        enforce_parallel=method == "full",
    )


def boundary_state(c, *, h, theta, speed, fraction):
    wall = next(w for w in c.walls if w.label == "top")
    origin = State(-2, 0, theta, speed)
    y = wall_geometry(origin.q, wall, c.shapes[0], c.geometry).value - h
    bounds = parallel_omega_bounds(
        speed, h, parallel_curvature(c.shapes[0], c.geometry.epsilon_s), c.braking
    )
    return State(-2, y, theta, speed, fraction * bounds.upper)


def fixed_cases(configuration, protocol):
    c = controller(configuration, "full")
    if c.obstacles:
        raise ValueError("The fixed boundary grid requires a corridor without pockets")
    scalars = [protocol["speed_m_s"], protocol["horizon_s"]]
    vectors = [protocol[name] for name in ("wall_h_m", "heading_rad", "omega_upper_fraction")]
    if not all(np.isfinite(v).all() and len(v) for v in vectors):
        raise ValueError("Boundary grids must be nonempty and finite")
    if not np.isfinite(scalars).all() or not 0 < scalars[0] < c.stopping.v_max or scalars[1] <= 0:
        raise ValueError("Invalid boundary speed or horizon")
    demand = np.asarray(protocol["demand_net_acceleration"])
    if demand.shape != (2,) or not np.isfinite(demand).all():
        raise ValueError("The common demand needs two finite components")
    if min(protocol["wall_h_m"]) <= 0 or min(protocol["omega_upper_fraction"]) < 0:
        raise ValueError("Boundary h must be positive and omega fractions nonnegative")
    if max(abs(np.asarray(protocol["heading_rad"]))) > c.parallel.angle_activation:
        raise ValueError("Boundary headings must lie in the configured activation neighborhood")
    steps = protocol["horizon_s"] / c.stopping.dt
    if abs(steps - round(steps)) > 1e-10:
        raise ValueError("Probe horizon must end on the sample grid")
    return [
        {
            "case_id": f"boundary_{i:03d}",
            "h_m": h,
            "heading_rad": theta,
            "omega_upper_fraction": fraction,
            "initial_states": [
                boundary_state(c, h=h, theta=theta, speed=protocol["speed_m_s"], fraction=fraction)
                .as_array()
                .tolist(),
                [2.0, 0.0, math.pi, 0.0, 0.0],
            ],
        }
        for i, (h, theta, fraction) in enumerate(itertools.product(*vectors))
    ]


def moving_boundary_counterexample(configuration, protocol):
    """At theta=0, H=0: the main wall HOCBF is feasible but Hdot<0."""
    c = controller(configuration, "full")
    spec = protocol["counterexample"]
    state = boundary_state(c, h=spec["wall_h_m"], theta=0, speed=spec["speed_m_s"], fraction=1)
    wall, drive, shape = next(w for w in c.walls if w.label == "top"), c.drives[0], c.shapes[0]
    geo = wall_geometry(state.q, wall, shape, c.geometry)
    bounds = parallel_omega_bounds(
        state.v, geo.value, parallel_curvature(shape, c.geometry.epsilon_s), c.braking
    )
    demand = np.asarray(spec["demand_net_acceleration"])
    u = drive.raw_control(state.nu, demand)
    pair_states = [state, State(2, 0, math.pi)]
    modes = [MotionMode.CRUISE, MotionMode.YIELD_HOLD]
    ablated = controller(configuration, "ablation1").constraints(pair_states, modes)
    main = braking_hocbf(geo, [state], [drive], c.braking)
    rows = parallel_wall_constraints(
        state, drive, wall, geo, shape, c.geometry, c.braking, c.parallel
    )
    finite_differences = []
    for dt in spec["finite_difference_steps_s"]:
        successor = State(*drive.held_trajectory(state, demand, [dt])[0])
        next_h = wall_geometry(successor.q, wall, shape, c.geometry).value
        next_b = parallel_omega_bounds(
            successor.v, next_h, parallel_curvature(shape, c.geometry.epsilon_s), c.braking
        )
        margin = next_b.upper - successor.omega
        finite_differences.append(
            {
                "dt_s": dt,
                "successor_upper_margin_rad_s": margin,
                "margin_derivative_rad_s2": (margin - (bounds.upper - state.omega)) / dt,
            }
        )
    full_solution = c.filter(pair_states, modes, [u, np.zeros(2)]).solutions[0]
    tolerance = c.solver.parameters.feasibility_tolerance
    retained = min(r.residual(u) for r in ablated.rows[0])
    assert ablated.boxes[0].contains(u, tolerance) and retained >= -tolerance
    assert abs(main.residual([u])) < 1e-10 and np.max(abs(main.gains)) < 1e-12
    assert rows[0].residual(u) < -1e-4 and all(
        r["successor_upper_margin_rad_s"] < 0 for r in finite_differences
    )
    assert (
        full_solution.tier == 1
        and min(r.residual(full_solution.control) for r in rows) >= -tolerance
    )
    return {
        "state": state.as_array(),
        "wall_h_m": geo.value,
        "upper_omega_rad_s": bounds.upper,
        "upper_v_derivative": bounds.upper_v,
        "nominal_net_acceleration": demand,
        "nominal_raw_control": u,
        "main_hocbf_gain": main.gains,
        "main_hocbf_residual": main.residual([u]),
        "minimum_retained_row_residual": retained,
        "upper_margin_rad_s": bounds.upper - state.omega,
        "full_coupled_residual": rows[0].residual(u),
        "analytic_margin_derivative_rad_s2": bounds.upper_v * demand[0],
        "finite_differences": finite_differences,
        "full_filtered_net_acceleration": drive.net_acceleration(state, full_solution.control),
        "full_filtered_coupled_residual": rows[0].residual(full_solution.control),
        "scope": "instantaneous non-invariance of the moving omega interval; not a physical collision proof",
    }


def run_case(configuration, protocol, case, method):
    configuration = deepcopy(configuration)
    scenario = configuration["experiments"]["exp1"]
    scenario.update(
        initial_states=case["initial_states"],
        max_time=protocol["horizon_s"],
        require_initial_backup=True,
    )
    configuration["comparison_method"] = {"name": method, "enforce_parallel": method == "full"}
    configuration["boundary_probe"] = {"case": case, "protocol": protocol}
    c = controller(configuration, method)
    backup = BackupSupervisor(c, substeps=configuration["common"]["safety_substeps"])
    states = [State(*row) for row in case["initial_states"]]
    s = {
        "method": method,
        "case_id": case["case_id"],
        "termination": "probe_horizon",
        "schema_version": 2,
    }
    try:
        admission = backup.arm(states)
    except GuardUnavailable as error:
        if error.reason != "initial_backup_rejected" or error.admission is None:
            raise
        admission = error.admission
        s["termination"] = "initial_inadmissible"
    s["admission"] = admission.summary()
    arrays = {f"initial_backup_{name}": value for name, value in admission.arrays.items()}
    history, steps_log = [[state.as_array() for state in states]], []
    row_log = {
        key: []
        for key in (
            "constraint_step",
            "constraint_robot",
            "constraint_label",
            "constraint_normal",
            "constraint_offset",
            "constraint_residual",
            "constraint_slack",
        )
    }
    for k in range(round(protocol["horizon_s"] / c.stopping.dt) if admission.accepted else 0):
        desired = [
            c.drives[0].raw_control(states[0].nu, protocol["demand_net_acceleration"]),
            c.drives[1].raw_control(states[1].nu, [0, 0]),
        ]
        modes = [MotionMode.CRUISE, MotionMode.YIELD_HOLD]
        filtered = c.filter(states, modes, desired)
        controls = np.array([solution.control for solution in filtered.solutions])
        steps = [
            d.step(state, u, c.stopping.dt, configuration["common"]["safety_substeps"])
            for d, state, u in zip(c.drives, states, controls, strict=True)
        ]
        pairs, walls = swept_clearance_bounds(steps, c.world, c.shapes)
        dense = np.array([step.states for step in steps])
        steps_log.append(
            {
                "controls": controls,
                "modes": [m.value for m in modes],
                "tiers": [solution.tier for solution in filtered.solutions],
                "max_slack": [solution.maximum_slack for solution in filtered.solutions],
                "input_box_lower": [b.lower for b in filtered.boxes],
                "input_box_upper": [b.upper for b in filtered.boxes],
                "pair_clearance_lower_bound": min(pairs.values()),
                "wall_clearance_lower_bound": walls,
                "pair_clearance": float(
                    np.min(rectangle_distance(dense[0, :, :3], dense[1, :, :3], *c.shapes))
                ),
                "wall_clearance": [
                    float(np.min(c.world.wall_clearances(dense[i, :, :3], shape)))
                    for i, shape in enumerate(c.shapes)
                ],
            }
        )
        for i, rows in enumerate(filtered.rows):
            for row, slack in zip(rows, filtered.solutions[i].safety_slack, strict=True):
                for key, value in (
                    ("constraint_step", k),
                    ("constraint_robot", i),
                    ("constraint_label", row.label),
                    ("constraint_normal", row.normal),
                    ("constraint_offset", row.offset),
                    ("constraint_residual", row.residual(controls[i])),
                    ("constraint_slack", slack),
                ):
                    row_log[key].append(value)
        states = [step.state for step in steps]
        history.append([state.as_array() for state in states])
    n = len(steps_log)
    arrays.update(
        {key: np.array([step[key] for step in steps_log]) for key in steps_log[0]}
        if n
        else {"controls": np.empty((0, 2, 2))}
    )
    arrays.update({key: np.array(values) for key, values in row_log.items()})
    arrays.update(states=np.array(history), times=np.arange(n + 1) * c.stopping.dt)
    s.update(
        control_steps=n,
        simulated_time_s=n * c.stopping.dt,
        tier2_solves=int(np.count_nonzero(arrays["tiers"] == 2)) if n else 0,
        maximum_safety_slack=float(np.max(arrays["max_slack"])) if n else 0.0,
        continuous_geometric_clearance_verified=bool(
            np.all(arrays["wall_clearance_lower_bound"] >= c.geometry.wall_clearance)
            and np.all(arrays["pair_clearance_lower_bound"] >= c.geometry.pair_clearance)
        )
        if n
        else None,
        minimum_wall_distance_m=float(arrays["wall_clearance"].min()) if n else None,
        wall_clearance_lower_bound_m=float(arrays["wall_clearance_lower_bound"].min())
        if n
        else None,
        pair_clearance_lower_bound_m=float(arrays["pair_clearance_lower_bound"].min())
        if n
        else None,
    )
    result = ExperimentResult(s, arrays, configuration)
    attach_diagnostics(result, arrays["controls"])
    return result


def audit_trial(result):
    s, a, config = result.summary, result.arrays, result.configuration
    c, n = controller(config, s["method"]), s["control_steps"]
    assert s["schema_version"] == 2
    case, protocol = config["boundary_probe"]["case"], config["boundary_probe"]["protocol"]
    np.testing.assert_array_equal(a["states"][0], case["initial_states"])
    assert config["comparison_method"] == {
        "name": s["method"],
        "enforce_parallel": s["method"] == "full",
    }
    if not s["admission"]["accepted"]:
        assert (
            n == 0
            and s["termination"] == "initial_inadmissible"
            and s["admission"]["rejection_reasons"]
        )
        assert "initial_backup_controls" in a
        return
    assert n == round(protocol["horizon_s"] / c.stopping.dt) and s["termination"] == "probe_horizon"
    np.testing.assert_array_equal(a["times"], np.arange(n + 1) * c.stopping.dt)
    assert s["simulated_time_s"] == a["times"][-1]
    for k, controls in enumerate(a["controls"]):
        states = [State(*row) for row in a["states"][k]]
        desired = [
            c.drives[0].raw_control(states[0].nu, protocol["demand_net_acceleration"]),
            c.drives[1].raw_control(states[1].nu, [0, 0]),
        ]
        filtered = c.filter(states, [MotionMode.CRUISE, MotionMode.YIELD_HOLD], desired)
        np.testing.assert_array_equal(
            controls, [solution.control for solution in filtered.solutions]
        )
        np.testing.assert_array_equal(
            a["tiers"][k], [solution.tier for solution in filtered.solutions]
        )
        np.testing.assert_array_equal(
            a["max_slack"][k], [solution.maximum_slack for solution in filtered.solutions]
        )
        steps = [
            d.step(State(*state), u, c.stopping.dt, config["common"]["safety_substeps"])
            for d, state, u in zip(c.drives, a["states"][k], controls, strict=True)
        ]
        np.testing.assert_array_equal([step.state.as_array() for step in steps], a["states"][k + 1])
        pairs, walls = swept_clearance_bounds(steps, c.world, c.shapes)
        np.testing.assert_array_equal(a["wall_clearance_lower_bound"][k], walls)
        assert a["pair_clearance_lower_bound"][k] == min(pairs.values())
        dense = np.array([step.states for step in steps])
        distances = [
            float(np.min(c.world.wall_clearances(dense[i, :, :3], shape)))
            for i, shape in enumerate(c.shapes)
        ]
        np.testing.assert_array_equal(a["wall_clearance"][k], distances)
        assert a["pair_clearance"][k] == float(
            np.min(rectangle_distance(dense[0, :, :3], dense[1, :, :3], *c.shapes))
        )
        tolerance = c.solver.parameters.feasibility_tolerance
        assert np.all(controls >= a["input_box_lower"][k] - tolerance)
        assert np.all(controls <= a["input_box_upper"][k] + tolerance)
        for drive, step in zip(c.drives, steps, strict=True):
            assert np.all(step.actuator_inputs >= drive.parameters.actuator_box.lower - tolerance)
            assert np.all(step.actuator_inputs <= drive.parameters.actuator_box.upper + tolerance)
    residual = (
        np.einsum(
            "ni,ni->n",
            a["constraint_normal"],
            a["controls"][a["constraint_step"], a["constraint_robot"]],
        )
        + a["constraint_offset"]
    )
    np.testing.assert_array_equal(a["constraint_residual"], residual)
    row_tiers = a["tiers"][a["constraint_step"], a["constraint_robot"]]
    expected_slack = np.where(row_tiers == 2, np.maximum(0, -residual), 0)
    np.testing.assert_allclose(
        a["constraint_slack"],
        expected_slack,
        atol=c.solver.parameters.feasibility_tolerance,
        rtol=0,
    )
    assert np.all(a["constraint_slack"] >= 0)
    assert np.min(residual + a["constraint_slack"]) >= -c.solver.parameters.feasibility_tolerance
    assert s["tier2_solves"] == int(np.count_nonzero(a["tiers"] == 2))
    assert s["maximum_safety_slack"] == float(np.max(a["max_slack"]))
    assert s["continuous_geometric_clearance_verified"] == bool(
        np.all(a["wall_clearance_lower_bound"] >= c.geometry.wall_clearance)
        and np.all(a["pair_clearance_lower_bound"] >= c.geometry.pair_clearance)
    )
    for key, source in (
        ("wall_clearance_lower_bound_m", "wall_clearance_lower_bound"),
        ("pair_clearance_lower_bound_m", "pair_clearance_lower_bound"),
        ("minimum_wall_distance_m", "wall_clearance"),
    ):
        assert s[key] == float(a[source].min())
    audit_diagnostics(result, a["controls"])


def audit_boundary(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    cases = fixed_cases(manifest["configuration"], manifest["protocol"])
    assert cases == manifest["cases"]
    witness = moving_boundary_counterexample(manifest["configuration"], manifest["protocol"])
    assert json.loads(json.dumps(witness, default=_json_default)) == json.loads(
        (output / "counterexample.json").read_text(encoding="utf-8")
    )
    records = []
    for case in cases:
        for method in ABLATION_METHODS:
            result = ExperimentResult.load(output / case["case_id"] / method)
            assert (
                result.summary["method"] == method and result.summary["case_id"] == case["case_id"]
            )
            assert result.configuration["boundary_probe"] == {
                "case": case,
                "protocol": manifest["protocol"],
            }
            expected = deepcopy(manifest["configuration"])
            expected["experiments"]["exp1"].update(
                initial_states=case["initial_states"],
                max_time=manifest["protocol"]["horizon_s"],
                require_initial_backup=True,
            )
            expected["comparison_method"] = {"name": method, "enforce_parallel": method == "full"}
            expected["boundary_probe"] = {"case": case, "protocol": manifest["protocol"]}
            assert result.configuration == expected
            audit_trial(result)
            records.append(result.summary)
    assert records == json.loads((output / "records.json").read_text(encoding="utf-8"))
    print(
        f"PASS: {len(cases)} fixed boundary pairs, {sum(r['control_steps'] for r in records)} intervals",
        flush=True,
    )
    return records


def run_boundary(output, *, configuration=None, protocol=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Boundary output must be new or empty")
    configuration = load_config() if configuration is None else deepcopy(configuration)
    protocol = (
        json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
        if protocol is None
        else deepcopy(protocol)
    )
    cases = fixed_cases(configuration, protocol)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "running",
        "configuration": configuration,
        "protocol": protocol,
        "cases": cases,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "scope": "fixed local constant-demand probes; not goal-reaching trials",
        "schema_version": 2,
        "control_contract": "initial stopping-backup admission followed by each method's ordinary QP",
    }
    write_json(output / "manifest.json", manifest)
    write_json(
        output / "counterexample.json", moving_boundary_counterexample(configuration, protocol)
    )
    records_by_case = {}
    for i, case in enumerate(cases):
        for method in ABLATION_METHODS if i % 2 == 0 else ABLATION_METHODS[::-1]:
            result = run_case(configuration, protocol, case, method)
            result.save(output / case["case_id"] / method)
            records_by_case[case["case_id"], method] = result.summary
            print(
                f"{case['case_id']}/{method}: {result.summary['termination']}, Tier2={result.summary['tier2_solves']}",
                flush=True,
            )
    records = [
        records_by_case[case["case_id"], method] for case in cases for method in ABLATION_METHODS
    ]
    write_json(output / "records.json", records)
    manifest.update(
        status="complete",
    )
    write_json(output / "manifest.json", manifest)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/ablation1_boundary")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.audit_only:
        audit_boundary(args.output)
    else:
        run_boundary(args.output, protocol=json.loads(args.protocol.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
