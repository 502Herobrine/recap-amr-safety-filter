"""Observe Lemma-1 rows without feeding deleted rows back into Ablation-1.

Both controllers use the same observer. Values on inactive walls are NaN;
counts and minima are restricted to the actual activation domain. Candidate
and applied controls stay separate when an admitted backup is executed.
"""

from __future__ import annotations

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

from .stage_one import make_filter
from .world import CorridorWorld


def wall_diagnostics(controller, states, applied, candidate):
    c = controller
    shape = (len(states), len(c.walls))
    values = {name: np.full(shape, np.nan) for name in ("h", "psi1")}
    values.update(
        {
            name: np.full((*shape, 2), np.nan)
            for name in ("omega_bounds", "state_margin", "applied_residual", "candidate_residual")
        }
    )
    active = np.zeros(shape, dtype=bool)
    for i, (state, drive, body) in enumerate(zip(states, c.drives, c.shapes, strict=True)):
        for j, wall in enumerate(c.walls):
            geo = wall_geometry(state.q, wall, body, c.geometry)
            evaluation = braking_hocbf(geo, [state], [drive], c.braking)
            values["h"][i, j], values["psi1"][i, j] = evaluation.h, evaluation.psi1
            rows = parallel_wall_constraints(
                state, drive, wall, geo, body, c.geometry, c.braking, c.parallel
            )
            if not rows:
                continue
            active[i, j] = True
            tangent = np.array([wall.normal[1], -wall.normal[0]])
            direction = 1 if tangent @ [np.cos(state.theta), np.sin(state.theta)] >= 0 else -1
            bounds = parallel_omega_bounds(
                direction * state.v,
                geo.value,
                parallel_curvature(body, c.geometry.epsilon_s),
                c.braking,
            )
            values["omega_bounds"][i, j] = bounds.lower, bounds.upper
            values["state_margin"][i, j] = bounds.upper - state.omega, state.omega - bounds.lower
            values["applied_residual"][i, j] = [r.residual(applied[i]) for r in rows]
            if candidate is not None:
                values["candidate_residual"][i, j] = [r.residual(candidate[i]) for r in rows]
    return {
        "parallel_active": active,
        **{f"parallel_{name}": value for name, value in values.items()},
    }


def diagnostic_trace(controller, arrays, qp_controls):
    """Evaluate recorded QP and applied inputs on the same observed wall jets."""
    samples = []
    for k, controls in enumerate(arrays["controls"]):
        candidate = qp_controls[k]
        samples.append(
            wall_diagnostics(
                controller,
                [State(*row) for row in arrays["states"][k]],
                controls,
                candidate if np.isfinite(candidate).all() else None,
            )
        )
    if not samples:
        return {}
    return {name: np.array([sample[name] for sample in samples]) for name in samples[0]}


def diagnostic_summary(arrays, tolerance):
    if "parallel_active" not in arrays:
        return {
            "active_wall_samples": 0,
            "candidate_negative_samples": 0,
            "applied_negative_samples": 0,
            "minimum_state_margin_rad_s": None,
            "minimum_candidate_residual": None,
            "minimum_applied_residual": None,
        }

    def minimum(name):
        values = arrays[name]
        return float(values[np.isfinite(values)].min()) if np.isfinite(values).any() else None

    return {
        "active_wall_samples": int(arrays["parallel_active"].sum()),
        "candidate_negative_samples": int(
            np.any(arrays["parallel_candidate_residual"] < -tolerance, axis=-1).sum()
        ),
        "applied_negative_samples": int(
            np.any(arrays["parallel_applied_residual"] < -tolerance, axis=-1).sum()
        ),
        "minimum_state_margin_rad_s": minimum("parallel_state_margin"),
        "minimum_candidate_residual": minimum("parallel_candidate_residual"),
        "minimum_applied_residual": minimum("parallel_applied_residual"),
    }


def attach_diagnostics(result, qp_controls):
    common, scenario = result.configuration["common"], result.configuration["experiments"]["exp1"]
    c = make_filter(common, CorridorWorld(**scenario["world"]))
    if result.summary["control_steps"]:
        result.arrays.update(diagnostic_trace(c, result.arrays, qp_controls))
    result.summary["parallel_diagnostics"] = diagnostic_summary(
        result.arrays, c.solver.parameters.feasibility_tolerance
    )


def audit_diagnostics(result, qp_controls):
    """Rebuild the named controller's executed rows as well as the observer data."""
    s, a, config = result.summary, result.arrays, result.configuration
    c = make_filter(
        config["common"],
        CorridorWorld(**config["experiments"]["exp1"]["world"]),
        enforce_parallel=s["method"] == "full",
    )
    if s["control_steps"]:
        expected = diagnostic_trace(c, a, qp_controls)
        for name, values in expected.items():
            np.testing.assert_array_equal(a[name], values)
        for k, state_rows in enumerate(a["states"][:-1]):
            snapshot = c.constraints(
                [State(*row) for row in state_rows], [MotionMode(m) for m in a["modes"][k]]
            )
            for i, rows in enumerate(snapshot.rows):
                mask = (a["constraint_step"] == k) & (a["constraint_robot"] == i)
                labels = a["constraint_label"][mask].tolist()
                if labels != [r.label for r in rows]:
                    raise ValueError("Executed rows differ from the named ablation controller")
                np.testing.assert_allclose(
                    a["constraint_normal"][mask], [r.normal for r in rows], atol=3e-11, rtol=1e-11
                )
                np.testing.assert_allclose(
                    a["constraint_offset"][mask], [r.offset for r in rows], atol=3e-11, rtol=1e-11
                )
                np.testing.assert_allclose(
                    a["input_box_lower"][k, i], snapshot.boxes[i].lower, atol=3e-12
                )
                np.testing.assert_allclose(
                    a["input_box_upper"][k, i], snapshot.boxes[i].upper, atol=3e-12
                )
    if s["parallel_diagnostics"] != diagnostic_summary(
        a, c.solver.parameters.feasibility_tolerance
    ):
        raise ValueError("Parallel diagnostic summary differs from raw observations")
