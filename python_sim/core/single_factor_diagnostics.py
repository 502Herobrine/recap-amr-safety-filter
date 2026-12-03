"""Optional emission and allocation evidence for the three independent factors.

The recorder observes actual producers and actual domain clips. It does not
select a branch, change a row, grant feasibility or replace a physical audit.
All values are JSON-compatible, including explicitly labelled infinite bounds.
"""

from __future__ import annotations

import math

import numpy as np


def number(value):
    value = float(value)
    if math.isfinite(value):
        return value
    return {"value": None, "status": "positive_infinity" if value > 0 else "negative_infinity" if value < 0 else "nan"}


def affine(row):
    return {
        "label": row.label,
        "family": row.family,
        "normal": np.asarray(row.normal).tolist(),
        "offset": number(row.offset),
        "residual_unit": "rad/s^2" if row.family == "parallel" else "m/s^2" if row.family in ("wall", "vehicle") else "native_row_unit",
    }


def evaluation(row):
    record = {
        name: number(getattr(row, name)) if hasattr(row, name) else
        {"value": None, "status": "not_defined_for_this_row"}
        for name in ("h", "hdot", "lf2", "psi1", "drift")
    }
    record["gains"] = np.asarray(row.gains).tolist()
    record["units"] = {"h": "m", "hdot": "m/s", "lf2": "m/s^2", "psi1": "m/s", "drift": "m/s^2"}
    return record


def _row_residuals(records, controls):
    by_label = {}
    qp_tolerance = records["tightness_protocol"]["qp_feasibility_tolerance"]
    for robot, control in enumerate(controls):
        control = np.asarray(control, dtype=float)
        for row in records["actual_domains"][robot]["rows"]:
            normal, offset = np.asarray(row["normal"]), row["offset"]
            residual = float(normal @ control + offset)
            roundoff = 2e-13 * (1 + abs(offset) + float(np.linalg.norm(normal) * abs(control).max()))
            tolerance = max(qp_tolerance, roundoff)
            by_label[robot, row["label"]] = {
                "robot": robot, "label": row["label"], "residual": number(residual),
                "residual_unit": row["residual_unit"], "tight_tolerance": tolerance,
                "tight_tolerance_unit": row["residual_unit"],
                "tight": abs(residual) <= tolerance,
            }
    return by_label


def record_applied_input(
    records, controls, net_accelerations, control_source, *,
    truth_states=None, observed_states=None,
):
    """Record the final plant input and evaluate rows on that same raw command.

    The caller supplies actual raw/net values from the plant path. Constraint
    rows retain their observation coefficients; physical clearance is audited
    by the task's separate continuous-geometry recorder.
    """
    controls, net_accelerations = np.asarray(controls), np.asarray(net_accelerations)
    count = len(records["actual_domains"])
    if controls.shape != (count, 2) or net_accelerations.shape != (count, 2):
        raise ValueError("factor applied-input evidence must cover every robot and both channels")
    if not np.isfinite(controls).all() or not np.isfinite(net_accelerations).all():
        raise ValueError("factor applied-input evidence must be finite")
    residuals = _row_residuals(records, controls)
    box_checks = []
    tolerance = records["tightness_protocol"]["qp_feasibility_tolerance"]
    for robot, control in enumerate(controls):
        box = records["actual_domains"][robot]["box"]
        lower, upper = np.asarray(box["lower"]), np.asarray(box["upper"])
        box_checks.append(
            {"robot": robot, "lower_residuals": (control - lower).tolist(),
             "upper_residuals": (upper - control).tolist(),
             "coordinate_units": ["raw_linear_command", "raw_angular_command"],
             "within_box": bool(np.all(control >= lower - tolerance) and np.all(control <= upper + tolerance)),
             "tolerance": tolerance}
        )
    records["actual_execution"] = {
        "raw_controls": controls.tolist(),
        "net_accelerations": net_accelerations.tolist(),
        "net_units": ["m/s^2", "rad/s^2"],
        "control_source": control_source,
        "truth_states": None if truth_states is None else np.asarray(truth_states).tolist(),
        "observed_states": None if observed_states is None else np.asarray(observed_states).tolist(),
        "row_residuals": list(residuals.values()),
        "raw_box_checks": box_checks,
    }
    for candidate in records["braking_candidates"]:
        candidate["actual_tight_rows"] = [
            residuals[reference["robot"], reference["row"]["label"]]
            for reference in candidate["adopted_rows"]
            if residuals.get((reference["robot"], reference["row"]["label"]), {}).get("tight", False)
        ]
    for wall in records["wall_groups"]:
        wall["actual_tight_rows"] = [
            residuals[wall["robot"], row["label"]]
            for row in wall["braking_rows"]
            if residuals.get((wall["robot"], row["label"]), {}).get("tight", False)
        ]
    records["counts"]["nonrotating_actual_tight_rows"] = sum(
        len(row["actual_tight_rows"]) for row in records["braking_candidates"] if row["nonrotating"]
    )
    records["counts"]["wall_actual_tight_braking_rows"] = sum(len(row["actual_tight_rows"]) for row in records["wall_groups"])


class FactorDiagnostics:
    def __init__(self, controller, epoch):
        self.records = {
            "schema": "single_factor_diagnostics_v1",
            "evaluation_state_stream": "controller_observation",
            "tightness_protocol": {
                "qp_feasibility_tolerance": float(controller.solver.parameters.feasibility_tolerance),
                "rule": "abs(A u+b) <= max(qp_tolerance, 2e-13*(1+abs(b)+norm(A)*max(abs(u))))",
                "row_units": {"wall": "m/s^2", "vehicle": "m/s^2", "parallel": "rad/s^2"},
            },
            "observation_epoch": epoch,
            "flags": {
                name: bool(getattr(controller, name))
                for name in (
                    "nonrotating_braking_candidates",
                    "four_vertex_wall_braking",
                    "static_capability_domain",
                )
            },
            "braking_candidates": [],
            "wall_groups": [],
            "allocation_groups": [],
            "selections": [],
            "disabled_producers": [],
            "execution": None,
            "actual_execution": None,
        }

    def skipped(self, key, stage):
        self.records["disabled_producers"].append(
            {"entity": key, "factor": "nonrotating_braking_candidates", "stage": stage}
        )

    def generated(self, key, label, rows, state_admitted, *, source="ordinary"):
        record = {
            "id": len(self.records["braking_candidates"]),
            "entity": key,
            "label": label,
            "source": source,
            "nonrotating": label not in ("sat", "sat_recovery", "outside_radius"),
            "generated_rows": len(rows),
            "state_admitted": bool(state_admitted),
            "domain_attempts": [],
            "adopted": False,
            "adopted_rows": [],
            "tight_rows": [],
            "evaluations": [evaluation(row) for row in rows],
        }
        self.records["braking_candidates"].append(record)
        return record["id"]

    def _candidate(self, key, label):
        return next(
            (
                row for row in reversed(self.records["braking_candidates"])
                if row["entity"] == key and row["label"] == label
            ),
            None,
        )

    def domain(self, key, label, admitted, *, stage="complete_candidate"):
        record = self._candidate(key, label)
        if record is not None:
            record["domain_attempts"].append({"stage": stage, "admitted": bool(admitted)})

    def selected(self, key, label, rows_by_robot):
        references = [
            {"robot": int(robot), "row": affine(row)}
            for robot, rows in rows_by_robot.items()
            for row in rows
        ]
        record = self._candidate(key, label)
        if record is not None:
            record["adopted"] = True
            record["adopted_rows"] = references
        self.records["selections"].append(
            {"entity": key, "label": label, "candidate_id": None if record is None else record["id"], "rows": references}
        )

    def wall_group(self, robot, wall, rows, braking_evaluations, four_vertex, admitted):
        count = len(braking_evaluations)
        if count != (4 if four_vertex else 1) or len(rows) < count:
            raise ValueError("wall diagnostic emission count does not match the actual braking group")
        self.records["wall_groups"].append(
            {
                "robot": int(robot),
                "entity": wall.label,
                "braking_kind": "four_vertex" if four_vertex else "smooth_support",
                "generated_braking_rows": count,
                "state_admitted": all(row.h >= 0 and row.psi1 >= 0 for row in braking_evaluations),
                "domain_admitted": bool(admitted),
                "adopted": True,
                "braking_rows": [affine(row) for row in rows[:count]],
                "remainder_rows": [affine(row) for row in rows[count:]],
                "evaluations": [evaluation(row) for row in braking_evaluations],
                "tight_rows": [],
            }
        )

    def allocation_group(self, label, boxes, actual, capability):
        record = {
            "id": len(self.records["allocation_groups"]),
            "label": label,
            "boxes": [{"lower": box.lower.tolist(), "upper": box.upper.tolist()} for box in boxes],
            "actual_prefix": [[affine(row) for row in rows] for rows in actual],
            "capability_prefix": [[affine(row) for row in rows] for rows in capability],
            "steps": [],
        }
        self.records["allocation_groups"].append(record)
        return record["id"]

    def allocation_step(
        self, group_id, index, allocation, row_evaluation, actual_before,
        capability_before, actual_after, capability_after, accepted,
    ):
        gains = row_evaluation.gains
        actual_capacity = [
            None if not len(polygon) else number(float(np.max(polygon @ gain)) - margin)
            for polygon, gain, margin in zip(
                actual_before, gains, (allocation.margin_i, allocation.margin_j), strict=True
            )
        ]
        record = {
            "row_index": int(index),
            "evaluation": evaluation(row_evaluation),
            "capacity": [number(allocation.capacity_i), number(allocation.capacity_j)],
            "actual_capacity": actual_capacity,
            "margin": [number(allocation.margin_i), number(allocation.margin_j)],
            "interval": [number(allocation.interval.lower), number(allocation.interval.upper)],
            "interval_feasible": bool(allocation.interval.feasible),
            "support_box_fallback": [bool(allocation.parallel_box_fallback_i), bool(allocation.parallel_box_fallback_j)],
            "shares": [number(allocation.gamma_i), number(allocation.gamma_j)],
            "actual_polygons_before": [np.asarray(polygon).reshape(-1, 2).tolist() for polygon in actual_before],
            "capability_polygons_before": [np.asarray(polygon).reshape(-1, 2).tolist() for polygon in capability_before],
            "actual_polygons_after": [np.asarray(polygon).reshape(-1, 2).tolist() for polygon in actual_after],
            "capability_polygons_after": [np.asarray(polygon).reshape(-1, 2).tolist() for polygon in capability_after],
            "actual_admitted": bool(accepted),
            "emitted_rows": [affine(allocation.row_i), affine(allocation.row_j)],
        }
        self.records["allocation_groups"][group_id]["steps"].append(record)

    def complete_snapshot(self, snapshot):
        self.records["actual_domains"] = [
            {"robot": robot, "box": {"lower": box.lower.tolist(), "upper": box.upper.tolist()}, "rows": [affine(row) for row in rows]}
            for robot, (box, rows) in enumerate(zip(snapshot.boxes, snapshot.rows, strict=True))
        ]
        self.records["common_feasible"] = (
            None if snapshot.common_feasible is None else snapshot.common_feasible.tolist()
        )
        self.records["static_support_nonempty"] = (
            None if snapshot.static_support_nonempty is None else snapshot.static_support_nonempty.tolist()
        )
        self._counts()

    def _counts(self):
        candidates = [row for row in self.records["braking_candidates"] if row["nonrotating"]]
        self.records["counts"] = {
            "nonrotating_generated_candidates": len(candidates),
            "nonrotating_generated_rows": sum(row["generated_rows"] for row in candidates),
            "nonrotating_state_admitted_candidates": sum(row["state_admitted"] for row in candidates),
            "nonrotating_domain_admitted_candidates": sum(any(attempt["admitted"] for attempt in row["domain_attempts"]) for row in candidates),
            "nonrotating_adopted_candidates": sum(row["adopted"] for row in candidates),
            "nonrotating_adopted_local_rows": sum(len(row["adopted_rows"]) for row in candidates),
            "nonrotating_tight_rows": sum(len(row["tight_rows"]) for row in candidates),
            "wall_generated_braking_rows": sum(row["generated_braking_rows"] for row in self.records["wall_groups"]),
            "wall_state_admitted_braking_rows": sum(
                sum(evaluation_row["h"] >= 0 and evaluation_row["psi1"] >= 0 for evaluation_row in row["evaluations"])
                for row in self.records["wall_groups"]
            ),
            "wall_domain_admitted_groups": sum(row["domain_admitted"] for row in self.records["wall_groups"]),
            "wall_adopted_braking_rows": sum(row["generated_braking_rows"] for row in self.records["wall_groups"] if row["adopted"]),
            "wall_tight_braking_rows": sum(len(row["tight_rows"]) for row in self.records["wall_groups"]),
            "separate_capability_domain_groups": sum(row["actual_prefix"] != row["capability_prefix"] for row in self.records["allocation_groups"]),
        }
        self.records["count_units"] = {
            "nonrotating_generated_rows": "joint_braking_evaluations",
            "nonrotating_adopted_local_rows": "local_affine_rows",
            "nonrotating_tight_rows": "local_affine_rows",
            "wall_generated_braking_rows": "local_affine_rows",
        }

    def executed(self, solutions):
        execution = []
        by_label = _row_residuals(self.records, [solution.control for solution in solutions])
        for robot, solution in enumerate(solutions):
            control = np.asarray(solution.control)
            execution.append(
                {"robot": robot, "control": control.tolist(), "scope": "qp_candidate", "tier": int(solution.tier), "maximum_slack": number(solution.maximum_slack)}
            )
        for candidate in self.records["braking_candidates"]:
            candidate["tight_rows"] = [
                by_label[reference["robot"], reference["row"]["label"]]
                for reference in candidate["adopted_rows"]
                if by_label.get((reference["robot"], reference["row"]["label"]), {}).get("tight", False)
            ]
        for wall in self.records["wall_groups"]:
            wall["tight_rows"] = [
                by_label[wall["robot"], row["label"]]
                for row in wall["braking_rows"]
                if by_label.get((wall["robot"], row["label"]), {}).get("tight", False)
            ]
        self.records["execution"] = execution
        self._counts()
