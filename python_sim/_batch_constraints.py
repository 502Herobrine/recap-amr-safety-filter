"""Assemble ordinary hard constraints for every sample of a stopping rollout."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from python_sim import acceleration
from python_sim.core import _batch_geometry as batch
from python_sim.core import _directional_geometry as directional
from python_sim.core._batch_support import box_support
from python_sim.core.decoupled_responsibility import (
    ResponsibilityAllocation,
    ResponsibilityInterval,
    responsibility_interval,
)
from python_sim.core.smooth_sat_cbf import HOCBFEvaluation
from python_sim.core.types import AffineConstraint, InputBox


@dataclass(frozen=True)
class ConstraintBatch:
    normals: np.ndarray
    offsets: np.ndarray
    active: np.ndarray
    robots: np.ndarray
    labels: tuple[str, ...]
    families: tuple[str, ...]
    minimum_wall_h: np.ndarray
    pair_h: dict[tuple[int, int], np.ndarray]
    minimum_wall_psi1: np.ndarray
    minimum_wall_drift: np.ndarray
    pair_evaluations: dict
    allocations: dict
    box_lower: np.ndarray
    box_upper: np.ndarray
    controls: np.ndarray

    def residuals(self, controls):
        values = np.sum(self.normals * controls[:, self.robots], axis=-1) + self.offsets
        return np.where(self.active, values, np.inf)

    def snapshot(self, k):
        """Materialize one already-checked sample for exact backup execution."""
        return self.materialize(k)

    def materialize(self, k):
        """Build the public row objects; ordinary QP rows have not been certified yet."""
        from python_sim.controller import ConstraintSnapshot
        from python_sim.core._constraint_rows import ArrayRows, PackedRows, row_families

        count = self.controls.shape[1]
        selected = np.flatnonzero(self.active[k])
        if (
            not np.isfinite(self.normals[k, selected]).all()
            or not np.isfinite(self.offsets[k, selected]).all()
        ):
            raise ValueError("Constraint normals and offsets must be finite")
        boxes = [InputBox(self.box_lower[k, i], self.box_upper[k, i]) for i in range(count)]
        lazy = acceleration.ENABLED and not self.normals.flags.writeable
        rows, lookup = [], {}
        if lazy:
            robots = self.robots[selected]
            for i in range(count):
                indices = selected[robots == i]
                contiguous = not len(indices) or indices[-1] - indices[0] + 1 == len(indices)
                selector = (
                    (slice(int(indices[0]), int(indices[-1]) + 1) if len(indices) else slice(0, 0))
                    if contiguous
                    else indices
                )
                normals, offsets = self.normals[k, selector], self.offsets[k, selector]
                normals.setflags(write=False)
                offsets.setflags(write=False)
                labels = (
                    self.labels[selector] if contiguous else tuple(self.labels[j] for j in indices)
                )
                families = (
                    self.families[selector]
                    if contiguous
                    else tuple(self.families[j] for j in indices)
                )
                rows.append(ArrayRows(normals, offsets, labels, families))
        else:
            rows = [[] for _ in range(count)]
            for j in selected:
                i = int(self.robots[j])
                row = AffineConstraint(
                    self.normals[k, j], float(self.offsets[k, j]), self.labels[j], self.families[j]
                )
                rows[i].append(row)
                lookup[i, row.label] = row
        pairs, allocations = {}, {}
        for pair, evaluation in self.pair_evaluations.items():
            pairs[pair] = HOCBFEvaluation(*(float(v[k]) for v in evaluation[:5]), evaluation[5][k])
            gamma, lo, hi, ci, cj, mi, mj, fi, fj = (value[k] for value in self.allocations[pair])
            label = f"pair:{pair[0]}:{pair[1]}"
            allocations[pair] = ResponsibilityAllocation(
                float(gamma),
                ResponsibilityInterval(float(lo), float(hi)),
                float(ci),
                float(cj),
                float(mi),
                float(mj),
                bool(fi),
                bool(fj),
                rows[pair[0]].at_label(label) if lazy else lookup[pair[0], label],
                rows[pair[1]].at_label(label) if lazy else lookup[pair[1], label],
            )
        return ConstraintSnapshot(
            boxes,
            rows if lazy or not acceleration.ENABLED else [PackedRows(local) for local in rows],
            pairs,
            allocations,
            self.minimum_wall_h[k],
            self.minimum_wall_psi1[k],
            self.minimum_wall_drift[k],
            np.array(
                [sum(family == "parallel" for family in row_families(local)) for local in rows]
            ),
            self.controls[k],
        )


def stopping_constraints(c, rollout, priorities):
    if acceleration.ENABLED:
        from python_sim._compiled_constraints import constraints, supported

        if supported(c):
            return constraints(
                c,
                rollout.states,
                rollout.box_lower,
                rollout.box_upper,
                np.where(rollout.states[:, :, 3:] >= 0, rollout.box_lower, rollout.box_upper),
                priorities,
            )
    states = rollout.states
    length, count = states.shape[:2]
    rows = [[] for _ in range(count)]
    minimum_h, minimum_psi, minimum_drift = (np.full((length, count), np.inf) for _ in range(3))
    all_active = np.ones(length, dtype=bool)
    kin = [batch.kinematics(states[:, i], drive) for i, drive in enumerate(c.drives)]
    # A stopped peer (including sub-roundoff translation) often has one exact
    # pose throughout the horizon. Geometry only depends on pose; velocity and
    # damping still use every sample below. No tolerance-based cache is used.
    poses = [states[:, i, :3] for i in range(count)]
    for i, q in enumerate(poses):
        if np.all(q == q[0]):
            poses[i] = q[:1]

    obstacles = directional.obstacle_geometries(
        poses, c.shapes, c.obstacles, c.obstacle_geometry, [item[0] for item in kin]
    )

    if c.robustness.k2 != c.braking.k2:
        raise ValueError("Robustness bounds were computed for a different fixed k2")
    margin = (
        np.maximum(abs(rollout.box_lower), abs(rollout.box_upper))
        @ np.asarray(c.robustness.gain_error)
        + c.robustness.drift_error
        + c.robustness.temporal_lipschitz * c.stopping.dt
    )

    def add_wall(i, evaluation, label):
        h, _, _, psi, drift, gains = evaluation
        np.minimum(minimum_h[:, i], h, out=minimum_h[:, i])
        np.minimum(minimum_psi[:, i], psi, out=minimum_psi[:, i])
        np.minimum(minimum_drift[:, i], drift, out=minimum_drift[:, i])
        rows[i].append((gains[:, 0], drift - margin[:, i], all_active, label, "wall"))

    def add_parallel(i, wall, geometry, mask=None):
        if not c.enforce_parallel:
            return
        active, normals, offsets = batch.parallel_rows(
            states[:, i],
            c.drives[i],
            wall,
            geometry,
            c.shapes[i],
            c.geometry,
            c.braking,
            c.parallel,
            kin[i],
        )
        if mask is not None:
            active &= mask
        if not np.any(active):
            return
        for j, suffix in enumerate((":parallel+", ":parallel-")):
            rows[i].append((normals[:, j], offsets[:, j], active, wall.label + suffix, "parallel"))

    for i, shape in enumerate(c.shapes):
        for wall in c.walls:
            geometry = directional.wall_geometry(poses[i], wall, shape, c.geometry, kin[i][0])
            add_wall(i, directional.braking_hocbf(geometry, [kin[i]], c.braking), wall.label)
            add_parallel(i, wall, geometry)
        for obstacle, geometry in zip(c.obstacles, obstacles[i], strict=True):
            add_wall(
                i,
                directional.braking_hocbf(geometry, [kin[i]], c.braking),
                obstacle.label,
            )
        # The map supplies the same finite-face activation used by scalar checks.
        for wall, mask in c.world.parallel_face_masks(states[:, i, :3]):
            if not c.enforce_parallel or not np.any(mask):
                continue  # add_parallel would append no row for an all-inactive face
            geometry = directional.wall_geometry(poses[i], wall, shape, c.geometry, kin[i][0])
            add_parallel(i, wall, geometry, mask)
        # The scalar controller orders all wall rows before all parallel rows.
        rows[i].sort(key=lambda row: row[-1] == "parallel")
    pair_h, pair_evaluations, allocations = {}, {}, {}
    pair_geometries = directional.fleet_pair_geometries(
        poses, c.shapes, c.geometry, [item[0] for item in kin]
    )
    for i in range(count):
        for j in range(i + 1, count):
            geometry = pair_geometries[i, j]
            evaluation = directional.braking_hocbf(geometry, [kin[i], kin[j]], c.braking)
            pair_evaluations[i, j] = evaluation
            gains, drift = evaluation[5], evaluation[4]
            pair_h[i, j] = evaluation[0]
            priority = 0.5 if priorities is None else priorities.get((i, j), 0.5)
            if not math.isfinite(priority) or not 0 <= priority <= 1:
                raise ValueError("Priority weight must lie in [0,1]")
            lo, hi = rollout.box_lower[:, [i, j]], rollout.box_upper[:, [i, j]]
            supports = np.sum(gains * np.where(gains >= 0, hi, lo), axis=-1)
            fallbacks = np.zeros((length, 2), dtype=bool)
            for side, robot in enumerate((i, j)):
                parallel_rows = [row[:3] for row in rows[robot] if row[-1] == "parallel"]
                supports[:, side], fallbacks[:, side] = box_support(
                    gains[:, side], lo[:, side], hi[:, side], parallel_rows
                )
            pair_margin = (
                np.maximum(abs(lo), abs(hi)) @ np.asarray(c.robustness.gain_error)
                + 0.5 * c.robustness.drift_error
                + 0.5 * c.robustness.temporal_lipschitz * c.stopping.dt
            )
            ci, cj = (supports - pair_margin).T
            intervals = [responsibility_interval(float(a), float(b), float(d))
                         for a, b, d in zip(ci, cj, drift, strict=True)]
            lower = np.array([interval.lower for interval in intervals])
            upper = np.array([interval.upper for interval in intervals])
            gamma = (
                np.where(lower <= upper, np.clip(priority, lower, upper), priority)
                if getattr(c, "capability_projection", True)
                else np.full(length, float(priority))
            )
            allocations[i, j] = (
                gamma,
                lower,
                upper,
                ci,
                cj,
                pair_margin[:, 0],
                pair_margin[:, 1],
                fallbacks[:, 0],
                fallbacks[:, 1],
            )
            offsets = np.column_stack((gamma * drift, (1 - gamma) * drift)) - pair_margin
            label = f"pair:{i}:{j}"
            rows[i].append((gains[:, 0], offsets[:, 0], all_active, label, "vehicle"))
            rows[j].append((gains[:, 1], offsets[:, 1], all_active, label, "vehicle"))
    ordered = [row for local in rows for row in local]
    result = ConstraintBatch(
        np.stack([row[0] for row in ordered], axis=1),
        np.stack([row[1] for row in ordered], axis=1),
        np.stack([row[2] for row in ordered], axis=1),
        np.array([i for i, local in enumerate(rows) for _ in local]),
        tuple(row[3] for row in ordered),
        tuple(row[4] for row in ordered),
        minimum_h,
        pair_h,
        minimum_psi,
        minimum_drift,
        pair_evaluations,
        allocations,
        rollout.box_lower,
        rollout.box_upper,
        np.where(rollout.states[:, :, 3:] >= 0, rollout.box_lower, rollout.box_upper),
    )
    for value in vars(result).values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    for values in (*pair_evaluations.values(), *allocations.values()):
        for value in values:
            value.setflags(write=False)
    return result
