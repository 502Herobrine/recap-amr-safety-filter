"""Reuse static selection numerics while recomputing every observation budget."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .smooth_sat_cbf import alpha_brk

_BOUND_NAMES = (
    "position_transport_bound_m",
    "held_center_motion_bound_m",
    "speed_bound_mps",
    "omega_bound_radps",
    "corner_speed_bound_mps",
    "braking_gap_bound_m",
)
_GUARD_FACTOR = 64 * np.finfo(float).eps


class _InactiveStaticView:
    """An initialization-owned record used only by the current fresh check."""

    __slots__ = (
        "owner",
        "robot",
        "position",
        "label",
        "obstacle_pose",
        "obstacle_dimensions",
        "obstacle_radius_m",
        "center_distance_m",
        "axis",
        "gap_lower_m",
        "minimum_cycle_lower_bound_m",
        "minimum_psi_lower_bound_mps",
        "roundoff_guard_m",
    )

    def __init__(self, owner, robot, position):
        self.owner, self.robot, self.position = owner, robot, position
        self.label = owner.labels[position]
        self.obstacle_pose = owner.poses[position]
        self.obstacle_dimensions = owner.dimensions[position]
        self.obstacle_radius_m = float(owner.obstacle_radii[position])
        self.axis = owner.axes[robot, position]
        self.center_distance_m = self.gap_lower_m = self.minimum_cycle_lower_bound_m = 0.0
        self.minimum_psi_lower_bound_mps = self.roundoff_guard_m = 0.0

    @property
    def budget(self):
        return self.owner.budgets[self.robot]


class _InactiveStaticMap(Mapping):
    """Expose the same row-major far entries without a fresh per-entity dict."""

    def __init__(self, owner):
        self.owner = owner
        self.lookup = {key: view for key, view in owner.all_items}

    def __len__(self):
        return self.owner.far_count

    def __iter__(self):
        for index in range(self.owner.far_count):
            yield self.owner.far_items[index][0]

    def __getitem__(self, key):
        view = self.lookup[key]
        if not self.owner.far[view.robot, view.position]:
            raise KeyError(key)
        return view

    def items(self):
        for index in range(self.owner.far_count):
            yield self.owner.far_items[index]


class StaticDistanceWorkspace:
    """Fixed-size buffers; map values and motion budgets are read at each call."""

    def __init__(self, controller):
        self.count, self.obstacle_count = len(controller.drives), len(controller.obstacles)
        self.labels = tuple(obstacle.label for obstacle in controller.obstacles)
        self.poses = tuple(obstacle.pose for obstacle in controller.obstacles)
        self.dimensions = tuple(
            (obstacle.shape.half_length, obstacle.shape.half_width)
            for obstacle in controller.obstacles
        )
        self.obstacle_centers = np.empty((self.obstacle_count, 2))
        self.obstacle_radii = np.empty(self.obstacle_count)
        self.obstacle_centers[:] = np.asarray([pose[:2] for pose in self.poses]).reshape(-1, 2)
        self.obstacle_radii[:] = [obstacle.shape.radius for obstacle in controller.obstacles]
        with np.errstate(over="ignore", invalid="ignore"):
            self.obstacle_absolute = np.abs(self.obstacle_centers).sum(axis=1)
        self.obstacle_centers_broadcast = self.obstacle_centers[None, :, :]
        self.obstacle_radii_broadcast = self.obstacle_radii[None, :]
        self.obstacle_absolute_broadcast = self.obstacle_absolute[None, :]
        shape = (self.count, self.obstacle_count)
        self.centers = np.empty((self.count, 2))
        self.centers_broadcast = self.centers[:, None, :]
        self.absolute_centers = np.empty_like(self.centers)
        self.center_absolute = np.empty(self.count)
        self.center_absolute_broadcast = self.center_absolute[:, None]
        self.delta = np.empty((*shape, 2))
        self.delta_x, self.delta_y = self.delta[..., 0], self.delta[..., 1]
        self.distances, self.scale, self.guards, self.threshold = (
            np.empty(shape) for _ in range(4)
        )
        self.far, self.active_mask, self.finite = (np.empty(shape, dtype=bool) for _ in range(3))
        self.ranges = np.empty(self.count)
        self.ranges_broadcast = self.ranges[:, None]
        self.bounds = tuple(np.empty(self.count) for _ in _BOUND_NAMES)
        self.axes = np.empty((*shape, 2))
        self.delta_rows = tuple(
            tuple(self.delta[robot, position] for position in range(self.obstacle_count))
            for robot in range(self.count)
        )
        self.budgets, self.boxes = [None] * self.count, [None] * self.count
        self.all_items = tuple(
            ((robot, label), _InactiveStaticView(self, robot, position))
            for robot in range(self.count)
            for position, label in enumerate(self.labels)
        )
        self.far_items, self.far_count = [None] * len(self.all_items), 0
        self.inactive_values = _InactiveStaticMap(self)

    def refresh_map(self, controller):
        """Read the current map without source or object-identity qualification."""
        labels = tuple(obstacle.label for obstacle in controller.obstacles)
        entity_labels = (*tuple(wall.label for wall in controller.walls), *labels)
        if any(not isinstance(label, str) or not label for label in entity_labels) or len(
            set(entity_labels)
        ) != len(entity_labels):
            raise ValueError("Static entity labels must be nonempty and unique")
        poses = tuple(
            tuple(float(value) for value in obstacle.pose) for obstacle in controller.obstacles
        )
        if any(len(pose) != 3 or not all(math.isfinite(value) for value in pose) for pose in poses):
            raise ValueError("Finite positive static geometry is required")
        self.poses = poses
        self.dimensions = tuple(
            (float(obstacle.shape.half_length), float(obstacle.shape.half_width))
            for obstacle in controller.obstacles
        )
        self.obstacle_centers[:] = np.asarray([pose[:2] for pose in poses]).reshape(-1, 2)
        self.obstacle_radii[:] = [obstacle.shape.radius for obstacle in controller.obstacles]
        if not np.isfinite(self.obstacle_radii).all() or np.any(self.obstacle_radii <= 0):
            raise ValueError("Finite positive static geometry is required")
        with np.errstate(over="ignore", invalid="ignore"):
            self.obstacle_absolute[:] = np.abs(self.obstacle_centers).sum(axis=1)
        if labels != self.labels:
            self.labels = labels
            self.all_items = tuple(
                ((robot, label), _InactiveStaticView(self, robot, position))
                for robot in range(self.count)
                for position, label in enumerate(labels)
            )
            self.inactive_values = _InactiveStaticMap(self)
        for _, view in self.all_items:
            position = view.position
            view.obstacle_pose = self.poses[position]
            view.obstacle_dimensions = self.dimensions[position]
            view.obstacle_radius_m = float(self.obstacle_radii[position])

    def calculate(self, controller, states, modes, parameters, *, observation_epoch, certificates):
        from .static_distance_filter import (
            InactiveStaticCertificate,
            _motion_budget,
            _StaticDistanceValues,
        )

        self.refresh_map(controller)
        for robot, (state, mode, shape, drive) in enumerate(
            zip(states, modes, controller.shapes, controller.drives, strict=True)
        ):
            budget, box = _motion_budget(
                controller,
                state,
                mode,
                shape,
                drive,
                parameters,
            )
            self.budgets[robot], self.boxes[robot] = budget, box
            self.centers[robot, 0], self.centers[robot, 1] = state.x, state.y
            self.ranges[robot] = budget.effective_range_m
            for values, name in zip(self.bounds, _BOUND_NAMES, strict=True):
                values[robot] = getattr(budget, name)
        with np.errstate(over="ignore", invalid="ignore"):
            np.subtract(self.obstacle_centers_broadcast, self.centers_broadcast, out=self.delta)
            np.hypot(self.delta_x, self.delta_y, out=self.distances)
            np.abs(self.centers, out=self.absolute_centers)
            np.sum(self.absolute_centers, axis=1, out=self.center_absolute)
            np.add(1, self.center_absolute_broadcast, out=self.scale)
            np.add(self.scale, self.obstacle_absolute_broadcast, out=self.scale)
            np.add(self.scale, self.distances, out=self.guards)
            np.add(self.guards, self.ranges_broadcast, out=self.guards)
            np.add(self.guards, self.obstacle_radii_broadcast, out=self.guards)
            np.multiply(_GUARD_FACTOR, self.guards, out=self.guards)
            np.add(self.ranges_broadcast, self.obstacle_radii_broadcast, out=self.threshold)
            np.add(self.threshold, self.guards, out=self.threshold)
            np.isfinite(self.distances, out=self.far)
            np.isfinite(self.guards, out=self.finite)
            np.logical_and(self.far, self.finite, out=self.far)
            np.greater(self.distances, self.threshold, out=self.finite)
            np.logical_and(self.far, self.finite, out=self.far)
        self.far_count = 0
        inactive = {} if certificates else self.inactive_values
        for item in self.all_items:
            key, view = item
            robot, position = view.robot, view.position
            if not self.far[robot, position]:
                continue
            budget = self.budgets[robot]
            distance, guard = (
                float(self.distances[robot, position]),
                float(self.guards[robot, position]),
            )
            gap = (
                distance
                - self.obstacle_radii[position]
                - budget.radius_m
                - budget.clearance_m
                - budget.position_transport_bound_m
                - guard
            )
            cycle = float(gap - budget.held_center_motion_bound_m)
            psi = alpha_brk(cycle, controller.braking) - budget.corner_speed_bound_mps
            if not (math.isfinite(cycle) and math.isfinite(psi) and cycle > 0 and psi > 0):
                self.far[robot, position] = False
                continue
            np.divide(self.delta_rows[robot][position], distance, out=view.axis)
            np.divide(view.axis, np.linalg.norm(view.axis), out=view.axis)
            view.center_distance_m, view.roundoff_guard_m = distance, guard
            view.gap_lower_m = float(gap)
            view.minimum_cycle_lower_bound_m, view.minimum_psi_lower_bound_mps = cycle, float(psi)
            self.far_items[self.far_count] = item
            self.far_count += 1
            if certificates:
                inactive[key] = InactiveStaticCertificate(
                    robot,
                    view.label,
                    view.obstacle_pose,
                    view.obstacle_dimensions,
                    view.obstacle_radius_m,
                    distance,
                    view.axis,
                    view.gap_lower_m,
                    cycle,
                    view.minimum_psi_lower_bound_mps,
                    guard,
                    budget,
                )
        np.logical_not(self.far, out=self.active_mask)
        return _StaticDistanceValues(
            parameters,
            observation_epoch,
            self.active_mask,
            self.labels,
            self.distances,
            self.ranges,
            tuple(self.boxes),
            tuple(self.budgets),
            inactive,
            *self.bounds,
        )


def prepare_static_distance_workspace(controller):
    """Allocate controller-owned buffers for its current fleet and finite map."""
    controller._static_distance_workspace = None
    if controller.static_distance_parameters is not None:
        controller._static_distance_workspace = StaticDistanceWorkspace(controller)
    return controller._static_distance_workspace
