"""Rigid map transforms, including finite-face activation and collision auditing."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from python_sim.core.smooth_sat_cbf import Wall

from .world import StaticRectangle, guard_wall_clearances


@dataclass(frozen=True)
class RigidWorld:
    base: object
    angle: float
    translation: tuple[float, float]

    def __post_init__(self):
        if not math.isfinite(self.angle) or not np.isfinite(self.translation).all():
            raise ValueError("Rigid transform must be finite")
        if np.shape(self.translation) != (2,):
            raise ValueError("Translation needs two coordinates")

    @cached_property
    def rotation(self):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return np.array([[c, -s], [s, c]])

    def poses(self, poses, *, inverse=False):
        q = np.array(poses, dtype=float, copy=True)
        if inverse:
            q[..., :2] = (q[..., :2] - self.translation) @ self.rotation
            q[..., 2] -= self.angle
        else:
            q[..., :2] = q[..., :2] @ self.rotation.T + self.translation
            q[..., 2] += self.angle
        return q

    def wall(self, wall):
        normal = self.rotation @ wall.normal
        return Wall(normal, wall.offset + normal @ self.translation, wall.label)

    @cached_property
    def walls(self):
        return [self.wall(w) for w in self.base.walls]

    @cached_property
    def obstacles(self):
        return [StaticRectangle(tuple(self.poses(o.pose)), o.shape, o.label)
                for o in self.base.obstacles]

    def parallel_face_masks(self, poses):
        return [(self.wall(w), mask) for w, mask in self.base.parallel_face_masks(
            self.poses(poses, inverse=True))]

    def parallel_faces(self, state):
        return [w for w, active in self.parallel_face_masks(state.q) if active]

    def wall_clearances(self, poses, shape):
        return guard_wall_clearances(self.base, self.poses(poses, inverse=True), shape)

    def boundary_polygon(self):
        return self.base.boundary_polygon() @ self.rotation.T + self.translation


def transform_configuration(configuration, angle, translation):
    """Transform the map, initial poses, goals and all waypoint positions together."""
    from .fleet import build_world

    result = deepcopy(configuration)
    scene = result["scenario"]
    world = RigidWorld(build_world(scene["world"]), angle, tuple(translation))
    for key in ("initial_states", "goals"):
        scene[key] = world.poses(scene[key]).tolist()
    for route in scene.get("routes", []):
        for k, point in enumerate(route):
            route[k] = (np.asarray(point)[:2] @ world.rotation.T + translation).tolist()
    scene["world"] = {"type": "rigid", "base": scene["world"],
                      "angle": angle, "translation": list(translation)}
    return result
