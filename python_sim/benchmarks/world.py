"""Finite corridor, pocket and intersection maps with an independent collision oracle.

The pocket is a union of free rectangles. Its two shoulders are finite solid
rectangles, so widening the entire corridor or ignoring the entrance corners
cannot accidentally turn the single-lane experiment into an open-space test.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from python_sim import acceleration
from python_sim.core._rectangle_distance import rectangle_distance_relative
from python_sim.core.smooth_sat_cbf import Rectangle, Wall
from python_sim.dynamics.diff_drive_2nd_order import State, StepResult


def rectangle_vertices(poses, shape: Rectangle) -> np.ndarray:
    poses = np.asarray(poses, dtype=float)
    corners = np.array(
        [
            [-shape.half_length, -shape.half_width],
            [shape.half_length, -shape.half_width],
            [shape.half_length, shape.half_width],
            [-shape.half_length, shape.half_width],
        ]
    )
    c, s = np.cos(poses[..., 2]), np.sin(poses[..., 2])
    rotation = np.stack([np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2)
    return np.einsum("...ij,kj->...ki", rotation, corners) + poses[..., None, :2]


def exact_sat_gap(poses_i, poses_j, shape_i: Rectangle, shape_j: Rectangle) -> np.ndarray:
    """Signed maximum separating-axis gap, with contact and overlap <= 0."""
    qi, qj = np.broadcast_arrays(np.asarray(poses_i), np.asarray(poses_j))
    ei = np.stack([np.cos(qi[..., 2]), np.sin(qi[..., 2])], axis=-1)
    ej = np.stack([np.cos(qj[..., 2]), np.sin(qj[..., 2])], axis=-1)
    pi = np.stack([-ei[..., 1], ei[..., 0]], axis=-1)
    pj = np.stack([-ej[..., 1], ej[..., 0]], axis=-1)
    axes = np.stack([ei, pi, ej, pj], axis=-2)
    projections = np.abs(np.einsum("...ki,...i->...k", axes, qj[..., :2] - qi[..., :2]))
    for direction, normal, shape in [(ei, pi, shape_i), (ej, pj, shape_j)]:
        projections -= shape.half_length * np.abs(np.einsum("...ki,...i->...k", axes, direction))
        projections -= shape.half_width * np.abs(np.einsum("...ki,...i->...k", axes, normal))
    return projections.max(axis=-1)


def _vertex_box_distances(vertices, poses, shape):
    """Point-to-rectangle distance in the rectangle's orthonormal body frame."""
    poses = np.asarray(poses)
    delta = vertices - poses[..., None, :2]
    c, s = np.cos(poses[..., 2])[..., None], np.sin(poses[..., 2])[..., None]
    dx, dy = delta[..., 0], delta[..., 1]
    x = np.maximum(abs(dx * c + dy * s) - shape.half_length, 0)
    y = np.maximum(abs(-dx * s + dy * c) - shape.half_width, 0)
    return np.sqrt(x * x + y * y).min(axis=-1)


def rectangle_distance(poses_i, poses_j, shape_i: Rectangle, shape_j: Rectangle) -> np.ndarray:
    """True Euclidean distance when disjoint; negative SAT penetration when overlapping."""
    if acceleration.ENABLED:
        from python_sim.core._jit_geometry import distances

        qi, qj = np.broadcast_arrays(np.asarray(poses_i, float), np.asarray(poses_j, float))
        values = distances(
            np.ascontiguousarray(qi).reshape(-1, 3),
            np.ascontiguousarray(qj).reshape(-1, 3),
            shape_i.half_length,
            shape_i.half_width,
            shape_j.half_length,
            shape_j.half_width,
            True,
        )
        return values.reshape(qi.shape[:-1])
    sat = exact_sat_gap(poses_i, poses_j, shape_i, shape_j)
    vertices_i, vertices_j = (
        rectangle_vertices(poses_i, shape_i),
        rectangle_vertices(poses_j, shape_j),
    )
    distance = np.minimum(
        _vertex_box_distances(vertices_i, poses_j, shape_j),
        _vertex_box_distances(vertices_j, poses_i, shape_i),
    )
    return np.where(sat > 0, distance, sat)


def exact_wall_clearance(poses, wall: Wall, shape: Rectangle) -> np.ndarray:
    if acceleration.ENABLED:
        from python_sim.core._jit_geometry import wall_distances

        q = np.asarray(poses, dtype=float)
        return wall_distances(
            q.reshape(-1, 3), wall.normal, wall.offset, shape.half_length, shape.half_width
        ).reshape(q.shape[:-1])
    vertices = rectangle_vertices(poses, shape)
    return wall.offset - np.max(vertices @ wall.normal, axis=-1)


@functools.cache
def builtin_worlds() -> tuple[type, ...]:
    """Map classes whose relative-frame clearance is used by guard checks."""
    from .warehouse import WarehouseWorld

    return (CorridorWorld, IntersectionWorld, WarehouseWorld)


def guard_wall_clearances(world, poses, shape: Rectangle) -> np.ndarray:
    """Relative-frame distances for the built-in maps; other maps keep their own oracle."""
    if type(world) in builtin_worlds():
        return world._wall_clearances(poses, shape, rectangle_distance_relative)
    return world.wall_clearances(poses, shape)


def packed_clearance_map(world):
    """Immutable maps whose wall arithmetic uses the existing vertex oracle.

    CorridorWorld keeps its original support-function wall arithmetic. Custom
    maps retain their own distance implementation.
    """
    from .warehouse import WarehouseWorld

    return world._clearance_arrays if type(world) in (IntersectionWorld, WarehouseWorld) else None


@functools.lru_cache(maxsize=32)
def packed_shapes(shapes):
    halves = np.array([[s.half_length, s.half_width] for s in shapes])
    radii = np.array([s.radius for s in shapes])
    halves.setflags(write=False)
    radii.setflags(write=False)
    return halves, radii


def compiled_interval_minima(dense, half_interval, world, shapes, *, oracle=False):
    """Bulk dense check for supported built-in maps, or None for the reference path."""
    if not acceleration.ENABLED:
        return None
    map_arrays = packed_clearance_map(world)
    if map_arrays is None:
        return None
    from ._jit_physical import interval_minima

    halves, radii = packed_shapes(tuple(shapes))
    return interval_minima(dense, half_interval, halves, radii, map_arrays, oracle)


def swept_clearance_bounds(
    steps: list[StepResult], world: CorridorWorld | IntersectionWorld, shapes: list[Rectangle]
) -> tuple[dict[tuple[int, int], float], np.ndarray]:
    """Full-body distance bounds between uniformly spaced trajectory samples.

    Held net acceleration makes |v| + radius*|omega| convex in time, so its
    maximum occurs at an endpoint. The nearest sample is at most half a check
    interval away. Numerical position quadrature is the same as the plant.
    """
    if acceleration.ENABLED and packed_clearance_map(world) is not None:
        # The general public interface permits different sample grids per body.
        # Only a shared grid can enter this bulk path.
        common = steps[0].times
        if all(np.array_equal(step.times, common) for step in steps[1:]):
            dense = np.stack([step.states for step in steps])[None]
            values, walls, remainder = compiled_interval_minima(
                dense, float(np.max(np.diff(common))) / 2, world, shapes
            )
            pairs = [(i, j) for i in range(len(shapes)) for j in range(i + 1, len(shapes))]
            return {
                pair: float(values[k, 0]) - remainder[0, pair[0]] - remainder[0, pair[1]]
                for k, pair in enumerate(pairs)
            }, walls[0] - remainder[0]
    remainders, walls = [], []
    for step, shape in zip(steps, shapes, strict=True):
        rate = np.max(abs(step.states[:, 3]) + shape.radius * abs(step.states[:, 4]))
        remainder = rate * float(np.max(np.diff(step.times))) / 2
        remainders.append(remainder)
        distances = guard_wall_clearances(world, step.states[:, :3], shape)
        walls.append(float(np.min(distances)) - remainder)
    minima = pair_minima([step.states[:, :3] for step in steps], shapes)
    pairs = {
        (i, j): float(minimum) - remainders[i] - remainders[j] for (i, j), minimum in minima.items()
    }
    return pairs, np.array(walls)


def held_plane_clearance_bound(step, world, shape):
    """Independent C2 interpolation bound for a corridor without solid shelves.

    Each vertex/plane gap is C2 under the held NET command. Its deviation
    below the chord between adjacent samples is at most M*dt_sample**2/8,
    where M bounds the full body-point acceleration. Taking all vertices,
    planes and intervals preserves that lower bound. Finite rectangles keep
    the distance oracle's Lipschitz bound because their nearest face changes.
    """
    from .rigid_world import RigidWorld

    base = world.base if type(world) is RigidWorld else world
    if type(base) is not CorridorWorld or base.obstacles:
        return None
    v, w = np.max(abs(step.states[:, 3:5]), axis=0)
    a, beta = abs(step.net_acceleration)
    curvature = math.hypot(a, v * w) + shape.radius * math.hypot(beta, w * w)
    remainder = curvature * float(np.max(np.diff(step.times)))**2 / 8
    return min(float(np.min(exact_wall_clearance(step.states[:, :3], wall, shape)))
               for wall in world.walls) - remainder


def pair_minima(poses, shapes, distance=rectangle_distance_relative):
    """Per-pair minimum over the last pose axis, one broadcast call per shape pair.

    Every element is the same elementwise expression as a separate call for one
    pair, so the minima are identical; only Python-level pair loops are removed.
    Entries are ordered as (0,1), (0,2), ..., like the nested pair loops.
    """
    count = len(shapes)
    if count < 2:
        return {}
    uniform = len(set(shapes)) == 1 or all(np.shape(q) == np.shape(poses[0]) for q in poses)
    if (
        acceleration.ENABLED
        and uniform
        and distance in (rectangle_distance_relative, rectangle_distance)
    ):
        from python_sim.core._jit_geometry import fleet_pair_minima

        full = np.broadcast_shapes(*(np.shape(q) for q in poses))
        output_shape = full[:-2]
        samples = full[-2] if len(full) > 1 else 1
        packed = np.stack([np.broadcast_to(q, full) for q in poses]).reshape(count, -1, samples, 3)
        halves = np.array([[s.half_length, s.half_width] for s in shapes])
        values = fleet_pair_minima(packed, halves, distance is rectangle_distance)
        pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]
        return {pair: values[k].reshape(output_shape) for k, pair in enumerate(pairs)}
    groups: dict[tuple[Rectangle, Rectangle], list[tuple[int, int]]] = {}
    for i in range(count):
        for j in range(i + 1, count):
            groups.setdefault((shapes[i], shapes[j]), []).append((i, j))
    found = {}
    for (shape_i, shape_j), members in groups.items():
        full = np.broadcast_shapes(*(np.shape(poses[k]) for pair in members for k in pair))
        first = np.stack([np.broadcast_to(poses[i], full) for i, _ in members])
        second = np.stack([np.broadcast_to(poses[j], full) for _, j in members])
        values = distance(first, second, shape_i, shape_j)
        values = np.min(values, axis=-1) if values.ndim > 1 else values
        found.update(zip(members, values, strict=True))
    return {(i, j): found[i, j] for i in range(count) for j in range(i + 1, count)}


def swept_clearance_bounds_batch(dense, times, world, shapes):
    """The same full-body check on a (sample, robot, substep, state) array."""
    remainders, walls = [], []
    half_interval = float(np.max(np.diff(times))) / 2
    compiled = compiled_interval_minima(dense, half_interval, world, shapes)
    if compiled is not None:
        values, wall, remainders = compiled
        pairs = [(i, j) for i in range(len(shapes)) for j in range(i + 1, len(shapes))]
        return {
            pair: values[k] - remainders[:, pair[0]] - remainders[:, pair[1]]
            for k, pair in enumerate(pairs)
        }, wall - remainders
    poses = [dense[:, i, :, :3] for i in range(len(shapes))]
    for i, q in enumerate(poses):
        if np.all(q == q[0, 0]):
            poses[i] = q[0, 0]
    for i, shape in enumerate(shapes):
        rate = np.max(abs(dense[:, i, :, 3]) + shape.radius * abs(dense[:, i, :, 4]), axis=-1)
        remainder = rate * half_interval
        remainders.append(remainder)
        distances = guard_wall_clearances(world, poses[i], shape)
        minimum = np.min(distances, axis=-1) if np.ndim(distances) else distances
        walls.append(minimum - remainder)
    minima = pair_minima(poses, shapes)
    pairs = {(i, j): minimum - remainders[i] - remainders[j] for (i, j), minimum in minima.items()}
    return pairs, np.stack(walls, axis=-1)


@dataclass(frozen=True)
class StaticRectangle:
    pose: tuple[float, float, float]
    shape: Rectangle
    label: str


@dataclass(frozen=True)
class CorridorWorld:
    x_min: float
    x_max: float
    width: float
    pocket_x_min: float | None = None
    pocket_x_max: float | None = None
    pocket_top: float | None = None

    def __post_init__(self):
        if (
            not all(math.isfinite(v) for v in (self.x_min, self.x_max, self.width))
            or self.x_min >= self.x_max
            or self.width <= 0
        ):
            raise ValueError("Invalid corridor geometry")
        pocket = [self.pocket_x_min, self.pocket_x_max, self.pocket_top]
        if any(v is not None for v in pocket):
            if (
                any(v is None for v in pocket)
                or not all(math.isfinite(v) for v in pocket)
                or not self.x_min < self.pocket_x_min < self.pocket_x_max < self.x_max
                or self.pocket_top <= self.width / 2
            ):
                raise ValueError("Pocket must be a finite widening inside the corridor")

    @cached_property
    def walls(self) -> list[Wall]:
        top = self.pocket_top if self.pocket_top is not None else self.width / 2
        return [
            Wall([0, -1], self.width / 2, "bottom"),
            Wall([0, 1], top, "top"),
            Wall([-1, 0], -self.x_min, "left_end"),
            Wall([1, 0], self.x_max, "right_end"),
        ]

    @cached_property
    def obstacles(self) -> list[StaticRectangle]:
        if self.pocket_top is None:
            return []
        y_min, y_max = self.width / 2, self.pocket_top
        result = []
        for lo, hi, label in [
            (self.x_min, self.pocket_x_min, "left_shoulder"),
            (self.pocket_x_max, self.x_max, "right_shoulder"),
        ]:
            result.append(
                StaticRectangle(
                    ((lo + hi) / 2, (y_min + y_max) / 2, 0),
                    Rectangle((hi - lo) / 2, (y_max - y_min) / 2),
                    label,
                )
            )
        return result

    def parallel_faces(self, state: State) -> list[Wall]:
        """Interior shoulder faces only; finite corner safety uses obstacle SAT."""
        faces = []
        for obstacle in self.obstacles:
            if (
                abs(state.x - obstacle.pose[0]) <= obstacle.shape.half_length
                and state.y <= self.width / 2
            ):
                faces.append(Wall([0, 1], self.width / 2, obstacle.label + ":bottom_face"))
        return faces

    def parallel_face_masks(self, poses):
        """Vector form of the same finite shoulder-face activation."""
        poses = np.asarray(poses)
        return [
            (
                Wall([0, 1], self.width / 2, obstacle.label + ":bottom_face"),
                (abs(poses[..., 0] - obstacle.pose[0]) <= obstacle.shape.half_length)
                & (poses[..., 1] <= self.width / 2),
            )
            for obstacle in self.obstacles
        ]

    def wall_clearances(self, poses, shape: Rectangle) -> np.ndarray:
        return self._wall_clearances(poses, shape, rectangle_distance)

    def _wall_clearances(self, poses, shape, distance):
        # Exact rectangular support on each wall normal; this is the same
        # maximum over the four vertices, without materializing them per wall.
        poses = np.asarray(poses)
        normals = np.array([wall.normal for wall in self.walls])
        offsets = np.array([wall.offset for wall in self.walls])
        c, s = np.cos(poses[..., 2, None]), np.sin(poses[..., 2, None])
        support = shape.half_length * abs(c * normals[:, 0] + s * normals[:, 1])
        support += shape.half_width * abs(-s * normals[:, 0] + c * normals[:, 1])
        clearance = np.min(offsets - poses[..., :2] @ normals.T - support, axis=-1)
        for obstacle in self.obstacles:
            clearance = np.minimum(clearance, distance(poses, obstacle.pose, shape, obstacle.shape))
        return clearance

    def boundary_polygon(self) -> np.ndarray:
        lo, hi, half = self.x_min, self.x_max, self.width / 2
        if self.pocket_top is None:
            return np.array([[lo, -half], [hi, -half], [hi, half], [lo, half], [lo, -half]])
        return np.array(
            [
                [lo, -half],
                [hi, -half],
                [hi, half],
                [self.pocket_x_max, half],
                [self.pocket_x_max, self.pocket_top],
                [self.pocket_x_min, self.pocket_top],
                [self.pocket_x_min, half],
                [lo, half],
                [lo, -half],
            ]
        )


@dataclass(frozen=True)
class IntersectionWorld:
    """Two perpendicular finite strips, with four solid corner rectangles.

    Free space is the union of |x| <= width/2 and |y| <= width/2 inside
    [-half_extent, half_extent]^2. All corner obstacles enter the smooth SAT
    constraints and the independent full-body oracle at every sample. Finite
    face masks only select the additional parallel-degeneracy constraints.
    """

    half_extent: float
    width: float

    def __post_init__(self):
        if (
            not all(math.isfinite(v) for v in (self.half_extent, self.width))
            or not 0 < self.width / 2 < self.half_extent
        ):
            raise ValueError("Intersection needs positive arms beyond its central square")

    @cached_property
    def walls(self) -> list[Wall]:
        return [
            Wall([-1, 0], self.half_extent, "west_end"),
            Wall([1, 0], self.half_extent, "east_end"),
            Wall([0, -1], self.half_extent, "south_end"),
            Wall([0, 1], self.half_extent, "north_end"),
        ]

    @cached_property
    def obstacles(self) -> list[StaticRectangle]:
        half = self.width / 2
        center, radius = (self.half_extent + half) / 2, (self.half_extent - half) / 2
        return [
            StaticRectangle((sx * center, sy * center, 0), Rectangle(radius, radius), label)
            for sx, sy, label in (
                (1, 1, "northeast_corner"),
                (-1, 1, "northwest_corner"),
                (-1, -1, "southwest_corner"),
                (1, -1, "southeast_corner"),
            )
        ]

    def parallel_face_masks(self, poses):
        poses, half = np.asarray(poses), self.width / 2
        # Include finite-face endpoints despite roundoff in a rigid inverse
        # transform. This is a machine-precision length tolerance on the map.
        endpoint_roundoff = 32 * np.finfo(float).eps * max(1.0, self.half_extent)
        faces = []
        for obstacle in self.obstacles:
            sx, sy = np.sign(obstacle.pose[:2])
            faces.extend(
                [
                    (
                        Wall([sx, 0], half, obstacle.label + ":vertical_face"),
                        (abs(poses[..., 1] - obstacle.pose[1])
                         <= obstacle.shape.half_width + endpoint_roundoff)
                        & (sx * poses[..., 0] <= half + endpoint_roundoff),
                    ),
                    (
                        Wall([0, sy], half, obstacle.label + ":horizontal_face"),
                        (abs(poses[..., 0] - obstacle.pose[0])
                         <= obstacle.shape.half_length + endpoint_roundoff)
                        & (sy * poses[..., 1] <= half + endpoint_roundoff),
                    ),
                ]
            )
        return faces

    def parallel_faces(self, state: State) -> list[Wall]:
        return [wall for wall, active in self.parallel_face_masks(state.q) if active]

    def wall_clearances(self, poses, shape: Rectangle) -> np.ndarray:
        return self._wall_clearances(poses, shape, rectangle_distance)

    @cached_property
    def _clearance_arrays(self):
        return (
            np.array([w.normal for w in self.walls]),
            np.array([w.offset for w in self.walls]),
            np.array([o.pose for o in self.obstacles], dtype=float).reshape(-1, 3),
            np.array(
                [[o.shape.half_length, o.shape.half_width] for o in self.obstacles], dtype=float
            ).reshape(-1, 2),
        )

    def _wall_clearances(self, poses, shape, distance):
        clearance = np.minimum.reduce(
            [exact_wall_clearance(poses, wall, shape) for wall in self.walls]
        )
        for obstacle in self.obstacles:
            clearance = np.minimum(clearance, distance(poses, obstacle.pose, shape, obstacle.shape))
        return clearance

    def boundary_polygon(self) -> np.ndarray:
        h, r = self.width / 2, self.half_extent
        return np.array(
            [
                [-r, -h],
                [-h, -h],
                [-h, -r],
                [h, -r],
                [h, -h],
                [r, -h],
                [r, h],
                [h, h],
                [h, r],
                [-h, r],
                [-h, h],
                [-r, h],
                [-r, -h],
            ]
        )
