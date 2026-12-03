"""Exp 4 warehouse grid: rack blocks, narrow aisles, an aisle graph and task sampling.

The map is a closed square. Rack blocks sit on a regular grid between wide
perimeter/main aisles; every block is split by one narrow two-way aisle into two
solid racks (vertical and horizontal splits alternate in a checker pattern).
With the default numbers the narrow aisle (1.6 m) lets two rectangles pass side
by side but not two circumscribed disks, as in Exp 1; every wide aisle, perimeter
or main (3.6 m), admits both, as in Exp 2, and leaves a robot in a right-hand
lane beside a parked robot room to turn in place.

With ``bay_length`` set, the controller sees every rack as a row of touching
bays of that length (``obstacles``), as shelving is built; the union is the
same solid rack (``racks``), which keeps defining the exact clearance, the rack
faces and the drawings. Shorter boxes shrink the smooth-SAT support penalty,
which grows with the obstacle half extent (about 0.06 m on a 6 m rack, 0.02 m
on a 2 m bay), so the certificate is tighter on the same geometry.

Robots travel between *parking spots* along the aisle centerline graph: two
spots on every wide-aisle side of every block, ``parking_offset`` metres either
side of the block-centre coordinate. A parked robot is aligned with its wide
aisle, clear of every narrow-aisle mouth and of every wide-aisle crossing, so a
finished robot never closes a passage that a rectangle needs. A route is the
deterministic shortest graph path; the controller only receives its corner
waypoints and the aisle class (narrow or wide) of every route segment as
nominal guidance, never a time plan.
Task instances are drawn from a seed (``sample_tasks``); the adversarial family
places head-on pairs at both ends of narrow aisles (``adversarial_tasks``).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from python_sim import acceleration
from python_sim.core.smooth_sat_cbf import Rectangle, Wall
from python_sim.dynamics.diff_drive_2nd_order import State

from .world import StaticRectangle, exact_wall_clearance, rectangle_distance


@dataclass(frozen=True)
class WarehouseWorld:
    size: float = 30.0
    perimeter_aisle: float = 3.6
    main_aisle: float = 3.6
    narrow_aisle: float = 1.6
    blocks: int = 3
    parking_offset: float = 2.0
    bay_length: float | None = None

    def __post_init__(self):
        values = (
            self.size,
            self.perimeter_aisle,
            self.main_aisle,
            self.narrow_aisle,
            self.parking_offset,
        )
        if (
            not all(math.isfinite(v) and v > 0 for v in values)
            or type(self.blocks) is not int
            or self.blocks < 1
            or self.block_size <= self.narrow_aisle + 0.2
            or not self.narrow_aisle / 2 < self.parking_offset < self.block_size / 2
        ):
            raise ValueError("Invalid warehouse geometry")
        if self.bay_length is not None:
            count = self.block_size / self.bay_length if self.bay_length > 0 else math.nan
            if not math.isfinite(count) or abs(count - round(count)) > 1e-9:
                raise ValueError("Rack bays must split the block side into equal bays")

    @property
    def half(self) -> float:
        return self.size / 2

    @property
    def block_size(self) -> float:
        free = self.size - 2 * self.perimeter_aisle - (self.blocks - 1) * self.main_aisle
        return free / self.blocks

    @cached_property
    def block_ranges(self) -> tuple[tuple[float, float], ...]:
        start = -self.half + self.perimeter_aisle
        step = self.block_size + self.main_aisle
        return tuple(
            (start + k * step, start + k * step + self.block_size) for k in range(self.blocks)
        )

    @cached_property
    def aisle_lines(self) -> tuple[float, ...]:
        """Centrelines of the perimeter and main aisles along one axis (ascending)."""
        lines = [-self.half + self.perimeter_aisle / 2]
        lines += [
            (self.block_ranges[k][1] + self.block_ranges[k + 1][0]) / 2
            for k in range(self.blocks - 1)
        ]
        lines.append(self.half - self.perimeter_aisle / 2)
        return tuple(lines)

    @cached_property
    def block_centers(self) -> tuple[float, ...]:
        return tuple((lo + hi) / 2 for lo, hi in self.block_ranges)

    def vertical_split(self, column: int, row: int) -> bool:
        return (column + row) % 2 == 0

    @cached_property
    def walls(self) -> list[Wall]:
        h = self.half
        return [
            Wall([-1, 0], h, "west_end"),
            Wall([1, 0], h, "east_end"),
            Wall([0, -1], h, "south_end"),
            Wall([0, 1], h, "north_end"),
        ]

    @cached_property
    def racks(self) -> list[StaticRectangle]:
        """The solid racks: two per block, one each side of its narrow aisle."""
        racks = []
        depth = (self.block_size - self.narrow_aisle) / 2
        for column, (x0, x1) in enumerate(self.block_ranges):
            for row, (y0, y1) in enumerate(self.block_ranges):
                label = f"rack_{column}{row}"
                if self.vertical_split(column, row):  # narrow aisle along y at x = centre
                    for side, lo in (("w", x0), ("e", x1 - depth)):
                        racks.append(
                            StaticRectangle(
                                (lo + depth / 2, (y0 + y1) / 2, 0.0),
                                Rectangle(depth / 2, (y1 - y0) / 2),
                                f"{label}{side}",
                            )
                        )
                else:  # narrow aisle along x at y = centre
                    for side, lo in (("s", y0), ("n", y1 - depth)):
                        racks.append(
                            StaticRectangle(
                                ((x0 + x1) / 2, lo + depth / 2, 0.0),
                                Rectangle((x1 - x0) / 2, depth / 2),
                                f"{label}{side}",
                            )
                        )
        return racks

    @cached_property
    def obstacles(self) -> list[StaticRectangle]:
        """Controller obstacles: the racks, or their equal bays when declared."""
        if self.bay_length is None:
            return self.racks
        bays = []
        for rack in self.racks:
            cx, cy, _ = rack.pose
            hx, hy = rack.shape.half_length, rack.shape.half_width
            along_x = hx > hy
            length = 2 * (hx if along_x else hy)
            count = round(length / self.bay_length)
            half = length / count / 2
            for k in range(count):
                offset = -length / 2 + (2 * k + 1) * half
                pose = (cx + offset, cy, 0.0) if along_x else (cx, cy + offset, 0.0)
                shape = Rectangle(half, hy) if along_x else Rectangle(hx, half)
                bays.append(StaticRectangle(pose, shape, f"{rack.label}_bay{k}"))
        return bays

    @cached_property
    def _rack_faces(self):
        """Every rack face as (wall, along axis, rack centre, half extent, outward sign)."""
        faces = []
        for rack in self.racks:
            cx, cy, _ = rack.pose
            hx, hy = rack.shape.half_length, rack.shape.half_width
            faces.extend(
                [
                    (
                        Wall([-1, 0], -(cx + hx), rack.label + ":east_face"),
                        1,
                        cy,
                        hy,
                        0,
                        cx + hx,
                        1,
                    ),
                    (Wall([1, 0], cx - hx, rack.label + ":west_face"), 1, cy, hy, 0, cx - hx, -1),
                    (
                        Wall([0, -1], -(cy + hy), rack.label + ":north_face"),
                        0,
                        cx,
                        hx,
                        1,
                        cy + hy,
                        1,
                    ),
                    (Wall([0, 1], cy - hy, rack.label + ":south_face"), 0, cx, hx, 1, cy - hy, -1),
                ]
            )
        return tuple(faces)

    def parallel_face_masks(self, poses):
        """Every rack face, active while the body centre faces it from free space."""
        poses = np.asarray(poses)
        return [
            (
                wall,
                (abs(poses[..., along] - centre) <= half)
                & (side * poses[..., across] >= side * face),
            )
            for wall, along, centre, half, across, face, side in self._rack_faces
        ]

    def parallel_faces(self, state: State) -> list[Wall]:
        return [wall for wall, active in self.parallel_face_masks(state.q) if active]

    @cached_property
    def _rack_groups(self):
        """Rack poses grouped by shape, for one broadcast distance call per group."""
        groups: dict[Rectangle, list] = {}
        for rack in self.racks:
            groups.setdefault(rack.shape, []).append(rack.pose)
        return tuple((shape, np.array(poses, dtype=float)) for shape, poses in groups.items())

    def wall_clearances(self, poses, shape: Rectangle) -> np.ndarray:
        return self._wall_clearances(poses, shape, rectangle_distance)

    def _wall_clearances(self, poses, shape, distance):
        poses = np.asarray(poses, dtype=float)
        if acceleration.ENABLED:
            from python_sim.core._jit_geometry import map_distances
            from python_sim.core._rectangle_distance import rectangle_distance_relative

            if distance in (rectangle_distance, rectangle_distance_relative):
                normals, offsets, obstacles, halves = self._clearance_arrays
                return map_distances(
                    poses.reshape(-1, 3),
                    normals,
                    offsets,
                    obstacles,
                    halves,
                    shape.half_length,
                    shape.half_width,
                    distance is rectangle_distance,
                ).reshape(poses.shape[:-1])
        clearance = np.minimum.reduce(
            [exact_wall_clearance(poses, wall, shape) for wall in self.walls]
        )
        for rack_shape, rack_poses in self._rack_groups:
            values = distance(poses[..., None, :], rack_poses, shape, rack_shape)
            clearance = np.minimum(clearance, values.min(axis=-1))
        return clearance

    @cached_property
    def _clearance_arrays(self):
        return (
            np.array([w.normal for w in self.walls]),
            np.array([w.offset for w in self.walls]),
            np.array([o.pose for o in self.racks]),
            np.array([[o.shape.half_length, o.shape.half_width] for o in self.racks]),
        )

    def boundary_polygon(self) -> np.ndarray:
        h = self.half
        return np.array([[-h, -h], [h, -h], [h, h], [-h, h], [-h, -h]])

    def rack_polygons(self) -> list[np.ndarray]:
        result = []
        for rack in self.racks:
            cx, cy, _ = rack.pose
            hx, hy = rack.shape.half_length, rack.shape.half_width
            result.append(
                np.array(
                    [
                        [cx - hx, cy - hy],
                        [cx + hx, cy - hy],
                        [cx + hx, cy + hy],
                        [cx - hx, cy + hy],
                        [cx - hx, cy - hy],
                    ]
                )
            )
        return result

    # ------------------------------------------------------------------ graph
    @cached_property
    def _spot_coordinates(self) -> tuple[float, ...]:
        return tuple(c + sign * self.parking_offset for c in self.block_centers for sign in (-1, 1))

    @cached_property
    def graph(self) -> dict[tuple[float, float], dict[tuple[float, float], float]]:
        """Undirected aisle-centreline graph with Euclidean edge lengths."""
        lines, centers = self.aisle_lines, self.block_centers
        stops = sorted(lines + centers + self._spot_coordinates)
        edges: dict[tuple[float, float], dict[tuple[float, float], float]] = {}

        def connect(a, b):
            a, b = (round(a[0], 9), round(a[1], 9)), (round(b[0], 9), round(b[1], 9))
            length = math.dist(a, b)
            edges.setdefault(a, {})[b] = length
            edges.setdefault(b, {})[a] = length

        for line in lines:  # continuous wide aisles in both directions
            for lo, hi in zip(stops, stops[1:], strict=False):
                connect((line, lo), (line, hi))
                connect((lo, line), (hi, line))
        for column, cx in enumerate(centers):
            for row, cy in enumerate(centers):
                if self.vertical_split(column, row):
                    connect((cx, lines[row]), (cx, cy))
                    connect((cx, cy), (cx, lines[row + 1]))
                else:
                    connect((lines[column], cy), (cx, cy))
                    connect((cx, cy), (lines[column + 1], cy))
        return edges

    @cached_property
    def narrow_centers(self) -> tuple[tuple[float, float], ...]:
        centers = self.block_centers
        return tuple((round(x, 9), round(y, 9)) for x in centers for y in centers)

    @cached_property
    def narrow_aisles(self) -> tuple[tuple[tuple[float, float], tuple[float, float]], ...]:
        """Both wide-aisle end nodes of every narrow aisle, column-major block order."""
        lines, centers, aisles = self.aisle_lines, self.block_centers, []
        for column, cx in enumerate(centers):
            for row, cy in enumerate(centers):
                if self.vertical_split(column, row):
                    ends = ((cx, lines[row]), (cx, lines[row + 1]))
                else:
                    ends = ((lines[column], cy), (lines[column + 1], cy))
                aisles.append(tuple((round(x, 9), round(y, 9)) for x, y in ends))
        return tuple(aisles)

    @cached_property
    def stations(self) -> tuple[tuple[float, float], ...]:
        """Parking spots: start and goal stations of every random task."""
        spots = [(c, line) for line in self.aisle_lines for c in self._spot_coordinates]
        spots += [(line, c) for line in self.aisle_lines for c in self._spot_coordinates]
        return tuple((round(x, 9), round(y, 9)) for x, y in spots)

    def adjacent_spots(self, node) -> tuple[tuple[float, float], ...]:
        """The two parking spots beside a wide-aisle node at a block-centre coordinate."""
        found = tuple(s for s in self.graph[node] if s in set(self.stations))
        if len(found) != 2:
            raise ValueError("Node has no parking spots on both sides")
        return tuple(sorted(found))

    def shortest_path(self, start, goal) -> list[tuple[float, float]]:
        """Dijkstra with lexicographic tie-breaking; returns the node sequence."""
        graph = self.graph
        if start not in graph or goal not in graph:
            raise ValueError("Route endpoints must be graph nodes")
        queue, best, parent = [(0.0, start)], {start: 0.0}, {start: None}
        while queue:
            cost, node = heapq.heappop(queue)
            if node == goal:
                break
            if cost > best[node] + 1e-12:
                continue
            for other, length in sorted(graph[node].items()):
                candidate = cost + length
                if candidate < best.get(other, math.inf) - 1e-12:
                    best[other], parent[other] = candidate, node
                    heapq.heappush(queue, (candidate, other))
        if goal not in parent:
            raise ValueError("Goal is unreachable on the aisle graph")
        path, node = [], goal
        while node is not None:
            path.append(node)
            node = parent[node]
        return path[::-1]


def path_length(path) -> float:
    return float(sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False)))


def heading(a, b) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])


def corners(path):
    """Interior nodes where the aisle direction changes; collinear nodes are dropped.

    A straight pass through a narrow aisle then targets the far corner, not the
    aisle centre, so the nominal does not pull two passing robots onto the same
    centreline point.
    """
    kept = []
    for previous, node, following in zip(path, path[1:], path[2:], strict=False):
        a = (node[0] - previous[0], node[1] - previous[1])
        b = (following[0] - node[0], following[1] - node[1])
        if abs(a[0] * b[1] - a[1] * b[0]) > 1e-9 or a[0] * b[0] + a[1] * b[1] < 0:
            kept.append(node)
    return kept


def segment_classes(world: WarehouseWorld, path) -> list[str]:
    """Aisle class of every straight route segment between consecutive corners.

    A segment is ``narrow`` when its graph nodes include a narrow-aisle centre
    (every narrow passage crosses one); otherwise it runs on wide aisles only.
    """
    kept = set(corners(path))
    classes, narrow = [], False
    for node in path[1:]:
        narrow = narrow or node in world.narrow_centers
        if node in kept or node == path[-1]:
            classes.append("narrow" if narrow else "wide")
            narrow = node in world.narrow_centers
    return classes


def route_task(world: WarehouseWorld, start, goal):
    """Initial state, goal pose, corner waypoints, length and segment classes."""
    path = world.shortest_path(start, goal)
    if len(path) < 2:
        raise ValueError("A task needs distinct start and goal stations")
    initial = [path[0][0], path[0][1], heading(path[0], path[1]), 0.0, 0.0]
    final = [path[-1][0], path[-1][1], heading(path[-2], path[-1])]
    return (
        initial,
        final,
        [list(p) for p in corners(path)],
        path_length(path),
        segment_classes(world, path),
    )


def sample_tasks(world: WarehouseWorld, seed: int, count: int, length_band):
    """Distinct start spots and distinct goal spots, route lengths inside ``length_band``.

    A deterministic rejection sampler: the start permutation and every goal draw
    come from one ``numpy`` generator seeded by ``seed``; nothing depends on any
    controller outcome.
    """
    stations = list(world.stations)
    if count > len(stations):
        raise ValueError("More robots than parking spots")
    low, high = (float(v) for v in length_band)
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        order = rng.permutation(len(stations))
        starts = [stations[i] for i in order[:count]]
        goals, used, ok = [], set(), True
        for start in starts:
            choices = [
                s
                for s in stations
                if s != start
                and s not in used
                and low <= path_length(world.shortest_path(start, s)) <= high
            ]
            if not choices:
                ok = False
                break
            goal = choices[int(rng.integers(len(choices)))]
            goals.append(goal)
            used.add(goal)
        if ok:
            return [route_task(world, s, g) for s, g in zip(starts, goals, strict=True)]
    raise ValueError("Could not sample a task set inside the length band")


def adversarial_tasks(world: WarehouseWorld, seed: int, count: int, max_length: float = 30.0):
    """Simultaneous head-on swaps through narrow aisles, then wide-aisle crossings.

    Each pair parks on a seeded one of the two spots beside each end of one
    narrow aisle, facing that end; both robots turn into the aisle at the same
    distance, meet head-on inside it and park on the other spot beside the
    opposite end (the one the partner did not leave from). Aisles are taken
    without replacement from a seeded permutation, so a pair's four spots are
    never shared. Robots beyond the available aisle pairs start from spots no
    pair uses (seeded order) and cross the map to the most distant spot that is
    nobody's goal yet and whose route is at most ``max_length`` long; as in the
    random family, starts are distinct, goals are distinct and a vacated start
    spot may be another robot's goal.
    """
    if count < 2:
        raise ValueError("The adversarial family needs at least two robots")
    rng = np.random.default_rng(seed)
    aisles = [world.narrow_aisles[i] for i in rng.permutation(len(world.narrow_aisles))]
    tasks, paired, goals = [], set(), set()
    for a, b in aisles[: min(count // 2, len(aisles))]:
        near, far = world.adjacent_spots(a), world.adjacent_spots(b)
        first, second = int(rng.integers(2)), int(rng.integers(2))
        tasks.append(route_task(world, near[first], far[1 - second]))
        tasks.append(route_task(world, far[second], near[1 - first]))
        paired.update(near + far)
        goals.update((far[1 - second], near[1 - first]))
    order = [world.stations[i] for i in rng.permutation(len(world.stations))]
    for start in order:
        if len(tasks) == count:
            break
        if start in paired or start in goals:
            continue
        choices = [
            s
            for s in world.stations
            if s != start
            and s not in goals
            and path_length(world.shortest_path(start, s)) <= max_length
        ]
        if not choices:
            continue
        goal = max(choices, key=lambda s: (math.dist(s, start), s))
        tasks.append(route_task(world, start, goal))
        paired.add(start)
        goals.add(goal)
    if len(tasks) != count:
        raise ValueError("Not enough stations for the adversarial family")
    return tasks


TASK_FAMILIES = ("random", "adversarial")


def task_instance(world_spec, sampler, seed):
    """(initial_states, goals, routes, segment classes) of one seeded task instance."""
    spec = {k: v for k, v in world_spec.items() if k != "type"}
    if world_spec.get("type") != "warehouse" or sampler["family"] not in TASK_FAMILIES:
        raise ValueError("Warehouse tasks need a warehouse world and a known family")
    world = WarehouseWorld(**spec)
    if sampler["family"] == "random":
        tasks = sample_tasks(world, seed, sampler["count"], sampler["length_band"])
    else:
        tasks = adversarial_tasks(world, seed, sampler["count"], sampler["length_band"][1])
    return [list(column) for column in zip(*[(t[0], t[1], t[2], t[4]) for t in tasks], strict=True)]
