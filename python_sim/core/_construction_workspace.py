"""Controller-owned scratch for the original NumPy period-vertex arithmetic.

The controller passes this workspace explicitly during one constraints call.
State, shape and drive configuration stay fixed for that call. Public cycle
certificates own their row data; only temporary projections share buffers.
"""

from __future__ import annotations

import math

import numpy as np

from ._constraint_rows import ConstructionRows


class _ProjectedVertex:
    __slots__ = ("values", "gain")

    def __init__(self, values):
        self.values, self.gain = values, values[3:5]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self)[index]
        if index < 0:
            index += 4
        if index == 3:
            return self.gain
        if 0 <= index < 3:
            return float(self.values[index])
        raise IndexError(index)

    def __len__(self):
        return 4

    def __iter__(self):
        yield float(self.values[0])
        yield float(self.values[1])
        yield float(self.values[2])
        yield self.gain


class _VertexSlot:
    """One reusable set of four corner vectors and scalar projections."""

    def __init__(self):
        # position, velocity, drift, J*r; the latter also supplies yaw gain.
        self.vectors = np.empty((4, 4, 2), dtype=float)
        self.projected = np.empty((4, 5), dtype=float)
        self.jets = tuple(_ProjectedVertex(values) for values in self.projected)
        self.e = np.empty(2, dtype=float)
        self.Je = np.empty(2, dtype=float)
        self.r = np.empty(2, dtype=float)
        self.temporary = np.empty(2, dtype=float)
        self.position = np.empty(2, dtype=float)
        self.products_x = np.empty((4, 4), dtype=float)
        self.products_y = np.empty((4, 4), dtype=float)

    def prepare(self, state, shape, drive):
        self.gains = drive.parameters.gains
        c, s = math.cos(state.theta), math.sin(state.theta)
        self.e[0], self.e[1], self.Je[0], self.Je[1] = c, s, -s, c
        self.position[0], self.position[1] = state.x, state.y
        fv, fw = drive.damping(state.nu)
        for corner in range(4):
            x = shape.half_length * (1 if corner & 1 else -1)
            y = shape.half_width * (1 if corner & 2 else -1)
            self.r[0], self.r[1] = c * x - s * y, s * x + c * y
            position, velocity, drift, Jr = self.vectors[corner]
            Jr[0], Jr[1] = -self.r[1], self.r[0]
            np.add(self.position, self.r, out=position)
            np.multiply(state.v, self.e, out=velocity)
            np.multiply(state.omega, Jr, out=self.temporary)
            np.add(velocity, self.temporary, out=velocity)
            np.multiply(fv, self.e, out=drift)
            np.multiply(state.v * state.omega, self.Je, out=self.temporary)
            np.add(drift, self.temporary, out=drift)
            np.multiply(fw, Jr, out=self.temporary)
            np.add(drift, self.temporary, out=drift)
            np.multiply(state.omega**2, self.r, out=self.temporary)
            np.subtract(drift, self.temporary, out=drift)

    def project(self, axis):
        bv, bw = self.gains
        # The original length-two NumPy dot is x0*y0 + x1*y1. Keep its
        # separate products and sum: a matrix GEMV may fuse the second
        # product and produce a different last bit on the same platform.
        np.multiply(self.vectors[:, :, 0], axis[0], out=self.products_x)
        np.multiply(self.vectors[:, :, 1], axis[1], out=self.products_y)
        np.add(self.products_x, self.products_y, out=self.products_x)
        self.projected[:, :3] = self.products_x[:, :3]
        self.projected[:, 3] = bv * (axis[0] * self.e[0] + axis[1] * self.e[1])
        np.multiply(bw, self.products_x[:, 3], out=self.projected[:, 4])
        return self.jets


class ConstructionWorkspace:
    """Maximum-size affine and vertex scratch for one synchronous controller."""

    def __init__(self, controller):
        count, walls, obstacles = (
            len(controller.drives),
            len(controller.walls),
            len(controller.obstacles),
        )
        # Boundary braking/sample rows, complete static branches and complete
        # braking+endpoint groups for every peer, plus one candidate tail.
        row_capacity = 14 * walls + 20 * obstacles + 32 * (count - 1) + 64
        self.rows = tuple(ConstructionRows(row_capacity) for _ in range(count))
        self.slots = tuple(_VertexSlot() for _ in range(count + count * obstacles + 8))
        self._sources = {}
        self._next_slot = 0
        self._active = False
        wall_capacity = walls + 4 * obstacles
        self.wall_labels = tuple(f"wall:c{number}" for number in range(10 * wall_capacity))
        self.braking = np.empty(5, dtype=float)
        self.drive_values = np.empty((count, 6), dtype=float)
        self.halves = np.empty((count, 2), dtype=float)
        self.wall_values = np.empty((wall_capacity, 3), dtype=float)
        self.cycle_numeric = np.empty((16, 9), dtype=float)
        self.cycle_corners = np.empty((16, 2), dtype=np.int64)
        self.polygon_projection = np.empty(row_capacity + 4, dtype=float)
        self.polygon_abs_projection = np.empty(row_capacity + 4, dtype=float)
        self.polygon_minimum = self.polygon_maximum_absolute = 0.0
        self.static_states = {}

    def static_state(self, obstacle):
        from python_sim.dynamics.diff_drive_2nd_order import State

        if obstacle.pose not in self.static_states:
            self.static_states[obstacle.pose] = State(*obstacle.pose, 0.0, 0.0)
        return self.static_states[obstacle.pose]

    def project_polygon(self, polygon, normal):
        size = len(polygon)
        if size > len(self.polygon_projection):
            self.polygon_projection = np.empty(size, dtype=float)
            self.polygon_abs_projection = np.empty(size, dtype=float)
        projected = self.polygon_projection[:size]
        absolute = self.polygon_abs_projection[:size]
        # Preserve the original matrix-vector NumPy dot, including its
        # platform arithmetic, while sharing it between the lower and guard.
        np.matmul(polygon, normal, out=projected)
        np.absolute(projected, out=absolute)
        self.polygon_minimum = float(projected.min())
        self.polygon_maximum_absolute = float(absolute.max())

    def begin(self):
        if self._active:
            raise RuntimeError("Construction workspace is already in use")
        self._sources.clear()
        self._next_slot = 0
        self._active = True
        return self

    def end(self):
        self._active = False
        self._sources.clear()

    def slot(self, state, shape, drive):
        """Reuse jets for immutable inputs within this construction call."""
        if not self._active:
            raise RuntimeError("Construction workspace is not active")
        key = (id(state), id(shape), id(drive))
        slot = self._sources.get(key)
        if slot is None:
            if self._next_slot == len(self.slots):
                self.slots += (_VertexSlot(),)
            slot = self.slots[self._next_slot]
            self._next_slot += 1
            slot.prepare(state, shape, drive)
            # Retain inputs while the slot is live, preventing id reuse.
            self._sources[key] = slot
            slot.inputs = (state, shape, drive)
        return slot
