"""Reuse numeric rows while preserving the mutable list interface of snapshots."""

import math
from collections.abc import MutableSequence

import numpy as np

from python_sim import acceleration


class ArrayRows(MutableSequence):
    """Mutable rows backed by a validated, immutable numerical batch.

    Solvers and residual checks use arrays and metadata directly. Row objects
    are created on inspection; edits materialize the sequence and invalidate
    its arrays, including slice edits and reordering.
    """

    def __init__(self, normals, offsets, labels, families):
        self._normals, self._offsets = normals, offsets
        self._labels, self._families = tuple(labels), tuple(families)
        self._items = [None] * len(offsets)
        self._materialized = self._changed = False

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        item = self._items[index]
        if item is None and not self._materialized:
            from .types import AffineConstraint

            item = object.__new__(AffineConstraint)
            object.__setattr__(item, "normal", self._normals[index])
            object.__setattr__(item, "offset", float(self._offsets[index]))
            object.__setattr__(item, "label", self._labels[index])
            object.__setattr__(item, "family", self._families[index])
            self._items[index] = item
        return item

    def _materialize(self):
        if not self._materialized:
            for i in range(len(self)):
                self[i]
            self._materialized = True

    def __setitem__(self, index, value):
        self._materialize()
        self._items[index] = value
        self._changed = True

    def __delitem__(self, index):
        self._materialize()
        del self._items[index]
        self._changed = True

    def insert(self, index, value):
        self._materialize()
        self._items.insert(index, value)
        self._changed = True

    def reverse(self):
        self._materialize()
        self._items.reverse()
        self._changed = True

    def sort(self, *args, **kwargs):
        self._materialize()
        self._items.sort(*args, **kwargs)
        self._changed = True

    def copy(self):
        return list(self)

    def __iadd__(self, values):
        self._materialize()
        self._items.extend(values)
        self._changed = True
        return self

    def __imul__(self, count):
        self._materialize()
        self._items *= count
        self._changed = True
        return self

    def arrays(self):
        if self._changed:
            self._normals = np.array([row.normal for row in self._items], dtype=float).reshape(
                -1, 2
            )
            self._offsets = np.array([row.offset for row in self._items], dtype=float)
            self._normals.setflags(write=False)
            self._offsets.setflags(write=False)
            self._labels = tuple(row.label for row in self._items)
            self._families = tuple(row.family for row in self._items)
            self._changed = False
        return self._normals, self._offsets

    @property
    def labels(self):
        if self._changed:
            self.arrays()
        return self._labels

    @property
    def families(self):
        if self._changed:
            self.arrays()
        return self._families

    def at_label(self, label):
        return self[self.labels.index(label)]


class PackedRows(list):
    """Validated affine rows with a cache invalidated by any list replacement.

    Row objects are frozen and their normals are read-only. Identity checks
    also detect insertion, deletion, replacement and reordering by a caller.
    """

    def __init__(self, rows):
        super().__init__(rows)
        self._entries = ()
        self._normals = self._offsets = None
        self.arrays()

    def arrays(self):
        if (
            self._normals is None
            or len(self) != len(self._entries)
            or any(row is not old for row, old in zip(self, self._entries, strict=True))
        ):
            self._entries = tuple(self)
            self._normals = np.array([row.normal for row in self]).reshape(-1, 2)
            self._offsets = np.array([row.offset for row in self])
            self._normals.setflags(write=False)
            self._offsets.setflags(write=False)
        return self._normals, self._offsets


class ConstructionRows(MutableSequence):
    """Frame-local affine rows written into a controller-owned numerical arena.

    The arena and candidate tail are allocated when the controller is created.
    Its public snapshot is detached once, after all accepted rows are assembled;
    later frames therefore cannot modify a previously returned snapshot.
    """

    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.A_mat = np.empty((self.capacity, 2), dtype=float)
        self.b_vec = np.empty(self.capacity, dtype=float)
        self.candidate_A = np.empty((self.capacity, 2), dtype=float)
        self.candidate_b = np.empty(self.capacity, dtype=float)
        self._normal_finite = np.empty((self.capacity, 2), dtype=bool)
        self._offset_finite = np.empty(self.capacity, dtype=bool)
        self._items = [None] * self.capacity
        self._labels = [None] * self.capacity
        self._families = [None] * self.capacity
        self._size = 0
        self.growth_count = 0
        self._version = 0

    def reset(self):
        for index in range(self._size):
            self._items[index] = self._labels[index] = self._families[index] = None
        self._size = 0
        self._version += 1
        return self

    def _reserve(self, required):
        if required > self.capacity:
            # Map/fleet changes are unusual and keep their original API. A
            # fixed map never reaches this branch during a control frame.
            capacity = max(required, 2 * self.capacity)
            normals = np.empty((capacity, 2), dtype=float)
            offsets = np.empty(capacity, dtype=float)
            normals[:self._size] = self.A_mat[:self._size]
            offsets[:self._size] = self.b_vec[:self._size]
            extra = capacity - self.capacity
            self._items.extend([None] * extra)
            self._labels.extend([None] * extra)
            self._families.extend([None] * extra)
            self.A_mat, self.b_vec, self.capacity = normals, offsets, capacity
            self.candidate_A = np.empty((capacity, 2), dtype=float)
            self.candidate_b = np.empty(capacity, dtype=float)
            self._normal_finite = np.empty((capacity, 2), dtype=bool)
            self._offset_finite = np.empty(capacity, dtype=bool)
            self.growth_count += 1

    def __len__(self):
        return self._size

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._size))]
        if index < 0:
            index += self._size
        if not 0 <= index < self._size:
            raise IndexError(index)
        item = self._items[index]
        if item is None:
            from .types import AffineConstraint

            item = AffineConstraint(
                self.A_mat[index], float(self.b_vec[index]),
                self._labels[index], self._families[index],
            )
            self._items[index] = item
        return item

    def __setitem__(self, index, value):
        if isinstance(index, slice):
            items = list(self)
            items[index] = value
            self.reset().extend(items)
            return
        if index < 0:
            index += self._size
        if not 0 <= index < self._size:
            raise IndexError(index)
        self._write(index, value)
        self._version += 1

    def __delitem__(self, index):
        items = list(self)
        del items[index]
        self.reset().extend(items)

    def insert(self, index, value):
        if index >= self._size:
            self.append(value)
            return
        items = list(self)
        items.insert(index, value)
        self.reset().extend(items)

    def _write(self, index, row):
        self.A_mat[index] = row.normal
        self.b_vec[index] = row.offset
        self._items[index] = row
        self._labels[index], self._families[index] = row.label, row.family

    def append(self, value):
        self._reserve(self._size + 1)
        self._write(self._size, value)
        self._size += 1

    def append_arrays(self, normals, offsets, labels, family):
        size = len(offsets)
        self._reserve(self._size + size)
        np.isfinite(normals, out=self._normal_finite[:size])
        if not np.all(self._normal_finite[:size]):
            raise ValueError("normal must be a finite vector of length 2")
        np.isfinite(offsets, out=self._offset_finite[:size])
        if not np.all(self._offset_finite[:size]):
            raise ValueError("Constraint offset must be finite")
        start, end = self._size, self._size + size
        self.A_mat[start:end] = normals
        self.b_vec[start:end] = offsets
        for number in range(size):
            index, label = start + number, labels[number]
            self._items[index] = None
            self._labels[index], self._families[index] = label, family
        self._size = end

    def __add__(self, other):
        other = other.prefix() if isinstance(other, ConstructionRows) else other
        if not isinstance(other, ConstructionRowSpan):
            other = tuple(other)
        return ConstructionRowSpan(self, (self.prefix(), other))

    def prefix(self):
        return ConstructionRowSpan(self, (self,), length=self._size)

    def arrays(self):
        return self.A_mat[:self._size], self.b_vec[:self._size]

    def snapshot(self):
        normals, offsets = self.arrays()
        normals, offsets = normals.copy(), offsets.copy()
        normals.setflags(write=False)
        offsets.setflags(write=False)
        result = ArrayRows(
            normals, offsets, self._labels[:self._size], self._families[:self._size]
        )
        result._items[:] = self._items[:self._size]
        return result


class ConstructionRowSpan:
    """A read-only candidate prefix whose numerical tail uses the same arena."""

    def __init__(self, owner, parts, *, length=None):
        self.owner, self.parts = owner, parts
        self._length = sum(len(part) for part in parts) if length is None else length
        self._version = owner._version

    def _validate(self):
        if self.owner._version != self._version:
            raise RuntimeError("Construction row prefix expired after replacement or reset")

    def __len__(self):
        return self._length

    def __iter__(self):
        self._validate()
        remaining = len(self)
        for part in self.parts:
            for row in part:
                if remaining == 0:
                    return
                yield row
                remaining -= 1

    def __getitem__(self, index):
        self._validate()
        if isinstance(index, slice):
            return list(self)[index]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        for part in self.parts:
            if index < len(part):
                return part[index]
            index -= len(part)
        raise IndexError(index)

    def __add__(self, other):
        other = other.prefix() if isinstance(other, ConstructionRows) else other
        if not isinstance(other, ConstructionRowSpan):
            other = tuple(other)
        return ConstructionRowSpan(self.owner, (self, other))

    def _write_into(self, normals_target, offsets_target, position, length):
        self._validate()
        remaining = min(length, len(self))
        for part in self.parts:
            count = min(len(part), remaining)
            if count <= 0:
                break
            if isinstance(part, ConstructionRowSpan):
                part._write_into(normals_target, offsets_target, position, count)
            elif isinstance(part, (ConstructionRows, PackedRows, ArrayRows)):
                normals, offsets = part.arrays()
                normals_target[position:position + count] = normals[:count]
                offsets_target[position:position + count] = offsets[:count]
            else:
                for number in range(count):
                    row = part[number]
                    normals_target[position + number] = row.normal
                    offsets_target[position + number] = row.offset
            position += count
            remaining -= count

    def arrays(self):
        end = len(self)
        self.owner._reserve(end)
        self._write_into(self.owner.candidate_A, self.owner.candidate_b, 0, end)
        return self.owner.candidate_A[:end], self.owner.candidate_b[:end]


def row_arrays(rows):
    if isinstance(rows, (PackedRows, ArrayRows, ConstructionRows, ConstructionRowSpan)):
        return rows.arrays()
    return np.array([row.normal for row in rows]).reshape(-1, 2), np.array(
        [row.offset for row in rows]
    )


def row_labels(rows):
    return rows.labels if isinstance(rows, ArrayRows) else tuple(row.label for row in rows)


def row_families(rows):
    return rows.families if isinstance(rows, ArrayRows) else tuple(row.family for row in rows)


def minimum_residuals(groups, controls):
    if acceleration.ENABLED:
        from ._jit_polytope import minimum_residual

        return np.array(
            [
                minimum_residual(*row_arrays(rows), np.asarray(u, dtype=float))
                for rows, u in zip(groups, controls, strict=True)
            ]
        )
    return np.array(
        [
            min((row.residual(u) for row in rows), default=math.inf)
            for rows, u in zip(groups, controls, strict=True)
        ]
    )
