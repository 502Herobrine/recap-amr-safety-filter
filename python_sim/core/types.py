"""Small, shared numerical contracts. All affine safety rows use A u + b >= 0."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def finite_vector(value, size: int, name: str) -> np.ndarray:
    result = np.array(value, dtype=float, copy=True)
    if result.shape != (size,) or not all(math.isfinite(v) for v in result):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class InputBox:
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "lower", finite_vector(self.lower, 2, "lower"))
        object.__setattr__(self, "upper", finite_vector(self.upper, 2, "upper"))
        if self.lower[0] > self.upper[0] or self.lower[1] > self.upper[1]:
            raise ValueError("InputBox must be nonempty (lower <= upper)")

    def contains(self, value, tolerance: float = 1e-10) -> bool:
        value = np.asarray(value)
        return bool(
            self.lower[0] - tolerance <= value[0] <= self.upper[0] + tolerance
            and self.lower[1] - tolerance <= value[1] <= self.upper[1] + tolerance
        )

    def clip(self, value) -> np.ndarray:
        return np.clip(value, self.lower, self.upper)

    def support(self, direction) -> float:
        direction = finite_vector(direction, 2, "direction")
        return float(direction @ np.where(direction >= 0, self.upper, self.lower))

    def vertices(self) -> np.ndarray:
        lo, hi = self.lower, self.upper
        if lo[0] == hi[0] and lo[1] == hi[1]:
            return lo[None, :].copy()
        if lo[0] == hi[0] or lo[1] == hi[1]:
            return np.array([lo, hi])
        return np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])


@dataclass(frozen=True)
class AffineConstraint:
    """A fixed safety row; offsets include drift, responsibility and robustness."""

    normal: np.ndarray
    offset: float
    label: str
    family: str = "vehicle"

    def __post_init__(self):
        object.__setattr__(self, "normal", finite_vector(self.normal, 2, "normal"))
        if not np.isfinite(self.offset):
            raise ValueError("Constraint offset must be finite")

    def residual(self, control) -> float:
        return float(self.normal @ control + self.offset)


@dataclass(frozen=True)
class CLFConstraint:
    """Soft inequality normal @ u + offset <= delta (delta is unconstrained)."""

    normal: np.ndarray
    offset: float

    def __post_init__(self):
        object.__setattr__(self, "normal", finite_vector(self.normal, 2, "CLF normal"))
        if not np.isfinite(self.offset):
            raise ValueError("CLF offset must be finite")


def configuration_version(value):
    """Validate the shared Python/C++ unsigned configuration version."""
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError("configuration_version must be an unsigned 64-bit integer")
    return value
