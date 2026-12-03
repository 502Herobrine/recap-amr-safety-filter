"""Conservative geometry for an optional terminal reverse-to-stop proposal.

This module knows the original closed sampled stopping budget and complete
registered static maps. It does not construct control constraints or decide
whether a proposed stop has a nonempty hard input domain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

from python_sim.core.smooth_sat_cbf import Rectangle, Wall
from python_sim.core.sqrt_stopping_automaton import StoppingParameters
from python_sim.dynamics.diff_drive_2nd_order import State

from .world import CorridorWorld, IntersectionWorld, StaticRectangle


def _down(value):
    return math.nextafter(value, -math.inf)


def _up(value):
    return math.nextafter(value, math.inf)


def _point(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("A geometric qualification operand must be finite")
    return value, value


def _add(a, b):
    return _down(a[0] + b[0]), _up(a[1] + b[1])


def _sub(a, b):
    return _down(a[0] - b[1]), _up(a[1] - b[0])


def _mul(a, b):
    products = [x * y for x in a for y in b]
    return _down(min(products)), _up(max(products))


def _div(a, b):
    if b[0] <= 0 <= b[1]:
        raise ValueError("The interval denominator must exclude zero")
    quotients = [x / y for x in a for y in b]
    return _down(min(quotients)), _up(max(quotients))


def _minimum(a, b):
    return min(a[0], b[0]), min(a[1], b[1])


def _absolute(a):
    if a[0] <= 0 <= a[1]:
        return 0.0, max(abs(a[0]), abs(a[1]))
    return min(abs(a[0]), abs(a[1])), max(abs(a[0]), abs(a[1]))


def _square(a):
    magnitude = _absolute(a)
    value = _mul(magnitude, magnitude)
    return max(0.0, value[0]), value[1]


def _root_endpoint(value, *, upper):
    """Check the square-root enclosure with exact integer comparisons."""
    if value == 0:
        return 0.0
    if not math.isfinite(value) or value < 0:
        raise ValueError("A square-root operand must be finite and nonnegative")
    numerator, denominator = value.as_integer_ratio()

    def compare(candidate):
        n, d = candidate.as_integer_ratio()
        return n * n * denominator - numerator * d * d

    candidate = math.sqrt(value)
    direction = math.inf if upper else -math.inf
    while (compare(candidate) < 0) if upper else (compare(candidate) > 0):
        candidate = math.nextafter(candidate, direction)
    opposite = -math.inf if upper else math.inf
    neighbor = math.nextafter(candidate, opposite)
    while neighbor >= 0 and ((compare(neighbor) >= 0) if upper else (compare(neighbor) <= 0)):
        candidate = neighbor
        neighbor = math.nextafter(candidate, opposite)
    return candidate


def _root(a):
    return _root_endpoint(max(0.0, a[0]), upper=False), _root_endpoint(a[1], upper=True)


def sampled_stopping_budget_bounds(speed, stop_rate, gamma, dt):
    """Enclose the original D_cont + final capture displacement budget.

    Every binary operation is rounded outwards. The uncertain switch interval
    evaluates both original continuous branches; it does not change the law.
    """
    if not all(math.isfinite(x) for x in (speed, stop_rate, gamma, dt)):
        raise ValueError("The original stopping budget requires finite inputs")
    if min(stop_rate, gamma, dt) <= 0:
        raise ValueError("The original stopping budget requires positive rates and period")
    if speed == 0:
        return 0.0, 0.0
    s, a, g, h = map(_point, (abs(speed), stop_rate, gamma, dt))
    switch = _square(_div(_mul(_point(2), a), g))
    branches = []
    if s[0] <= switch[1]:
        branches.append(_div(_mul(_point(4), _mul(s, _root(s))), _mul(_point(3), g)))
    if s[1] >= switch[0]:
        branches.append(_add(
            _div(_square(s), _mul(_point(2), a)),
            _div(_mul(_point(8), _mul(_square(a), a)), _mul(_point(3), _square(_square(g)))),
        ))
    continuous = min(b[0] for b in branches), max(b[1] for b in branches)
    capture = _minimum(_mul(a, h), _div(_mul(_square(g), _square(h)), _point(4)))
    last = _mul(_mul(_point(0.5), _minimum(s, capture)), h)
    result = _add(continuous, last)
    if not all(math.isfinite(x) for x in result):
        raise ValueError("The original budget cannot be enclosed in finite binary64")
    return result


def _fraction_mul(a, b):
    products = [x * y for x in a for y in b]
    return min(products), max(products)


def _arctan_bounds(denominator, count=100):
    x = Fraction(1, denominator)
    total = sum((-1)**k * x**(2*k + 1) / (2*k + 1) for k in range(count))
    remainder = x**(2*count + 1) / (2*count + 1)
    return (total, total + remainder) if count % 2 == 0 else (total - remainder, total)


@lru_cache(maxsize=1)
def _pi_bounds():
    a, b = _arctan_bounds(5), _arctan_bounds(239)
    return 16*a[0] - 4*b[1], 16*a[1] - 4*b[0]


def _export_fraction(value, *, upper):
    candidate = float(value)
    direction = math.inf if upper else -math.inf
    while (Fraction(candidate) < value) if upper else (Fraction(candidate) > value):
        candidate = math.nextafter(candidate, direction)
    return candidate


@lru_cache(maxsize=256)
def _trigonometric_bounds(angle):
    """Rigorous cached sine/cosine bounds, without a libm accuracy assumption.

    Machin's identity and alternating rational series enclose pi. Rational
    range reduction and Taylor remainders then enclose the exact input angle.
    If a huge finite angle cannot be reduced tightly, [-1,1] is retained.
    """
    angle = float(angle)
    if angle == 0:
        return (1.0, 1.0), (0.0, 0.0)
    if not math.isfinite(angle):
        raise ValueError("A static rectangle angle must be finite")
    pi_low, pi_high = _pi_bounds()
    x = Fraction(angle)
    quotient = round(x / (pi_low + pi_high))
    multiples = sorted((2*quotient*pi_low, 2*quotient*pi_high))
    reduced = x - multiples[1], x - multiples[0]
    magnitude = max(abs(t) for t in reduced)
    if magnitude > 4:
        return (-1.0, 1.0), (-1.0, 1.0)
    squared = _fraction_mul(reduced, reduced)
    squared = max(Fraction(0), squared[0]), squared[1]

    def polynomial(parity, terms):
        coefficients = [Fraction((-1)**k, math.factorial(2*k + parity)) for k in range(terms)]
        value = coefficients[-1], coefficients[-1]
        for coefficient in reversed(coefficients[:-1]):
            product = _fraction_mul(value, squared)
            value = product[0] + coefficient, product[1] + coefficient
        return value

    cosine = polynomial(0, 21)
    sine = _fraction_mul(reduced, polynomial(1, 20))
    cosine_error = magnitude**41 / math.factorial(41)
    sine_error = magnitude**40 / math.factorial(40)

    def enclose(value, error):
        return (
            _export_fraction(max(Fraction(-1), value[0] - error), upper=False),
            _export_fraction(min(Fraction(1), value[1] + error), upper=True),
        )

    return enclose(cosine, cosine_error), enclose(sine, sine_error)


def registered_static_world(world):
    """Only the declared complete-map classes and their rigid bases qualify."""
    from .rigid_world import RigidWorld
    from .warehouse import WarehouseWorld

    visited = set()
    while type(world) is RigidWorld:
        if id(world) in visited:
            return False
        visited.add(id(world))
        world = world.base
    return type(world) in (CorridorWorld, IntersectionWorld, WarehouseWorld)


def _wall_distance_bounds(position, wall):
    if type(wall) is not Wall:
        raise ValueError("The static map contains an unsupported wall")
    normal = [_point(t) for t in wall.normal]
    projection = _add(*[_mul(t, n) for t, n in zip(position, normal, strict=True)])
    numerator = _sub(_point(wall.offset), projection)
    norm = _root(_add(*[_square(n) for n in normal]))
    return _div(numerator, norm)


def _rectangle_distance_bounds(position, obstacle):
    if type(obstacle) is not StaticRectangle or type(obstacle.shape) is not Rectangle:
        raise ValueError("The static map contains an unsupported complete rectangle")
    if len(obstacle.pose) != 3:
        raise ValueError("A complete static rectangle needs a three-component pose")
    delta = [_sub(t, _point(q)) for t, q in zip(position, obstacle.pose[:2], strict=True)]
    cosine, sine = _trigonometric_bounds(obstacle.pose[2])
    local = (
        _add(_mul(cosine, delta[0]), _mul(sine, delta[1])),
        _sub(_mul(cosine, delta[1]), _mul(sine, delta[0])),
    )
    outside = []
    for coordinate, extent in zip(local, (obstacle.shape.half_length, obstacle.shape.half_width), strict=True):
        excess = _sub(_absolute(coordinate), _point(extent))
        outside.append((max(0.0, excess[0]), max(0.0, excess[1])))
    return _root(_add(*[_square(t) for t in outside]))


@dataclass(frozen=True)
class ReferenceStopGeometry:
    qualified: bool
    reason: str
    longitudinal_budget_upper: float | None = None
    angular_budget_upper: float | None = None
    position_envelope_upper: float | None = None
    static_margin_lower: float | None = None
    # (family, registered label, center distance lower, protected tube margin lower)
    static_entities: tuple = ()


def reference_stop_geometry(state, goal, shape, world, stop, position_tolerance, clearance):
    """Pure sufficient geometry for the original reverse stopping episode.

    All future stop centers lie within the original longitudinal B of the
    current center, and every body orientation lies inside its radius. A
    positive tube margin is required for every registered wall and complete
    static rectangle. Angular B is saved for the later stop/align audit.
    """
    if not registered_static_world(world):
        return ReferenceStopGeometry(False, "unsupported_static_world")
    if type(state) is not State or type(shape) is not Rectangle or type(stop) is not StoppingParameters:
        return ReferenceStopGeometry(False, "unsupported_state_shape_or_stopping_law")
    goal = np.asarray(goal, dtype=float)
    if goal.shape != (3,) or not np.isfinite(goal).all():
        return ReferenceStopGeometry(False, "invalid_goal")
    if not math.isfinite(position_tolerance) or position_tolerance <= 0 or not math.isfinite(clearance) or clearance < 0:
        return ReferenceStopGeometry(False, "invalid_original_tolerance_or_clearance")
    if not stop.v_min <= state.v <= 0 or abs(state.omega) > stop.omega_max_reverse:
        return ReferenceStopGeometry(False, "outside_original_reverse_velocity_domain")
    try:
        budget = sampled_stopping_budget_bounds(state.v, stop.a_stop, stop.gamma_v, stop.dt)
        angular = sampled_stopping_budget_bounds(state.omega, stop.alpha_stop, stop.gamma_omega, stop.dt)
        position = [_point(state.x), _point(state.y)]
        goal_delta = [_sub(t, _point(q)) for t, q in zip(position, goal[:2], strict=True)]
        goal_distance = _root(_add(*[_square(t) for t in goal_delta]))
        position_envelope = _add(goal_distance, budget)
        radius = _root(_add(_square(_point(shape.half_length)), _square(_point(shape.half_width))))
        tube = _add(_add(radius, budget), _point(clearance))
        entities = []
        for wall in world.walls:
            gap = _wall_distance_bounds(position, wall)
            entities.append(("wall", wall.label, gap[0], _sub(gap, tube)[0]))
        for obstacle in world.obstacles:
            gap = _rectangle_distance_bounds(position, obstacle)
            entities.append(("rectangle", obstacle.label, gap[0], _sub(gap, tube)[0]))
        if not entities or any(not math.isfinite(item[2]) or not math.isfinite(item[3]) for item in entities):
            raise ValueError("The complete static map cannot be enclosed in finite binary64")
        margin = min(item[3] for item in entities)
        reason = (
            "outside_original_position_budget" if position_envelope[1] > position_tolerance
            else "static_rotation_tube_not_inside" if margin <= 0
            else "original_position_and_complete_static_tube_qualified"
        )
        return ReferenceStopGeometry(
            reason == "original_position_and_complete_static_tube_qualified", reason,
            budget[1], angular[1], position_envelope[1], margin, tuple(entities),
        )
    except (ArithmeticError, ValueError, OverflowError):
        return ReferenceStopGeometry(False, "unqualified_numeric_or_static_geometry")
