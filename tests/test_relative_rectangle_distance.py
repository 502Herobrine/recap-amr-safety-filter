"""Independent edge distances, degenerate contacts and broadcasting geometry."""

import math

import numpy as np
import pytest

from python_sim.benchmarks.world import exact_sat_gap, rectangle_distance, rectangle_vertices
from python_sim.core._rectangle_distance import rectangle_distance_relative
from python_sim.core.smooth_sat_cbf import Rectangle


def edges_distance(vertices, other):
    start = other[..., None, :, :]
    edge = (np.roll(other, -1, axis=-2) - other)[..., None, :, :]
    delta = vertices[..., :, None, :] - start
    projection = np.clip(np.sum(delta * edge, axis=-1) / np.sum(edge * edge, axis=-1), 0, 1)
    return np.linalg.norm(delta - projection[..., None] * edge, axis=-1).min(axis=(-2, -1))


@pytest.mark.parametrize("fixed", [False, True])
def test_relative_distance_against_independent_edge_enumeration(fixed):
    rng = np.random.default_rng(7731)
    qi = rng.uniform(-12, 12, (31, 37, 3))
    qj = rng.uniform(-12, 12, (3,) if fixed else (31, 37, 3))
    for first, second in (
        (Rectangle(), Rectangle(0.8, 0.2)),
        (Rectangle(0.1, 0.7), Rectangle(2, 0.4)),
    ):
        vi, vj = rectangle_vertices(qi, first), rectangle_vertices(qj, second)
        gap = exact_sat_gap(qi, qj, first, second)
        expected = np.where(
            gap > 0, np.minimum(edges_distance(vi, vj), edges_distance(vj, vi)), gap
        )
        actual = rectangle_distance_relative(qi, qj, first, second)
        np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=3e-15)
        np.testing.assert_allclose(
            actual, rectangle_distance_relative(qj, qi, second, first), atol=2e-14, rtol=3e-15
        )


def test_contacts_penetrations_and_clearance_thresholds():
    body = Rectangle()
    offsets = np.array([0, 1e-14, -1e-14, 1e-9, -1e-9, 0.02 - 1e-12, 0.02, 0.02 + 1e-12])
    for theta in (0, math.pi / 2, math.pi, 0.315):
        direction = np.array([math.cos(theta), math.sin(theta)])
        first = np.r_[[-2.3, 1.7], theta]
        second = np.column_stack(
            (first[:2] + (1 + offsets[:, None]) * direction, np.full(len(offsets), theta))
        )
        expected = rectangle_distance(first, second, body, body)
        actual = rectangle_distance_relative(first, second, body, body)
        np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=0)
    # Crossing long edges overlap even when neither polygon contains a vertex.
    assert (
        rectangle_distance_relative(
            [0, 0, 0], [0, 0, math.pi / 2], Rectangle(2, 0.1), Rectangle(2, 0.1)
        )
        < 0
    )
