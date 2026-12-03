"""Boundary cancellation and custom damping in the two cycle-row backends."""

import math

import numpy as np
import pytest

from python_sim import acceleration
from python_sim.core import sampled_separation as sampled
from python_sim.core.smooth_sat_cbf import Rectangle, Wall
from python_sim.core.types import InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State


@pytest.mark.skipif(not acceleration.AVAILABLE, reason="Optional Numba is unavailable")
@pytest.mark.parametrize(
    "offset", [0.0205, math.nextafter(0.0205, -math.inf), math.nextafter(0.0205, math.inf)]
)
def test_plane_contact_cancellation_matches_python(monkeypatch, offset):
    drive = DifferentialDrive(DriveParameters(damping_v_bound=0.0, damping_omega_bound=0.0))
    state = State(-0.45941548906030216, -0.3590785546527157, 0.123, 0.12, 0.48032150039644883)
    wall = Wall([0.9752383699081675, 0.2211563290047573], offset)
    box = InputBox(-drive.parameters.net_limits, drive.parameters.net_limits)
    monkeypatch.setattr(sampled, "SAMPLED_NUMBA_ENABLED", False)
    reference = sampled.wall_cycle_rows(state, Rectangle(), drive, wall, 0.0205, 0.02, box)
    monkeypatch.setattr(sampled, "SAMPLED_NUMBA_ENABLED", True)
    actual = sampled.wall_cycle_rows(state, Rectangle(), drive, wall, 0.0205, 0.02, box)
    assert actual.admissible == reference.admissible
    assert actual.diagnostics == reference.diagnostics
    assert actual.minimum_h == reference.minimum_h
    assert len(actual.rows) == len(reference.rows)
    for first, second in zip(actual.rows, reference.rows, strict=True):
        assert first.corners == second.corners
        np.testing.assert_allclose(first.gains, second.gains, atol=1e-12)
        np.testing.assert_allclose(
            [first.h, first.hdot, first.drift], [second.h, second.hdot, second.drift], atol=1e-12
        )


@pytest.mark.skipif(not acceleration.AVAILABLE, reason="Optional Numba is unavailable")
def test_cycle_backends_consume_declared_custom_damping(monkeypatch):
    drive = DifferentialDrive(damping=lambda nu: np.array([-0.1 * nu[0], -0.2 * nu[1]]))
    state = State(0.0, 0.0, 0.2, 0.12, 0.03)
    box = InputBox(-drive.parameters.net_limits, drive.parameters.net_limits)
    wall = Wall([1.0, 0.0], 5.0)
    monkeypatch.setattr(sampled, "SAMPLED_NUMBA_ENABLED", False)
    reference = sampled.wall_cycle_rows(state, Rectangle(), drive, wall, 0.02, 0.02, box)
    monkeypatch.setattr(sampled, "SAMPLED_NUMBA_ENABLED", True)
    actual = sampled.wall_cycle_rows(state, Rectangle(), drive, wall, 0.02, 0.02, box)
    for first, second in zip(actual.rows, reference.rows, strict=True):
        np.testing.assert_allclose(first.gains, second.gains, atol=1e-12)
        assert first.drift == pytest.approx(second.drift, abs=1e-12)


@pytest.mark.parametrize("compiled", [False, True])
def test_cycle_backend_propagates_damping_authority_error(monkeypatch, compiled):
    drive = DifferentialDrive(damping=lambda nu: np.array([100.0, 0.0]))
    box = InputBox(-drive.parameters.net_limits, drive.parameters.net_limits)
    monkeypatch.setattr(sampled, "SAMPLED_NUMBA_ENABLED", compiled)
    with pytest.raises(ValueError, match="exceeds its declared bound"):
        sampled.wall_cycle_rows(
            State(0, 0, 0), Rectangle(), drive, Wall([1, 0], 5), 0.02, 0.02, box
        )
