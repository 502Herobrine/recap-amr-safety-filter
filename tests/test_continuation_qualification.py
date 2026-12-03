"""Small-matrix cancellation and subnormal terms in cycle-row input reduction."""

import numpy as np
import pytest

from python_sim.core.sampled_separation import CycleSeparationRow


@pytest.mark.parametrize(
    "gains,expected",
    [
        ([[-(2.0**53), 1.0], [2.0**53, 0.0]], 1.0),
        ([[1e-310, -1e-310], [5e-324, -5e-324]], 0.0),
    ],
)
def test_cycle_row_preserves_cancellation_and_subnormal_terms(gains, expected):
    row = CycleSeparationRow(0.01, -0.1, 0, -0.0, np.array(gains), 1, 0, 0, 0.02, (0, 0))
    assert row.residual(np.ones((2, 2))) == expected
