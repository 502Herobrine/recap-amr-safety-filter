"""Four-vertex endpoint braking budget for a fixed supporting wall.

The same held NET command and exact velocity observations are required. Initial
and fresh pose errors debit the endpoint separately from the period's bounded
acceleration remainders. A feasible input at the next epoch is not asserted.
The input period already uses the four directional residual bounds over a
heading interval containing this observation's declared initial yaw error.
"""

import math

import numpy as np

from .pair_braking_continuation import (
    PairEndpointCertificate,
    _fixed_axis_endpoint_certificate,
)

# A wall and a pair share the fixed-axis endpoint row layout. The wall period
# has exactly four rows, with (moving_corner, -1) and zero second-body gains.
WallEndpointCertificate = PairEndpointCertificate


def wall_endpoint_certificate(period, state, shape, drive, net_box, reserve, braking,
                              pose_error_bounds=(0.0, 0.0)):
    """Preserve the original period polynomial and add the endpoint inverse."""
    if not math.isfinite(reserve) or reserve < 0:
        raise ValueError("Wall endpoint numerical reserve must be finite and nonnegative")
    if (
        not period.static_second
        or not period.admissible
        or len(period.rows) != 4
        or tuple(row.corners for row in period.rows) != tuple((k, -1) for k in range(4))
        or any(np.any(row.gains[1]) for row in period.rows)
    ):
        return WallEndpointCertificate(
            (), False, -math.inf, -math.inf, 0.0, reserve, "incomplete_wall_period"
        )
    v, w = np.maximum(
        abs(state.nu),
        np.maximum(
            abs(state.nu + net_box.lower * period.dt), abs(state.nu + net_box.upper * period.dt)
        ),
    )
    qd = float(
        sum(period.jerk_bounds) + (v + shape.radius * w) * drive.parameters.residual_bounds[1]
    )
    from .clearance_budget import body_pose_endpoint_error

    error = body_pose_endpoint_error(state, shape, drive, net_box, period.dt, pose_error_bounds)
    return _fixed_axis_endpoint_certificate(period, qd, reserve, braking, error)
