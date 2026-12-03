"""Strict IEEE float64 helpers; no fastmath or loss of subnormal values."""

import math

from numba import njit


@njit(cache=False, nogil=True, inline="always")
def rounded_exp(value):
    """Avoid libm's slow underflow path only where the rounded result is zero.

    The smallest positive float64 is 2**-1074. Under round-to-nearest,
    exp(x) rounds to zero below -1075*log(2), approximately -745.13322.
    The conservative -746 cutoff leaves that transition and EVERY positive
    subnormal to libm; this is not a numerical weight truncation tolerance.
    """
    return 0.0 if value < -746.0 else math.exp(value)
