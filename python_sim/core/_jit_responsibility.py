"""Full-real responsibility intervals; strict arithmetic shared by JIT kernels."""

import math

from numba import njit


@njit(cache=False, nogil=True)
def interval_endpoints(ci, cj, drift):
    if drift < 0.0:
        return 1.0 + cj / drift, -ci / drift
    if drift > 0.0:
        return -ci / drift, 1.0 + cj / drift
    if min(ci, cj) >= 0.0:
        return -math.inf, math.inf
    return 1.0, -1.0
