"""Analytic jets of all sixteen vertex-pair rows on a frozen unit axis."""

import math

import numpy as np
from numba import njit


@njit(cache=False, nogil=True)
def vertex_rows(poses, halves, qdot, qdrift, qgains, axis, clearance, braking):
    sign = 1.0 if axis @ (poses[1, :2] - poses[0, :2]) >= 0.0 else -1.0
    n = sign * axis
    result = np.empty((16, 9))  # h,hdot,lf2,psi1,D,a_i(2),a_j(2)
    rotated = np.empty((2, 4, 2))
    for body in range(2):
        c, s = math.cos(poses[body, 2]), math.sin(poses[body, 2])
        for k in range(4):
            x = halves[body, 0] * (1 if k & 1 else -1)
            y = halves[body, 1] * (1 if k & 2 else -1)
            rotated[body, k] = np.array([c * x - s * y, s * x + c * y])
    for i in range(4):
        for j in range(4):
            ri, rj = rotated[0, i], rotated[1, j]
            gi = np.array([-n[0], -n[1], n[0] * ri[1] - n[1] * ri[0]])
            gj = np.array([n[0], n[1], -n[0] * rj[1] + n[1] * rj[0]])
            h = n @ (poses[1, :2] + rj - poses[0, :2] - ri) - clearance
            hdot = gi @ qdot[0] + gj @ qdot[1]
            lf2 = (
                gi @ qdrift[0]
                + gj @ qdrift[1]
                + (n @ ri) * qdot[0, 2] ** 2
                - (n @ rj) * qdot[1, 2] ** 2
            )
            a, eta, eps, k2, k1 = braking
            if k1 > 0:
                alpha, prime = k1 * h, k1
            elif h < 0:
                prime = math.sqrt(eta * a / (2 * eps))
                alpha = prime * h
            else:
                alpha = math.sqrt(2 * eta * a) * h / (math.sqrt(h + eps) + math.sqrt(eps))
                prime = math.sqrt(eta * a / (2 * (h + eps)))
            psi1 = hdot + alpha
            result[4 * i + j, :5] = np.array([h, hdot, lf2, psi1, lf2 + prime * hdot + k2 * psi1])
            result[4 * i + j, 5:7] = gi @ qgains[0]
            result[4 * i + j, 7:9] = gj @ qgains[1]
    return result
