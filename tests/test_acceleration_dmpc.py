"""Numba's sparse DMPC derivatives against independent CasADi automatic differentiation."""

import casadi as ca
import numpy as np
import pytest

from python_sim import acceleration
from python_sim.baselines.dmpc import DMPCParameters, build_problem
from python_sim.core.smooth_sat_cbf import GeometryParameters

pytestmark = pytest.mark.skipif(not acceleration.ENABLED, reason="Numba backend is disabled")


@pytest.mark.parametrize("layout", [(0, 0, 0), (1, 2, 2), (3, 4, 4)])
def test_sparse_jacobian_and_lagrangian_hessian_match_symbolic_derivatives(layout):
    parameters = DMPCParameters(horizon_steps=4)
    solver, evaluate, _, _, (low, _) = build_problem(
        parameters, (0.5, 0.3), GeometryParameters(), (1.5, 1.0), (-0.1, 0.6, 0.6), *layout
    )
    cache = solver._numba_derivatives
    x, p = ca.SX.sym("x", len(low)), ca.SX.sym("p", evaluate.numel_in(1))
    g, f = evaluate(x, p), solver.get_function("nlp_f")(x, p)
    lf, lg = ca.SX.sym("lf"), ca.SX.sym("lg", g.numel())
    reference_jac = ca.Function("reference_jac", [x, p], [g, ca.jacobian(g, x)])
    reference_hess = ca.Function(
        "reference_hess", [x, p, lf, lg], [ca.triu(ca.hessian(lf * f + ca.dot(lg, g), x)[0])]
    )
    rng = np.random.default_rng(820)
    for _ in range(6):
        state = rng.normal(size=x.numel())
        values = rng.normal(size=p.numel())
        nb, ob, walls = layout
        offset = 4 * parameters.horizon_steps + 6 * parameters.horizon_steps * nb
        for k in range(ob):
            values[offset + 5 * k + 3 : offset + 5 * k + 5] = [0.7, 0.4]
        for k in range(walls):
            values[offset + 5 * ob + 3 * k : offset + 5 * ob + 3 * k + 2] = [0.6, -0.8]
        actual = cache.jacobian(state, values)
        expected = reference_jac(state, values)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(np.array(a), np.array(b), atol=2e-10, rtol=2e-10)
        previous_jets = cache.jets
        np.testing.assert_allclose(
            np.array(cache.values(state, values)), np.array(expected[0]), atol=2e-10, rtol=2e-10
        )
        assert cache.jets is previous_jets
        for _ in range(2):  # multipliers change without changing the primal iterate
            multipliers = rng.normal(size=g.numel())
            actual = cache.hessian(state, values, 0.7, multipliers)
            expected = reference_hess(state, values, 0.7, multipliers)
            np.testing.assert_allclose(np.array(actual), np.array(expected), atol=2e-8, rtol=2e-9)
            assert cache.jets is previous_jets
