"""CasADi sparse callback adapters for Numba DMPC derivatives, with exact iterate caching."""

import casadi as ca
import numpy as np

from ._jit_mpc import constraint_jets, lagrangian_hessian


def lookup(sparsity):
    result = np.full(sparsity.shape, -1, dtype=np.int64)
    rows, columns = sparsity.get_triplet()
    for k, (i, j) in enumerate(zip(rows, columns, strict=True)):
        result[i, j] = k
    return result


class SparseCallback(ca.Callback):
    def __init__(self, name, inputs, outputs, evaluate):
        ca.Callback.__init__(self)
        self.inputs, self.outputs, self.evaluate = inputs, outputs, evaluate
        self.construct(name, {})

    def get_n_in(self):
        return len(self.inputs)

    def get_n_out(self):
        return len(self.outputs)

    def get_sparsity_in(self, i):
        return self.inputs[i]

    def get_sparsity_out(self, i):
        return self.outputs[i]

    def eval(self, args):
        values = self.evaluate([np.asarray(a).ravel() for a in args])
        return [ca.DM(s, v) for s, v in zip(self.outputs, values, strict=True)]

    def has_eval_buffer(self):
        return True

    def eval_buffer(self, args, results):
        """Use CasADi's structural-nonzero buffers without allocating input DMs.

        Older CasADi releases use ``eval`` above. Inputs here are views owned
        by the caller; DerivativeCache copies only the exact cache keys, never
        retains a view that IPOPT can overwrite on its next evaluation.
        """
        values = self.evaluate([np.frombuffer(a, dtype=np.float64) for a in args])
        for buffer, value in zip(results, values, strict=True):
            if buffer is not None:  # IPOPT can request only the Jacobian, omitting g.
                np.frombuffer(buffer, dtype=np.float64)[:] = value
        return 0


class DerivativeCache:
    def __init__(
        self,
        x,
        p,
        cost,
        g,
        parameters,
        halves,
        geometry,
        neighbors,
        obstacles,
        walls,
        nodes,
        weights,
    ):
        self.last_x = self.last_p = self.jets = None
        jac = ca.jacobian(g, x)
        lf, lg = ca.SX.sym("lam_f"), ca.SX.sym("lam_g", g.numel())
        hessian = ca.triu(ca.hessian(lf * cost + ca.dot(lg, g), x)[0])
        self.jac_sparsity, self.hess_sparsity = jac.sparsity(), hessian.sparsity()
        jac_lookup, hess_lookup = lookup(self.jac_sparsity), lookup(self.hess_sparsity)
        steps = parameters.horizon_steps
        self.indices = np.full((g.numel(), 28), -1, dtype=np.int64)
        groups = neighbors + obstacles + walls
        for k in range(steps):
            local = [
                *(5 * k + i for i in range(5)),
                5 * (steps + 1) + 2 * k,
                5 * (steps + 1) + 2 * k + 1,
            ]
            mapping = [hess_lookup[a, b] for i, a in enumerate(local) for b in local[i:]]
            self.indices[5 * k : 5 * k + 2] = mapping
            node = list(range(5 * (k + 1), 5 * (k + 1) + 3))
            node_mapping = [hess_lookup[a, b] for i, a in enumerate(node) for b in node[i:]]
            for group in range(groups):
                row = 5 * steps + group * 2 * steps + 2 * k
                self.indices[row] = mapping
                self.indices[row + 1, :6] = node_mapping
        self.arguments = (
            steps,
            parameters.planning_step,
            np.asarray(halves),
            np.array(
                [
                    geometry.epsilon_d,
                    geometry.epsilon_s,
                    geometry.kappa,
                    geometry.pair_clearance,
                    geometry.wall_clearance,
                ]
            ),
            neighbors,
            obstacles,
            walls,
            nodes,
            weights,
            np.array(
                [
                    parameters.position_weight,
                    parameters.heading_weight,
                    parameters.speed_weight,
                    parameters.terminal_weight,
                    parameters.acceleration_weight,
                    parameters.angular_acceleration_weight,
                ]
            ),
            jac_lookup,
            hess_lookup,
            self.jac_sparsity.nnz(),
            self.hess_sparsity.nnz(),
        )
        inputs = [x.sparsity(), p.sparsity()]
        self.values = SparseCallback("amr_numba_g", inputs, [g.sparsity()], self.eval_values)
        self.jacobian = SparseCallback(
            "amr_numba_jac_g", inputs, [g.sparsity(), self.jac_sparsity], self.eval_jac
        )
        self.hessian = SparseCallback(
            "amr_numba_hess_l",
            inputs + [lf.sparsity(), lg.sparsity()],
            [self.hess_sparsity],
            self.eval_hess,
        )

    def at(self, x, p):
        if (
            self.jets is None
            or not np.array_equal(x, self.last_x)
            or not np.array_equal(p, self.last_p)
        ):
            self.jets = constraint_jets(x, p, *self.arguments)
            self.last_x, self.last_p = x.copy(), p.copy()
        return self.jets

    def eval_jac(self, args):
        return self.at(*args)[:2]

    def eval_values(self, args):
        return self.at(*args)[:1]

    def eval_hess(self, args):
        x, p, lf, lg = args
        _, _, local_hessians, objective = self.at(x, p)
        return [lagrangian_hessian(local_hessians, objective, self.indices, lf[0], lg)]
