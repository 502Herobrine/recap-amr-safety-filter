"""Two-tier convex QP specialized to the two differential-drive inputs.

Tier 1 eliminates the soft CLF variable analytically, then minimizes the two
quadratic pieces over the hard feasible polygon. Tier 2 eliminates each slack
as max(0,-A u-b), partitions the input box by the residual lines, and minimizes
the quadratic on every cell. This gives a global optimum without an external
solver's infeasibility exception, including zero-width stop/hold boxes.

The tiers are lexicographic (never pay safety slack while Tier 1 is feasible).
Within Tier 2 the weighted objective is exactly appendix 7.2; its individual
safety families are not claimed to have infinite lexicographic weight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from python_sim import acceleration

from ._constraint_rows import row_arrays, row_families, row_labels
from ._polytope import clip_polygon, feasible_polygon, minimize_quadratic
from .types import AffineConstraint, CLFConstraint, InputBox, finite_vector


@dataclass(frozen=True)
class QPParameters:
    control_weights: tuple[float, float] = (1.0, 0.3)
    clf_penalty: float = 2.0
    safety_weight: float = 100.0
    parallel_weight: float = 10.0
    slack_quadratic: float = 10.0
    brake_regularization: float = 0.001
    feasibility_tolerance: float = 1e-9

    def __post_init__(self):
        weights = finite_vector(self.control_weights, 2, "control_weights")
        values = [v for k, v in vars(self).items() if k != "control_weights"]
        if np.any(weights <= 0) or not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("QP weights and tolerances must be finite and strictly positive")


@dataclass(frozen=True)
class QPResult:
    control: np.ndarray
    tier: int
    safety_slack: np.ndarray
    residuals: np.ndarray
    clf_slack: float
    objective: float
    labels: tuple[str, ...]
    status: str = "optimal"

    @property
    def maximum_slack(self) -> float:
        return float(np.max(self.safety_slack, initial=0))


class LexicographicQP:
    def __init__(self, parameters: QPParameters = QPParameters()):
        self.parameters = parameters
        self.metric = np.diag(np.asarray(parameters.control_weights, dtype=float))

    def _hard_optimum(self, nominal, polygon, clf):
        if clf is None:
            return minimize_quadratic(polygon, self.metric, -self.metric @ nominal)
        candidates = []
        # The free CLF slack minimizes to max(0, LfV+LgV*u+cV).
        for positive in (False, True):
            sign = 1 if positive else -1
            piece = clip_polygon(polygon, sign * clf.normal, sign * clf.offset)
            if not len(piece):
                continue
            hessian = self.metric.copy()
            linear = -self.metric @ nominal
            if positive:
                hessian += self.parameters.clf_penalty * np.outer(clf.normal, clf.normal)
                linear += self.parameters.clf_penalty * clf.offset * clf.normal
            candidates.append(minimize_quadratic(piece, hessian, linear))
        return min(candidates, key=lambda u: self._hard_cost(u, nominal, clf))

    def _hard_cost(self, control, nominal, clf):
        error = control - nominal
        delta = max(0, clf.normal @ control + clf.offset) if clf is not None else 0.0
        return float(
            0.5 * error @ self.metric @ error + 0.5 * self.parameters.clf_penalty * delta**2
        )

    def _fallback(self, box, normals, offsets, weights, brake):
        if acceleration.ENABLED:
            from ._jit_polytope import piecewise

            return piecewise(
                box.vertices(),
                normals,
                offsets,
                weights,
                np.full(len(offsets), self.parameters.slack_quadratic),
                self.metric,
                brake,
                self.parameters.brake_regularization,
            )
        # A line arrangement has O(m^2) cells in 2D, not 2^m slack combinations.
        cells: list[tuple[np.ndarray, list[int]]] = [(box.vertices(), [])]
        for index, (normal, offset) in enumerate(zip(normals, offsets, strict=True)):
            next_cells = []
            for polygon, active in cells:
                values = polygon @ normal + offset
                tol = 2e-13 * (1 + abs(offset) + np.max(abs(polygon)) * np.linalg.norm(normal))
                if np.min(values) >= -tol:
                    next_cells.append((polygon, active))
                elif np.max(values) <= tol:
                    next_cells.append((polygon, active + [index]))
                else:
                    satisfied = clip_polygon(polygon, normal, offset)
                    violated = clip_polygon(polygon, -normal, -offset)
                    if len(satisfied):
                        next_cells.append((satisfied, active))
                    if len(violated):
                        next_cells.append((violated, active + [index]))
            cells = next_cells
        best, best_cost = None, math.inf
        p = self.parameters
        for polygon, active in cells:
            hessian = p.brake_regularization * self.metric.copy()
            linear = -p.brake_regularization * self.metric @ brake
            if active:
                a, b = normals[active], offsets[active]
                hessian += p.slack_quadratic * a.T @ a
                linear += a.T @ (-weights[active] + p.slack_quadratic * b)
            control = box.clip(minimize_quadratic(polygon, hessian, linear))
            slack = np.maximum(0, -(normals @ control + offsets))
            error = control - brake
            cost = float(
                weights @ slack
                + 0.5 * p.slack_quadratic * (slack @ slack)
                + 0.5 * p.brake_regularization * (error @ self.metric @ error)
            )
            if cost < best_cost:
                best, best_cost = control, cost
        return best, best_cost

    def solve(
        self,
        nominal,
        box: InputBox,
        constraints: list[AffineConstraint],
        *,
        clf: CLFConstraint | None = None,
        brake=None,
    ) -> QPResult:
        nominal = finite_vector(nominal, 2, "nominal")
        brake = box.clip(np.zeros(2) if brake is None else finite_vector(brake, 2, "brake"))
        normals, offsets = row_arrays(constraints)
        labels = row_labels(constraints)
        if acceleration.ENABLED:
            from ._jit_polytope import tier_one

            valid, control, residuals, delta, cost = tier_one(
                box.vertices(),
                normals,
                offsets,
                nominal,
                self.metric,
                np.zeros(2) if clf is None else clf.normal,
                0.0 if clf is None else clf.offset,
                self.parameters.clf_penalty,
                clf is not None,
                self.parameters.feasibility_tolerance,
            )
            if valid:
                return QPResult(
                    control, 1, np.zeros(len(constraints)), residuals, float(delta), cost, labels
                )
        else:
            polygon = feasible_polygon(box, constraints)
            if len(polygon):
                control = box.clip(self._hard_optimum(nominal, polygon, clf))
                residuals = normals @ control + offsets
                if np.min(residuals, initial=0) >= -self.parameters.feasibility_tolerance:
                    delta = max(0, clf.normal @ control + clf.offset) if clf is not None else 0.0
                    return QPResult(
                        control,
                        1,
                        np.zeros(len(constraints)),
                        residuals,
                        float(delta),
                        self._hard_cost(control, nominal, clf),
                        labels,
                    )
        weights = np.array(
            [
                self.parameters.parallel_weight
                if family == "parallel"
                else self.parameters.safety_weight
                for family in row_families(constraints)
            ]
        )
        control, cost = self._fallback(box, normals, offsets, weights, brake)
        residuals = normals @ control + offsets
        slack = np.maximum(0, -residuals)
        delta = max(0, clf.normal @ control + clf.offset) if clf is not None else 0.0
        return QPResult(control, 2, slack, residuals, float(delta), cost, labels)


class SingleStagePenaltyQP(LexicographicQP):
    """Ablation-6: one QP with finite quadratic slack penalties (counterexample C5).

    Every safety row r(u) >= 0 is priced by rho/2*max(0,-r(u))**2 and the CLF
    keeps its finite penalty. The solve reports Tier 1 only when the optimum
    happens to satisfy every row, so finite-penalty violations stay visible.
    """

    def __init__(self, parameters: QPParameters = QPParameters(), penalty: float = 1e6):
        if not math.isfinite(penalty) or penalty <= 0:
            raise ValueError("Single-stage penalty must be finite and positive")
        super().__init__(parameters)
        self.penalty = float(penalty)

    def solve(self, nominal, box, constraints, *, clf=None, brake=None):
        nominal = finite_vector(nominal, 2, "nominal")
        normals, offsets = row_arrays(constraints)
        rows = [
            (normal, offset, self.penalty) for normal, offset in zip(normals, offsets, strict=True)
        ]
        if clf is not None:  # delta = max(0, normal@u + offset) is the same hinge form
            rows.append((-clf.normal, -float(clf.offset), self.parameters.clf_penalty))
        if acceleration.ENABLED:
            from ._jit_polytope import piecewise

            a = np.array([row[0] for row in rows]).reshape(-1, 2)
            b = np.array([row[1] for row in rows])
            weights = np.array([row[2] for row in rows])
            best, cost = piecewise(
                box.vertices(), a, b, np.zeros(len(rows)), weights, self.metric, nominal, 1.0
            )
            residuals = normals @ best + offsets
            slack = np.maximum(0, -residuals)
            delta = max(0, clf.normal @ best + clf.offset) if clf is not None else 0.0
            tier = 1 if np.max(slack, initial=0) <= self.parameters.feasibility_tolerance else 2
            return QPResult(
                best,
                tier,
                slack,
                residuals,
                float(delta),
                cost,
                tuple(row.label for row in constraints),
                "penalty",
            )
        cells = [(box.vertices(), ())]
        for index, (normal, offset, _) in enumerate(rows):
            next_cells = []
            for polygon, active in cells:
                values = polygon @ normal + offset
                tol = 2e-13 * (1 + abs(offset) + np.max(abs(polygon)) * np.linalg.norm(normal))
                if np.min(values) >= -tol:
                    next_cells.append((polygon, active))
                elif np.max(values) <= tol:
                    next_cells.append((polygon, (*active, index)))
                else:
                    satisfied = clip_polygon(polygon, normal, offset)
                    violated = clip_polygon(polygon, -normal, -offset)
                    if len(satisfied):
                        next_cells.append((satisfied, active))
                    if len(violated):
                        next_cells.append((violated, (*active, index)))
            cells = next_cells
        best, best_cost = None, math.inf
        for polygon, active in cells:
            hessian = self.metric.copy()
            linear = -self.metric @ nominal
            for index in active:
                normal, offset, weight = rows[index]
                hessian += weight * np.outer(normal, normal)
                linear += weight * offset * normal
            control = box.clip(minimize_quadratic(polygon, hessian, linear))
            error = control - nominal
            cost = 0.5 * error @ self.metric @ error
            for normal, offset, weight in rows:
                cost += 0.5 * weight * max(0.0, -(normal @ control + offset)) ** 2
            if cost < best_cost:
                best, best_cost = control, float(cost)
        residuals = normals @ best + offsets
        slack = np.maximum(0, -residuals)
        delta = max(0, clf.normal @ best + clf.offset) if clf is not None else 0.0
        tier = 1 if np.max(slack, initial=0) <= self.parameters.feasibility_tolerance else 2
        labels = tuple(row.label for row in constraints)
        return QPResult(best, tier, slack, residuals, float(delta), best_cost, labels, "penalty")
