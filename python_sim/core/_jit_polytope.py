"""Compiled two-input polygon operations with the reference boundary tolerances."""

import math

import numpy as np
from numba import njit


@njit(cache=False, nogil=True)
def minimum_residual(normals, offsets, control):
    result = math.inf
    for k in range(len(offsets)):
        result = min(result, normals[k] @ control + offsets[k])
    return result


@njit(cache=False, nogil=True)
def clip(polygon, normal, offset):
    count = len(polygon)
    if count == 0:
        return polygon.copy()
    values = np.empty(count)
    magnitude = np.max(np.abs(polygon))
    tolerance = 2e-13 * (1 + abs(offset) + math.sqrt(normal[0] ** 2 + normal[1] ** 2) * magnitude)
    for k in range(count):
        value = polygon[k, 0] * normal[0] + polygon[k, 1] * normal[1] + offset
        values[k] = 0.0 if abs(value) <= tolerance else value
    if np.min(values) >= 0:
        return polygon.copy()
    if np.max(values) < 0:
        return np.empty((0, 2))
    result = np.empty((2 * count, 2))
    size = 0
    for k in range(count):
        after = (k + 1) % count
        vs, ve = values[k], values[after]
        for crossing in (False, True):
            if crossing:
                if not ((vs < 0 <= ve) or (ve < 0 <= vs)):
                    continue
                fraction = vs / (vs - ve)
                x = polygon[k, 0] + fraction * (polygon[after, 0] - polygon[k, 0])
                y = polygon[k, 1] + fraction * (polygon[after, 1] - polygon[k, 1])
            else:
                if vs < 0:
                    continue
                x, y = polygon[k, 0], polygon[k, 1]
            if size == 0 or max(abs(x - result[size - 1, 0]), abs(y - result[size - 1, 1])) > 1e-14:
                result[size, 0], result[size, 1] = x, y
                size += 1
    if (
        size > 1
        and max(abs(result[0, 0] - result[size - 1, 0]), abs(result[0, 1] - result[size - 1, 1]))
        < 1e-14
    ):
        size -= 1
    return result[:size].copy()


@njit(cache=False, nogil=True)
def feasible(polygon, normals, offsets):
    result = polygon.copy()
    for k in range(len(offsets)):
        result = clip(result, normals[k], offsets[k])
        if len(result) == 0:
            break
    return result


@njit(cache=False, nogil=True)
def minimize(polygon, hessian, linear):
    count = len(polygon)
    if count == 0:
        raise ValueError("Cannot optimize over an empty polygon")
    candidates = np.empty((2 * count + 1, 2))
    candidates[:count] = polygon
    size = count
    if count >= 3:
        stationary = np.linalg.solve(hessian, -linear)
        inside = True
        for k in range(count):
            after = (k + 1) % count
            dx, dy = polygon[after, 0] - polygon[k, 0], polygon[after, 1] - polygon[k, 1]
            cross = dx * (stationary[1] - polygon[k, 1]) - dy * (stationary[0] - polygon[k, 0])
            if cross < -1e-13:
                inside = False
        if inside:
            candidates[size] = stationary
            size += 1
    for k in range(count):
        start = polygon[k]
        direction = polygon[(k + 1) % count] - start
        denominator = direction @ hessian @ direction
        if denominator > 0:
            fraction = min(max(-(direction @ (hessian @ start + linear)) / denominator, 0), 1)
            candidates[size] = start + fraction * direction
            size += 1
    best, cost = 0, math.inf
    for k in range(size):
        u = candidates[k]
        quadratic = 0.0
        for i in range(2):
            for j in range(2):
                quadratic += u[i] * hessian[i, j] * u[j]
        current = 0.5 * quadratic + u[0] * linear[0] + u[1] * linear[1]
        if current < cost:
            best, cost = k, current
    return candidates[best].copy()


@njit(cache=False, nogil=True, inline="always")
def hard_cost(control, nominal, metric, normal, offset, penalty, has_clf):
    error = control - nominal
    delta = max(0.0, normal @ control + offset) if has_clf else 0.0
    return 0.5 * (error @ metric @ error) + 0.5 * penalty * delta**2, delta


@njit(cache=False, nogil=True)
def tier_one(
    vertices, normals, offsets, nominal, metric, clf_normal, clf_offset, penalty, has_clf, tolerance
):
    """Original two-piece hard QP, including an unconstrained-optimum certificate.

    A stationary point is returned early only inside the exact input box and
    with every safety residual nonnegative. Boundary cases retain polygon
    clipping and the original feasibility tolerance.
    """
    lower = np.array([np.min(vertices[:, 0]), np.min(vertices[:, 1])])
    upper = np.array([np.max(vertices[:, 0]), np.max(vertices[:, 1])])
    positive = has_clf and clf_normal @ nominal + clf_offset > 0
    hessian, linear = metric.copy(), -metric @ nominal
    if positive:
        hessian += penalty * np.outer(clf_normal, clf_normal)
        linear += penalty * clf_offset * clf_normal
    control = np.linalg.solve(hessian, -linear)
    sign_ok = not has_clf or (
        (clf_normal @ control + clf_offset >= 0)
        if positive
        else (clf_normal @ control + clf_offset <= 0)
    )
    residuals = normals @ control + offsets
    if sign_ok and np.all(control >= lower) and np.all(control <= upper) and np.all(residuals >= 0):
        cost, delta = hard_cost(control, nominal, metric, clf_normal, clf_offset, penalty, has_clf)
        return True, control, residuals, delta, cost
    polygon = feasible(vertices, normals, offsets)
    if not len(polygon):
        return False, control, residuals, 0.0, 0.0
    if not has_clf:
        control = minimize(polygon, metric, -metric @ nominal)
    else:
        best_cost = math.inf
        for positive in (False, True):
            sign = 1.0 if positive else -1.0
            piece = clip(polygon, sign * clf_normal, sign * clf_offset)
            if not len(piece):
                continue
            hessian, linear = metric.copy(), -metric @ nominal
            if positive:
                hessian += penalty * np.outer(clf_normal, clf_normal)
                linear += penalty * clf_offset * clf_normal
            candidate = minimize(piece, hessian, linear)
            cost, _ = hard_cost(candidate, nominal, metric, clf_normal, clf_offset, penalty, True)
            if cost < best_cost:
                control, best_cost = candidate, cost
    for r in range(2):
        control[r] = min(max(control[r], lower[r]), upper[r])
    residuals = normals @ control + offsets
    cost, delta = hard_cost(control, nominal, metric, clf_normal, clf_offset, penalty, has_clf)
    return np.all(residuals >= -tolerance), control, residuals, delta, cost


@njit(cache=False, nogil=True)
def piecewise(
    vertices, normals, offsets, linear_penalty, quadratic_penalty, metric, target, regularization
):
    """Exact line arrangement for both Tier-2 and the single-stage ablation."""
    polygons = [vertices]
    masks = [np.zeros(len(offsets), dtype=np.bool_)]
    for index in range(len(offsets)):
        next_polygons, next_masks = [], []
        normal, offset = normals[index], offsets[index]
        for k in range(len(polygons)):
            polygon, mask = polygons[k], masks[k]
            values = polygon @ normal + offset
            tolerance = 2e-13 * (
                1
                + abs(offset)
                + np.max(np.abs(polygon)) * math.sqrt(normal[0] ** 2 + normal[1] ** 2)
            )
            if np.min(values) >= -tolerance:
                next_polygons.append(polygon)
                next_masks.append(mask)
            elif np.max(values) <= tolerance:
                new_mask = mask.copy()
                new_mask[index] = True
                next_polygons.append(polygon)
                next_masks.append(new_mask)
            else:
                satisfied, violated = clip(polygon, normal, offset), clip(polygon, -normal, -offset)
                if len(satisfied):
                    next_polygons.append(satisfied)
                    next_masks.append(mask)
                if len(violated):
                    new_mask = mask.copy()
                    new_mask[index] = True
                    next_polygons.append(violated)
                    next_masks.append(new_mask)
        polygons, masks = next_polygons, next_masks
    best, best_cost = np.zeros(2), math.inf
    lower = np.array([np.min(vertices[:, 0]), np.min(vertices[:, 1])])
    upper = np.array([np.max(vertices[:, 0]), np.max(vertices[:, 1])])
    for k in range(len(polygons)):
        hessian = regularization * metric
        linear = -regularization * metric @ target
        for j in range(len(offsets)):
            if masks[k][j]:
                for r in range(2):
                    linear[r] += normals[j, r] * (
                        -linear_penalty[j] + quadratic_penalty[j] * offsets[j]
                    )
                    for s in range(2):
                        hessian[r, s] += quadratic_penalty[j] * normals[j, r] * normals[j, s]
        control = minimize(polygons[k], hessian, linear)
        for r in range(2):
            control[r] = min(max(control[r], lower[r]), upper[r])
        error = control - target
        cost = 0.5 * regularization * (error @ metric @ error)
        for j in range(len(offsets)):
            slack = max(0.0, -(normals[j] @ control + offsets[j]))
            cost += linear_penalty[j] * slack + 0.5 * quadratic_penalty[j] * slack**2
        if cost < best_cost:
            best, best_cost = control, cost
    return best, best_cost
