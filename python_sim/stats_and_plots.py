"""Paired experiment statistics, retaining every failed instance.

``paired_pilot_summary`` is the frozen descriptive interface used by the first
Exp 1 pilots; its output is part of their audited records and is unchanged.
The formal Stage 2 functions below add exact Clopper--Pearson intervals, exact
McNemar tests, Newcombe paired-difference intervals and paired bootstrap
intervals. Every failed run, initial rejection or timeout stays in the sample.
"""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction
from statistics import NormalDist

import numpy as np


def _distribution(values):
    values = np.asarray(values, dtype=float)
    return {
        "count": len(values),
        "values_s": values.tolist(),
        "mean_s": float(values.mean()) if len(values) else None,
        "median_s": float(np.median(values)) if len(values) else None,
        "max_s": float(values.max()) if len(values) else None,
    }


def paired_pilot_summary(records, methods=("full", "disk_hocbf")):
    """Require complete seed pairs; failure time is penalized at that case's horizon."""
    if len(methods) != 2 or len(set(methods)) != 2:
        raise ValueError("Exactly two distinct methods are required")
    cases = {}
    for record in records:
        if record["seed"] is None:
            continue
        key, method = record["case_id"], record["method"]
        if method not in methods or method in cases.setdefault(key, {}):
            raise ValueError("Unknown method or duplicate paired observation")
        cases[key][method] = record
    for pair in cases.values():
        if set(pair) != set(methods) or len({r["seed"] for r in pair.values()}) != 1:
            raise ValueError("Every seed needs one observation for each method")
        if len({r["horizon_s"] for r in pair.values()}) != 1:
            raise ValueError("Paired termination horizons must match")
    result = {"sample_size": len(cases), "case_ids": list(cases), "methods": {}}
    for method in methods:
        rows = [pair[method] for pair in cases.values()]
        successes = [r for r in rows if r["success"]]
        result["methods"][method] = {
            "successes": len(successes),
            "success_rate": len(successes) / len(rows) if rows else None,
            "terminations": dict(Counter(r["termination"] for r in rows)),
            "successful_time": _distribution([r["simulated_time_s"] for r in successes]),
            "all_sample_penalized_time": _distribution(
                [r["simulated_time_s"] if r["success"] else r["horizon_s"] for r in rows]
            ),
        }
    table = {"both_succeed": 0, "first_only": 0, "second_only": 0, "neither": 0}
    for pair in cases.values():
        first, second = (pair[method]["success"] for method in methods)
        table[
            ("both_succeed" if second else "first_only")
            if first
            else ("second_only" if second else "neither")
        ] += 1
    result.update(
        paired_success_table=table,
        method_order=list(methods),
        empirical_success_difference=(table["first_only"] - table["second_only"]) / len(cases)
        if cases
        else None,
        inference="descriptive pilot only; no population confidence or significance claim",
        failure_time_rule="every unsuccessful run receives its full horizon, including initial rejection",
    )
    return result


# ---------------------------------------------------------------------------
# Formal paired inference. Pairing is by shared instance identifier and needs
# one observation per method per instance, with identical inputs/horizons.
# ---------------------------------------------------------------------------


def _binomial_log_pmf(k, n, p):
    if p <= 0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1:
        return 0.0 if k == n else -math.inf
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def _binomial_cdf(k, n, p):
    """P(X <= k) for X ~ Bin(n, p), summed in log space without overflow."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    terms = [_binomial_log_pmf(i, n, p) for i in range(k + 1)]
    top = max(terms)
    if top == -math.inf:
        return 0.0
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


def _bisect(function, target, *, increasing, tolerance=1e-14):
    lower, upper = 0.0, 1.0
    while upper - lower > tolerance:
        middle = 0.5 * (lower + upper)
        if (function(middle) < target) == increasing:
            lower = middle
        else:
            upper = middle
    return 0.5 * (lower + upper)


def _check_count(successes, trials):
    if type(successes) is not int or type(trials) is not int or not 0 <= successes <= trials:
        raise ValueError("Binomial counts must be integers with 0 <= k <= n")


def clopper_pearson(successes, trials, alpha=0.05):
    """Exact two-sided (1 - alpha) Clopper--Pearson interval."""
    _check_count(successes, trials)
    if trials == 0:
        return (0.0, 1.0)
    k, n, tail = successes, trials, alpha / 2
    lower = (
        0.0
        if k == 0
        else _bisect(lambda p: 1.0 - _binomial_cdf(k - 1, n, p), tail, increasing=True)
    )
    upper = 1.0 if k == n else _bisect(lambda p: _binomial_cdf(k, n, p), tail, increasing=False)
    return (lower, upper)


def wilson_interval(successes, trials, alpha=0.05):
    """Wilson score interval without continuity correction."""
    _check_count(successes, trials)
    if trials == 0:
        return (0.0, 1.0)
    z = NormalDist().inv_cdf(1 - alpha / 2)
    n, p = trials, successes / trials
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    lower = 0.0 if successes == 0 else max(0.0, centre - half)
    upper = 1.0 if successes == n else min(1.0, centre + half)
    return (lower, upper)


def mcnemar_exact(first_only, second_only):
    """Exact conditional two-sided McNemar p-value, with the mid-p variant."""
    for value in (first_only, second_only):
        _check_count(0, value)
    m = first_only + second_only
    if m == 0:
        return {"discordant_pairs": 0, "p_value": 1.0, "mid_p_value": 1.0}
    small, total = min(first_only, second_only), 2**m
    tail = Fraction(sum(math.comb(m, i) for i in range(small + 1)), total)
    point = Fraction(math.comb(m, small), total)
    return {
        "discordant_pairs": m,
        "p_value": float(min(Fraction(1), 2 * tail)),
        "mid_p_value": float(min(Fraction(1), 2 * tail - point)),
    }


def newcombe_paired_difference(both, first_only, second_only, neither, alpha=0.05):
    """Newcombe (1998) method 10 interval for p_first - p_second.

    Wilson limits are used for both marginals. The correlation estimate uses
    Newcombe's numerator max(AD - BC - N/2, 0) when AD - BC > 0, keeps negative
    values unchanged, and is zero when a marginal total is empty.
    """
    a, b, c, d = both, first_only, second_only, neither
    for value in (a, b, c, d):
        _check_count(0, value)
    n = a + b + c + d
    if n == 0:
        raise ValueError("A paired difference needs at least one pair")
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson_interval(a + b, n, alpha)
    l2, u2 = wilson_interval(a + c, n, alpha)
    numerator = a * d - b * c
    if numerator > 0:
        numerator = max(numerator - n / 2, 0.0)
    marginals = (a + b) * (c + d) * (a + c) * (b + d)
    phi = numerator / math.sqrt(marginals) if marginals > 0 else 0.0
    lower_width = math.sqrt(
        max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    )
    upper_width = math.sqrt(
        max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    )
    estimate = p1 - p2
    return {
        "estimate": estimate,
        "lower": max(-1.0, estimate - lower_width),
        "upper": min(1.0, estimate + upper_width),
        "phi": phi,
    }


def paired_bootstrap(first, second, *, samples=20000, seed=0, alpha=0.05):
    """Paired percentile interval for mean(first) - mean(second)."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 1 or not len(first):
        raise ValueError("Bootstrap needs two equal-length nonempty paired samples")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Bootstrap values must be finite")
    if type(samples) is not int or samples < 100:
        raise ValueError("Use at least 100 bootstrap resamples")
    rng, differences = np.random.default_rng(seed), first - second
    draws = np.empty(samples)
    for start in range(0, samples, 2000):
        stop = min(samples, start + 2000)
        index = rng.integers(0, len(first), size=(stop - start, len(first)))
        draws[start:stop] = differences[index].mean(axis=1)
    lower, upper = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {
        "estimate": float(differences.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "pairs": int(len(first)),
        "samples": samples,
        "seed": seed,
    }


def time_statistics(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"count": 0}
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    return {
        "count": int(len(values)),
        "mean_s": float(values.mean()),
        "median_s": float(median),
        "q25_s": float(q25),
        "q75_s": float(q75),
        "min_s": float(values.min()),
        "max_s": float(values.max()),
    }


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, returned in the original order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def group_paired_records(records, methods):
    """Group one protocol's records by case, checking methods, seed and horizon.

    Runners generate shared inputs once; saved-result readers compare the
    effective configurations before passing records to this statistics layer.
    """
    methods = tuple(methods)
    if len(methods) < 2 or len(set(methods)) != len(methods):
        raise ValueError("At least two distinct methods are required")
    cases = {}
    for record in records:
        if record["method"] not in methods:
            continue
        group = cases.setdefault(record["case_id"], {})
        if record["method"] in group:
            raise ValueError(f"Duplicate observation for {record['case_id']}/{record['method']}")
        group[record["method"]] = record
    for key, group in cases.items():
        if set(group) != set(methods):
            raise ValueError(f"Instance {key} lacks a paired method observation")
        for field in ("horizon_s", "seed"):
            if len({repr(r.get(field)) for r in group.values()}) != 1:
                raise ValueError(f"Paired observations differ in {field} for {key}")
    return cases


def paired_inference(
    records,
    methods,
    *,
    reference=None,
    alpha=0.05,
    bootstrap_samples=20000,
    seed=20261109,
    penalty_factor=1.0,
):
    """Per-method exact intervals and reference-versus-other paired inference.

    Unsuccessful observations receive ``penalty_factor * horizon_s`` in the
    censored all-sample time; success-conditional time uses successes only.
    McNemar p-values are also Holm-adjusted across all reference comparisons.
    """
    methods = tuple(methods)
    reference = methods[0] if reference is None else reference
    if reference not in methods:
        raise ValueError("Reference method must be one of the compared methods")
    if not math.isfinite(penalty_factor) or penalty_factor < 1:
        raise ValueError("Failure penalty must be at least the common horizon")
    cases = group_paired_records(records, methods)
    keys = sorted(cases)
    if not keys:
        raise ValueError("No paired instances")
    success = {m: np.array([bool(cases[k][m]["success"]) for k in keys]) for m in methods}
    times = {m: np.array([float(cases[k][m]["simulated_time_s"]) for k in keys]) for m in methods}
    horizon = np.array([float(cases[k][reference]["horizon_s"]) for k in keys])
    penalized = {m: np.where(success[m], times[m], penalty_factor * horizon) for m in methods}
    result = {
        "sample_size": len(keys),
        "case_ids": keys,
        "alpha": alpha,
        "reference": reference,
        "failure_penalty": f"{penalty_factor:g} x horizon for each unsuccessful observation",
        "bootstrap": {"samples": bootstrap_samples, "seed": seed, "type": "paired percentile"},
        "methods": {},
        "comparisons": {},
    }
    for m in methods:
        k, n = int(success[m].sum()), len(keys)
        terminations = Counter(cases[key][m].get("termination", "unknown") for key in keys)
        result["methods"][m] = {
            "successes": k,
            "trials": n,
            "success_rate": k / n,
            "clopper_pearson": list(clopper_pearson(k, n, alpha)),
            "wilson": list(wilson_interval(k, n, alpha)),
            "terminations": dict(sorted(terminations.items())),
            "success_conditional_time": time_statistics(times[m][success[m]]),
            "penalized_time": time_statistics(penalized[m]),
        }
    others = [m for m in methods if m != reference]
    for offset, other in enumerate(others, start=1):
        first, second = success[reference], success[other]
        table = {
            "both_succeed": int(np.sum(first & second)),
            "reference_only": int(np.sum(first & ~second)),
            "other_only": int(np.sum(~first & second)),
            "neither": int(np.sum(~first & ~second)),
        }
        joint, stream = first & second, seed + 1000 * offset
        result["comparisons"][other] = {
            "table": table,
            "success_difference": (table["reference_only"] - table["other_only"]) / len(keys),
            "mcnemar": mcnemar_exact(table["reference_only"], table["other_only"]),
            "newcombe": newcombe_paired_difference(*table.values(), alpha=alpha),
            "bootstrap_success_difference": paired_bootstrap(
                first, second, samples=bootstrap_samples, seed=stream, alpha=alpha
            ),
            "penalized_time_difference": paired_bootstrap(
                penalized[reference],
                penalized[other],
                samples=bootstrap_samples,
                seed=stream + 1,
                alpha=alpha,
            ),
            "joint_success_time_difference": paired_bootstrap(
                times[reference][joint],
                times[other][joint],
                samples=bootstrap_samples,
                seed=stream + 2,
                alpha=alpha,
            )
            if joint.any()
            else None,
            "direction": f"{reference} minus {other}; negative time difference favours {reference}",
        }
    adjusted = holm_adjust([result["comparisons"][m]["mcnemar"]["p_value"] for m in others])
    for other, value in zip(others, adjusted, strict=True):
        result["comparisons"][other]["mcnemar"]["holm_p_value"] = value
    return result
