import math

import numpy as np
import pytest

from python_sim.stats_and_plots import (
    clopper_pearson,
    group_paired_records,
    holm_adjust,
    mcnemar_exact,
    newcombe_paired_difference,
    paired_bootstrap,
    paired_inference,
    wilson_interval,
)

scipy_stats = pytest.importorskip("scipy.stats")


@pytest.mark.parametrize("k,n", [(0, 1), (0, 20), (7, 20), (19, 20), (20, 20), (113, 200)])
def test_clopper_pearson_matches_scipy_exact_interval(k, n):
    expected = scipy_stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    assert clopper_pearson(k, n) == pytest.approx((expected.low, expected.high), abs=1e-10)


@pytest.mark.parametrize("k,n", [(0, 20), (7, 20), (20, 20), (113, 200)])
def test_wilson_matches_scipy(k, n):
    expected = scipy_stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    assert wilson_interval(k, n) == pytest.approx((expected.low, expected.high), abs=1e-12)


def test_mcnemar_exact_is_a_two_sided_binomial_test():
    for b, c in [(0, 0), (5, 0), (10, 3), (7, 7), (1, 30)]:
        result = mcnemar_exact(b, c)
        expected = 1.0 if b + c == 0 else scipy_stats.binomtest(b, b + c, 0.5).pvalue
        assert result["p_value"] == pytest.approx(expected, rel=1e-12)
        assert result["mid_p_value"] <= result["p_value"]


def test_newcombe_reproduces_published_method_10_examples():
    # Newcombe (1998), Statistics in Medicine 17:2635-2650, Table II, method 10.
    first = newcombe_paired_difference(1, 1, 7, 12)
    assert (first["lower"], first["upper"]) == pytest.approx((-0.5069, -0.0256), abs=1e-4)
    second = newcombe_paired_difference(12, 9, 2, 21)
    assert (second["lower"], second["upper"]) == pytest.approx((0.0112, 0.2954), abs=1e-4)
    # Degenerate tables stay inside [-1, 1] and contain the point estimate.
    for table in [(20, 0, 0, 0), (0, 0, 0, 20), (0, 20, 0, 0), (0, 0, 20, 0), (10, 0, 0, 10)]:
        result = newcombe_paired_difference(*table)
        assert -1 <= result["lower"] <= result["estimate"] <= result["upper"] <= 1


def test_paired_bootstrap_is_seeded_and_brackets_constant_difference():
    first, second = np.arange(10.0), np.arange(10.0) - 2
    result = paired_bootstrap(first, second, samples=500, seed=3)
    assert result["lower"] == result["upper"] == result["estimate"] == 2
    random = np.random.default_rng(0).normal(size=40)
    a = paired_bootstrap(random, random * 0.5, samples=1000, seed=1)
    assert a == paired_bootstrap(random, random * 0.5, samples=1000, seed=1)
    assert a["lower"] <= a["estimate"] <= a["upper"]
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 2.0])


def test_holm_adjustment_is_monotone_in_sorted_order():
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([]) == []

def _record(case, method, success, time, horizon=90.0):
    return {
        "case_id": case,
        "seed": None if case == "standard" else int(case[-2:]),
        "method": method,
        "success": success,
        "simulated_time_s": time if success else horizon,
        "horizon_s": horizon,
        "termination": "goals_reached" if success else "stagnation",
    }


def test_paired_inference_keeps_failures_and_rejects_incomplete_pairs():
    records = []
    for index in range(10):
        case = f"seed_{index:02d}"
        records.append(_record(case, "full", True, 20.0 + index))
        records.append(_record(case, "ablation4", index < 3, 25.0 + index))
    summary = paired_inference(records, ("full", "ablation4"), bootstrap_samples=500)
    comparison = summary["comparisons"]["ablation4"]
    assert summary["methods"]["full"]["successes"] == 10
    assert summary["methods"]["ablation4"]["successes"] == 3
    assert comparison["table"] == {
        "both_succeed": 3,
        "reference_only": 7,
        "other_only": 0,
        "neither": 0,
    }
    assert comparison["mcnemar"]["p_value"] == pytest.approx(2 / 2**7)
    assert comparison["success_difference"] == pytest.approx(0.7)
    penalized = summary["methods"]["ablation4"]["penalized_time"]
    assert penalized["max_s"] == 90.0 and penalized["count"] == 10
    assert comparison["joint_success_time_difference"]["pairs"] == 3
    assert summary == paired_inference(records, ("full", "ablation4"), bootstrap_samples=500)
    with pytest.raises(ValueError, match="lacks"):
        paired_inference(records[:-1], ("full", "ablation4"))
    with pytest.raises(ValueError, match="seed"):
        bad = [*records[:-1], _record("seed_09", "ablation4", False, 0)]
        bad[-1]["seed"] = 8
        group_paired_records(bad, ("full", "ablation4"))
    with pytest.raises(ValueError, match="Duplicate"):
        group_paired_records([*records, records[0]], ("full", "ablation4"))


def test_paired_inference_supports_several_comparisons_with_holm():
    records = []
    for index in range(12):
        case = f"seed_{index:02d}"
        records.append(_record(case, "full", True, 20.0))
        records.append(_record(case, "a", index % 2 == 0, 22.0))
        records.append(_record(case, "b", True, 21.0))
    summary = paired_inference(records, ("full", "a", "b"), bootstrap_samples=200)
    p_a = summary["comparisons"]["a"]["mcnemar"]
    p_b = summary["comparisons"]["b"]["mcnemar"]
    assert p_b["p_value"] == 1.0 and p_b["holm_p_value"] == 1.0
    assert p_a["holm_p_value"] == pytest.approx(min(1.0, 2 * p_a["p_value"]))
    assert math.isclose(summary["methods"]["b"]["success_rate"], 1.0)
