"""Paper endpoints must distinguish task success from positive safety slack."""

from copy import deepcopy

import pytest

from python_sim.benchmarks.fleet import run_trial
from python_sim.benchmarks.fleet_study import check_physical, shared_instances
from python_sim.benchmarks.paper_a import DEFAULT_PROTOCOL, hard_completion, width_protocol
from python_sim.benchmarks.stage_one import load_config
from tests.method_fixtures import METHOD_FIXTURES


def test_widths_reuse_random_draws_without_changing_the_reference():
    protocol = load_config(DEFAULT_PROTOCOL)
    first = shared_instances(width_protocol(protocol, 1.30))
    second = shared_instances(width_protocol(protocol, 2.40))
    assert len(first) == len(second) == 26
    for (name, seed, a), (other, other_seed, b) in zip(first, second, strict=True):
        assert (name, seed) == (other, other_seed)
        assert a["common"] == b["common"]
        assert a["scenario"]["initial_states"] == b["scenario"]["initial_states"]


@pytest.mark.integration
def test_audited_trace_and_numerical_slack_have_distinct_endpoints():
    protocol = width_protocol(load_config(DEFAULT_PROTOCOL), 1.38)
    config = deepcopy(protocol["base"])
    config["scenario"]["max_time"] = 0.04
    config["method"] = {"name": "full_v3_core", **METHOD_FIXTURES["full_v3_core"]}
    result = run_trial(config)
    assert check_physical(result) == 2
    record = {**result.summary, "success": True}
    assert hard_completion(record)
    record["candidate_maximum_safety_slack"] = 1e-7
    assert record["success"] and not hard_completion(record)
    result.arrays["controls"][0, 0, 0] += 0.1
    with pytest.raises(ValueError, match="differs"):
        check_physical(result)
