"""Exp 4 driver: per-cell protocols, instances shared across groups, run/audit/analyze."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from python_sim.benchmarks import exp4, fleet
from python_sim.benchmarks.fleet_study import (
    expand_protocol,
    shared_instances,
    trial_configuration,
)
from tests.method_fixtures import METHOD_FIXTURES

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "exp4.json"


def instances(config, family, scale, group):
    return shared_instances(expand_protocol(exp4.study_protocol(config, family, scale, group)))


def test_declared_cells_share_their_seeded_instances_across_groups():
    config = exp4.load_config(CONFIG)
    assert exp4.cells(config)[:2] == [("random", 4), ("adversarial", 4)]
    assert exp4.cells(config)[-1] == ("adversarial", 8)
    config["groups"]["other"] = ["ablation4"]
    for family, scale in (("random", 4), ("adversarial", 8)):
        first = instances(config, family, scale, "framework")
        second = instances(config, family, scale, "other")
        seeds = config["families"][family]
        assert [c[0] for c in first] == [
            f"seed_{s:04d}"
            for s in range(seeds["first_seed"], seeds["first_seed"] + seeds["seed_count"])
        ]
        assert [c[2] for c in first] == [c[2] for c in second]
        assert all(len(c[2]["scenario"]["initial_states"]) == scale for c in first)
        assert all(case[2] != previous[2] for i, case in enumerate(first) for previous in first[:i])
        configuration = fleet.setup(trial_configuration(first[0][2], "full", METHOD_FIXTURES))[0]
        assert configuration["scenario"]["trace"] == "compact"


def test_configuration_errors_are_rejected(tmp_path):
    base = exp4.load_config(CONFIG)
    for change in (
        lambda c: c["families"].update(corridor={"first_seed": 0, "seed_count": 1}),
        lambda c: c["families"]["random"].update(seed_count=-1),
        lambda c: c.update(scales=[4, 4]),
        lambda c: c.update(scales=[1]),
        lambda c: c["groups"].update(again=["full"]),
        lambda c: c["groups"].update(empty=[]),
    ):
        config = deepcopy(base)
        change(config)
        path = tmp_path / "invalid.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError):
            exp4.load_config(path)
    with pytest.raises(ValueError, match="Undeclared"):
        exp4.cells(base, scales=[5])


def test_tiny_benchmark_saves_completed_trials_and_pairs_groups(tmp_path):
    config = exp4.load_config(CONFIG)
    config["scenario"]["max_time"] = 0.1
    config.update(
        scales=[4],
        families={"random": {"first_seed": 3, "seed_count": 2}},
        groups={"framework": ["full", "full_unguarded"], "other": ["ablation4"]},
        bootstrap_samples=200,
        bootstrap_seed=731,
    )
    path = tmp_path / "exp4.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "exp4"
    exp4.run(path, output, "framework", workers=2, progress=None)
    summary = json.loads((output / "random_n04_framework" / "summary.json").read_text())
    assert summary["inference"]["bootstrap"] == {
        "samples": 200,
        "seed": 731,
        "type": "paired percentile",
    }
    exp4.run(path, output, "other", workers=2, progress=None)  # a one-method study
    assert exp4.study_state(output / "random_n04_framework") == "complete"
    exp4.run(path, output, "framework", workers=2, progress=None)  # kept, not rerun
    analysis = exp4.analyze(path, output)
    cell = analysis["cells"]["random_n04"]
    assert cell["methods"] == ["full", "full_unguarded", "ablation4"]
    assert set(cell["inference"]) == {"full", "full_unguarded"}
    assert cell["inference"]["full"]["sample_size"] == 2
    assert all(row["trials"] == 2 for row in cell["per_method"].values())
    assert json.loads((output / "analysis.json").read_text(encoding="utf-8")) == json.loads(
        json.dumps(analysis)
    )
    (output / "random_n04_other" / "manifest.json").unlink()
    with pytest.raises(ValueError, match="interrupted"):
        exp4.run(path, output, "other", workers=2, progress=None)
