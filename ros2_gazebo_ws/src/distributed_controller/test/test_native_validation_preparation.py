"""Fixed extension preparation keeps invalid tasks inspectable without resizing them."""

import json
from pathlib import Path

import pytest

from distributed_controller.native_validation_preparation import prepare_fixed_extensions

ROOT = Path(__file__).resolve().parents[4]


def test_native_preparation_preserves_original_geometry_horizon_and_capture_budget(tmp_path):
    configs = ROOT / "ros2_gazebo_ws/src/distributed_controller/config"
    before = {name: (configs / f"{name}.json").read_bytes() for name in ("exp3", "exp3_cascade")}
    result = prepare_fixed_extensions(tmp_path / "profiles", repo_root=ROOT)
    for name, profile in result["profiles"].items():
        original = json.loads((configs / f"{name}.json").read_text())
        prepared = json.loads((tmp_path / "profiles" / profile["profile"]).read_text())
        assert prepared["scenario"] == original["scenario"]
        assert prepared["common"]["pocket_budget"] == original["common"]["pocket_budget"]
        assert (configs / f"{name}.json").read_bytes() == before[name]
        assert not profile["ready_for_physical_development"]
        assert "current_version_physical_identification_not_bound" in profile["blocking_reasons"]
        assert not profile["previous_calibration_reused"]
    certificate = result["profiles"]["exp3"]["pocket_certificates"]["0"]
    assert certificate["certified"]
    assert certificate["pass_envelope_clearance_lower_bound_m"] > 0.02
    assert result["profiles"]["exp3"]["original_max_time_s"] == 140.0
    assert result["profiles"]["exp3_cascade"]["original_max_time_s"] == 260.0


def test_native_preparation_saves_insufficient_physical_budget_and_refuses_overwrite(tmp_path):
    report = tmp_path / "identification.json"
    report.write_text(json.dumps({"envelope": {
        "position_m": 0.03, "yaw_rad": 0.026179938779914945,
        "source_to_execution_age_s": 0.16, "stop_overrun": [0.005, 0.001],
        "acceleration": [2.3, 1.7], "velocity": [0.5, 0.2],
    }}) + "\n")
    output = tmp_path / "profiles"
    result = prepare_fixed_extensions(output, identification=report, repo_root=ROOT)
    pocket = result["profiles"]["exp3"]
    assert not pocket["stopping_budget"]["fits_configured_budget"]
    assert "calibrated_two_channel_stopping_allowance_exceeds_original_budget" in pocket["blocking_reasons"]
    assert pocket["stopping_budget"]["required_tolerances"][0] > 0.08
    with pytest.raises(ValueError, match="overwrite"):
        prepare_fixed_extensions(output, identification=report, repo_root=ROOT)
