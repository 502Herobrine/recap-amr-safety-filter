"""Configuration tests only; generated fixtures are not physical evidence."""

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
REPOSITORY = Path(__file__).resolve().parents[4]
MODULE = PACKAGE / "distributed_controller/motor_calibration_profiles.py"
SPEC = importlib.util.spec_from_file_location("C01_profiles_under_test", MODULE)
PROFILES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROFILES)
PLAN = REPOSITORY / "results/stage3/native_20261119/motor_memory_adapter_design_read_v1/probe_plan.json"
MAIN = PACKAGE / "config/exp1.json"


def test_fixed_matrix_has_seventy_two_holds_per_phase():
    matrix = PROFILES.all_profiles()
    assert len(matrix) == 144
    assert len({p["id"] for p in matrix}) == 144
    assert Counter(p["phase"] for p in matrix) == {"fit": 72, "confirm": 72}
    groups = Counter((p["phase"], p["seed"], p["active_robot_id"]) for p in matrix)
    assert len(groups) == 12
    assert set(groups.values()) == {12}
    assert all(p["hold_count"] == 1 and p["preconditioning_holds"] == 0 for p in matrix)


def test_new_confirmation_schedule_preserves_all_cells_and_fit_profiles():
    original = PROFILES.all_profiles()
    matrix = PROFILES.all_profiles(confirmation_seeds=(5111, 5112, 5113))
    assert [p for p in matrix if p["phase"] == "fit"] == [p for p in original if p["phase"] == "fit"]
    assert Counter(p["seed"] for p in matrix if p["phase"] == "confirm") == {5111: 24, 5112: 24, 5113: 24}
    for seeds in ((3111, 5112, 5113), (5111, 5111, 5113), (True, 5112, 5113), (5111, 5112)):
        with pytest.raises(ValueError, match="distinct declared seeds"):
            PROFILES.all_profiles(confirmation_seeds=seeds)


def test_single_profile_preserves_seed_geometry_limits_and_false_authorities(tmp_path):
    original = MAIN.read_bytes()
    first = PROFILES.all_profiles()[0]
    output = tmp_path / "prepared"
    manifest = PROFILES.prepare_profiles(PLAN, MAIN, output, profile_id=first["id"])
    config = json.loads((output / first["id"] / "config.json").read_text())
    assert manifest["prepared_profiles"] == 1
    assert config["seed"] == config["gazebo_seed"] == 3111
    assert config["world"] == {"x_min": -4.0, "x_max": 4.0, "width": 1.38}
    assert config["shape"] == {"half_length": 0.5, "half_width": 0.3}
    assert config["placement"][0] == [-3.0, 0.0, 0.0, 0.0, 0.0]
    assert config["limits"]["hold_s"] == config["limits"]["online_deadline_s"] == 0.02
    assert config["limits"]["watchdog_s"] == 0.12
    assert config["limits"]["precondition_timeout_s"] == 3.0
    assert config["limits"]["outer_wall_timeout_s"] == 180.0
    assert config["physical_model"]["wheel_effort_limit_nm"] == [20.0, 20.0]
    assert config["original_main_task_identity"]["max_time"] == 90.0
    assert config["original_main_task_identity"]["used_by_calibration"] is False
    for name in ("independent_gain_supported", "pointwise_supported", "finite_supported",
                 "main_task_acceptance", "candidate_installed", "C02_C05_implemented", "C06_full_matrix_confirmed"):
        assert config[name] is False
    assert MAIN.read_bytes() == original


def test_existing_output_is_never_overwritten(tmp_path):
    output = tmp_path / "prepared"
    profile = PROFILES.all_profiles()[0]["id"]
    PROFILES.prepare_profiles(PLAN, MAIN, output, profile_id=profile)
    original = (output / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        PROFILES.prepare_profiles(PLAN, MAIN, output, profile_id=profile)
    assert (output / "manifest.json").read_bytes() == original


def test_changed_physical_plan_is_rejected(tmp_path):
    plan = tmp_path / "changed_plan.json"
    changed = json.loads(PLAN.read_text())
    changed["preserved_parameters"]["motor_time_constant_s"] = 0.03
    plan.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Unsupported physical/calibration protocol"):
        PROFILES.prepare_profiles(plan, MAIN, tmp_path / "prepared")
    assert not (tmp_path / "prepared").exists()


def test_changed_main_geometry_is_rejected_before_output(tmp_path):
    main = json.loads(MAIN.read_text())
    main["scenario"]["world"]["width"] = 1.4
    path = tmp_path / "main.json"
    path.write_text(json.dumps(main))
    with pytest.raises(ValueError, match="main task physical geometry"):
        PROFILES.prepare_profiles(PLAN, path, tmp_path / "prepared")
    assert not (tmp_path / "prepared").exists()


def test_confirmation_is_blocked_without_all_separate_fit_evidence(tmp_path):
    with pytest.raises(ValueError, match="frozen C01 phase model"):
        PROFILES.prepare_profiles(PLAN, MAIN, tmp_path / "missing", phase="confirm")
    path = tmp_path / "sparse_model.json"
    path.write_text(json.dumps({"scope": "C01_phase_identity_freeze_v1", "plant_model_version": 1,
        "fit_evidence": [], "independent_gain_supported": False, "pointwise_supported": False,
        "finite_supported": False}))
    with pytest.raises(ValueError, match="all72 separately audited fit profiles"):
        PROFILES.prepare_profiles(PLAN, MAIN, tmp_path / "sparse", phase="confirm", frozen_model=path)
    assert not (tmp_path / "missing").exists()
    assert not (tmp_path / "sparse").exists()
