"""Sweep tests include collisions that endpoint-only checks would miss."""

import csv
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from distributed_controller.physical_audit import (
    audit_physics,
    interval_lower_bound,
    load_physics,
    pose_envelope,
    resolve_audit_clearance,
    verify_swept_requirement,
)
from physical_trace_fixture import native_fixture

from python_sim.benchmarks.world import rectangle_distance
from python_sim.core.smooth_sat_cbf import Rectangle


def test_sweep_rejects_bodies_swapping_sides_between_safe_endpoints():
    shape = Rectangle()
    first = np.array([[-2, 0, 0], [2, 0, 0]])
    second = -first
    gaps = rectangle_distance(first, second, shape, shape)
    assert np.all(gaps > 0)
    assert interval_lower_bound(gaps, np.array([8.0]))[0] < 0


def test_sweep_keeps_parallel_disjoint_motion_positive():
    assert interval_lower_bound(np.array([0.05, 0.04]), np.array([0.002]))[0] == pytest.approx(
        0.039
    )


def test_tilt_padding_covers_every_projected_collision_box_corner():
    from scipy.spatial.transform import Rotation

    shape = Rectangle()
    for angles in ([0.2, -0.1, 0.8], [0, 0, 1.0], [0.8, 0.5, 0.3]):
        rotation = Rotation.from_euler("xyz", angles)
        trace = np.zeros(2, dtype=[(k, float) for k in "x y z qx qy qz qw".split()])
        for k, value in zip("qx qy qz qw".split(), rotation.as_quat(), strict=True):
            trace[k] = value
        pose, padding, travel = pose_envelope(trace, shape)
        corners = np.array(
            [[x, y, z] for x in [-0.5, 0.5] for y in [-0.3, 0.3] for z in [-0.25, 0.25]]
        )
        projected = rotation.apply(corners)[:, :2]
        flat = Rotation.from_euler("z", pose[0, 2]).apply(corners)[:, :2]
        assert np.max(np.linalg.norm(projected - flat, axis=1)) <= padding[0] + 1e-12
        assert np.max(travel) < 1e-7


def test_missing_physics_epoch_fails_closed(tmp_path):
    path = tmp_path / "physics.csv"
    path.write_text("stamp_ns,x\n1000000,0\n3000000,0\n")
    with pytest.raises(ValueError, match="Missing"):
        load_physics(path)


def test_plugin_main_metadata_literals_preserve_the_original_numeric_trace(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "main_metadata_182_columns.csv"
    original = fixture.read_bytes()
    rows = list(csv.reader(original.decode().splitlines()))
    assert len(rows[0]) == 182
    numeric = load_physics(fixture)
    assert numeric["stamp_ns"].tolist() == [2_000_000, 3_000_000]
    assert numeric["x"].tolist() == [float(row[rows[0].index("x")]) for row in rows[1:]]
    assert numeric["source_actuator_metadata_bound"].tolist() == [0, 0]
    assert "main_metadata_binding_code" not in numeric.dtype.names
    assert fixture.read_bytes() == original

    # The planner configuration version is metadata outside the geometry view.
    extended = tmp_path / "planner_physics.csv"
    with extended.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(rows[0] + ["planner_configuration_version"])
        for row in rows[1:]:
            writer.writerow(row + ["18446744073709551615"])
    replay = load_physics(extended)
    assert replay.dtype.names == numeric.dtype.names
    assert np.array_equal(replay, numeric)


@pytest.mark.parametrize("column,value", [("x", "nan"), ("joint_torque_l", "inf"),
                                          ("unexpected_sensor", "Missing")])
def test_literal_metadata_does_not_hide_nonfinite_numeric_or_unknown_columns(tmp_path, column, value):
    path = tmp_path / "physics.csv"
    path.write_text(f"stamp_ns,main_metadata_binding_code,{column}\n"
                    f"1000000,Missing,{value}\n2000000,Missing,0\n")
    with pytest.raises(ValueError, match="nonfinite"):
        load_physics(path)


def test_duplicate_physical_column_is_rejected(tmp_path):
    path = tmp_path / "physics.csv"
    path.write_text("stamp_ns,x,x\n1000000,0,1\n2000000,0,1\n")
    with pytest.raises(ValueError, match="header"):
        load_physics(path)


def test_a_missing_literal_column_still_makes_a_physical_row_incomplete(tmp_path):
    path = tmp_path / "physics.csv"
    path.write_text("stamp_ns,x,main_metadata_binding_code\n"
                    "1000000,0,Missing\n2000000,0\n")
    with pytest.raises(ValueError, match="Incomplete physical CSV row"):
        load_physics(path)


@pytest.mark.parametrize("kind", ["pair", "wall"])
def test_positive_clearance_below_the_declared_line_is_not_certified(tmp_path, kind):
    directory = tmp_path / "native"
    config = native_fixture(
        directory,
        pair_gap=0.01 if kind == "pair" else 0.04,
        wall_gap=0.01 if kind == "wall" else None,
        samples=2,
    )
    report = audit_physics(directory)
    assert report["strictly_positive"]
    assert not report["required_clearance_passed"]
    assert not report["declared_20mm_clearance_passed"]
    assert report[f"required_{kind}_clearance_passed"] is False
    other = "wall" if kind == "pair" else "pair"
    assert report[f"required_{other}_clearance_passed"] is True
    assert verify_swept_requirement(report, config)["required_clearance_passed"] is False


def test_custom_declared_line_has_its_own_pass_but_not_the_20mm_protocol(tmp_path):
    directory = tmp_path / "native"
    native_fixture(directory, pair_gap=0.018, required=0.015, samples=2)
    report = audit_physics(directory)
    assert report["required_pair_m"] == report["required_wall_m"] == 0.015
    assert report["required_clearance_passed"]
    assert not report["clearance_requirement_is_20mm"]
    assert not report["declared_20mm_clearance_passed"]


@pytest.mark.parametrize(
    "required",
    [np.nextafter(0.020, 0.0), 0.020 - 5e-13, 0.020 + 5e-13, np.nextafter(0.020, np.inf)],
)
def test_nearby_declared_lines_do_not_become_the_exact_20mm_protocol(tmp_path, required):
    directory = tmp_path / "native"
    config = native_fixture(directory, required=float(required), samples=2)
    manifest_bytes = (directory / "manifest.json").read_bytes()
    report = audit_physics(directory)
    assert report["required_pair_m"] == report["required_wall_m"] == required
    assert report["required_clearance_passed"]
    assert not report["clearance_requirement_is_20mm"]
    assert not report["declared_20mm_clearance_passed"]
    assert not verify_swept_requirement(report, config)["declared_20mm_clearance_passed"]
    assert (directory / "manifest.json").read_bytes() == manifest_bytes


def test_legacy_controller_distances_remain_different_diagnostic_lines(tmp_path):
    directory = tmp_path / "native"
    native_fixture(directory, required=None, samples=2)
    report = audit_physics(directory)
    assert report["strictly_positive"]
    assert report["required_pair_m"] == 0.03
    assert report["required_wall_m"] == 0.05
    assert report["clearance_requirement_source"] == "legacy_controller_distances"
    assert not report["clearance_requirement_declared"]
    assert not report["required_clearance_passed"]


@pytest.mark.parametrize("rho", [0.0, 0.005, 0.03])
def test_body_inflation_does_not_move_the_physical_audit_line(tmp_path, rho):
    directory = tmp_path / "native"
    config = native_fixture(directory, rho=rho, samples=2)
    manifest_bytes = (directory / "manifest.json").read_bytes()
    report = audit_physics(directory)
    budget = report["resolved_clearance_budget"]
    assert budget["pair_clearance_m"] == pytest.approx(0.0205 + 2 * rho)
    assert budget["wall_clearance_m"] == pytest.approx(0.0205 + rho)
    assert report["required_pair_m"] == report["required_wall_m"] == 0.02
    assert report["declared_20mm_clearance_passed"]
    assert (directory / "manifest.json").read_bytes() == manifest_bytes
    assert config["common"]["clearance_budget"]["rho_m"] == rho


@pytest.mark.parametrize("bad", ["missing", 0.001, float("nan"), True, 10**400])
def test_frozen_resolved_metadata_is_validated_without_repair(tmp_path, bad):
    directory = tmp_path / "native"
    config = native_fixture(directory, samples=2)
    if bad == "missing":
        config["resolved_clearance_budget"].pop("required_pair_m")
    else:
        config["resolved_clearance_budget"]["required_pair_m"] = bad
    frozen = deepcopy(config)
    with pytest.raises(ValueError, match="resolved_clearance_budget"):
        resolve_audit_clearance(config)
    assert config.keys() == frozen.keys()
    assert config["common"] == frozen["common"]


@pytest.mark.parametrize("mutation", ["wall_missing", "pair_required", "pair_pass"])
def test_explicit_audit_consumers_reject_inconsistent_entity_records(tmp_path, mutation):
    directory = tmp_path / "native"
    config = native_fixture(directory, samples=2)
    report = audit_physics(directory)
    if mutation == "wall_missing":
        report["walls"].pop("1")
    elif mutation == "pair_required":
        report["pairs"]["0,1"]["required_clearance_m"] = 0.001
    else:
        report["pairs"]["0,1"]["meets_required_clearance"] = False
    with pytest.raises(ValueError, match="swept"):
        verify_swept_requirement(report, config)


@pytest.mark.parametrize(
    "gap,required,exit_code", [(0.01, 0.02, 1), (0.018, 0.015, 0), (0.04, None, 1), (0.04, 0.02, 0)]
)
def test_swept_cli_uses_the_declared_requirement_not_positive_gap_or_a_default(
    tmp_path, gap, required, exit_code
):
    directory = tmp_path / "native"
    native_fixture(directory, pair_gap=gap, required=required, samples=2)
    root = Path(__file__).resolve().parents[4]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(root), str(root / "ros2_gazebo_ws/src/distributed_controller")]
    )
    command = subprocess.run(
        [sys.executable, str(root / "scripts/audit_stage3_swept.py"), str(directory)],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert command.returncode == exit_code, command.stderr
    report = json.loads(command.stdout)
    assert report["required_clearance_passed"] is (exit_code == 0)
    assert report["strictly_positive"]
