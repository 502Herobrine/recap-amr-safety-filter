"""Physical model comparison uses parameters and versions, not file hashes."""

import sys
from types import SimpleNamespace

import pytest
from distributed_controller import motor_calibration_physical_identity as identity

XML = '<robot name="amr_0"><link name="base_link"><inertial><mass value="50.2"/></inertial></link><gazebo><plugin name="net_drive"><motor_time_constant>0.02</motor_time_constant><calibration_only>true</calibration_only></plugin></gazebo></robot>'


@pytest.mark.parametrize("changed", [XML.replace("50.2", "51.0"), XML.replace("0.02", "0.03")])
def test_physical_parameter_changes_are_distinct(changed):
    assert identity.canonical_physical_tree(XML.encode()) != identity.canonical_physical_tree(changed.encode())


def test_transport_metadata_does_not_change_the_physical_tree():
    changed = XML.replace("<calibration_only>true", "<calibration_only>false")
    assert identity.canonical_physical_tree(XML.encode()) == identity.canonical_physical_tree(changed.encode())


def test_model_version_mismatch_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "xacro", SimpleNamespace())
    config = {"plant_model_version": 1, "physical_model": {}, "shape": {}}
    manifest = {"plant_model_version": 2, "physical_declaration": {"plant_model_version": 2}}
    result = identity.validate_physical_identity(tmp_path, manifest, config)
    assert not result["passed"] and result["authority_granted"] is False
