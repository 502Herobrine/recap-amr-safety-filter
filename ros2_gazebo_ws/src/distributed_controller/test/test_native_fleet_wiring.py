"""Planner metadata uses explicit identifiers and remains JSON serializable."""

import importlib.util
import json
from pathlib import Path


def test_metadata_records_keep_configuration_version_json_serializable():
    path = Path(__file__).resolve().parents[1] / "distributed_controller/main_metadata_records.py"
    spec = importlib.util.spec_from_file_location("metadata_records_test", path)
    records = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(records)

    class Message:
        planner_configuration_version = 7
        planner_identity_schema_version = 2
        diagnostic_execution = True
        original_qualified = False
        diagnostic_original20ms_gate_passed = False
        diagnostic_source20ms_missed = True

    report = records.report_metadata_record(Message())
    assert report["planner_configuration_version"] == 7
    assert report["planner_identity_schema_version"] == 2
    assert report["diagnostic_source20ms_missed"] is True
    assert report["diagnostic_original20ms_gate_passed"] is False
    assert report["original_qualified"] is False
    json.dumps(report, allow_nan=False)
