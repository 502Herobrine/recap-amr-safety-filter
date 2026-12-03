"""Configuration versions, complete DDS matches and recorder revocation."""

import ctypes
from types import SimpleNamespace

import pytest

from distributed_controller.recorder_contract import (
    MatchedPublisherCount,
    recorder_contract,
    recorder_required_topics,
    recording_readiness,
)


def test_configuration_version_and_run_directory_identify_the_recorder(tmp_path):
    contract = recorder_contract(17, tmp_path / "run", 0.1, required=True)
    assert contract["configuration_version"] == 17
    assert contract["output_directory"] == str(tmp_path / "run")
    assert contract["maximum_declaration_age_s"] == 0.1
    assert contract["minimum_command_readers"] == 2
    second = recorder_contract(17, tmp_path / "other_run", 0.1, required=True)
    assert second["output_directory"] != contract["output_directory"]


def test_every_vehicle_command_and_physics_subscription_is_required_for_declaration(tmp_path):
    contract = recorder_contract(17, tmp_path, 0.1, required=True)
    topics = recorder_required_topics(2)
    assert len(topics) == 14 and len(set(topics)) == 14
    counts = dict.fromkeys(topics, 1)
    identity = "1" * 32
    first = recording_readiness(contract, identity, counts, 10, topics)
    assert first["ready"] and first["kind"] == "recording_readiness"
    for topic in topics:
        disconnected = dict(counts)
        disconnected[topic] = 0
        stopped = recording_readiness(contract, identity, disconnected, 11, topics)
        assert not stopped["ready"] and stopped["publisher_matches"][topic] == 0
    with pytest.raises(ValueError, match="each required subscription"):
        recording_readiness(contract, identity, {topics[0]: 1}, 12, topics)


@pytest.mark.parametrize("invalid", [True, -1, 0.5, float("nan")])
def test_matched_reader_counts_cannot_be_truthy_or_noninteger(tmp_path, invalid):
    contract = recorder_contract(17, tmp_path, 0.1, required=True)
    topics = recorder_required_topics(1)
    counts = dict.fromkeys(topics, 1)
    counts[topics[0]] = invalid
    with pytest.raises(ValueError, match="integer DDS counts"):
        recording_readiness(contract, "2" * 32, counts, 10, topics)


def test_recorder_ids_and_steady_clock_sources_are_explicit(tmp_path):
    contract = recorder_contract(17, tmp_path, 0.1, required=True)
    topics = recorder_required_topics(1)
    counts = dict.fromkeys(topics, 1)
    for invalid in ("", "old-run", "A" * 32):
        with pytest.raises(ValueError, match="UUID"):
            recording_readiness(contract, invalid, counts, 10, topics)
    for invalid in (True, -1, 1.0):
        with pytest.raises(ValueError, match="steady-clock"):
            recording_readiness(contract, "2" * 32, counts, invalid, topics)


class GuardedSubscriptionHandle:
    def __init__(self):
        self.guarded = False

    def __enter__(self):
        self.guarded = True

    def __exit__(self, *_):
        self.guarded = False

    @property
    def pointer(self):
        assert self.guarded, "The subscription pointer must be protected against destruction"
        return 42


def test_humble_match_bridge_uses_native_pointer_under_subscription_lifetime_guard(monkeypatch):
    handle = GuardedSubscriptionHandle()
    calls = []

    def native_count(pointer, result):
        assert handle.guarded and pointer.value == 42
        calls.append(pointer.value)
        ctypes.cast(result, ctypes.POINTER(ctypes.c_size_t)).contents.value = 2
        return 0

    monkeypatch.setattr(ctypes, "CDLL", lambda name: SimpleNamespace(rcl_subscription_get_publisher_count=native_count))
    reader_count = MatchedPublisherCount()
    assert reader_count(SimpleNamespace(handle=handle)) == 2
    assert calls == [42] and not handle.guarded


def test_humble_match_bridge_preserves_native_errors_instead_of_claiming_zero_matches(monkeypatch):
    handle = GuardedSubscriptionHandle()

    def native_error(*_):
        return 102

    monkeypatch.setattr(ctypes, "CDLL", lambda name: SimpleNamespace(rcl_subscription_get_publisher_count=native_error))
    reader_count = MatchedPublisherCount()
    with pytest.raises(RuntimeError, match="RCL return code 102"):
        reader_count(SimpleNamespace(handle=handle))
    assert not handle.guarded
