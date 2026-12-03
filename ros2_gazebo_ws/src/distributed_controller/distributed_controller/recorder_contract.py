"""Recorder sessions, configuration versions and matched subscriptions."""

import ctypes
import math
from pathlib import Path

from python_sim.core.types import configuration_version as checked_version


RECORDING_READINESS_TOPIC = "/fleet/recording_readiness"


class MatchedPublisherCount:
    """Read actual RMW matches through Humble's public RCL subscription API.

    Humble exposes the subscription's native pointer under a Destroyable guard,
    but does not wrap rcl_subscription_get_publisher_count in rclpy. Loading and
    typing the existing C API occurs at recorder initialization. No ROS graph
    census is substituted for a matched-reader count.
    """

    def __init__(self):
        self.library = ctypes.CDLL("librcl.so")
        self.function = self.library.rcl_subscription_get_publisher_count
        self.function.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self.function.restype = ctypes.c_int

    def __call__(self, subscription):
        count = ctypes.c_size_t()
        # This is the same lifetime guard used by rclpy's subscription access.
        # RCL owns the structure; this bridge never assumes its memory layout.
        with subscription.handle:
            result = self.function(
                ctypes.c_void_p(subscription.handle.pointer), ctypes.byref(count),
            )
        if result != 0:
            raise RuntimeError(f"rcl_subscription_get_publisher_count failed: RCL return code {result}")
        return count.value


def recorder_required_topics(count):
    if type(count) is not int or count < 1:
        raise ValueError("Recorder fleet count must be a positive integer")
    return [
        f"/amr_{i}/{topic}"
        for i in range(count)
        for topic in (
            "controller_metrics", "execution_metrics", "ground_truth",
            "net_command", "emergency_stop", "execution_report",
        )
    ] + ["/fleet/observation", "/fleet/events"]


def recorder_contract(configuration_version, output_directory, maximum_age_s, *, required):
    if type(required) is not bool:
        raise ValueError("Recorder requirement must be a boolean")
    if not math.isfinite(maximum_age_s) or maximum_age_s <= 0:
        raise ValueError("Recorder declaration uses the original positive source-age bound")
    return {
        "schema_version": 2,
        "required": required,
        "topic": RECORDING_READINESS_TOPIC,
        "configuration_version": checked_version(configuration_version),
        "output_directory": str(Path(output_directory).resolve()),
        "minimum_command_readers": 2,
        "maximum_declaration_age_s": maximum_age_s,
        "publisher_match_api": "rcl_subscription_get_publisher_count",
    }


def recording_readiness(contract, recorder_id, publisher_matches, steady_ns, required_topics):
    if (not isinstance(recorder_id, str) or len(recorder_id) != 32 or
            any(char not in "0123456789abcdef" for char in recorder_id)):
        raise ValueError("Recorder identity must be a fresh lowercase UUID hex string")
    if type(steady_ns) is not int or steady_ns < 0:
        raise ValueError("Recorder declaration requires a nonnegative steady-clock timestamp")
    if set(publisher_matches) != set(required_topics):
        raise ValueError("Recorder declaration must include each required subscription")
    if any(type(count) is not int or count < 0 for count in publisher_matches.values()):
        raise ValueError("Publisher matches must be nonnegative integer DDS counts")
    return {
        "kind": "recording_readiness",
        "schema_version": 2,
        "recorder_id": recorder_id,
        "ready": all(count >= 1 for count in publisher_matches.values()),
        "configuration_version": contract["configuration_version"],
        "output_directory": contract["output_directory"],
        "steady_ns": steady_ns,
        "publisher_matches": dict(publisher_matches),
        "publisher_match_api": contract["publisher_match_api"],
    }
