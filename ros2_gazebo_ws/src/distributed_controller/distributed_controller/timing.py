"""Shared accounting for measured controller work and actual DMPC replans."""

from __future__ import annotations

import math
from numbers import Real

import numpy as np


NATIVE_TIMING_BACKEND = "amr_control_core_cpp17_double"
ONLINE_TIMING_FIELDS = (
    "decode_s", "constraints_s", "qp_s", "filter_s", "publish_s",
    "callback_s", "receipt_to_command_s", "full_online_chain_s",
    "guidance_s", "geometry_s", "responsibility_s", "qualification_s",
)
DMPC_TIMING_FIELDS = (
    "dmpc_single_car_ocp_s", "dmpc_fleet_ocp_sum_s", "dmpc_replan_round_s",
)


def numeric_duration(value) -> float | None:
    """Return finite nonnegative real seconds, excluding booleans and strings.

    Values outside double precision's finite range are unavailable durations.
    Checking the original sign also rejects negative values that would round
    to negative zero when converted to double precision.
    """
    if not isinstance(value, Real) or isinstance(value, bool):
        return None
    try:
        if value < 0:
            return None
        seconds = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _percentiles(values):
    if not values:
        return None
    return dict(zip(
        ("p50", "p95", "p99", "max"),
        np.percentile(values, [50, 95, 99, 100]).tolist(),
        strict=True,
    ))


def dmpc_control_hold_summary(rows, *, expected_dmpc_control_hold_s=None):
    """Account for planner control periods on every actual replan, in seconds.

    Holding and Full/Poly cycles do not supply planner-period samples. Actual
    replans retain missing/invalid periods in the expected denominator. A
    unique values list describes the measured periods without reducing their
    sample count. Millisecond output must remain finite, using the same unit
    conversion check as phase timing; the reported values remain seconds.
    An optional declared period requires exact agreement in double precision.
    Invalid declarations are rejected even for empty or inactive populations.
    """
    expected = None
    if expected_dmpc_control_hold_s is not None:
        expected = numeric_duration(expected_dmpc_control_hold_s)
        if expected is None or expected <= 0 or not math.isfinite(expected * 1000):
            raise ValueError("Expected DMPC control hold must be finite positive real seconds")
    rows = tuple(rows)
    values, invalid = [], []
    expected_samples, missing, inactive, mismatched = 0, 0, 0, 0
    for row in rows:
        mismatch = None
        replan = row.get("dmpc_replanning")
        native = row.get("backend") == NATIVE_TIMING_BACKEND
        if replan is False:
            inactive += 1
            continue
        if replan is not True:
            if not (native or "dmpc_replanning" in row or "dmpc_control_hold_s" in row):
                continue
            reason = "native_replanning_flag_missing_or_malformed" if native else (
                "replanning_flag_missing_or_malformed"
            )
        else:
            expected_samples += 1
            if "dmpc_control_hold_s" not in row:
                missing += 1
                reason = "active_dmpc_control_hold_missing"
            else:
                seconds = numeric_duration(row["dmpc_control_hold_s"])
                if seconds is None or seconds <= 0:
                    reason = "active_dmpc_control_hold_not_finite_positive_seconds"
                elif not math.isfinite(seconds * 1000):
                    reason = "dmpc_control_hold_milliseconds_overflow"
                elif expected is not None and seconds != expected:
                    mismatched += 1
                    reason = "active_dmpc_control_hold_mismatch"
                    mismatch = {
                        "recorded_dmpc_control_hold_s": seconds,
                        "expected_dmpc_control_hold_s": expected,
                    }
                else:
                    values.append(seconds)
                    continue
        invalid.append({
            "cycle_index": row.get("cycle_index"),
            "source_epoch_ns": row.get("source_epoch_ns", row.get("stamp_ns")),
            "reason": reason,
            **(mismatch or {}),
        })
    return {
        "recorded_cycles": len(rows),
        "expected_dmpc_control_hold_s": expected,
        "expected_samples": expected_samples,
        "measured_samples": len(values),
        "inactive_cycles": inactive,
        "missing_fields": missing,
        "mismatched_samples": mismatched,
        "invalid_sample_count": len(invalid),
        "invalid_samples": invalid,
        "valid": not invalid,
        "values_s": sorted(set(values)),
    }


def controller_timing_summary(rows, *, expected_dmpc_control_hold_s=None):
    """Summarize measured milliseconds without counting inactive OCP work.

    Every native row requires all twelve online phase durations and a boolean
    replanning flag, including Full/Poly rows whose flag is false. Missing
    phases on a frame without a result remain missing measurements. OCP work
    is sampled only on an explicitly replanning cycle. A holding cycle may
    provide null or zero; an omitted inactive field is counted as missing.

    Legacy rows with no OCP fields or replanning flag keep their recorded
    callback samples and missing phase counts. They do not create OCP samples.
    Expected samples retain all online cycles and every actual replan, even
    when its duration is missing or invalid. Empty populations have no timing
    percentiles; callers must require samples when applying performance gates.
    Planner-period metadata is separate in dmpc_control_hold_summary; an
    invalid period on an actual replan also invalidates complete accounting.
    When expected_dmpc_control_hold_s is supplied, a differing actual replan
    period invalidates accounting and retains the declared and recorded values.
    The function does not mutate its input and accepts any row iterable.
    """
    rows = tuple(rows)
    phases, counts, valid = {}, {}, True
    replan_count = sum(row.get("dmpc_replanning") is True for row in rows)
    for key in ONLINE_TIMING_FIELDS + DMPC_TIMING_FIELDS:
        values, invalid = [], []
        missing, inactive = 0, 0
        ocp_field = key in DMPC_TIMING_FIELDS
        for row in rows:
            value = row.get(key)
            replan = row.get("dmpc_replanning")
            native = row.get("backend") == NATIVE_TIMING_BACKEND
            field_missing = key not in row
            missing += field_missing
            requires_replan_flag = native or "dmpc_replanning" in row or any(
                field in row for field in DMPC_TIMING_FIELDS
            )
            if ocp_field and requires_replan_flag and type(replan) is not bool:
                reason = "native_replanning_flag_missing_or_malformed" if native else (
                    "replanning_flag_missing_or_malformed"
                )
            elif ocp_field and replan is False:
                inactive += 1
                if value is None or numeric_duration(value) == 0:
                    continue
                reason = "inactive_ocp_has_a_duration"
            elif field_missing:
                if not (native or (ocp_field and replan is True)):
                    continue
                reason = "active_ocp_duration_missing" if ocp_field else "native_online_duration_missing"
            else:
                seconds = numeric_duration(value)
                if seconds is None:
                    reason = "recorded_duration_not_finite_nonnegative_seconds"
                else:
                    milliseconds = seconds * 1000
                    if math.isfinite(milliseconds):
                        values.append(milliseconds)
                        continue
                    reason = "duration_milliseconds_overflow"
            invalid.append({
                "cycle_index": row.get("cycle_index"),
                "source_epoch_ns": row.get("source_epoch_ns", row.get("stamp_ns")),
                "reason": reason,
            })
        phases[key.removesuffix("_s") + "_ms"] = _percentiles(values)
        counts[key] = {
            "recorded_cycles": len(rows),
            "expected_samples": replan_count if ocp_field else len(rows),
            "measured_samples": len(values),
            "inactive_cycles": inactive,
            "missing_fields": missing,
            "invalid_samples": invalid,
        }
        valid &= not invalid
    hold = dmpc_control_hold_summary(
        rows, expected_dmpc_control_hold_s=expected_dmpc_control_hold_s,
    )
    return {
        "phases": phases,
        "sample_counts": counts,
        "dmpc_control_hold_summary": hold,
        "valid": valid and hold["valid"],
    }
