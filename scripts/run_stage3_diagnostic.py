#!/usr/bin/env python3
"""Run one real fixed Exp1 diagnostic, retaining original certification failures."""

from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
try:
    import fcntl
except ImportError:
    fcntl = None
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent.parent
MODULE_RELATIVE = "ros2_gazebo_ws/src/distributed_controller/distributed_controller/stage3_diagnostic.py"
MODULE_PATH = ROOT / MODULE_RELATIVE
SPEC = importlib.util.spec_from_file_location("fixed_stage3_diagnostic_policy", MODULE_PATH)
DIAGNOSTIC = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = DIAGNOSTIC
SPEC.loader.exec_module(DIAGNOSTIC)
STOP = False
PACKAGES = ("amr_control_core", "amr_interfaces", "amr_description", "distributed_controller", "warehouse_worlds")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


class NativeTaskCompletion:
    """Distinguish native task completion from arriving at a goal after a fault brake."""

    def __init__(self, policy="report_certification"):
        self.policy = policy
        self.complete_source_ns = None
        self.first_error = None

    def add(self, row):
        epoch = row.get("source_epoch_ns")
        if type(epoch) is not int or epoch < 0:
            return
        if self.complete_source_ns is not None:
            return
        if (row.get("error") or row.get("has_result") is False or
                row.get("fault_reason") == "unsupported_execution_contract") and self.first_error is None:
            self.first_error = {"source_epoch_ns": epoch, "reason": row.get("fault_reason"),
                                "error": row.get("error") or "no_complete_native_control_result"}
        robots = row.get("robots", [])
        if self.policy == "full_zero_tier2" and self.first_error is None:
            tier2 = [i for i, robot in enumerate(robots) if robot.get("tier") == 2]
            rejected = [robot.get("qualification_reason", "") for robot in robots]
            rejected.append(row.get("original_qualification_reason", ""))
            rejected = [reason for reason in rejected if reason]
            if tier2 or any("_not_certified" in reason for reason in rejected) or (
                    robots and row.get("original_candidate_qualified") is False):
                self.first_error = {"source_epoch_ns": epoch, "reason": "full_main_certificate_failure",
                                    "error": "zero_tier2_certified_completion_no_longer_possible",
                                    "tier2_robot_ids": tier2, "qualification_reasons": rejected}
        if (self.complete_source_ns is None and self.first_error is None
                and row.get("mission_complete") is True and row.get("motion_published") is True
                and row.get("brake_published") is False and row.get("command_brake") is False
                and len(robots) == 2 and len(row.get("source_states", [])) == 2
                and all(robot.get("task", {}).get("goal_complete") is True for robot in robots)):
            self.complete_source_ns = epoch

    def result(self):
        return {"native_task_complete": self.complete_source_ns is not None,
                "native_task_completion_source_epoch_ns": self.complete_source_ns,
                "native_task_completion_error": self.first_error}


def preflight():
    """Resolve installed runtime resources and check the selected Gazebo endpoint."""
    if os.environ.get("ROS_DISTRO") != "humble":
        raise ValueError("Source the ROS Humble environment")
    from ament_index_python.packages import get_package_prefix

    prefixes = {
        package: Path(get_package_prefix(package)).resolve(strict=True) for package in PACKAGES
    }
    binaries = {
        "plugin": prefixes["amr_description"] / "lib/libamr_net_drive.so",
        "fleet_node": prefixes["distributed_controller"]
        / "lib/distributed_controller/safety_filter_fleet_native",
        "core": prefixes["amr_control_core"] / "lib/libamr_control_core.so",
    }
    if any(not path.is_file() for path in binaries.values()):
        raise ValueError(
            "The native fleet node, control core and physical plugin must be installed"
        )
    banner = subprocess.run(["gazebo", "--version"], text=True, capture_output=True, timeout=10)
    if (
        banner.returncode not in (0, 255)
        or re.search(r"Gazebo multi-robot simulator, version 11\.[0-9.]+", banner.stdout) is None
    ):
        raise ValueError("The diagnostic requires Gazebo Classic11")
    master = os.environ.get("GAZEBO_MASTER_URI", "http://127.0.0.1:11372")
    match = re.fullmatch(r"http://127\.0\.0\.1:([0-9]+)", master)
    if match is None:
        raise ValueError("Use an independent local Gazebo master endpoint")
    with socket.socket() as probe:
        probe.settimeout(0.2)
        if probe.connect_ex(("127.0.0.1", int(match.group(1)))) == 0:
            raise ValueError("The selected Gazebo master is already in use")
    return {
        "schema_version": 1,
        "scope": DIAGNOSTIC.SCOPE,
        "runtime_packages": {key: str(value) for key, value in prefixes.items()},
        "runtime_binaries": {key: str(value) for key, value in binaries.items()},
        "python": sys.version,
        "python_executable": sys.executable,
        "gazebo_version_stdout": banner.stdout,
        "gazebo_master_uri": master,
        "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
        "cpu_count": os.cpu_count(),
        "diagnostic_execution": True,
    }


class Lines:
    def __init__(self, path):
        self.path, self.offset, self.partial = Path(path), 0, b""
        self.columns = None
        self.identity = None
        self.rows_read = 0

    def read(self, csv_mode=False, max_bytes=1024 * 1024):
        if not self.path.is_file():
            return []
        stat = self.path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if (self.identity is not None and self.identity != identity) or stat.st_size < self.offset:
            raise ValueError("Actual record file changed identity or was truncated")
        self.identity = identity
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            self.partial += stream.read(max_bytes)
            self.offset = stream.tell()
        split = self.partial.split(b"\n")
        self.partial = split.pop()
        rows = []
        for raw in split:
            if not raw.strip():
                continue
            if csv_mode:
                values = next(csv.reader([raw.decode("utf-8")]))
                if self.columns is None:
                    self.columns = values
                    if len(set(values)) != len(values) or "stamp_ns" not in values:
                        raise ValueError("Invalid actual plugin CSV header")
                    continue
                if len(values) != len(self.columns):
                    raise ValueError("Truncated actual physical CSV row")
                rows.append(dict(zip(self.columns, values)))
            else:
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ValueError("Actual JSONL record must be an object")
                rows.append(value)
        self.rows_read += len(rows)
        return rows

    def all_rows(self, csv_mode=False):
        while self.path.is_file() and self.offset < self.path.stat().st_size:
            yield from self.read(csv_mode=csv_mode)

    def status(self):
        return {"file": self.path.name, "present": self.path.is_file(), "bytes_read": self.offset,
            "complete_rows_read": self.rows_read, "trailing_incomplete_bytes": len(self.partial),
            "all_bytes_read": self.path.is_file() and self.offset == self.path.stat().st_size}


def process_table():
    table = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            values = (path / "stat").read_text().rsplit(")", 1)[1].split()
            if values[0] != "Z":
                table[int(path.name)] = {"parent": int(values[1]), "group": int(values[2]), "session": int(values[3]),
                    "birth": int(values[19]), "ticks": int(values[11]) + int(values[12]), "rss_pages": int(values[21]), "threads": int(values[17])}
        except (OSError, ValueError, IndexError):
            continue
    return table


def observe_owned(pid, owned):
    table = process_table()
    root_matches = pid in table and (pid not in owned or owned[pid] == table[pid]["birth"])
    tree, changed = ({pid} if root_matches else set()), True
    while changed:
        before = len(tree)
        tree.update(child for child, row in table.items() if row["parent"] in tree and
            (child not in owned or owned[child] == row["birth"]))
        changed = len(tree) != before
    for child in tree:
        if child in table:
            owned.setdefault(child, table[child]["birth"])
    entries = [row for child, row in table.items() if owned.get(child) == row["birth"]]
    return table, entries


def resource_sample(pid, owned, elapsed, source_ns):
    _, entries = observe_owned(pid, owned)
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            memory[key + "_bytes"] = int(value.split()[0]) * 1024
    return {"elapsed_wall_s": elapsed, "last_common_physics_epoch_ns": source_ns,
        "launch_tree_cpu_s": sum(row["ticks"] for row in entries) / os.sysconf("SC_CLK_TCK"),
        "launch_tree_rss_bytes": sum(row["rss_pages"] for row in entries) * os.sysconf("SC_PAGE_SIZE"),
        "launch_tree_processes": len(entries), "launch_tree_threads": sum(row["threads"] for row in entries),
        "host_load_average": list(os.getloadavg()), **memory}


def record_execution_affinity(owned, measurements):
    """Read actual process/thread masks after exec; keep the observed masks."""
    roles = {"safety_filter_fleet_native": "controller", "gzserver": "other",
             "scenario_node": "other", "telemetry_node": "other", "ros2": "other",
             "spawn_entity.py": "other"}
    for pid in (os.getpid(), *owned):
        process = Path("/proc") / str(pid)
        try:
            args = [Path(os.fsdecode(v)).name for v in (process/"cmdline").read_bytes().split(b"\0") if v]
            executable = next((name for name in args if name in roles), None)
            role = "observer" if pid == os.getpid() else roles.get(executable)
            if role is None: continue
            status = dict(line.split(":", 1) for line in (process/"status").read_text().splitlines() if ":" in line)
            threads = {}
            for task in (process/"task").iterdir():
                lines = (task/"status").read_text().splitlines()
                threads[task.name] = next(line.split(":", 1)[1].strip() for line in lines if line.startswith("Cpus_allowed_list:"))
            environment = dict(os.fsdecode(value).split("=", 1) for value in (process/"environ").read_bytes().split(b"\0") if b"=" in value)
        except (FileNotFoundError, ProcessLookupError):
            continue
        measurements[str(pid)] = {"role": role, "executable": executable or "stage_c_run.py",
            "Cpus_allowed_list": status["Cpus_allowed_list"].strip(), "threads": threads,
            "expected_cpus": os.environ["STAGE_C_"+role.upper()+"_CPUS"],
            "isolation": {key: environment[key] for key in ("ROS_DOMAIN_ID", "GAZEBO_MASTER_URI", "HOME") if key in environment}}


def pause_physics():
    """Pause on a native cycle fault before lifecycle shutdown and log draining."""
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from std_srvs.srv import Empty

    context = Context()
    rclpy.init(args=[], context=context, signal_handler_options=SignalHandlerOptions.NO)
    node = Node("native_fault_pause", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    started = time.monotonic_ns()
    result = {"requested_steady_ns": started, "paused": False}
    try:
        client = node.create_client(Empty, "/pause_physics")
        if not client.wait_for_service(timeout_sec=2):
            result["failure"] = "pause_service_unavailable"
            return result
        future = client.call_async(Empty.Request())
        until = time.monotonic() + 2
        while not future.done() and time.monotonic() < until:
            executor.spin_once(timeout_sec=.05)
        result["paused"] = future.done() and future.result() is not None
        if not result["paused"]:
            future.cancel()
            result["failure"] = "pause_service_timeout"
        result["response_steady_ns"] = time.monotonic_ns()
        return result
    finally:
        executor.remove_node(node)
        node.destroy_node()
        executor.shutdown()
        rclpy.shutdown(context=context)


def quiesce_fleet():
    import rclpy
    from lifecycle_msgs.msg import State, Transition
    from lifecycle_msgs.srv import ChangeState, GetState
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    context = Context()
    rclpy.init(args=[], context=context, signal_handler_options=SignalHandlerOptions.NO)
    node = Node("diagnostic_runner_shutdown", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    change = node.create_client(ChangeState, "/fleet/safety_filter_fleet/change_state")
    state = node.create_client(GetState, "/fleet/safety_filter_fleet/get_state")
    result = {"node": "/fleet/safety_filter_fleet", "inactive_confirmed": False, "deactivation_requests": 0}
    try:
        if not change.wait_for_service(timeout_sec=5) or not state.wait_for_service(timeout_sec=5):
            return result
        until = time.monotonic() + 8
        while time.monotonic() < until:
            query = state.call_async(GetState.Request())
            query_until = min(until, time.monotonic() + 1)
            while not query.done() and time.monotonic() < query_until:
                executor.spin_once(timeout_sec=.05)
            if not query.done():
                query.cancel()
                continue
            if query.result().current_state.id == State.PRIMARY_STATE_INACTIVE:
                result["inactive_confirmed"] = True
                break
            request = ChangeState.Request()
            request.transition.id = Transition.TRANSITION_DEACTIVATE
            future = change.call_async(request)
            result["deactivation_requests"] += 1
            call_until = min(until, time.monotonic() + 1)
            while not future.done() and time.monotonic() < call_until:
                executor.spin_once(timeout_sec=.05)
            if not future.done():
                future.cancel()
        until = time.monotonic() + .5
        while time.monotonic() < until:
            executor.spin_once(timeout_sec=.05)
    finally:
        executor.shutdown()
        executor.remove_node(node)
        node.destroy_node()
        rclpy.shutdown(context=context, uninstall_handlers=False)
    return result


def cleanup_owned(process, owned):
    actions = []
    observe_owned(process.pid, owned)
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        actions.append({"pid": process.pid, "signal": "SIGINT_launch_forwards"})
    until = time.monotonic() + 10
    while time.monotonic() < until:
        table, _ = observe_owned(process.pid, owned)
        if not any(table.get(pid, {}).get("birth") == birth for pid, birth in owned.items()):
            break
        time.sleep(.05)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        table, _ = observe_owned(process.pid, owned)
        for pid, birth in list(owned.items()):
            if table.get(pid, {}).get("birth") == birth:
                try:
                    os.kill(pid, sig)
                    actions.append({"pid": pid, "birth": birth, "signal": signal.Signals(sig).name})
                except ProcessLookupError:
                    pass
        until = time.monotonic() + 1
        while time.monotonic() < until:
            table = process_table()
            if not any(table.get(pid, {}).get("birth") == birth for pid, birth in owned.items()):
                break
            time.sleep(.05)
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    table = process_table()
    remaining = [pid for pid, birth in owned.items() if table.get(pid, {}).get("birth") == birth]
    return {"complete": not remaining, "actions": actions, "remaining_owned_processes": remaining,
            "owned_pid_birth_bindings": {str(pid): birth for pid, birth in owned.items()}}


def _diagnostic_event_identity(row, robot):
    source, sequence = row.get("source_epoch_ns"), row.get("sequence")
    if type(row.get("robot_id")) is not int or row["robot_id"] != robot or \
            type(source) is not int or source < 0 or type(sequence) is not int or sequence <= 0:
        return None
    return source, sequence


def _continuation_box_state(row, robot, audit, prefix):
    if not isinstance(audit, dict):
        return "unavailable" if audit is None else "malformed"
    raw, lower, upper = (audit.get(name) for name in ("issued_raw", prefix + "_lower", prefix + "_upper"))
    count = audit.get("count")
    # The native writer emits count=0, null vectors and false contains flags
    # before a continuation check. Those flags have no raw-box denominator.
    if type(count) is int and count == 0 and raw is None and lower is None and upper is None:
        return "not_checked"
    if count is not None and type(count) is not int:
        return "malformed"
    if any(value is None for value in (raw, lower, upper, count)):
        return "unavailable"
    if row.get("history_event") not in ("diagnostic_model_assumed_continuation", "diagnostic_candidate_retirement"):
        return "unclassified_event"
    identity = _diagnostic_event_identity(row, robot)
    if identity is None or type(audit.get("source_epoch_ns")) is not int or \
            type(audit.get("sequence")) is not int or (audit["source_epoch_ns"], audit["sequence"]) != identity:
        return "invalid_identity"
    if type(count) is not int or count <= robot or type(row.get("fleet_count")) is not int or count != row["fleet_count"]:
        return "malformed"
    def finite_pair(value):
        try:
            return isinstance(value, list) and len(value) == 2 and all(
                type(item) in (int, float) and math.isfinite(item) for item in value)
        except (TypeError, ValueError, OverflowError):
            return False
    contains = audit.get(prefix + "_contains_raw")
    if not all(finite_pair(value) for value in (raw, lower, upper)) or \
            any(lo > hi for lo, hi in zip(lower, upper)) or type(contains) is not bool:
        return "malformed"
    # Retain the native numerical verdict; this accounting adds no tolerance or
    # recomputed membership and grants no actual execution/history authority.
    return "passed" if contains else "rejected"


def actual_record_summary(output, goals=None):
    timing, physics = DIAGNOSTIC.TimingRecords(), DIAGNOSTIC.PhysicsRecords()
    if goals is not None:
        physics.goals = goals
    readers = {}
    def rows(path):
        reader = readers[path.name] = Lines(path)
        yield from reader.all_rows()
    required = ["manifest.json", "telemetry.jsonl"] + [f"amr_{robot}_{suffix}" for robot in (0, 1)
        for suffix in ("physics.csv", "native_control.jsonl", "native_execution.jsonl", "controller_status.json", "execution.jsonl")]
    missing = [name for name in required if not (output / name).is_file()]
    companion_json = {name: read_json(output / name) for name in required if name.endswith(".json") and (output / name).is_file()}
    telemetry = output / "telemetry.jsonl"
    if telemetry.is_file():
        for row in rows(telemetry):
            if row.get("kind") not in ("controller_metrics", "execution_report"):
                timing.add(row)
    physics.task_start(timing.first_source_ns)
    continuation = {}
    for robot in (0, 1):
        path = output / f"amr_{robot}_native_control.jsonl"
        if path.is_file():
            for row in rows(path):
                row["kind"] = "controller_metrics"
                if "robot_id" in row and row["robot_id"] != robot:
                    raise ValueError("Actual native control file robot identity changed")
                row["robot_id"] = robot
                timing.add(row)
            if readers[path.name].partial.strip():
                timing.add({"kind": "controller_metrics", "robot_id": robot, "error": "trailing_incomplete_actual_frame"})
        path = output / f"amr_{robot}_execution.jsonl"
        if path.is_file():
            for row in rows(path):
                row["kind"], row["robot_id"] = "execution_report", robot
                timing.add(row)
        path = output / f"amr_{robot}_native_execution.jsonl"
        if path.is_file():
            counts = Counter({name: 0 for name in ("unexpected_model_assumption_actual_execution_grant",
                "original_input_box_rejected_raw_event_rows", "physical_raw_box_rejected_raw_event_rows",
                "original_input_box_passed_raw_event_rows", "physical_raw_box_passed_raw_event_rows")})
            literal_failures, retirements, event_names = Counter(), Counter(), Counter()
            failure_identities, attempt_signatures = {}, {}
            actual_attempts, model_events, retirement_events = set(), set(), set()
            known_events = {"actual_complete_fleet_hold", "diagnostic_model_assumed_continuation",
                "diagnostic_candidate_retirement", "rejected_execution_evidence", "physical_execution_fault"}
            box_states = {prefix: Counter({name: 0 for name in ("passed", "rejected", "not_checked",
                "unavailable", "malformed", "invalid_identity", "unclassified_event")})
                for prefix in ("original_input_box", "physical_raw_box")}
            for row in rows(path):
                counts["recorded_event_rows"] += 1
                event = row.get("history_event")
                event_names[str(event)] += 1
                if not isinstance(event, str) or event not in known_events:
                    counts["unclassified_history_event_rows"] += 1
                identity = _diagnostic_event_identity(row, robot)
                if identity is None:
                    counts["missing_or_invalid_event_identity_rows"] += 1
                if row.get("history_committed") is False:
                    counts["original_actual_history_not_committed"] += 1
                failure = row.get("original_actual_commit_failure")
                if failure:
                    literal_failures[str(failure)] += 1
                if failure is not None and not isinstance(failure, str):
                    counts["malformed_original_actual_commit_failure_event_rows"] += 1
                if event == "actual_complete_fleet_hold":
                    counts["original_actual_commit_event_rows"] += 1
                    if row.get("original_actual_commit_attempted") is True:
                        counts["original_actual_commit_attempt_event_rows"] += 1
                        if identity is None:
                            counts["unidentified_original_actual_commit_attempt_rows"] += 1
                        else:
                            if identity in actual_attempts:
                                counts["duplicate_original_actual_commit_attempt_rows"] += 1
                            actual_attempts.add(identity)
                            result = row.get("original_actual_commit_result")
                            signature = (type(result).__name__, str(result), type(failure).__name__, str(failure))
                            attempt_signatures.setdefault(identity, set()).add(signature)
                            if isinstance(failure, str) and failure:
                                failure_identities.setdefault(failure, set()).add(identity)
                            elif failure:
                                counts["malformed_original_actual_commit_failure_rows"] += 1
                            if type(row.get("original_actual_commit_result")) is not bool:
                                counts["unknown_original_actual_commit_result_rows"] += 1
                            if row.get("original_actual_commit_result") is False and not failure:
                                counts["original_actual_commit_failed_without_reason_rows"] += 1
                    elif row.get("original_actual_commit_attempted") is False:
                        counts["original_actual_commit_not_attempted_rows"] += 1
                    else:
                        counts["unknown_original_actual_commit_attempt_rows"] += 1
                elif failure:
                    counts["carried_original_actual_commit_failure_event_rows"] += 1
                raw_audit = row.get("diagnostic_continuation")
                audit = raw_audit if isinstance(raw_audit, dict) else {}
                if raw_audit is not None and not isinstance(raw_audit, dict):
                    counts["malformed_diagnostic_continuation_event_rows"] += 1
                if audit.get("model_assumed") is True:
                    counts["model_assumption_event_rows"] += 1
                    if event == "diagnostic_model_assumed_continuation" and identity is not None:
                        model_events.add(identity)
                    if row.get("diagnostic_history_complete") is False:
                        counts["partial_model_history_event_rows"] += 1
                if audit.get("retired") is True:
                    counts["retirement_event_rows"] += 1
                    if event == "diagnostic_candidate_retirement" and identity is not None:
                        retirement_events.add(identity)
                    reason = str(audit.get("retirement_reason", ""))
                    retirements[reason] += 1
                    if "source_gap" in reason or "source_gap" in str(row.get("history_failure_reason", "")):
                        counts["source_gap_retirement_event_rows"] += 1
                if audit.get("actual_execution_committed") is True:
                    counts["unexpected_model_assumption_actual_execution_grant"] += 1
                for prefix in box_states:
                    verdict = audit.get(prefix + "_contains_raw")
                    if type(verdict) is bool:
                        counts["literal_" + prefix + ("_contains_true_event_rows" if verdict else "_contains_false_event_rows")] += 1
                    state = _continuation_box_state(row, robot, raw_audit, prefix)
                    box_states[prefix][state] += 1
                    if state in ("passed", "rejected"):
                        counts[prefix + ("_passed_raw_event_rows" if state == "passed" else "_rejected_raw_event_rows")] += 1
            counts["conflicting_original_actual_commit_identity_count"] = sum(
                len(signatures) > 1 for signatures in attempt_signatures.values())
            continuation[str(robot)] = {"event_counts": dict(counts), "history_event_rows": dict(event_names),
                "literal_original_actual_commit_failures": dict(literal_failures),
                "original_actual_commit_failures": {reason: len(identities) for reason, identities in failure_identities.items()},
                "original_actual_commit_unique_attempt_denominator": len(actual_attempts),
                "model_assumption_unique_event_denominator": len(model_events),
                "retirement_unique_event_denominator": len(retirement_events),
                "raw_box_checks": {prefix: {**dict(states), "checked_denominator": states["passed"] + states["rejected"]}
                    for prefix, states in box_states.items()}, "diagnostic_retirement_reasons": dict(retirements)}
    traces = {robot: Lines(output / f"amr_{robot}_physics.csv") for robot in (0, 1)}
    for reader in traces.values():
        readers[reader.path.name] = reader
    while any(reader.path.is_file() and reader.offset < reader.path.stat().st_size for reader in traces.values()):
        for robot, reader in traces.items():
            physics.add_batch(robot, reader.read(csv_mode=True))
    worker = output / "fleet_native_dmpc_worker.jsonl"
    if worker.is_file():
        for _row in rows(worker):
            pass
    return {"timing": timing.result(), "physical_task": physics.result(), "missing_direct_record_files": missing,
            "required_actual_companion_files": required, "actual_companion_json_records": companion_json,
            "diagnostic_continuation_audit": {"robots": continuation,
                "scope": "literal event/failure rows retained separately; actual hold attempts and failure reasons deduplicated per robot/source/sequence; model/retirement separate; raw verdicts require valid continuation box evidence; no actual authority granted"},
            "direct_record_read_status": {name: reader.status() for name, reader in readers.items()},
            "trailing_incomplete_record_files": [name for name, reader in readers.items() if reader.partial.strip()],
            "timing_source": "every actual per-car C++ native_control frame, shared fleet identity counted once",
            "physics_source": "plugin direct1ms CSV; numeric fields parsed by required type, text columns retained"}


def matching_audits(output):
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    records = {}
    for filename in ("audit_stage3_swept.py", "audit_stage3_run.py", "validate_stage3_physics.py"):
        command = [sys.executable, "-B", str(ROOT / "scripts" / filename), str(output)]
        try:
            with (output / (filename + ".log")).open("x") as stream:
                completed = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=300)
            records[filename] = {"command": command, "returncode": completed.returncode}
        except subprocess.TimeoutExpired:
            records[filename] = {"command": command, "timeout": True}
    return records


def run(args):
    config_path = args.config or ROOT / f"ros2_gazebo_ws/src/distributed_controller/config/exp1_diagnostic_{args.method}.json"
    config_path = config_path.resolve(strict=True)
    config = DIAGNOSTIC.validate_diagnostic_config(read_json(config_path))
    if config["diagnostic"]["method_alias"] != args.method:
        raise ValueError("Method alias and fixed diagnostic configuration disagree")
    output = args.output.resolve()
    result_roots = (ROOT / "results/stage3", ROOT / "results/stage_c",
                    ROOT / "results/stage_d/e1_confirm", ROOT / "results/stage_d/e1_confirm_v2",
                    ROOT / "results/stage_d/e1_confirm_v3", ROOT / "results/stage_d/e1_confirm_v4")
    if not any(root in output.parents for root in result_roots):
        raise ValueError("Use a fresh independent Stage3 diagnostic result directory")
    for ancestor in (output, *output.parents):
        if ancestor in result_roots:
            break
        if any((ancestor / name).exists() for name in ("diagnostic_result.json", "telemetry.jsonl")):
            raise ValueError("Do not write within a previous physical run")
    provenance = preflight()
    lock_path = Path(os.environ.get("STAGE_C_LOCK_FILE", str(ROOT / "ros2_gazebo_ws/.run.lock")))
    with lock_path.open("a+") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "diagnostic_preflight.json", provenance)
        profile_path = output / "source_profile.json"
        write_json(profile_path, config)
        seed = config.get("experiment", {}).get("seed", 3111)
        command = [sys.executable, "/opt/ros/humble/bin/ros2", "launch", "--noninteractive", "warehouse_worlds", "diagnostic_experiments.launch.py",
            "config_file:=" + str(profile_path), "output_dir:=" + str(output), "seed:=" + str(seed)]
        if "STAGE_C_OTHER_CPUS" in os.environ:
            command = ["taskset", "--cpu-list", os.environ["STAGE_C_OTHER_CPUS"], *command]
        write_json(output / "diagnostic_invocation.json", {"command": command, "config_path": str(config_path),
            "recorded_config": str(profile_path), "configuration_version": config["common"].get("configuration_version", 0), "wall_observer_timeout_s": args.wall_timeout_s, "task_horizon_s": 90,
            "diagnostic_execution": True, "headless": True, "started_at_utc": datetime.now(timezone.utc).isoformat()})
        env = os.environ.copy()
        env.update(ROS_LOG_DIR=str(output / "ros_logs"), PYTHONDONTWRITEBYTECODE="1")
        physics, telemetry = DIAGNOSTIC.PhysicsRecords(), Lines(output / "telemetry.jsonl")
        if "stage_c" in config:
            physics.goals = config["scenario"]["goals"]
        lockstep = Lines(output / "lockstep.jsonl")
        completion_policy = "full_zero_tier2" if (("experiment" in config or "stage_c" in config) and
            config.get("stage_c", {}).get("family", "narrow") in ("narrow", "nearwall_main") and
            config["diagnostic"]["method_alias"] == "full") else "report_certification"
        native_completion, native_controls = NativeTaskCompletion(completion_policy), Lines(output / "amr_0_native_control.jsonl")
        require_native_completion = "experiment" in config
        traces = {robot: Lines(output / f"amr_{robot}_physics.csv") for robot in (0, 1)}
        owned, shutdown, audits, affinities = {}, {}, {}, {}
        reason, observer_error = "launch_exit_before_task_endpoint", None
        started = time.monotonic()
        source_anchor_steady_ns = None
        frozen_polls, frozen_wall_s, longest_frozen_wall_s = 0, 0.0, 0.0
        previous_poll_wall, previous_epoch, frozen_since = started, None, None
        with (output / "launch.log").open("x") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            next_resource = 0.0
            try:
                while process.poll() is None:
                    if os.environ.get("STAGE_C_BATCH_STOP") and Path(os.environ["STAGE_C_BATCH_STOP"]).exists():
                        request_stop(signal.SIGTERM, None)
                    elapsed = time.monotonic() - started
                    observe_owned(process.pid, owned)
                    for row in telemetry.read():
                        if row.get("kind") == "observation":
                            physics.task_start(row.get("stamp_ns"))
                            if source_anchor_steady_ns is None:
                                stamps = [plant.get("source_steady_ns") for plant in row.get("plants", [])]
                                if len(stamps) == 2 and all(type(stamp) is int and stamp >= 0 for stamp in stamps) and len(set(stamps)) == 1:
                                    source_anchor_steady_ns = stamps[0]
                    for robot in (0, 1):
                        physics.add_batch(robot, traces[robot].read(csv_mode=True))
                    for row in native_controls.read():
                        native_completion.add(row)
                    if ("stage_c" in config or "experiment" in config) and native_completion.first_error is not None:
                        fault = native_completion.first_error["reason"]
                        reason = ("full_main_certificate_failure" if fault == "full_main_certificate_failure" else
                            "native_execution_contract_failure" if fault == "unsupported_execution_contract" else "native_incomplete_control_result")
                        write_json(output / "native_cycle_failure.json", {**native_completion.first_error,
                            "classification": reason, "detected_steady_ns": time.monotonic_ns(),
                            "physics_pause": pause_physics()})
                        break
                    lockstep_failure = next((row for row in lockstep.read() if row["released"] is False), None)
                    if lockstep_failure is not None:
                        reason = "lockstep_" + lockstep_failure["reason"]
                        break
                    now_wall = time.monotonic()
                    now_epoch = physics.latest[0] if physics.latest else None
                    if now_epoch is not None and now_epoch == previous_epoch:
                        frozen_polls += 1
                        frozen_wall_s += now_wall - previous_poll_wall
                        frozen_since = previous_poll_wall if frozen_since is None else frozen_since
                        longest_frozen_wall_s = max(longest_frozen_wall_s, now_wall - frozen_since)
                    else:
                        frozen_since = None
                    previous_poll_wall, previous_epoch = now_wall, now_epoch
                    if elapsed >= next_resource:
                        if "STAGE_C_OTHER_CPUS" in os.environ:
                            record_execution_affinity(owned, affinities)
                            temporary = output/"execution_affinity.json.tmp"
                            temporary.write_text(json.dumps(affinities, indent=2)+"\n")
                            temporary.replace(output/"execution_affinity.json")
                        with (output / "vm_resources.jsonl").open("a") as stream:
                            json.dump(resource_sample(process.pid, owned, elapsed,
                                physics.latest[0] if physics.latest else None), stream, allow_nan=False)
                            stream.write("\n")
                        next_resource = elapsed + 1
                    if physics.fault:
                        reason = "actual_physical_fault"
                        break
                    if physics.complete_ns is not None:
                        if not require_native_completion or native_completion.complete_source_ns is not None:
                            reason = "actual_original_goal_complete"
                            break
                        if native_completion.first_error is not None:
                            reason = "controller_fault_before_task_completion"
                            break
                    if physics.timeout:
                        reason = "task_timeout_stalled" if physics.stall else "task_timeout"
                        break
                    if STOP:
                        reason = "user_requested_stop"
                        break
                    if elapsed >= args.wall_timeout_s:
                        reason = "wall_observer_timeout"
                        break
                    time.sleep(.05)
            except Exception as error:
                observer_error, reason = str(error), "observer_error"
            finally:
                task_decision = physics.result()
                decision_wall_s = time.monotonic() - started
                decision_steady_ns = time.monotonic_ns()
                try:
                    shutdown = quiesce_fleet()
                except Exception as error:
                    shutdown = {"inactive_confirmed": False, "error": str(error)}
                cleanup = cleanup_owned(process, owned)
                shutdown["cleanup"] = cleanup
                write_json(output / "diagnostic_shutdown.json", shutdown)
        elapsed = time.monotonic() - started
        result = {"schema_version": 1, "scope": DIAGNOSTIC.SCOPE, "diagnostic_execution": True,
            "method": config["method"]["name"], "termination": reason, "observer_error": observer_error,
            "task_decision_before_tail": task_decision, "wall_time_s": elapsed,
            "launch_to_task_decision_wall_s": decision_wall_s, "shutdown_and_cleanup_wall_s": elapsed - decision_wall_s,
            "task_first_common_source_steady_ns": source_anchor_steady_ns,
            "task_decision_steady_ns": decision_steady_ns,
            "observed_frozen_clock": {"unchanged_epoch_polls": frozen_polls, "wall_s": frozen_wall_s,
                "longest_wall_s": longest_frozen_wall_s,
                "scope": "polls with no new common direct physics epoch; includes file publication lag; exact1ms physics wall intervals are separate"},
            "launch_returncode_after_cleanup": process.returncode, "shutdown": shutdown,
            "original_certification_failures_retained": True, "completion_policy": completion_policy,
            "history_or_finite_authority_granted_by_runner": False}
        if affinities:
            result["execution_affinity"] = affinities
        if cleanup["complete"]:
            try:
                result.update(actual_record_summary(output, config["scenario"]["goals"]) if "stage_c" in config else actual_record_summary(output))
                result["physical_task_raw_including_shutdown_tail"] = result["physical_task"]
                result["physical_task"] = task_decision
            except Exception as error:
                result["direct_record_audit_error"] = str(error)
            if args.audit:
                audits = matching_audits(output)
        result["independent_audits"] = audits
        result.update(native_completion.result())
        result["native_task_completion_required"] = require_native_completion
        result["normal_task_complete"] = task_decision["actual_task_complete"] and result["native_task_complete"]
        result["actual_task_complete"] = task_decision["actual_task_complete"]
        result["task_completion_time_s"] = task_decision["completion_time_s"]
        simulation_s = task_decision["elapsed_simulation_s"]
        result["real_time_factor"] = simulation_s / decision_wall_s if simulation_s is not None and decision_wall_s else None
        result["real_time_factor_scope"] = "original task elapsed simulation / launch-to-decision wall time, excludes shutdown and cleanup"
        last_physics_steady = task_decision["task_physics_steady_last_ns"]
        source_wall_s = (last_physics_steady - source_anchor_steady_ns) * 1e-9 if source_anchor_steady_ns is not None and \
            last_physics_steady is not None and last_physics_steady > source_anchor_steady_ns else None
        result["source_to_last_task_physics_wall_s"] = source_wall_s
        result["source_to_last_task_physics_real_time_factor"] = simulation_s / source_wall_s if simulation_s is not None and source_wall_s else None
        write_json(output / "diagnostic_result.json", result)
        return result


def request_stop(_signum, _frame):
    global STOP
    STOP = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=tuple(DIAGNOSTIC.METHODS), default="full")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--audit", action="store_true", help="Run the independent physical audits after cleanup")
    parser.add_argument("--audit-only", action="store_true", help="Audit an existing run without launching experiments")
    parser.add_argument("--wall-timeout-s", type=float, default=3600,
        help="Separate VM wall observer budget; actual task endpoint remains90s simulation")
    args = parser.parse_args()
    if not math.isfinite(args.wall_timeout_s) or args.wall_timeout_s <= 0:
        parser.error("Use a finite positive separate wall observer budget")
    if args.audit_only:
        if args.output is None:
            parser.error("Audit-only requires an existing output directory")
        audits = matching_audits(args.output.resolve())
        print(json.dumps(audits, indent=2))
        return 0 if all(record.get("returncode") == 0 for record in audits.values()) else 1
    if not args.execute:
        print(json.dumps({"scope": DIAGNOSTIC.SCOPE, "diagnostic_execution": True,
            "method": DIAGNOSTIC.METHODS[args.method], "task": DIAGNOSTIC.SCENE, "headless": True,
            "native_executable": "safety_filter_fleet_native", "main_actuator_metadata": True,
            "deadline_statistics_threshold_s": .02, "automatic_batch_execution": False,
            "live_executed": False}, indent=2))
        return 0
    if args.output is None:
        parser.error("Execution requires a new output directory")
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    result = run(args)
    print(json.dumps({key: result.get(key) for key in ("termination", "actual_task_complete", "task_completion_time_s",
        "wall_time_s", "real_time_factor", "timing", "physical_task", "independent_audits")}, indent=2, allow_nan=False))
    complete = result["normal_task_complete"] if result["native_task_completion_required"] else result["actual_task_complete"]
    return 0 if complete and result["termination"] == "actual_original_goal_complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
