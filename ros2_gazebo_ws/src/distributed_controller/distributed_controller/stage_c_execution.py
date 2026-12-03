"""Process isolation, CPU allocation and scheduling for the Stage C test bench."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[4]
EXPERIMENT_PROCESSES = {"gzserver", "gzclient", "ros2", "safety_filter_fleet_native", "scenario_node", "telemetry_node", "spawn_entity.py"}


def save(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def trip(path, value):
    """Publish the first complete stop record atomically across slots."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        temporary = Path(stream.name)
    try:
        os.link(temporary, path)
    except FileExistsError:
        pass
    finally:
        temporary.unlink()


def cpu_layout(n_slots, available=None):
    available = sorted(os.sched_getaffinity(0) if available is None else available)
    if n_slots < 1 or len(available) < (5 if n_slots == 1 else 3 * n_slots):
        raise ValueError("Each slot needs separate controller, observer and other CPUs; serial needs five CPUs")
    base, extra = divmod(len(available), n_slots)
    layout, offset = [], 0
    for slot in range(n_slots):
        count = base + (slot < extra)
        cpus = available[offset:offset + count]
        offset += count
        controller_count = observer_count = 2 if count >= 5 else 1
        controller = cpus[:controller_count]
        observer = cpus[controller_count:controller_count + observer_count]
        other = cpus[controller_count + observer_count:]
        layout.append({"slot": slot, "cpus": cpus, "controller": controller, "observer": observer, "other": other})
    return layout


def slot_environment(slot, directory, stop_file, batch_key):
    paths = {"HOME": directory / "home", "TMPDIR": directory / "tmp",
             "XDG_CACHE_HOME": directory / "cache", "XDG_CONFIG_HOME": directory / "config",
             "GAZEBO_LOG_PATH": directory / "home/.gazebo/log", "ROS_LOG_DIR": directory / "ros_logs"}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({key: str(path) for key, path in paths.items()})
    env.update(TMP=env["TMPDIR"], TEMP=env["TMPDIR"],
        ROS_DOMAIN_ID=str(90 + slot["slot"]), GAZEBO_MASTER_URI=f"http://127.0.0.1:{11380 + slot['slot']}",
        STAGE_C_SLOT_ROOT=str(directory), STAGE_C_LOCK_FILE=str(directory / "run.lock"),
        STAGE_C_BATCH_STOP=str(stop_file), STAGE_C_UNIT_PREFIX=f"{batch_key}-s{slot['slot']}")
    env.update({"STAGE_C_" + role.upper() + "_CPUS": ",".join(map(str, slot[role]))
                for role in ("controller", "observer", "other")})
    return env


def _proc_state_and_ppid(proc_root, pid):
    fields = (proc_root / str(pid) / "stat").read_bytes().rsplit(b")", 1)[1].split()
    return fields[0].decode("ascii"), int(fields[1])


def _is_descendant(proc_root, pid, ancestor_pid):
    seen = set()
    current = pid
    while current > 1 and current not in seen:
        if current == ancestor_pid:
            return True
        seen.add(current)
        try:
            _, current = _proc_state_and_ppid(proc_root, current)
        except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
            return False
    return False


def _is_argcomplete(tokens):
    return any(Path(token).name in ("register-python-argcomplete", "register-python-argcomplete3")
               for token in tokens[:2])


def no_children(slot_root=None):
    scope = os.environ.get("STAGE_C_SLOT_ROOT", "") if slot_root is None else str(slot_root)
    proc_root = Path("/proc")
    found = []
    for process in proc_root.glob("[0-9]*"):
        try:
            state, _ = _proc_state_and_ppid(proc_root, int(process.name))
            if state == "Z":
                continue
            tokens = [os.fsdecode(arg) for arg in (process / "cmdline").read_bytes().split(b"\0") if arg]
            if not tokens or _is_argcomplete(tokens):
                continue
            if not any(Path(token).name in EXPERIMENT_PROCESSES for token in tokens):
                continue
            if scope and ("STAGE_C_SLOT_ROOT=" + scope).encode() not in (process / "environ").read_bytes().split(b"\0"):
                continue
        except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
            continue
        found.append(int(process.name))
    if found:
        raise RuntimeError(f"Residual experiment processes in {scope or 'global scope'}: {found}")


def resource_sample():
    memory = {line.split(":", 1)[0]: int(line.split()[1]) * 1024
              for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith(("MemTotal:", "MemAvailable:"))}
    return {"mem_total_bytes": memory["MemTotal"], "mem_available_bytes": memory["MemAvailable"],
            "disk_free_bytes": shutil.disk_usage(ROOT).free}


def cgroup_snapshot(path):
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[1].lstrip("/")
    value = {key: (group / key).read_text().strip() for key in ("memory.max", "memory.swap.max", "memory.peak")}
    value["cgroup"] = str(group)
    save(path, value)


def exclusive_workloads(output, *, proc_root=Path("/proc"), self_pid=None, batch_prefix=None):
    """List other experiment, test and statistics jobs during serial timing."""
    coordinator_pid = os.getpid() if self_pid is None else self_pid
    unit_prefix = f"stagec-{coordinator_pid}-s" if batch_prefix is None else batch_prefix
    slot_prefix = b"STAGE_C_SLOT_ROOT=" + os.fsencode(str(output) + "/")
    conflicts = []
    for process in proc_root.glob("[0-9]*"):
        pid = int(process.name)
        if pid == coordinator_pid:
            continue
        try:
            state, _ = _proc_state_and_ppid(proc_root, pid)
            if state == "Z":
                continue
            tokens = [os.fsdecode(arg) for arg in (process / "cmdline").read_bytes().split(b"\0") if arg]
            if not tokens or _is_argcomplete(tokens):
                continue
            environment = (process / "environ").read_bytes().split(b"\0")
            cgroup_bytes = (process / "cgroup").read_bytes() if (process / "cgroup").exists() else b""
        except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
            continue
        own_slot = (
            any(value.startswith(slot_prefix) for value in environment)
            or (bool(unit_prefix) and os.fsencode(unit_prefix) in cgroup_bytes)
            or _is_descendant(proc_root, pid, coordinator_pid)
        )
        if own_slot:
            continue
        names = {Path(token).name for token in tokens}
        if names & (EXPERIMENT_PROCESSES | {"pytest", "ctest", "stage_c_pilot_statistics.py"}) or any(
            name.endswith(".py") and ("statistic" in name or name.startswith("analyze_")) for name in names):
            conflicts.append({"pid": pid, "arguments": tokens})
    return conflicts


def run_parallel(output, profiles, tasks, n_slots, **options):
    affinity = os.sched_getaffinity(0)
    try:
        return _run_parallel(output, profiles, tasks, n_slots, **options)
    finally:
        os.sched_setaffinity(0, affinity)


def _run_parallel(output, profiles, tasks, n_slots, *, stage="pilot", protocol_path=None, binding=None, layout=None, stop_file=None):
    from .stage_c_confirmation import preserve_attempt, task_complete
    no_children(slot_root="")
    layout = cpu_layout(n_slots) if layout is None else layout
    assigned = {cpu for slot in layout for cpu in slot["cpus"]}
    if not assigned <= os.sched_getaffinity(0):
        raise ValueError("The frozen CPU layout is unavailable on this platform")
    output.mkdir(parents=True, exist_ok=True)
    stop_file = output / "STOP.json" if stop_file is None else Path(stop_file)
    if stop_file.exists():
        return 2
    plan = {"n_slots": n_slots, "layout": layout, "tasks": tasks, "profiles": profiles,
            "controller_memory_max_MiB": 1536, "offline_memory_max_MiB": 2560, "memory_swap_max_MiB": 0}
    if binding is not None:
        plan.update(stage=stage, inputs=binding)
    plan_path = output / "execution_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Preserve this batch: the existing slot plan differs")
    save(plan_path, plan)
    directories = [output / "slots" / f"slot_{slot['slot']}" for slot in layout]
    if binding is None:
        completed = {path.name.removesuffix("_summary.json") for directory in directories
                     for path in directory.glob("*_summary.json")
                     if path.with_name(path.name.removesuffix("_summary.json") + "_archives.jsonl").exists()}
    else:
        completed = {name for name in tasks if any(task_complete(directory, name, binding) for directory in directories)}
        for name in tasks:
            if name not in completed:
                preserve_attempt(output, name)
                for directory in directories:
                    if directory.exists():
                        preserve_attempt(directory, name)
    pending = queue.Queue()
    for name in tasks:
        if name not in completed:
            pending.put_nowait(name)
    os.sched_setaffinity(0, {cpu for slot in layout for cpu in slot["other"]})
    environments = [slot_environment(slot, directory, stop_file, f"stagec-{os.getpid()}")
                    for slot, directory in zip(layout, directories)]
    for env in environments:
        env["STAGE_C_BATCH_STAGE"] = stage
    save(output / "slot_environments.json", [{key: env[key] for key in (
        "HOME", "TMPDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "GAZEBO_LOG_PATH", "ROS_LOG_DIR",
        "ROS_DOMAIN_ID", "GAZEBO_MASTER_URI", "STAGE_C_LOCK_FILE", "STAGE_C_SLOT_ROOT",
        "STAGE_C_CONTROLLER_CPUS", "STAGE_C_OBSERVER_CPUS", "STAGE_C_OTHER_CPUS")}
        for env in environments])
    previous_commands = output / "task_commands.json"
    active, commands, signalled = {}, json.loads(previous_commands.read_text()) if previous_commands.exists() else [], set()
    command_count_before = len(commands)
    mutex = threading.Lock()
    started = time.monotonic()

    def worker(slot):
        directory, env = directories[slot], environments[slot]
        while not stop_file.exists():
            try:
                name = pending.get_nowait()
            except queue.Empty:
                break
            with mutex:
                active[slot] = name
            command = ["taskset", "--cpu-list", env["STAGE_C_OTHER_CPUS"], "bash", "scripts/run_stage_c.sh", stage, "--profiles", *profiles,
                       "--names", name, "--output-root", str(directory)]
            if binding is not None:
                command.extend(["--protocol", str(protocol_path), "--protocol-digest", binding["protocol_digest"], "--seed-digest", binding["seed_digest"]])
            begin = time.monotonic()
            with (output / (name + "_slot.log")).open("x") as log:
                rc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            record = {"task": name, "slot": slot, "exit_code": rc, "wall_s": time.monotonic() - begin,
                      "command": command, "directory": str(directory)}
            if binding is not None and rc == 0 and not task_complete(directory, name, binding):
                trip(stop_file, {"task": name, "reason": "confirmation_checkpoint_missing_or_invalid"})
            with mutex:
                commands.append(record)
                active.pop(slot)
                save(output / "task_commands.json", commands)
            print(json.dumps({key: record[key] for key in ("task", "slot", "exit_code", "wall_s")}), flush=True)
            if rc and not stop_file.exists():
                trip(stop_file, {"task": name, "reason": "worker_pipeline_failed", "exit_code": rc})

    def stop_active():
        with mutex:
            running = list(active.items())
        for slot, name in running:
            affinity = directories[slot] / "runs" / name / "execution_affinity.json"
            if affinity.exists():
                for pid, value in json.loads(affinity.read_text()).items():
                    if value["role"] == "observer" and int(pid) not in signalled:
                        try:
                            os.kill(int(pid), signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        signalled.add(int(pid))

    initial = resource_sample()
    if stage == "confirm-timing" and (conflicts := exclusive_workloads(output)):
        trip(stop_file, {"reason": "timing_not_exclusive", "conflicting_workloads": conflicts})
        return 2
    if initial["disk_free_bytes"] < 8 * 1024**3 or initial["mem_available_bytes"] < 2 * 1024**3:
        trip(stop_file, {"reason": "insufficient_initial_resources", **initial})
        return 2
    samples = []
    with ThreadPoolExecutor(max_workers=n_slots) as pool:
        futures = [pool.submit(worker, slot) for slot in range(n_slots)]
        try:
            while not all(future.done() for future in futures):
                sample = {"elapsed_wall_s": time.monotonic() - started, **resource_sample()}
                if stage == "confirm-timing":
                    sample["conflicting_workloads"] = exclusive_workloads(output)
                    if sample["conflicting_workloads"]:
                        trip(stop_file, {"reason": "timing_not_exclusive", "conflicting_workloads": sample["conflicting_workloads"]})
                samples.append(sample)
                with (output / "batch_resources.jsonl").open("a") as stream:
                    stream.write(json.dumps(sample) + "\n")
                if sample["disk_free_bytes"] < 8 * 1024**3:
                    trip(stop_file, {"reason": "disk_below8GiB"})
                if sample["mem_available_bytes"] < 2 * 1024**3:
                    trip(stop_file, {"reason": "available_memory_below2GiB"})
                failed = [str(future.exception()) for future in futures if future.done() and future.exception() is not None]
                if failed:
                    trip(stop_file, {"reason": "slot_driver_failed", "errors": failed})
                if stop_file.exists():
                    stop_active()
                time.sleep(.25)
            for future in futures:
                future.result()
        finally:
            if any(not future.done() for future in futures):
                trip(stop_file, {"reason": "parallel_driver_interrupted"})
                stop_active()
    no_children(slot_root="")
    wall = time.monotonic() - started
    executed = len(commands) - command_count_before
    save(output / "batch_metrics.json", {"n_slots": n_slots, "completed_before_batch": len(completed),
        "executed_items": executed, "wall_s": wall, "items_per_hour": executed * 3600 / wall,
        "min_mem_available_bytes": min((sample["mem_available_bytes"] for sample in samples), default=None),
        "peak_host_used_bytes": max((sample["mem_total_bytes"] - sample["mem_available_bytes"] for sample in samples), default=None),
        "stopped": stop_file.exists(), "scope": "full pipeline: execute, collect and verified lossless archive"})
    return 2 if stop_file.exists() else 0
