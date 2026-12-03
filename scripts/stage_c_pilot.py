"""Development pilot and frozen E1 confirmation using one physical pipeline."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from distributed_controller.stage_c_protocol import PROTOCOL, ROOT, configuration, scene_bytes
from distributed_controller.stage_c_summary import summary, pilot_metrics as metrics
from distributed_controller.stage_c_execution import cgroup_snapshot, no_children, run_parallel, save, trip
from distributed_controller.stage_c_confirmation import (
    CONFIRM_ROOT, bind_batch, completion_record, confirmation_tasks, invalid_tasks, load_frozen_protocol,
    preserve_attempt, resume_interruption, task_complete,
)

OUT = ROOT / "results/stage_c/pilot_20261124"
METHODS = ("full", "poly", "dmpc", "poly_robust")
PROTOCOL_PATH = PROTOCOL
BINDING = None


def dump(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def capped(stage, name):
    cap = "1536M" if stage == "execute" else "2560M"
    prefix = os.environ.get("STAGE_C_UNIT_PREFIX", "stagec-" + OUT.name)
    command = ["systemd-run", "--user", "--scope", "--quiet", "--unit="+prefix+"-"+name+"-"+stage,
               "-p", "MemoryMax="+cap, "-p", "MemorySwapMax=0", "bash", "scripts/run_stage_c.sh", stage, name,
               "--output-root", str(OUT)]
    if BINDING is not None:
        command.extend(["--protocol", str(PROTOCOL_PATH), "--protocol-digest", BINDING["protocol_digest"], "--seed-digest", BINDING["seed_digest"]])
    started = time.monotonic()
    with (OUT/f"{name}_{stage}.log").open("x") as log:
        rc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    dump(OUT/f"{name}_{stage}_command.json", {"command": command, "exit_code": rc, "wall_s": time.monotonic()-started})
    no_children()
    return rc


def collect(name):
    path = OUT / "runs" / name
    config = json.loads((OUT/f"{name}.json").read_text())
    method = config["diagnostic"]["method_alias"]
    with (OUT/f"{name}_swept.log").open("x") as log:
        swept = subprocess.run([sys.executable, "scripts/audit_stage3_swept.py", str(path)], stdout=log, stderr=subprocess.STDOUT).returncode
    rc = json.loads((OUT/f"{name}_returncode.json").read_text())["run_rc"]
    result = summary(path, method, config, rc)
    result.update(metrics(path, method), name=name, profile=config["stage_c"]["family"], seed=config["experiment"]["seed"],
                  stage=os.environ.get("STAGE_C_BATCH_STAGE", "pilot"), k2=config["common"]["braking"]["k2"],
                  position_error_m=config["stage_c"]["injection"]["position_error_m"], yaw_error_rad=config["stage_c"]["injection"]["yaw_error_rad"],
                  coverage_position_error_m=config["observation"]["position_error_m"], coverage_yaw_error_rad=config["observation"]["yaw_error_rad"],
                  pose_delay_s=0., rho_m=config["common"]["clearance_budget"]["rho_m"], scene=config["stage_c"]["scene"],
                  injection=config["stage_c"]["injection"], run_rc=rc, swept_rc=swept)
    bad = any(p["unqualified_motion_publications"] or p["motion_after_first_rejection"] for p in result["publication"])
    raw_result = json.loads((path/"diagnostic_result.json").read_text())
    result["wall_time_s"] = raw_result["wall_time_s"]
    result["zero_tier2_task_complete"] = result["passed"] and result["tier2_fleet_cycles"] == 0
    result["certified_task_complete"] = result["zero_tier2_task_complete"] and result["maximum_safety_slack"] == 0 and not any(p["unqualified_motion_publications"] for p in result["publication"])
    if not result["execution_valid"]:
        result["outcome"] = "execution_invalid"
    else:
        result["outcome"] = "normal_completion" if result["certified_task_complete"] else "completed_without_zero_tier2_certificate" if result["normal_task_complete"] else result["termination"]
    contact = result["physical_contact"]
    if "execution_affinity" in raw_result:
        result["execution_affinity"] = raw_result["execution_affinity"]
    dump(OUT/f"{name}_summary.json", result)
    reason = None
    if method == "full":
        if contact: reason = "Full_physical_contact"
        elif result["minimum_true_swept_clearance_m"] < .02: reason = "Full_true_clearance_below20mm"
        elif bad: reason = "Full_motion_after_unqualified_certificate"
    if reason:
        record = {"task": name, "reason": reason}
        dump(OUT/"STOP.json", record)
        if "STAGE_C_BATCH_STOP" in os.environ:
            trip(Path(os.environ["STAGE_C_BATCH_STOP"]), record)


def run_item(name, family, method, seed):
    """Execute, collect and archive one whole task for every batch type."""
    if BINDING is not None:
        if task_complete(OUT, name, BINDING):
            print("DONE " + name, flush=True)
            return 0
        preserve_attempt(OUT, name)
    elif (OUT/f"{name}_summary.json").exists() and (OUT/f"{name}_archives.jsonl").exists():
        print("DONE " + name, flush=True)
        return 0
    config = configuration(seed, family, method, PROTOCOL_PATH)
    dump(OUT/f"{name}.json", config)
    (OUT/f"{name}_scene.json").write_bytes(scene_bytes(config["stage_c"]["scene"]))
    print("START " + name, flush=True)
    rc = capped("execute", name)
    dump(OUT/f"{name}_returncode.json", {"run_rc": rc})
    if capped("collect", name):
        return 2
    if (OUT/"STOP.json").exists() or (os.environ.get("STAGE_C_BATCH_STOP") and Path(os.environ["STAGE_C_BATCH_STOP"]).exists()):
        return 2
    if capped("archive", name):
        return 2
    if BINDING is not None:
        dump(OUT/f"{name}_completed.json", completion_record(OUT, name, BINDING))
    return 0


def main():
    global OUT, PROTOCOL_PATH, BINDING
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirm", "confirm-timing", "execute", "collect", "archive"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--protocol-digest", help="Expected frozen protocol digest, also passed to slot workers")
    parser.add_argument("--seed-digest", help="Expected frozen seed list digest, also passed to slot workers")
    parser.add_argument("--profiles", nargs="+", choices=("narrow", "nearwall_main", "nearwall_over"))
    parser.add_argument("--names", nargs="+", help="Development selection or a scheduler-assigned confirmation task")
    parser.add_argument("--slots", type=int, help="Development slot count; confirmation uses the frozen layout")
    args = parser.parse_args()
    PROTOCOL_PATH = args.protocol.resolve()
    BINDING = None
    batch_stage = args.stage if args.stage.startswith("confirm") else os.environ.get("STAGE_C_BATCH_STAGE", "pilot")
    if batch_stage.startswith("confirm"):
        protocol, seeds, BINDING = load_frozen_protocol(PROTOCOL_PATH, args.protocol_digest, args.seed_digest)
        BINDING = {**BINDING, "stage": batch_stage}
    OUT = (args.output_root or OUT).resolve()
    if batch_stage.startswith("confirm") and args.stage in ("execute", "collect", "archive"):
        OUT.relative_to(CONFIRM_ROOT)
    if args.stage == "execute":
        os.environ.setdefault("STAGE_C_CONTROLLER_CPUS", "0,1")
        os.environ.setdefault("STAGE_C_OBSERVER_CPUS", "2,3")
        os.environ.setdefault("STAGE_C_OTHER_CPUS", "4,5,6,7,8,9")
        os.sched_setaffinity(0, {int(v) for v in os.environ["STAGE_C_OBSERVER_CPUS"].split(",")})
        config = json.loads((OUT/f"{args.name}.json").read_text())
        resource = OUT/f"{args.name}_experiment_cgroup.json"
        cgroup_snapshot(resource)
        rc = subprocess.run([sys.executable, "scripts/stage_c_run.py", "--execute", "--method", config["diagnostic"]["method_alias"],
                            "--config", str(OUT/f"{args.name}.json"), "--output", str(OUT/"runs"/args.name)]).returncode
        cgroup_snapshot(resource)
        return rc
    if args.stage == "collect":
        os.sched_setaffinity(0, {int(v) for v in os.environ.get("STAGE_C_OBSERVER_CPUS", "2,3").split(",")})
        resource = OUT/f"{args.name}_collect_cgroup.json"
        cgroup_snapshot(resource)
        collect(args.name)
        cgroup_snapshot(resource)
        return 0
    if args.stage == "archive":
        os.sched_setaffinity(0, {int(v) for v in os.environ.get("STAGE_C_OTHER_CPUS", "4,5,6,7,8,9").split(",")})
        resource = OUT/f"{args.name}_archive_cgroup.json"
        cgroup_snapshot(resource)
        rc = subprocess.run([sys.executable, "scripts/archive_stage3_logs.py", str(OUT/"runs"/args.name), "--manifest", str(OUT/f"{args.name}_archives.jsonl")]).returncode
        cgroup_snapshot(resource)
        return rc
    if args.stage.startswith("confirm"):
        settings = protocol["execution"]["timing" if args.stage == "confirm-timing" else "results"]
        worker = os.environ.get("STAGE_C_SLOT_ROOT") and os.environ.get("STAGE_C_BATCH_STAGE") == args.stage
        if not worker and (args.profiles or args.names or args.name):
            raise ValueError("Confirmation runs the entire frozen matrix; selections are assigned by the scheduler")
        slots = 1 if worker else settings["slots"]
        if args.slots is not None and args.slots != slots:
            raise ValueError("Confirmation slot count is frozen")
        OUT = (args.output_root or ROOT / settings["output_directory"]).resolve()
        OUT.relative_to(CONFIRM_ROOT)
        tasks = confirmation_tasks(protocol, seeds, args.stage)
        if args.names and not set(args.names) <= tasks.keys():
            raise ValueError("Scheduler task is outside the frozen confirmation matrix")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT/"runs").mkdir(exist_ok=True)
        if not worker:
            with (CONFIRM_ROOT/"execution.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                bind_batch(CONFIRM_ROOT, PROTOCOL_PATH, protocol, BINDING)
                bind_batch(OUT, PROTOCOL_PATH, protocol, BINDING)
                no_children(slot_root="")
                stop_file = CONFIRM_ROOT/"STOP.json"
                if stop_file.exists() and not resume_interruption(stop_file):
                    return 2
                rc = run_parallel(OUT, settings["profiles"], list(tasks), slots, stage=args.stage,
                    protocol_path=PROTOCOL_PATH, binding=BINDING, layout=settings["layout"], stop_file=stop_file)
                if rc:
                    return rc
                invalid = invalid_tasks(OUT, tasks, slots)
                remaining = []
                if invalid:
                    retry = protocol["execution"]["invalid_retry"]
                    retry_output = OUT/"execution_invalid_retry"
                    retry_output.mkdir(exist_ok=True)
                    bind_batch(retry_output, PROTOCOL_PATH, protocol, BINDING)
                    rc = run_parallel(retry_output, settings["profiles"], invalid, retry["slots"], stage=args.stage,
                        protocol_path=PROTOCOL_PATH, binding=BINDING, layout=retry["layout"], stop_file=stop_file)
                    if rc:
                        return rc
                    remaining = invalid_tasks(retry_output, invalid, retry["slots"])
                save(OUT/"execution_validity.json", {"predeclared_tasks": len(tasks),
                    "first_invalid_tasks": invalid, "first_invalid_count": len(invalid), "first_invalid_fraction": len(invalid)/len(tasks),
                    "after_one_retry_invalid_tasks": remaining, "after_one_retry_invalid_count": len(remaining),
                    "after_one_retry_invalid_fraction": len(remaining)/len(tasks)})
                return 0
        bind_batch(OUT, PROTOCOL_PATH, protocol, BINDING)
        selected = {name: tasks[name] for name in args.names}
    else:
        protocol = json.loads(PROTOCOL_PATH.read_text())
        selected = {f"{family}_{method}_s{seed}": (family, method, seed)
                    for family in args.profiles or protocol["profiles"]
                    for method in METHODS for seed in protocol["development_seeds"]}
        if args.names and not set(args.names) <= selected.keys():
            raise ValueError("Select only tasks from the predeclared development matrix")
        selected = {name: task for name, task in selected.items() if not args.names or name in args.names}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"runs").mkdir(exist_ok=True)
    if (OUT/"protocol.json").exists():
        if json.loads((OUT/"protocol.json").read_text()) != protocol:
            raise ValueError("Existing pilot protocol differs; preserve this batch")
    else:
        dump(OUT/"protocol.json", protocol)
    if (args.slots or 1) != 1:
        return run_parallel(OUT, args.profiles or list(protocol["profiles"]), list(selected), args.slots)
    if (OUT/"STOP.json").exists(): return 2
    for name, (family, method, seed) in selected.items():
        no_children()
        if os.environ.get("STAGE_C_BATCH_STOP") and Path(os.environ["STAGE_C_BATCH_STOP"]).exists(): return 2
        if shutil.disk_usage(ROOT).free < 8*1024**3:
            dump(OUT/"STOP.json", {"reason": "disk_below8GiB"}); return 2
        if run_item(name, family, method, seed):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
