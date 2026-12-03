"""Frozen confirmation inputs and whole-task checkpoints; no scene sampling."""
import hashlib
import importlib.util
import json
from pathlib import Path

from .stage_c_protocol import ROOT

CONFIRM_ROOT = ROOT / "results/stage_d/e1_confirm_v4"


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_frozen_protocol(protocol_path, expected_digest=None, expected_seed_digest=None):
    """Check the frozen protocol and published seed list before any sampling."""
    protocol_path = Path(protocol_path).resolve()
    protocol = json.loads(protocol_path.read_text())
    if protocol["status"] != "frozen":
        raise ValueError("Confirmation requires a frozen protocol")
    protocol_digest = file_digest(protocol_path)
    published = protocol_path.with_suffix(".sha256").read_text().split()[0]
    if protocol_digest != published or (expected_digest is not None and protocol_digest != expected_digest):
        raise ValueError("Frozen protocol digest mismatch")
    declaration = protocol["seed_manifest"]
    seed_path = ROOT / declaration["path"]
    seed_digest = file_digest(seed_path)
    if seed_digest != (ROOT / declaration["digest_file"]).read_text().split()[0] or (
        expected_seed_digest is not None and seed_digest != expected_seed_digest):
        raise ValueError("Frozen seed manifest digest mismatch")
    seeds = json.loads(seed_path.read_text())["profiles"]
    for profile, values in seeds.items():
        count = max(method["n_by_profile"][profile] for method in protocol["methods"].values())
        first = protocol["confirmation_seeds"]["narrow_first" if profile == "narrow" else "nearwall_first"]
        if values != list(range(first, first + count)):
            raise ValueError("Frozen seed manifest does not match the declared counts and prefixes")
    binding = {"protocol_digest": protocol_digest, "seed_digest": seed_digest}
    return protocol, seeds, binding


def confirmation_tasks(protocol, seeds, stage):
    """Build task names from the published integers without drawing scenes."""
    execution = protocol["execution"]["timing" if stage == "confirm-timing" else "results"]
    tasks = {}
    for profile in execution["profiles"]:
        for method, declaration in protocol["methods"].items():
            count = declaration["n_by_profile"][profile]
            if stage == "confirm-timing":
                count = execution["seeds_per_method_profile"]
            for seed in seeds[profile][:count]:
                tasks[f"{profile}_{method}_s{seed}"] = (profile, method, seed)
    if len(tasks) != execution["total_tasks"]:
        raise ValueError("Frozen confirmation task count differs from the protocol")
    return tasks


def bind_batch(output, protocol_path, protocol, binding):
    """Preserve exact input bytes and refuse to resume a different freeze."""
    sources = ((Path(protocol_path), "protocol.json", "protocol_digest"),
               (ROOT / protocol["seed_manifest"]["path"], "seed_manifest.json", "seed_digest"))
    for source, name, key in sources:
        target = output / name
        if target.exists():
            if file_digest(target) != binding[key]:
                raise ValueError("Existing confirmation inputs differ; preserve this batch")
        else:
            with target.open("xb") as stream:
                stream.write(source.read_bytes())


def task_paths(directory, name):
    paths = list(directory.glob(name + "_*"))
    for path in (directory / (name + ".json"), directory / "runs" / name):
        if path.exists():
            paths.append(path)
    return sorted(paths)


def task_files(directory, name):
    marker = directory / (name + "_completed.json")
    files = []
    for path in task_paths(directory, name):
        if path.is_dir():
            files.extend(p for p in path.rglob("*") if p.is_file())
        elif path != marker:
            files.append(path)
    return sorted(files)


def required_files(name):
    return {name + suffix for suffix in (".json", "_scene.json", "_summary.json", "_returncode.json", "_archives.jsonl")} | {
        f"runs/{name}/diagnostic_result.json", f"runs/{name}/native_task_config.json"}


def completion_record(directory, name, binding):
    files = {str(path.relative_to(directory)): file_digest(path) for path in task_files(directory, name)}
    if not required_files(name) <= files.keys():
        raise ValueError("Confirmation task is missing collected or archived outputs")
    collected = json.loads((directory / (name + "_summary.json")).read_text())
    for gate in ("no_controller_errors", "complete_raw_records", "complete_physics_epochs"):
        if not collected["gates"][gate]:
            raise ValueError("Confirmation infrastructure gate failed: " + gate)
    result = json.loads((directory / "runs" / name / "diagnostic_result.json").read_text())
    shutdown = result["shutdown"]
    if not shutdown["inactive_confirmed"] or not shutdown["cleanup"]["complete"]:
        raise ValueError("Confirmation task subprocess cleanup is incomplete")
    return {"task": name, "inputs": binding, "files": files}


def task_complete(directory, name, binding):
    marker = directory / (name + "_completed.json")
    if not marker.is_file():
        return False
    try:
        record = json.loads(marker.read_text())
    except json.JSONDecodeError:
        return False
    if not isinstance(record, dict) or not isinstance(record.get("files"), dict):
        return False
    if record.get("task") != name or record.get("inputs") != binding:
        return False
    files = record.get("files", {})
    if not required_files(name) <= files.keys():
        return False
    actual = {str(path.relative_to(directory)): path for path in task_files(directory, name)}
    return files.keys() == actual.keys() and all(file_digest(actual[key]) == digest for key, digest in files.items())


def invalid_tasks(output, tasks, slots):
    invalid = []
    for name in tasks:
        path = next(output / "slots" / f"slot_{slot}" / (name + "_summary.json")
                    for slot in range(slots) if (output / "slots" / f"slot_{slot}" / (name + "_summary.json")).exists())
        if not json.loads(path.read_text())["execution_valid"]:
            invalid.append(name)
    return invalid


def resume_interruption(stop_file):
    """Archive a signal interruption after the caller confirms no children remain."""
    record = json.loads(stop_file.read_text())
    interrupted = record["reason"] == "parallel_driver_interrupted" or (
        record["reason"] == "worker_pipeline_failed" and record.get("exit_code") in (-2, -15, 130, 143))
    if not interrupted:
        return False
    directory = stop_file.parent / "interruptions"
    directory.mkdir(exist_ok=True)
    index = 1
    while (directory / f"STOP_{index}.json").exists():
        index += 1
    stop_file.rename(directory / f"STOP_{index}.json")
    return True


def _load_ensure_closed():
    archiver_path = ROOT / "scripts" / "archive_stage3_logs.py"
    spec = importlib.util.spec_from_file_location("archive_stage3_logs", archiver_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load archive_stage3_logs from {archiver_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ensure_closed


def preserve_attempt(directory, name):
    """Move an interrupted or damaged task intact before starting it again."""
    paths = task_paths(directory, name)
    if not paths:
        return None
    ensure_closed = _load_ensure_closed()
    run = directory / "runs" / name
    if run.exists():
        ensure_closed(run)
    attempts = directory / "attempts"
    attempts.mkdir(exist_ok=True)
    index = 1
    while (attempts / f"{name}_a{index}").exists():
        index += 1
    attempt = attempts / f"{name}_a{index}"
    attempt.mkdir()
    for path in paths:
        target = attempt / path.relative_to(directory)
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)
    return attempt
