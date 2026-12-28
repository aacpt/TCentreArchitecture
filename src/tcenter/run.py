"""Run folders - one prepared scan, with one task per (loss, phase) column."""

import json
import os
import pickle
import tempfile
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tcenter.origin import (canonical_digest, code_fingerprint, environment_metadata, git_metadata)
from tcenter.sweep.boundary import ScanInterrupted, locate_idle_boundary
from tcenter.sweep.domains import AdaptiveScanPlan, SimulationTemplate, has_open_loss_tail
from tcenter.sweep.point_cache import PointEvaluator

RUN_SCHEMA = "tcenter-run-v1"
COLUMN_RESULT_SCHEMA = "tcenter-adaptive-column-v2"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_atomic(path, data):
    """Write bytes through a temporary file, so that nobody ever reads half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.{os.getpid()}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, value, sort_keys=False):
    text = json.dumps(value, indent=2, sort_keys=sort_keys) + "\n"
    write_atomic(path, text.encode("utf-8"))


def plan_to_dict(plan):
    data = asdict(plan)

    if not plan.simulation.direct_boundary:
        del data["simulation"]["direct_boundary"]

    data["model_has_open_loss_tail"] = has_open_loss_tail(plan)

    return data


def plan_from_run(manifest):
    data = dict(manifest["plan"])
    data.pop("model_has_open_loss_tail", None) 
    simulation = SimulationTemplate(**data.pop("simulation"))

    for key in ("distances", "losses", "phases", "shot_targets"):
        data[key] = tuple(data[key])

    return AdaptiveScanPlan(simulation=simulation, **data)


def load_run(run_dir):
    path = Path(run_dir).resolve()/"run.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    if manifest.get("schema_version") != RUN_SCHEMA:
        raise ValueError(f"unsupported run schema in {path}")

    return manifest


def load_tasks(run_dir):
    """The tasks of a run - a list of dictionaries with task_id, loss, phase and filename."""
    path = Path(run_dir).resolve()/"manifest.jsonl"
    tasks = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tasks.append(json.loads(line))

    for number, task in enumerate(tasks):
        if task["task_id"] != number:
            raise ValueError("task ids must be contiguous and zero based")

    return tasks


def prepare_run(plan, run_dir, base_seed, z_score):
    """Create a run folder."""
    root = Path(run_dir).resolve()
    plan_dict = plan_to_dict(plan)
    tasks = []

    for loss in plan.losses:
        for phase in plan.phases:
            task_id = len(tasks)
            tasks.append({"task_id": task_id, "loss": float(loss), "phase": float(phase), "filename": f"task_{task_id:05d}.pkl"})

    manifest = {
        "schema_version": RUN_SCHEMA,
        "created_at_utc": utc_now(),
        "project_code_fingerprint": code_fingerprint(),
        "git": git_metadata(),
        "plan": plan_dict,
        "plan_digest": canonical_digest(plan_dict),
        "base_seed": int(base_seed),
        "z_score": float(z_score),
        "task_count": len(tasks),
    }

    if (root / "run.json").exists():
        stored = load_run(root)
        for key in ("schema_version", "project_code_fingerprint", "plan_digest", "base_seed", "z_score", "task_count"):
            if stored.get(key) != manifest[key]:
                raise ValueError(f"run directory already contains an incompatible run: "
                                 f"{key} differs")
        return stored

    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"refusing to initialise non-empty run directory {root}; "
                              "choose a new directory so results cannot be overwritten")

    (root / "columns").mkdir(parents=True, exist_ok=True)
    (root / "errors").mkdir(parents=True, exist_ok=True)
    write_json(root / "run.json", manifest, sort_keys=True)
    lines = ""

    for task in tasks:
        lines += json.dumps(task, sort_keys=True) + "\n"
    write_atomic(root / "manifest.jsonl", lines.encode("utf-8"))

    return manifest


def take_lock(path):
    """Make sure no other process runs the same column."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise RuntimeError(f"task lock already exists: {path}. Another process may be running "
                           "this column; if none is, delete the lock file and start the task "
                           "again.") from None

    with os.fdopen(handle, "w", encoding="utf-8") as file:
        json.dump({"created_at_utc": utc_now(), "pid": os.getpid()}, file, indent=2)
        file.write("\n")


def new_column_record(manifest, task):
    now = utc_now()

    return {
        "schema_version": COLUMN_RESULT_SCHEMA,
        "run_plan_digest": manifest["plan_digest"],
        "project_code_fingerprint": manifest["project_code_fingerprint"],
        "task": task,
        "created_at_utc": now,
        "updated_at_utc": now,
        "status": "pending",
        "attempts": 0,
        "environment": environment_metadata(),
        "state": {"points": {}},
        "column": None,
        "error": None,
    }


def load_column_record(path, manifest, task):
    """The saved record of a task, checked against its run."""
    if not path.exists():
        return new_column_record(manifest, task)
    with open(path, "rb") as file:
        record = pickle.load(file)
    number = task["task_id"]
    if record.get("schema_version") != COLUMN_RESULT_SCHEMA:
        raise ValueError(f"task {number} has an unsupported column schema")
    if record.get("run_plan_digest") != manifest["plan_digest"]:
        raise ValueError(f"task {number} was produced for a different scan plan")
    if record.get("project_code_fingerprint") != manifest["project_code_fingerprint"]:
        raise ValueError(f"task {number} was produced by different code")
    if record.get("task") != task:
        raise ValueError(f"task metadata mismatch for task {number}")

    return record


def run_column_task(run_dir, task_id, should_stop=None, allow_code_drift=False):
    """Run or resume one column. Its record is saved after every batch."""
    root = Path(run_dir).resolve()
    manifest = load_run(root)
    tasks = load_tasks(root)

    if not 0 <= int(task_id) < len(tasks):
        raise IndexError(f"task id {task_id} is outside 0..{len(tasks) - 1}")
    task = tasks[int(task_id)]
    output = root / "columns"/task["filename"]

    if not allow_code_drift and code_fingerprint() != manifest["project_code_fingerprint"]:
        raise RuntimeError("You need to prepare a new run directory, or use --allow-code-drift.")

    lock = output.with_suffix(".lock")
    take_lock(lock)

    try:
        record = load_column_record(output, manifest, task)
        if record.get("status") == "complete" and record.get("column") is not None:
            return record

        def save():
            record["updated_at_utc"] = utc_now()
            record["environment"] = environment_metadata()
            write_atomic(output, pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))

        if "state" not in record:
            record["state"] = {"points": {}}
        evaluator = PointEvaluator(plan_from_run(manifest), loss=task["loss"], phase=task["phase"], base_seed=int(manifest["base_seed"]),
                                   z_score=float(manifest["z_score"]), state=record["state"], checkpoint=save)
        record["status"] = "running"
        record["attempts"] = int(record.get("attempts", 0)) + 1
        save()

        try:
            record["column"] = locate_idle_boundary(evaluator.evaluate, evaluator.plan, loss=task["loss"], phase=task["phase"], should_stop=should_stop)
            record["status"] = "complete"
            record["error"] = None
            save()
        except ScanInterrupted as error:
            record["status"] = "interrupted"
            record["error"] = {"type": type(error).__name__, "message": str(error)}
            save()
        except BaseException as error:
            record["status"] = "failed"
            record["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
            save()
            write_json(root/"errors"/f"task_{task['task_id']:05d}_{os.getpid()}.json", record["error"])
            raise

        return record

    finally:
        lock.unlink(missing_ok=True)
