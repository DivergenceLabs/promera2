"""Backend-neutral planning and warm single-GPU execution for the Modal adapter.

No Modal import;
CPU planning/tests can run without credentials. Scientific tasks remain native.
"""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid
import zipfile
from itertools import chain

COMMANDS = {"fold": ("CofoldingTask", "cofolding.yaml"), "design": ("NanobodyDesign", "nanobody_design.yaml"),
            "refine": ("NanobodyRefine", "nanobody_refine.yaml"), "score": ("NanobodyScore", "nanobody_score.yaml")}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    with tmp.open("w") as handle:
        handle.write(json.dumps(value, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def safe_name(value):
    if not value or value in (".", "..") or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for char in value):
        raise ValueError("run/target names must contain only letters, numbers, underscore, dash or dot")
    return value


def framework_mapping(path):
    """Load exact framework-name -> CIF paths, resolving relative to the map file."""
    path = Path(path).expanduser().resolve()
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or not raw or not all(isinstance(k, str) and isinstance(v, str) for k, v in raw.items()):
        raise ValueError("framework structures JSON must map framework names to CIF file paths")
    return {name: str((path.parent / value).resolve()) for name, value in raw.items()}


def source_manifest(root):
    root = Path(root)
    files = [root / name for name in ("pyproject.toml", "uv.lock")]
    files += [path for folder in ("promera2", "scripts", "examples") for path in (root / folder).rglob("*")
              if path.is_file() and path.suffix in (".py", ".yaml", ".csv", ".json", ".cif")]
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}


def shard_jobs(inputs, command, workers, samples, *, budget_hours=0.):
    """Budget is per target across workers. Fixed refinement uses file round-robin."""
    if command not in COMMANDS or workers < 1 or samples < 1:
        raise ValueError("invalid command, worker count or sample count")
    if not math.isfinite(budget_hours) or budget_hours < 0:
        raise ValueError("budget must be finite and nonnegative")
    if budget_hours and command != "design":
        raise ValueError("budget mode requires design")
    jobs = []
    if command == "design":
        for name, spec in sorted(inputs.items()):
            safe_name(name)
            if "seeds" in spec:
                raise ValueError("Modal design sharding uses sampling.seed; use the native CLI for explicit seed lists")
            count = workers if budget_hours else min(workers, samples)
            for index in range(count):
                quota = samples if budget_hours else samples // count + (index < samples % count)
                jobs.append({"shard": f"{name}-w{index:03d}", "inputs": {name: spec}, "samples": quota,
                             "budget_seconds": budget_hours * 3600 / count})
    else:
        ordered = sorted(inputs.items())
        for index in range(min(workers, len(ordered))):
            jobs.append({"shard": f"shard{index:03d}", "inputs": dict(ordered[index::workers]), "samples": samples,
                         "budget_seconds": 0.})
    return jobs


def read_clock(root, identity, reconcile_seconds=None):
    root = Path(root)
    clock, previous = root / "clock.json", root / "clock.prev.json"
    state = None
    for path in (clock, previous):
        if not path.exists():
            continue
        try:
            candidate = json.loads(path.read_text())
            required = {"identity", "spent_seconds", "slowest_seconds", "attempts", "in_flight"}
            if not isinstance(candidate, dict) or not required <= candidate.keys():
                continue
            if candidate["identity"] != identity:
                raise ValueError(f"worker identity mismatch in {path}; use a fresh run ID")
            if not isinstance(candidate["spent_seconds"], (int, float)) or not math.isfinite(candidate["spent_seconds"]) or candidate["spent_seconds"] < 0:
                continue
            state = candidate
            break
        except (json.JSONDecodeError, UnicodeError):
            continue
    if state is None:
        if clock.exists() or previous.exists() or (root / "candidates").exists():
            raise ValueError("unreadable/missing budget clock with prior work; reconcile before resuming")
        state = {"identity": identity, "spent_seconds": 0., "slowest_seconds": 0., "attempts": 0, "in_flight": False}
    if state["in_flight"]:
        if reconcile_seconds is None or not math.isfinite(reconcile_seconds) or reconcile_seconds < 0:
            raise ValueError("interrupted worker needs unrecorded billed seconds since its last checkpoint in --reconcile-json")
        state["spent_seconds"] += reconcile_seconds
        state["in_flight"] = False
    return state


def save_clock(root, state, commit):
    root = Path(root)
    state["checkpoint_at"] = time.time()
    atomic_json(root / "clock.json", state)
    commit()
    # A second committed copy supports corrupt/truncated clock recovery.
    atomic_json(root / "clock.prev.json", state)
    commit()


def quarantine(root):
    """Preserve corrupt candidate records/artifacts; let native resume fill holes."""
    import numpy as np
    root = Path(root)
    destination = root.parent / "quarantine" / uuid.uuid4().hex
    for record_path in sorted([*root.rglob("design.json"), *root.rglob("score.json")]):
        if not record_path.exists():
            continue
        try:
            value = json.loads(record_path.read_bytes())
            if not isinstance(value, dict) or "sequence" not in value:
                raise ValueError("missing sequence")
        except (ValueError, UnicodeError):
            target = destination / record_path.parent.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(record_path.parent), target)
            continue
        damaged = False
        for artifact in record_path.parent.iterdir():
            try:
                if artifact.suffix == ".npz":
                    with np.load(artifact, allow_pickle=False) as arrays:
                        for key in arrays.files:
                            arrays[key]
                elif artifact.suffix == ".cif":
                    content = artifact.read_bytes()
                    if b"data_" not in content[:4096] or b"\0" in content:
                        raise ValueError("truncated mmCIF")
                elif artifact.name == "discarded.json":
                    json.loads(artifact.read_bytes())
            except (ValueError, EOFError, UnicodeError, zipfile.BadZipFile):
                target = destination / artifact.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(artifact), target)
                damaged = True
        marker = record_path.with_name("discarded.json")
        if damaged and marker.exists():
            target = destination / marker.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(marker), target)


@contextmanager
def committed_records(commit):
    from promera2.inference import nanobody_score, nanobody_design, nanobody_refine
    modules = (nanobody_score, nanobody_design, nanobody_refine)
    originals = [module.write_record for module in modules]
    original = nanobody_score.write_record
    def write(path, record):
        original(path, record)
        commit()
    try:
        for module in modules:
            module.write_record = write
        yield
    finally:
        for module, function in zip(modules, originals):
            module.write_record = function


def worker_summary(state, budget, completed, status):
    spent = state["spent_seconds"]
    productive = state.get("application_seconds", 0.)
    return {"status": status, "completed_applications": completed,
            "total_completed_applications": state.get("completed_applications", 0),
            "spent_seconds": spent, "completed_application_seconds": productive,
            "other_worker_seconds": max(0., spent - productive),
            "budget_seconds": budget, "remaining_seconds": max(0., budget - spent) if budget else None,
            "overrun_seconds": max(0., spent - budget) if budget else 0.,
            "slowest_application_seconds": state["slowest_seconds"]}


def execute(job, root, commit=lambda: None):
    """One warm native task and model cache for a whole shard; persist every critic."""
    started = time.monotonic()
    from omegaconf import OmegaConf
    from promera2.utils.config import merge_overrides
    import torch
    from promera2 import inference
    from promera2.data.utils import collate
    from promera2.inference import nanobody_design

    root = Path(root)
    identity = digest({key: value for key, value in job.items() if key != "reconcile_seconds"})
    state = read_clock(root, identity, job.get("reconcile_seconds"))
    if job["budget_seconds"] and state["spent_seconds"] + 1.25 * state["slowest_seconds"] > job["budget_seconds"]:
        summary = worker_summary(state, job["budget_seconds"], 0, "budget_exhausted")
        atomic_json(root / "summary.json", summary)
        commit()
        return summary
    state.update({"in_flight": True, "attempts": state["attempts"] + 1, "started_at": time.time()})
    save_clock(root, state, commit)
    try:
        inputs = root / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        for name, spec in job["inputs"].items():
            atomic_json(inputs / f"{safe_name(name)}.json", spec)
        quarantine(root / "candidates")
        name, yaml = COMMANDS[job["command"]]
        cfg = OmegaConf.load(Path(inference.__file__).parent / yaml)
        cfg = merge_overrides(cfg, job["overrides"], {"input": str(inputs), "output": str(root / "candidates"), "weights": job.get("weights", "/weights")})
        if job["command"] in ("design", "refine"):
            cfg.sampling.num_designs = 1 if job["budget_seconds"] else job["samples"]
            cfg.sampling.seed = int(identity[:16], 16) % (2**31 - 1)
        atomic_json(root / "task_config.json", OmegaConf.to_container(cfg, resolve=True))
        task = getattr(inference, name)(cfg)
        done = 0
        if job["budget_seconds"]:
            # Avoid constructing/scanning 100000 remote sample paths before the budget loop.
            file, = sorted(inputs.glob("*.json"))
            source = nanobody_design.record_input(task.read(file))
            def remaining():
                for sample in range(1, job["samples"] + 1):
                    if all(task.complete(path, source) for path in task.paths(file.stem, sample)):
                        continue
                    task.items = [(file, sample)]
                    yield 0
            indices = iter(remaining())
        else:
            indices = iter(range(len(task)))
        first = next(indices, None)
        if first is not None:
            model = task.load_model().to("cuda").eval().requires_grad_(False)
            device = torch.cuda.get_device_properties(model.device)
            atomic_json(root / "device.json", {"name": device.name, "memory_bytes": device.total_memory})
            with committed_records(commit):
                for index in chain([first], indices):
                    elapsed = time.monotonic() - started
                    reserve = 1.25 * state["slowest_seconds"]
                    if job["budget_seconds"] and state["spent_seconds"] + elapsed + reserve > job["budget_seconds"]:
                        break
                    before = time.monotonic()
                    item = task[index]
                    batch = collate([item])
                    batch = model.transfer_batch_to_device(batch, model.device, 0)
                    with torch.inference_mode():
                        task.run_batch(model, batch)
                    paths = task.paths(item["name"], item["index"]) if job["command"] in ("design", "refine") else []
                    if job["command"] == "score":
                        paths = [task.path(item["name"], item["binder"])]
                    if job["command"] == "fold":
                        last = root / "candidates" / item["name"] / f"{item['name']}_seed{item['seed_idx']}_samp{int(cfg.diffusion_samples)-1}.cif"
                        if not last.exists():
                            raise RuntimeError("fold did not complete (possibly out of memory); resume after adjusting resources")
                    for path in paths:
                        record = json.loads(Path(path).read_text())
                        if "mean" not in record or not task.complete(path, record["input"]):
                            raise RuntimeError(f"incomplete candidate after execution: {path}")
                    seconds = time.monotonic() - before
                    state["slowest_seconds"] = max(state["slowest_seconds"], seconds)
                    state["application_seconds"] = state.get("application_seconds", 0.) + seconds
                    state["completed_applications"] = state.get("completed_applications", 0) + 1
                    row = {"name": str(item.get("name")), "sample_index": item.get("index"), "wall_seconds": seconds,
                           "record_paths": [str(path.relative_to(root)) for path in paths]}
                    with (root / "jobs.jsonl").open("a") as handle:
                        handle.write(json.dumps(row) + "\n")
                    # Charge the elapsed prefix and reset the timer, including load and failed/rejected work.
                    state["spent_seconds"] += time.monotonic() - started
                    started = time.monotonic()
                    save_clock(root, state, commit)
                    done += 1
        state["spent_seconds"] += time.monotonic() - started
        state["in_flight"] = False
        summary = worker_summary(state, job["budget_seconds"], done, "finished")
        atomic_json(root / "summary.json", summary)
        save_clock(root, state, commit)
        return summary
    except BaseException:
        # Python exceptions have measurable time. Abrupt container death leaves in_flight
        # true and demands provider-accounting reconciliation, never a reset budget.
        state["spent_seconds"] += time.monotonic() - started
        state["in_flight"] = False
        save_clock(root, state, commit)
        raise
