"""promera2 design and refinement on Modal.

  modal run -m scripts.modal_inference --mode check
  modal run --detach -m scripts.modal_inference --mode budget --command design \
    --input-dir targets/ --run-id target-design --gpu-hours-per-target 64 \
    --containers 8
  modal run --detach -m scripts.modal_inference --command refine --input-dir round1/plan/rehab \
    --run-id target-r1 --containers 8

One v2 volume, PROMERA2_MODAL_VOLUME (default promera2), stores assets and runs.
Assets must be staged first.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import modal
from scripts.modal_runtime import COMMANDS, digest, safe_name, shard_jobs, source_manifest, framework_mapping

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get("PROMERA2_MODAL_GPU", "H100")
if GPU not in ("H100", "H100!", "H200"):
    raise ValueError("PROMERA2_MODAL_GPU must be H100, H100! or H200")
VOLUME_NAME = os.environ.get("PROMERA2_MODAL_VOLUME", "promera2")
SOURCE = source_manifest(ROOT) if modal.is_local() else {}
APP_TAGS = json.loads(os.environ.get("PROMERA2_MODAL_TAGS", "{}"))
if not isinstance(APP_TAGS, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in APP_TAGS.items()):
    raise ValueError("PROMERA2_MODAL_TAGS must be a JSON string-to-string object")
app = modal.App(os.environ.get("PROMERA2_MODAL_APP", "promera2"), tags=APP_TAGS)
results = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
volumes = {"/data": results}
locks = modal.Dict.from_name(f"{VOLUME_NAME}-worker-locks", create_if_missing=True)

# Build precisely the release lock, including its ESM/cuEquivariance overrides.
# copy=True is required for source files read by image build commands.
if modal.is_local():
    image = (modal.Image.from_registry("nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04", add_python="3.12")
        .apt_install("git", "build-essential", "libgomp1")
        .uv_pip_install("uv==0.12.9"))
    for filename in ("pyproject.toml", "uv.lock", "README.md", "LICENSE", "LICENSE-APACHE-2.0", "NOTICE"):
        image = image.add_local_file(ROOT / filename, f"/opt/promera2/{filename}", copy=True)
    image = (image.add_local_dir(ROOT / "promera2", "/opt/promera2/promera2", copy=True, ignore=["**/__pycache__/**"])
        .add_local_dir(ROOT / "examples", "/opt/promera2/examples", copy=True, ignore=["**/__pycache__/**"])
        .run_commands("cd /opt/promera2 && uv export --frozen --no-dev --no-emit-project --no-hashes --emit-index-url --format requirements-txt --output-file /opt/requirements.txt",
                      "uv pip install --system --no-deps --index-strategy unsafe-best-match -r /opt/requirements.txt",
                      "uv pip install --system --no-deps /opt/promera2")
        .env({"TINYPROT_CACHE": "/data/tinyprot-cache", "PROMERA2_WEIGHTS": "/data/weights",
              "PROMERA2_ESMC_MODEL": "/data/esmc/esmc_6b", "HF_HUB_OFFLINE": "1", "WANDB_MODE": "disabled",
              "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false",
              "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PROMERA2_SOURCE_DIGEST": digest(SOURCE)})
        .env({key: os.environ[key] for key in (
        "PROMERA2_MODAL_APP", "PROMERA2_MODAL_TAGS", "PROMERA2_MODAL_GPU", "PROMERA2_MODAL_VOLUME") if key in os.environ})
    .add_local_python_source("scripts"))
else:
    image = modal.Image.debian_slim()


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=volumes, single_use_containers=True)
def check(overrides: dict | None = None, command: str = "design", input_specs: dict | list | None = None) -> dict:
    """CPU-only import, safetensors/header/hash and offline ESM/cache preflight."""
    # Reload before TinyProt opens its persistent taxonomy LMDB handle.
    results.reload()
    import importlib
    from safetensors import safe_open
    for name in ("tinyprot.structure", "promera2.inference", "scripts.modal_runtime"):
        importlib.import_module(name)
    from promera2.utils.load_weights import CHECKPOINTS, checkpoint_path
    names = list(CHECKPOINTS)
    report = {}
    for name in names:
        path = checkpoint_path("/data/weights", name)
        with safe_open(path, framework="pt", device="cpu") as file:
            if not list(file.keys()):
                raise ValueError(f"empty model weights: {path}")
        sha = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                sha.update(block)
        report[name] = sha.hexdigest()
    from promera2.utils.esmc_weights import validate_directory
    validate_directory("/data/esmc/esmc_6b")
    if overrides is not None:
        from omegaconf import OmegaConf
        from promera2.utils.mirror_check import validate_references
        if command != "fold":
            from promera2 import inference
            cfg = OmegaConf.load(Path(inference.__file__).parent / COMMANDS[command][1])
            from promera2.utils.config import merge_overrides
            cfg = merge_overrides(cfg, overrides)
            validate_references(cfg, input_specs or [])
    return {"passed": True, "weights": report, "source_digest": os.environ["PROMERA2_SOURCE_DIGEST"], "gpu_requested": GPU,
            "results_volume": VOLUME_NAME, "results_version": 2}


@app.function(image=image, gpu=GPU, cpu=4, memory=65536, timeout=86400, volumes=volumes, retries=0, single_use_containers=True)
def worker(job: dict, run_id: str) -> dict:
    """One independent warm GPU per shard; no global GPU cap or automatic retry loop."""
    from scripts.modal_runtime import execute, atomic_json
    key = f"{run_id}/{job['shard']}"
    if not locks.put(key, {"task_id": os.environ.get("MODAL_TASK_ID")}, skip_if_exists=True):
        raise RuntimeError(f"worker {key} is already claimed; inspect the prior task before releasing its lock")
    try:
        results.reload()  # only before any worker file is open
        root = Path("/data/runs") / run_id / job["shard"]
        if digest(job["source"]) != os.environ["PROMERA2_SOURCE_DIGEST"]:
            raise ValueError("packaged source differs from launch manifest")
        previous = root / "launch.json"
        without_reconcile = lambda value: {k: v for k, v in value.items() if k != "reconcile_seconds"}
        if previous.exists() and without_reconcile(json.loads(previous.read_text())) != without_reconcile(job):
            raise ValueError("worker source/config/inputs changed; use a fresh run-id")
        if not previous.exists():
            atomic_json(previous, job)
        results.commit()
        return execute(job, root, results.commit)
    finally:
        # Abrupt process death skips this and leaves the lock; --mode unlock releases it.
        locks.pop(key, None)


def bundle_inputs(input_dir, parent_framework, overrides):
    """Stage only explicitly referenced files; content-address them for immutable resume."""
    from omegaconf import OmegaConf
    files, inputs = {}, {}
    def stage(value, base, kind="frameworks"):
        path = Path(value).expanduser()
        path = path if path.is_absolute() else base / path
        path = path.resolve()
        if not path.is_file():
            from promera2.utils.assets import structure_file
            path = structure_file(kind, value)
        data = path.read_bytes()
        name = hashlib.sha256(data).hexdigest() + (".cif.gz" if path.name.endswith(".cif.gz") else path.suffix)
        files[name] = data
        return f"__BUNDLE__/{name}"
    from promera2.utils.assets import input_paths
    for path in input_paths(input_dir):
        spec = json.loads(path.read_text())
        if isinstance(spec.get("structure"), str):
            spec["structure"] = stage(spec["structure"], path.parent, "targets")
        inputs[safe_name(path.stem)] = spec
    if not inputs:
        raise ValueError("input-dir must contain target/refinement JSON files")
    cfg = OmegaConf.create(overrides)
    for option, folder in (("target_structure_dir", "target-structures"),
                           ("framework_structure_dir", "framework-structures")):
        if cfg.get(option):
            directory = Path(cfg[option]).expanduser().resolve()
            if not directory.is_dir():
                raise FileNotFoundError(f"{option} not found: {directory}")
            for path in sorted(directory.glob("*.cif")):
                files[f"{folder}/{path.name}"] = path.read_bytes()
            cfg[option] = f"__BUNDLE__/{folder}"
    options = OmegaConf.select(cfg, "scoring.mirror_filter")
    if options:
        for key in ("binder_structure", "target_structure"):
            if options.get(key):
                options[key] = stage(options[key], Path.cwd(), "targets" if key == "target_structure" else "frameworks")
        if options.get("framework_structures"):
            for key, value in options.framework_structures.items():
                options.framework_structures[key] = stage(value, Path.cwd())
    if parent_framework:
        OmegaConf.update(cfg, "scoring.mirror_filter.binder_structure", stage(parent_framework, Path.cwd()), force_add=True)
    overrides = OmegaConf.to_container(cfg, resolve=True)
    fingerprint = digest({"inputs": inputs, "overrides": overrides, "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}})
    remote = f"/data/bundles/{fingerprint}"
    # Replace only references generated above, never arbitrary string contents.
    text = json.dumps({"inputs": inputs, "overrides": overrides}).replace("__BUNDLE__/", remote + "/")
    return json.loads(text), files, fingerprint


@app.local_entrypoint()
def main(mode: str = "run", command: str = "design", input_dir: str = "", run_id: str = "",
         num_designs: int = 1, containers: int = 1, gpu_hours_per_target: float = 0.,
         parent_framework: str = "", overrides_json: str = "{}",
         framework_structures_json: str = "", reconcile_json: str = "", ledger_dir: str = ".", shard: str = "", confirm_stopped: bool = False):
    """--mode check | run | budget. Budget is per target, divided across containers."""
    from scripts.modal_runtime import atomic_json
    if mode not in ("check", "run", "budget", "unlock") or command not in COMMANDS:
        raise ValueError("invalid mode/command")
    if mode == "unlock":
        safe_name(run_id); safe_name(shard)
        if not confirm_stopped:
            raise ValueError("inspect/stop the prior Modal task first, then pass --confirm-stopped")
        print(json.dumps({"released": locks.pop(f"{run_id}/{shard}", None)})); return
    # Always complete the remote import/asset preflight before requesting a GPU.
    if mode == "check":
        print(json.dumps(check.remote(), indent=2)); return
    safe_name(run_id)
    if not input_dir:
        raise ValueError("input-dir is required")
    if mode == "budget" and gpu_hours_per_target <= 0:
        raise ValueError("budget mode requires positive --gpu-hours-per-target")
    if mode != "budget" and gpu_hours_per_target:
        raise ValueError("use --mode budget for a GPU-hour-limited design launch")
    overrides = json.loads(overrides_json)
    if any(key in overrides for key in ("input", "output", "weights", "sampling")):
        raise ValueError("input/output/weights/sampling are controlled by the adapter")
    if framework_structures_json:
        overrides.setdefault("scoring", {}).setdefault("mirror_filter", {})["framework_structures"] = framework_mapping(framework_structures_json)
    bundle, files, fingerprint = bundle_inputs(input_dir, parent_framework, overrides)
    # Fixed design samples are per target; budget mode admits up to 100000 designs per worker.
    jobs = shard_jobs(bundle["inputs"], command, containers, 100000 if mode == "budget" else num_designs,
                      budget_hours=gpu_hours_per_target if mode == "budget" else 0.)
    reconciliation = json.loads(Path(reconcile_json).read_text()) if reconcile_json else {}
    for job in jobs:
        job.update({"weights": "/data/weights", "command": command, "overrides": bundle["overrides"], "source": SOURCE,
                    "source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()})
        if job["shard"] in reconciliation:
            job["reconcile_seconds"] = float(reconciliation[job["shard"]])
    with tempfile.TemporaryDirectory(prefix="promera2-modal-") as staging:
        for name, data in files.items():
            path = Path(staging) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        # Same content hash => same bytes. No mutable input path is overwritten.
        if files:
            with results.batch_upload(force=True) as batch:
                batch.put_directory(staging, f"/bundles/{fingerprint}")
    preflight = check.remote(bundle["overrides"], command, bundle["inputs"])
    if preflight["source_digest"] != digest(SOURCE):
        raise ValueError("remote source preflight does not match this checkout")
    for job in jobs:
        job["weight_sha256"] = preflight["weights"]
    manifest = {"run_id": run_id, "mode": mode, "command": command, "results_volume": VOLUME_NAME,
                "preflight": preflight, "jobs": jobs, "gpu_hours_per_target": gpu_hours_per_target}
    ledger = Path(ledger_dir) / f"modal_{run_id}.json"
    if ledger.exists():
        old = json.loads(ledger.read_text())
        if [{k: v for k, v in job.items() if k != "reconcile_seconds"} for job in old["jobs"]] != [
                {k: v for k, v in job.items() if k != "reconcile_seconds"} for job in jobs]:
            raise ValueError("run manifest changed; resume the same source/config/worker count or use a new run-id")
    atomic_json(ledger, manifest)
    calls = [worker.spawn(job, run_id) for job in jobs]
    manifest["call_ids"] = [call.object_id for call in calls]
    atomic_json(ledger, manifest)
    print(json.dumps({"manifest": str(ledger), "workers": len(jobs), "call_ids": manifest["call_ids"],
                      "results": f"{VOLUME_NAME}:/runs/{run_id}"}))
