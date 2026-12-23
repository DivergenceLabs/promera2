"""Plan and execute one-GPU native shards on Slurm or a local GPU.

  python scripts/run_shard.py plan --input-dir targets --output campaign --weights weights \
    --workers 8 --budget-hours-per-target 64
  python scripts/run_shard.py run --job campaign/plan/job0000.json

Execute independent job files as Slurm array elements; never share a worker root.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.modal_runtime import atomic_json, execute, shard_jobs, source_manifest, framework_mapping

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--command", choices=("design", "refine", "score", "fold"), default="design")
    plan.add_argument("--input-dir", required=True)
    plan.add_argument("--output", required=True)
    plan.add_argument("--weights", required=True)
    plan.add_argument("--workers", type=int, default=1)
    plan.add_argument("--num-designs", type=int, default=1)
    plan.add_argument("--budget-hours-per-target", type=float, default=0.)
    plan.add_argument("--parent-framework")
    plan.add_argument("--framework-structures-json")
    plan.add_argument("--overrides-json", default="{}")
    run = commands.add_parser("run")
    run.add_argument("--job", required=True)
    run.add_argument("--reconcile-seconds", type=float)
    args = parser.parse_args(argv)
    if args.mode == "run":
        payload = json.loads(Path(args.job).read_text())
        job, root = payload["job"], Path(payload["root"])
        if job["source"] != source_manifest(ROOT):
            raise ValueError("source changed since planning; use the pinned checkout")
        if args.reconcile_seconds is not None:
            job["reconcile_seconds"] = args.reconcile_seconds
        root.mkdir(parents=True, exist_ok=True)
        with (root / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(json.dumps(execute(job, root)))
        return
    out = Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("plan output must be empty; resume existing immutable job files")
    inputs = {}
    from promera2.utils.assets import input_paths
    for path in input_paths(args.input_dir):
        spec = json.loads(path.read_text())
        if isinstance(spec.get("structure"), str):
            spec["structure"] = str((path.parent / spec["structure"]).resolve())
        inputs[path.stem] = spec
    if not inputs:
        raise ValueError("input-dir contains no JSON files")
    overrides = json.loads(args.overrides_json)
    if any(key in overrides for key in ("input", "output", "weights", "sampling")):
        raise ValueError("input/output/weights/sampling are controlled by the runner")
    if args.framework_structures_json:
        overrides.setdefault("scoring", {}).setdefault("mirror_filter", {})["framework_structures"] = framework_mapping(args.framework_structures_json)
    if args.parent_framework:
        overrides.setdefault("scoring", {}).setdefault("mirror_filter", {})["binder_structure"] = str(Path(args.parent_framework).resolve())
    if args.command != "fold":
        from omegaconf import OmegaConf
        from promera2.utils.mirror_check import validate_references
        from scripts.modal_runtime import COMMANDS
        cfg = OmegaConf.load(ROOT / "promera2" / "inference" / COMMANDS[args.command][1])
        from promera2.utils.config import merge_overrides
        validate_references(merge_overrides(cfg, overrides), inputs)
    paths = sorted(Path(args.weights).resolve().rglob("*.safetensors"))
    if not paths:
        raise ValueError("weights folder contains no released safetensors")
    hashes = {}
    for path in paths:
        sha = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                sha.update(block)
        hashes[path.relative_to(Path(args.weights).resolve()).as_posix()] = sha.hexdigest()
    jobs = shard_jobs(inputs, args.command, args.workers, 100000 if args.budget_hours_per_target else args.num_designs,
                      budget_hours=args.budget_hours_per_target)
    source = source_manifest(ROOT)
    for index, job in enumerate(jobs):
        job.update({"command": args.command, "source": source, "overrides": overrides,
                    "weights": str(Path(args.weights).resolve()), "weight_sha256": hashes})
        atomic_json(out / "plan" / f"job{index:04d}.json", {"job": job, "root": str(out / job["shard"])})
    atomic_json(out / "plan" / "manifest.json", {"workers": len(jobs), "job_pattern": "job%04d.json", "weight_sha256": hashes})
    print(json.dumps({"workers": len(jobs), "array": f"0-{len(jobs)-1}", "plan": str(out / "plan")}))


if __name__ == "__main__":
    main()
