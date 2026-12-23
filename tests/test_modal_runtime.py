"""Offline shard planning, persistence, budget and native-task integration."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts import modal_runtime as runtime

INPUT = {"target": {"A": {"type": "protein", "sequence": "ACDE"}}}


def test_budget_split_and_fixed_file_shards():
    jobs = runtime.shard_jobs({"a": INPUT, "b": INPUT}, "design", 4, 100000, budget_hours=8)
    assert len(jobs) == 8
    assert sum(job["budget_seconds"] for job in jobs[:4]) == 8 * 3600
    fixed = runtime.shard_jobs({str(i): INPUT for i in range(5)}, "refine", 2, 1)
    names = [name for job in fixed for name in job["inputs"]]
    assert sorted(names) == list("01234") and len(set(names)) == 5
    with pytest.raises(ValueError):
        runtime.shard_jobs({"a": INPUT}, "refine", 1, 1, budget_hours=1)


def test_clock_recovery_cannot_reset_budget(tmp_path):
    state = runtime.read_clock(tmp_path, "id")
    state.update(spent_seconds=30., in_flight=True)
    runtime.save_clock(tmp_path, state, lambda: None)
    (tmp_path / "clock.json").write_bytes(b"\x00")
    with pytest.raises(ValueError, match="unrecorded"):
        runtime.read_clock(tmp_path, "id")
    recovered = runtime.read_clock(tmp_path, "id", 5.)
    assert recovered["spent_seconds"] == 35 and not recovered["in_flight"]
    with pytest.raises(ValueError, match="identity"):
        runtime.read_clock(tmp_path, "other", 5.)


def test_corrupt_artifacts_are_preserved_and_rejection_marker_invalidated(tmp_path):
    root = tmp_path / "candidates"
    folder = root / "sample1"
    folder.mkdir(parents=True)
    (folder / "design.json").write_text(json.dumps({"sequence": "ACDE"}))
    (folder / "pae_a.npz").write_bytes(b"broken")
    (folder / "discarded.json").write_text("{}")
    runtime.quarantine(root)
    assert (folder / "design.json").exists()
    assert not (folder / "pae_a.npz").exists() and not (folder / "discarded.json").exists()
    assert len(list((tmp_path / "quarantine").rglob("pae_a.npz"))) == 1


@pytest.mark.parametrize("budget,load_seconds,candidate_seconds,samples,expected", [
    (30., 1., 2., 3, 3),     # full fixed count within budget
    (40., 5., 10., 10, 3),   # stop when a measured 12.5-second reserve no longer fits
    (10., 1., 15., 10, 1),   # finish the admitted first design even when it overruns
])
def test_native_worker_is_warm_and_resume_skips_finished_candidates(
        tmp_path, monkeypatch, budget, load_seconds, candidate_seconds, samples, expected):
    from promera2 import inference
    from promera2.inference import nanobody_score
    loads = []
    clock = {"seconds": 0.}
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: clock["seconds"],
        time=lambda: 1700000000. + clock["seconds"]))
    class Model:
        device = torch.device("cpu")
        def to(self, *args): return self
        def eval(self): return self
        def requires_grad_(self, *args): return self
        def transfer_batch_to_device(self, batch, *args): return batch
    class Task:
        def __init__(self, cfg):
            self.cfg = cfg
            self.items = [(file, i) for file in sorted(Path(cfg.input).glob("*.json"))
                          for i in range(1, cfg.sampling.num_designs + 1)
                          if not self.complete(self.paths(file.stem, i)[0], INPUT)]
        def __len__(self): return len(self.items)
        def read(self, path): return json.loads(path.read_text())
        def paths(self, name, index): return [Path(self.cfg.output) / name / f"sample{index}" / "design.json"]
        def complete(self, path, source): return Path(path).exists()
        def __getitem__(self, index):
            file, sample = self.items[index]
            return {"name": file.stem, "index": sample}
        def load_model(self):
            loads.append(1)
            clock["seconds"] += load_seconds
            return Model()
        def run_batch(self, model, batch):
            clock["seconds"] += candidate_seconds
            path, = self.paths(batch["name"][0], batch["index"][0])
            nanobody_score.write_record(path, {"sequence": "ACDE", "input": INPUT, "mean": {"cdr_iptm": .9}})
    monkeypatch.setattr(inference, "NanobodyDesign", Task)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *args: SimpleNamespace(name="test", total_memory=1))
    job = {"command": "design", "inputs": {"a": INPUT}, "samples": samples, "overrides": {},
           "budget_seconds": budget}
    commits = []
    result = runtime.execute(job, tmp_path / "worker", lambda: commits.append(1))
    assert result["completed_applications"] == expected and len(loads) == 1 and commits
    assert result["completed_application_seconds"] == expected * candidate_seconds
    assert result["spent_seconds"] == load_seconds + expected * candidate_seconds
    assert result["remaining_seconds"] == max(0., budget - result["spent_seconds"])
    assert result["overrun_seconds"] == max(0., result["spent_seconds"] - budget)
    again = runtime.execute(job, tmp_path / "worker", lambda: None)
    assert again["completed_applications"] == 0 and len(loads) == 1
    assert again["spent_seconds"] >= result["spent_seconds"]
    assert len((tmp_path / "worker" / "jobs.jsonl").read_text().splitlines()) == expected


def test_slurm_plans_are_immutable_and_execute_one_shard(tmp_path, monkeypatch):
    from scripts import run_shard
    inputs, weights = tmp_path / "inputs", tmp_path / "weights"
    inputs.mkdir(); weights.mkdir()
    (inputs / "target.json").write_text(json.dumps(INPUT))
    (weights / "model.safetensors").write_bytes(b"test planning hashes only")
    output = tmp_path / "run"
    args = ["plan", "--input-dir", str(inputs), "--output", str(output), "--weights", str(weights),
            "--workers", "2", "--budget-hours-per-target", "1",
            "--overrides-json", '{"scoring":{"mirror_filter":{"policy":"none"}}}']
    run_shard.main(args)
    manifest = json.loads((output / "plan" / "manifest.json").read_text())
    assert manifest["workers"] == 2
    with pytest.raises(ValueError, match="empty"):
        run_shard.main(args)
    calls = []
    monkeypatch.setattr(run_shard, "execute", lambda job, root: calls.append((job, root)) or {"status": "tested"})
    run_shard.main(["run", "--job", str(output / "plan" / "job0000.json")])
    assert len(calls) == 1 and calls[0][0]["budget_seconds"] == 1800


def test_modal_uses_one_volume_and_explicit_input_paths(tmp_path):
    pytest.importorskip("modal")
    from scripts import modal_inference
    assert set(modal_inference.volumes) == {"/data"}
    assert modal_inference.volumes["/data"] is modal_inference.results
    bundle, files, _ = modal_inference.bundle_inputs("examples/targets/IL7R.json", "", {})
    assert set(bundle["inputs"]) == {"IL7R"}
    assert not files  # default parent templates are packaged with the release
    reference = tmp_path / "IL7R.cif"
    reference.write_text("first reference")
    overrides = {"target_structure_dir": str(tmp_path)}
    bundle, files, first = modal_inference.bundle_inputs("examples/targets/IL7R.json", "", overrides)
    assert files == {"target-structures/IL7R.cif": b"first reference"}
    assert bundle["overrides"]["target_structure_dir"].endswith(f"/{first}/target-structures")
    reference.write_text("changed reference")
    _, _, changed = modal_inference.bundle_inputs("examples/targets/IL7R.json", "", overrides)
    assert changed != first


def test_modal_preflight_reloads_before_opening_taxonomy(monkeypatch):
    """Reloading after TinyProt imports fails with its live LMDB handle on Modal."""
    pytest.importorskip("modal")
    import importlib
    from types import SimpleNamespace
    from scripts import modal_inference
    events = []
    monkeypatch.setattr(modal_inference, "results", SimpleNamespace(reload=lambda: events.append("reload")))
    original = importlib.import_module
    def guarded_import(name, *args, **kwargs):
        if name == "tinyprot.structure":
            events.append("taxonomy import")
            assert events == ["reload", "taxonomy import"]
            raise RuntimeError("stop before model files")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(importlib, "import_module", guarded_import)
    with pytest.raises(RuntimeError, match="stop before model files"):
        modal_inference.check.local()
