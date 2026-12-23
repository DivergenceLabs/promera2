"""Bundled names, native JSON schemas and exact parent references without GPU work."""
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf
import pytest

from promera2.utils import assets
from promera2.utils.mirror_check import parent_reference, validate_references
from promera2.inference.nanobody_design import load_frameworks, NanobodyDesign
from promera2.inference.cofolding import CofoldingTask
from promera2.inference.nanobody_score import NanobodyScore
from promera2.inference.nanobody_refine import NanobodyRefine

INFERENCE = Path(__file__).resolve().parents[1] / "promera2" / "inference"


def test_all_framework_names_have_exact_parent_structures():
    frameworks = load_frameworks()
    assert len(frameworks) == 15
    cfg = OmegaConf.load(INFERENCE / "nanobody_design.yaml")
    for row in frameworks:
        sequence, xyz = parent_reference({"framework": row["name"], "sequence": row["prompt"].replace("#", "A"),
                                          "binder_prompt": row["prompt"]}, cfg)
        assert len(sequence) == len(xyz) == len(row["prompt"])


def test_all_target_jsons_preserve_the_published_construct():
    paths = sorted((assets.asset_root() / "targets" / "metadata").glob("*.json"))
    assert len(paths) == 20
    for path in paths:
        record = json.loads(path.read_text())
        schema = json.loads((assets.asset_root() / "targets" / path.name).read_text())
        assert schema == record["target_chains"]
        assert hashlib.sha256(schema["A"]["sequence"].encode()).hexdigest() == record["sequence_sha256"]
        assert assets.asset_file("targets", path.stem).is_file()


def test_native_tasks_accept_bundled_names_and_single_json_files(tmp_path):
    for cls, yaml, input_value in ((NanobodyDesign, "nanobody_design.yaml", str(assets.EXAMPLES / "targets/IL7R.json")),
        (CofoldingTask, "cofolding.yaml", str(assets.EXAMPLES / "targets/IL7R.json")),
        (NanobodyRefine, "nanobody_refine.yaml", str(INFERENCE.parents[1] / "examples/refine/IL7R.json")),
        (NanobodyScore, "nanobody_score.yaml", str(INFERENCE.parents[1] / "examples/score/IL7R.json"))):
        cfg = OmegaConf.load(INFERENCE / yaml)
        cfg.input, cfg.output = input_value, str(tmp_path / yaml)
        if cls != CofoldingTask:
            cfg.target_structure_dir = str(assets.EXAMPLES / "targets")
        task = cls(cfg)
        assert len(task) == 1
        if cls != CofoldingTask:
            validate_references(cfg)
    assert assets.input_paths(assets.EXAMPLES / "targets/IL7R.json")[0].is_file()


def test_input_names_and_missing_target_directories_fail_explicitly(tmp_path):
    for name in ("NOT_A_TARGET", "IL7R"):
        with pytest.raises(FileNotFoundError, match="explicit JSON"):
            assets.input_paths(name)
    with pytest.raises(ValueError, match="target_structure_dir"):
        assets.target_structure_file("IL7R", None)
    with pytest.raises(FileNotFoundError, match="target reference"):
        assets.target_structure_file("IL7R", tmp_path)
    with pytest.raises(ValueError, match="single file stem"):
        assets.target_structure_file("../IL7R", tmp_path)
    target = tmp_path / "IL7R.cif"
    target.write_text("explicit reference")
    assert assets.target_structure_file("IL7R", tmp_path) == target


def test_surface_annotation_maps_reference_to_input_positions():
    surface = assets.target_surface(assets.EXAMPLES / "targets/IL7R.json", assets.EXAMPLES / "targets")
    assert surface and all(label.startswith("A:") and 1 <= int(label[2:]) <= 219 for label in surface)
    incomplete = assets.target_surface(assets.EXAMPLES / "targets/IL1RL1.json", assets.EXAMPLES / "targets")
    assert incomplete and all(int(label[2:]) <= 305 for label in incomplete)


def test_framework_directory_override_is_explicit_and_checked(tmp_path):
    import shutil
    from promera2.utils.config import merge_overrides
    row = load_frameworks()[0]
    cfg = merge_overrides(OmegaConf.load(INFERENCE / "nanobody_design.yaml"),
                          {"framework_structure_dir": str(tmp_path)})
    record = {"framework": row["name"], "sequence": row["prompt"].replace("#", "A"),
              "binder_prompt": row["prompt"]}
    with pytest.raises(FileNotFoundError, match="parent framework reference"):
        parent_reference(record, cfg)
    shutil.copyfile(assets.asset_file("frameworks", row["name"]), tmp_path / f"{row['name']}.cif")
    sequence, xyz = parent_reference(record, cfg)
    assert len(sequence) == len(xyz) == len(row["prompt"])
    for name in ("nanobody_design", "nanobody_refine", "nanobody_score"):
        defaults = OmegaConf.load(INFERENCE / f"{name}.yaml")
        assert defaults.target_structure_dir is None and defaults.framework_structure_dir is None
        assert defaults.scoring.save_structure is False
        assert defaults.scoring.mirror_filter.policy == "none"


def test_standalone_scoring_accepts_external_binder_without_reference_structures(tmp_path, monkeypatch):
    from promera2.utils import mirror_check
    path = tmp_path / "external.json"
    path.write_text(json.dumps({"target": {"A": {"type": "protein", "sequence": "ACDE"}},
                                "binders": {"external": {"sequence": "ACDE"}}}))
    cfg = OmegaConf.load(INFERENCE / "nanobody_score.yaml")
    cfg.input, cfg.output = str(path), str(tmp_path / "scores")
    monkeypatch.setattr(mirror_check, "parent_reference", lambda *args: pytest.fail("unexpected reference lookup"))
    task = NanobodyScore(cfg)
    assert len(task) == 1 and cfg.scoring.mirror_filter.policy == "none"
    assert cfg.scoring.save_structure is False
    mirror_check.validate_references(cfg)


def test_refinement_examples_identify_parent_frameworks():
    for path in (assets.EXAMPLES / "refine").glob("*.json"):
        spec = json.loads(path.read_text())
        assert spec["binder"]["framework"]
        assert assets.asset_file("frameworks", spec["binder"]["framework"]).is_file()
