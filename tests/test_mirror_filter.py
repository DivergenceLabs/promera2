"""Contact geometry and policy integration, without model weights."""
import json

import numpy as np
import pytest

from promera2.utils import mirror_check as mirror
from promera2.inference import nanobody_score as score
from test_nanobody_design import settings, TARGET, PROMPT, SEQUENCE, sampled, diagnostic_samples


def test_reference_reflection_and_invalid_contacts():
    parent = np.array([[0., 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]])
    pairs = [[i, i] for i in range(4)]
    assert mirror.score_pairs(pairs, parent, parent)["call"] == "normal"
    assert mirror.score_pairs(pairs, parent, parent * [-1, 1, 1])["call"] == "flipped"
    assert mirror.score_pairs(pairs[:3], parent, parent)["call"] == "invalid"
    assert mirror.score_pairs([], parent, parent)["call"] == "invalid"


@pytest.mark.parametrize("calls,expected", [(["flipped", "normal"], "mixed"),
    (["flipped", "flipped", "normal", "invalid"], "mixed"), (["invalid"], "unresolved"),
    (["normal", "normal"], "normal"), (["normal", "invalid"], "unresolved"),
    (["normal", "normal", "normal", "flipped"], "mixed")])
def test_heuristic_requires_unanimous_normal(calls, expected):
    assert mirror.consensus({str(i): {"mirror_trunk": {"call": call}} for i, call in enumerate(calls)})["consensus_call"] == expected


@pytest.mark.parametrize("policy,call,rejected", [("trunk", "flipped", True),
    ("trunk", "invalid", True), ("trunk", "normal", False), ("none", "flipped", False),
    ("diffusion", "flipped", True), ("diffusion", "normal", False), ("diffusion", "unresolved", True)])
def test_rejected_and_retained_have_same_outputs(tmp_path, monkeypatch, policy, call, rejected):
    cfg = settings(**{"scoring.mirror_filter": {"policy": policy}, "scoring.save_structure": True,
                      "scoring.save_pae": True})
    task = score.ScoringTask(cfg, "a")
    task.checkpoint = lambda primary, name: name
    def fake_score(*args, **kwargs):
        result = {"iptm": 0.8}
        if policy == "trunk":
            result["_mirror_pairs"] = []
        if policy == "diffusion":
            result["_authoritative_samples"] = [{**diagnostic_samples()[0], "sample_handedness": call}]
        return result, {"pae": np.zeros(1)}, [sampled(mirrored="B")]
    monkeypatch.setattr(score, "score_one", fake_score)
    monkeypatch.setattr(score, "heuristic_call", lambda *args, **kwargs: {"call": call, "score": 1.0})
    path = tmp_path / "score.json"
    record = {"input": {"target": TARGET}, "settings": task.settings, "sequence": SEQUENCE}
    task.score(None, path, record, TARGET, PROMPT)
    saved = json.loads(path.read_text())
    assert saved["mean"] == {"iptm": 0.8}
    assert set(saved["scores"]) == {"a", "b"}
    assert saved["mirror_filter"]["rejected"] == rejected
    assert (tmp_path / "discarded.json").exists() == rejected
    assert len(list(tmp_path.glob("*.cif"))) == len(list(tmp_path.glob("*.npz"))) == 2
    assert task.complete(path, record["input"])


def test_unknown_policy_fails_early():
    with pytest.raises(ValueError, match="policy"):
        score.ScoringTask(settings(**{"scoring.mirror_filter": {"policy": "typo"}}), "a")


def test_reference_files_and_exact_framework_validation(tmp_path):
    from tinyprot.structure import Structure
    parent = Structure.from_schema({"B": {"type": "protein", "sequence": SEQUENCE}})
    target = Structure.from_schema(TARGET)
    rng = np.random.default_rng(42)
    for structure in (parent, target):
        for chain in structure.chains.values():
            chain.coords[:] = rng.normal(size=chain.coords.shape)
            chain.mask[:] = chain.aname != ""
    parent_path, target_path = tmp_path / "parent.cif", tmp_path / "target.cif"
    parent.to_mmcif(str(parent_path), metadata=True)
    target.to_mmcif(str(target_path), metadata=True)
    cfg = settings(**{"scoring.mirror_filter": {"policy": "trunk",
        "binder_structure": str(parent_path), "target_structure": str(target_path)}})
    record = {"sequence": SEQUENCE, "binder_prompt": PROMPT}
    # Target names resolve only against an explicitly supplied directory.
    cfg.target_structure_dir = str(tmp_path)
    cfg.scoring.mirror_filter.target_structure = None
    assert mirror.target_reference(TARGET, cfg, "target").shape == (len(TARGET["A"]["sequence"]), 3)
    cfg.target_structure_dir = None
    assert mirror.target_reference(TARGET, cfg, str(target_path)).shape == (len(TARGET["A"]["sequence"]), 3)
    with pytest.raises(ValueError, match="target_structure_dir"):
        mirror.target_reference(TARGET, cfg, "target")
    cfg.scoring.mirror_filter.target_structure = str(target_path)
    result = mirror.heuristic_call([[i, i] for i in range(8)], record, TARGET, cfg)
    assert result["mapped_pairs"] == 8 and result["call"] in ("normal", "flipped")
    with pytest.raises(ValueError, match="framework"):
        mirror.heuristic_call([], {**record, "binder_prompt": "V" + PROMPT[1:]}, TARGET, cfg)
    with pytest.raises(ValueError, match="exact sequence"):
        mirror.heuristic_call([], record, {"A": {"sequence": "V" * 20}}, cfg)


@pytest.mark.parametrize("policy,save_structure,expected_samples", [
    ("none", False, 0), ("none", True, 1), ("trunk", False, 0),
    ("trunk", True, 1), ("diffusion", False, 5), ("diffusion", True, 5)])
@pytest.mark.parametrize("extra_chain", [False, True])
def test_score_one_exports_contacts_and_obeys_diffusion_and_save_policy(monkeypatch, policy, save_structure, expected_samples, extra_chain):
    from types import SimpleNamespace
    import torch
    from omegaconf import OmegaConf
    target = {**TARGET, **({"C": {"type": "protein", "sequence": "GAS"}} if extra_chain else {})}
    struct, feats, binder, _ = score.prepare_complex(target, PROMPT, "B")
    n = feats["restype"].shape[-1]
    logits = torch.full((1, n, n, 64), -20.)
    logits[..., 0] = 20.  # every pair is below 12 A
    draws = []
    def sample_diffusion(features, folded, sampling):
        count = int(sampling.diffusion_samples)
        draws.append(count)
        return {"sample_atom_coords": torch.zeros(count, features["atom_pad_mask"].shape[-1], 3)}
    model = SimpleNamespace(device=torch.device("cpu"),
        cfg=OmegaConf.create({"model": {"min_dist": 2., "max_dist": 22.}, "diffusion": {}}),
        pairformer_forward=lambda *args, **kwargs: {"pdistogram": [logits]},
        trunk_confidence_module=lambda *args, **kwargs: {"pae": torch.zeros(1, n, n), "pae_logits": logits},
        sample_diffusion=sample_diffusion)
    monkeypatch.setattr(score, "compute_agg_confidence", lambda *args, **kwargs: {"iptm": {f"0_{len(target)}": .8}, "complex_iptm": .8})
    monkeypatch.setattr(score, "authoritative_samples", lambda *args, **kwargs: diagnostic_samples())
    cfg = settings(**{"scoring.mirror_filter": {"policy": policy}, "scoring.save_structure": save_structure})
    result, _, structures = score.score_one(model, target, SEQUENCE, PROMPT, cfg)
    assert draws == ([expected_samples] if expected_samples else [])
    assert len(structures) == expected_samples
    assert result["contact_pairs"] == [[f"B:{b + 1}", f"{chain}:{t + 1}"]
                                       for b in range(len(SEQUENCE))
                                       for chain, data in target.items()
                                       for t in range(len(data["sequence"]))]
    assert "trunk_contact_pairs" not in result


def test_trunk_parent_must_match_framework(tmp_path):
    from tinyprot.structure import Structure
    parent = Structure.from_schema({"B": {"type": "protein", "sequence": SEQUENCE}})
    chain = parent.chains["B"]
    chain.coords[:] = np.random.default_rng(13).normal(size=chain.coords.shape)
    chain.mask[:] = chain.aname != ""
    path = tmp_path / "parent.cif"
    parent.to_mmcif(str(path), metadata=True)
    record = {"framework": "my-parent", "sequence": SEQUENCE, "binder_prompt": PROMPT}
    for policy in ("trunk",):
        cfg = settings(**{"scoring.mirror_filter": {"policy": policy, "framework_structures": {"my-parent": str(path)}}})
        sequence, xyz = mirror.parent_reference(record, cfg)
        assert sequence == SEQUENCE and len(xyz) == len(SEQUENCE)
        with pytest.raises(FileNotFoundError, match="asset"):
            mirror.parent_reference({**record, "framework": "wrong-name"}, cfg)
        with pytest.raises(ValueError, match="differs from exact parent"):
            mirror.parent_reference({**record, "binder_prompt": "V" + PROMPT[1:]}, cfg)


def test_preflight_checks_all_frameworks_before_model_loading(tmp_path, monkeypatch):
    from promera2.inference import nanobody_design as design
    cfg = settings(**{"scoring.mirror_filter": {"policy": "trunk", "framework_structures": {}},
                      "sampling": {"framework_pool": None}})
    cfg.pop("refine")
    monkeypatch.setattr(design, "load_frameworks", lambda *args: [{"name": "missing", "prompt": PROMPT}])
    with pytest.raises(FileNotFoundError, match="asset"):
        mirror.validate_references(cfg, [TARGET])


@pytest.mark.parametrize("name", ["nanobody_design", "nanobody_refine", "nanobody_score"])
def test_framework_map_overrides_are_open_but_other_settings_are_strict(name):
    from pathlib import Path
    from omegaconf import OmegaConf
    from omegaconf.errors import ConfigKeyError
    from promera2.utils.config import merge_overrides
    cfg = OmegaConf.load(Path(score.__file__).with_name(name + ".yaml"))
    changed = merge_overrides(cfg, {"scoring": {"mirror_filter": {"framework_structures": {"parent": "/parent.cif"}}}})
    assert changed.scoring.mirror_filter.framework_structures.parent == "/parent.cif"
    with pytest.raises(ConfigKeyError):
        merge_overrides(cfg, {"scoring": {"typo": True}})


def phi_sample(positive, sequence=None, binder="SSSG" * 8):
    """A sample whose target chain A has a positive phi at the residues marked in positive, and a binder chain B."""
    from tinyprot.structure import Structure
    positive = np.asarray(positive, dtype=bool)
    struct = Structure.from_schema({"A": {"type": "protein", "sequence": sequence or "S" * len(positive)},
                                    "B": {"type": "protein", "sequence": binder}})
    for chain, marks in ((struct.chains["A"], positive), (struct.chains["B"], np.zeros(len(binder), dtype=bool))):
        count = len(marks)
        # N one step along x from the last C, then CA, then C: phi has the sign of the z component of the step to C
        steps = np.stack([np.tile([1.0, 0, 0], (count, 1)), np.tile([1.0, 1, 0], (count, 1)),
                          np.stack([np.ones(count), np.zeros(count), np.where(marks, 1.0, -1.0)], axis=1)], axis=1)
        # Vary bond lengths so the C-alpha trace is not planar, while preserving phi signs.
        steps[:, 1, 1] *= 1 + np.arange(count) % 7 / 10
        steps[:, 2, 2] *= 1 + np.arange(count) % 5 / 10
        chain.coords[:, :3] = steps.reshape(3 * count, 3).cumsum(0).reshape(count, 3, 3)
        chain.mask[:, :3] = True
    return struct


def marks(length, positions):
    positive = np.zeros(length, dtype=bool)
    positive[list(positions)] = True
    return positive


@pytest.mark.parametrize("positive,sequence,handedness,fraction,stretch", [
    (marks(300, []), None, "normal", 0.0, 0.0),
    (marks(300, range(300)), None, "flipped", 1.0, 1.0),
    (marks(300, range(100, 130)), None, "flipped", 0.1, 0.75),        # one reflected domain in a longer chain
    (marks(300, range(5, 300, 10)), None, "normal", 0.1, 0.1),        # as many positive phi, spread over the chain
    (marks(300, range(100, 110)), None, "normal", 0.033, 0.25),       # a stretch at the cutoff is not above it
    (marks(300, range(100, 111)), None, "flipped", 0.037, 0.275),
    (marks(41, range(1, 41, 5)), None, "normal", 0.2, 0.2),           # a whole chain at the cutoff is not above it
    (marks(41, [*range(1, 41, 5), 2]), None, "flipped", 0.225, 0.225),
    (marks(31, range(1, 31, 5)), None, "normal", 0.2, 0.2),           # a chain shorter than one stretch
    (marks(60, range(2, 60, 3)), "SSG" * 20, "normal", 0.0, 0.0),     # glycine is not counted
    (marks(120, range(20, 81, 6)), "SG" * 60, "flipped", 0.186, 0.275),  # a stretch is 40 residues other than glycine
])
def test_target_chain_phi_call(positive, sequence, handedness, fraction, stretch):
    result = mirror.target_chain_handedness(phi_sample(positive, sequence), "B")
    assert result["target_handedness"] == handedness and set(result["target_chains"]) == {"A"}
    assert result["target_chains"]["A"] == {"positive_phi_fraction": fraction, "stretch_positive_phi_fraction": stretch,
                                            "handedness": handedness}


def test_target_chain_phi_call_skips_the_binder_and_short_chains():
    reflected_binder = sampled(mirrored="B")
    assert mirror.target_chain_handedness(reflected_binder, "B")["target_handedness"] == "normal"
    assert mirror.target_chain_handedness(reflected_binder, "A")["target_handedness"] == "flipped"
    short = mirror.target_chain_handedness(phi_sample(marks(20, range(20))), "B")
    assert short == {"target_handedness": "normal", "target_chains": {}}
    assert mirror.target_chain_handedness(phi_sample(marks(21, range(21))), "B")["target_handedness"] == "flipped"


def test_one_reflected_chain_among_several_flips_the_sample():
    sample = phi_sample(marks(300, []))
    sample.chains["C"] = phi_sample(marks(300, range(300))).chains["A"]
    result = mirror.target_chain_handedness(sample, "B")
    assert result["target_handedness"] == "flipped"
    assert {name: chain["handedness"] for name, chain in result["target_chains"].items()} == {"A": "normal", "C": "flipped"}


def test_bundled_structures_are_normal_and_their_reflections_flipped():
    from tinyprot.structure import Structure
    from promera2.utils import assets
    paths = [*(assets.EXAMPLES / "targets").glob("*.cif"), *(assets.EXAMPLES / "frameworks").glob("*.cif")]
    assert len(paths) == 35
    for path in paths:
        struct = Structure.from_mmcif(str(path), model_num=1)
        assert mirror.target_chain_handedness(struct, None)["target_handedness"] == "normal"
        for chain in struct.chains.values():
            chain.coords[..., 0] *= -1
        assert mirror.target_chain_handedness(struct, None)["target_handedness"] == "flipped"


def test_reflected_target_chain_rejects_the_sample(tmp_path):
    import copy
    from omegaconf import OmegaConf
    samples = [phi_sample(marks(300, [])), phi_sample(marks(300, range(100, 130)))]
    cfg = OmegaConf.create({"scoring": {"seed": 0}})
    rows = mirror.authoritative_samples(samples, cfg, "B")
    assert [row["sample_handedness"] for row in rows] == ["normal", "normal"]
    assert [row["target_handedness"] for row in rows] == ["normal", "flipped"]
    summary = mirror.classify_hero_group([{**row, "design_name": "candidate", "hero": "a"} for row in rows])
    assert summary["sample_call"] == "flipped" and summary["flipped_target_samples"] == 1
    assert mirror.classify_hero_group([{**rows[0], "design_name": "candidate", "hero": "a"}])["sample_call"] == "normal"


@pytest.mark.parametrize("determinant", [1, -1])
def test_shared_rigid_fit_handles_rotation_translation_and_reflection(determinant):
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(30, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation[:, -1] *= determinant / np.linalg.det(rotation)
    transformed = xyz @ rotation + [4., -2., 1.]
    assert mirror.orthogonal_rmsd(xyz, transformed, determinant) < 1e-12
    assert mirror.orthogonal_rmsd(xyz, transformed, -determinant) > .1


@pytest.mark.parametrize("positions, expected", [(range(120), "flipped"), (range(50, 61), "normal")])
def test_vhh_phi_checks_whole_chain_not_segments(positions, expected):
    import copy
    from omegaconf import OmegaConf
    normal = phi_sample(marks(300, []), binder="S" * 120)
    altered = copy.deepcopy(normal)
    binder = altered.chains["B"]
    # Flip C around CA in z, preserving every CA and thus the whole-VHH parent fit.
    ids = list(positions)
    binder.coords[ids, 2, 2] = 2 * binder.coords[ids, 1, 2] - binder.coords[ids, 2, 2]
    cfg = OmegaConf.create({"scoring": {"seed": 0}})
    rows = mirror.authoritative_samples([normal, altered], cfg, "B")
    assert [row["sample_handedness"] for row in rows] == ["normal", expected]
    assert [row["target_handedness"] for row in rows] == ["normal", "normal"]
    assert [row["binder_phi"]["handedness"] for row in rows] == ["normal", expected]
    assert mirror.authoritative_summary(rows[:1], "critic")["sample_call"] == "normal"
    summary = mirror.authoritative_summary(rows, "critic")
    assert summary["sample_call"] == expected and summary["flipped_binder_phi_samples"] == int(expected == "flipped")
    assert summary["flipped_target_samples"] == 0
    if len(ids) < 120:
        assert rows[1]["binder_phi"]["positive_phi_fraction"] < .2
        assert rows[1]["binder_phi"]["stretch_positive_phi_fraction"] > .25
        assert mirror.chain_phi_handedness(binder)["handedness"] == "flipped"  # target rule still checks segments


def test_new_vhh_phi_policy_cannot_resume_old_diffusion_outputs(tmp_path):
    cfg = settings(**{"scoring.mirror_filter.policy": "diffusion"})
    task = score.ScoringTask(cfg, "a")
    assert task.settings["scoring"]["mirror_diagnostic_version"] == "any_reflected_sample_v6"
    old = json.loads(json.dumps(task.settings))
    old["scoring"]["mirror_diagnostic_version"] = "any_reflected_sample_v5"
    path = tmp_path / "score.json"
    source = {"target": TARGET}
    path.write_text(json.dumps({"input": source, "settings": old}))
    with pytest.raises(ValueError, match="other settings"):
        task.saved(path, source)
    for policy in ["none", "trunk"]:
        assert "mirror_diagnostic_version" not in score.method_settings(settings(**{"scoring.mirror_filter.policy": policy}))["scoring"]
