"""The design method on CPU: metrics, the two optimizers, refinement, epitope options and resumable records.
A small differentiable stub stands in for the model; no weights are needed."""

import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tinyprot.feature import _ntoks
from tinyprot.structure import Structure

from promera2.inference import metrics
from promera2.inference import nanobody_design as design
from promera2.inference import nanobody_refine as refine
from promera2.inference import nanobody_score as score

TARGET = {"A": {"type": "protein", "sequence": "ACDEFGHIKLMNPQRSTVWY"}}
PROMPT = "AA###GG##VV####LL"
SEQUENCE = "AARNDGGQEVVGHILLL"


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_pae_logits = torch.nn.Linear(8, 64)

    def pairformer_stack(self, z, pair_mask):
        return z


class Model(torch.nn.Module):
    """A pair representation that depends on the soft sequence, read by a PAE head and a distogram head."""

    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(_ntoks, 8)
        self.to_distogram = torch.nn.Linear(8, 64)
        self.pairformer_module = torch.nn.Identity()
        self.esmc_pair_embedder = torch.nn.Identity()
        self.trunk_confidence_module = Head()
        self.cfg = OmegaConf.create({"model": {"min_dist": 2.0, "max_dist": 22.0}})
        self.calls = 0
        self.eval().requires_grad_(False)

    def pairformer_forward(self, inputs, recycling_steps):
        self.calls += 1
        single = self.projection(inputs["restype_soft"])
        single = single + single.mean(1, keepdim=True)
        z = self.esmc_pair_embedder(single[:, :, None] + single[:, None, :])
        return {"z": z, "pdistogram": [self.to_distogram(z)]}


def settings(**changes):
    cfg = OmegaConf.create({
        "design": {"checkpoints": ["g", "h"], "strategy": "probs", "objective": "cdr_iptm", "steps": 6,
                   "recycling_steps": 1, "lm_dropout": 0.5, "confidence_weight": 1.0, "allow_cysteine": False,
                   "probs": {"step_scale": 0.3, "init_noise": 0.01}},
        "refine": {"strategy": "probs", "n_fork": 3,
                   "temperature": {"min": 0.01, "max": 1.15, "start": "min", "apex_fraction": 0.5},
                   "logit": {"one_hot_init_scale": 0.8},
                   "probs": {"step_scale": 0.1, "step_follows_temperature": True}},
        "epitope": {"mode": "hotspot_restricted", "weight": 0.0, "scanning": {"enabled": False, "radius_angstrom": 10.0}},
        "scoring": {"mirror_filter": {"policy": "diffusion"}, "checkpoints": ["a", "b"], "recycling_steps": 4, "seed": 0, "save_pae": False, "save_structure": False},
        "binder_chain": "B"})
    for key, value in changes.items():
        OmegaConf.update(cfg, key, value)
    return cfg


@pytest.fixture(scope="module")
def complex_features():
    torch.manual_seed(0)
    np.random.seed(0)
    return score.prepare_complex(TARGET, PROMPT, "B")


def sampled(mirrored=""):
    """A structure of two chains whose backbone atoms are placed so that every phi angle has a chosen sign:
    negative as in a natural fold and positive for the chains in mirrored, and the other way round at glycines."""
    struct = Structure.from_schema({name: {"type": "protein", "sequence": "SSSG" * 8} for name in "AB"})
    for name, chain in struct.chains.items():
        sign = np.where(chain.rname == "GLY", -1.0, 1.0) * (1 if name in mirrored else -1)
        # N one step along x from the last C, then CA, then C: phi has the sign of the z component of the step to C
        steps = np.stack([np.tile([1.0, 0, 0], (32, 1)), np.tile([1.0, 1, 0], (32, 1)),
                          np.stack([np.ones(32), np.zeros(32), sign], axis=1)], axis=1)
        chain.coords[:, :3] = steps.reshape(96, 3).cumsum(0).reshape(32, 3, 3)
        chain.mask[:, :3] = True
    return struct


def diagnostic_samples(flipped=False):
    return [{"sample_index": 0, "seed": 0, "sample_handedness": "flipped" if flipped else "normal"}]


def test_prompt_marks_the_designable_tokens(complex_features):
    _, feats, binder, mutable = complex_features
    assert int(binder.sum()) == len(PROMPT) and int(mutable.sum()) == PROMPT.count("#")
    assert torch.equal(mutable, metrics.prompt_mask(feats, binder, PROMPT))  # the designable positions are the CDRs
    positions = feats["residue_index"][0, mutable[0]].tolist()
    assert all(PROMPT[position - 1] == "#" for position in positions)


@pytest.mark.parametrize("strategy", ["probs", "logit"])
def test_design_optimizes_only_the_marked_positions(complex_features, strategy):
    _, feats, binder, mutable = complex_features
    models = [Model(), Model()]
    cfg = settings(**{"design.strategy": strategy})
    best = design.optimize_binder(models, feats, binder, mutable, cfg, seed=13, hotspots=torch.zeros_like(binder))
    probabilities = best["probabilities"][0, mutable[0]]
    assert torch.allclose(probabilities.sum(-1), torch.ones(len(probabilities)), atol=1e-5) and (probabilities >= 0).all()
    assert (probabilities[:, design.AMINO_ACIDS.index("C")] == 0).all()
    sequence = design.designed_sequence(best["probabilities"], PROMPT, feats, binder)
    assert all(new == old for new, old in zip(sequence, PROMPT) if old != "#") and "C" not in sequence[2:5]
    assert all(model.calls > 0 for model in models) and sum(model.calls for model in models) == 6
    assert not any(module.training for model in models for module in model.modules())


def test_design_is_reproducible_from_its_seed(complex_features):
    _, feats, binder, mutable = complex_features

    def run(seed):
        torch.manual_seed(1)  # the same stub weights for every run
        return design.optimize_binder([Model(), Model()], feats, binder, mutable, settings(), seed=seed,
                                      hotspots=torch.zeros_like(binder))

    first, again, other = run(5), run(5), run(6)
    assert first["total"] == again["total"] and torch.equal(first["probabilities"], again["probabilities"])
    assert not torch.equal(first["probabilities"], other["probabilities"])


def test_simplex_projection():
    allowed = torch.tensor([[True, True, True, False]])
    projected = design.project_simplex(torch.tensor([[0.5, 0.3, 0.2, 9.0]]), allowed)
    assert torch.allclose(projected, torch.tensor([[0.5, 0.3, 0.2, 0.0]]))
    projected = design.project_simplex(torch.tensor([[2.0, 0.0, -1.0, 0.0]]), allowed)
    assert torch.allclose(projected, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    projected = design.project_simplex(torch.tensor([[0.4, 0.4, 0.4, 0.4]]), allowed)
    assert torch.allclose(projected, torch.tensor([[1 / 3, 1 / 3, 1 / 3, 0.0]]))


def test_sharpening_is_straight_through():
    probabilities = torch.tensor([[0.6, 0.3, 0.1]], requires_grad=True)
    sharpened = design.sharpen(probabilities, 0.5)
    expected = probabilities.detach() ** 2 / (probabilities.detach() ** 2).sum()
    assert torch.allclose(sharpened, expected, atol=1e-6)
    weights = torch.tensor([[1.0, 2.0, 3.0]])
    gradient, = torch.autograd.grad((sharpened * weights).sum(), probabilities)
    assert torch.equal(gradient, weights)


def test_refine_schedule():
    temperatures = refine.refine_schedule(settings(**{"design.steps": 80}))
    assert refine.fork_step(settings(**{"design.steps": 80})) == 40
    assert temperatures[39] == pytest.approx(1.15) and temperatures[-1] == pytest.approx(0.01)
    assert all(a < b for a, b in zip(temperatures[:39], temperatures[1:40]))
    assert all(a > b for a, b in zip(temperatures[39:], temperatures[40:]))
    cooling = settings(**{"design.steps": 40, "refine.temperature.start": "apex", "refine.temperature.max": 0.7})
    temperatures = refine.refine_schedule(cooling)
    assert refine.fork_step(cooling) == 0 and temperatures[-1] == pytest.approx(0.01)
    assert temperatures[0] < 0.7 and all(a > b for a, b in zip(temperatures, temperatures[1:]))
    with pytest.raises(ValueError):
        refine.refine_schedule(settings(**{"refine.temperature.apex_fraction": 0.99}))


def test_refinement_starts_from_the_input_and_forks(complex_features):
    _, feats, binder, mutable = complex_features
    start = refine.start_logits(feats, mutable, SEQUENCE, 0.8)
    residues = feats["residue_index"][0, mutable[0]].tolist()
    assert [design.AMINO_ACIDS[index] for index in start[0, mutable[0]].argmax(-1)] == [SEQUENCE[r - 1] for r in residues]
    assert start.unique().tolist() == pytest.approx([0.0, 0.8])

    torch.manual_seed(1)
    models = [Model(), Model()]
    cfg = settings(**{"design.steps": 8})
    branches = refine.optimize_refine(models, feats, binder, mutable, cfg, seed=3, hotspots=torch.zeros_like(binder),
                                      start=start)
    assert len(branches) == 3 and len({seed for seed, _ in branches}) == 3
    assert sum(model.calls for model in models) == 4 + 3 * 4  # the shared steps once, the rest once per branch
    assert all(4 <= best["step"] < 8 for _, best in branches)

    # A sharp start and a vanishing step leave the input sequence as it is.
    still = settings(**{"design.steps": 8, "refine.probs.step_scale": 1e-9})
    branches = refine.optimize_refine(models, feats, binder, mutable, still, seed=3, hotspots=torch.zeros_like(binder),
                                      start=refine.start_logits(feats, mutable, SEQUENCE, 20.0))
    assert all(design.designed_sequence(best["probabilities"], PROMPT, feats, binder) == SEQUENCE for _, best in branches)


def test_contact_loss_is_the_mean_of_the_five_best_partners(complex_features):
    struct, feats, binder, _ = complex_features
    tokens = feats["restype"].shape[1]
    logits = torch.randn(1, tokens, tokens, 64, generator=torch.Generator().manual_seed(2))
    hotspots = design.hotspot_mask(feats, ["A:3", "A:17"], struct, TARGET)
    assert hotspots.sum() == 2 and not (hotspots & binder).any()
    loss = metrics.epitope_contact_loss(logits, feats, binder, hotspots, minimum=2.0, maximum=22.0)
    contact = metrics.distance_midpoints(64, 2.0, 22.0, "cpu") < metrics.CONTACT_CUTOFF
    nll = -((logits.softmax(-1) * contact).sum(-1) + 1e-8).log()
    expected = torch.stack([nll[0, hotspot][binder[0]].sort().values[:5].mean()
                            for hotspot in torch.where(hotspots[0])[0]]).mean()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    closer = logits.clone()
    closer[..., contact] += 5
    assert metrics.epitope_contact_loss(closer, feats, binder, hotspots, minimum=2.0, maximum=22.0) < loss


def test_epitope_modes_change_the_design_loss(complex_features):
    struct, feats, binder, mutable = complex_features
    model = Model()
    out = model.pairformer_forward({"restype_soft": torch.nn.functional.one_hot(feats["restype"], _ntoks).float()}, 1)
    pae_logits = model.trunk_confidence_module.to_pae_logits(out["z"])
    hotspots = design.hotspot_mask(feats, ["A:3", "A:17"], struct, TARGET)
    target = feats["token_pad_mask"].bool() & ~binder

    def losses(**changes):
        return design.design_losses(model, feats, out, binder, settings(**changes), cdr=mutable, hotspots=hotspots)

    restricted = losses()  # hotspot_restricted: the hotspots are the target side of the ipTM, and nothing is added
    assert restricted["confidence_iptm"] == metrics.interface_iptm(pae_logits, feats, mutable, hotspots)
    assert restricted["total"] == 1 - restricted["confidence_iptm"]
    whole_binder = losses(**{"design.objective": "iptm"})
    assert whole_binder["confidence_iptm"] == metrics.interface_iptm(pae_logits, feats, binder, hotspots)
    contact = losses(**{"epitope.mode": "contact_ce", "epitope.weight": 0.5})  # the whole target, plus the contact loss
    assert contact["confidence_iptm"] == metrics.interface_iptm(pae_logits, feats, mutable, target)
    expected = metrics.epitope_contact_loss(out["pdistogram"][-1], feats, binder, hotspots, minimum=2.0, maximum=22.0,
                                            cross_entropy=True)
    assert contact["total"].item() == pytest.approx((1 - contact["confidence_iptm"] + 0.5 * expected).item())


def test_contact_table_names_the_closest_binder_residue(complex_features):
    _, feats, binder, _ = complex_features
    tokens = feats["restype"].shape[1]
    logits = torch.zeros(1, tokens, tokens, 64)
    logits[..., -1] = 30.0  # every pair far apart ...
    logits[0, 6, 20 + 3] = torch.nn.functional.one_hot(torch.tensor(0), 64) * 30.0  # ... except A:7 with B:4
    table = metrics.target_contacts(logits, feats, binder, PROMPT, {0: "A", 1: "B"}, minimum=2.0, maximum=22.0)
    assert list(table["contacts"]) == [f"A:{position}" for position in range(1, 21)]
    assert table["contacts"]["A:7"] == {"probability": pytest.approx(1.0), "partner": "B:4"}
    assert table["cdr_contacts"]["A:7"]["partner"] == "B:4" and table["contacts"]["A:8"]["probability"] < 1e-6
    unmarked = metrics.target_contacts(logits, feats, binder, SEQUENCE, {0: "A", 1: "B"}, minimum=2.0, maximum=22.0)
    assert "cdr_contacts" not in unmarked and unmarked["contacts"] == table["contacts"]


def test_interface_iptm_and_ipsae(complex_features):
    _, feats, binder, cdr = complex_features
    target = feats["token_pad_mask"].bool() & ~binder
    tokens = feats["restype"].shape[1]
    confident = torch.full((1, tokens, tokens, 64), -30.0)
    confident[..., 0] = 30.0  # every pair in the first PAE bin, centered at 0.25 A
    d0 = 1.24 * (tokens - 15) ** (1 / 3) - 1.8
    assert metrics.interface_iptm(confident, feats, cdr, target).item() == pytest.approx(1 / (1 + (0.25 / d0) ** 2), rel=1e-5)
    uniform = torch.zeros(1, tokens, tokens, 64)
    assert metrics.interface_iptm(uniform, feats, cdr, target) < 0.3

    pae = torch.full((1, tokens, tokens), 20.0)
    assert metrics.interface_ipsae(pae, feats, binder, target).item() == 0  # no pair under the 10 A cutoff
    pae[0, binder[0].nonzero()[0], target[0]] = 1.0  # one binder residue aligns every target residue well
    count = int(target.sum())
    d0 = 1.24 * (count - 15) ** (1 / 3) - 1.8 if count > 27 else 1.0
    assert metrics.interface_ipsae(pae, feats, binder, target).item() == pytest.approx(1 / (1 + (1 / d0) ** 2), rel=1e-5)


def test_hotspots_follow_the_design_crop():
    spec = {"target": TARGET, "hotspots": ["A:3", "A:17"], "design_crop": {"A": [10, 20]}}
    assert design.eligible_hotspots(spec) == ["A:17"]
    _, feats, binder, _ = score.prepare_complex(TARGET, PROMPT, "B", crop=design.crop_ranges(spec))
    assert sorted(feats["residue_index"][0, ~binder[0]].tolist()) == list(range(10, 21))  # full-target numbering
    for bad in ({"hotspots": ["A:21"]}, {"hotspots": ["B:3"]}, {"hotspots": ["A3"]}, {"design_crop": {"A": [5, 30]}}):
        with pytest.raises(ValueError):
            design.eligible_hotspots({"target": TARGET, **bad})
    cfg = settings(**{"epitope.mode": "contact_nll", "epitope.weight": 0.5})
    with pytest.raises(ValueError):  # a contact loss without any hotspot inside the crop
        design.epitope_settings({"target": TARGET, "hotspots": ["A:3"], "design_crop": {"A": [10, 20]}}, cfg, seed=0)
    for bad in ({"epitope.weight": 0.5}, {"epitope.mode": "contact_ce"}):  # a weight without a loss, a loss without a weight
        with pytest.raises(ValueError):
            design.check_settings(settings(**bad), "probs")


def test_binder_prompt_must_match_the_sequence():
    assert score.read_binder({"sequence": SEQUENCE, "prompt": PROMPT}) == (SEQUENCE, PROMPT)
    assert score.read_binder({"sequence": SEQUENCE}) == (SEQUENCE, SEQUENCE)
    for bad in ({"sequence": SEQUENCE, "prompt": PROMPT[:-1]}, {"sequence": SEQUENCE, "prompt": "G" + PROMPT[1:]},
                {"sequence": "AAXA"}, {"prompt": PROMPT}):
        with pytest.raises(ValueError):
            score.read_binder(bad)


def test_inputs_are_checked_before_any_model_loads(tmp_path):
    def task(content=None):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        if content is not None:
            (folder / "x.json").write_text(json.dumps(content))
        return design.NanobodyDesign(settings(input=str(folder), output=str(tmp_path / "out"),
                                              sampling={"num_designs": 2, "seed": 7, "framework_pool": None}))

    assert len(task(TARGET)) == 2 and len(task({"target": TARGET, "hotspots": ["A:3"]})) == 2
    for bad in ({**TARGET, "hotspots": ["A:3"]},  # options next to chains that are not under "target"
                {"target": TARGET, "hotspot": ["A:3"]},  # a misspelled key
                {"target": {"B": TARGET["A"]}},  # the chain id of the binder
                {"target": {"A": {"type": "protein", "sequence": "acde"}}},
                {"target": {"A": {"type": "ligand", "ccd": "ATP"}}},
                {"target": TARGET, "hotspots": ["A:99"]},
                {"target": TARGET, "binder": {"sequence": SEQUENCE}},  # a refine input
                [TARGET]):
        with pytest.raises(ValueError, match="x.json"):
            task(bad)
    with pytest.raises(FileNotFoundError):
        task()
    # A binder name becomes a folder under the output folder: one that would leave it is refused.
    folder = tmp_path / "binders"
    folder.mkdir()
    (folder / "x.json").write_text(json.dumps({"target": TARGET, "binders": {"../elsewhere": {"sequence": SEQUENCE}}}))
    with pytest.raises(ValueError, match="x.json.*folder name"):
        score.NanobodyScore(settings(input=str(folder), output=str(tmp_path / "out")))


def test_a_fixed_seed_gives_each_input_and_sample_its_own_seed(tmp_path):
    for name in ("x", "y"):
        (tmp_path / f"{name}.json").write_text(json.dumps(TARGET))
    cfg = settings(input=str(tmp_path), output=str(tmp_path / "out"),
                   sampling={"num_designs": 2, "seed": 7, "framework_pool": None})
    task = design.NanobodyDesign(cfg)
    items = [task[index] for index in range(len(task))]
    assert len({item["seed"] for item in items}) == 4
    assert [item["seed"] for item in items] == [design.NanobodyDesign(cfg)[index]["seed"] for index in range(4)]
    frameworks = {framework["name"]: framework["prompt"] for framework in task.frameworks}
    assert list(frameworks) == [  # a seed picks by position, so the order is part of what a seed means
        "Lunsekimig3", "Isecarosmab", "Gocatamig2", "Gontivimab", "Vobarilizumab", "Brivekimig1", "Erfonrilimab-VHH2",
        "Podentamig1-VHH2", "Sonelokimab1", "Podentamig1", "Lunsekimig2", "Lofacimig-VHH2", "Erfonrilimab", "Lofacimig",
        "Caplacizumab"]
    assert all(prompt.count("#") > 20 for prompt in frameworks.values())
    assert all(item["spec"]["binder_prompt"] == frameworks[item["framework"]] for item in items)
    # Seeds listed in an input set its designs: one per seed, and the seed alone picks the framework.
    (tmp_path / "x.json").write_text(json.dumps({"target": TARGET, "seeds": [20417, 5, 7]}))
    listed = design.NanobodyDesign(cfg)
    assert [listed[index]["seed"] for index in range(len(listed))][:3] == [20417, 5, 7] and len(listed) == 5
    assert listed[0]["framework"] == "Caplacizumab"  # random.Random(seed).choice over the rows
    for bad in ([1.5], [5, 5]):
        (tmp_path / "x.json").write_text(json.dumps({"target": TARGET, "seeds": bad}))
        with pytest.raises(ValueError, match="x.json.*seeds"):
            design.NanobodyDesign(cfg)
    # Branch seeds are drawn from seed + branch + 1, so refinement seeds closer than n_fork would repeat branches.
    binder = {"sequence": SEQUENCE, "prompt": PROMPT}
    (tmp_path / "x.json").write_text(json.dumps({"target": TARGET, "binder": binder, "seeds": [11, 12]}))
    (tmp_path / "y.json").write_text(json.dumps({"target": TARGET, "binder": binder, "seeds": [11, 14]}))
    with pytest.raises(ValueError, match="x.json.*seeds"):
        refine.NanobodyRefine(cfg)


def test_scoring_resumes_and_refuses_another_input_or_other_settings(tmp_path, monkeypatch):
    calls = []

    def fake_score(model, target, sequence, prompt, cfg, binder_chain, **kwargs):
        calls.append(model)
        return {"iptm": 0.5 + 0.1 * len(calls), "cdr_iptm": 0.6, "ipsae": 0.4, "cdr_ipsae": 0.3, "_authoritative_samples": diagnostic_samples()}, {}, [sampled()]

    monkeypatch.setattr(score, "score_one", fake_score)
    task = score.ScoringTask(settings(), "a")
    task.checkpoint = lambda primary, name: name
    path, source = tmp_path / "design.json", {"target": TARGET}
    record = {"sequence": SEQUENCE, "input": source, "settings": task.settings,
              "scores": {"a": {"iptm": 0.9, "cdr_iptm": 0.8, "ipsae": 0.7, "cdr_ipsae": 0.6, "mirror_authoritative": {"sample_call": "normal"}}}}
    score.write_record(path, record)
    assert not task.complete(path, source)
    task.score(None, path, record, TARGET, PROMPT)
    assert calls == ["b"]  # scoring model a was already done
    saved = json.loads(path.read_text())
    assert task.complete(path, source) and saved["mean"]["iptm"] == pytest.approx((0.9 + 0.6) / 2)

    path.write_text(path.read_text()[:40])  # a record cut off mid-write counts as missing
    assert task.saved(path, source) is None
    score.write_record(path, saved)
    other = score.ScoringTask(settings(**{"scoring.recycling_steps": 10}), "a")
    with pytest.raises(ValueError, match="other settings"):
        other.saved(path, source)
    with pytest.raises(ValueError, match="another input"):  # the same file name with other hotspots or another sequence
        task.saved(path, {"target": TARGET, "hotspots": ["A:3"]})


# N, CA and C of residues 33 to 39, a beta strand, of an experimental nanobody structure (PDB 7JKM, chain K)
STRAND = np.array([
    [[-10.66, 2.10, 9.22], [-9.44, 1.36, 9.50], [-8.46, 2.23, 10.30]],
    [[-7.81, 1.60, 11.26], [-6.74, 2.18, 12.06], [-5.45, 1.39, 11.89]],
    [[-4.39, 2.09, 11.58], [-3.12, 1.47, 11.30], [-2.03, 1.84, 12.30]],
    [[-1.11, 0.92, 12.44], [0.11, 1.13, 13.20], [1.29, 1.16, 12.27]],
    [[2.18, 2.13, 12.52], [3.43, 2.38, 11.81], [4.55, 2.51, 12.84]],
    [[5.78, 2.39, 12.39], [6.90, 2.64, 13.29], [8.06, 3.25, 12.52]],
    [[8.90, 4.00, 13.25], [10.06, 4.66, 12.66], [11.19, 4.71, 13.68]]])


def test_the_first_sampled_structure_is_the_one_saved(tmp_path, monkeypatch):
    first, second = sampled(), sampled()
    second.chains["B"].coords += 1
    monkeypatch.setattr(score, "score_one", lambda *args, **kwargs: ({"iptm": 0.5, "_authoritative_samples": diagnostic_samples()}, {}, [first, second]))
    task = score.ScoringTask(settings(**{"scoring.checkpoints": ["a"], "scoring.save_structure": True}), "a")
    task.checkpoint = lambda primary, name: name
    task.score(None, tmp_path / "design.json", {"sequence": SEQUENCE}, TARGET, PROMPT)
    saved = (tmp_path / "structure_a.cif").read_text()
    assert saved == first.to_mmcif(metadata=True) and saved != second.to_mmcif(metadata=True)


def test_a_sequence_with_a_mirror_image_structure_is_discarded(tmp_path, monkeypatch):
    def fake_score(model, target, sequence, prompt, cfg, binder_chain, **kwargs):  # the second diffusion sample of scoring model b is mirrored
        structs = [sampled(), sampled(mirrored="B" if model == "b" else "")]
        return {"iptm": 0.5, "cdr_iptm": 0.6, "_authoritative_samples": diagnostic_samples() + diagnostic_samples(model == "b")}, {"pae": np.zeros(1)}, structs

    monkeypatch.setattr(score, "score_one", fake_score)
    task = score.ScoringTask(settings(**{"scoring.save_pae": True, "scoring.save_structure": True}), "a")
    task.checkpoint = lambda primary, name: name
    path, source = tmp_path / "design.json", {"target": TARGET}
    record = {"seed": 3, "sequence": SEQUENCE, "input": source, "settings": task.settings}
    score.write_record(path, record)
    task.score(None, path, record, TARGET, PROMPT)
    assert {file.name for file in tmp_path.iterdir()} == {"discarded.json", "design.json", "pae_a.npz", "pae_b.npz", "structure_a.cif", "structure_b.cif"}
    retained = json.loads(path.read_text())
    assert retained["sequence"] == SEQUENCE and retained["mean"]["iptm"] == 0.5
    assert retained["scores"]["b"]["mirror_authoritative"]["sample_call"] == "flipped"
    note = json.loads((tmp_path / "discarded.json").read_text())
    assert note["record"] == "design.json" and note["mirror_filter"]["rejected"]
    assert task.complete(path, source)  # a restarted run does not make it again


def test_a_discarded_refinement_branch_is_not_made_again(tmp_path, monkeypatch):
    made, scored = [], []

    def fake_refine(models, spec, seed, cfg):
        made.append(seed)
        return [{"seed": seed, "sequence": SEQUENCE[:-1] + letter} for letter in "LIV"]

    def fake_score(model, target, sequence, prompt, cfg, binder_chain, **kwargs):  # the branch ending in I folds as a mirror image
        scored.append(sequence[-1])
        return {"iptm": 0.5, "cdr_iptm": 0.6, "_authoritative_samples": diagnostic_samples(sequence.endswith("I"))}, {}, [sampled(mirrored="B" if sequence.endswith("I") else "")]

    monkeypatch.setattr(refine, "refine_one", fake_refine)
    monkeypatch.setattr(score, "score_one", fake_score)
    (tmp_path / "x.json").write_text(json.dumps({"target": TARGET, "binder": {"sequence": SEQUENCE, "prompt": PROMPT}}))
    cfg = settings(input=str(tmp_path), output=str(tmp_path / "out"),
                   sampling={"num_designs": 1, "seed": None, "framework_pool": None})
    sample = tmp_path / "out" / "x" / "sample1"

    def run():
        task = refine.NanobodyRefine(cfg)
        task.checkpoint = lambda primary, name: name
        task.run_batch(None, {key: [value] for key, value in task[0].items()})
        return sorted(str(file.relative_to(sample)) for file in sample.rglob("*.json"))

    kept = ["branch0/design.json", "branch1/design.json", "branch1/discarded.json", "branch2/design.json"]
    assert run() == kept and scored == list("LLIIVV") and len(refine.NanobodyRefine(cfg)) == 0
    for branch in (0, 2):  # lost branches are made again from the seed that the note kept
        (sample / f"branch{branch}" / "design.json").unlink()
    assert run() == kept and scored[6:] == list("LLVV") and made[0] == made[1]


def test_shared_design_and_scoring_features_ignore_cached_msas(monkeypatch):
    import tinyprot.msa as msa_module
    from promera2.inference import cofolding
    monkeypatch.setattr(msa_module, "load_msa_from_dir", lambda *args, **kwargs: pytest.fail("read cached MSA"))
    monkeypatch.setattr(cofolding, "load_msa_from_dir", lambda *args, **kwargs: pytest.fail("read cached MSA"))
    original = score.make_dummy_msa
    observed = []
    def query_only(sequence):
        msa = original(sequence)
        observed.append(msa)
        return msa
    monkeypatch.setattr(score, "make_dummy_msa", query_only)
    score.prepare_complex(TARGET, PROMPT, "B")
    assert len(observed) == 2
    assert all(msa.path is None and len(msa.seqs) == 1 for msa in observed)


def test_hotspot_scanning_uses_common_target_directory_and_explicit_override(tmp_path):
    target_dir = tmp_path / "references"
    target_dir.mkdir()
    structure = Structure.from_schema(TARGET)
    chain = structure.chains["A"]
    chain.coords[:, 1, 0] = np.arange(len(chain.seq)) * 4.0
    chain.mask[:, 1] = True
    reference = target_dir / "target.cif"
    structure.to_mmcif(str(reference), metadata=True)
    source = tmp_path / "target.json"
    spec = {"target": TARGET, "hotspots": ["A:3", "A:4", "A:20"]}
    source.write_text(json.dumps(spec))
    task = design.DesignTask.__new__(design.DesignTask)
    task.cfg = settings(**{"epitope.scanning.enabled": True, "target_structure_dir": str(target_dir)})
    resolved = task.read(source)
    assert resolved["structure"] == str(reference)
    from_directory = design.epitope_settings(resolved, task.cfg, seed=17)
    assert from_directory["hotspots"]
    source.write_text(json.dumps({**spec, "structure": "references/target.cif"}))
    task.cfg.target_structure_dir = str(tmp_path / "missing")
    explicit = task.read(source)
    assert design.epitope_settings(explicit, task.cfg, seed=17) == from_directory
    source.write_text(json.dumps(spec))
    with pytest.raises(FileNotFoundError, match="target reference"):
        task.read(source)
    task.cfg.epitope.scanning.enabled = False
    assert "structure" not in task.read(source)


def test_design_record_saves_selected_parent_before_scoring(tmp_path, monkeypatch):
    (tmp_path / "target.json").write_text(json.dumps(TARGET))
    cfg = settings(input=str(tmp_path), output=str(tmp_path / "out"),
                   sampling={"num_designs": 1, "seed": 7, "framework_pool": None})
    task = design.NanobodyDesign(cfg)
    item = task[0]
    task.design_models = lambda primary: []
    monkeypatch.setattr(design, "design_one", lambda *args: {"sequence": SEQUENCE, "seed": item["seed"]})
    path, = task.paths("target", 1)
    def check_saved(*args):
        record = json.loads(path.read_text())
        assert record["framework"] == item["framework"]
        assert record["binder_prompt"] == item["spec"]["binder_prompt"]
    task.score = check_saved
    task.run_batch(None, {key: [value] for key, value in item.items()})
    assert json.loads(path.read_text())["framework"] == item["framework"]
