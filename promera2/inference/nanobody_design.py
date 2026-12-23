"""Nanobody (VHH) design by gradient descent on the CDR sequence through the promera2 trunk.

    python -m promera2 design input=targets/ output=designs/

One JSON file per target: its protein chains, {"A": {"type": "protein", "sequence": "..."}}, or with options

    {"target": {"A": {...}}, "hotspots": ["A:51", "A:54"], "design_crop": {"A": [20, 180]},
     "structure": "target.cif", "structure_chain_map": {"A": "B"}, "seeds": [20417, 88301]}

Residues are numbered from 1 along the sequences of the file. The structure (mmCIF, used by epitope.scanning)
holds every target chain with the same sequence, under the same chain id unless structure_chain_map names it.
seeds lists the seeds of the designs to make, one design each, in place of sampling.num_designs random ones.

Each design picks a framework from the pool at random, optimizes its CDR positions against the target with the
two design models and is then scored by the four scoring models (nanobody_score.py).
Settings: nanobody_design.yaml.
"""

from contextlib import ExitStack, contextmanager
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from tinyprot.feature import _ntoks, _tokens
from tinyprot.structure import Structure

from ..data.esmc import ESMC_SEQUENCE_TOKEN_IDS
from .cofolding import input_files
from .metrics import epitope_contact_loss, interface_iptm
from .nanobody_score import AMINO_ACIDS, ScoringTask, autocast, check_target, prepare_complex, write_record

AA_NAMES = ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL")
STRATEGIES = ("logit", "probs")
OBJECTIVES = ("iptm", "cdr_iptm")
EPITOPE_MODES = ("hotspot_restricted", "contact_nll", "contact_ce")
RECORD_KEYS = ("target", "hotspots", "design_crop", "binder", "seeds", "structure", "structure_chain_map")  # the part of an input that its records keep
INPUT_KEYS = RECORD_KEYS


def check_settings(cfg, strategy):
    objective, mode = str(cfg.design.objective), str(cfg.epitope.mode)
    for key, value, choices in (("strategy", strategy, STRATEGIES), ("design.objective", objective, OBJECTIVES),
                                ("epitope.mode", mode, EPITOPE_MODES)):
        if value not in choices:
            raise ValueError(f"{key}={value} is not one of {choices}")
    if mode == "hotspot_restricted" and cfg.epitope.weight > 0:
        raise ValueError("epitope.mode hotspot_restricted adds no loss term: set epitope.weight to 0, "
                         "or choose contact_nll or contact_ce")
    if mode != "hotspot_restricted" and cfg.epitope.weight <= 0:
        raise ValueError(f"epitope.mode {mode} needs a positive epitope.weight, for example 0.5")


def read_input(file, binder_chain):
    """A target JSON file, checked, with the path of its structure resolved against the folder of the file."""
    record = json.loads(Path(file).read_text())
    if not isinstance(record, dict):
        raise ValueError("the file holds one JSON object")
    if "target" not in record:
        if not all(isinstance(chain, dict) and "type" in chain for chain in record.values()):
            raise ValueError('put the chains under "target" to add hotspots, design_crop, structure, seeds or a binder')
        record = {"target": record}
    if unknown := set(record) - set(INPUT_KEYS):
        raise ValueError(f"unknown keys {sorted(unknown)}: an input holds {', '.join(INPUT_KEYS)}")
    check_target(record["target"], binder_chain)
    seeds = record.get("seeds", [0])
    if not (isinstance(seeds, list) and seeds and all(type(seed) is int and 0 <= seed < 2**31 - 1 for seed in seeds)
            and len(set(seeds)) == len(seeds)):
        raise ValueError('"seeds" lists one seed per design: different whole numbers below 2**31 - 1')
    if record.get("structure"):
        structure = Path(record["structure"]).expanduser()
        record["structure"] = str(structure if structure.is_absolute() else Path(file).resolve().parent / structure)
    return record


def record_input(spec):
    return {key: spec[key] for key in RECORD_KEYS if key in spec}


def load_frameworks(path=None):
    """VHH frameworks from a CSV with columns name, sequence (CDRs written as <cdrh1>, <cdrh2>, <cdrh3>) and
    cdrh1_len, cdrh2_len, cdrh3_len. Each becomes a prompt with '#' at the CDR positions. A seed picks its
    framework by row position, so the order of the rows is part of a recorded design."""
    frameworks = []
    from ..utils.assets import framework_pool_file
    with open(path or framework_pool_file(), newline="") as handle:
        for row in csv.DictReader(handle):
            prompt = row["sequence"].strip()
            for tag in ("cdrh1", "cdrh2", "cdrh3"):
                if f"<{tag}>" not in prompt:
                    raise ValueError(f"framework {row['name']} has no <{tag}> in its sequence")
                prompt = prompt.replace(f"<{tag}>", "#" * int(row[f"{tag}_len"]))
            if not set(prompt) <= set(AMINO_ACIDS + "#"):
                raise ValueError(f"framework {row['name']}: the sequence holds amino acids and the three CDR tags")
            frameworks.append({"name": row["name"].strip(), "prompt": prompt})
    if not frameworks:
        raise ValueError("the framework pool is empty")
    return frameworks


def parse_residue(label, target):
    """'A:51' -> ('A', 51), a one-based residue of a target chain."""
    try:
        chain, position = label.rsplit(":", 1)
        position = int(position)
    except (AttributeError, ValueError):
        raise ValueError(f"invalid residue {label!r}: write chain:position, for example A:51") from None
    if chain not in target or not 1 <= position <= len(target[chain]["sequence"]):
        raise ValueError(f"{label} is not a residue of the target")
    return chain, position


def crop_ranges(spec):
    """design_crop restricts design (not scoring) to the listed chains and one-based inclusive ranges."""
    crop = spec.get("design_crop")
    if crop is None:
        return None
    for chain, (first, last) in crop.items():
        if chain not in spec["target"] or not 1 <= first <= last <= len(spec["target"][chain]["sequence"]):
            raise ValueError(f"design_crop {chain}: [{first}, {last}] is outside the target")
    return {chain: [int(crop[chain][0]), int(crop[chain][1])] for chain in sorted(crop)}


def eligible_hotspots(spec):
    """The input's hotspots, without those outside the design crop."""
    labels, crop = list(spec.get("hotspots", ())), crop_ranges(spec)
    residues = [parse_residue(label, spec["target"]) for label in labels]
    if crop is None:
        return labels
    return [label for label, (chain, position) in zip(labels, residues)
            if chain in crop and crop[chain][0] <= position <= crop[chain][1]]


@lru_cache(maxsize=32)
def load_structure(path):
    return Structure.from_mmcif(path, model_num=1)


def scan_hotspots(spec, cfg, seed):
    """epitope.scanning: pick one hotspot at random as the anchor and keep the hotspots whose CA atom lies within
    the radius of it, so that successive designs cover different parts of a large epitope."""
    if not spec.get("structure"):
        raise ValueError("epitope.scanning needs target_structure_dir or an explicit input structure path")
    structure = load_structure(spec["structure"])
    chain_map = spec.get("structure_chain_map", {})
    positions = {}
    for label in eligible_hotspots(spec):
        name, position = parse_residue(label, spec["target"])
        chain = structure.chains.get(chain_map.get(name, name))
        if chain is None or chain.seq != spec["target"][name]["sequence"]:
            raise ValueError(f"the structure has no chain with the sequence of target chain {name}")
        rows = np.flatnonzero(chain.ridx == position)
        atoms = np.flatnonzero((chain.aname[rows[0]] == "CA") & chain.mask[rows[0]]) if len(rows) == 1 else ()
        if len(atoms) != 1:
            raise ValueError(f"hotspot {label} has no resolved CA atom in the structure")
        positions[f"{name}:{position}"] = np.asarray(chain.coords[rows[0], atoms[0]], dtype=np.float64)
    if not positions:
        raise ValueError("epitope.scanning needs hotspots inside the designed part of the target")
    candidates = sorted(positions, key=lambda label: (label.rsplit(":", 1)[0], int(label.rsplit(":", 1)[1])))
    # Its own random generator: picking the anchor leaves the framework, the initialization and the choice of the
    # design model per step as the seed gives them.
    anchor = random.Random(f"subepitope-v1:{int(seed)}").choice(candidates)
    radius = float(cfg.epitope.scanning.radius_angstrom)
    selected = [label for label in candidates if np.linalg.norm(positions[label] - positions[anchor]) <= radius]
    return selected, {"anchor": anchor, "candidate_hotspots": candidates, "radius_angstrom": radius}


def epitope_settings(spec, cfg, seed):
    """The hotspots that steer one design, and how (epitope.mode)."""
    mode, weight = str(cfg.epitope.mode), float(cfg.epitope.weight)
    settings = {"mode": mode, "weight": weight, "hotspots": eligible_hotspots(spec)}
    if cfg.epitope.scanning.enabled:
        settings["hotspots"], settings["scanning"] = scan_hotspots(spec, cfg, seed)
    elif not settings["hotspots"] and (weight > 0 or (mode == "hotspot_restricted" and spec.get("hotspots"))):
        raise ValueError("the epitope settings need hotspots inside the designed part of the target")
    return settings


def hotspot_mask(feats, labels, struct, target):
    """Token mask of the hotspot residues. It enters the loss only, never the model inputs."""
    chains = list(struct.chains)
    mask = torch.zeros_like(feats["token_pad_mask"], dtype=torch.bool)
    for label in labels:
        chain, position = parse_residue(label, target)
        mask |= (feats["asym_id"] == chains.index(chain)) & (feats["residue_index"] == position)
    return mask


@contextmanager
def differentiable_trunk(model):
    """Frozen weights and no dropout, but with the computation graph of the last recycle and with activation
    checkpointing (torch.utils.checkpoint): the model and its pairformer take their training code path while every
    submodule stays in eval mode."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval().requires_grad_(False)
        model.training = model.pairformer_module.training = True
        with torch.enable_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


@contextmanager
def lm_dropout(model, probability, seed):
    """Dropout on the pair features computed from ESM-C, in the optimization steps. The mask is drawn inside
    torch.random.fork_rng after seeding, so it leaves the other random numbers unchanged."""
    if probability == 0:
        yield
        return

    def drop(module, inputs, output):
        with torch.random.fork_rng(devices=[output.device.index] if output.is_cuda else []):
            torch.manual_seed(seed)
            return F.dropout(output, p=probability, training=True)

    handle = model.esmc_pair_embedder.register_forward_hook(drop)
    try:
        yield
    finally:
        handle.remove()


def simplex_threshold(y, allowed):
    """Shift theta of the Euclidean projection onto the simplex (Duchi et al. 2008), per position."""
    values, _ = y.masked_fill(~allowed, -torch.inf).sort(-1, descending=True)
    finite = torch.isfinite(values)
    cumulative = values.masked_fill(~finite, 0).cumsum(-1)
    rank = torch.arange(1, y.shape[-1] + 1, device=y.device, dtype=y.dtype)
    rho = ((values - (cumulative - 1) / rank > 0) & finite).sum(-1, keepdim=True).clamp(min=1)
    return (cumulative.gather(-1, rho - 1) - 1) / rho.to(y.dtype)


def project_simplex(y, allowed):
    return (y - simplex_threshold(y, allowed)).clamp(min=0).masked_fill(~allowed, 0)


def sharpen(probabilities, temperature):
    """p^(1/T), renormalized, in the forward pass; the gradient passes straight through to p."""
    sharpened = (probabilities.clamp(min=0).log() / temperature).softmax(-1)
    return probabilities + (sharpened - probabilities).detach()


def soft_sequence(state, temperature, strategy, allowed):
    """The amino-acid probabilities given to the model at one temperature."""
    if strategy == "logit":
        return (state / temperature).masked_fill(~allowed, -torch.inf).softmax(-1)
    return sharpen(state, temperature)


def simplex_step(state, gradient, mutable, allowed, scale, cap=False):
    """Projected gradient descent on the probabilities: a step of length scale against the centered, normalized
    gradient, projected back onto the simplex.

    cap: divide the direction by its length where rounding leaves it longer than 1, which happens after a large
    gradient. Refinement uses the cap and design does not.
    """
    active = gradient * (mutable[..., None] & allowed)
    centered = active - active.sum(-1, keepdim=True) / allowed.sum(-1, keepdim=True) * allowed
    direction = centered / (centered.norm(dim=(-1, -2), keepdim=True) + 1e-7)
    if cap:
        direction = direction / direction.norm(dim=(-1, -2), keepdim=True).clamp(min=1)
    state.copy_(torch.where(mutable[..., None], project_simplex(state - scale * direction, allowed), state))


def design_inputs(feats, probabilities, mutable):
    """Model inputs for a soft binder sequence: the residue-type channel carries the probabilities and the
    gradient; the profile, the MSA query row and the language model get the argmax sequence."""
    device = probabilities.device
    channels = torch.tensor([_tokens.index(name) for name in AA_NAMES], device=device)
    original = F.one_hot(feats["restype"], _ntoks).float()
    soft = torch.zeros_like(original).index_copy(-1, channels, probabilities)
    identity = torch.where(mutable[..., None], soft, original)
    hard = F.one_hot(identity.detach().argmax(-1), _ntoks).float()
    msa = F.one_hot(feats["msa"], _ntoks).float()
    in_msa = mutable[:, None, :] & feats["msa_mask"].bool() & (feats["msa"] != _tokens.index("<gap>"))
    mapping = feats["esmc_crop_to_input"].long()
    ids = feats["esmc_input_ids"].clone()
    aa_ids = torch.tensor([ESMC_SEQUENCE_TOKEN_IDS[letter] for letter in AMINO_ACIDS], device=device)
    rows = torch.arange(ids.shape[0], device=device)[:, None].expand_as(mapping)
    ids[rows[mutable], mapping[mutable]] = aa_ids[probabilities.detach().argmax(-1)[mutable]]
    return {**feats, "restype_soft": identity, "profile": hard, "esmc_input_ids": ids,
            "msa_soft": torch.where(in_msa[..., None], hard[:, None, :, :], msa)}


def design_losses(model, feats, out, binder, cfg, *, cdr, hotspots):
    """(1 - ipTM) between the binder, or its CDRs, and the target, or its hotspots; plus the weighted contact
    loss of the epitope mode. The CDRs are the designable positions."""
    # The layers of the PAE head are called directly, without the detach that its forward applies to z, so the
    # gradient reaches the trunk.
    head = model.trunk_confidence_module
    mask = feats["token_pad_mask"].bool()
    z = head.pairformer_stack(out["z"], mask[:, :, None] & mask[:, None, :])
    mode, weight = str(cfg.epitope.mode), float(cfg.epitope.weight)
    target = mask & feats["is_protein"].bool() & ~binder
    if mode == "hotspot_restricted" and hotspots.any():
        target = hotspots
    iptm = interface_iptm(head.to_pae_logits(z), feats, cdr if cfg.design.objective == "cdr_iptm" else binder, target).mean()
    penalty = float(cfg.design.confidence_weight) * (1 - iptm)
    losses = {"confidence_iptm": iptm, "total": penalty}
    if weight > 0:
        epitope = epitope_contact_loss(
            out["pdistogram"][-1], feats, binder, hotspots, minimum=float(model.cfg.model.min_dist),
            maximum=float(model.cfg.model.max_dist), cross_entropy=mode == "contact_ce").mean()
        losses.update({f"epitope_{mode}": epitope, "total": penalty + weight * epitope})
    return losses


def loss_and_gradient(models, feats, probabilities, state, cfg, *, binder, mutable, hotspots, seed, step):
    """One forward pass of the design model picked for this step, and the gradient of the loss with respect to
    the state (logits or probabilities)."""
    index = random.Random(seed + step).randint(0, len(models) - 1)
    torch.manual_seed(seed)
    inputs = design_inputs(feats, probabilities, mutable)
    with lm_dropout(models[index], float(cfg.design.lm_dropout), seed + step):
        out = models[index].pairformer_forward(inputs, recycling_steps=int(cfg.design.recycling_steps))
    losses = design_losses(models[index], inputs, out, binder, cfg, cdr=mutable, hotspots=hotspots)
    if not torch.isfinite(losses["total"]):
        raise FloatingPointError(f"the design loss is not finite at step {step + 1}")
    gradient, = torch.autograd.grad(losses["total"], state)
    return {**{key: value.item() for key, value in losses.items()}, "step": step}, gradient


def allowed_amino_acids(mutable, cfg):
    allowed = torch.ones((*mutable.shape, 20), dtype=torch.bool, device=mutable.device)
    if not cfg.design.allow_cysteine:
        allowed[..., AMINO_ACIDS.index("C")] = False
    return allowed


def rng_devices(device):
    return [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []


def optimize_binder(models, feats, binder, mutable, cfg, *, seed, hotspots):
    """Gradient descent on the designable positions under a cosine temperature schedule from 1.0 to 0.01.

    logit: normalized gradient steps on the logits; the model gets softmax(logits / T).
    probs: projected gradient descent on the probability simplex; the model gets p^(1/T), renormalized, with a
    straight-through gradient to p.
    Returns the step with the lowest loss, with the probabilities that produced it.
    """
    settings, device = cfg.design, feats["restype"].device
    strategy, steps = str(settings.strategy), int(settings.steps)
    allowed = allowed_amino_acids(mutable, cfg)
    noise = float(settings.probs.init_noise) if strategy == "probs" else .01
    state = torch.randn((*mutable.shape, 20), device=device, generator=torch.Generator(device=device).manual_seed(seed)) * noise
    if strategy == "probs":
        state = state.masked_fill(~allowed, -torch.inf).softmax(-1)
    state = torch.nn.Parameter(state)
    designed = mutable.sum(-1).float().sqrt()[:, None, None]
    best = None
    with ExitStack() as stack:
        stack.enter_context(torch.random.fork_rng(devices=rng_devices(device)))
        for model in models:
            stack.enter_context(differentiable_trunk(model))
        for step in range(steps):
            temperature = .01 + .99 * (1 + math.cos(math.pi * (step + 1) / steps)) / 2
            probabilities = soft_sequence(state, temperature, strategy, allowed)
            row, gradient = loss_and_gradient(models, feats, probabilities, state, cfg, binder=binder, mutable=mutable,
                                              hotspots=hotspots, seed=seed, step=step)
            if best is None or row["total"] < best["total"]:
                best = {**row, "probabilities": probabilities.detach().cpu()}
            if step % 10 == 0 or step == steps - 1:
                print(f"design step={step + 1} loss={row['total']:.5f} T={temperature:.4f}", flush=True)
            with torch.no_grad():
                if strategy == "logit":
                    active = gradient * (mutable[..., None] & allowed)
                    count = active.square().sum(-1).gt(0).sum(-1).float().sqrt()
                    direction = active / (active.norm(dim=(-1, -2), keepdim=True) + 1e-7) * count[:, None, None]
                    state.add_(direction, alpha=-.1 * temperature)
                else:
                    simplex_step(state, gradient, mutable, allowed, float(settings.probs.step_scale) * designed)
            del gradient, probabilities
    return best


def designed_sequence(probabilities, prompt, feats, binder):
    """The prompt with every '#' replaced by the most probable amino acid of its token."""
    indices = probabilities.argmax(-1)
    sequence = list(prompt)
    for token, residue in zip(torch.where(binder[0])[0].tolist(), feats["residue_index"][0, binder[0]].tolist()):
        if sequence[residue - 1] == "#":
            sequence[residue - 1] = AMINO_ACIDS[indices[0, token]]
    return "".join(sequence)


def design_setup(models, spec, cfg, seed):
    """Features, masks and epitope settings of one design or refinement run."""
    epitope = epitope_settings(spec, cfg, seed)
    torch.manual_seed(seed)
    struct, feats, binder, mutable = prepare_complex(
        spec["target"], spec["binder_prompt"], str(cfg.binder_chain), crop=crop_ranges(spec), device=models[0].device)
    return epitope, feats, binder, mutable, hotspot_mask(feats, epitope["hotspots"], struct, spec["target"])


def generation_record(cfg, epitope, best, seed, sequence):
    record = {"seed": seed, "sequence": sequence, "generation": {
        "checkpoints": list(cfg.design.checkpoints), "best_step": best["step"] + 1,
        f"selected_soft_{cfg.design.objective}": best["confidence_iptm"]}}
    if epitope["hotspots"] or epitope["weight"] > 0:
        record["epitope"] = epitope
        if epitope["weight"] > 0:
            record["generation"][f"selected_soft_epitope_{epitope['mode']}"] = best[f"epitope_{epitope['mode']}"]
    return record


def design_one(models, spec, seed, cfg):
    """Design the CDRs of one framework against one target."""
    epitope, feats, binder, mutable, hotspots = design_setup(models, spec, cfg, seed)
    with autocast(models[0].device):
        best = optimize_binder(models, feats, binder, mutable, cfg, seed=seed, hotspots=hotspots)
    sequence = designed_sequence(best["probabilities"], spec["binder_prompt"], feats, binder)
    return generation_record(cfg, epitope, best, seed, sequence)


class DesignTask(ScoringTask):
    """Shared by design and refinement: one item per input file and index i of its sample<i> folders (one design,
    or one refinement with its branches), with a seed that its record keeps."""

    def __init__(self, cfg, strategy):
        super().__init__(cfg, cfg.design.checkpoints[0])
        check_settings(cfg, str(strategy))
        self.items = []
        for file in input_files(cfg):
            try:  # a bad target, hotspot, crop, structure or binder stops the run here, before any model loads
                spec = self.read(file)
                epitope_settings(spec, cfg, seed=0)
            except ValueError as error:
                raise ValueError(f"{file}: {error}") from None
            samples = len(spec["seeds"]) if "seeds" in spec else int(cfg.sampling.num_designs)
            for index in range(1, samples + 1):
                if not all(self.complete(path, record_input(spec)) for path in self.paths(file.stem, index)):
                    self.items.append((file, index))

    def __len__(self):
        return len(self.items)

    def read(self, file):
        spec = read_input(file, str(self.cfg.binder_chain))
        if self.cfg.epitope.scanning.enabled and not spec.get("structure"):
            from ..utils.assets import target_structure_file
            spec["structure"] = str(target_structure_file(Path(file).stem, self.cfg.get("target_structure_dir")))
        return spec

    def seed(self, spec, name, index, record):
        """The seed of the saved record or the one the input lists; else a new random one, or the one that
        sampling.seed fixes for this input file and index."""
        if record is not None:
            return record["seed"]
        if "seeds" in spec:
            return spec["seeds"][index - 1]
        if self.cfg.sampling.seed is None:
            return random.SystemRandom().randrange(2**31 - 1)
        return random.Random(f"{int(self.cfg.sampling.seed)}:{name}:{index}").randrange(2**31 - 1)

    def design_models(self, primary):
        return [self.checkpoint(primary, name) for name in self.cfg.design.checkpoints]


class NanobodyDesign(DesignTask):
    """Design task: <output>/<target>/sample<i>/design.json holds the sequence, how it was made and its scores."""

    def __init__(self, cfg):
        self.frameworks = load_frameworks(cfg.sampling.framework_pool)
        super().__init__(cfg, cfg.design.strategy)

    def read(self, file):
        spec = super().read(file)
        if "binder" in spec:
            raise ValueError('"binder" belongs to a refine input: design picks its framework itself')
        return spec

    def paths(self, name, index):
        return [Path(str(self.cfg.output)) / name / f"sample{index}" / "design.json"]

    def __getitem__(self, item):
        file, index = self.items[item]
        spec = self.read(file)
        record = self.saved(self.paths(file.stem, index)[0], record_input(spec))
        seed = self.seed(spec, file.stem, index, record)
        if record is None:
            framework = random.Random(seed).choice(self.frameworks)
        else:
            framework = {"name": record["framework"], "prompt": record["binder_prompt"]}
        return {"name": file.stem, "index": index, "seed": seed, "framework": framework["name"],
                "spec": {**spec, "binder_prompt": framework["prompt"]}}

    def run_batch(self, model, batch):
        name, index, seed, spec = batch["name"][0], int(batch["index"][0]), int(batch["seed"][0]), batch["spec"][0]
        path, = self.paths(name, index)
        record = self.saved(path, record_input(spec))
        if record is None:
            with torch.inference_mode(False):
                record = design_one(self.design_models(model), spec, seed, self.cfg)
            record = {"target": name, "sample_index": index, "framework": batch["framework"][0],
                      "binder_prompt": spec["binder_prompt"], **record, "input": record_input(spec),
                      "settings": self.settings}
            write_record(path, record)
        self.score(model, path, record, spec["target"], spec["binder_prompt"])
