"""Refinement of a nanobody (VHH): re-optimize marked positions of a complete sequence against its target.

    python -m promera2 refine input=binders/ output=refined/

One JSON file per binder, with the keys of a design input plus the binder:

    {"target": {"A": {"type": "protein", "sequence": "..."}},
     "binder": {"sequence": "EVQL...", "prompt": "EVQL...########...", "framework": "name"}}

prompt is the sequence with '#' at the positions to refine, which are also the positions that the CDR scores
are computed on: mark all CDRs. For a design record these are its sequence and binder_prompt. The optimizer of
nanobody_design.py starts from the input sequence instead of nearly uniform amino-acid probabilities. Its
temperature rises to a maximum and falls back; at the maximum the optimization continues as refine.n_fork branches with different seeds,
each of which gives one refined sequence, scored like a design. Settings: nanobody_refine.yaml.
"""

from contextlib import ExitStack
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from .nanobody_design import (
    DesignTask, allowed_amino_acids, design_setup, designed_sequence, differentiable_trunk, generation_record,
    loss_and_gradient, record_input, rng_devices, simplex_step, soft_sequence,
)
from .nanobody_score import AMINO_ACIDS, autocast, read_binder, write_record

STARTS = ("min", "apex")


def fork_step(cfg):
    """Number of steps before the fork: up to the temperature maximum, or none when the schedule starts there."""
    schedule = cfg.refine.temperature
    return 0 if schedule.start == "apex" else round(float(schedule.apex_fraction) * int(cfg.design.steps))


def refine_schedule(cfg):
    """Temperature per step. start min: a quarter sine up from min to max at the fork, then a quarter cosine back
    down. start apex: only the way down."""
    schedule, steps, fork = cfg.refine.temperature, int(cfg.design.steps), fork_step(cfg)
    low, high = float(schedule.min), float(schedule.max)
    if schedule.start not in STARTS or not 0 < low < high:
        raise ValueError(f"refine.temperature needs 0 < min < max and a start among {STARTS}")
    times = [(step + 1) / steps for step in range(steps)]
    if schedule.start == "apex":
        shape = [math.cos(math.pi * time / 2) for time in times]
    elif not 1 <= fork < steps:
        raise ValueError(f"refine.temperature.apex_fraction {schedule.apex_fraction} leaves no step before or after the fork")
    else:
        apex = fork / steps
        shape = [math.sin(math.pi / 2 * (time / apex if time <= apex else 1 + (time - apex) / (1 - apex))) for time in times]
    return [low + (high - low) * value for value in shape]


def start_logits(feats, mutable, sequence, scale):
    """One-hot logits of the input residues at the positions to refine, times refine.logit.one_hot_init_scale:
    the smaller the scale, the flatter the start and the further the result may move from the input."""
    residues = feats["residue_index"][0, mutable[0]].tolist()
    indices = torch.tensor([AMINO_ACIDS.index(sequence[residue - 1]) for residue in residues], device=mutable.device)
    state = torch.zeros((*mutable.shape, 20), device=mutable.device)
    state[0, mutable[0]] = F.one_hot(indices, 20).float() * scale
    return state


def optimize_refine(models, feats, binder, mutable, cfg, *, seed, hotspots, start):
    """The steps up to the fork once, then the remaining steps once per branch, each branch with its own seed.
    Returns (branch seed, step of lowest loss) per branch."""
    refine, strategy = cfg.refine, str(cfg.refine.strategy)
    temperatures, fork = refine_schedule(cfg), fork_step(cfg)
    allowed = allowed_amino_acids(mutable, cfg)
    state = start.masked_fill(~allowed, 0) if strategy == "logit" else start.masked_fill(~allowed, -torch.inf).softmax(-1)
    designed = mutable.sum(-1).float().sqrt()[:, None, None]

    def run(state, steps, seed, branch=None):
        state = torch.nn.Parameter(state.clone())
        best, label = None, "shared steps" if branch is None else f"branch {branch}"
        with ExitStack() as stack:
            stack.enter_context(torch.random.fork_rng(devices=rng_devices(state.device)))
            for model in models:
                stack.enter_context(differentiable_trunk(model))
            for step in steps:
                temperature = temperatures[step]
                probabilities = soft_sequence(state, temperature, strategy, allowed)
                row, gradient = loss_and_gradient(models, feats, probabilities, state, cfg, binder=binder, mutable=mutable,
                                                  hotspots=hotspots, seed=seed, step=step)
                if branch is not None and (best is None or row["total"] < best["total"]):
                    best = {**row, "probabilities": probabilities.detach().cpu()}
                if step % 10 == 0 or step == len(temperatures) - 1:
                    print(f"refine {label} step={step + 1} loss={row['total']:.5f} T={temperature:.4f}", flush=True)
                with torch.no_grad():
                    if strategy == "logit":
                        active = gradient * (mutable[..., None] & allowed)
                        count = active.square().sum(-1).gt(0).sum(-1).float().sqrt()
                        norm = active.norm(dim=(-1, -2), keepdim=True) + 1e-7
                        state -= .1 * temperature * active / norm * count[:, None, None]
                    else:
                        scale = float(refine.probs.step_scale) * designed
                        if refine.probs.step_follows_temperature:
                            scale = scale * temperature / float(refine.temperature.max)
                        simplex_step(state, gradient, mutable, allowed, scale, cap=True)
                del gradient, probabilities
        return state.detach(), best

    apex, _ = run(state, range(fork), seed)
    branches = []
    for branch in range(int(refine.n_fork)):
        branch_seed = random.Random(seed + branch + 1).randrange(2**31 - 1)
        branches.append((branch_seed, run(apex, range(fork, len(temperatures)), branch_seed, branch)[1]))
    return branches


def refine_one(models, spec, seed, cfg):
    """Refine one binder. Returns one record per branch."""
    epitope, feats, binder, mutable, hotspots = design_setup(models, spec, cfg, seed)
    start = start_logits(feats, mutable, spec["binder_sequence"], float(cfg.refine.logit.one_hot_init_scale))
    with autocast(models[0].device):
        branches = optimize_refine(models, feats, binder, mutable, cfg, seed=seed, hotspots=hotspots, start=start)
    records = []
    for branch, (branch_seed, best) in enumerate(branches):
        sequence = designed_sequence(best["probabilities"], spec["binder_prompt"], feats, binder)
        changed = [position + 1 for position, (old, new) in enumerate(zip(spec["binder_sequence"], sequence)) if old != new]
        records.append({**generation_record(cfg, epitope, best, seed, sequence), "refine": {
            "branch": branch, "branch_seed": branch_seed, "changed_positions": changed}})
    return records


class NanobodyRefine(DesignTask):
    """Refinement task: <output>/<input>/sample<i>/branch<b>/design.json per branch, in the format of a design."""

    def __init__(self, cfg):
        refine_schedule(cfg)
        super().__init__(cfg, cfg.refine.strategy)

    def read(self, file):
        spec = super().read(file)
        if "binder" not in spec:
            raise ValueError('a refine input needs "binder": {"sequence": "...", "prompt": "..."}')
        sequence, prompt = read_binder(spec["binder"])
        marked = {letter for letter, mark in zip(sequence, prompt) if mark == "#"}
        if not marked or ("C" in marked and not self.cfg.design.allow_cysteine):
            raise ValueError("mark the positions to refine with '#' in binder.prompt; they hold no cysteine "
                             "unless design.allow_cysteine is set")
        seeds = sorted(spec.get("seeds", ()))
        if any(later - earlier < int(self.cfg.refine.n_fork) for earlier, later in zip(seeds, seeds[1:])):
            raise ValueError('"seeds" closer than refine.n_fork share branch seeds: list seeds further apart')
        return {**spec, "binder_sequence": sequence, "binder_prompt": prompt}

    def paths(self, name, index):
        sample = Path(str(self.cfg.output)) / name / f"sample{index}"
        return [sample / f"branch{branch}" / "design.json" for branch in range(int(self.cfg.refine.n_fork))]

    def __getitem__(self, item):
        file, index = self.items[item]
        spec = self.read(file)
        source = record_input(spec)
        saved = [self.saved(path, source) or self.discarded(path, source) for path in self.paths(file.stem, index)]
        # the branches of one refinement share its seed
        record = next((record for record in saved if record is not None), None)
        return {"name": file.stem, "index": index, "seed": self.seed(spec, file.stem, index, record), "spec": spec}

    def run_batch(self, model, batch):
        name, index, seed, spec = batch["name"][0], int(batch["index"][0]), int(batch["seed"][0]), batch["spec"][0]
        paths, source = self.paths(name, index), record_input(spec)
        # a branch that an earlier run discarded is not made again
        records = {branch: self.saved(path, source) for branch, path in enumerate(paths)
                   if self.discarded(path, source) is None}
        if None in records.values():
            with torch.inference_mode(False):
                refined = refine_one(self.design_models(model), spec, seed, self.cfg)
            for branch, record in records.items():
                if record is None:
                    records[branch] = {"target": name, "sample_index": index,
                                       "framework": spec["binder"].get("framework", "input"),
                                       "binder_prompt": spec["binder_prompt"], **refined[branch],
                                       "input": source, "settings": self.settings}
                    write_record(paths[branch], records[branch])
        for branch, record in records.items():
            self.score(model, paths[branch], record, spec["target"], spec["binder_prompt"])
