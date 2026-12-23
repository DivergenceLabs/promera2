"""Binder scoring with the four scoring models: ipTM, CDR ipTM, ipSAE, CDR ipSAE and contact probabilities.

    python -m promera2 score input=binders/ output=scores/

Design and refinement score every sequence they produce with the same code, so the numbers are comparable.
Each scoring model runs its trunk once on the full target with the binder (no MSA); the mean over the four models
is the ranking score. Mirror filtering is configurable (diffusion, trunk contact heuristic, or none);
all candidate records and requested artifacts are retained. Settings: nanobody_score.yaml.
"""

import copy
import json
import os
from pathlib import Path
import random
from statistics import fmean

import numpy as np
import torch
from omegaconf import OmegaConf
from tinyprot.feature import AF3Featurizer
from tinyprot.msa import construct_paired_msa, make_dummy_msa
from tinyprot.structure import Structure

from ..data.utils import add_model_inputs, collate
from ..utils.load_weights import checkpoint_path, load_model
from .cofolding import input_files, set_coordinates
from .confidence import compute_agg_confidence
from .metrics import interface_iptm, interface_ipsae, prompt_mask, target_contacts, distance_midpoints
from ..utils.mirror_check import (
    policy as mirror_policy, heuristic_call, consensus, authoritative_samples,
    authoritative_summary, classify_design_group, validate_references,
)

AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
STRUCTURE_DIFFUSION_STEPS = 200
DIFFUSION_SAMPLES = 5  # diffusion samples per scoring model, drawn in one call for the mirror-image check; the first is saved
DISCARDED = "discarded.json"


def read_record(path):
    """A saved JSON record, or None when it is missing or was cut off mid-write."""
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write_record(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(path)


def method_settings(cfg):
    """The settings that define how a sequence is made and scored. Every record carries them."""
    settings = {key: OmegaConf.to_container(cfg[key], resolve=True)
                for key in ("design", "refine", "epitope", "scoring") if key in cfg}
    for key in ("save_pae", "save_structure"):
        del settings["scoring"][key]
    if mirror_policy(cfg) == "diffusion":
        settings["scoring"]["mirror_diagnostic_version"] = "any_reflected_sample_v6"
    if mirror_policy(cfg) == "trunk":
        settings["scoring"]["mirror_acceptance_version"] = "all_critics_normal_v1"
    return settings


def check_target(target, binder_chain):
    """A target is one or more protein chains in upper-case one-letter codes; the binder gets its own chain id."""
    if not isinstance(target, dict) or not target:
        raise ValueError('a target holds its chains: {"A": {"type": "protein", "sequence": "..."}}')
    for name, chain in target.items():
        sequence = chain.get("sequence") if isinstance(chain, dict) and set(chain) == {"type", "sequence"} else None
        if not sequence or chain.get("type") != "protein" or not set(sequence) <= set(AMINO_ACIDS + "X"):
            raise ValueError(f'target chain {name} is not {{"type": "protein", "sequence": "<upper-case one-letter codes>"}}')
    if binder_chain in target:
        raise ValueError(f"chain {binder_chain} is the binder's: rename the target chain or set binder_chain")


def read_binder(binder, source="binder"):
    """A binder's sequence and prompt. The prompt is the sequence with '#' at the CDR positions; without one,
    the binder has no marked positions."""
    sequence = binder.get("sequence")
    prompt = binder.get("prompt", sequence)
    if not sequence or not set(sequence) <= set(AMINO_ACIDS):
        raise ValueError(f"{source}: its sequence consists of the 20 standard amino acids")
    if len(prompt) != len(sequence) or any(mark not in ("#", letter) for mark, letter in zip(prompt, sequence)):
        raise ValueError(f"{source}: its prompt is its sequence with '#' at the marked positions")
    return sequence, prompt


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def prepare_complex(target, prompt, binder_chain, *, crop=None, compute_frames=False, device=None):
    """Features of the target chains plus one binder, without MSAs.

    '#' positions of the prompt are designable and enter as UNK residues. crop maps target chains to
    [first, last] and keeps only those residues, in the numbering of the full target.
    Returns the structure, the batch, the binder mask and the mask of designable tokens.
    """
    struct = Structure.from_schema({**target, binder_chain: {"type": "protein", "sequence": prompt.replace("#", "X")}})
    if crop is not None:
        # residue_slice keeps the residue numbers and the full chain sequence, so ESM-C still embeds the whole
        # sequence of each kept chain.
        struct.chains = {name: chain if name == binder_chain else chain.residue_slice(
            (chain.ridx >= crop[name][0]) & (chain.ridx <= crop[name][1]))
            for name, chain in struct.chains.items() if name == binder_chain or name in crop}
    msas = {name: make_dummy_msa(chain.seq) for name, chain in struct.chains.items()}
    designable = [index for index, letter in enumerate(prompt) if letter == "#"]
    msas[binder_chain].seqs[0, designable] = "X"
    feats = AF3Featurizer(struct, msas, construct_paired_msa(msas)).featurize(compute_frames=compute_frames)
    feats = add_model_inputs(feats, struct)
    binder = feats["asym_id"] == list(struct.chains).index(binder_chain)
    mutable = np.zeros(len(binder), dtype=bool)
    mutable[binder] = [prompt[position - 1] == "#" for position in feats["residue_index"][binder].astype(int)]
    batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in collate([feats]).items()}
    return struct, batch, torch.from_numpy(binder[None]).to(device), torch.from_numpy(mutable[None]).to(device)


def score_one(model, target, sequence, prompt, cfg, binder_chain="B", *, record=None):
    """Run the trunk on the full target with one binder sequence and compute the interface metrics from the PAE
    head that reads the trunk output alone and from the distogram.

    prompt is the sequence with '#' at the CDR positions; without any, the CDR metrics are left out. The global
    random generators are set to scoring.seed. Returns the scores, the PAE arrays and DIFFUSION_SAMPLES
    structures, one per diffusion sample.
    """
    settings = cfg.scoring
    random.seed(int(settings.seed))
    np.random.seed(int(settings.seed))
    torch.manual_seed(int(settings.seed))
    struct, feats, binder, _ = prepare_complex(target, sequence, binder_chain, compute_frames=True, device=model.device)
    with torch.no_grad(), autocast(model.device):
        folded = model.pairformer_forward(feats, recycling_steps=int(settings.recycling_steps))
        confidence = model.trunk_confidence_module(feats, folded, multiplicity=1)
        sampling = OmegaConf.create({"diffusion": OmegaConf.to_container(model.cfg.diffusion, resolve=True),
                                     "diffusion_samples": DIFFUSION_SAMPLES, "diffusion_steps": STRUCTURE_DIFFUSION_STEPS})
        sampling.diffusion_samples = DIFFUSION_SAMPLES if mirror_policy(cfg) == "diffusion" else 1
        draw = mirror_policy(cfg) == "diffusion" or bool(settings.save_structure)
        coords = (model.sample_diffusion(feats, folded, sampling)["sample_atom_coords"].float().cpu().numpy()
                  if draw else [])
    atoms = feats["atom_pad_mask"][0].cpu().numpy().astype(bool)
    structs = [copy.deepcopy(struct) for _ in coords]
    for sample, sampled in zip(coords, structs):
        set_coordinates(sampled, sample[atoms])
    pae, pae_logits = confidence["pae"].float(), confidence["pae_logits"].float()
    aggregate = compute_agg_confidence(
        pae[0].cpu().numpy(), pae_logits[0].cpu().numpy(),
        feats["asym_id"][0].cpu().numpy(), feats["frames_mask"][0].cpu().numpy().astype(bool))
    chains = list(struct.chains)
    pairs = {f"{chains[int(a)]}:{chains[int(b)]}": float(value)
             for key, value in aggregate["iptm"].items() for a, b in [key.split("_")]}
    target_mask = feats["token_pad_mask"].bool() & feats["is_protein"].bool() & ~binder.bool()
    score = {"iptm": float(aggregate["complex_iptm"]),
             "ipsae": float(interface_ipsae(pae, feats, binder, target_mask)[0]),
             "iptm_pairs": pairs,
             "binder_pair_iptm": max(value for key, value in pairs.items() if binder_chain in key.split(":"))}
    contacts = target_contacts(
        folded["pdistogram"][-1], feats, binder, prompt, dict(enumerate(chains)),
        minimum=float(model.cfg.model.min_dist), maximum=float(model.cfg.model.max_dist))
    if "#" in prompt:
        cdr = prompt_mask(feats, binder, prompt)
        score["cdr_iptm"] = float(interface_iptm(pae_logits, feats, cdr, target_mask)[0])
        score["cdr_ipsae"] = float(interface_ipsae(pae, feats, cdr, target_mask)[0])
    score.update(contacts)
    logits = folded["pdistogram"][-1]
    bins = distance_midpoints(logits.shape[-1], float(model.cfg.model.min_dist),
                              float(model.cfg.model.max_dist), logits.device) < 12.0
    valid_target = target_mask[0]
    # Full binder x target pairs, saved regardless of mirror filtering policy.
    probability = logits[0, binder[0]][:, valid_target].float().softmax(-1)[..., bins].sum(-1)
    pairs = (probability > 0.5).nonzero().cpu().tolist()
    residue_indices = feats["residue_index"][0].cpu().numpy().astype(int)
    chain_indices = feats["asym_id"][0].cpu().numpy().astype(int)
    labels = np.asarray([f"{chains[chain]}:{position}"
                         for chain, position in zip(chain_indices, residue_indices)])
    binder_labels = labels[binder[0].cpu().numpy().astype(bool)]
    target_labels = labels[valid_target.cpu().numpy().astype(bool)]
    # Binder first, target second; residue positions are one-based within each input chain.
    score["contact_pairs"] = [[str(binder_labels[b]), str(target_labels[t])] for b, t in pairs]
    if mirror_policy(cfg) == "trunk":
        score["_mirror_pairs"] = pairs
    elif mirror_policy(cfg) == "diffusion":
        score["_authoritative_samples"] = authoritative_samples(
            structs, cfg, binder_chain)
    arrays = {"pae": pae[0].cpu().numpy(), "asym_id": feats["asym_id"][0].cpu().numpy(),
              "residue_index": feats["residue_index"][0].cpu().numpy(), "chain_names": np.asarray(chains)}
    return score, arrays, structs


class ScoringTask:
    """Shared by scoring, design and refinement: models are loaded on first use and share one ESM-C, and
    records are written after design or refinement and after each scoring model, so that a stopped run resumes
    where it was. Every record keeps its input and settings, and an output folder is resumed only with the same
    ones."""

    def __init__(self, cfg, primary):
        self.cfg, self.primary, self.models = cfg, str(primary), {}
        mirror_policy(cfg)
        self.settings = method_settings(cfg)

    def load_model(self):
        """The model that the Lightning trainer moves to the GPU; the others are loaded onto that GPU on first use."""
        validate_references(self.cfg)
        for name in [*self.cfg.get("design", {}).get("checkpoints", []), *self.cfg.scoring.checkpoints]:
            checkpoint_path(self.cfg.weights, name)  # a missing file stops the run here, not after the first design
        torch.set_float32_matmul_precision("highest")  # design and scoring run float32 matrix products at full precision
        return load_model(self.cfg.weights, self.primary, "cpu")

    def checkpoint(self, primary, name):
        """The model with the named weights, on the device of the first model and sharing its ESM-C."""
        if name == self.primary:
            return primary
        if name not in self.models:
            with torch.inference_mode(False):  # the trainer predicts in inference mode; design needs ordinary tensors
                self.models[name] = load_model(self.cfg.weights, name, primary.device)
                self.models[name].esmc_pair_embedder.share_esmc(primary.esmc_pair_embedder, primary.device)
        return self.models[name]

    def saved(self, path, source):
        """The record of an earlier run in this output folder, or None. source is the input of the item."""
        record = read_record(path)
        if record is not None and record["input"] != source:
            raise ValueError(f"{path} was made from another input: use a new output folder")
        if record is not None and record["settings"] != self.settings:
            raise ValueError(f"{path} was made with other settings: use a new output folder")
        return record

    def scored(self, record, name, folder):
        """Whether a scoring model already scored this record, with the files that the settings ask for."""
        score = (record or {}).get("scores", {}).get(name)
        wanted = [key for key in ("pae", "structure") if self.cfg.scoring[f"save_{key}"]]
        return score is not None and all(
            f"{key}_file" in score and (Path(folder) / score[f"{key}_file"]).is_file() for key in wanted)

    def discarded(self, path, source):
        """The note that an earlier run left in place of this record, or None."""
        return self.saved(Path(path).with_name(DISCARDED), source)

    def complete(self, path, source):
        if self.discarded(path, source) is not None:
            return True
        record = self.saved(path, source) or {}
        return "mean" in record and all(self.scored(record, name, Path(path).parent) for name in self.cfg.scoring.checkpoints)

    def score(self, primary, path, record, target, prompt):
        """Score a saved sequence with every scoring model that has not scored it yet, saving after each one.

        All candidates retain their records, means and requested artifacts. Rejection
        is recorded after every critic has finished; discarded.json is only a status marker.
        """
        folder, settings = Path(path).parent, self.cfg.scoring
        folder.mkdir(parents=True, exist_ok=True)
        scores = record.setdefault("scores", {})
        for name in settings.checkpoints:
            if self.scored(record, name, folder):
                continue
            score, arrays, structs = score_one(
                self.checkpoint(primary, name), target, record["sequence"], prompt, self.cfg, str(self.cfg.binder_chain), record=record)
            if mirror_policy(self.cfg) == "trunk":
                score["mirror_trunk"] = heuristic_call(score.pop("_mirror_pairs"), record, target, self.cfg)
            if mirror_policy(self.cfg) == "diffusion":
                score["mirror_authoritative"] = authoritative_summary(score.pop("_authoritative_samples"), name)
            if settings.save_pae:
                score["pae_file"] = f"pae_{name}.npz"
                np.savez_compressed(folder / score["pae_file"], **arrays)
            if settings.save_structure:
                score["structure_file"] = f"structure_{name}.cif"
                structs[0].to_mmcif(str(folder / score["structure_file"]), metadata=True)
            scores[name] = score
            write_record(path, record)
        metrics = [key for key in ("iptm", "binder_pair_iptm", "cdr_iptm", "ipsae", "cdr_ipsae")
                   if key in scores[settings.checkpoints[0]]]
        selected_policy = mirror_policy(self.cfg)
        if selected_policy == "trunk":
            decision = consensus(scores)
            decision["rejected"] = not decision["all_critics_normal"]
        elif selected_policy == "diffusion":
            calls = [{**value["mirror_authoritative"], "design_name": "candidate"} for value in scores.values()]
            decision = classify_design_group(calls)
            decision.pop("design_name")
            decision.update({"policy": "diffusion", "method": "any_reflected_sample_backbone_phi",
                             "rejected": not decision["all_critics_normal"]})
        else:
            decision = {"policy": selected_policy, "rejected": False}
        record["mirror_filter"] = decision
        record["mean"] = {key: fmean(scores[name][key] for name in settings.checkpoints) for key in metrics}
        write_record(path, record)
        if decision["rejected"]:
            write_record(folder / DISCARDED, {"record": Path(path).name, "mirror_filter": decision,
                                              "input": record["input"], "settings": record["settings"]})



class NanobodyScore(ScoringTask):
    """Scores given binders against a target. One JSON file per target:

        {"target": {"A": {"type": "protein", "sequence": "..."}},
         "binders": {"name": {"sequence": "EVQL...", "prompt": "EVQL...########..."}, ...}}

    prompt is the sequence with '#' at the CDR positions (a design record's binder_prompt); a binder without
    one gets ipTM and ipSAE only. Output: <output>/<target>/<binder>/score.json.
    """

    def __init__(self, cfg):
        super().__init__(cfg, cfg.scoring.checkpoints[0])
        self.items = []
        for file in input_files(cfg):
            target, binders = self.read(file)
            for name, binder in binders.items():
                if not self.complete(self.path(file.stem, name), {"target": target, "binder": binder}):
                    self.items.append((file, name))

    def read(self, file):
        """The target and the binders of one input file, checked."""
        try:
            record = json.loads(file.read_text())
            if not isinstance(record, dict) or set(record) != {"target", "binders"}:
                raise ValueError('a score input holds "target" and "binders"')
            check_target(record["target"], str(self.cfg.binder_chain))
            for name, binder in record["binders"].items():
                if not name or name in (".", "..") or "/" in name or "\\" in name:
                    raise ValueError(f"binder name {name!r} cannot be a folder name")
                read_binder(binder, f"binder {name}")
        except ValueError as error:
            raise ValueError(f"{file}: {error}") from None
        return record["target"], record["binders"]

    def path(self, target, binder):
        return Path(str(self.cfg.output)) / target / binder / "score.json"

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        file, name = self.items[index]
        target, binders = self.read(file)
        return {"name": file.stem, "binder": name, "input": {"target": target, "binder": binders[name]}}

    def run_batch(self, model, batch):
        name, binder, source = batch["name"][0], batch["binder"][0], batch["input"][0]
        sequence, prompt = read_binder(source["binder"])
        path = self.path(name, binder)
        record = self.saved(path, source) or {"target": name, "binder": binder, "sequence": sequence,
                                              "binder_prompt": prompt, "input": source, "settings": self.settings}
        if framework := source["binder"].get("framework"):
            record["framework"] = framework
        self.score(model, path, record, source["target"], prompt)
