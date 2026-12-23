"""Structure prediction of a complex.

    python -m promera2 fold input=complexes/ output=predictions/

One JSON file per complex, a tinyprot schema (the dictionary of chains that tinyprot's Structure.from_schema reads):
{"A": {"type": "protein", "sequence": "..."}, "B": {...}}.
Each seed gives one run of the trunk and diffusion_samples diffusion samples (.cif), each with a confidence file
computed from the PAE head that is conditioned on the distances within the diffusion sample: complex_ptm,
complex_iptm, and ptm, iptm and ipsae per chain or chain pair.
Settings: cofolding.yaml.
"""

import json
from pathlib import Path

import numpy as np
import torch
from tinyprot.feature import AF3Featurizer
from tinyprot.msa import construct_paired_msa, load_msa_from_dir, make_dummy_msa
from tinyprot.structure import Structure

from ..data.utils import add_model_inputs
from ..utils.load_weights import load_model
from .confidence import compute_agg_confidence


def input_files(cfg):
    """The JSON files of the input folder."""
    from ..utils.assets import input_paths
    return input_paths(cfg.input)


def set_coordinates(struct, coords):
    """Write one flat sample of atom coordinates (chain, residue, atom-name order) into a structure."""
    start = 0
    for chain in struct.chains.values():
        present = chain.aname != ""
        stop = start + int(present.sum())
        chain.coords[present] = coords[start:stop]
        chain.mask[present] = True
        start = stop


class CofoldingTask:
    """Structure prediction: one JSON file per complex in; diffusion samples out, each with confidence metrics
    from the PAE head that is conditioned on its distances."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.items = []
        files = input_files(cfg)
        self.files = {file.stem: file for file in files}
        for file in files:
            try:  # a file that tinyprot cannot read stops the run here, before the model loads
                Structure.from_schema(json.loads(file.read_text()))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{file}: not a tinyprot schema ({error!r})") from None
        for seed_idx in range(cfg.num_seeds):
            for name in [file.stem for file in files]:
                last = Path(str(cfg.output)) / name / f"{name}_seed{seed_idx}_samp{cfg.diffusion_samples - 1}.cif"
                if not (cfg.skip_existing and last.exists()):
                    self.items.append((name, seed_idx))

    def load_model(self):
        torch.set_float32_matmul_precision("high")  # allows TF32 in float32 matrix products
        return load_model(self.cfg.weights, self.cfg.checkpoint, "cpu")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        cfg = self.cfg
        name, seed_idx = self.items[idx]
        schema = json.loads(self.files[name].read_text())
        np.random.seed(int(cfg.seed) + seed_idx)  # the featurizer orients the reference conformers at random
        struct = Structure.from_schema(schema)
        msas = load_msa_from_dir(cfg.msa_dir, struct.chains)
        for chain_id, chain in struct.chains.items():
            use_msa = schema.get(chain_id, {}).get("use_msa")
            if use_msa is False:
                msas[chain_id] = make_dummy_msa(chain.seq)
            elif (use_msa or cfg.assert_msa) and "polypeptide" in chain.type and msas[chain_id].path is None:
                raise ValueError(f'{name}: chain {chain_id} has no MSA in msa_dir; set "use_msa": false on the chain '
                                 f"or assert_msa=false to fold it from its sequence alone")
        feats = AF3Featurizer(struct, msas, construct_paired_msa(msas)).featurize(compute_frames=True)
        return add_model_inputs(feats, struct) | {"name": name, "seed_idx": seed_idx, "struct": struct}

    def run_batch(self, model, batch):
        cfg = self.cfg
        name, seed_idx = batch["name"][0], int(batch["seed_idx"][0])
        samples = int(cfg.diffusion_samples)
        folder = Path(str(cfg.output)) / name
        stem = f"{name}_seed{seed_idx}"
        torch.manual_seed(int(cfg.seed) + seed_idx)
        frame_mask, asym_id = batch["frames_mask"][0], batch["asym_id_"][0]
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.pairformer_forward(batch, recycling_steps=cfg.recycling_steps)
                sampled = model.sample_diffusion(batch, out, cfg)
                coords = sampled["sample_atom_coords"]
                scores, paes = [], []
                for i in range(samples):
                    confidence = model.sm_confidence_module(
                        batch, out | {"sample_atom_coords": coords[i::samples]}, multiplicity=1)
                    scores.append(compute_agg_confidence(
                        confidence["pae"][0], confidence["pae_logits"][0], asym_id, frame_mask))
                    paes.append(confidence["pae"][0].float().cpu().numpy())
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"out of memory for {name} seed{seed_idx}: skipped, the next run tries it again", flush=True)
            return

        folder.mkdir(parents=True, exist_ok=True)
        struct = batch["struct"][0]
        # A complex and seed count as done when the structure of the last diffusion sample exists, so that file
        # gets its name only after everything else is written.
        last = folder / f"{stem}_samp{samples - 1}.cif"
        unfinished = last.with_suffix(".tmp.cif")
        if cfg.save_distogram:
            np.save(folder / f"{stem}_distogram.npy", out["pdistogram"][-1].softmax(-1).cpu().numpy())
        for n, sample in enumerate(coords.float().cpu().numpy()):
            set_coordinates(struct, sample)
            cif = folder / f"{stem}_samp{n}.cif"
            struct.to_mmcif(str(unfinished if cif == last else cif), metadata=True)
            (folder / f"{stem}_samp{n}_conf.json").write_text(json.dumps(scores[n], indent=4))
            if cfg.save_full_confidence:
                np.savez(folder / f"{stem}_samp{n}_conf.npz", pae=paes[n],
                         frame_mask=frame_mask.cpu().numpy(), asym_id=asym_id)
        if cfg.save_traj:
            for n, trajectory in enumerate(sampled["sample_noisy"].float().cpu().numpy()):
                models = []
                for frame in trajectory[::10]:
                    set_coordinates(struct, frame)
                    models.append({key: chain.coords.copy() for key, chain in struct.chains.items()})
                struct.to_mmcif(str(folder / f"{stem}_samp{n}_traj.cif"), models=models)
        unfinished.rename(last)
