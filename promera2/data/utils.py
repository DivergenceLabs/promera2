import numpy as np
import torch

from .esmc import featurize_esmc_input

_ATOM_KEYS = {
    "ref_pos",
    "ref_element",
    "ref_charge",
    "ref_space_uid",
    "ref_hydrogens",
    "atom_to_token",
    "ref_atom_name_chars",
    "atom_pad_mask",
    "atom_coords",
    "atom_resolved_mask",
    "atom_is_protein",
    "atom_is_rna",
    "atom_is_dna",
    "atom_is_ligand",
    "atom_is_std",
}
_FLOAT_TYPES = [np.float64, np.float32, np.float16]
_INT_TYPES = [np.int64, np.int32, np.int16, np.int8, np.uint8]


def add_model_inputs(feats, struct):
    """Complete the featurizer's output with the remaining inputs of the model: ESM-C inputs, pad masks,
    per-atom type flags, the token-bond matrix and the epitope flags."""
    feats.update(featurize_esmc_input(struct, feats))
    tokens = len(feats["restype"])
    feats["atom_pad_mask"] = np.ones_like(feats["ref_element"], dtype=bool)
    feats["token_pad_mask"] = np.ones(tokens, dtype=bool)
    for kind in ("std", "protein", "rna", "dna", "ligand"):
        feats[f"atom_is_{kind}"] = feats[f"is_{kind}"][feats["atom_to_token"]]
    bonds = feats["token_bonds"]
    feats["token_bonds"] = np.zeros((tokens, tokens), dtype=np.int64)
    feats["token_bonds"][bonds[:, 0], bonds[:, 1]] = 1
    feats["token_bonds"][bonds[:, 1], bonds[:, 0]] = 1
    # The epitope inputs of the model stay empty: hotspots act through the design loss only.
    feats["is_epitope"] = np.zeros(tokens, dtype=bool)
    feats["is_anti_epitope"] = np.zeros(tokens, dtype=bool)
    return feats


def collate(items):
    """Turn the features of one example into a batch of one.

    Numeric arrays become tensors with a leading batch axis (float32, int64 or bool), atom features zero-padded
    to a multiple of 32 atoms (the atom attention takes the query atoms in subsets of 32). Every other value is
    wrapped in a list.
    """
    (item,) = items
    batch = {}
    for key, value in item.items():
        if type(value) is not np.ndarray or value.dtype not in _FLOAT_TYPES + _INT_TYPES + [np.bool_]:
            batch[key] = [value]
            continue
        if key in _ATOM_KEYS and len(value) % 32:
            padding = np.zeros((32 - len(value) % 32, *value.shape[1:]), dtype=value.dtype)
            value = np.concatenate([value, padding])
        value = np.stack([value])
        if value.dtype in _FLOAT_TYPES:
            value = value.astype(np.float32)
        elif value.dtype in _INT_TYPES:
            value = value.astype(np.int64)
        batch[key] = torch.from_numpy(value)
    return batch
