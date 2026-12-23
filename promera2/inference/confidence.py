"""Aggregate confidence of a complex from the PAE head: pTM, ipTM and ipSAE."""

import numpy as np
import torch
from scipy.special import softmax


# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
def tm_function(d, Nres):
    d0 = 1.24 * (max(Nres, 19) - 15) ** (1 / 3) - 1.8
    return 1 / (1 + (d / d0) ** 2)


def _ipsae_d0(L):
    L = float(max(L, 0))
    d0 = 1.24 * (L - 15) ** (1 / 3) - 1.8 if L > 27 else 1.0
    return max(1.0, d0)


def compute_ipsae(pae, asym_id, pae_cutoff=10.0):
    """Compute ipSAE_d0res_max for each inter-chain pair.

    Returns dict mapping "{id1}_{id2}" -> float for id1 < id2.
    """
    if hasattr(pae, "cpu"):
        pae = pae.cpu().numpy()
    pae = np.asarray(pae, dtype=float)
    asym_id = np.asarray(asym_id)[: pae.shape[0]]

    unique_ids = np.unique(asym_id)
    if len(unique_ids) < 2:
        return {}

    ipsae_asym = {}
    for id1 in unique_ids:
        for id2 in unique_ids:
            if id1 == id2:
                continue
            sub = pae[np.ix_(asym_id == id1, asym_id == id2)]
            best = 0.0
            for row in sub:
                valid = row < pae_cutoff
                n0 = int(valid.sum())
                if n0 == 0:
                    continue
                d0 = _ipsae_d0(n0)
                score = float((1.0 / (1.0 + (row[valid] / d0) ** 2)).mean())
                if score > best:
                    best = score
            ipsae_asym[(id1, id2)] = best

    result = {}
    for id1 in unique_ids:
        for id2 in unique_ids:
            if id1 >= id2:
                continue
            result[f"{id1}_{id2}"] = max(
                ipsae_asym.get((id1, id2), 0.0),
                ipsae_asym.get((id2, id1), 0.0),
            )
    return result


def compute_agg_confidence(pae, pae_logits, asym_id, frame_mask):
    """pTM and ipTM of the complex, of every chain and of every chain pair, plus ipSAE of every chain pair.

    pae_logits and frame_mask are both torch tensors or both NumPy arrays; each kind keeps its own arithmetic.
    """
    use_torch = torch.is_tensor(pae_logits)
    if use_torch:
        device = pae_logits.device
        pae_value = torch.arange(0.25, 32, 0.5, device=device, dtype=pae_logits.dtype)
        sm = lambda x: torch.softmax(x, dim=-1)
        to_mask = lambda x: torch.tensor(x, device=device)
    else:
        pae_value = np.arange(0.25, 32, 0.5)
        sm = lambda x: softmax(x, axis=-1)
        to_mask = lambda x: x

    # asym_id stays as numpy (may be a string array)
    asym_id = np.asarray(asym_id)

    out = {}
    N_res = len(asym_id)
    ptm_arr = (sm(pae_logits) * tm_function(pae_value, N_res)).sum(-1)
    out["complex_ptm"] = float(ptm_arr.mean(-1)[frame_mask].max())

    unique_ids = np.unique(asym_id)
    if len(unique_ids) > 1:
        diff_chain_mask_np = asym_id[:, None] != asym_id[None, :]
        diff_chain_mask = to_mask(diff_chain_mask_np)
        iptm_vec = (ptm_arr * diff_chain_mask).sum(-1) / diff_chain_mask.sum(-1)
        out["complex_iptm"] = float(iptm_vec[frame_mask].max())
        out["iptm"] = {}

    out["ptm"] = {}

    for idx1 in unique_ids:
        for idx2 in unique_ids:
            if idx1 > idx2:
                continue

            this_mask = (asym_id == idx1) | (asym_id == idx2)
            this_frame_mask = frame_mask[this_mask]
            if not bool(
                this_frame_mask.any() if use_torch else np.any(this_frame_mask)
            ):
                continue

            this_N_res = int(this_mask.sum())
            this_pae_logits = pae_logits[this_mask][:, this_mask]
            this_ptm_arr = (
                sm(this_pae_logits) * tm_function(pae_value, this_N_res)
            ).sum(-1)

            if idx1 == idx2:
                out["ptm"][str(idx1)] = float(
                    this_ptm_arr.mean(-1)[this_frame_mask].max()
                )
            else:
                this_diff_chain_mask = to_mask(
                    diff_chain_mask_np[this_mask][:, this_mask]
                )
                this_iptm_vec = (this_ptm_arr * this_diff_chain_mask).sum(
                    -1
                ) / this_diff_chain_mask.sum(-1)
                out["iptm"][f"{idx1}_{idx2}"] = float(
                    this_iptm_vec[this_frame_mask].max()
                )

    if len(unique_ids) > 1:
        out["ipsae"] = compute_ipsae(pae, asym_id)

    return out
