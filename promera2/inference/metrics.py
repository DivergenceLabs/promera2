"""Interface confidence metrics and contact probabilities shared by design, refinement and scoring."""

import torch

CONTACT_CUTOFF = 12.0  # angstrom; the contact probability of a pair is its distogram probability below this distance
IPSAE_PAE_CUTOFF = 10.0  # angstrom
EPITOPE_PARTNERS = 5  # binder residues averaged per hotspot in the contact loss


def distance_midpoints(num_bins, minimum, maximum, device):
    """Representative distance of each distogram bin."""
    edges = torch.linspace(minimum, maximum, num_bins - 1, device=device)
    return torch.cat((edges[:1] / 2, (edges[:-1] + edges[1:]) / 2, edges[-1:].new_tensor([max(27.0, maximum)])))


def prompt_mask(feats, binder, prompt):
    """Binder tokens that sit at the '#' positions of the binder prompt (the CDRs)."""
    binder = binder.bool() & feats["token_pad_mask"].bool()
    positions = feats["residue_index"][0, binder[0]].long().cpu().tolist()
    mask = torch.zeros_like(binder)
    mask[0, binder[0]] = torch.tensor(
        [prompt[position - 1] == "#" for position in positions], dtype=torch.bool, device=binder.device)
    return mask


def interface_iptm(logits, feats, first, second):
    """ipTM over the pairs between two disjoint residue groups; differentiable in the PAE logits."""
    valid = feats["token_pad_mask"].bool()
    first, second = first.bool() & valid, second.bool() & valid
    frames = feats.get("frames_mask", valid).bool() & valid
    cross = (first[:, :, None] & second[:, None, :]) | (second[:, :, None] & first[:, None, :])
    usable = frames & cross.any(-1)
    n = valid.sum(-1).float().clamp_min(19)
    d0 = 1.24 * (n - 15).pow(1 / 3) - 1.8
    centers = (torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32) + 0.5) * (32 / logits.shape[-1])
    tm = 1 / (1 + (centers[None, :] / d0[:, None]).square())
    expected = (logits.float().softmax(-1) * tm[:, None, None, :]).sum(-1)
    rows = (expected * cross).sum(-1) / cross.sum(-1).clamp_min(1)
    return rows.masked_fill(~usable, float("-inf")).max(-1).values


def interface_ipsae(pae, feats, first, second, cutoff=IPSAE_PAE_CUTOFF):
    """ipSAE between two disjoint residue groups (the d0res variant): per aligned residue, the pairs with PAE below
    the cutoff are scored with d0 computed from their count; the result is the highest value over the aligned
    residues, in the direction where it is higher."""
    valid = feats["token_pad_mask"].bool() & feats["is_protein"].bool()
    frames = feats.get("frames_mask", valid).bool() & valid
    first, second = first.bool() & valid, second.bool() & valid

    def directional(aligned, scored):
        selected = aligned[:, :, None] & scored[:, None, :] & (pae < cutoff)
        count = selected.sum(-1)
        d0 = torch.ones_like(count, dtype=torch.float32)
        long = count > 27
        d0[long] = 1.24 * (count[long].float() - 15).pow(1 / 3) - 1.8
        transformed = 1 / (1 + (pae.float() / d0[..., None]).square())
        rows = (transformed * selected).sum(-1) / count.clamp_min(1)
        score = rows.masked_fill(~(frames & aligned & (count > 0)), float("-inf")).max(-1).values
        return torch.where(torch.isfinite(score), score, 0.0)

    return torch.maximum(directional(first, second), directional(second, first))


def epitope_contact_loss(logits, feats, binder, hotspots, *, minimum, maximum, cross_entropy=False):
    """Contact loss over the hotspots, as in ESMFold2 binder design (the binary form of the contact loss of
    ColabDesign): per hotspot, -log P(d < 12 A) averaged over the five binder residues with the highest contact
    probability, then averaged over the hotspots. With cross_entropy, each pair is scored by the cross-entropy
    between the distogram restricted to the contact bins and the full distogram (the categorical form of that
    loss), and the five binder residues are those with the lowest cross-entropy."""
    valid = feats["token_pad_mask"].bool() & feats["is_protein"].bool()
    binder, hotspots = binder.bool() & valid, hotspots.bool()
    contact_bins = distance_midpoints(logits.shape[-1], minimum, maximum, logits.device) < CONTACT_CUTOFF
    with torch.autocast(device_type=logits.device.type, enabled=False):
        if cross_entropy:
            truncated = logits.float().masked_fill(~contact_bins, float("-inf")).softmax(-1)
            nll = -(truncated * logits.float().log_softmax(-1)).sum(-1)
        else:
            nll = -((logits.float().softmax(-1) * contact_bins).sum(-1) + 1e-8).log()
    best = torch.where(hotspots[:, :, None] & binder[:, None, :], nll, float("nan")).sort(-1).values
    selected = (torch.arange(best.shape[-1], device=best.device) < EPITOPE_PARTNERS) & ~torch.isnan(best)
    per_hotspot = torch.where(selected, best, 0).sum(-1) / (selected.sum(-1) + 1e-8)
    return per_hotspot.masked_fill(~hotspots, 0).sum(-1) / (hotspots.sum(-1) + 1e-8)


def target_contacts(logits, feats, binder, prompt, chain_names, *, minimum, maximum):
    """Per target residue, its highest contact probability with the binder (contacts) and, when the prompt marks
    any, with the CDRs (cdr_contacts), and the binder residue that gives it (partner).

    Residues are labeled chain:position (one-based input positions); ties go to the earlier binder residue.
    """
    valid = feats["token_pad_mask"].bool() & feats["is_protein"].bool()
    target, binder = ~binder.bool() & valid, binder.bool() & valid
    contact_bins = distance_midpoints(logits.shape[-1], minimum, maximum, logits.device) < CONTACT_CUTOFF
    with torch.autocast(device_type=logits.device.type, enabled=False):
        probabilities = logits[0, target[0]][:, binder[0]].float().softmax(-1)[..., contact_bins].sum(-1).clamp(0, 1)

    def labels(mask):
        return [f"{chain_names[chain]}:{int(residue)}" for chain, residue in zip(
            feats["asym_id"][0, mask[0]].cpu().tolist(), feats["residue_index"][0, mask[0]].cpu().tolist())]

    order = feats["residue_index"][0, binder[0]].long().argsort()
    probabilities = probabilities[:, order]
    target_labels = labels(target)
    partners = [labels(binder)[index] for index in order.cpu().tolist()]
    cdr = prompt_mask(feats, binder, prompt)[0, binder[0]][order]

    def best_partner(mask):
        names = [name for name, keep in zip(partners, mask.cpu().tolist()) if keep]
        values, indices = probabilities[:, mask].max(-1)
        return {label: {"probability": value, "partner": names[index]}
                for label, value, index in zip(target_labels, values.cpu().tolist(), indices.cpu().tolist())}

    contacts = {"contacts": best_partner(torch.ones_like(cdr))}
    if cdr.any():
        contacts["cdr_contacts"] = best_partner(cdr)
    return contacts
