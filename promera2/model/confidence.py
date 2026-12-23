# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
import torch
from promera2.utils.geometry import coordinate_distances
from torch import nn

from .trunk import PairformerModule
from .utils import LinearNoBias


class PAEConfidenceModule(nn.Module):
    """PAE head on the pair representation.

    The trunk head ignores sampled coordinates, so its prediction is shared
    across samples. The sample-conditioned head adds an embedding of the
    binned distances between the sampled representative atoms.
    """

    def __init__(self, token_z, cfg, sample_conditioned):
        super().__init__()
        self.sample_conditioned = sample_conditioned
        self.pairformer_stack = PairformerModule(token_z, **cfg.pairformer)
        self.to_pae_logits = LinearNoBias(token_z, 64)
        nn.init.zeros_(self.to_pae_logits.weight)
        if sample_conditioned:
            self.register_buffer("boundaries", torch.linspace(2, cfg.max_dist, cfg.num_dist_bins - 1))
            self.dist_bin_pairwise_embed = nn.Embedding(cfg.num_dist_bins, token_z)

    def forward(self, feats, out, multiplicity):
        z = out["z"].detach()
        mask = feats["token_pad_mask"].bool()
        if self.sample_conditioned:
            z = z.repeat_interleave(multiplicity, 0)
            mask = mask.repeat_interleave(multiplicity, 0)
            coords = out["sample_atom_coords"].detach().reshape(z.shape[0], -1, 3)
            representative = feats["token_to_rep_atom"].repeat_interleave(multiplicity, 0)
            with torch.autocast(device_type=coords.device.type, enabled=False):
                token_coords = torch.gather(coords.float(), 1, representative[..., None].expand(-1, -1, 3))
                distances = coordinate_distances(token_coords, token_coords)
                bins = (distances[..., None] > self.boundaries).sum(-1).long()
            geometry = self.dist_bin_pairwise_embed(bins)
            z = z + geometry * (mask[:, :, None] & mask[:, None, :])[..., None]
        z = self.pairformer_stack(z, mask[:, :, None] & mask[:, None, :])
        logits = self.to_pae_logits(z)
        if not self.sample_conditioned:
            logits = logits.repeat_interleave(multiplicity, 0)
        return {"pae_logits": logits, "pae": compute_aggregated_metric(logits, end=32)}


def compute_aggregated_metric(logits, end):
    """Expected value of a binned prediction over equal-width bins on [0, end]."""
    logits = logits.float()
    num_bins = logits.shape[-1]
    bin_width = end / num_bins
    bounds = torch.arange(
        start=0.5 * bin_width, end=end, step=bin_width, device=logits.device
    )
    probs = nn.functional.softmax(logits, dim=-1)
    return torch.sum(
        probs * bounds.view(*((1,) * len(probs.shape[:-1])), *bounds.shape),
        dim=-1,
    )
