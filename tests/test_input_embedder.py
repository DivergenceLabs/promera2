import torch
from torch import nn
from tinyprot.feature import _ntoks, _tokens

from promera2.model.trunk import InputEmbedder


class ZeroAtomEncoder(nn.Module):
    def forward(self, feats):
        batch, tokens = feats["restype"].shape
        return torch.zeros(batch, tokens, 4), None, None, None, None


def test_soft_identity_replaces_the_one_hot_residue_type():
    """Design optimizes `restype_soft`; without it the embedder falls back to the one-hot residue type."""
    embedder = InputEmbedder(atom_s=8, token_s=4, atom_feature_dim=389)
    embedder.atom_attention_encoder = ZeroAtomEncoder()
    hard = torch.tensor([[_tokens.index("UNK"), _tokens.index("GLY")]])
    soft = torch.nn.functional.one_hot(hard, _ntoks).float()
    soft[0, 0] = 0
    soft[0, 0, _tokens.index("ALA")] = 0.25
    soft[0, 0, _tokens.index("CYS")] = 0.75
    feats = {
        "restype": hard,
        "restype_soft": soft,
        "profile": torch.zeros(1, 2, _ntoks),
        "deletion_mean": torch.zeros(1, 2),
        "is_std": torch.ones(1, 2, dtype=torch.bool),
        "is_epitope": torch.zeros(1, 2, dtype=torch.bool),
        "is_anti_epitope": torch.zeros(1, 2, dtype=torch.bool),
    }

    output = embedder(feats)
    torch.testing.assert_close(output[0, :, 4 : 4 + _ntoks], soft[0])
    del feats["restype_soft"]
    fallback = embedder(feats)
    torch.testing.assert_close(fallback[0, :, 4 : 4 + _ntoks], torch.nn.functional.one_hot(hard, _ntoks).float()[0])
