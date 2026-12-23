import pytest
import torch
from torch import nn
from omegaconf import OmegaConf

from promera2.model.confidence import PAEConfidenceModule


class PairStack(nn.Module):
    def __init__(self, token_z):
        super().__init__()
        self.linear = nn.Linear(token_z, token_z)

    def forward(self, z, pair_mask):
        return self.linear(z) * pair_mask[..., None]


def make_module(monkeypatch, conditioned):
    monkeypatch.setattr('promera2.model.confidence.PairformerModule', PairStack)
    cfg = OmegaConf.create(dict(num_dist_bins=64, max_dist=22, pairformer={}))
    module = PAEConfidenceModule(8, cfg, sample_conditioned=conditioned)
    # The output projection starts at zero; open it so the logits depend on the inputs.
    nn.init.normal_(module.to_pae_logits.weight, std=.1)
    return module


def inputs():
    feats = dict(token_pad_mask=torch.tensor([[1, 1, 0], [1, 1, 1]]),
                 token_to_rep_atom=torch.tensor([[0, 1, 2], [0, 1, 2]]))
    out = dict(z=torch.randn(2, 3, 3, 8, requires_grad=True),
               sample_atom_coords=torch.randn(10, 3, 3, requires_grad=True))
    return feats, out


@pytest.mark.parametrize('conditioned', [False, True])
def test_heads_detach_backbone_and_handle_samples(monkeypatch, conditioned):
    module = make_module(monkeypatch, conditioned)
    feats, out = inputs()
    result = module(feats, out, multiplicity=5)
    assert set(result) == {'pae', 'pae_logits'}
    assert result['pae_logits'].shape == (10, 3, 3, 64)
    result['pae_logits'].square().sum().backward()
    assert out['z'].grad is None and out['sample_atom_coords'].grad is None
    changed = dict(out, sample_atom_coords=out['sample_atom_coords'] * 12)
    second = module(feats, changed, multiplicity=5)
    if conditioned:
        assert not torch.equal(result['pae_logits'], second['pae_logits'])
    else:
        torch.testing.assert_close(result['pae_logits'], second['pae_logits'])
        torch.testing.assert_close(result['pae_logits'][0], result['pae_logits'][1])
