import pytest
import torch

from promera2.model.layers.attention import AttentionPairBias, apply_atom_3d_rope


def explicit_attention(module, s, z, mask, rope, multiplicity=1, to_keys=None, windows=1):
    """The same attention with the softmax written out: scores / sqrt(head_dim) + pair bias, masked keys.

    The rows of s are ordered (example, diffusion sample, subset of query atoms) and those of z (example, subset).
    """
    batch, heads, head_dim = s.shape[0], module.num_heads, module.head_dim
    if module.packed_projection:
        q, k, v, g = module.proj_qkvg(s).chunk(4, dim=-1)
        q = q + module.proj_q_bias
    else:
        keys = to_keys(s)
        mask = to_keys(mask.unsqueeze(-1)).squeeze(-1)
        q, k, v, g = module.proj_q(s), module.proj_k(keys), module.proj_v(keys), module.proj_g(s)
    q, k, v = (x.view(batch, -1, heads, head_dim) for x in (q, k, v))
    q, k = apply_atom_3d_rope(q, *rope[:2]), apply_atom_3d_rope(k, *rope[2:])
    bias = module.proj_z(z).unflatten(0, (-1, 1, windows)).expand(-1, multiplicity, -1, -1, -1, -1).flatten(0, 2)
    scores = torch.einsum("bihd,bjhd->bhij", q, k) / head_dim**0.5 + bias
    scores = scores + (1 - mask[:, None, None]) * -module.inf
    o = torch.einsum("bhij,bjhd->bihd", scores.softmax(-1), v).reshape(batch, -1, module.c_s)
    return module.proj_o(g.sigmoid() * o)


@pytest.mark.parametrize("layout", ["token", "atom"])
def test_attention_matches_explicit_softmax(layout):
    torch.manual_seed(3)
    if layout == "token":  # packed projections, keys are the queries
        module = AttentionPairBias(c_s=32, c_z=16, num_heads=4, packed_projection=True)
        s, z, mask = torch.randn(2, 11, 32), torch.randn(2, 11, 11, 16), torch.ones(2, 11)
        mask[1, -3:] = 0
        query_phase = key_phase = torch.randn(2, 11, 3)
        extra = {}
    else:  # one example: two subsets of 8 query atoms with 16 key atoms each, two diffusion samples
        module = AttentionPairBias(c_s=32, c_z=16, num_heads=4)
        s, z, mask = torch.randn(4, 8, 32), torch.randn(2, 8, 16, 16), torch.ones(4, 8)
        mask[:, -2:] = 0
        query_phase, key_phase = torch.randn(4, 8, 3), torch.randn(4, 16, 3)
        extra = dict(multiplicity=2, windows=2, to_keys=lambda x: x.repeat(1, 2, 1))
    rope = (query_phase.cos(), query_phase.sin(), key_phase.cos(), key_phase.sin())

    s.requires_grad_()
    actual = module(s, z, mask, rope, **extra)
    expected = explicit_attention(module, s, z, mask, rope, **extra)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    actual_gradient, expected_gradient = (torch.autograd.grad(x.square().mean(), s)[0] for x in (actual, expected))
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=2e-6, rtol=2e-4)
