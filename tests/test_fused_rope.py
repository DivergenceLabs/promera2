import pytest
import torch

from promera2.model.layers.fused_rope import fused_fp32_rope


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("layout", ["contiguous", "strided", "broadcast"])
@pytest.mark.parametrize("rotary_dim", [36, 48])
def test_fp32_rotation_matches_eager_output_and_gradient(layout, rotary_dim):
    torch.manual_seed(42)
    x = torch.randn(2, 13, 4, 48, device="cuda")
    if layout == "strided":
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
    x.requires_grad_()
    phase = torch.randn(2, 13, rotary_dim // 2, device="cuda")
    cos, sin = phase.cos(), phase.sin()
    if layout == "broadcast":
        cos = cos[:1].expand(2, -1, -1)
        sin = sin[:1].expand(2, -1, -1)
    first, second = x[..., :rotary_dim].chunk(2, -1)
    c = torch.cat((cos, cos), -1).unsqueeze(2)
    s = torch.cat((sin, sin), -1).unsqueeze(2)
    expected = torch.cat((x[..., :rotary_dim] * c
                          + torch.cat((-second, first), -1) * s,
                          x[..., rotary_dim:]), -1)
    actual = fused_fp32_rope(x, cos, sin)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(x).transpose(1, 2).contiguous().transpose(1, 2)
    expected_grad = torch.autograd.grad(expected, x, grad)[0]
    actual_grad = torch.autograd.grad(actual, x, grad)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
