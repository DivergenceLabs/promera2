"""CUDA numerical check of the fused triangle-multiplication epilogue."""

import pytest
import torch

from promera2.model.layers.triangular_mult import TriangleMultiplicationOutgoing


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA GPU"
)


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float(
        (
            (actual.float() - expected.float()).norm()
            / expected.float().norm().clamp_min(1e-12)
        ).detach()
    )


def test_fused_triangle_epilogue_forward_and_backward_match_unfused():
    torch.manual_seed(17)
    baseline = TriangleMultiplicationOutgoing(128).cuda()
    fused = TriangleMultiplicationOutgoing(128).cuda()
    with torch.no_grad():
        baseline.p_out.weight.normal_(std=0.02)
    fused.load_state_dict(baseline.state_dict())

    baseline_pair = torch.randn(
        1, 128, 128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    fused_pair = baseline_pair.detach().clone().requires_grad_(True)
    pair_mask = torch.ones(1, 128, 128, device="cuda")
    dropout = (
        (torch.rand(1, 128, 1, 1, device="cuda") > 0.25)
        .to(torch.bfloat16)
        .mul_(1.0 / 0.75)
    )
    upstream = torch.randn_like(baseline_pair)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = baseline_pair + dropout * baseline(
            baseline_pair, mask=pair_mask
        )
        actual = fused.forward_with_residual(
            fused_pair, pair_mask, fused_pair, dropout
        )
    assert actual is not None
    (expected.float() * upstream.float()).sum().backward()
    (actual.float() * upstream.float()).sum().backward()

    assert _relative_l2(actual, expected) < 0.02
    assert _relative_l2(fused_pair.grad, baseline_pair.grad) < 0.04
    for (name, expected_parameter), actual_parameter in zip(
        baseline.named_parameters(), fused.parameters()
    ):
        assert expected_parameter.grad is not None, name
        assert actual_parameter.grad is not None, name
        assert _relative_l2(actual_parameter.grad, expected_parameter.grad) < 0.05, name
