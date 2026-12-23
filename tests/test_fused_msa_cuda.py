import pytest
import torch
import torch.nn.functional as F

from promera2.model.layers.fused_msa import fused_gated_linear


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)


def _clone_grad(tensor):
    return tensor.detach().clone().requires_grad_(tensor.requires_grad)


def test_fused_pwa_epilogue_matches_eager_forward_and_backward():
    torch.manual_seed(40)
    values = torch.randn(
        2, 7, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    gates = torch.randn_like(values, requires_grad=True)
    weight = torch.randn(
        64, 256, device="cuda", dtype=torch.float32, requires_grad=True
    )
    values_fused = _clone_grad(values)
    gates_fused = _clone_grad(gates)
    weight_fused = _clone_grad(weight)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = F.linear(values * gates.sigmoid(), weight)
        actual = fused_gated_linear(values_fused, gates_fused, weight_fused)
    assert actual is not None
    grad = torch.randn_like(expected)
    expected.backward(grad)
    actual.backward(grad)

    torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
    for fused_grad, eager_grad in (
        (values_fused.grad, values.grad),
        (gates_fused.grad, gates.grad),
        (weight_fused.grad, weight.grad),
    ):
        torch.testing.assert_close(fused_grad, eager_grad, atol=5e-2, rtol=5e-2)
