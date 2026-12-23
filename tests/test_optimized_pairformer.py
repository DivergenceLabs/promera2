import pytest
import torch

from promera2.model.layers.transition import Transition
from promera2.model.trunk import PairformerModule, _row_mask


def _pairformer(num_blocks, group_size=2, bf16_state=True):
    return PairformerModule(32, num_blocks, bf16_state=bf16_state, fused_residual=True,
                            fused_triangle_epilogue=True, checkpoint_group_size=group_size)


def test_the_pairformer_draws_nothing_from_the_random_stream():
    """There is no dropout at inference: a forward pass leaves the generator where it was, also in training mode,
    which design sets on this module."""
    torch.manual_seed(5)
    module = _pairformer(2).eval()
    pair, pair_mask = torch.randn(1, 6, 6, 32), torch.ones(1, 6, 6)
    state = torch.get_rng_state()
    for training in (False, True):
        module.training = training
        with torch.set_grad_enabled(training):
            module(pair.clone().requires_grad_(training), pair_mask)
        assert torch.equal(torch.get_rng_state(), state)
    mask = _row_mask(torch.zeros(1, 5, 7, 2, dtype=torch.bfloat16))  # FP32 also for a BF16 state
    assert mask.dtype == torch.float32 and mask.shape == (1, 5, 1, 1) and bool((mask == 1).all())


def test_packed_transition_matches_unpacked():
    torch.manual_seed(1)
    unpacked = Transition(dim=16, hidden=48)
    packed = Transition(dim=16, hidden=48, packed_projection=True)
    with torch.no_grad():
        unpacked.fc3.weight.normal_(std=0.1)
    state = unpacked.state_dict()
    state["fc12.weight"] = torch.cat((state.pop("fc1.weight"), state.pop("fc2.weight")))
    packed.load_state_dict(state, strict=True)

    inputs = torch.randn(2, 5, 16)
    residual = torch.randn_like(inputs)
    expected = residual + unpacked(inputs)
    torch.testing.assert_close(packed(inputs, residual=residual), expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(residual + unpacked(inputs, chunk_size=7), expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("group_size", [2, 4])
def test_checkpointed_backward_matches_plain_backward(group_size):
    """Design sets only this module to training mode; that alone turns checkpointing on."""
    torch.manual_seed(5)
    module = _pairformer(4, group_size).eval()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(std=0.2)
    calls = []
    for layer in module.layers:
        layer.register_forward_hook(lambda *_: calls.append(1))
    pair = torch.randn(1, 6, 6, 32)
    mask = torch.ones(1, 6)
    mask[0, -1] = 0
    pair_mask = mask[:, :, None] * mask[:, None, :]

    gradients = {}
    for training in (False, True):
        module.training = training
        calls.clear()
        inputs = pair.clone().requires_grad_(True)
        output = module(inputs, pair_mask)
        output.square().mean().backward()
        # A checkpointed group runs once without a graph and is recomputed in backward.
        assert (len(calls) > 4) == training
        assert all(not layer.training for layer in module.layers)
        gradients[training] = inputs.grad
    assert gradients[True].abs().sum() > 0
    torch.testing.assert_close(gradients[True], gradients[False])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fp32_pairformer_state_uses_bf16_compute_inputs():
    module = _pairformer(1, bf16_state=False).cuda()
    module.training = True
    observed = {}

    def record_triangle_input(_module, inputs):
        observed["triangle_input"] = inputs[0].dtype

    module.layers[0].tri_mul_out.register_forward_pre_hook(record_triangle_input)

    pair = torch.randn(
        1, 32, 32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    mask = torch.ones(1, 32, device="cuda")
    pair_mask = mask[:, :, None] * mask[:, None, :]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = module(pair, pair_mask)
        loss = output.square().mean()
    loss.backward()

    assert observed == {"triangle_input": torch.bfloat16}
    assert output.dtype == torch.float32
    assert pair.grad is not None and torch.isfinite(pair.grad).all()
