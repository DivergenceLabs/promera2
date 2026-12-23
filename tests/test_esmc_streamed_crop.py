"""Compare bounded layer capture against native ESM-C's full-state output."""
import pytest
import torch

from esm.models.esmc import EsmcConfig, EsmcModel
from promera2.model.esmc import ESMCPairEmbedder


@pytest.mark.parametrize("length", [16, 128])
def test_streamed_native_states_and_shim_gradients_match(length):
    torch.manual_seed(5)
    model = EsmcModel(EsmcConfig(hidden_size=32, num_attention_heads=4,
                                num_hidden_layers=3)).eval().requires_grad_(False)
    module = ESMCPairEmbedder(pair_dim=4, model_name="unused", lm_dim=32, num_layers=3)
    object.__setattr__(module, "_esmc_model", model)
    ids = torch.randint(4, 25, (2, length))
    chain_ids = torch.zeros_like(ids)
    chain_ids[:, length // 2:] = 1
    chain_ids[1, -2:] = -1
    mapping = torch.tensor([[1, length // 2, -1, 1], [length - 3, 2, 0, -1]])
    with torch.inference_mode():
        expected = module._gather_cropped_hidden_states(model, ids, chain_ids, mapping)
    actual = module.compute_cropped_hidden_states({"esmc_input_ids": ids,
        "esmc_sequence_id": chain_ids, "esmc_crop_to_input": mapping})
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (2, 4, 4, 32)
    assert not actual.is_inference()
    gradients = []
    for hidden in [expected.clone(), actual]:
        module.zero_grad(set_to_none=True)
        module.language_model(hidden).square().sum().backward()
        gradients.append([p.grad.clone() for p in module.language_model.parameters()])
    for old, new in zip(*gradients):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    assert not model.transformer.norm._forward_hooks
    assert all(not b._forward_pre_hooks for b in model.transformer.blocks)


def test_streaming_removes_hooks_after_exception():
    model = EsmcModel(EsmcConfig(hidden_size=32, num_attention_heads=4,
                                num_hidden_layers=1)).eval()
    module = ESMCPairEmbedder(pair_dim=4, model_name="unused", lm_dim=32, num_layers=1)
    with pytest.raises(RuntimeError):
        module._stream_cropped_hidden_states(model, torch.ones(1, 4, dtype=torch.long),
            torch.zeros(1, 4, dtype=torch.long), torch.tensor([[100]]))
    assert not model.transformer.norm._forward_hooks
    assert all(not b._forward_pre_hooks for b in model.transformer.blocks)
