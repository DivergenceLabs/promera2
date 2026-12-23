from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from promera2.data.esmc import (
    ESMC_CLS_TOKEN_ID,
    ESMC_MASK_TOKEN_ID,
    ESMC_EOS_TOKEN_ID,
    ESMC_SEQUENCE_TOKEN_IDS,
    featurize_esmc_input,
)
from promera2.model.esmc import ESMCPairEmbedder, SingleToPair


def _chain(sequence, residue_indices, *, chain_type="polymer:polypeptide(L)"):
    return SimpleNamespace(
        seq=sequence,
        ridx=np.asarray(residue_indices, dtype=np.int64),
        type=chain_type,
    )


def test_full_chain_is_encoded_and_crop_maps_back():
    structure = SimpleNamespace(
        chains={
            # Only residues 2 and 4 survived the structural crop, but seq is
            # deliberately the complete six-residue chain.
            "A1": _chain("ACDEFG", [2, 4]),
            "L1": _chain("", [1], chain_type="non-polymer"),
            "B1": _chain("WY", [1, 2]),
        }
    )
    token_features = {
        "restype": np.zeros(5, dtype=np.int64),
        "asym_id": np.array([0, 0, 1, 2, 2]),
        "is_protein": np.array([1, 1, 0, 1, 1]),
        "residue_index": np.array([2, 4, 1, 1, 2]),
    }

    feats = featurize_esmc_input(structure, token_features)

    expected_a = [
        ESMC_CLS_TOKEN_ID,
        ESMC_SEQUENCE_TOKEN_IDS["A"],
        ESMC_SEQUENCE_TOKEN_IDS["C"],
        ESMC_SEQUENCE_TOKEN_IDS["D"],
        ESMC_SEQUENCE_TOKEN_IDS["E"],
        ESMC_SEQUENCE_TOKEN_IDS["F"],
        ESMC_SEQUENCE_TOKEN_IDS["G"],
        ESMC_EOS_TOKEN_ID,
    ]
    expected_b = [
        ESMC_CLS_TOKEN_ID,
        ESMC_SEQUENCE_TOKEN_IDS["W"],
        ESMC_SEQUENCE_TOKEN_IDS["Y"],
        ESMC_EOS_TOKEN_ID,
    ]
    np.testing.assert_array_equal(
        feats["esmc_input_ids"], expected_a + expected_b
    )
    np.testing.assert_array_equal(
        feats["esmc_sequence_id"], [0] * len(expected_a) + [1] * len(expected_b)
    )
    # A: residue 2 -> packed position 2, residue 4 -> 4. Ligand is absent.
    # B starts at packed position 8, with residue tokens at 9 and 10.
    np.testing.assert_array_equal(
        feats["esmc_crop_to_input"], [2, 4, -1, 9, 10]
    )


def test_x_residue_is_hidden_with_mask_in_plm_input():
    structure = SimpleNamespace(chains={"A": _chain("AXC", [1, 2, 3])})
    token_features = {
        "restype": np.zeros(3, dtype=np.int64),
        "asym_id": np.zeros(3, dtype=np.int64),
        "is_protein": np.ones(3, dtype=np.int64),
        "residue_index": np.array([1, 2, 3]),
    }

    feats = featurize_esmc_input(structure, token_features)

    assert feats["esmc_input_ids"].tolist() == [
        ESMC_CLS_TOKEN_ID,
        ESMC_SEQUENCE_TOKEN_IDS["A"],
        ESMC_MASK_TOKEN_ID,
        ESMC_SEQUENCE_TOKEN_IDS["C"],
        ESMC_EOS_TOKEN_ID,
    ]


def test_long_chain_uses_crop_aware_bounded_window():
    sequence = "A" * 100 + "C" * 10 + "D" * 100
    structure = SimpleNamespace(chains={"A": _chain(sequence, [103, 108])})
    token_features = {
        "restype": np.zeros(2, dtype=np.int64),
        "asym_id": np.zeros(2, dtype=np.int64),
        "is_protein": np.ones(2, dtype=np.int64),
        "residue_index": np.array([103, 108]),
    }

    feats = featurize_esmc_input(structure, token_features, max_sequence_length=32)

    # 32 residues plus one boundary token on either side.
    assert len(feats["esmc_input_ids"]) == 34
    mapped = feats["esmc_crop_to_input"]
    assert np.all(mapped > 0)
    assert feats["esmc_input_ids"][mapped].tolist() == [ESMC_SEQUENCE_TOKEN_IDS["C"]] * 2


def test_crop_spanning_more_than_limit_leaves_distant_tokens_unconditioned():
    sequence = "A" * 100
    structure = SimpleNamespace(chains={"A": _chain(sequence, [1, 2, 99])})
    token_features = {
        "restype": np.zeros(3, dtype=np.int64),
        "asym_id": np.zeros(3, dtype=np.int64),
        "is_protein": np.ones(3, dtype=np.int64),
        "residue_index": np.array([1, 2, 99]),
    }

    feats = featurize_esmc_input(
        structure, token_features, max_sequence_length=16
    )

    assert len(feats["esmc_input_ids"]) == 18
    np.testing.assert_array_equal(feats["esmc_crop_to_input"], [1, 2, -1])


class _FakeESMC(nn.Module):
    def __init__(self, num_hidden_states, hidden_dim):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.num_hidden_states = num_hidden_states
        self.hidden_dim = hidden_dim

    def forward(
        self,
        *,
        input_ids,
        sequence_id,
        output_hidden_states,
        return_dict,
    ):
        del sequence_id, output_hidden_states, return_dict
        values = input_ids.float()[None, :, :, None]
        layers = torch.arange(
            self.num_hidden_states,
            device=input_ids.device,
            dtype=torch.float32,
        )[:, None, None, None]
        dims = torch.arange(
            self.hidden_dim,
            device=input_ids.device,
            dtype=torch.float32,
        )[None, None, None, :]
        return SimpleNamespace(hidden_states=values + layers + dims)


def test_cropped_hidden_states_are_gathered_before_pair_projection():
    module = ESMCPairEmbedder(
        pair_dim=3,
        model_name="unused",
        lm_dim=4,
        num_layers=2,
    )
    fake = _FakeESMC(num_hidden_states=3, hidden_dim=4)
    object.__setattr__(module, "_esmc_model", fake)

    feats = {
        "esmc_input_ids": torch.tensor([[0, 5, 6, 2]]),
        "esmc_sequence_id": torch.tensor([[0, 0, 0, 0]]),
        "esmc_crop_to_input": torch.tensor([[2, -1, 1]]),
    }
    hidden = module.compute_cropped_hidden_states(feats)

    assert hidden.shape == (1, 3, 3, 4)
    torch.testing.assert_close(
        hidden[0, 0],
        torch.tensor(
            [[6, 7, 8, 9], [7, 8, 9, 10], [8, 9, 10, 11]],
            dtype=torch.float32,
        ),
    )
    assert torch.count_nonzero(hidden[0, 1]) == 0
    assert not hidden.requires_grad

    pair = module(feats)
    assert pair.shape == (1, 3, 3, 3)
    pair.sum().backward()
    assert module.language_model.base_z_combine.grad is not None
    # The frozen ESM-C model is not part of the model weights.
    assert not any("esmc_model" in key for key in module.state_dict())


def test_single_to_pair_retains_order_through_signed_difference():
    module = SingleToPair(input_dim=1, downproject_dim=1, output_dim=1)
    with torch.no_grad():
        module.downproject.weight.fill_(1)
        module.downproject.bias.zero_()
        module.output_mlp[0].weight.zero_()
        module.output_mlp[0].weight[0, 1] = 1
        module.output_mlp[0].bias.zero_()
        module.output_mlp[2].weight.fill_(1)
        module.output_mlp[2].bias.zero_()

    pair = module(torch.tensor([[[1.0], [3.0]]]))
    assert pair[0, 0, 1, 0] < pair[0, 1, 0, 0]
