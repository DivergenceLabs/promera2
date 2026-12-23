import numpy as np
import torch

from promera2.data.utils import collate


def test_collate_pads_atom_features_to_whole_windows():
    item = {
        "ref_pos": np.ones((40, 3), dtype=np.float64),
        "atom_pad_mask": np.ones(40, dtype=bool),
        "restype": np.arange(5, dtype=np.int32),
        "msa_chars": np.array([["A", "C"]]),
        "name": "complex",
    }
    batch = collate([item])
    assert batch["ref_pos"].shape == (1, 64, 3) and batch["ref_pos"].dtype == torch.float32
    assert batch["atom_pad_mask"].dtype == torch.bool
    assert batch["atom_pad_mask"][0].tolist() == [True] * 40 + [False] * 24
    assert batch["restype"].shape == (1, 5) and batch["restype"].dtype == torch.int64
    assert batch["name"] == ["complex"] and np.array_equal(batch["msa_chars"][0], item["msa_chars"])
