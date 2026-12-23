"""Full-chain ESM-C inputs and crop-to-language-model alignment.

ESM-C must see the protein sequence before the structural crop is applied.  A
cropped TinyProt ``Chain`` retains its complete ``seq`` attribute, while
``ridx`` identifies the residues retained by the crop.  This module packs the
complete sequences of the protein chains represented in an example and emits
an explicit map from each structure token back to its full-chain LM position.

The packing follows ESMFold2: every chain is independently wrapped in
``<cls> ... <eos>`` and receives its own ``sequence_id``.  ESM-C can therefore
process all represented chains in one call without allowing attention between
chains.  Modified residues that produce multiple atom tokens map all of those
tokens to the same residue embedding.
"""

from collections.abc import Mapping

import numpy as np


ESMC_CLS_TOKEN_ID = 0
ESMC_EOS_TOKEN_ID = 2
ESMC_UNK_TOKEN_ID = 3
ESMC_MASK_TOKEN_ID = 32
ESMC_MAX_SEQUENCE_LENGTH = 2048

# From the biohub/ESMC-* tokenizer.json, so that featurization does not import the ESM package.
ESMC_SEQUENCE_TOKEN_IDS = {
    "L": 4,
    "A": 5,
    "G": 6,
    "V": 7,
    "S": 8,
    "E": 9,
    "R": 10,
    "T": 11,
    "I": 12,
    "D": 13,
    "P": 14,
    "K": 15,
    "Q": 16,
    "N": 17,
    "F": 18,
    "Y": 19,
    "M": 20,
    "H": 21,
    "W": 22,
    "C": 23,
    "X": 24,
    "B": 25,
    "U": 26,
    "Z": 27,
    "O": 28,
    ".": 29,
    "-": 30,
    "|": 31,
}


def _encode_sequence(sequence: str) -> np.ndarray:
    return np.fromiter(
        (
            ESMC_SEQUENCE_TOKEN_IDS.get(letter.upper(), ESMC_UNK_TOKEN_ID)
            for letter in sequence
        ),
        dtype=np.int64,
        count=len(sequence),
    )


def _crop_aware_window(
    sequence_length: int,
    required_positions: np.ndarray,
    max_sequence_length: int,
) -> tuple[int, int]:
    """Choose the window of a long chain that covers the most cropped residues.

    Positions are zero-indexed in the complete chain. Tokens outside the window
    remain valid structure tokens but receive no ESM-C feature.
    """

    if sequence_length <= max_sequence_length:
        return 0, sequence_length

    positions = np.unique(np.asarray(required_positions, dtype=np.int64))
    positions = positions[(positions >= 0) & (positions < sequence_length)]
    if positions.size == 0:
        return 0, max_sequence_length

    left = 0
    best_left = 0
    best_right = 0
    for right in range(len(positions)):
        while positions[right] - positions[left] >= max_sequence_length:
            left += 1
        if right - left > best_right - best_left:
            best_left, best_right = left, right

    covered_min = int(positions[best_left])
    covered_max = int(positions[best_right])
    covered_span = covered_max - covered_min + 1
    slack = max_sequence_length - covered_span
    start = covered_min - slack // 2
    start = min(max(start, 0), sequence_length - max_sequence_length)
    return start, start + max_sequence_length


def featurize_esmc_input(
    structure,
    token_features: Mapping[str, np.ndarray],
    *,
    max_sequence_length: int = ESMC_MAX_SEQUENCE_LENGTH,
) -> dict[str, np.ndarray]:
    """Pack full protein sequences and align cropped structure tokens to them.

    ``structure`` is the (possibly cropped) TinyProt ``Structure`` whose chains
    keep their complete ``chain.seq``; ``token_features`` is the output of
    ``AF3Featurizer`` for it. Chains longer than ``max_sequence_length`` use a
    crop-aware contiguous window.

    Returns ``esmc_input_ids`` and ``esmc_sequence_id`` on the packed full-chain
    axis and ``esmc_crop_to_input`` on the structure-token axis, where
    non-protein tokens map to ``-1``.
    """

    num_tokens = len(token_features["restype"])
    crop_to_input = np.full(num_tokens, -1, dtype=np.int64)

    packed_ids: list[np.ndarray] = []
    packed_sequence_ids: list[np.ndarray] = []
    cursor = 0
    protein_sequence_id = 0

    # AF3Featurizer assigns numeric asym IDs in structure insertion order.
    for numeric_asym_id, (chain_key, chain) in enumerate(structure.chains.items()):
        if chain.type != "polymer:polypeptide(L)":
            continue
        if not hasattr(chain, "seq"):
            raise ValueError(
                f"Protein chain {chain_key!r} has no full sequence; ESM-C "
                "features must be constructed before sequence context is lost"
            )

        sequence = str(chain.seq)
        token_mask = (
            np.asarray(token_features["asym_id"]) == numeric_asym_id
        ) & np.asarray(token_features["is_protein"], dtype=bool)
        residue_index = np.asarray(token_features["residue_index"])[token_mask]
        positions = residue_index.astype(np.int64) - 1
        if np.any(positions < 0) or np.any(positions >= len(sequence)):
            raise ValueError(
                f"Cropped residue index outside full sequence for chain "
                f"{chain_key!r}: sequence length={len(sequence)}, "
                f"indices={residue_index.tolist()}"
            )

        window_start, window_end = _crop_aware_window(
            len(sequence), positions, max_sequence_length
        )
        residue_ids = _encode_sequence(sequence[window_start:window_end])
        # X marks an unknown or designed residue and is shown to ESM-C as <mask>.
        residue_ids[residue_ids == ESMC_SEQUENCE_TOKEN_IDS["X"]] = ESMC_MASK_TOKEN_ID

        wrapped = np.concatenate(
            [
                np.array([ESMC_CLS_TOKEN_ID], dtype=np.int64),
                residue_ids,
                np.array([ESMC_EOS_TOKEN_ID], dtype=np.int64),
            ]
        )
        packed_ids.append(wrapped)
        packed_sequence_ids.append(
            np.full(len(wrapped), protein_sequence_id, dtype=np.int64)
        )

        # +1 skips this chain's leading <cls>. The atom tokens of one modified
        # residue all receive the same position.
        in_window = (positions >= window_start) & (positions < window_end)
        token_indices = np.flatnonzero(token_mask)
        crop_to_input[token_indices[in_window]] = (
            cursor + 1 + positions[in_window] - window_start
        )

        cursor += len(wrapped)
        protein_sequence_id += 1

    if packed_ids:
        input_ids = np.concatenate(packed_ids)
        sequence_id = np.concatenate(packed_sequence_ids)
    else:
        # A ligand-only example still needs a nonempty input accepted by ESM-C.
        input_ids = np.array(
            [ESMC_CLS_TOKEN_ID, ESMC_EOS_TOKEN_ID], dtype=np.int64
        )
        sequence_id = np.zeros(2, dtype=np.int64)

    return {
        "esmc_input_ids": input_ids,
        "esmc_sequence_id": sequence_id,
        "esmc_crop_to_input": crop_to_input,
    }
