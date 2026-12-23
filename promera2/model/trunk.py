# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
from functools import partial
from typing import Dict, Tuple

import torch
from tinyprot.feature import _ntoks
from torch import Tensor, nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .encoders import AtomAttentionEncoder
from .layers.fused_residual import fused_dropout_residual
from .layers.outer_product_mean import OuterProductMean
from .layers.pair_averaging import PairWeightedAveraging
from .layers.transition import Transition
from .layers.triangular_mult import (
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)

# Above this many tokens the MSA stack computes its updates in chunks.
_chunk_size_threshold = 384


def _latent_compute_input(state: Tensor) -> Tensor:
    """Use BF16 tensor-core inputs while retaining an FP32 residual state."""
    if (
        state.is_cuda
        and state.dtype == torch.float32
        and torch.is_autocast_enabled("cuda")
    ):
        return state.to(torch.bfloat16)
    return state


def _row_mask(state: Tensor) -> Tensor:
    """FP32 row mask (B, N, 1, 1) of the residual kernels: all ones, there is no row dropout at inference.
    The dtype matters: the fused kernels need an FP32 mask, and it promotes a BF16 state to FP32."""
    return torch.ones_like(state[:, :, 0:1, 0:1], dtype=torch.float32)


class InputEmbedder(nn.Module):
    """Per-token input features: atom encoding, identity, profile and epitope flags."""

    def __init__(self, atom_s: int, token_s: int, atom_feature_dim: int) -> None:
        super().__init__()
        self.atom_attention_encoder = AtomAttentionEncoder(atom_s, token_s, atom_feature_dim)
        self.anti_epitope_embedding = nn.Embedding(2, token_s, padding_idx=0)
        nn.init.zeros_(self.anti_epitope_embedding.weight)

    def forward(self, feats: Dict[str, Tensor]) -> Tensor:
        profile = feats["profile"]
        deletion_mean = feats["deletion_mean"].unsqueeze(-1)

        a, _, _, _, _ = self.atom_attention_encoder(feats)
        a = torch.where(feats["is_std"][..., None], 0.0, a)

        a = a + self.anti_epitope_embedding(feats["is_anti_epitope"].long())

        is_epitope = feats["is_epitope"].float().unsqueeze(-1)
        # Design passes a soft amino-acid identity for the residues it
        # optimizes; folding and scoring use the one-hot residue type.
        res_type = feats.get("restype_soft")
        if res_type is None:
            res_type = torch.nn.functional.one_hot(feats["restype"], _ntoks)
        s = torch.cat([a, res_type, profile, deletion_mean, is_epitope], dim=-1)
        return s


class MSAModule(nn.Module):
    """MSA stack: updates the pair representation from the alignment."""

    def __init__(self, msa_s: int, token_z: int, s_input_dim: int, msa_blocks: int) -> None:
        super().__init__()
        self.s_proj = nn.Linear(s_input_dim, msa_s, bias=False)
        self.msa_proj = nn.Linear(_ntoks + 2, msa_s, bias=False)
        # Every block is activation-checkpointed, so a backward pass through the stack stores one block's
        # activations at a time. The non-reentrant checkpoint recomputes a BF16 forward as BF16.
        self.layers = nn.ModuleList(checkpoint_wrapper(MSALayer(msa_s, token_z)) for _ in range(msa_blocks))

    def forward(self, z: Tensor, emb: Tensor, feats: Dict[str, Tensor]) -> Tensor:
        """Return the update of the pair representation ``z`` (B, N, N, token_z)."""
        if z.shape[1] > _chunk_size_threshold:
            chunk_heads_pwa = True
            chunk_size_transition_z = 64
            chunk_size_transition_msa = 32
            chunk_size_outer_product = 4
        else:
            chunk_heads_pwa = False
            chunk_size_transition_z = None
            chunk_size_transition_msa = None
            chunk_size_outer_product = None

        msa = feats["msa"]
        has_deletion = feats["has_deletion"].unsqueeze(-1)
        deletion_value = feats["deletion_value"].unsqueeze(-1)
        msa_mask = feats["msa_mask"]
        token_mask = feats["token_pad_mask"].float()
        token_mask = token_mask[:, :, None] * token_mask[:, None, :]

        msa_one_hot = (feats["msa_soft"] if "msa_soft" in feats else
                       torch.nn.functional.one_hot(msa, _ntoks))
        m = torch.cat([msa_one_hot, has_deletion, deletion_value], dim=-1)
        m = self.msa_proj(m)
        m = m + self.s_proj(emb).unsqueeze(1)
        if m.is_cuda:
            # The residual streams stay in FP32; the projections inside each
            # block run under the caller's BF16 autocast.
            m = m.to(torch.float32)
            z = z.to(torch.float32)

        for layer in self.layers:
            z, m = layer(
                z,
                m,
                token_mask,
                msa_mask,
                chunk_heads_pwa,
                chunk_size_transition_z,
                chunk_size_transition_msa,
                chunk_size_outer_product,
            )
        return z


class MSALayer(nn.Module):
    """One MSA block with FP32 residual streams."""

    def __init__(self, msa_s: int, token_z: int) -> None:
        super().__init__()
        self.msa_transition = Transition(
            dim=msa_s, hidden=msa_s * 4, fused_layer_norm=True
        )
        self.pair_weighted_averaging = PairWeightedAveraging(
            c_m=msa_s,
            c_z=token_z,
            c_h=32,
            num_heads=8,
        )
        self.tri_mul_out = TriangleMultiplicationOutgoing(token_z)
        self.tri_mul_in = TriangleMultiplicationIncoming(token_z)
        self.z_transition = Transition(
            dim=token_z, hidden=token_z * 4, fused_layer_norm=True
        )
        self.outer_product_mean = OuterProductMean(
            c_in=msa_s,
            c_hidden=32,
            c_out=token_z,
        )

    def forward(
        self,
        z: Tensor,
        m: Tensor,
        token_mask: Tensor,
        msa_mask: Tensor,
        chunk_heads_pwa: bool,
        chunk_size_transition_z: int | None,
        chunk_size_transition_msa: int | None,
        chunk_size_outer_product: int | None,
    ) -> Tuple[Tensor, Tensor]:
        msa_update = self.pair_weighted_averaging(
            _latent_compute_input(m),
            _latent_compute_input(z),
            token_mask,
            chunk_heads_pwa,
        )
        m = fused_dropout_residual(m, msa_update, _row_mask(m))
        m = m + self.msa_transition(
            _latent_compute_input(m), chunk_size_transition_msa
        )

        z = z + self.outer_product_mean(
            _latent_compute_input(m), msa_mask, chunk_size_outer_product
        )

        for tri_mul in (self.tri_mul_out, self.tri_mul_in):
            update = tri_mul(_latent_compute_input(z), mask=token_mask)
            z = fused_dropout_residual(z, update, _row_mask(z))
        z = z + self.z_transition(
            _latent_compute_input(z), chunk_size_transition_z
        )

        return z, m


class PairformerModule(nn.Module):
    """ESMFold2-style trunk: a stack of pair-only Pairformer blocks.

    The main trunk keeps its pair state in FP32; the confidence heads start
    from a BF16 state (``bf16_state``) and, depending on the model weights,
    add their residuals with the fused kernels or with the reference
    operations, which promote the state to FP32.
    ``checkpoint_group_size`` is the number of blocks per activation
    checkpoint of a stack that is differentiated in training mode: the main
    trunk during design, never the heads.
    """

    def __init__(
        self,
        token_z: int,
        num_blocks: int,
        bf16_state: bool,
        fused_residual: bool,
        fused_triangle_epilogue: bool,
        checkpoint_group_size: int | None = None,
    ) -> None:
        super().__init__()
        self.checkpoint_group_size = checkpoint_group_size
        self.bf16_state = bf16_state
        self.layers = nn.ModuleList(
            PairformerLayer(
                token_z,
                fp32_state=not bf16_state,
                fused_residual=fused_residual,
                fused_triangle_epilogue=fused_triangle_epilogue,
            )
            for _ in range(num_blocks)
        )

    def _forward_layer_range(
        self,
        start: int,
        end: int,
        pair_mask: Tensor,
        z: Tensor,
    ) -> Tensor:
        for index in range(start, end):
            z = self.layers[index](z, pair_mask)
        return z

    def forward(self, z: Tensor, pair_mask: Tensor) -> Tensor:
        if z.is_cuda:
            # GEMMs still run under BF16 autocast. The state dtype determines
            # whether each block rounds its residual stream back to BF16.
            z = z.to(torch.bfloat16 if self.bf16_state else torch.float32)

        if not (self.training and torch.is_grad_enabled()):
            for layer in self.layers:
                z = layer(z, pair_mask)
            return z

        # Design puts the trunk's stack, and not its blocks, in training mode
        # to differentiate through it. Checkpointing groups of blocks keeps
        # that backward pass within GPU memory.
        group_size = self.checkpoint_group_size
        for start in range(0, len(self.layers), group_size):
            end = min(start + group_size, len(self.layers))
            run_group = partial(self._forward_layer_range, start, end, pair_mask)
            z = activation_checkpoint(run_group, z, use_reentrant=False)
        return z


class PairformerLayer(nn.Module):
    """Triangle multiplications and a transition on the pair representation."""

    def __init__(
        self,
        token_z: int,
        fp32_state: bool,
        fused_residual: bool,
        fused_triangle_epilogue: bool,
    ) -> None:
        super().__init__()
        self.fp32_state = fp32_state
        self.fused_residual = fused_residual
        self.fused_triangle_epilogue = fused_triangle_epilogue
        self.tri_mul_out = TriangleMultiplicationOutgoing(token_z)
        self.tri_mul_in = TriangleMultiplicationIncoming(token_z)
        self.transition_z = Transition(
            token_z,
            token_z * 4,
            packed_projection=True,
            fused_layer_norm=True,
        )

    def _triangle_update(
        self, tri_mul: nn.Module, z: Tensor, pair_mask: Tensor
    ) -> Tensor:
        mask = _row_mask(z)
        if self.fused_triangle_epilogue:
            # Returns None unless the state is BF16 on CUDA.
            fused = tri_mul.forward_with_residual(
                _latent_compute_input(z), pair_mask, z, mask
            )
            if fused is not None:
                return fused
        update = tri_mul(_latent_compute_input(z), mask=pair_mask)
        if self.fused_residual:
            return fused_dropout_residual(z, update, mask)
        # The FP32 mask promotes a BF16 state to FP32 here.
        return z + mask * update

    def forward(self, z: Tensor, pair_mask: Tensor) -> Tensor:
        z = self._triangle_update(self.tri_mul_out, z, pair_mask)
        z = self._triangle_update(self.tri_mul_in, z, pair_mask)
        if self.fp32_state:
            return z + self.transition_z(_latent_compute_input(z))
        if self.fused_residual:
            return self.transition_z(z, residual=z)
        return z + self.transition_z(z)


class DistogramModule(nn.Module):
    def __init__(self, token_z: int, num_bins: int) -> None:
        super().__init__()
        self.distogram = nn.Linear(token_z, num_bins)

    def forward(self, z: Tensor) -> Tensor:
        with torch.autocast(device_type=z.device.type, enabled=False):
            z = z.float()
            z = z + z.transpose(1, 2)
            return self.distogram(z)
