# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
# build_atom_3d_rope and apply_atom_3d_rope are modified from build_3d_rope and apply_rotary_emb_3d in
# esm/models/esmfold2/layers.py of ESM 3.4.1.post1 (https://github.com/Biohub/esm), Copyright 2026 Biohub.
# All rights reserved. Licensed under the Apache License, Version 2.0; see NOTICE.
import math

from einops.layers.torch import Rearrange
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .fused_rope import fused_fp32_rope


def center_3d_rope_positions(positions: Tensor, mask: Tensor) -> Tensor:
    """Center coordinate-valid positions before constructing rotary phases."""
    mask = mask.bool()
    weights = mask.unsqueeze(-1).to(dtype=torch.float32)
    center = (positions.float() * weights).sum(dim=1, keepdim=True) / weights.sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)
    return torch.where(mask.unsqueeze(-1), positions.float() - center, 0.0)


def build_atom_3d_rope(
    positions: Tensor,
    head_dim: int,
    *,
    spatial_pairs_per_axis: int,
    spatial_base_frequency: float,
    spatial_frequency_scale: float,
) -> tuple[Tensor, Tensor]:
    """Build axis-wise 3D rotary phases of positions (B, N, 3).

    This follows ESMFold2's atom-attention parameterization.  Phase
    construction is always performed in float32; callers cast the resulting
    cosine and sine tables to the Q/K dtype when applying them.
    """
    if head_dim % 2:
        raise ValueError(f"3D RoPE requires an even head_dim, got {head_dim}")
    if positions.shape[-1] != 3:
        raise ValueError(
            f"3D RoPE positions must end in xyz, got {positions.shape}"
        )
    half_dim = head_dim // 2
    active_pairs = 3 * spatial_pairs_per_axis
    if active_pairs > half_dim:
        raise ValueError(
            "3D RoPE requests "
            f"{active_pairs} rotary pairs but head_dim={head_dim} has only "
            f"{half_dim}"
        )
    if spatial_base_frequency <= 0 or spatial_frequency_scale <= 0:
        raise ValueError("3D RoPE base frequencies must be positive")

    device = positions.device
    spatial_inv_frequency = spatial_frequency_scale / (
        spatial_base_frequency
        ** (
            torch.arange(
                spatial_pairs_per_axis,
                dtype=torch.float32,
                device=device,
            )
            / max(spatial_pairs_per_axis, 1)
        )
    )
    phases = torch.einsum(
        "bna,k->bnak", positions.float(), spatial_inv_frequency
    ).reshape(*positions.shape[:2], 3 * spatial_pairs_per_axis)
    if active_pairs < half_dim:
        phases = F.pad(phases, (0, half_dim - active_pairs))
    return phases.cos(), phases.sin()


def apply_atom_3d_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply precomputed atom 3D RoPE to ``[B, N, H, D]`` Q or K."""
    rotary_dim = 2 * cos.shape[-1]
    if rotary_dim > x.shape[-1]:
        raise ValueError(
            f"rotary dimension {rotary_dim} exceeds head dimension {x.shape[-1]}"
        )
    if (
        x.is_cuda and x.dtype == torch.float32
        and cos.dtype == torch.float32 and sin.dtype == torch.float32
        and not cos.requires_grad and not sin.requires_grad
        and cos.shape[-1] > 0
        and cos.shape[:2] == x.shape[:2] and sin.shape == cos.shape
        and x.numel() > 0
        and cos.device == x.device and sin.device == x.device
    ):
        return fused_fp32_rope(x, cos, sin)
    rotary = x[..., :rotary_dim]
    first, second = rotary.chunk(2, dim=-1)
    rotated_half = torch.cat((-second, first), dim=-1)
    cos = torch.cat((cos, cos), dim=-1).unsqueeze(2).to(dtype=x.dtype)
    sin = torch.cat((sin, sin), dim=-1).unsqueeze(2).to(dtype=x.dtype)
    rotated = rotary * cos + rotated_half * sin
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


class AttentionPairBias(nn.Module):
    def __init__(
        self,
        c_s: int,
        c_z: int,
        num_heads: int,
        inf: float = 1e6,
        packed_projection: bool = False,
    ) -> None:
        super().__init__()

        assert c_s % num_heads == 0

        self.c_s = c_s
        self.num_heads = num_heads
        self.head_dim = c_s // num_heads
        self.inf = inf
        self.packed_projection = packed_projection

        if packed_projection:
            # One GEMM for Q/K/V/gate; Q alone has a bias.
            self.proj_qkvg = nn.Linear(c_s, 4 * c_s, bias=False)
            self.proj_q_bias = nn.Parameter(torch.empty(c_s))
            nn.init.uniform_(
                self.proj_q_bias,
                -1.0 / math.sqrt(c_s),
                1.0 / math.sqrt(c_s),
            )
        else:
            self.proj_q = nn.Linear(c_s, c_s)
            self.proj_k = nn.Linear(c_s, c_s, bias=False)
            self.proj_v = nn.Linear(c_s, c_s, bias=False)
            self.proj_g = nn.Linear(c_s, c_s, bias=False)

        self.proj_z = nn.Sequential(
            nn.LayerNorm(c_z),
            nn.Linear(c_z, num_heads, bias=False),
            Rearrange("b ... h -> b h ..."),
        )

        self.proj_o = nn.Linear(c_s, c_s, bias=False)

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        rope: tuple[Tensor, Tensor, Tensor, Tensor],
        multiplicity: int = 1,
        to_keys=None,
        model_cache=None,
        windows: int = 1,
    ) -> Tensor:
        """Attend over ``s`` (B, S, D) with a bias from ``z`` (B, N, N, D).

        ``mask`` is the key mask (B, S), ``rope`` the rotary cosines and sines
        of the queries and of the keys, and ``multiplicity`` the number of
        diffusion samples per example; ``model_cache`` reuses the projected
        pair bias across diffusion steps. ``windows`` is the number of rows of
        ``z`` per example: the atom transformer splits the atoms of an example
        into subsets of query atoms and orders the rows of ``s`` as (example,
        diffusion sample, subset) and those of ``z`` as (example, subset).
        """
        B = s.shape[0]

        if to_keys is not None:
            k_in = to_keys(s)
            mask = to_keys(mask.unsqueeze(-1)).squeeze(-1)
        else:
            k_in = s

        if self.packed_projection:
            if to_keys is not None:
                raise ValueError("packed QKVG does not support a separate key input")
            q, k, v, g = self.proj_qkvg(s).chunk(4, dim=-1)
            q = q + self.proj_q_bias
        else:
            q = self.proj_q(s)
            k = self.proj_k(k_in)
            v = self.proj_v(k_in)
            g = self.proj_g(s)
        q = q.view(B, -1, self.num_heads, self.head_dim)
        k = k.view(B, -1, self.num_heads, self.head_dim)
        v = v.view(B, -1, self.num_heads, self.head_dim)
        q_cos, q_sin, k_cos, k_sin = rope
        q = apply_atom_3d_rope(q, q_cos, q_sin)
        k = apply_atom_3d_rope(k, k_cos, k_sin)

        if model_cache is None or "z" not in model_cache:
            z = self.proj_z(z)

            if model_cache is not None:
                model_cache["z"] = z
        else:
            z = model_cache["z"]
        # One copy of the bias per diffusion sample, in blocks of `windows` rows,
        # so that every row of s gets the bias of its own atoms.
        z = (
            z.unflatten(0, (-1, windows))
            .repeat_interleave(multiplicity, 0)
            .flatten(0, 1)
        )

        g = g.sigmoid()

        additive_bias = z + (1 - mask[:, None, None].to(dtype=z.dtype)) * -self.inf
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=additive_bias,
            dropout_p=0.0,
            scale=1.0 / math.sqrt(self.head_dim),
        ).transpose(1, 2)
        o = o.reshape(B, -1, self.c_s)
        o = g * o
        return self.proj_o(o)
