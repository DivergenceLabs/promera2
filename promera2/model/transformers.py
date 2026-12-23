# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
# started from code from https://github.com/lucidrains/alphafold3-pytorch, MIT License, Copyright (c) 2024 Phil Wang

import torch
from torch import nn, sigmoid
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.nn import (
    Linear,
    Module,
    ModuleList,
    Sequential,
)

from .layers.attention import AttentionPairBias
from .utils import LinearNoBias, SwiGLU

# The token transformer stores its projections packed (one weight matrix per
# GEMM); the atom transformers store them separately. `packed_projection`
# selects the layout, the function is the same.


class AdaLN(Module):
    """Adaptive layer norm: `a` is normalized, then scaled and shifted by `s`."""

    def __init__(self, dim, dim_single_cond, *, packed_projection):
        super().__init__()
        self.a_norm = nn.LayerNorm(dim, elementwise_affine=False, bias=False)
        self.s_norm = nn.LayerNorm(dim_single_cond, bias=False)
        self.packed_projection = packed_projection
        if packed_projection:
            # Rows [:dim] give the scale logits, rows [dim:] the shift. Only
            # the scale has a bias.
            self.s_affine = LinearNoBias(dim_single_cond, 2 * dim)
            self.s_scale_bias = nn.Parameter(torch.empty(dim))
            nn.init.kaiming_uniform_(self.s_affine.weight, a=5**0.5)
            bound = 1 / dim_single_cond**0.5
            nn.init.uniform_(self.s_scale_bias, -bound, bound)
        else:
            self.s_scale = Linear(dim_single_cond, dim)
            self.s_bias = LinearNoBias(dim_single_cond, dim)

    def forward(self, a, s):
        a = self.a_norm(a)
        s = self.s_norm(s)
        if self.packed_projection:
            scale_logits, shift = self.s_affine(s).chunk(2, dim=-1)
            return sigmoid(scale_logits + self.s_scale_bias) * a + shift
        return sigmoid(self.s_scale(s)) * a + self.s_bias(s)


class ConditionedTransitionBlock(Module):
    """SwiGLU transition on AdaLN(a, s), gated by the conditioning `s`."""

    def __init__(self, dim_single, dim_single_cond, expansion_factor=2, *, packed_projection):
        super().__init__()

        self.adaln = AdaLN(dim_single, dim_single_cond, packed_projection=packed_projection)

        dim_inner = int(dim_single * expansion_factor)
        self.packed_projection = packed_projection
        if packed_projection:
            self.input_projection = LinearNoBias(dim_single, 2 * dim_inner)
        else:
            self.swish_gate = Sequential(
                LinearNoBias(dim_single, dim_inner * 2),
                SwiGLU(),
            )
        self.b_to_a = LinearNoBias(dim_inner, dim_single)

        output_projection_linear = Linear(dim_single_cond, dim_single)
        nn.init.zeros_(output_projection_linear.weight)
        nn.init.constant_(output_projection_linear.bias, -2.0)

        self.output_projection = nn.Sequential(output_projection_linear, nn.Sigmoid())

    def forward(
        self,
        a,
        s,
    ):
        a = self.adaln(a, s)
        if self.packed_projection:
            value, gate = self.input_projection(a).chunk(2, dim=-1)
            b = value * torch.nn.functional.silu(gate)
        else:
            b = self.swish_gate(a)
        a = self.output_projection(s) * self.b_to_a(b)

        return a


class DiffusionTransformer(Module):
    """Stack of DiffusionTransformerLayers, each inside an activation checkpoint wrapper, which is part of the
    parameter names of the released weights. No command takes a gradient through the stack."""

    def __init__(
        self,
        depth,
        heads,
        dim,
        dim_single_cond,
        dim_pairwise,
        packed_projection=False,
    ):
        super().__init__()
        self.layers = ModuleList(
            checkpoint_wrapper(
                DiffusionTransformerLayer(
                    heads,
                    dim,
                    dim_single_cond,
                    dim_pairwise,
                    packed_projection=packed_projection,
                )
            )
            for _ in range(depth)
        )

    def forward(
        self, a, s, z, mask, rope, multiplicity, model_cache, to_keys=None, windows=1
    ):
        for i, layer in enumerate(self.layers):
            layer_cache = None
            if model_cache is not None:
                prefix_cache = "layer_" + str(i)
                if prefix_cache not in model_cache:
                    model_cache[prefix_cache] = {}
                layer_cache = model_cache[prefix_cache]
            a = layer(
                a,
                s,
                z,
                mask=mask,
                to_keys=to_keys,
                multiplicity=multiplicity,
                layer_cache=layer_cache,
                rope=rope,
                windows=windows,
            )
        return a


class DiffusionTransformerLayer(Module):
    """Pair-biased attention and a conditioned transition, both residual."""

    def __init__(self, heads, dim, dim_single_cond, dim_pairwise, *, packed_projection):
        super().__init__()

        self.adaln = AdaLN(dim, dim_single_cond, packed_projection=packed_projection)

        self.pair_bias_attn = AttentionPairBias(
            c_s=dim,
            c_z=dim_pairwise,
            num_heads=heads,
            packed_projection=packed_projection,
        )

        # The same Linear is registered twice; the weight files carry both
        # `output_projection_linear.*` and `output_projection.0.*`.
        self.output_projection_linear = Linear(dim_single_cond, dim)
        nn.init.zeros_(self.output_projection_linear.weight)
        nn.init.constant_(self.output_projection_linear.bias, -2.0)

        self.output_projection = nn.Sequential(
            self.output_projection_linear, nn.Sigmoid()
        )
        self.transition = ConditionedTransitionBlock(
            dim_single=dim,
            dim_single_cond=dim_single_cond,
            packed_projection=packed_projection,
        )

    def forward(
        self, a, s, z, mask, rope, to_keys, multiplicity, layer_cache, windows=1
    ):
        b = self.adaln(a, s)
        b = self.pair_bias_attn(
            s=b,
            z=z,
            mask=mask,
            multiplicity=multiplicity,
            to_keys=to_keys,
            model_cache=layer_cache,
            rope=rope,
            windows=windows,
        )
        b = self.output_projection(s) * b

        a = a + b
        a = a + self.transition(a, s)
        return a


class AtomTransformer(Module):
    """DiffusionTransformer over windows of atoms: W queries attend to H keys."""

    def __init__(
        self,
        attn_window_queries,
        attn_window_keys,
        depth,
        heads,
        dim,
        dim_single_cond,
        dim_pairwise,
    ):
        super().__init__()
        self.attn_window_queries = attn_window_queries
        self.attn_window_keys = attn_window_keys
        self.diffusion_transformer = DiffusionTransformer(
            depth=depth,
            heads=heads,
            dim=dim,
            dim_single_cond=dim_single_cond,
            dim_pairwise=dim_pairwise,
        )

    def forward(self, q, c, p, to_keys, mask, rope, multiplicity, model_cache):
        W = self.attn_window_queries
        H = self.attn_window_keys

        B, N, D = q.shape
        NW = N // W

        # Each example has NW subsets of W query atoms. q, c and mask get one row
        # per (example, diffusion sample, subset) and p one row per (example,
        # subset): the attention layers repeat the projected bias of p per
        # diffusion sample in blocks of NW rows.
        q = q.reshape((B * NW, W, -1))
        c = c.reshape((B * NW, W, -1))
        mask = mask.reshape(B * NW, W)
        p = p.reshape((p.shape[0] * NW, W, H, -1))

        to_keys_new = lambda x: to_keys(x.reshape(B, NW * W, -1)).reshape(
            B * NW, H, -1
        )
        rope_cos, rope_sin = rope
        q_cos = rope_cos.reshape(B * NW, W, -1)
        q_sin = rope_sin.reshape(B * NW, W, -1)
        k_cos = to_keys(rope_cos).reshape(B * NW, H, -1)
        k_sin = to_keys(rope_sin).reshape(B * NW, H, -1)

        q = self.diffusion_transformer(
            a=q,
            s=c,
            z=p,
            mask=mask.float(),
            multiplicity=multiplicity,
            to_keys=to_keys_new,
            model_cache=model_cache,
            rope=(q_cos, q_sin, k_cos, k_sin),
            windows=NW,
        )

        return q.reshape((B, NW * W, D))
