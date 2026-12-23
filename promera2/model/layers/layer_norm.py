"""Numerically stable LayerNorm on the cuEquivariance Triton kernel."""

import torch
from torch import nn


class FusedLayerNorm(nn.LayerNorm):
    """Drop-in LayerNorm with fp32 statistics."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if (
            not inputs.is_cuda
            or not inputs.is_contiguous()
            or len(self.normalized_shape) != 1
            or inputs.ndim not in (2, 3, 4)
        ):
            return super().forward(inputs)

        # Imported lazily: the CUDA extension is not needed on CPU.
        from cuequivariance_ops_torch.fused_layer_norm_torch import (
            layer_norm_transpose,
        )

        layout = {2: "nd->nd", 3: "bnd->bnd", 4: "bijd->bijd"}[inputs.ndim]
        weight = self.weight.float()
        bias = self.bias.float()
        # The Triton kernel explicitly promotes its reduction, variance, affine
        # math, saved mean, and saved reciprocal standard deviation to fp32. Keep
        # the activation dtype here so bf16 input produces bf16 output without
        # materializing a full bf16 -> fp32 -> bf16 round trip around every norm.
        with torch.autocast(device_type="cuda", enabled=False):
            return layer_norm_transpose(
                inputs,
                weight,
                bias,
                eps=self.eps,
                elementwise_affine=True,
                layout=layout,
            )
