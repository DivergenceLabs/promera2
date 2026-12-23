# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
from typing import Optional

import torch
from torch import Tensor, nn

from .fused_silu import fused_silu_mul
from .layer_norm import FusedLayerNorm


class Transition(nn.Module):
    """LayerNorm followed by a SwiGLU MLP.

    ``packed_projection`` stores the two SwiGLU branches in one weight
    (``fc12``) instead of two (``fc1`` and ``fc2``).
    """

    def __init__(self, dim: int, hidden: int, packed_projection: bool = False, fused_layer_norm: bool = False) -> None:
        super().__init__()

        norm_cls = FusedLayerNorm if fused_layer_norm else nn.LayerNorm
        self.norm = norm_cls(dim, eps=1e-5)
        self.packed_projection = packed_projection
        if packed_projection:
            self.fc12 = nn.Linear(dim, 2 * hidden, bias=False)
        else:
            self.fc1 = nn.Linear(dim, hidden, bias=False)
            self.fc2 = nn.Linear(dim, hidden, bias=False)
        self.fc3 = nn.Linear(hidden, dim, bias=False)
        self.hidden = hidden

    def _output_projection(
        self, hidden: Tensor, residual: Optional[Tensor]
    ) -> Tensor:
        if residual is None:
            return self.fc3(hidden)
        shape = residual.shape
        output = torch.addmm(
            residual.reshape(-1, shape[-1]),
            hidden.reshape(-1, hidden.shape[-1]),
            self.fc3.weight.transpose(0, 1),
        )
        return output.reshape(shape)

    def forward(
        self,
        x: Tensor,
        chunk_size: int = None,
        residual: Optional[Tensor] = None,
    ) -> Tensor:
        """Transform ``x`` (..., D).

        ``residual`` is added inside the output projection. ``chunk_size``
        bounds the hidden width computed at a time; that path exists for
        unpacked weights only and takes no residual.
        """
        x = self.norm(x)
        if self.packed_projection:
            activation, multiplier = self.fc12(x).chunk(2, dim=-1)
            hidden = fused_silu_mul(activation, multiplier)
            return self._output_projection(hidden, residual)
        if chunk_size is None:
            hidden = fused_silu_mul(self.fc1(x), self.fc2(x))
            return self._output_projection(hidden, residual)
        for i in range(0, self.hidden, chunk_size):
            fc1_slice = self.fc1.weight[i : i + chunk_size, :]
            fc2_slice = self.fc2.weight[i : i + chunk_size, :]
            fc3_slice = self.fc3.weight[:, i : i + chunk_size]
            x_chunk = torch.nn.functional.silu(x @ fc1_slice.T) * (
                x @ fc2_slice.T
            )
            if i == 0:
                x_out = x_chunk @ fc3_slice.T
            else:
                x_out = x_out + x_chunk @ fc3_slice.T
        return x_out
