# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
import cuequivariance_torch as cueq
from torch import Tensor, nn

from .fused_triangle import fused_triangle_multiplication_residual


class _TriangleMultiplication(nn.Module):
    """Triangle multiplicative update on the cuEquivariance kernel."""

    direction: str

    def __init__(self, dim: int) -> None:
        super().__init__()

        self.norm_in = nn.LayerNorm(dim, eps=1e-5)
        self.p_in = nn.Linear(dim, 2 * dim, bias=False)
        self.g_in = nn.Linear(dim, 2 * dim, bias=False)

        self.norm_out = nn.LayerNorm(dim)
        self.p_out = nn.Linear(dim, dim, bias=False)
        self.g_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """Return the update for pairs ``x`` (B, N, N, D) under ``mask`` (B, N, N)."""
        return cueq.triangle_multiplicative_update(
            x,
            direction=self.direction,
            mask=mask,
            norm_in_weight=self.norm_in.weight,
            norm_in_bias=self.norm_in.bias,
            g_in_weight=self.g_in.weight,
            p_in_weight=self.p_in.weight,
            norm_out_weight=self.norm_out.weight,
            norm_out_bias=self.norm_out.bias,
            p_out_weight=self.p_out.weight,
            g_out_weight=self.g_out.weight,
            eps=1e-5,
        )

    def forward_with_residual(
        self,
        x: Tensor,
        mask: Tensor,
        residual: Tensor,
        dropout: Tensor,
    ) -> Tensor | None:
        """Fuse the final gated projection with dropout and residual add."""
        return fused_triangle_multiplication_residual(
            x,
            residual,
            dropout,
            mask,
            outgoing=self.direction == "outgoing",
            norm_in_weight=self.norm_in.weight,
            norm_in_bias=self.norm_in.bias,
            p_in_weight=self.p_in.weight,
            g_in_weight=self.g_in.weight,
            norm_out_weight=self.norm_out.weight,
            norm_out_bias=self.norm_out.bias,
            p_out_weight=self.p_out.weight,
            g_out_weight=self.g_out.weight,
        )


class TriangleMultiplicationOutgoing(_TriangleMultiplication):
    direction = "outgoing"


class TriangleMultiplicationIncoming(_TriangleMultiplication):
    direction = "incoming"
