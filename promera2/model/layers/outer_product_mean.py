# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
import torch
from torch import Tensor, nn

from .layer_norm import FusedLayerNorm


class OuterProductMean(nn.Module):
    def __init__(self, c_in: int, c_hidden: int, c_out: int) -> None:
        super().__init__()
        self.c_hidden = c_hidden
        self.norm = FusedLayerNorm(c_in)
        self.proj_a = nn.Linear(c_in, c_hidden, bias=False)
        self.proj_b = nn.Linear(c_in, c_hidden, bias=False)
        self.proj_o = nn.Linear(c_hidden * c_hidden, c_out)

    def forward(self, m: Tensor, mask: Tensor, chunk_size: int | None) -> Tensor:
        """Map ``m`` (B, S, N, c_in) with ``mask`` (B, S, N) to (B, N, N, c_out).

        ``chunk_size`` bounds the hidden channels of the outer product
        computed at a time; None computes them all at once.
        """
        mask = mask.unsqueeze(-1).to(m)

        m = self.norm(m)
        a = self.proj_a(m)
        b = self.proj_b(m)
        a = a * mask
        b = b * mask

        # Count the valid rows per token pair with an FP32 GEMM instead of
        # materializing the broadcast [B, S, N, N] mask product.
        flat_mask = mask.squeeze(-1).float()
        num_mask = (
            torch.bmm(flat_mask.transpose(1, 2), flat_mask)
            .clamp(min=1)
            .unsqueeze(-1)
        )

        if chunk_size is not None:
            for i in range(0, self.c_hidden, chunk_size):
                a_chunk = a[:, :, :, i : i + chunk_size]
                sliced_weight_proj_o = self.proj_o.weight[
                    :, i * self.c_hidden : (i + chunk_size) * self.c_hidden
                ]

                z = torch.einsum("bsic,bsjd->bijcd", a_chunk, b)
                z = z.reshape(*z.shape[:3], -1)
                z = z / num_mask

                if i == 0:
                    z_out = z.to(m) @ sliced_weight_proj_o.T
                else:
                    z_out = z_out + z.to(m) @ sliced_weight_proj_o.T

            return z_out + self.proj_o.bias

        # The FP32 outer-product reduction as one batched GEMM.
        batch, sequences, tokens, channels = a.shape
        a_mat = (
            a.float()
            .permute(0, 2, 3, 1)
            .reshape(batch, tokens * channels, sequences)
        )
        b_mat = b.float().reshape(
            batch, sequences, tokens * self.c_hidden
        )
        z = torch.bmm(a_mat, b_mat)
        z = z.reshape(
            batch,
            tokens,
            channels,
            tokens,
            self.c_hidden,
        ).permute(0, 1, 3, 2, 4)
        z = z.reshape(*z.shape[:3], -1)
        return self.proj_o((z / num_mask).to(m))
