# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
import torch
from torch import Tensor, nn

from .fused_msa import fused_gated_linear
from .layer_norm import FusedLayerNorm


class PairWeightedAveraging(nn.Module):
    def __init__(
        self,
        c_m: int,
        c_z: int,
        c_h: int,
        num_heads: int,
        inf: float = 1e6,
    ) -> None:
        super().__init__()
        self.c_h = c_h
        self.num_heads = num_heads
        self.inf = inf

        self.norm_m = FusedLayerNorm(c_m)
        self.norm_z = FusedLayerNorm(c_z)

        self.proj_m = nn.Linear(c_m, c_h * num_heads, bias=False)
        self.proj_g = nn.Linear(c_m, c_h * num_heads, bias=False)
        self.proj_z = nn.Linear(c_z, num_heads, bias=False)
        self.proj_o = nn.Linear(c_h * num_heads, c_m, bias=False)

    def forward(self, m: Tensor, z: Tensor, mask: Tensor, chunk_heads: bool) -> Tensor:
        """Update ``m`` (B, S, N, c_m) from ``z`` (B, N, N, c_z) with pair ``mask`` (B, N, N).

        ``chunk_heads`` computes the heads one at a time.
        """
        m = self.norm_m(m)
        z = self.norm_z(z)

        if chunk_heads:
            for head_idx in range(self.num_heads):
                sliced_weight_proj_m = self.proj_m.weight[
                    head_idx * self.c_h : (head_idx + 1) * self.c_h, :
                ]
                sliced_weight_proj_g = self.proj_g.weight[
                    head_idx * self.c_h : (head_idx + 1) * self.c_h, :
                ]
                sliced_weight_proj_z = self.proj_z.weight[head_idx : (head_idx + 1), :]
                sliced_weight_proj_o = self.proj_o.weight[
                    :, head_idx * self.c_h : (head_idx + 1) * self.c_h
                ]

                v: Tensor = m @ sliced_weight_proj_m.T
                v = v.reshape(*v.shape[:3], 1, self.c_h)
                v = v.permute(0, 3, 1, 2, 4)

                b: Tensor = z @ sliced_weight_proj_z.T
                b = b.permute(0, 3, 1, 2)
                b = b + (1 - mask[:, None]) * -self.inf
                w = torch.softmax(b, dim=-1)

                g: Tensor = m @ sliced_weight_proj_g.T
                g = g.sigmoid()

                o = torch.einsum("bhij,bhsjd->bhsid", w, v)
                o = o.permute(0, 2, 3, 1, 4)
                o = o.reshape(*o.shape[:3], 1 * self.c_h)
                o_chunks = g * o
                if head_idx == 0:
                    o_out = o_chunks @ sliced_weight_proj_o.T
                else:
                    o_out += o_chunks @ sliced_weight_proj_o.T
            return o_out

        v: Tensor = self.proj_m(m)
        v = v.reshape(*v.shape[:3], self.num_heads, self.c_h)
        v = v.permute(0, 3, 1, 2, 4)

        b: Tensor = self.proj_z(z)
        b = b.permute(0, 3, 1, 2)
        b = b + (1 - mask[:, None]) * -self.inf
        w = torch.softmax(b, dim=-1)

        g: Tensor = self.proj_g(m)

        o = torch.einsum("bhij,bhsjd->bhsid", w, v)
        o = o.permute(0, 2, 3, 1, 4)
        o = o.reshape(*o.shape[:3], self.num_heads * self.c_h)
        fused = fused_gated_linear(o, g, self.proj_o.weight)
        return fused if fused is not None else self.proj_o(g.sigmoid() * o)
