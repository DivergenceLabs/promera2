"""FP32 RoPE without full-size rotated-half or product intermediates."""

import torch

import triton
import triton.language as tl


@triton.jit
def _rotate(X, C, S, Y, TOTAL: tl.constexpr, N: tl.constexpr,
            H: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr,
            X0: tl.constexpr, X1: tl.constexpr, X2: tl.constexpr, X3: tl.constexpr,
            C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr,
            S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
            BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < TOTAL
    d = i % D
    h = (i // D) % H
    n = (i // (D * H)) % N
    b = i // (D * H * N)
    active = d < 2 * HALF
    paired_d = tl.where(d < HALF, d + HALF, d - HALF)
    x = tl.load(X + b * X0 + n * X1 + h * X2 + d * X3,
                mask=valid, other=0)
    other = tl.load(X + b * X0 + n * X1 + h * X2 + paired_d * X3,
                    mask=valid & active, other=0)
    c = tl.load(C + b * C0 + n * C1 + (d % HALF) * C2,
                mask=valid & active, other=1)
    s = tl.load(S + b * S0 + n * S1 + (d % HALF) * S2,
                mask=valid & active, other=0)
    negative = d >= HALF if BACKWARD else d < HALF
    other = tl.where(negative, -other, other)
    # Match eager FP32's two rounded products followed by an addition.
    result = x * c + other * s
    tl.store(Y + i, tl.where(active, result, x), mask=valid)


def _launch(x, cos, sin, backward=False):
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        _rotate[(triton.cdiv(x.numel(), 256),)](
            x, cos, sin, out, x.numel(), x.shape[1], x.shape[2],
            x.shape[3], cos.shape[-1], *x.stride(), *cos.stride(),
            *sin.stride(), backward, 256, enable_fp_fusion=False,
        )
    return out


class _RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _launch(x, cos, sin)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        return _launch(grad, cos, sin, backward=True), None, None


def fused_fp32_rope(x, cos, sin):
    return _RoPE.apply(x, cos, sin)
