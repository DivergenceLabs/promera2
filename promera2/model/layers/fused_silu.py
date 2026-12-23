"""Fused SiLU-multiply activation used by transition blocks."""

import torch
import triton
import triton.language as tl


@triton.jit
def _silu_mul_forward_kernel(
    a_ptr, b_ptr, out_ptr, n_elements, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + offsets, mask=mask).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-a))
    tl.store(out_ptr + offsets, (a * sigmoid) * b, mask=mask)


@triton.jit
def _silu_mul_backward_kernel(
    grad_ptr,
    a_ptr,
    b_ptr,
    grad_a_ptr,
    grad_b_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    grad = tl.load(grad_ptr + offsets, mask=mask).to(tl.float32)
    a = tl.load(a_ptr + offsets, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + offsets, mask=mask).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-a))
    silu = a * sigmoid
    silu_grad = sigmoid + silu * (1.0 - sigmoid)
    tl.store(grad_a_ptr + offsets, grad * b * silu_grad, mask=mask)
    tl.store(grad_b_ptr + offsets, grad * silu, mask=mask)


class _FusedSiluMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, activation, multiplier):
        output = torch.empty_like(activation)
        n_elements = activation.numel()
        _silu_mul_forward_kernel[(triton.cdiv(n_elements, 256),)](
            activation,
            multiplier,
            output,
            n_elements,
            BLOCK=256,
            num_warps=4,
        )
        ctx.save_for_backward(activation, multiplier)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        grad_output = grad_output.contiguous()
        activation, multiplier = ctx.saved_tensors
        grad_activation = torch.empty_like(activation)
        grad_multiplier = torch.empty_like(multiplier)
        n_elements = activation.numel()
        _silu_mul_backward_kernel[(triton.cdiv(n_elements, 256),)](
            grad_output,
            activation,
            multiplier,
            grad_activation,
            grad_multiplier,
            n_elements,
            BLOCK=256,
            num_warps=4,
        )
        return grad_activation, grad_multiplier


def fused_silu_mul(activation: torch.Tensor, multiplier: torch.Tensor) -> torch.Tensor:
    """Return ``silu(activation) * multiplier`` with a fused CUDA fast path."""
    if (
        activation.is_cuda
        and activation.dtype is torch.bfloat16
        and activation.shape == multiplier.shape
        and activation.dtype == multiplier.dtype
        and activation.is_contiguous()
        and multiplier.is_contiguous()
    ):
        return _FusedSiluMul.apply(activation, multiplier)
    return torch.nn.functional.silu(activation) * multiplier
