"""Fused dropout-scaled residual updates for pair and MSA tensors."""

import torch
import triton
import triton.language as tl


@triton.jit
def _residual_forward_kernel(
    residual_ptr,
    update_ptr,
    scale_ptr,
    output_ptr,
    rows,
    dim1,
    dim2,
    update_stride0,
    update_stride1,
    update_stride2,
    update_stride3,
    channels: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = (row < rows) & (columns < channels)
    dim2_index = row % dim2
    dim1_index = (row // dim2) % dim1
    batch_index = row // (dim1 * dim2)
    offset = row * channels + columns
    update_offset = (
        batch_index * update_stride0
        + dim1_index * update_stride1
        + dim2_index * update_stride2
        + columns * update_stride3
    )
    residual = tl.load(residual_ptr + offset, mask=valid).to(tl.float32)
    update = tl.load(update_ptr + update_offset, mask=valid).to(tl.float32)
    # The scale is (B, dim1, 1, 1): one value per row of dim2 elements.
    scale = tl.load(scale_ptr + row // dim2)
    tl.store(output_ptr + offset, residual + scale * update, mask=valid)


@triton.jit
def _residual_backward_kernel(
    grad_output_ptr,
    scale_ptr,
    grad_update_ptr,
    rows,
    dim2,
    channels: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = (row < rows) & (columns < channels)
    offset = row * channels + columns
    grad_output = tl.load(grad_output_ptr + offset, mask=valid).to(tl.float32)
    scale = tl.load(scale_ptr + row // dim2)
    tl.store(grad_update_ptr + offset, grad_output * scale, mask=valid)


class _FusedDropoutResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, update, scale):
        # Accumulate in fp32 inside the Triton kernel, even when the residual
        # stream is stored in bf16. This avoids the full-size fp32 multiply
        # temporary while retaining a numerically stable residual addition.
        output = torch.empty_like(residual)
        rows = residual.numel() // residual.shape[-1]
        channels = residual.shape[-1]
        block = triton.next_power_of_2(channels)
        _residual_forward_kernel[(rows,)](
            residual,
            update,
            scale,
            output,
            rows,
            residual.shape[1],
            residual.shape[2],
            update.stride(0),
            update.stride(1),
            update.stride(2),
            update.stride(3),
            channels=channels,
            BLOCK=block,
            num_warps=1,
        )
        ctx.save_for_backward(scale)
        ctx.residual_dtype = residual.dtype
        ctx.update_shape = update.shape
        ctx.update_dtype = update.dtype
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (scale,) = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_update = torch.empty(
            ctx.update_shape,
            dtype=ctx.update_dtype,
            device=grad_output.device,
        )
        rows = grad_output.numel() // grad_output.shape[-1]
        channels = grad_output.shape[-1]
        block = triton.next_power_of_2(channels)
        _residual_backward_kernel[(rows,)](
            grad_output,
            scale,
            grad_update,
            rows,
            grad_output.shape[2],
            channels=channels,
            BLOCK=block,
            num_warps=1,
        )
        grad_residual = (
            grad_output
            if grad_output.dtype == ctx.residual_dtype
            else grad_output.to(ctx.residual_dtype)
        )
        return grad_residual, grad_update, None


def fused_dropout_residual(
    residual: torch.Tensor,
    update: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Return ``residual + scale * update`` without an FP32 temporary.

    ``scale`` is the row scale (B, N, 1, 1) of a (B, N, M, D) residual.
    """
    if (
        residual.is_cuda
        and residual.dtype in (torch.float32, torch.bfloat16)
        and update.dtype is torch.bfloat16
        and scale.dtype is torch.float32
        and residual.shape == update.shape
        and residual.ndim == 4
        and residual.is_contiguous()
        and scale.is_contiguous()
        and scale.shape == (residual.shape[0], residual.shape[1], 1, 1)
    ):
        return _FusedDropoutResidual.apply(residual, update, scale)
    return residual + scale * update
