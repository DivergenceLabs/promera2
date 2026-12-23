"""Fused output epilogue of pair-weighted averaging in the MSA stack."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gated_linear_forward_kernel(
    values_ptr,
    gates_ptr,
    weight_ptr,
    output_ptr,
    rows,
    input_channels: tl.constexpr,
    output_channels: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_k = tl.arange(0, BLOCK_K)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, input_channels, BLOCK_K):
        k_offsets = k + offsets_k
        valid_values = (offsets_m[:, None] < rows) & (
            k_offsets[None, :] < input_channels
        )
        values = tl.load(
            values_ptr + offsets_m[:, None] * input_channels + k_offsets[None, :],
            mask=valid_values,
            other=0.0,
        )
        gates = tl.load(
            gates_ptr + offsets_m[:, None] * input_channels + k_offsets[None, :],
            mask=valid_values,
            other=0.0,
        ).to(tl.float32)
        gates = tl.sigmoid(gates).to(values_ptr.type.element_ty)
        hidden = values * gates
        weights = tl.load(
            weight_ptr
            + offsets_n[None, :] * input_channels
            + k_offsets[:, None],
            mask=(offsets_n[None, :] < output_channels)
            & (k_offsets[:, None] < input_channels),
            other=0.0,
        )
        accumulator = tl.dot(hidden, weights, accumulator)

    output_offsets = offsets_m[:, None] * output_channels + offsets_n[None, :]
    tl.store(
        output_ptr + output_offsets,
        accumulator,
        mask=(offsets_m[:, None] < rows)
        & (offsets_n[None, :] < output_channels),
    )


class _FusedGatedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, gates, weight):
        values = values.contiguous()
        gates = gates.contiguous()
        weight = weight.contiguous()
        shape = values.shape
        rows = values.numel() // shape[-1]
        output = torch.empty(
            (*shape[:-1], weight.shape[0]),
            dtype=values.dtype,
            device=values.device,
        )
        _gated_linear_forward_kernel[
            (triton.cdiv(rows, 64), triton.cdiv(weight.shape[0], 64))
        ](
            values,
            gates,
            weight,
            output,
            rows,
            input_channels=shape[-1],
            output_channels=weight.shape[0],
            BLOCK_M=64,
            BLOCK_N=64,
            BLOCK_K=32,
            num_stages=4,
            num_warps=4,
        )
        ctx.save_for_backward(values, gates, weight)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        values, gates, weight = ctx.saved_tensors
        input_shape = values.shape
        values_2d = values.view(-1, input_shape[-1])
        gates_2d = gates.view_as(values_2d)
        grad_output_2d = grad_output.contiguous().view(-1, weight.shape[0])
        sigmoid = torch.sigmoid(gates_2d)
        hidden = values_2d * sigmoid
        grad_values = torch.empty_like(values_2d)
        grad_gates = torch.empty_like(gates_2d)
        _gated_linear_input_backward_kernel[
            (
                triton.cdiv(values_2d.shape[0], 64),
                triton.cdiv(values_2d.shape[1], 64),
            )
        ](
            grad_output_2d,
            values_2d,
            gates_2d,
            weight,
            grad_values,
            grad_gates,
            values_2d.shape[0],
            input_channels=values_2d.shape[1],
            output_channels=weight.shape[0],
            BLOCK_M=64,
            BLOCK_K=64,
            BLOCK_N=32,
            num_stages=4,
            num_warps=4,
        )
        grad_weight = grad_output_2d.transpose(0, 1) @ hidden
        return (
            grad_values.view(input_shape),
            grad_gates.view(input_shape),
            grad_weight,
        )


@triton.jit
def _gated_linear_input_backward_kernel(
    grad_output_ptr,
    values_ptr,
    gates_ptr,
    weight_ptr,
    grad_values_ptr,
    grad_gates_ptr,
    rows,
    input_channels: tl.constexpr,
    output_channels: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offsets_n = tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

    for n in range(0, output_channels, BLOCK_N):
        n_offsets = n + offsets_n
        grad_output = tl.load(
            grad_output_ptr
            + offsets_m[:, None] * output_channels
            + n_offsets[None, :],
            mask=(offsets_m[:, None] < rows)
            & (n_offsets[None, :] < output_channels),
            other=0.0,
        )
        weights = tl.load(
            weight_ptr
            + n_offsets[:, None] * input_channels
            + offsets_k[None, :],
            mask=(n_offsets[:, None] < output_channels)
            & (offsets_k[None, :] < input_channels),
            other=0.0,
        )
        accumulator = tl.dot(grad_output, weights, accumulator)

    offsets = offsets_m[:, None] * input_channels + offsets_k[None, :]
    valid = (offsets_m[:, None] < rows) & (
        offsets_k[None, :] < input_channels
    )
    values = tl.load(values_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
    gates = tl.load(gates_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
    sigmoid = tl.sigmoid(gates)
    tl.store(grad_values_ptr + offsets, accumulator * sigmoid, mask=valid)
    tl.store(
        grad_gates_ptr + offsets,
        accumulator * values * sigmoid * (1.0 - sigmoid),
        mask=valid,
    )


def fused_gated_linear(
    values: torch.Tensor,
    gates: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor | None:
    """Return ``linear(values * sigmoid(gates))`` without that intermediate."""
    if (
        not values.is_cuda
        or values.dtype is not torch.bfloat16
        or gates.dtype is not torch.bfloat16
        or values.shape != gates.shape
        or values.shape[-1] != 256
        or weight.shape != (64, 256)
    ):
        return None
    # The cast is outside the custom Function, so its backward casts the BF16
    # weight gradient back to the FP32 parameter.
    return _FusedGatedLinear.apply(values, gates, weight.to(values.dtype))
