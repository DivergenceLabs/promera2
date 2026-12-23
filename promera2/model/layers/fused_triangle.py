"""Fused triangle-multiplication output epilogue.

The cuEquivariance triangle kernel materializes its complete update before
Pairformer applies the row dropout scale and adds the residual. This module
keeps the same cuEquivariance stages, but replaces the final gated projection
with a Triton kernel that applies the gate, dropout scale, and residual
addition before the result is written to memory.
"""
# The fused output step is modeled on esm/models/esmfold2/kernels/trimul_with_residual.py of ESM
# (https://github.com/Biohub/esm), MIT License; see NOTICE.

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gated_projection_residual_forward_kernel(
    gate_input_ptr,
    value_input_ptr,
    gate_weight_ptr,
    value_weight_ptr,
    residual_ptr,
    dropout_ptr,
    output_ptr,
    rows,
    channels,
    inner,
    pair_columns: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offsets_m = pid_m * block_m + tl.arange(0, block_m)
    offsets_n = pid_n * block_n + tl.arange(0, block_n)
    offsets_k = tl.arange(0, block_k)

    gate_inputs = gate_input_ptr + offsets_m[:, None] * inner + offsets_k[None, :]
    value_inputs = (
        value_input_ptr + offsets_m[:, None] * inner + offsets_k[None, :]
    )
    weight_offsets = offsets_n[None, :] * inner + offsets_k[:, None]

    gate_accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)
    value_accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)
    valid_m = offsets_m < rows

    gate_weight_base = gate_weight_ptr
    value_weight_base = value_weight_ptr
    for _ in range(0, tl.cdiv(inner, block_k)):
        valid_k = offsets_k < inner
        gate_tile = tl.load(
            gate_inputs,
            mask=valid_m[:, None] & valid_k[None, :],
            other=0.0,
        )
        value_tile = tl.load(
            value_inputs,
            mask=valid_m[:, None] & valid_k[None, :],
            other=0.0,
        )
        weight_mask = valid_k[:, None] & (offsets_n[None, :] < channels)
        gate_weight = tl.load(
            gate_weight_base + weight_offsets, mask=weight_mask, other=0.0
        )
        value_weight = tl.load(
            value_weight_base + weight_offsets, mask=weight_mask, other=0.0
        )
        gate_accumulator = tl.dot(gate_tile, gate_weight, gate_accumulator)
        value_accumulator = tl.dot(value_tile, value_weight, value_accumulator)
        gate_inputs += block_k
        value_inputs += block_k
        gate_weight_base += block_k
        value_weight_base += block_k

    update = tl.sigmoid(gate_accumulator) * value_accumulator
    valid = valid_m[:, None] & (offsets_n[None, :] < channels)
    # The row dropout scale is [B, pair_rows, 1, 1]. Flattening
    # [B, pair_rows, pair_columns, C] means m // pair_columns identifies
    # the one scale shared by every column and channel in that row.
    dropout_row = offsets_m // pair_columns
    scale = tl.load(dropout_ptr + dropout_row, mask=valid_m, other=0.0)
    update *= scale[:, None]

    output_offsets = offsets_m[:, None] * channels + offsets_n[None, :]
    residual = tl.load(
        residual_ptr + output_offsets, mask=valid, other=0.0
    ).to(tl.float32)
    tl.store(output_ptr + output_offsets, residual + update, mask=valid)


@triton.jit
def _gated_projection_residual_backward_kernel(
    grad_output_ptr,
    gate_input_ptr,
    value_input_ptr,
    gate_weight_ptr,
    value_weight_ptr,
    dropout_ptr,
    grad_gate_logits_ptr,
    grad_value_ptr,
    rows,
    channels,
    inner,
    pair_columns: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offsets_m = pid_m * block_m + tl.arange(0, block_m)
    offsets_n = pid_n * block_n + tl.arange(0, block_n)
    offsets_k = tl.arange(0, block_k)

    gate_inputs = gate_input_ptr + offsets_m[:, None] * inner + offsets_k[None, :]
    value_inputs = (
        value_input_ptr + offsets_m[:, None] * inner + offsets_k[None, :]
    )
    weight_offsets = offsets_n[None, :] * inner + offsets_k[:, None]
    gate_accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)
    value_accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)
    valid_m = offsets_m < rows

    gate_weight_base = gate_weight_ptr
    value_weight_base = value_weight_ptr
    for _ in range(0, tl.cdiv(inner, block_k)):
        valid_k = offsets_k < inner
        gate_tile = tl.load(
            gate_inputs,
            mask=valid_m[:, None] & valid_k[None, :],
            other=0.0,
        )
        value_tile = tl.load(
            value_inputs,
            mask=valid_m[:, None] & valid_k[None, :],
            other=0.0,
        )
        weight_mask = valid_k[:, None] & (offsets_n[None, :] < channels)
        gate_weight = tl.load(
            gate_weight_base + weight_offsets, mask=weight_mask, other=0.0
        )
        value_weight = tl.load(
            value_weight_base + weight_offsets, mask=weight_mask, other=0.0
        )
        gate_accumulator = tl.dot(gate_tile, gate_weight, gate_accumulator)
        value_accumulator = tl.dot(value_tile, value_weight, value_accumulator)
        gate_inputs += block_k
        value_inputs += block_k
        gate_weight_base += block_k
        value_weight_base += block_k

    valid = valid_m[:, None] & (offsets_n[None, :] < channels)
    output_offsets = offsets_m[:, None] * channels + offsets_n[None, :]
    grad = tl.load(grad_output_ptr + output_offsets, mask=valid, other=0.0).to(
        tl.float32
    )
    dropout_row = offsets_m // pair_columns
    scale = tl.load(dropout_ptr + dropout_row, mask=valid_m, other=0.0)
    grad *= scale[:, None]

    gate = tl.sigmoid(gate_accumulator)
    grad_value = grad * gate
    grad_gate_logits = grad * value_accumulator * gate * (1.0 - gate)
    tl.store(grad_value_ptr + output_offsets, grad_value, mask=valid)
    tl.store(grad_gate_logits_ptr + output_offsets, grad_gate_logits, mask=valid)


def _launch_forward(
    gate_input: torch.Tensor,
    value_input: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    residual: torch.Tensor,
    dropout: torch.Tensor,
    pair_columns: int,
) -> torch.Tensor:
    rows, inner = gate_input.shape
    channels = gate_weight.shape[0]
    output = torch.empty_like(residual).reshape(rows, channels)
    grid = (triton.cdiv(rows, 64), triton.cdiv(channels, 64))
    _gated_projection_residual_forward_kernel[grid](
        gate_input,
        value_input,
        gate_weight,
        value_weight,
        residual,
        dropout,
        output,
        rows,
        channels,
        inner,
        pair_columns=pair_columns,
        block_m=64,
        block_n=64,
        block_k=32,
        num_stages=4,
        num_warps=4,
    )
    return output


def _launch_backward(
    grad_output: torch.Tensor,
    gate_input: torch.Tensor,
    value_input: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    dropout: torch.Tensor,
    pair_columns: int,
):
    rows, inner = gate_input.shape
    channels = gate_weight.shape[0]
    grad_output = grad_output.contiguous().reshape(rows, channels)
    grad_gate_logits = torch.empty_like(grad_output)
    grad_value = torch.empty_like(grad_output)
    grid = (triton.cdiv(rows, 64), triton.cdiv(channels, 32))
    _gated_projection_residual_backward_kernel[grid](
        grad_output,
        gate_input,
        value_input,
        gate_weight,
        value_weight,
        dropout,
        grad_gate_logits,
        grad_value,
        rows,
        channels,
        inner,
        pair_columns=pair_columns,
        block_m=64,
        block_n=32,
        block_k=32,
        num_stages=4,
        num_warps=4,
    )

    # These large reductions are tensor-core GEMMs; the custom kernel fuses
    # only the bandwidth-bound nonlinear/residual portion around them.
    grad_gate_input = grad_gate_logits @ gate_weight
    grad_value_input = grad_value @ value_weight
    grad_gate_weight = grad_gate_logits.transpose(0, 1) @ gate_input
    grad_value_weight = grad_value.transpose(0, 1) @ value_input
    return (
        grad_gate_input,
        grad_value_input,
        grad_gate_weight,
        grad_value_weight,
        grad_output,
    )


class _GatedProjectionResidual(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.bfloat16)
    def forward(
        ctx,
        gate_input,
        value_input,
        gate_weight,
        value_weight,
        residual,
        dropout,
        pair_columns,
    ):
        gate_input = gate_input.contiguous()
        value_input = value_input.contiguous()
        gate_weight = gate_weight.contiguous()
        value_weight = value_weight.contiguous()
        residual = residual.contiguous()
        dropout = dropout.contiguous()
        output = _launch_forward(
            gate_input,
            value_input,
            gate_weight,
            value_weight,
            residual,
            dropout,
            pair_columns,
        )
        ctx.save_for_backward(
            gate_input, value_input, gate_weight, value_weight, dropout
        )
        ctx.pair_columns = pair_columns
        return output

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        gate_input, value_input, gate_weight, value_weight, dropout = (
            ctx.saved_tensors
        )
        gradients = _launch_backward(
            grad_output,
            gate_input,
            value_input,
            gate_weight,
            value_weight,
            dropout,
            ctx.pair_columns,
        )
        return *gradients, None, None


def fused_triangle_multiplication_residual(
    pair: torch.Tensor,
    residual: torch.Tensor,
    dropout: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    outgoing: bool,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    g_in_weight: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    g_out_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor | None:
    """Return the fused update, or ``None`` when its CUDA contract is unmet."""
    if (
        not pair.is_cuda
        or pair.dtype is not torch.bfloat16
        # custom_fwd casts all floating inputs to BF16, so an FP32 residual
        # state takes the separate update and FP32 residual kernel instead of
        # being silently narrowed here.
        or residual.dtype is not pair.dtype
        or pair.ndim != 4
        or pair.shape != residual.shape
        or not pair.is_contiguous()
        or pair.shape[-1] % 32
        or dropout.shape != (pair.shape[0], pair.shape[1], 1, 1)
    ):
        return None

    from cuequivariance_ops_torch.fused_layer_norm_torch import (
        layer_norm_transpose,
    )
    from cuequivariance_ops_torch.gated_gemm_torch import (
        fused_sigmoid_gated_dual_gemm,
    )

    normalized = layer_norm_transpose(
        pair,
        norm_in_weight,
        norm_in_bias,
        eps=eps,
        layout="bijd->bijd",
    )
    projected = fused_sigmoid_gated_dual_gemm(
        normalized,
        g_in_weight,
        p_in_weight,
        mask,
        transpose_out=True,
    )
    left, right = projected.chunk(2, dim=0)
    if outgoing:
        contracted = torch.einsum("dbik,dbjk->dbij", left, right)
    else:
        contracted = torch.einsum("dbki,dbkj->dbij", left, right)
    value_input = layer_norm_transpose(
        contracted,
        norm_out_weight,
        norm_out_bias,
        eps=eps,
        layout="dbij->bijd",
    )

    batch, pair_rows, pair_columns, channels = pair.shape
    output = _GatedProjectionResidual.apply(
        normalized.reshape(-1, channels),
        value_input.reshape(-1, channels),
        g_out_weight,
        p_out_weight,
        residual.reshape(-1, channels),
        dropout,
        pair_columns,
    )
    return output.view(batch, pair_rows, pair_columns, channels)
