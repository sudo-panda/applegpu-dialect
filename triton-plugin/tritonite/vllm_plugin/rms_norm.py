"""Gives vLLM a root-mean-square normalization (RMSNorm) that runs as one
Triton kernel, alone or fused with the residual add before it. Importing this
module registers both with vLLM, as the provider PROVIDER."""

import torch
import triton
import triton.language as tl
from vllm import ir

PROVIDER = "tritonite"
DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def rms_norm_kernel(x, residual, weight, out, total, x_row_stride, x_head_stride, epsilon,
                    HEADS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    """Writes the norm of each row of `x` to `out`. With a residual, which has
    the strides of `x`, first adds it to `x`, and writes the sum to `total`.
    `out` and `total` have no gaps between their rows. Each program takes one
    head of one row."""
    head = tl.program_id(0)
    row = tl.program_id(1)
    column = tl.arange(0, BLOCK)
    mask = column < WIDTH
    source = row * x_row_stride + head * x_head_stride + column
    target = (row * HEADS + head) * WIDTH + column
    value = tl.load(x + source, mask=mask, other=0.0).to(tl.float32)
    if residual is not None:
        value += tl.load(residual + source, mask=mask, other=0.0).to(tl.float32)
        tl.store(total + target, value.to(total.dtype.element_ty), mask=mask)
    # As in vLLM's PyTorch code, the norm uses the sum before it is rounded,
    # and is rounded before the multiplication by the weight.
    scale = tl.math.rsqrt(tl.sum(value * value, axis=0) / WIDTH + epsilon)
    weights = tl.load(weight + column, mask=mask, other=0.0)
    normed = (value * scale).to(weight.dtype.element_ty) * weights
    tl.store(out + target, normed, mask=mask)


def launch(x, residual, weight, epsilon):
    """Launches rms_norm_kernel on `x`, of shape (rows, width) or (rows,
    heads, width). Returns the norm, and the sum or None, as new tensors."""
    rows, width = x.shape[0], x.shape[-1]
    heads = x.shape[1] if x.ndim == 3 else 1
    # Gives each thread about 4 elements, in at most 256 threads.
    warps = min(max(triton.next_power_of_2(width) // 128, 1), 8)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    total = None if residual is None else torch.empty_like(out)
    rms_norm_kernel[(heads, rows)](
        x, residual, weight, out, total, x.stride(0), x.stride(1) if x.ndim == 3 else 0, epsilon,
        HEADS=heads, WIDTH=width, BLOCK=triton.next_power_of_2(width), num_warps=warps)
    return out, total


def supports_rms_norm(x, weight, epsilon, variance_size=None):
    """Returns whether rms_norm_kernel can normalize `x`."""
    return (weight is not None
            and variance_size is None
            and x.device.type == "mps"
            and x.dtype in DTYPES
            and weight.dtype == x.dtype
            and x.ndim in (2, 3)
            and x.stride(-1) == 1
            and weight.shape == x.shape[-1:]
            and weight.is_contiguous())


def supports_fused_add_rms_norm(x, x_residual, weight, epsilon, variance_size=None):
    """Returns whether rms_norm_kernel can add `x_residual` to `x` and
    normalize the sum. Both have no gaps, so they have the same strides."""
    return (supports_rms_norm(x, weight, epsilon, variance_size)
            and x.is_contiguous()
            and x_residual.is_contiguous()
            and x_residual.shape == x.shape
            and x_residual.dtype == x.dtype
            and x_residual.device == x.device)


@ir.ops.rms_norm.register_impl(PROVIDER, supports_args=supports_rms_norm)
def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, epsilon: float,
             variance_size: int | None = None) -> torch.Tensor:
    return launch(x, None, weight, epsilon)[0]


@ir.ops.fused_add_rms_norm.register_impl(PROVIDER, supports_args=supports_fused_add_rms_norm)
def fused_add_rms_norm(x: torch.Tensor, x_residual: torch.Tensor, weight: torch.Tensor | None,
                       epsilon: float, variance_size: int | None = None,
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns new tensors, and leaves the inputs as they are: the first
    residual can be a hidden state that vLLM keeps. vLLM's CUDA kernel works
    in place."""
    return launch(x, x_residual, weight, epsilon)
