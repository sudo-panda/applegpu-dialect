# Checks that the platform's RMSNorm agrees with vLLM's PyTorch version on the
# CPU, through the classes and the priorities that a model uses. The two add
# the squares in another order, so the last bits of the scale can differ. In
# bf16 and f16 this changes the rounding of at most one element in 1000, by at
# most two steps of the type. In f32 each version is within two steps of the
# exact result, so the two are within four. The sum of the fused version is
# rounded once in both, so its bits must be equal.
#
# REQUIRES: apple-triton-plugin, tritonite, vllm, mps, vllm-tritonite
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     VLLM_PLUGINS=tritonite %triton_python %s | FileCheck %s

import sys

import torch
from vllm import ir
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNorm

from tritonite.vllm_plugin import rms_norm

EPSILON = 1e-6
launches = 0
kernel = rms_norm.rms_norm_kernel


class CountedKernel:
    """Counts the launches of rms_norm_kernel, to tell it from the fallback."""

    def __getitem__(self, grid):
        global launches
        launches += 1
        return kernel[grid]


rms_norm.rms_norm_kernel = CountedKernel()

# vLLM's default config must pick the platform's version.
config = VllmConfig()
config.kernel_config.ir_op_priority.set_default()
ir.set_default_torch_wrap(config.compilation_config.ir_enable_torch_wrap)


def close(actual, expected):
    """Returns whether `actual` agrees with `expected`, as the header says."""
    actual, step = actual.cpu(), torch.finfo(expected.dtype).eps
    if expected.dtype == torch.float32:
        return torch.allclose(actual, expected, rtol=4 * step, atol=0)
    few = (actual != expected).float().mean().item() <= 1e-3
    return few and torch.allclose(actual, expected, rtol=2 * step, atol=0)


def run(label, dtype, shape, fused=False, gap=0, **options):
    """Normalizes random tensors and prints "<label>: kernel ok", "<label>:
    fallback ok" or "<label>: FAIL". `gap` is the number of elements between
    the rows of the input. The inputs must not change: vLLM can keep the first
    residual, the embeddings, as an auxiliary hidden state."""
    torch.manual_seed(0)
    rows, width = shape[0], shape[-1]
    row_size = torch.Size(shape[1:]).numel()
    with set_current_vllm_config(config):
        norm = RMSNorm(width, eps=EPSILON, dtype=dtype, **options)
    norm.weight.data = (torch.rand(width) + 0.5).to(dtype)
    source = (3 * torch.randn(rows, row_size + gap)).to(dtype)
    residual = (8 * torch.randn(shape)).to(dtype) if fused else None
    inputs = [source[:, :row_size].view(shape)] + ([residual.clone()] if fused else [])
    expected = norm.forward_native(*(t.clone() for t in inputs))

    before = launches
    norm.weight.data = norm.weight.data.to("mps")
    on_gpu = source.to("mps")
    residual_on_gpu = residual.to("mps") if fused else None
    actual = norm(on_gpu[:, :row_size].view(shape), residual_on_gpu)
    if fused:
        ok = close(actual[0], expected[0]) and torch.equal(actual[1].cpu(), expected[1])
        ok &= torch.equal(residual_on_gpu.cpu(), residual)
    else:
        ok = close(actual, expected)
    ok &= torch.equal(on_gpu.cpu(), source)
    path = "kernel" if launches > before else "fallback"
    print(f"{label}: {path + ' ok' if ok else 'FAIL'}")
    return ok


# Qwen3-0.6B's fused norm: a decode step of one token, and a prefill.
ok = run("fused decode", torch.bfloat16, (1, 1024), fused=True)
# CHECK: fused decode: kernel ok
ok &= run("fused prefill", torch.bfloat16, (300, 1024), fused=True)
# CHECK: fused prefill: kernel ok

# Its norm of the query's heads, which are slices of one projection, so a row
# is longer than its heads.
ok &= run("heads", torch.bfloat16, (300, 16, 128), gap=2048)
# CHECK: heads: kernel ok

ok &= run("plain", torch.bfloat16, (5, 1024))
# CHECK: plain: kernel ok

# A width that is not a power of two, so the mask cuts the last elements.
ok &= run("fused 2560", torch.bfloat16, (7, 2560), fused=True)
# CHECK: fused 2560: kernel ok
ok &= run("heads of 96", torch.float16, (5, 3, 96), gap=32)
# CHECK: heads of 96: kernel ok

ok &= run("f16", torch.float16, (33, 1024), fused=True)
# CHECK: f16: kernel ok
ok &= run("f32", torch.float32, (33, 1024), fused=True)
# CHECK: f32: kernel ok

# The kernel needs a weight, and takes the variance of the whole row.
ok &= run("no weight", torch.bfloat16, (5, 1024), has_weight=False)
# CHECK: no weight: fallback ok
ok &= run("part of the variance", torch.bfloat16, (5, 1024), fused=True, var_hidden_size=512)
# CHECK: part of the variance: fallback ok

sys.exit(0 if ok else 1)
