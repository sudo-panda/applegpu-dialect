# Checks that Triton's own launch, kernel[grid](...), compiles vector add
# through the applegpu backend and runs it on MPS tensors, and that each
# result equals torch's on the CPU in every bit.
#
# Each sum is the exact sum rounded to nearest in the element type, on the
# GPU and in torch, so the two are equal. `out` is a view into a tensor of
# -1, and the elements outside the sum stay -1. This shows that `out` binds
# at its storage offset, and that the mask holds.
#
# Triton specializes each launch, so some cases compile their own variant of
# the kernel. Triton's compile listener prints "compiled" or "cached" for
# each variant. The two RUN lines share one Triton cache: the first run
# compiles each variant, and the second loads each one from the cache.
#
# x_stride is 1 in every launch, as unit strides are in vLLM's kernels. So
# Triton makes it a constant, and no variant has it as an argument. Only a
# launcher that picks each argument by its name binds y_ptr, out_ptr and n.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, mps
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s --check-prefixes=CHECK,FIRST
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s --check-prefixes=CHECK,SECOND

import sys

import torch
import triton
import triton.language as tl

import run_kernel


@triton.jit
def add_kernel(x_ptr, x_stride, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs * x_stride, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def listener(src, metadata, metadata_group, times, cache_hit):
    print(f"{metadata['name']}: {'cached' if cache_hit else 'compiled'}")


triton.knobs.compilation.listener = listener
SIZE, N, BLOCK = 1024, 1000, 512
torch.manual_seed(0)
passed = True


def run(label, dtype, n, offset, grid):
    """Launches add_kernel on `n` elements, with `out` a view `offset`
    elements into its tensor, and checks the whole tensor."""
    global passed
    x = torch.randn(SIZE, dtype=dtype)
    y = torch.randn(SIZE, dtype=dtype)
    out = torch.full((SIZE + offset, ), -1.0, dtype=dtype, device="mps")
    add_kernel[grid](x.to("mps"), 1, y.to("mps"), out[offset:], n, BLOCK=BLOCK)
    expected = torch.full((SIZE + offset, ), -1.0, dtype=dtype)
    expected[offset:offset + n] = x[:n] + y[:n]
    passed &= run_kernel.check(label, out, expected)


# 2 programs of 512 elements cover n = 1000, so the last program is partly
# masked. `out` starts 16 elements in, a multiple of 16 bytes in each type, so
# Triton declares every pointer divisible by 16.
# FIRST: add_kernel: compiled
# SECOND: add_kernel: cached
# CHECK-NEXT: f32: ok
# FIRST-NEXT: add_kernel: compiled
# SECOND-NEXT: add_kernel: cached
# CHECK-NEXT: f16: ok
# FIRST-NEXT: add_kernel: compiled
# SECOND-NEXT: add_kernel: cached
# CHECK-NEXT: bf16: ok
grid = (triton.cdiv(N, BLOCK), )
run("f32", torch.float32, N, 16, grid)
run("f16", torch.float16, N, 16, grid)
run("bf16", torch.bfloat16, N, 16, grid)

# `out` starts 4 bytes into its storage, so Triton compiles a variant without
# tt.divisibility on out_ptr. The driver still binds it at its offset.
# FIRST-NEXT: add_kernel: compiled
# SECOND-NEXT: add_kernel: cached
# CHECK-NEXT: f32 unaligned out: ok
run("f32 unaligned out", torch.float32, N, 1, grid)

# n = 1 becomes a constant too, so this variant has no argument n either.
# FIRST-NEXT: add_kernel: compiled
# SECOND-NEXT: add_kernel: cached
# CHECK-NEXT: f32 n = 1: ok
run("f32 n = 1", torch.float32, 1, 16, (1, ))

# A grid with no programs reuses the first variant and launches nothing, so
# `out` stays -1.
# CHECK-NEXT: f32 empty grid: ok
x = torch.randn(SIZE, device="mps")
out = torch.full((SIZE, ), -1.0, device="mps")
add_kernel[(0, )](x, 1, x, out, N, BLOCK=BLOCK)
passed &= run_kernel.check("f32 empty grid", out, torch.full((SIZE, ), -1.0))

sys.exit(0 if passed else 1)
