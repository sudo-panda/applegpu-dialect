# Checks that test/runners/run_kernel.py runs Triton's vector add on MPS
# tensors in f32, f16 and bf16, and that each result equals torch's on the
# CPU in every bit.
#
# Each sum is the exact sum rounded to nearest in the element type, on the
# GPU and in torch, so the two are equal. 2 programs of 512 elements cover
# n = 1000, so the last program is partly masked. `out` is a view 16
# elements into a tensor of -1: the elements before the view and from n on
# stay -1. This shows that `out` binds at its storage offset, and that the
# mask holds.
#
# REQUIRES: apple-triton-plugin, mps
# RUN: %triton_python %s %apple_triton_plugin | FileCheck %s

import sys

import torch
import triton
import triton.language as tl

import run_kernel


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


SIZE, N, OFFSET = 1024, 1000, 16
torch.manual_seed(0)
passed = True
for label, dtype, triton_type in (("f32", torch.float32, "*fp32"),
                                  ("f16", torch.float16, "*fp16"),
                                  ("bf16", torch.bfloat16, "*bf16")):
    kernel = run_kernel.Kernel(
        add_kernel, sys.argv[1],
        {"x_ptr": triton_type, "y_ptr": triton_type, "out_ptr": triton_type, "n": "i32"},
        constexprs={"BLOCK": 512}, num_warps=4)
    x = torch.randn(SIZE, dtype=dtype)
    y = torch.randn(SIZE, dtype=dtype)
    whole = torch.full((OFFSET + SIZE,), -1.0, dtype=dtype, device="mps")
    kernel(2, x.to("mps"), y.to("mps"), whole[OFFSET:], N)
    expected = torch.full((OFFSET + SIZE,), -1.0, dtype=dtype)
    expected[OFFSET:OFFSET + N] = x[:N] + y[:N]
    passed &= run_kernel.check(label, whole, expected)
# CHECK:      f32: ok
# CHECK-NEXT: f16: ok
# CHECK-NEXT: bf16: ok

sys.exit(0 if passed else 1)
