# Checks that test/runners/run_kernel.py runs a Triton kernel that stores the
# logical not of a torch.bool tensor on MPS. torch and the kernel store each
# bool as one byte, 0 or 1, so the result equals torch's ~x exactly. `out` is
# a view 16 elements into a tensor of True. The elements before the view, and
# from n = 1000 on, where the last program's mask is off, stay True.
#
# REQUIRES: apple-triton-plugin, mps
# RUN: %triton_python %s %apple_triton_plugin | FileCheck %s

import sys

import torch
import triton
import triton.language as tl

import run_kernel


@triton.jit
def not_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, ~x, mask=mask)


SIZE, N, OFFSET = 1024, 1000, 16
torch.manual_seed(0)
kernel = run_kernel.Kernel(not_kernel, sys.argv[1],
                           {"x_ptr": "*i1", "out_ptr": "*i1", "n": "i32"},
                           constexprs={"BLOCK": 256}, num_warps=4)
x = torch.rand(SIZE) < 0.5
whole = torch.ones(OFFSET + SIZE, dtype=torch.bool, device="mps")
kernel(4, x.to("mps"), whole[OFFSET:], N)
expected = torch.ones(OFFSET + SIZE, dtype=torch.bool)
expected[OFFSET:OFFSET + N] = ~x[:N]
passed = run_kernel.check("bool", whole, expected)
# CHECK: bool: ok

sys.exit(0 if passed else 1)
