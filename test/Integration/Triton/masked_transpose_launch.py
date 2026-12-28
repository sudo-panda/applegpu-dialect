# Checks, on the GPU against torch, a transpose that stores only the elements
# where x and y are both above a pivot. The load and the store need different
# layouts, so the mask (a tensor of i1) moves through threadgroup memory. The
# output starts as -1, so a mask element at a wrong position leaves a -1 or
# stores an element that the mask excludes.
#
# REQUIRES: apple-triton-plugin, tritonite, mps
#
# The kernel converts a tensor of i1:
# RUN: %triton_to_ttgir %s transpose_kernel \
# RUN:   --signature 'x_ptr=*fp32,y_ptr=*fp32,out_ptr=*fp32,pivot=fp32' \
# RUN:   --constexpr ROWS=32,COLS=32 --num-warps 4 \
# RUN:   --plugin %apple_triton_plugin | FileCheck %s --check-prefix=TTGIR
# TTGIR: "ttg.convert_layout"({{.*}}) : (tensor<32x32xi1
#
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s

import sys

import torch
import triton
import triton.language as tl

import run_kernel


@triton.jit
def transpose_kernel(x_ptr, y_ptr, out_ptr, pivot, ROWS: tl.constexpr, COLS: tl.constexpr):
    rows = tl.arange(0, ROWS)[:, None]
    cols = tl.arange(0, COLS)[None, :]
    x = tl.load(x_ptr + rows * COLS + cols)
    y = tl.load(y_ptr + rows * COLS + cols)
    tl.store(out_ptr + cols * ROWS + rows, x, mask=(x > pivot) & (y > pivot))


def run(rows, cols, num_warps):
    torch.manual_seed(0)
    x, y = torch.rand(2, rows, cols)
    out = torch.full((cols, rows), -1.0, device="mps")
    transpose_kernel[(1,)](x.to("mps"), y.to("mps"), out, 0.3, ROWS=rows, COLS=cols,
                           num_warps=num_warps)
    expected = torch.where((x > 0.3) & (y > 0.3), x, -1.0).T
    return run_kernel.check(f"{rows}x{cols}, {num_warps} SIMD-groups", out, expected)


if __name__ == "__main__":
    ok = run(32, 32, num_warps=4)
    # CHECK: 32x32, 4 SIMD-groups: ok
    ok &= run(16, 64, num_warps=8)
    # CHECK-NEXT: 16x64, 8 SIMD-groups: ok
    # Lanes of one SIMD-group exchange the mask.
    ok &= run(32, 16, num_warps=1)
    # CHECK-NEXT: 32x16, 1 SIMD-groups: ok
    sys.exit(0 if ok else 1)
