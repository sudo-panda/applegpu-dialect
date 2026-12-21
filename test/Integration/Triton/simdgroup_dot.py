# End to end: a Triton dot on simdgroup_matrix -> MSL in Triton's process ->
# metallib -> GPU. Checks that the dot uses simdgroup_matrix (8 products in
# the MSL) and that every element of c is right.
#
# Each program computes a 32x32 block of c = a * b, with K = 16, on 4
# SIMD-groups. The sizes are multiples of 8, so apple-accelerate-matmul gives
# the dot the #apple_tt.simdgroup_mma layout with 2 x 2 SIMD-groups. Each
# holds 2 x 2 fragments of c and computes each with 2 products, one per 8 of
# K: 8 in all.
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s dot_kernel \
# RUN:   --signature 'a_ptr=*fp32,b_ptr=*fp32,c_ptr=*fp32' \
# RUN:   --constexpr M=32,N=32,K=16 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit msl > %t.metal
# RUN: grep -c 'simdgroup_multiply_accumulate(' %t.metal \
# RUN:   | FileCheck %s --check-prefix=PRODUCTS
# PRODUCTS: {{^}}8{{$}}
#
# MSL -> metallib:
# RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# Run 2 programs (threadgroups of 128 threads): a is 64x16, b 16x32 and c
# 64x32. a and b hold 0, 1, 2, ...: every product and sum is an integer below
# 2^24, exact in f32 whatever the order of the additions. c starts as -1 to
# show every element is written. Buffers follow the kernel's argument order.
# RUN: %run_grid %t.metallib dot_kernel 2 128 \
# RUN:   f32:1024:iota f32:512:iota f32:2048:fill=-1 > %t.out
#
# Compare every element with the reference printed by this file:
# RUN: %triton_python %s > %t.expected
# RUN: diff %t.expected %t.out
#
# f32 operands are multiplied in full f32, not rounded to tf32 as tl.dot's
# default input precision allows: with a all 1 + 2^-20 and b all 1, every
# element of c is 16 + 2^-16 (16.000015), where tf32 would give 16.
# RUN: %run_grid %t.metallib dot_kernel 2 128 \
# RUN:   f32:1024:fill=1.00000095367431640625 f32:512:fill=1 f32:2048:fill=-1 \
# RUN:   | grep -c 'arg2.* = 16.000015$' | FileCheck %s --check-prefix=FULL
# FULL: {{^}}2048{{$}}

import triton
import triton.language as tl


@triton.jit
def dot_kernel(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * M + tl.arange(0, M)
    cols = tl.arange(0, N)
    ks = tl.arange(0, K)
    a = tl.load(a_ptr + rows[:, None] * K + ks[None, :])
    b = tl.load(b_ptr + ks[:, None] * N + cols[None, :])
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], tl.dot(a, b))


def reference(programs=2, M=32, N=32, K=16):
    """Buffers after the run, printed in the runner's format."""
    rows = programs * M
    a = [float(i) for i in range(rows * K)]
    b = [float(i) for i in range(K * N)]
    c = [sum(a[i * K + k] * b[k * N + j] for k in range(K)) for i in range(rows) for j in range(N)]
    for index, buffer in enumerate((a, b, c)):
        for j, value in enumerate(buffer):
            print(f"arg{index}[{j}] = {value}")


if __name__ == "__main__":
    reference()
