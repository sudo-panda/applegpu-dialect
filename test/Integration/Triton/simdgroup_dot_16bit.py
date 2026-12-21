# End to end: Triton dots of f16 and of bf16 operands on simdgroup_matrix ->
# MSL in Triton's process -> metallib -> GPU. Checks that each dot multiplies
# 16-bit matrices into an f32 c (simdgroup_matrix<half> or <bfloat>, 8
# products in the MSL) and that every element of c is right.
#
# The kernel loads a and b as f32 and converts them with .to(tl.float16), or
# .to(tl.bfloat16) when BF16 is set; tl.dot's result, f32, is stored as it is.
# The shapes are those of simdgroup_dot.py: each program computes a 32x32
# block of c with K = 16 on 4 SIMD-groups. Each SIMD-group holds 2 x 2
# fragments of c and 4 each of a and b, so the MSL declares 8 16-bit matrices.
#
# Run 2 programs (threadgroups of 128 threads): a is 64x16, b 16x32 and c
# 64x32. a and b hold 0, 1, 2, ...: integers up to 1023, exact in f16 and
# rounded to 8 significant bits in bf16. Every product and sum is then an
# integer below 2^24, exact in f32 whatever the order of the additions. c
# reaches 8 million, far beyond f16's largest value (65504), so the right
# result also shows that the products are summed in f32. c starts as -1 to
# show every element is written. Buffers follow the kernel's argument order.
# REQUIRES: apple-triton-plugin
#
# f16:
# RUN: %triton_to_ttgir %s dot_kernel \
# RUN:   --signature 'a_ptr=*fp32,b_ptr=*fp32,c_ptr=*fp32' \
# RUN:   --constexpr M=32,N=32,K=16,BF16=False --num-warps 4 \
# RUN:   --plugin %apple_triton_plugin --emit msl > %t.f16.metal
# RUN: grep -c 'simdgroup_multiply_accumulate(' %t.f16.metal \
# RUN:   | FileCheck %s --check-prefix=PRODUCTS
# RUN: grep -c 'simdgroup_matrix<half, 8, 8>' %t.f16.metal \
# RUN:   | FileCheck %s --check-prefix=OPERANDS
# RUN: xcrun -sdk macosx metal -c %t.f16.metal -o %t.f16.air
# RUN: xcrun -sdk macosx metallib %t.f16.air -o %t.f16.metallib
# RUN: %run_grid %t.f16.metallib dot_kernel 2 128 \
# RUN:   f32:1024:iota f32:512:iota f32:2048:fill=-1 > %t.f16.out
# RUN: %triton_python %s f16 > %t.f16.expected
# RUN: diff %t.f16.expected %t.f16.out
#
# bf16:
# RUN: %triton_to_ttgir %s dot_kernel \
# RUN:   --signature 'a_ptr=*fp32,b_ptr=*fp32,c_ptr=*fp32' \
# RUN:   --constexpr M=32,N=32,K=16,BF16=True --num-warps 4 \
# RUN:   --plugin %apple_triton_plugin --emit msl > %t.bf16.metal
# RUN: grep -c 'simdgroup_multiply_accumulate(' %t.bf16.metal \
# RUN:   | FileCheck %s --check-prefix=PRODUCTS
# RUN: grep -c 'simdgroup_matrix<bfloat, 8, 8>' %t.bf16.metal \
# RUN:   | FileCheck %s --check-prefix=OPERANDS
# RUN: xcrun -sdk macosx metal -c %t.bf16.metal -o %t.bf16.air
# RUN: xcrun -sdk macosx metallib %t.bf16.air -o %t.bf16.metallib
# RUN: %run_grid %t.bf16.metallib dot_kernel 2 128 \
# RUN:   f32:1024:iota f32:512:iota f32:2048:fill=-1 > %t.bf16.out
# RUN: %triton_python %s bf16 > %t.bf16.expected
# RUN: diff %t.bf16.expected %t.bf16.out
#
# PRODUCTS: {{^}}8{{$}}
# OPERANDS: {{^}}8{{$}}

import math
import sys

import triton
import triton.language as tl


@triton.jit
def dot_kernel(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BF16: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * M + tl.arange(0, M)
    cols = tl.arange(0, N)
    ks = tl.arange(0, K)
    dtype = tl.bfloat16 if BF16 else tl.float16
    a = tl.load(a_ptr + rows[:, None] * K + ks[None, :]).to(dtype)
    b = tl.load(b_ptr + ks[:, None] * N + cols[None, :]).to(dtype)
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], tl.dot(a, b))


def round_to_bits(x, bits):
    """x rounded to `bits` significant bits, ties to even (Python's round)."""
    mantissa, exponent = math.frexp(x)
    return math.ldexp(round(mantissa * 2**bits), exponent - bits)


def reference(dtype, programs=2, M=32, N=32, K=16):
    """Buffers after the run, printed in the runner's format."""
    # Significant bits: 11 in f16, 8 in bf16. The values here are neither
    # too large nor too small for either type.
    bits = {"f16": 11, "bf16": 8}[dtype]
    rows = programs * M
    a = [float(i) for i in range(rows * K)]
    b = [float(i) for i in range(K * N)]
    a16 = [round_to_bits(x, bits) for x in a]
    b16 = [round_to_bits(x, bits) for x in b]
    c = [sum(a16[i * K + k] * b16[k * N + j] for k in range(K)) for i in range(rows) for j in range(N)]
    for index, buffer in enumerate((a, b, c)):
        for j, value in enumerate(buffer):
            print(f"arg{index}[{j}] = {value}")


if __name__ == "__main__":
    reference(sys.argv[1])
