# Checks, on the GPU, Triton dots of f16 and of bf16 operands on
# simdgroup_matrix, into an f32 c. a and b hold 0, 1, 2, ... up to 1023, exact
# in f16 and rounded to 8 significant bits in bf16. So every sum is an integer
# below 2^24, exact in f32 in any order.
# REQUIRES: apple-triton-plugin
#
# f16. Each SIMD-group holds 2 x 2 fragments of c, and computes each with 2
# products: 8 in the MSL. It also holds 4 fragments each of a and b, so the
# MSL declares 8 16-bit matrices.
# RUN: %triton_to_ttgir %s dot_kernel \
# RUN:   --signature 'a_ptr=*fp32,b_ptr=*fp32,c_ptr=*fp32' \
# RUN:   --constexpr M=32,N=32,K=16,BF16=False --num-warps 4 \
# RUN:   --plugin %apple_triton_plugin --emit msl > %t.f16.metal
# RUN: grep -c 'simdgroup_multiply_accumulate(' %t.f16.metal \
# RUN:   | FileCheck %s --check-prefix=PRODUCTS
# PRODUCTS: {{^}}8{{$}}
# RUN: grep -c 'simdgroup_matrix<half, 8, 8>' %t.f16.metal \
# RUN:   | FileCheck %s --check-prefix=OPERANDS
# OPERANDS: {{^}}8{{$}}
# RUN: xcrun -sdk macosx metal -c %t.f16.metal -o %t.f16.air
# RUN: xcrun -sdk macosx metallib %t.f16.air -o %t.f16.metallib
# c reaches over 4 million, far beyond the largest f16 (65504), so a right c
# also shows that the products are summed in f32. c starts as -1, so an
# element that is not written shows.
# RUN: %run_grid %t.f16.metallib dot_kernel 2 128 \
# RUN:   f32:1024:iota f32:512:iota f32:2048:fill=-1 > %t.f16.out
# RUN: %triton_python %s f16 > %t.f16.expected
# RUN: diff %t.f16.expected %t.f16.out
#
# bf16, with the same checks:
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
    """Returns x rounded to `bits` significant bits, ties to even, as Python's
    round does."""
    mantissa, exponent = math.frexp(x)
    return math.ldexp(round(mantissa * 2**bits), exponent - bits)


def reference(dtype, programs=2, M=32, N=32, K=16):
    """Prints the buffers after the run, as run-grid prints them."""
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
