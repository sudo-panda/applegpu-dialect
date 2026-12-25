# Checks, on the GPU, an FMA dot of f32 operands. M = 4 is not a multiple of
# 8, so apple-accelerate-matmul leaves the dot in its blocked layout, and each
# thread computes its elements of c with one fma per product. The SIMD-groups
# split c 2 x 2, so both operands, and c on its way to the store, go through
# threadgroup memory.
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s dot_kernel \
# RUN:   --signature 'a_ptr=*fp32,b_ptr=*fp32,c_ptr=*fp32' \
# RUN:   --constexpr M=4,N=64,K=16 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit msl > %t.metal
# RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# 2 programs: a is 8x16, b 16x64 and c 8x64. a and b hold 0, 1, 2, ..., so
# every sum is an integer below 2^24, exact in f32 in any order. c starts as
# -1, so an element that is not written shows.
# RUN: %run_grid %t.metallib dot_kernel 2 128 \
# RUN:   f32:128:iota f32:1024:iota f32:512:fill=-1 > %t.out
# RUN: %triton_python %s > %t.expected
# RUN: diff %t.expected %t.out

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


def reference(programs=2, M=4, N=64, K=16):
    """Prints the buffers after the run, as run-grid prints them."""
    rows = programs * M
    a = [float(i) for i in range(rows * K)]
    b = [float(i) for i in range(K * N)]
    c = [sum(a[i * K + k] * b[k * N + j] for k in range(K)) for i in range(rows) for j in range(N)]
    for index, buffer in enumerate((a, b, c)):
        for j, value in enumerate(buffer):
            print(f"arg{index}[{j}] = {value}")


if __name__ == "__main__":
    reference()
