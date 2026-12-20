# End to end: a Triton dot -> MSL in Triton's process -> metallib -> GPU.
#
# Each program multiplies its 4 rows of a by b into 4 rows of c, with 4
# SIMD-groups of 32 threads. With f32 operands and M = 4, not a multiple of
# 8, apple-accelerate-matmul leaves the dot in its blocked layout, so each
# thread computes its elements of c with one fma per product. The SIMD-groups
# split c 2 x 2, so each needs rows of a and columns of b that others loaded:
# both operands go through threadgroup memory (ttg.local_alloc and
# ttg.local_load), and so does c on its way to the store's layout
# (ttg.convert_layout).
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s dot_kernel \
# RUN:   --signature 'a_ptr=*fp32,b_ptr=*fp32,c_ptr=*fp32' \
# RUN:   --constexpr M=4,N=64,K=16 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit msl > %t.metal
#
# MSL -> metallib:
# RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# Run 2 programs (threadgroups of 128 threads): a is 8x16, b 16x64 and c
# 8x64. a and b hold 0, 1, 2, ...: every product and sum is an integer below
# 2^24, exact in f32 whatever the order of the additions. c starts as -1 to
# show every element is written. Buffers follow the kernel's argument order.
# RUN: %run_grid %t.metallib dot_kernel 2 128 \
# RUN:   f32:128:iota f32:1024:iota f32:512:fill=-1 > %t.out
#
# Compare every element with the reference printed by this file:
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
