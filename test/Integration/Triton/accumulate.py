# End to end: a Triton kernel with a loop -> MSL in Triton's process ->
# metallib -> GPU.
#
# Each program adds up its row of x, n elements, BLOCK at a time: an scf.for
# from 0 to n (a runtime i32 argument) by BLOCK, carrying the accumulator
# tile and the tile of pointers, which moves BLOCK elements on each
# iteration. 4 SIMD-groups of 32 threads per program; with BLOCK = 512,
# coalesce gives each thread 4 adjacent elements, so the loop carries 4
# floats and 4 pointers per thread. n is declared a multiple of 16, as
# Triton's launcher declares it when it is, so each load in the loop is a
# float4.
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s accumulate_kernel \
# RUN:   --signature 'x_ptr=*fp32,out_ptr=*fp32,n=i32' \
# RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --divisible n --emit msl > %t.metal
#
# MSL -> metallib:
# RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# Run 2 programs (threadgroups of 128 threads) over rows of n = 2048, then
# the same metallib with n = 1536: 4 and 3 iterations. The output starts as
# -1 to show every element is written. Buffers follow the kernel's argument
# order.
# RUN: %run_grid %t.metallib accumulate_kernel 2 128 \
# RUN:   f32:4096:iota f32:1024:fill=-1 i32:2048 > %t.2048.out
# RUN: %triton_python %s 2048 > %t.2048.expected
# RUN: diff %t.2048.expected %t.2048.out
# RUN: %run_grid %t.metallib accumulate_kernel 2 128 \
# RUN:   f32:3072:iota f32:1024:fill=-1 i32:1536 > %t.1536.out
# RUN: %triton_python %s 1536 > %t.1536.expected
# RUN: diff %t.1536.expected %t.1536.out

import sys

import triton
import triton.language as tl


@triton.jit
def accumulate_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    ptrs = x_ptr + pid * n + offsets
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for _ in range(0, n, BLOCK):
        acc += tl.load(ptrs)
        ptrs += BLOCK
    tl.store(out_ptr + pid * BLOCK + offsets, acc)


def reference(n, programs=2, block=512):
    """Buffers after the run, printed in the runner's format."""
    x = [float(i) for i in range(programs * n)]
    out = []
    for pid in range(programs):
        for j in range(block):
            acc = 0.0
            for k in range(0, n, block):
                acc += x[pid * n + k + j]
            out.append(acc)
    for index, buffer in enumerate((x, out)):
        for j, value in enumerate(buffer):
            print(f"arg{index}[{j}] = {value}")


if __name__ == "__main__":
    reference(int(sys.argv[1]))
