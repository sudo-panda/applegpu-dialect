# Checks, on the GPU, a Triton kernel with a loop that carries tensors. Each
# program adds up its row of x, BLOCK = 512 elements at a time, in an scf.for
# that carries 4 sums and 4 pointers per thread. n is declared a multiple of
# 16, as Triton's launcher declares it when it is, so each load is a float4.
# Every sum is a whole number below 2^24, so exact in f32.
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s accumulate_kernel \
# RUN:   --signature 'x_ptr=*fp32,out_ptr=*fp32,n=i32' \
# RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --divisible n --emit msl > %t.metal
# RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# 2 programs of 128 threads, over rows of n = 2048 and then 1536: 4 and 3
# iterations. The output starts as -1, so an element that is not written
# shows.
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
    """Prints the buffers after the run, as run-grid prints them."""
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
