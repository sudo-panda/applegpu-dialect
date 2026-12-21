# Checks, on the GPU, a Triton kernel that returns early twice: when
# pid >= n before any load, and when pid == skip after it. The other
# programs store x minus the mean of their 128 elements, which needs a
# barrier inside both scf.ifs.
#
# With n = 3 and skip = 1, programs 1 and 3 return early and leave the
# output's -1. On x = 0, 1, 2, ..., programs 0 and 2 store j - 63.5 at
# position j, exactly, since every partial sum is a whole number below 2^24.
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s early_return_kernel \
# RUN:   --signature 'x_ptr=*fp32,out_ptr=*fp32,n=i32,skip=i32' \
# RUN:   --constexpr BLOCK=128 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit msl > %t.metal
#
# MSL -> metallib:
# RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# Buffers and scalars follow the kernel's argument order.
# RUN: %run_grid %t.metallib early_return_kernel 4 128 \
# RUN:   f32:512:iota f32:512:fill=-1 i32:3 i32:1 > %t.out
#
# Compare every element with the reference printed by this file:
# RUN: %triton_python %s > %t.expected
# RUN: diff %t.expected %t.out

import triton
import triton.language as tl


@triton.jit
def early_return_kernel(x_ptr, out_ptr, n, skip, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= n:
        return
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    if pid == skip:
        return
    tl.store(out_ptr + offs, x - tl.sum(x, axis=0) / BLOCK)


def reference(programs=4, block=128, n=3, skip=1):
    """Buffers after the run, printed in the runner's format."""
    x = [float(i) for i in range(programs * block)]
    out = [-1.0] * (programs * block)
    for pid in range(programs):
        if pid >= n or pid == skip:
            continue
        values = x[pid * block:(pid + 1) * block]
        mean = sum(values) / block
        for j, value in enumerate(values):
            out[pid * block + j] = value - mean
    for index, buffer in enumerate((x, out)):
        for j, value in enumerate(buffer):
            print(f"arg{index}[{j}] = {value}")


if __name__ == "__main__":
    reference()
