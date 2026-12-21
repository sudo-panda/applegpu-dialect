# End to end: tl.sum and tl.max of a Triton kernel -> MSL in Triton's process
# -> metallib -> GPU.
#
# Each program loads a 64 x 32 tile of x and stores its column sums and its
# row maxima. 4 SIMD-groups of 32 threads per program; coalesce gives each
# thread 4 adjacent elements of a row, 8 lanes along a row, 4 lanes down a
# column and the 4 SIMD-groups one below the other. So tl.max combines a
# thread's 4 elements, then clusters of 8 lanes; tl.sum combines clusters of
# 4 lanes 8 apart, then the 4 SIMD-groups through threadgroup memory. Both
# clustered reductions are gpu.subgroup_reduce ops that the plugin's
# applegpu_expand_subgroup_reduce turns into shuffles before apple_emit_msl.
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s reduce_kernel \
# RUN:   --signature 'x_ptr=*fp32,sum_ptr=*fp32,max_ptr=*fp32' \
# RUN:   --constexpr ROWS=64,COLS=32 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit msl > %t.metal
#
# --emit applegpu prints the IR apple_emit_msl takes, expanded:
# RUN: %triton_to_ttgir %s reduce_kernel \
# RUN:   --signature 'x_ptr=*fp32,sum_ptr=*fp32,max_ptr=*fp32' \
# RUN:   --constexpr ROWS=64,COLS=32 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit applegpu > %t.mlir
# RUN: applegpu-translate --mlir-to-msl %t.mlir | diff %t.metal -
#
# MSL -> metallib:
# RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# Run 2 programs (threadgroups of 128 threads) on x = 0, 1, 2, ..., where
# each row's maximum is its last element, then on x = 0, -1, -2, ..., where
# it is its first. The outputs start as -1 to show every element is written.
# Buffers follow the kernel's argument order.
# RUN: %run_grid %t.metallib reduce_kernel 2 128 \
# RUN:   f32:4096:iota f32:64:fill=-1 f32:128:fill=-1 > %t.up.out
# RUN: %triton_python %s 1 > %t.up.expected
# RUN: diff %t.up.expected %t.up.out
# RUN: %run_grid %t.metallib reduce_kernel 2 128 \
# RUN:   f32:4096:iota*-1 f32:64:fill=-1 f32:128:fill=-1 > %t.down.out
# RUN: %triton_python %s -1 > %t.down.expected
# RUN: diff %t.down.expected %t.down.out

import sys

import triton
import triton.language as tl


@triton.jit
def reduce_kernel(x_ptr, sum_ptr, max_ptr, ROWS: tl.constexpr, COLS: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    x = tl.load(x_ptr + pid * ROWS * COLS + rows[:, None] * COLS + cols[None, :])
    tl.store(sum_ptr + pid * COLS + cols, tl.sum(x, axis=0))
    tl.store(max_ptr + pid * ROWS + rows, tl.max(x, axis=1))


def reference(step, programs=2, rows=64, cols=32):
    """Buffers after the run on x = 0, step, 2 * step, ..., printed in the
    runner's format. Every sum is a whole number below 2**24, so exact in any
    order."""
    x = [float(i) * step for i in range(programs * rows * cols)]
    sums, maxima = [], []
    for pid in range(programs):
        tile = x[pid * rows * cols:(pid + 1) * rows * cols]
        sums += [sum(tile[r * cols + c] for r in range(rows)) for c in range(cols)]
        maxima += [max(tile[r * cols:(r + 1) * cols]) for r in range(rows)]
    for index, buffer in enumerate((x, sums, maxima)):
        for j, value in enumerate(buffer):
            print(f"arg{index}[{j}] = {value}")


if __name__ == "__main__":
    reference(float(sys.argv[1]))
