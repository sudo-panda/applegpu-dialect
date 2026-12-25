# Checks, on the GPU, tl.sum over the columns and tl.max over the rows of a
# 64 x 32 tile. Each thread holds 4 adjacent elements of a row, so tl.max
# reduces clusters of 8 lanes along a row, and tl.sum clusters of 4 lanes 8
# apart and then the 4 SIMD-groups, through threadgroup memory. The plugin
# expands both clustered reductions into shuffles before apple_emit_msl.
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s reduce_kernel \
# RUN:   --signature 'x_ptr=*fp32,sum_ptr=*fp32,max_ptr=*fp32' \
# RUN:   --constexpr ROWS=64,COLS=32 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit msl > %t.metal
#
# --emit applegpu prints the expanded IR that apple_emit_msl takes, from which
# applegpu-translate must print the same MSL.
# RUN: %triton_to_ttgir %s reduce_kernel \
# RUN:   --signature 'x_ptr=*fp32,sum_ptr=*fp32,max_ptr=*fp32' \
# RUN:   --constexpr ROWS=64,COLS=32 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit applegpu > %t.mlir
# RUN: applegpu-translate --mlir-to-msl %t.mlir | diff %t.metal -
# RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# On x = 0, 1, 2, ..., each row's maximum is its last element, and on
# x = 0, -1, -2, ..., its first. The outputs start as -1, so an element that
# is not written shows.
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
    """Prints the buffers after the run on x = 0, step, 2 * step, ..., as
    run-grid prints them. Every sum is a whole number below 2**24, so exact
    in any order."""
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
