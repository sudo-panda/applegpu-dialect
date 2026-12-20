# End to end: a 2-D Triton kernel -> MSL in Triton's process -> metallib -> GPU.
#
# Each program transposes a 32x32 tile, with the offsets of a real 2-D kernel:
# rows[:, None] * stride + cols[None, :] (tt.expand_dims, tt.broadcast and
# elementwise ops), the row strides being runtime i32 arguments. 4 SIMD-groups
# of 32 threads per program; coalesce gives the load a layout along x's rows
# and the store one along out's rows, so the tile moves between them through
# threadgroup memory (ttg.convert_layout).
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s transpose_kernel \
# RUN:   --signature 'x_ptr=*fp32,out_ptr=*fp32,x_stride=i32,out_stride=i32' \
# RUN:   --constexpr BLOCK=32 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit msl > %t.metal
#
# MSL -> metallib:
# RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# Run 2 programs (threadgroups of 128 threads) on a 64x32 x, so out is 32x64:
# x_stride = 32, out_stride = 64. The output starts as -1 to show every
# element is written. Buffers follow the kernel's argument order.
# RUN: %run_grid %t.metallib transpose_kernel 2 128 \
# RUN:   f32:2048:iota f32:2048:fill=-1 i32:32 i32:64 > %t.out
#
# Compare every element with the reference printed by this file:
# RUN: %triton_python %s > %t.expected
# RUN: diff %t.expected %t.out

import triton
import triton.language as tl


@triton.jit
def transpose_kernel(x_ptr, out_ptr, x_stride, out_stride, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + rows[:, None] * x_stride + cols[None, :])
    tl.store(out_ptr + cols[None, :] * out_stride + rows[:, None], x)


def reference(rows=64, cols=32):
    """Buffers after the run, printed in the runner's format."""
    x = [float(i) for i in range(rows * cols)]
    out = [x[i * cols + j] for j in range(cols) for i in range(rows)]
    for index, buffer in enumerate((x, out)):
        for j, value in enumerate(buffer):
            print(f"arg{index}[{j}] = {value}")


if __name__ == "__main__":
    reference()
