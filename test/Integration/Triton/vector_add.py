# End to end: Triton kernel -> MSL in Triton's process -> metallib -> GPU.
#
# Python -> MSL: Triton's passes, then the plugin's convert_triton_to_applegpu
# and apple_emit_msl, all in Triton's process. 4 SIMD-groups of 32 threads per
# program; with BLOCK = 512, coalesce gives each thread 4 adjacent elements.
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s add_kernel \
# RUN:   --signature 'x_ptr=*fp32,y_ptr=*fp32,out_ptr=*fp32,n=i32' \
# RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit msl > %t.metal
#
# MSL -> metallib:
# RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# Run 2 programs (threadgroups of 128 threads, 512 elements each) over
# n = 1000, so the last program is only partly masked in. The output starts
# as -1 to show the masked tail is not written. Buffers follow the kernel's
# argument order.
# RUN: %run_grid %t.metallib add_kernel 2 128 \
# RUN:   f32:1024:iota 'f32:1024:iota*2' f32:1024:fill=-1 i32:1000 > %t.out
#
# Compare every element with the reference printed by this file:
# RUN: %triton_python %s 1000 > %t.expected
# RUN: diff %t.expected %t.out
#
# The same with n declared a multiple of 16, as Triton's launcher declares it
# when it is: a thread's 4 elements then share one mask, so each access is a
# float4. n = 992 masks out the last 32 elements.
# RUN: %triton_to_ttgir %s add_kernel \
# RUN:   --signature 'x_ptr=*fp32,y_ptr=*fp32,out_ptr=*fp32,n=i32' \
# RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --divisible n --emit msl > %t.vec.metal
# RUN: xcrun -sdk macosx metal -c %t.vec.metal -o %t.vec.air
# RUN: xcrun -sdk macosx metallib %t.vec.air -o %t.vec.metallib
# RUN: %run_grid %t.vec.metallib add_kernel 2 128 \
# RUN:   f32:1024:iota 'f32:1024:iota*2' f32:1024:fill=-1 i32:992 > %t.vec.out
# RUN: %triton_python %s 992 > %t.vec.expected
# RUN: diff %t.vec.expected %t.vec.out

import sys

import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def reference(n, size=1024):
    """Buffers after the run, printed in the runner's format."""
    x = [float(i) for i in range(size)]
    y = [2.0 * i for i in range(size)]
    out = [x[i] + y[i] if i < n else -1.0 for i in range(size)]
    for index, buffer in enumerate((x, y, out)):
        for j, value in enumerate(buffer):
            print(f"arg{index}[{j}] = {value}")


if __name__ == "__main__":
    reference(int(sys.argv[1]))
