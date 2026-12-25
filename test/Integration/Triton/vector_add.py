# Checks, on the GPU, vector add compiled in Triton's process: Triton's passes,
# then the plugin's convert_triton_to_applegpu and apple_emit_msl. coalesce
# gives each thread 4 adjacent elements. Every sum is a whole number below
# 2^24, so exact in f32.
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s add_kernel \
# RUN:   --signature 'x_ptr=*fp32,y_ptr=*fp32,out_ptr=*fp32,n=i32' \
# RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit msl > %t.metal
# RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# 2 programs of 512 elements over n = 1000, so the last program is partly
# masked. The output starts as -1, so a write past n shows.
# RUN: %run_grid %t.metallib add_kernel 2 128 \
# RUN:   f32:1024:iota 'f32:1024:iota*2' f32:1024:fill=-1 i32:1000 > %t.out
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
    """Prints the buffers after the run, as run-grid prints them."""
    x = [float(i) for i in range(size)]
    y = [2.0 * i for i in range(size)]
    out = [x[i] + y[i] if i < n else -1.0 for i in range(size)]
    for index, buffer in enumerate((x, y, out)):
        for j, value in enumerate(buffer):
            print(f"arg{index}[{j}] = {value}")


if __name__ == "__main__":
    reference(int(sys.argv[1]))
