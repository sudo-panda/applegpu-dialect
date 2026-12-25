# Checks, on the GPU, a Triton kernel whose per-thread IR canonicalize
# changes: it stores one loaded value x into every element of the output.
# REQUIRES: apple-triton-plugin
# RUN: %triton_to_ttgir %s fill_kernel \
# RUN:   --signature 'x_ptr=*fp32,out_ptr=*fp32' \
# RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
# RUN:   --emit msl > %t.metal
#
# convert_triton_to_applegpu builds each thread's float4 from four copies of
# x, and canonicalize turns them into vector.broadcast, which prints as
# float4(x).
# RUN: FileCheck %s < %t.metal
# CHECK: float4 [[V:v[0-9]+]] = float4(v{{[0-9]+}});
# CHECK-NEXT: *(device float4*)v{{[0-9]+}} = [[V]];
#
# The conversion makes a pointer for each of the 4 elements, and canonicalize
# removes the 3 that the store does not read. -Werror fails if one is left.
# RUN: xcrun -sdk macosx metal -Werror=unused-variable -c %t.metal -o %t.air
# RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
#
# 2 programs of 512 elements, with x = 2.5. The output starts as -1, so an
# element that is not written shows.
# RUN: %run_grid %t.metallib fill_kernel 2 128 \
# RUN:   f32:1:fill=2.5 f32:1024:fill=-1 > %t.out
# RUN: %triton_python %s > %t.expected
# RUN: diff %t.expected %t.out

import triton
import triton.language as tl


@triton.jit
def fill_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    x = tl.load(x_ptr)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.full([BLOCK], x, tl.float32))


def reference(size=1024):
    """Prints the buffers after the run, as run-grid prints them."""
    for index, buffer in enumerate(([2.5], [2.5] * size)):
        for j, value in enumerate(buffer):
            print(f"arg{index}[{j}] = {value}")


if __name__ == "__main__":
    reference()
