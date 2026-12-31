# Checks tl.cumsum and tl.associative_scan on the GPU against torch, for tiles
# whose axis is split in each way that the conversion of tt.scan handles. The
# values are whole numbers with sums below 2**24, so f32 sums are exact in any
# order. The last-nonzero scan is associative but not commutative, so a swap
# of two operands shows.
#
# REQUIRES: apple-triton-plugin, tritonite, mps
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s

import sys

import torch
import triton
import triton.language as tl

import run_kernel


@triton.jit
def last_nonzero(a, b):
    return tl.where(b != 0, b, a)


@triton.jit
def scan_kernel(x_ptr, sum_ptr, last_ptr, ROWS: tl.constexpr, COLS: tl.constexpr,
                AXIS: tl.constexpr):
    pid = tl.program_id(0)
    index = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
    index += pid * ROWS * COLS
    x = tl.load(x_ptr + index)
    tl.store(sum_ptr + index, tl.cumsum(x, axis=AXIS))
    tl.store(last_ptr + index, tl.associative_scan(x, AXIS, last_nonzero))


@triton.jit
def scan_1d_kernel(x_ptr, sum_ptr, last_ptr, SIZE: tl.constexpr):
    index = tl.program_id(0) * SIZE + tl.arange(0, SIZE)
    x = tl.load(x_ptr + index)
    tl.store(sum_ptr + index, tl.cumsum(x, axis=0))
    tl.store(last_ptr + index, tl.associative_scan(x, 0, last_nonzero))


def last_nonzero_reference(x, axis):
    """Gives the last nonzero element up to each position, or 0."""
    shape = [-1 if d == axis else 1 for d in range(x.dim())]
    positions = torch.arange(x.shape[axis]).view(shape).expand(x.shape)
    last = torch.where(x != 0, positions, 0).cummax(axis).values
    return x.gather(axis, last)


def run(label, shape, num_warps, dtype=torch.int32, axis=0):
    """Scans two tiles of `shape`, one in each program, and compares both
    scans with torch."""
    torch.manual_seed(0)
    x = torch.randint(-9, 10, (2, *shape))
    x = torch.where(torch.rand(x.shape) < 0.7, 0, x).to(dtype)
    sums, lasts = (torch.full(x.shape, 99, dtype=dtype, device="mps") for _ in range(2))
    args = (x.to("mps"), sums, lasts)
    if len(shape) == 1:
        scan_1d_kernel[(2,)](*args, SIZE=shape[0], num_warps=num_warps)
    else:
        scan_kernel[(2,)](*args, ROWS=shape[0], COLS=shape[1], AXIS=axis, num_warps=num_warps)
    ok = run_kernel.check(f"{label}, sum", sums, x.cumsum(axis + 1, dtype=dtype))
    return run_kernel.check(f"{label}, last", lasts, last_nonzero_reference(x, axis + 1)) and ok


# The tiles of vLLM's top-k and top-p kernel: 8 SIMD-groups share the axis,
# and each thread holds 8 or 4 separate chunks of 4 elements.
ok = run("8192", (8192,), num_warps=8)
# CHECK: 8192, sum: ok
# CHECK-NEXT: 8192, last: ok
ok &= run("4096", (4096,), num_warps=8)
# CHECK-NEXT: 4096, sum: ok
# CHECK-NEXT: 4096, last: ok
ok &= run("4096 f32", (4096,), num_warps=4, dtype=torch.float32)
# CHECK-NEXT: 4096 f32, sum: ok
# CHECK-NEXT: 4096 f32, last: ok

# One SIMD-group, whose threads hold several chunks.
ok &= run("one SIMD-group", (1024,), num_warps=1)
# CHECK-NEXT: one SIMD-group, sum: ok
# CHECK-NEXT: one SIMD-group, last: ok

# Fewer elements than threads, so several threads hold each element.
ok &= run("repeated", (16,), num_warps=4)
# CHECK-NEXT: repeated, sum: ok
# CHECK-NEXT: repeated, last: ok

# Many scans in one tile, along each axis.
ok &= run("columns", (64, 32), num_warps=4, axis=0)
# CHECK-NEXT: columns, sum: ok
# CHECK-NEXT: columns, last: ok
ok &= run("rows", (64, 32), num_warps=4, axis=1)
# CHECK-NEXT: rows, sum: ok
# CHECK-NEXT: rows, last: ok
ok &= run("long rows", (4, 1024), num_warps=4, axis=1)
# CHECK-NEXT: long rows, sum: ok
# CHECK-NEXT: long rows, last: ok

sys.exit(0 if ok else 1)
