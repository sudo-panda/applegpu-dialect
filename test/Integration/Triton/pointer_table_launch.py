# Checks, on the GPU, that a kernel launched through Triton's own
# kernel[grid](...) reads and writes two MPS tensors that are not its
# arguments, through a uint64 table of their GPU addresses from pointer_table.
# It loads each address as vLLM's _load_ptr does. Program (t, j) replaces
# block j of tensor t with x * 3 + t, exact in int32, as in torch.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, mps
# RUN: rm -rf %t
#
# Metal's API validation (MTL_DEBUG_LAYER=1) stops the process when a buffer
# slot has no buffer, or a buffer bound at its end. Each launch binds the
# tensors of its table to make them resident, so it must skip empty ones.
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     MTL_DEBUG_LAYER=1 %triton_python %s | FileCheck %s

import sys

import torch
import triton
import triton.language as tl

import run_kernel
from triton_applegpu.driver import pointer_table


@triton.jit
def _load_ptr(ptr_to_ptr, elem_dtype):
    ptr = tl.load(ptr_to_ptr)
    ptr = tl.cast(ptr, tl.pointer_type(elem_dtype))
    return tl.multiple_of(ptr, 16)


@triton.jit
def table_kernel(table_ptr, n, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    ptr = _load_ptr(table_ptr + t, tl.int32)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(ptr + offs, mask=mask)
    tl.store(ptr + offs, x * 3 + t, mask=mask)


# 4 blocks of 256 cover n = 1000, so the last block is partly masked. The
# second tensor is a view 16 elements (64 bytes) into a tensor of -1, so its
# address needs the storage offset, and the -1 around it must stay.
N, BLOCK, OFFSET = 1000, 256, 16
first = torch.randint(-2**20, 2**20, (N, ), dtype=torch.int32)
second = torch.randint(-2**20, 2**20, (N, ), dtype=torch.int32)
first_mps = first.to("mps")
around = torch.full((N + 2 * OFFSET, ), -1, dtype=torch.int32, device="mps")
around[OFFSET:OFFSET + N] = second.to("mps")
view = around[OFFSET:OFFSET + N]
table = pointer_table([first_mps, view], "mps")
table_kernel[(2, triton.cdiv(N, BLOCK))](table, N, BLOCK=BLOCK)

expected_around = torch.full((N + 2 * OFFSET, ), -1, dtype=torch.int32)
expected_around[OFFSET:OFFSET + N] = second * 3 + 1
passed = run_kernel.check("first tensor", first_mps, first * 3)
passed &= run_kernel.check("view at an offset", around, expected_around)
# CHECK: first tensor: ok
# CHECK-NEXT: view at an offset: ok

# A table that also holds the two kinds of empty tensor: one with no storage,
# which PyTorch binds with no buffer, and the empty end of `around`, which
# PyTorch binds at the end of its buffer. Only program row 0 runs, so the
# kernel writes only through the first entry, and multiplies it by 3 again.
empty_table = pointer_table([first_mps, torch.empty(0, dtype=torch.int32, device="mps"),
                             around[N + 2 * OFFSET:]], "mps")
table_kernel[(1, triton.cdiv(N, BLOCK))](empty_table, N, BLOCK=BLOCK)
passed &= run_kernel.check("table with empty tensors", first_mps, first * 9)
# CHECK-NEXT: table with empty tensors: ok
sys.exit(0 if passed else 1)
