# Checks, on the GPU, that a kernel launched through Triton's own
# kernel[grid](...) reads and writes MPS tensors through a uint64 table of
# their GPU addresses, which gpu_address gives. The kernel loads each
# address as vLLM's _load_ptr does: tt.int_to_ptr to an int32 pointer, with
# tl.multiple_of(ptr, 16).
#
# Program (t, j) replaces block j of tensor t with x * 3 + t, which int32
# computes exactly, as torch does. Neither tensor is a kernel argument. The
# second is a view 16 elements (64 bytes) into a tensor of -1, so its address
# needs the storage offset, and the -1 around it must stay.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, mps
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s
# CHECK: first tensor: ok
# CHECK-NEXT: view at an offset: ok

import sys

import torch
import triton
import triton.language as tl

import run_kernel
from triton_applegpu.driver import gpu_address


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


# 4 blocks of 256 cover n = 1000, so the last block is partly masked.
N, BLOCK, OFFSET = 1000, 256, 16
first = torch.randint(-2**20, 2**20, (N, ), dtype=torch.int32)
second = torch.randint(-2**20, 2**20, (N, ), dtype=torch.int32)
first_mps = first.to("mps")
around = torch.full((N + 2 * OFFSET, ), -1, dtype=torch.int32, device="mps")
around[OFFSET:OFFSET + N] = second.to("mps")
view = around[OFFSET:OFFSET + N]
table = torch.tensor([gpu_address(first_mps), gpu_address(view)], dtype=torch.uint64,
                     device="mps")
table_kernel[(2, triton.cdiv(N, BLOCK))](table, N, BLOCK=BLOCK)

expected_around = torch.full((N + 2 * OFFSET, ), -1, dtype=torch.int32)
expected_around[OFFSET:OFFSET + N] = second * 3 + 1
passed = run_kernel.check("first tensor", first_mps, first * 3)
passed &= run_kernel.check("view at an offset", around, expected_around)
sys.exit(0 if passed else 1)
