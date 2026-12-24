# Checks that a read of an MPS tensor sees each earlier write to it, when the
# write, the read or both go through a table from pointer_table. A kernel
# that goes through the table does not take the tensor as an argument. Only
# the dispatch just before it, which makes the tensor resident, binds the
# tensor. A stale read would mean that the read ran early.
#
# In round r, a slow kernel writes r into x[:M] after a loop of 20000 steps,
# and the read comes at once. So a read that runs before the write ends
# gives r - 1. x is 64 MB, so PyTorch puts it in a heap apart from the table
# and y, the only other tensors that the kernels take as arguments.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, mps
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s

import sys
import time

import torch
import triton
import triton.language as tl

from triton_applegpu.driver import objc_send, pointer_table


@triton.jit
def _load_ptr(table_ptr):
    return tl.multiple_of(tl.cast(tl.load(table_ptr), tl.pointer_type(tl.int32)), 16)


@triton.jit
def _slow_value(value, n_iter, zero, offs):
    h = offs
    for _ in range(n_iter):
        h = h * 1664525 + 1013904223
    # zero is 0, so this adds 0, but the compiler cannot tell, so the loop
    # stays.
    return value + (h & zero)


@triton.jit
def slow_write_through(table_ptr, value, n_iter, zero, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(_load_ptr(table_ptr) + offs, _slow_value(value, n_iter, zero, offs))


@triton.jit
def slow_write_bound(x_ptr, value, n_iter, zero, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(x_ptr + offs, _slow_value(value, n_iter, zero, offs))


@triton.jit
def copy_bound(src_ptr, dst_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs))


@triton.jit
def copy_through(table_ptr, dst_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst_ptr + offs, tl.load(_load_ptr(table_ptr) + offs))


ROUNDS, N_ITER, M, BLOCK = 20, 20000, 1 << 16, 256
GRID = (M // BLOCK, )
send = objc_send()
heap = lambda t: send(t.untyped_storage().data_ptr(), b"heap")
x = torch.zeros(1 << 24, dtype=torch.int32, device="mps")
y = torch.zeros(M, dtype=torch.int32, device="mps")
table = pointer_table([x], "mps")
if heap(x) in (heap(table), heap(y)):
    sys.exit("x shares a heap with the table or y")
blit_src = torch.ones(16, dtype=torch.int32, device="mps")
blit_dst = torch.zeros(16, dtype=torch.int32, device="mps")


def write_through(r):
    slow_write_through[GRID](table, r, N_ITER, 0, BLOCK=BLOCK)


def write_bound(r):
    slow_write_bound[GRID](x, r, N_ITER, 0, BLOCK=BLOCK)


# A copy between two other tensors is a blit, so torch ends the compute
# encoder, and the read comes in a new encoder.
def blit():
    blit_dst.copy_(blit_src)


def read_bound():
    copy_bound[GRID](x, y, BLOCK=BLOCK)
    return y.amin()


def read_through():
    copy_through[GRID](table, y, BLOCK=BLOCK)
    return y.amin()


def run(label, write, read, read_first=False):
    x.zero_()
    seen = []
    for r in range(1, ROUNDS + 1):
        if read_first:
            seen.append(read())
        write(r)
        if not read_first:
            seen.append(read())
    stale = torch.stack(seen).cpu() != torch.arange(1, ROUNDS + 1, dtype=torch.int32)
    print(f"{label}: {int(stale.sum())} of {ROUNDS} rounds stale")


# The test shows ordering only if the write takes much longer than starting
# the read, which takes microseconds.
write_through(1)
torch.mps.synchronize()
start = time.perf_counter()
for r in range(5):
    write_through(r)
torch.mps.synchronize()
print(f"slow write over 0.5 ms: {(time.perf_counter() - start) / 5 > 0.5e-3}")
# CHECK: slow write over 0.5 ms: True

# A read placed before the write sees the round before, so the count of
# stale rounds can find them.
run("read first", write_through, read_bound, read_first=True)
# CHECK: read first: 20 of 20 rounds stale

# A write through the table, and a read by a kernel that binds x.
run("table write, bound read", write_through, read_bound)
run("table write, blit, bound read", write_through, lambda: (blit(), read_bound())[1])
# CHECK: table write, bound read: 0 of 20 rounds stale
# CHECK: table write, blit, bound read: 0 of 20 rounds stale

# The same, with a torch reduction as the read.
run("table write, torch read", write_through, lambda: x[:M].amin())
run("table write, blit, torch read", write_through, lambda: (blit(), x[:M].amin())[1])
# CHECK: table write, torch read: 0 of 20 rounds stale
# CHECK: table write, blit, torch read: 0 of 20 rounds stale

# A kernel that binds x writes it, and a read goes through the table.
run("bound write, table read", write_bound, read_through)
run("bound write, blit, table read", write_bound, lambda: (blit(), read_through())[1])
# CHECK: bound write, table read: 0 of 20 rounds stale
# CHECK: bound write, blit, table read: 0 of 20 rounds stale

# Both go through the table.
run("table write, table read", write_through, read_through)
run("table write, blit, table read", write_through, lambda: (blit(), read_through())[1])
# CHECK: table write, table read: 0 of 20 rounds stale
# CHECK: table write, blit, table read: 0 of 20 rounds stale
