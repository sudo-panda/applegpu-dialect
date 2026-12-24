# Checks, on the GPU, that Triton's atomics launched through Triton's own
# kernel[grid](...) give torch's results, with the default order (acq_rel at
# gpu scope) unless a case says otherwise.
#
# Every result is exact: the atomics are on integers, or add small integers
# in float32, whose sums are exact in any order. Each kernel runs in many
# programs, so many threads update one place at the same time.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, mps
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s
# CHECK: histogram: ok
# CHECK-NEXT: histogram, 8 threads per element: ok
# CHECK-NEXT: bit mask: ok
# CHECK-NEXT: max: ok
# CHECK-NEXT: min: ok
# CHECK-NEXT: fadd: ok
# CHECK-NEXT: one add per program: ok
# CHECK-NEXT: old values: ok
# CHECK-NEXT: counters after old values: ok

import sys

import torch
import triton
import triton.language as tl

import run_kernel

torch.manual_seed(0)
ok = True


# A masked tl.atomic_add of 1 to the bin of each value. With 5 bins, about a
# fifth of all threads hit each bin.
@triton.jit
def histogram_kernel(values_ptr, hist_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    bins = tl.load(values_ptr + offs, mask=mask)
    tl.atomic_add(hist_ptr + bins, 1, mask=mask)


# 10000 values, so the last program's mask is partly off. BLOCK is the
# number of threads, so each thread holds one element. Integer atomics get
# one element per thread from coalesce, so a larger BLOCK would move the
# pointers between layouts, which the plugin does not convert.
values = torch.randint(0, 5, (10000,), dtype=torch.int32)
hist = torch.zeros(5, dtype=torch.int32, device="mps")
histogram_kernel[(triton.cdiv(10000, 128),)](values.to("mps"), hist, 10000, BLOCK=128)
expected = torch.bincount(values, minlength=5).to(torch.int32)
ok &= run_kernel.check("histogram", hist, expected)

# 16 elements in 128 threads: each element is in 8 threads (2 lanes of each
# of 4 SIMD-groups), and only one of them may add.
hist.zero_()
histogram_kernel[(triton.cdiv(10000, 16),)](values.to("mps"), hist, 10000, BLOCK=16)
ok &= run_kernel.check("histogram, 8 threads per element", hist, expected)


# The bit mask of vLLM's _bincount_kernel: for each token, tl.atomic_or sets
# bit (token % 32) of word (token // 32).
@triton.jit
def bit_mask_kernel(tokens_ptr, words_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tokens = tl.load(tokens_ptr + offs, mask=mask)
    bit = tl.full((BLOCK,), 1, tl.int32) << (tokens % 32)
    tl.atomic_or(words_ptr + tokens // 32, bit, mask=mask)


# 3000 tokens from a vocabulary of 1000, so tokens repeat and bit 31 (the
# sign bit) is set in some words.
tokens = torch.randint(0, 1000, (3000,), dtype=torch.int32)
words = torch.zeros(32, dtype=torch.int32, device="mps")
bit_mask_kernel[(triton.cdiv(3000, 128),)](tokens.to("mps"), words, 3000, BLOCK=128)
expected = torch.zeros(32, dtype=torch.int64)
for token in tokens.unique().tolist():
    expected[token // 32] |= 1 << (token % 32)
expected = torch.where(expected >= 2**31, expected - 2**32, expected).to(torch.int32)
ok &= run_kernel.check("bit mask", words, expected)


# Signed tl.atomic_max and tl.atomic_min of each value into slot
# (index % 8). The values include negatives, which an unsigned comparison
# would order wrongly. The max is relaxed, and the min has cta scope.
@triton.jit
def max_min_kernel(values_ptr, max_ptr, min_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(values_ptr + offs, mask=mask)
    tl.atomic_max(max_ptr + offs % 8, v, mask=mask, sem="relaxed")
    tl.atomic_min(min_ptr + offs % 8, v, mask=mask, scope="cta")


values = torch.randint(-(2**31), 2**31 - 1, (5000,), dtype=torch.int32)
maxima = torch.full((8,), -(2**31), dtype=torch.int32, device="mps")
minima = torch.full((8,), 2**31 - 1, dtype=torch.int32, device="mps")
max_min_kernel[(triton.cdiv(5000, 256),)](values.to("mps"), maxima, minima, 5000, BLOCK=256)
slots = torch.arange(5000) % 8
ok &= run_kernel.check("max", maxima, torch.full((8,), -(2**31), dtype=torch.int32)
                       .scatter_reduce(0, slots, values, "amax"))
ok &= run_kernel.check("min", minima, torch.full((8,), 2**31 - 1, dtype=torch.int32)
                       .scatter_reduce(0, slots, values, "amin"))


# tl.atomic_add of float32 values into slot (index % 8). Float atomics get 4
# elements per thread from coalesce, so each thread makes 4 scalar atomics
# for each group of 4 adjacent elements.
@triton.jit
def fadd_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.atomic_add(out_ptr + offs % 8, x, mask=mask)


x = torch.randint(-4, 5, (20000,)).to(torch.float32)
out = torch.zeros(8, dtype=torch.float32, device="mps")
fadd_kernel[(triton.cdiv(20000, 1024),)](x.to("mps"), out, 20000, BLOCK=1024)
expected = torch.zeros(8).scatter_add(0, torch.arange(20000) % 8, x)
ok &= run_kernel.check("fadd", out, expected)


# A scalar tl.atomic_add, which every thread of a program holds: only one
# thread of each program may add, so the count is the number of programs.
@triton.jit
def count_kernel(count_ptr):
    tl.atomic_add(count_ptr, 1)


count = torch.zeros(1, dtype=torch.int32, device="mps")
count_kernel[(1000,)](count)
ok &= run_kernel.check("one add per program", count, torch.tensor([1000], dtype=torch.int32))


# The old values that tl.atomic_add returns. Each of 50 programs adds 1 to
# the same 1000 counters, and stores each counter's old value in its own row.
# Each add returns a distinct old value, so each column holds 0 to 49 in
# some order. The 1024 elements are in 128 threads, 8 in each, with no
# element in two threads.
@triton.jit
def old_values_kernel(counters_ptr, olds_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    old = tl.atomic_add(counters_ptr + offs, 1, mask=mask)
    tl.store(olds_ptr + tl.program_id(0) * n + offs, old, mask=mask)


counters = torch.zeros(1000, dtype=torch.int32, device="mps")
olds = torch.full((50, 1000), -1, dtype=torch.int32, device="mps")
old_values_kernel[(50,)](counters, olds, 1000, BLOCK=1024)
ok &= run_kernel.check("old values", olds.cpu().sort(dim=0).values,
                       torch.arange(50, dtype=torch.int32)[:, None].expand(50, 1000))
ok &= run_kernel.check("counters after old values", counters,
                       torch.full((1000,), 50, dtype=torch.int32))

sys.exit(0 if ok else 1)
