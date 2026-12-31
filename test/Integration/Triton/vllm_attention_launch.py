# Checks the sizes that the platform gives vLLM's Triton attention. A batch
# with one new token in each sequence gets programs of 8 query rows (4 tokens
# of 2 query heads). A batch with many new tokens gets 32 rows (16 tokens), and
# any other batch keeps vLLM's launch. Each output matches a torch attention
# over the same paged KV cache, within the bound of the kernel's two roundings
# to bf16 (paged_attention.check). In vLLM's batch-invariant mode, a decoding
# sequence gives the same bits alone and beside a prompt, as the mode promises.
#
# REQUIRES: apple-triton-plugin, tritonite, vllm, mps, vllm-tritonite
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     VLLM_PLUGINS=tritonite %triton_python %s | FileCheck %s

import sys
import types

import torch
from vllm.v1.attention.ops import triton_unified_attention

import paged_attention
from tritonite.vllm_plugin import attention


class PrintedKernel:
    """Prints the grid and the sizes of each launch of `kernel`."""

    def __init__(self, name, kernel):
        self.name, self.kernel = name, kernel

    def __getitem__(self, grid):
        def launch(**arguments):
            sizes = [f"{name}={arguments[name]}" for name in
                     ("BLOCK_M", "BLOCK_Q", "TILE_SIZE", "NUM_SEGMENTS_PER_SEQ")
                     if name in arguments]
            print(f"  {self.name}{list(grid)}", *sizes)
            return self.kernel[grid](**arguments)
        return launch


for name in ("kernel_unified_attention", "reduce_segments"):
    kernel = getattr(triton_unified_attention, name)
    setattr(triton_unified_attention, name, PrintedKernel(name, kernel))
attention.install()
# The runner installs again for each engine in a process, which must not
# change a launch twice.
attention.install()


def check_batch(label, query_lens, seq_lens):
    """Runs one batch of paged_attention.make_batch(query_lens, seq_lens), and
    checks it."""
    print(f"{label}:")
    batch = paged_attention.make_batch(query_lens, seq_lens)
    return paged_attention.check(label, paged_attention.launch(batch, query_lens, seq_lens), batch)


passed = True

# Decode of 5 sequences, in the 3-D mode. 5 // 4 + 5 = 6 query blocks. A
# sequence of 1 token fills one of its 4 segments, 100 tokens fill all 4 with
# one tile of 32 each, and 513 fill 4 with 5 tiles each, the last partly.
passed &= check_batch("3-D decode", [1] * 5, [1, 17, 64, 100, 513])
# CHECK: 3-D decode:
# CHECK-NEXT: kernel_unified_attention[6, 8, 4] BLOCK_M=8 BLOCK_Q=4 TILE_SIZE=32 NUM_SEGMENTS_PER_SEQ=4
# CHECK-NEXT: reduce_segments[5, 16] BLOCK_Q=4 TILE_SIZE=32 NUM_SEGMENTS_PER_SEQ=4
# CHECK-NEXT: 3-D decode: ok
# CHECK-NEXT: 3-D decode: RMS error {{[0-9.]+}} times

# Decode of one sequence, for which Triton compiles num_seqs = 1 as a constant.
passed &= check_batch("one sequence", [1], [300])
# CHECK-NEXT: one sequence:
# CHECK-NEXT: kernel_unified_attention[1, 8, 4] BLOCK_M=8 BLOCK_Q=4 TILE_SIZE=32 NUM_SEGMENTS_PER_SEQ=4
# CHECK-NEXT: reduce_segments[1, 16] BLOCK_Q=4 TILE_SIZE=32 NUM_SEGMENTS_PER_SEQ=4
# CHECK-NEXT: one sequence: ok
# CHECK-NEXT: one sequence: RMS error {{[0-9.]+}} times

# Decode of 17 sequences, one more than vLLM's 3-D mode takes. The 2-D mode
# has one segment.
passed &= check_batch("2-D decode", [1] * 17, [1, 17, 64, 100, 513] + list(range(4, 16)))
# CHECK-NEXT: 2-D decode:
# CHECK-NEXT: kernel_unified_attention[21, 8] BLOCK_M=8 BLOCK_Q=4 TILE_SIZE=32 NUM_SEGMENTS_PER_SEQ=1
# CHECK-NEXT: 2-D decode: ok
# CHECK-NEXT: 2-D decode: RMS error {{[0-9.]+}} times

# The 2-D mode launches no reduce_segments, so the next launch of it belongs to
# another attention kernel and must keep its sizes.
stand_in = triton_unified_attention.reduce_segments
real, stand_in.kernel = stand_in.kernel, {(17, 16): lambda **sizes: print("other reduce:", sizes)}
stand_in[(17, 16)](BLOCK_Q=8, TILE_SIZE=16, NUM_SEGMENTS_PER_SEQ=16)
stand_in.kernel = real
# CHECK-NEXT: other reduce: {'BLOCK_Q': 8, 'TILE_SIZE': 16, 'NUM_SEGMENTS_PER_SEQ': 16}

# Two prompts and a decoding sequence. 371 // 16 + 3 = 26 query blocks. The new
# tokens end inside a program (300 = 18 * 16 + 12) and inside a KV tile.
passed &= check_batch("prefill", [300, 70, 1], [300, 70, 333])
# CHECK-NEXT: prefill:
# CHECK-NEXT: kernel_unified_attention[26, 8] BLOCK_M=32 BLOCK_Q=16 TILE_SIZE=16 NUM_SEGMENTS_PER_SEQ=1
# CHECK-NEXT: prefill: ok
# CHECK-NEXT: prefill: RMS error {{[0-9.]+}} times

# The rest of one prompt, after 270 cached tokens.
passed &= check_batch("one prompt", [130], [400])
# CHECK-NEXT: one prompt:
# CHECK-NEXT: kernel_unified_attention[9, 8] BLOCK_M=32 BLOCK_Q=16 TILE_SIZE=16 NUM_SEGMENTS_PER_SEQ=1
# CHECK-NEXT: one prompt: ok
# CHECK-NEXT: one prompt: RMS error {{[0-9.]+}} times

# Short prompts, and several new tokens in each sequence, keep vLLM's launch.
passed &= check_batch("short prompts", [37, 16, 5], [37, 16, 5])
# CHECK-NEXT: short prompts:
# CHECK-NEXT: kernel_unified_attention[10, 8] BLOCK_M=16 BLOCK_Q=8 TILE_SIZE=32 NUM_SEGMENTS_PER_SEQ=1
# CHECK-NEXT: short prompts: ok
# CHECK-NEXT: short prompts: RMS error {{[0-9.]+}} times
passed &= check_batch("3-D multi-token", [8, 3, 5], [37, 300, 5])
# CHECK-NEXT: 3-D multi-token:
# CHECK-NEXT: kernel_unified_attention[5, 8, 16] BLOCK_M=16 BLOCK_Q=8 TILE_SIZE=16 NUM_SEGMENTS_PER_SEQ=16
# CHECK-NEXT: reduce_segments[16, 16] BLOCK_Q=8 TILE_SIZE=16 NUM_SEGMENTS_PER_SEQ=16
# CHECK-NEXT: 3-D multi-token: ok
# CHECK-NEXT: 3-D multi-token: RMS error {{[0-9.]+}} times

# In batch-invariant mode, the output of a sequence must not depend on the
# rest of its batch. Alone, the sequence gets programs of 8 rows, and beside a
# prompt vLLM's 16. The bits match because both have KV tiles of 32 tokens.
triton_unified_attention.is_batch_invariant = True
print("batch-invariant decode:")
mixed = paged_attention.make_batch([1, 20], [333, 40])
alone = types.SimpleNamespace(
    query=mixed.query[:1], key_cache=mixed.key_cache, value_cache=mixed.value_cache,
    table=mixed.table[:1], starts=mixed.starts[:2], seq_lens=mixed.seq_lens[:1])
outputs = [paged_attention.launch(alone, [1], [333]).cpu(),
           paged_attention.launch(mixed, [1, 20], [333, 40]).cpu()[:1]]
triton_unified_attention.is_batch_invariant = False
same = torch.equal(*outputs)
print("same bits:", same)
passed &= same
# CHECK-NEXT: batch-invariant decode:
# CHECK-NEXT: kernel_unified_attention[1, 8] BLOCK_M=8 BLOCK_Q=4 TILE_SIZE=32 NUM_SEGMENTS_PER_SEQ=1
# CHECK-NEXT: kernel_unified_attention[4, 8] BLOCK_M=16 BLOCK_Q=8 TILE_SIZE=32 NUM_SEGMENTS_PER_SEQ=1
# CHECK-NEXT: same bits: True


def changes(tokens=8, dtype=torch.bfloat16, heads=2, head_size=128, use_td=False):
    """Returns what launch_sizes changes for `tokens` new tokens in 8
    sequences, with `heads` query heads per KV head. More than 64 tokens give
    the 2-D mode, as in vLLM."""
    query = torch.empty(tokens, 8 * heads, head_size, dtype=dtype)
    return attention.launch_sizes(dict(
        query_ptr=query, key_cache_ptr=query, num_seqs=8, num_queries_per_kv=heads,
        HEAD_SIZE_PADDED=head_size, NUM_SEGMENTS_PER_SEQ=16, USE_TD=use_td,
        IS_3D=tokens <= 64))


# 8 rows hold the 8 query heads of one KV head for one token, but not 16.
print("8 query heads per KV head: BLOCK_Q", changes(heads=8)["BLOCK_Q"])
# CHECK-NEXT: 8 query heads per KV head: BLOCK_Q 1
print("16 query heads per KV head:", changes(heads=16))
# CHECK-NEXT: 16 query heads per KV head: {}
# 8 sequences must fill 32 programs of 16 tokens, 512 in all.
print("511 tokens:", changes(tokens=511))
# CHECK-NEXT: 511 tokens: {}
print("512 tokens:", changes(tokens=512))
# CHECK-NEXT: 512 tokens: {'BLOCK_M': 32, 'BLOCK_Q': 16, 'TILE_SIZE': 16}
# 32 rows hold 10 tokens of 3 query heads, but not one of 64 query heads.
print("3 query heads per KV head: BLOCK_Q", changes(tokens=512, heads=3)["BLOCK_Q"])
# CHECK-NEXT: 3 query heads per KV head: BLOCK_Q 10
print("64 query heads per KV head:", changes(tokens=512, heads=64))
# CHECK-NEXT: 64 query heads per KV head: {}
# In the 3-D mode, the segments keep vLLM's sizes even when 64 tokens of 16
# query heads fill 32 programs.
print("3-D mode:", changes(tokens=64, heads=16))
# CHECK-NEXT: 3-D mode: {}
# The mean of a batch must not pick the sizes when VLLM_BATCH_INVARIANT is 1.
triton_unified_attention.is_batch_invariant = True
print("batch-invariant mode:", changes(tokens=512))
triton_unified_attention.is_batch_invariant = False
# CHECK-NEXT: batch-invariant mode: {}

# Tiles of f32, or of larger heads, need more than 32 KB of threadgroup memory.
print("f32:", changes(dtype=torch.float32), changes(tokens=512, dtype=torch.float32))
# CHECK-NEXT: f32: {} {}
print("head size 256:", changes(head_size=256), changes(tokens=512, head_size=256))
# CHECK-NEXT: head size 256: {} {}
# With tensor descriptors, a tile must fit in a KV block of 16 tokens.
print("tensor descriptors:", changes(use_td=True), changes(tokens=512, use_td=True))
# CHECK-NEXT: tensor descriptors: {} {}

sys.exit(0 if passed else 1)
