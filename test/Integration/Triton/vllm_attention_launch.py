# Checks the sizes that the platform gives vLLM's Triton attention. A batch
# with one new token in each sequence gets programs of 8 query rows (4 tokens
# of 2 query heads), and any other batch keeps vLLM's launch. Each output
# matches a torch attention over the same paged KV cache, within the bound of
# the kernel's two roundings to bf16 (paged_attention.check).
#
# REQUIRES: apple-triton-plugin, tritonite, vllm, mps, vllm-tritonite
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     VLLM_PLUGINS=tritonite %triton_python %s | FileCheck %s

import sys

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

# A prefill, and several new tokens in each sequence, keep vLLM's launch.
passed &= check_batch("prefill", [37, 16, 5], [37, 16, 5])
# CHECK-NEXT: prefill:
# CHECK-NEXT: kernel_unified_attention[10, 8] BLOCK_M=16 BLOCK_Q=8 TILE_SIZE=32 NUM_SEGMENTS_PER_SEQ=1
# CHECK-NEXT: prefill: ok
# CHECK-NEXT: prefill: RMS error {{[0-9.]+}} times
passed &= check_batch("3-D multi-token", [8, 3, 5], [37, 300, 5])
# CHECK-NEXT: 3-D multi-token:
# CHECK-NEXT: kernel_unified_attention[5, 8, 16] BLOCK_M=16 BLOCK_Q=8 TILE_SIZE=16 NUM_SEGMENTS_PER_SEQ=16
# CHECK-NEXT: reduce_segments[16, 16] BLOCK_Q=8 TILE_SIZE=16 NUM_SEGMENTS_PER_SEQ=16
# CHECK-NEXT: 3-D multi-token: ok
# CHECK-NEXT: 3-D multi-token: RMS error {{[0-9.]+}} times


def changes(dtype=torch.bfloat16, heads=2, head_size=128, use_td=False):
    """Returns what decode_launch changes for one new token in each of 8
    sequences, with `heads` query heads per KV head."""
    query = torch.empty(8, 8 * heads, head_size, dtype=dtype)
    return attention.decode_launch(dict(
        query_ptr=query, key_cache_ptr=query, num_seqs=8, num_queries_per_kv=heads,
        HEAD_SIZE_PADDED=head_size, NUM_SEGMENTS_PER_SEQ=16, USE_TD=use_td))


# 8 rows hold the 8 query heads of one KV head for one token, but not 16.
print("8 query heads per KV head: BLOCK_Q", changes(heads=8)["BLOCK_Q"])
# CHECK-NEXT: 8 query heads per KV head: BLOCK_Q 1
print("16 query heads per KV head:", changes(heads=16))
# CHECK-NEXT: 16 query heads per KV head: {}
# Tiles of f32, or of larger heads, need more than 32 KB of threadgroup memory.
print("f32:", changes(dtype=torch.float32))
# CHECK-NEXT: f32: {}
print("head size 256:", changes(head_size=256))
# CHECK-NEXT: head size 256: {}
# With tensor descriptors, a tile must fit in a KV block of 16 tokens.
print("tensor descriptors:", changes(use_td=True))
# CHECK-NEXT: tensor descriptors: {}

sys.exit(0 if passed else 1)
