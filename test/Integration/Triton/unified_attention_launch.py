# Checks that vLLM's own wrapper, unified_attention, runs on MPS tensors
# through Triton's kernel[grid](...), with kernel_unified_attention and
# reduce_segments compiled by Tritonite. Each output matches a torch
# attention over the same paged KV cache, within the bound of the kernel's two
# roundings to bf16 (paged_attention.check).
#
# REQUIRES: apple-triton-plugin, tritonite, mps, vllm
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s

import sys

import triton

import paged_attention

# Records the kernels of each call. The wrapper picks the 3-D mode, which also
# launches reduce_segments, for at most 16 sequences with at most 8 new tokens
# each, and the 2-D mode otherwise.
launched = []
triton.knobs.runtime.launch_enter_hook.add(
    lambda metadata: launched.append(metadata.get()["name"]))


def check_batch(label, query_lens, seq_lens):
    """Calls unified_attention on one batch of
    paged_attention.make_batch(query_lens, seq_lens), prints the kernels it
    launched and checks the output."""
    batch = paged_attention.make_batch(query_lens, seq_lens)
    launched.clear()
    output = paged_attention.launch(batch, query_lens, seq_lens)
    print(f"{label}: launched {', '.join(launched)}")
    return paged_attention.check(label, output, batch)


passed = True

# Prefill of three prompts. More than 8 new tokens in a sequence give the
# 2-D mode.
passed &= check_batch("prefill", [37, 16, 5], [37, 16, 5])
# CHECK: prefill: launched kernel_unified_attention
# CHECK-NEXT: prefill: ok
# CHECK-NEXT: prefill: RMS error {{[0-9.]+}} times

# Decode of 17 sequences, one more than the 3-D mode takes, so the 2-D mode.
# Their lengths: 1 token, 17 (a second KV block), 64 (two tiles of 32), 100,
# 513 (17 tiles, the last with 1 token), and 4 to 15.
passed &= check_batch("2-D decode", [1] * 17, [1, 17, 64, 100, 513] + list(range(4, 16)))
# CHECK-NEXT: 2-D decode: launched kernel_unified_attention
# CHECK-NEXT: 2-D decode: ok
# CHECK-NEXT: 2-D decode: RMS error {{[0-9.]+}} times

# Chunked prefill, decode and a prompt in one batch, in the 2-D mode: 20 new
# tokens after 30 cached ones, 1 after 32, and a prompt of 9.
passed &= check_batch("mixed", [20, 1, 9], [50, 33, 9])
# CHECK-NEXT: mixed: launched kernel_unified_attention
# CHECK-NEXT: mixed: ok
# CHECK-NEXT: mixed: RMS error {{[0-9.]+}} times

# Decode of 5 sequences, in the 3-D mode.
passed &= check_batch("3-D decode", [1] * 5, [1, 17, 64, 100, 513])
# CHECK-NEXT: 3-D decode: launched kernel_unified_attention, reduce_segments
# CHECK-NEXT: 3-D decode: ok
# CHECK-NEXT: 3-D decode: RMS error {{[0-9.]+}} times

# Up to 8 new tokens in each sequence, as when vLLM checks speculative
# tokens, in the 3-D mode.
passed &= check_batch("3-D multi-token", [8, 3, 5], [37, 300, 5])
# CHECK-NEXT: 3-D multi-token: launched kernel_unified_attention, reduce_segments
# CHECK-NEXT: 3-D multi-token: ok
# CHECK-NEXT: 3-D multi-token: RMS error {{[0-9.]+}} times

# Decode of one sequence, in the 3-D mode. num_seqs is 1, so Triton compiles
# a variant of each kernel. reduce_segments's variant does not take num_seqs,
# since the parameter has no annotation. kernel_unified_attention declares it
# tl.int32, so its variant still takes it.
passed &= check_batch("one sequence", [1], [300])
# CHECK-NEXT: one sequence: launched kernel_unified_attention, reduce_segments
# CHECK-NEXT: one sequence: ok
# CHECK-NEXT: one sequence: RMS error {{[0-9.]+}} times

sys.exit(0 if passed else 1)
