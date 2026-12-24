# Checks that vLLM's own wrapper, unified_attention, runs on MPS tensors
# through Triton's kernel[grid](...): Triton compiles kernel_unified_attention
# and reduce_segments with the applegpu backend, and the backend's driver
# launches them. Each output matches a torch attention over the same paged
# KV cache.
#
# The test calls the wrapper as TritonAttentionImpl.forward does for
# Qwen3-0.6B, which has no sliding window, soft cap, ALiBi, sinks or FP8:
# - The optional tensors are None, and softcap is the int 0.
# - The FP8 scales are a 1.0 expanded to [sequences, 8 KV heads].
# - The KV cache is one tensor of [blocks, 8 KV heads, 16 slots, 2 x 128],
#   which forward transposes and splits into keys and values. So the values
#   start 128 elements into the storage, and the strides are not those of a
#   contiguous cache.
# - seq_threshold_3D, num_par_softmax_segments and the segment buffers are
#   those of TritonAttentionMetadataBuilder, from vLLM's own constants: 16
#   sequences (128 / 8 KV heads) and 16 segments. The buffers hold 16
#   sequences of 8 tokens, as vLLM allocates them with 7 speculative tokens.
#
# So the wrapper picks the mode by vLLM's own rule: the 3-D mode for at most
# 16 sequences with at most 8 new tokens each, and the 2-D mode otherwise. A
# launch hook prints the kernels of each call: only the 3-D mode launches
# reduce_segments.
#
# Triton turns each None argument into a constant that the compiled kernel
# does not take, and each int equal to 1 too, unless the parameter has a type
# annotation. The driver binds the other arguments by their names.
#
# paged_attention.make_batch, in test/runners/, makes each batch.
# paged_attention.check compares each output with a torch attention in f32,
# within the bound of the kernel's two roundings to bf16. The output and the
# segment buffers start as NaN, so an element that no program stores fails.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, mps, vllm
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s

import sys

import torch
import triton

import paged_attention
import triton_to_ttgir
from paged_attention import HEAD_SIZE, KV_HEADS, Q_HEADS

# vLLM's kernels load only with a Triton backend named "cpu", as the usage
# text of triton_to_ttgir.py says, so this comes before vLLM's import.
triton_to_ttgir.keep_vllm_triton_on()
from vllm.v1.attention.backends.triton_attn import (  # noqa: E402
    MIN_LAUNCH_GRID_SIZE_2D, NUM_PAR_SOFTMAX_SEGMENTS)
from vllm.v1.attention.ops.triton_unified_attention import (  # noqa: E402
    MAX_3D_QUERY_LEN, unified_attention)

SEQ_THRESHOLD_3D = MIN_LAUNCH_GRID_SIZE_2D // KV_HEADS
SEGMENT_ROWS = SEQ_THRESHOLD_3D * MAX_3D_QUERY_LEN

launched = []
triton.knobs.runtime.launch_enter_hook.add(
    lambda metadata: launched.append(metadata.get()["name"]))


def check_batch(label, query_lens, seq_lens):
    """Calls unified_attention on one batch of
    paged_attention.make_batch(query_lens, seq_lens), prints the kernels it
    launched and checks the output."""
    batch = paged_attention.make_batch(query_lens, seq_lens)
    seqs = len(seq_lens)
    query, table, starts, seq_lens_mps = (
        t.to("mps") for t in (batch.query, batch.table, batch.starts, batch.seq_lens))
    # The cache as forward receives it, and forward's transpose and split.
    kv_cache = torch.cat([batch.key_cache, batch.value_cache], dim=-1).transpose(1, 2)
    kv_cache = kv_cache.contiguous().to("mps")
    key_cache, value_cache = kv_cache.transpose(1, 2).split(HEAD_SIZE, dim=-1)
    output = torch.full_like(query, float("nan"))
    scale = torch.tensor(1.0, device="mps").expand(seqs, KV_HEADS)
    launched.clear()
    unified_attention(
        q=query, k=key_cache, v=value_cache, out=output, cu_seqlens_q=starts,
        max_seqlen_q=max(query_lens), seqused_k=seq_lens_mps, max_seqlen_k=max(seq_lens),
        softmax_scale=paged_attention.SCALE, causal=True, alibi_slopes=None,
        use_alibi_sqrt=False, window_size=(-1, -1), block_table=table, softcap=0,
        q_descale=None, k_descale=scale, v_descale=scale,
        seq_threshold_3D=SEQ_THRESHOLD_3D, num_par_softmax_segments=NUM_PAR_SOFTMAX_SEGMENTS,
        softmax_segm_output=torch.full(
            (SEGMENT_ROWS, Q_HEADS, NUM_PAR_SOFTMAX_SEGMENTS, HEAD_SIZE), float("nan"),
            device="mps"),
        softmax_segm_max=torch.full((SEGMENT_ROWS, Q_HEADS, NUM_PAR_SOFTMAX_SEGMENTS),
                                    float("nan"), device="mps"),
        softmax_segm_expsum=torch.full((SEGMENT_ROWS, Q_HEADS, NUM_PAR_SOFTMAX_SEGMENTS),
                                       float("nan"), device="mps"),
        sinks=None, output_scale=None, mm_prefix_range=None, rswa_prefix_lens=None,
        rswa_window=None, chunk_lookback=-1, use_td=False,
        mm_prefix_clamp_sliding_window=False)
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
