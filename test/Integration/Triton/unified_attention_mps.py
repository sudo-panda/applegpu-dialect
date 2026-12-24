# Checks that vLLM's Triton attention, kernel_unified_attention, runs on MPS
# tensors through test/runners/run_kernel.py in both of its modes, and matches
# a torch attention over the same paged KV cache within the kernel's rounding.
#
# The constants are the ones vLLM's unified_attention picks for Qwen3-0.6B:
# bf16, head size 128, 16 query heads and 8 KV heads, KV blocks of 16 tokens,
# causal masks and BLOCK_M = 16 query rows (8 tokens of 2 query heads each).
# Each stride here is a multiple of 16, and the kernels are compiled for that
# (`divisible`), as Triton's launcher does for vLLM.
#
# The 2-D mode runs one program for each query block and KV head, over KV
# tiles of 32 tokens. Its grid is vLLM's: (tokens // 8 + sequences, 8 KV
# heads). This counts more programs than query blocks, and the extra ones
# return early.
#
# The 3-D mode splits each sequence into at most 16 segments of whole KV
# tiles of 16 tokens. The third grid size, 16, gives one program to each
# segment. Each program stores its segment's unnormalized f32 output, softmax
# maximum and sum of exponentials. A second kernel, reduce_segments, combines
# the segments of each token and query head into the output, with the grid
# (tokens, 16 query heads). vLLM picks this mode for batches of at most 16
# sequences (128 / 8 KV heads), with at most 8 new tokens in each sequence.
#
# The reference computes in f32 from the same bf16 inputs, with keys and
# values gathered through the block table. Both modes round to bf16 twice:
# the softmax weight w_j of each key j before the P.V dot, and the output.
# Each rounding has a relative error of at most 2^-8. So each output element
# is within 2^-8 * (sum of w_j * |V_j| + |reference|) of the reference, where
# V_j is the same element of key j's value. The f32 sums and exp add far
# smaller errors, so the check allows 1.1 times this bound. The output and
# the segment outputs start as NaN, so an element that no program stores
# fails.
#
# Each batch also prints its RMS (root mean square) error divided by the RMS
# error of the exact answer rounded to bf16, the best that a bf16 output can
# do. No CHECK line tests this ratio; it shows how much the kernel's roundings
# add.
#
# REQUIRES: apple-triton-plugin, mps, vllm
# RUN: %triton_python %s %apple_triton_plugin | FileCheck %s

import sys

import torch

import run_kernel
import triton_to_ttgir

# vLLM's kernels load only with a Triton backend named "cpu", as the usage
# text of triton_to_ttgir.py says, so this comes before vLLM's import.
triton_to_ttgir.keep_vllm_triton_on()
from vllm.v1.attention.ops import triton_unified_attention  # noqa: E402

Q_HEADS, KV_HEADS, HEAD_SIZE, BLOCK_SIZE = 16, 8, 128, 16
BLOCK_Q = 8  # tokens in each program's 16 query rows
SEGMENTS = 16  # segments of each sequence in the 3-D mode
NUM_BLOCKS = 64  # KV blocks in the cache, shared by the sequences of a batch
# The kernel reads the block table entry of each slot of a tile without a
# mask, so each sequence's row covers whole tiles. Its width is a multiple of
# 16, as its stride is declared.
TABLE_WIDTH = 48

SIGNATURE = {
    "output_ptr": "*bf16", "query_ptr": "*bf16", "key_cache_ptr": "*bf16",
    "value_cache_ptr": "*bf16", "block_tables_ptr": "*i32", "seq_lens_ptr": "*i32",
    "scale": "fp32", "q_scale": "*fp32", "k_scale": "*fp32", "v_scale": "*fp32",
    "out_scale": "fp32", "softcap": "fp32", "block_table_stride": "i64",
    "query_stride_0": "i64", "query_stride_1": "i64", "output_stride_0": "i64",
    "output_stride_1": "i64", "qq_bias_stride_0": "i64", "rswa_prefix_lens_ptr": "*i32",
    "stride_k_cache_0": "i64", "stride_k_cache_1": "i64", "stride_k_cache_2": "i64",
    "stride_v_cache_0": "i64", "stride_v_cache_1": "i64", "stride_v_cache_2": "i64",
    "query_start_len_ptr": "*i32", "num_seqs": "i32"}
CONSTEXPRS = {
    "sink_ptr": None, "alibi_slopes_ptr": None, "qq_bias_ptr": None,
    "per_seq_causal_ptr": None, "mm_prefix_range_ptr": None,
    "num_query_heads": Q_HEADS, "num_queries_per_kv": Q_HEADS // KV_HEADS,
    "BLOCK_SIZE": BLOCK_SIZE, "TILE_SIZE": 32, "HEAD_SIZE": HEAD_SIZE,
    "HEAD_SIZE_PADDED": HEAD_SIZE, "USE_ALIBI_SLOPES": False, "USE_ALIBI_SQRT": False,
    "USE_QQ_BIAS": False, "USE_SOFTCAP": False, "USE_SINKS": False, "SLIDING_WINDOW": 0,
    "USE_CAUSAL": True, "USE_PER_SEQ_CAUSAL": False, "USE_MM_PREFIX": False,
    "MAX_MM_RANGES": 0, "R_SWA_WINDOW": 0, "USE_R_SWA": False, "stride_k_cache_3": 1,
    "stride_v_cache_3": 1, "BLOCK_Q": BLOCK_Q, "BLOCK_M": 16, "NUM_SEGMENTS_PER_SEQ": 1,
    "USE_FP8": False, "IS_3D": False}
DIVISIBLE = ("block_table_stride", "query_stride_0", "query_stride_1", "output_stride_0",
             "output_stride_1", "stride_k_cache_0", "stride_k_cache_1", "stride_k_cache_2",
             "stride_v_cache_0", "stride_v_cache_1", "stride_v_cache_2")
# Gives the three f32 buffers that the 3-D mode stores its segments in, and
# that reduce_segments reads.
SEGMENT_BUFFERS = {"segm_output_ptr": "*fp32", "segm_max_ptr": "*fp32",
                   "segm_expsum_ptr": "*fp32"}
# vLLM gives the 3-D mode KV tiles of 16 tokens. reduce_segments needs the
# same size to find the segments of each sequence.
TILE_3D = 16

attention_2d = run_kernel.Kernel(triton_unified_attention.kernel_unified_attention,
                                 sys.argv[1], SIGNATURE, constexprs=CONSTEXPRS,
                                 divisible=DIVISIBLE, num_warps=4)
attention_3d = run_kernel.Kernel(
    triton_unified_attention.kernel_unified_attention, sys.argv[1],
    {**SIGNATURE, **SEGMENT_BUFFERS},
    constexprs={**CONSTEXPRS, "TILE_SIZE": TILE_3D, "NUM_SEGMENTS_PER_SEQ": SEGMENTS,
                "IS_3D": True},
    divisible=DIVISIBLE, num_warps=4)
reduce_segments = run_kernel.Kernel(
    triton_unified_attention.reduce_segments, sys.argv[1],
    {"output_ptr": "*bf16", **SEGMENT_BUFFERS, "seq_lens_ptr": "*i32", "num_seqs": "i32",
     "out_scale_inv": "fp32", "output_stride_0": "i64", "output_stride_1": "i64",
     "block_table_stride": "i64", "query_start_len_ptr": "*i32"},
    constexprs={"num_query_heads": Q_HEADS, "TILE_SIZE": TILE_3D, "HEAD_SIZE": HEAD_SIZE,
                "HEAD_SIZE_PADDED": HEAD_SIZE, "BLOCK_Q": BLOCK_Q,
                "NUM_SEGMENTS_PER_SEQ": SEGMENTS, "USE_FP8": False},
    divisible=("output_stride_0", "output_stride_1", "block_table_stride"), num_warps=4)


def reference(query, key_cache, value_cache, table, starts, seq_lens, scale):
    """Returns the f32 attention of each query token, and the sum of
    w_j * |V_j| over the keys it attends to."""
    output = torch.empty(query.shape)
    weighted = torch.empty(query.shape)
    for i, seq_len in enumerate(seq_lens):
        first, end = starts[i], starts[i + 1]
        cached = seq_len - (end - first)
        positions = torch.arange(seq_len)
        blocks = table[i, positions // BLOCK_SIZE].long()
        keys = key_cache[blocks, positions % BLOCK_SIZE].float()
        values = value_cache[blocks, positions % BLOCK_SIZE].float()
        keys = keys.repeat_interleave(Q_HEADS // KV_HEADS, dim=1)
        values = values.repeat_interleave(Q_HEADS // KV_HEADS, dim=1)
        scores = torch.einsum("thd,shd->hts", query[first:end].float(), keys) * scale
        visible = positions[None, :] <= cached + torch.arange(end - first)[:, None]
        weights = torch.softmax(scores.masked_fill(~visible, float("-inf")), dim=-1)
        output[first:end] = torch.einsum("hts,shd->thd", weights, values)
        weighted[first:end] = torch.einsum("hts,shd->thd", weights, values.abs())
    return output, weighted


def check_batch(label, query_lens, seq_lens, is_3d=False):
    """Runs one batch, whose sequence i has query_lens[i] new tokens after
    seq_lens[i] - query_lens[i] cached ones, in the 3-D mode if is_3d and in
    the 2-D mode if not. Checks it and prints its RMS ratio."""
    torch.manual_seed(0)
    starts = [0]
    for query_len in query_lens:
        starts.append(starts[-1] + query_len)
    tokens, seqs = starts[-1], len(seq_lens)
    # Each sequence takes the next of the KV blocks in a random order.
    order = torch.randperm(NUM_BLOCKS, dtype=torch.int32)
    table = torch.zeros(seqs, TABLE_WIDTH, dtype=torch.int32)
    used = 0
    for i, seq_len in enumerate(seq_lens):
        count = -(-seq_len // BLOCK_SIZE)
        table[i, :count] = order[used:used + count]
        used += count
    query = torch.randn(tokens, Q_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    key_cache = torch.randn(NUM_BLOCKS, BLOCK_SIZE, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    value_cache = torch.randn_like(key_cache)
    scale = HEAD_SIZE ** -0.5
    expected, weighted = reference(query, key_cache, value_cache, table, starts, seq_lens,
                                   scale)

    # The same inputs, on the GPU.
    query, key_cache, value_cache, table = (
        t.to("mps") for t in (query, key_cache, value_cache, table))
    starts = torch.tensor(starts, dtype=torch.int32, device="mps")
    seq_lens = torch.tensor(seq_lens, dtype=torch.int32, device="mps")
    output = torch.full_like(query, float("nan"))
    one = torch.ones(1, device="mps")  # the unused FP8 scales
    arguments = dict(
        output_ptr=output, query_ptr=query, key_cache_ptr=key_cache,
        value_cache_ptr=value_cache, block_tables_ptr=table, seq_lens_ptr=seq_lens,
        scale=scale, q_scale=one, k_scale=one, v_scale=one, out_scale=1.0, softcap=0.0,
        block_table_stride=table.stride(0), query_stride_0=query.stride(0),
        query_stride_1=query.stride(1), output_stride_0=output.stride(0),
        output_stride_1=output.stride(1), qq_bias_stride_0=0,
        rswa_prefix_lens_ptr=seq_lens, stride_k_cache_0=key_cache.stride(0),
        stride_k_cache_1=key_cache.stride(1), stride_k_cache_2=key_cache.stride(2),
        stride_v_cache_0=value_cache.stride(0), stride_v_cache_1=value_cache.stride(1),
        stride_v_cache_2=value_cache.stride(2), query_start_len_ptr=starts,
        num_seqs=seqs)
    blocks = tokens // BLOCK_Q + seqs
    if not is_3d:
        attention_2d((blocks, KV_HEADS), **arguments)
    else:
        segments = dict(
            segm_output_ptr=torch.full((tokens, Q_HEADS, SEGMENTS, HEAD_SIZE),
                                       float("nan"), device="mps"),
            segm_max_ptr=torch.full((tokens, Q_HEADS, SEGMENTS), float("nan"),
                                    device="mps"),
            segm_expsum_ptr=torch.full((tokens, Q_HEADS, SEGMENTS), float("nan"),
                                       device="mps"))
        attention_3d((blocks, KV_HEADS, SEGMENTS), **arguments, **segments)
        reduce_segments((tokens, Q_HEADS), output_ptr=output, **segments,
                        seq_lens_ptr=seq_lens, num_seqs=seqs, out_scale_inv=1.0,
                        output_stride_0=output.stride(0), output_stride_1=output.stride(1),
                        block_table_stride=table.stride(0), query_start_len_ptr=starts)

    # check compares each error, divided by its bound, with 0 within 1.
    error = (output.cpu().float() - expected).abs()
    bound = 1.1 * 2**-8 * (weighted + expected.abs())
    ok = run_kernel.check(label, error / bound, torch.zeros_like(bound), atol=1.0)
    best = expected.bfloat16().float() - expected
    ratio = error.pow(2).mean().sqrt() / best.pow(2).mean().sqrt()
    print(f"{label}: RMS error {ratio:.2f} times that of the exact answer in bf16")
    return ok


passed = True

# Prefill of three prompts. 37 and 5 tokens end inside a query block of 8
# and inside a KV block; 16 tokens fill two query blocks and one KV block.
passed &= check_batch("prefill", [37, 16, 5], [37, 16, 5])
# CHECK: prefill: ok
# CHECK-NEXT: prefill: RMS error {{[0-9.]+}} times

# Decode: one new token in each sequence. A sequence of 1 token sees only
# itself; 17 tokens start a second KV block; 64 fill two tiles of 32; 513
# take 17 tiles, the last with 1 token.
passed &= check_batch("decode", [1, 1, 1, 1, 1], [1, 17, 64, 100, 513])
# CHECK-NEXT: decode: ok
# CHECK-NEXT: decode: RMS error {{[0-9.]+}} times

# One sequence of each kind in one batch, as vLLM schedules them: 20 new
# tokens after 30 cached ones (chunked prefill), 1 after 32 (decode), and a
# prompt of 9.
passed &= check_batch("mixed", [20, 1, 9], [50, 33, 9])
# CHECK-NEXT: mixed: ok
# CHECK-NEXT: mixed: RMS error {{[0-9.]+}} times

# The same decode batch in the 3-D mode. Each segment of a sequence has
# ceil(length / 256) tiles of 16, since 16 segments of one tile cover 256
# tokens. So 1 token fills only segment 0, and the other 15 programs return
# early. 17 tokens fill 2 segments, and 100 tokens fill 7, the last with 4
# tokens. 513 tokens take 3 tiles in each segment and fill 11 segments, the
# last with 33 tokens.
passed &= check_batch("3-D decode", [1, 1, 1, 1, 1], [1, 17, 64, 100, 513], is_3d=True)
# CHECK-NEXT: 3-D decode: ok
# CHECK-NEXT: 3-D decode: RMS error {{[0-9.]+}} times

# Several new tokens in each sequence, in the 3-D mode, as when vLLM checks
# speculative tokens: 8 after 29 cached ones (the most for this mode), 3
# after 297, and a prompt of 5. The last segment of the first sequence holds
# keys 32 to 36, so the query rows at positions 29 to 31 see no key in it.
# For these rows, that segment stores a maximum of -inf, a sum of 0 and an
# output of 0, without NaN. reduce_segments leaves it out of them, because
# its sum is 0.
passed &= check_batch("3-D multi-token", [8, 3, 5], [37, 300, 5], is_3d=True)
# CHECK-NEXT: 3-D multi-token: ok
# CHECK-NEXT: 3-D multi-token: RMS error {{[0-9.]+}} times

sys.exit(0 if passed else 1)
