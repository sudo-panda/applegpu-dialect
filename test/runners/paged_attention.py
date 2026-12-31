"""Makes batches for vLLM's paged attention, runs vLLM's attention wrapper on
them, and checks an attention output against torch."""

import types

import torch

import run_kernel
import triton_to_ttgir

# Qwen3-0.6B's attention: bf16, 16 query heads and 8 KV heads of 128
# elements, KV blocks of 16 tokens, and a softmax scale of 128^-0.5.
Q_HEADS, KV_HEADS, HEAD_SIZE, BLOCK_SIZE = 16, 8, 128, 16
SCALE = HEAD_SIZE**-0.5
# The KV blocks in the cache, shared by the sequences of a batch.
NUM_BLOCKS = 64
# The entries in each row of the block table. A row is wider than any
# sequence, since the kernel reads the entry of each slot of a tile without a
# mask. 48 is a multiple of 16, as the kernel declares the row stride.
TABLE_WIDTH = 48


def reference(batch, query_lens, seq_lens, starts):
    """Returns the f32 attention of each query token of `batch`, and the sum
    of w_j * |V_j| over the keys j it attends to (w_j is the softmax weight,
    V_j the value)."""
    output = torch.empty(batch.query.shape)
    weighted = torch.empty(batch.query.shape)
    for i, seq_len in enumerate(seq_lens):
        first, end = starts[i], starts[i + 1]
        cached = seq_len - query_lens[i]
        positions = torch.arange(seq_len)
        blocks = batch.table[i, positions // BLOCK_SIZE].long()
        keys = batch.key_cache[blocks, positions % BLOCK_SIZE].float()
        values = batch.value_cache[blocks, positions % BLOCK_SIZE].float()
        keys = keys.repeat_interleave(Q_HEADS // KV_HEADS, dim=1)
        values = values.repeat_interleave(Q_HEADS // KV_HEADS, dim=1)
        scores = torch.einsum("thd,shd->hts", batch.query[first:end].float(), keys) * SCALE
        visible = positions[None, :] <= cached + torch.arange(end - first)[:, None]
        weights = torch.softmax(scores.masked_fill(~visible, float("-inf")), dim=-1)
        output[first:end] = torch.einsum("hts,shd->thd", weights, values)
        weighted[first:end] = torch.einsum("hts,shd->thd", weights, values.abs())
    return output, weighted


def make_batch(query_lens, seq_lens):
    """Returns a batch whose sequence i has query_lens[i] new tokens after
    seq_lens[i] - query_lens[i] cached ones, as CPU tensors from torch's seed
    0: bf16 query [tokens, 16, 128] and key_cache and value_cache [64 blocks,
    16 slots, 8, 128]; int32 table [sequences, 48] (vLLM's block table), starts
    (vLLM's query_start_loc) and seq_lens; and expected and weighted (reference)."""
    torch.manual_seed(0)
    starts = [0]
    for query_len in query_lens:
        starts.append(starts[-1] + query_len)
    order = torch.randperm(NUM_BLOCKS, dtype=torch.int32)
    table = torch.zeros(len(seq_lens), TABLE_WIDTH, dtype=torch.int32)
    used = 0
    for i, seq_len in enumerate(seq_lens):
        count = -(-seq_len // BLOCK_SIZE)
        table[i, :count] = order[used:used + count]
        used += count
    query = torch.randn(starts[-1], Q_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    key_cache = torch.randn(NUM_BLOCKS, BLOCK_SIZE, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    batch = types.SimpleNamespace(
        query=query, key_cache=key_cache, value_cache=torch.randn_like(key_cache),
        table=table, starts=torch.tensor(starts, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32))
    batch.expected, batch.weighted = reference(batch, query_lens, seq_lens, starts)
    return batch


def launch(batch, query_lens, seq_lens):
    """Calls vLLM's unified_attention on a batch of make_batch(query_lens,
    seq_lens), as TritonAttentionImpl.forward does for Qwen3-0.6B, and returns
    the output. It starts as NaN, as do the segment buffers, so that an element
    that no program stores fails the check."""
    # Adds an inactive Triton backend named "cpu" before vLLM's import, because
    # vLLM's macOS wheel turns Triton off without one.
    triton_to_ttgir.keep_vllm_triton_on()
    from vllm.v1.attention.backends.triton_attn import (
        MIN_LAUNCH_GRID_SIZE_2D, NUM_PAR_SOFTMAX_SEGMENTS)
    from vllm.v1.attention.ops import triton_unified_attention

    # The values of TritonAttentionMetadataBuilder: a threshold of 16 sequences
    # (128 / 8 KV heads) for the 3-D mode, and segment buffers for 16 sequences
    # of 8 tokens, as vLLM allocates them with 7 speculative tokens.
    threshold = MIN_LAUNCH_GRID_SIZE_2D // KV_HEADS
    segments = (threshold * triton_unified_attention.MAX_3D_QUERY_LEN, Q_HEADS,
                NUM_PAR_SOFTMAX_SEGMENTS)
    query, table, starts, seq_lens_mps = (
        t.to("mps") for t in (batch.query, batch.table, batch.starts, batch.seq_lens))
    # The cache as forward receives it, one tensor of [blocks, 8 KV heads,
    # 16 slots, 2 x 128], and forward's transpose and split into keys and
    # values. So the values start 128 elements into the storage, and the
    # strides are not those of a contiguous cache.
    kv_cache = torch.cat([batch.key_cache, batch.value_cache], dim=-1).transpose(1, 2)
    kv_cache = kv_cache.contiguous().to("mps")
    key_cache, value_cache = kv_cache.transpose(1, 2).split(HEAD_SIZE, dim=-1)
    output = torch.full_like(query, float("nan"))
    # The FP8 scales: a 1.0 expanded to [sequences, 8 KV heads].
    scale = torch.tensor(1.0, device="mps").expand(len(seq_lens), KV_HEADS)
    # Qwen3-0.6B has no sliding window, soft cap, ALiBi, sinks or FP8. Triton
    # turns each None argument into a constant that the compiled kernel does
    # not take, and the driver binds the other arguments by their names.
    triton_unified_attention.unified_attention(
        q=query, k=key_cache, v=value_cache, out=output, cu_seqlens_q=starts,
        max_seqlen_q=max(query_lens), seqused_k=seq_lens_mps, max_seqlen_k=max(seq_lens),
        softmax_scale=SCALE, causal=True, alibi_slopes=None,
        use_alibi_sqrt=False, window_size=(-1, -1), block_table=table, softcap=0,
        q_descale=None, k_descale=scale, v_descale=scale,
        seq_threshold_3D=threshold, num_par_softmax_segments=NUM_PAR_SOFTMAX_SEGMENTS,
        softmax_segm_output=torch.full((*segments, HEAD_SIZE), float("nan"), device="mps"),
        softmax_segm_max=torch.full(segments, float("nan"), device="mps"),
        softmax_segm_expsum=torch.full(segments, float("nan"), device="mps"),
        sinks=None, output_scale=None, mm_prefix_range=None, rswa_prefix_lens=None,
        rswa_window=None, chunk_lookback=-1, use_td=False,
        mm_prefix_clamp_sliding_window=False)
    return output


def check(label, output, batch):
    """Prints "<label>: ok" and returns True when each element of `output`
    ([tokens, 16, 128]) is within 2^-8 * (sum of w_j * |V_j| + |reference|), as
    in reference(): the error of vLLM's two roundings to bf16, plus 10% for the
    f32 sums and exp. Otherwise, or on a NaN, prints "<label>: FAIL". Then
    prints the RMS error over that of the exact answer rounded to bf16."""
    # run_kernel.check compares each error, divided by its bound, with 0
    # within 1.
    error = (output.cpu().float() - batch.expected).abs()
    bound = 1.1 * 2**-8 * (batch.weighted + batch.expected.abs())
    ok = run_kernel.check(label, error / bound, torch.zeros_like(bound), atol=1.0)
    best = batch.expected.bfloat16().float() - batch.expected
    ratio = error.pow(2).mean().sqrt() / best.pow(2).mean().sqrt()
    print(f"{label}: RMS error {ratio:.2f} times that of the exact answer in bf16")
    return ok
