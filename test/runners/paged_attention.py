"""Makes batches for vLLM's paged attention, and checks an attention output
against torch."""

import types

import torch

import run_kernel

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
