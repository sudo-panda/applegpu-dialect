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
    seq_lens[i] - query_lens[i] cached ones, with these CPU tensors:
    - query: [tokens, 16, 128] bf16, the new tokens of all sequences in order;
    - key_cache, value_cache: [64 blocks, 16 slots (the tokens of a block),
      8 KV heads, 128] bf16;
    - table: [sequences, 48] int32, vLLM's block table. Each sequence takes
      the next of the 64 blocks in a random order;
    - starts: [sequences + 1] int32, the first token of each sequence (vLLM's
      query_start_loc);
    - seq_lens: [sequences] int32.
    Seeds torch's generator first, so the same lengths give the same batch.
    """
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
    """Compares `output` ([tokens, 16, 128], on any device) with the batch's
    torch attention, computed in f32 with causal masks. Prints "<label>: ok"
    or "<label>: FAIL" (see run_kernel.check), then "<label>: RMS error <r>
    times that of the exact answer in bf16". Returns True when the output is
    within the bound.

    The bound: vLLM's attention rounds to bf16 twice, the softmax weight w_j
    of each key j before the P.V dot, and the output. Each rounding has a
    relative error of at most 2^-8. So each output element is within
    2^-8 * (sum of w_j * |V_j| + |reference|) of the reference, where V_j is
    the same element of key j's value. The f32 sums and exp add far smaller
    errors, so check allows 1.1 times this bound. A NaN fails.

    r is the RMS (root mean square) error divided by that of the exact answer
    rounded to bf16, the best a bf16 output can do. It shows how much the
    kernel's roundings add; check does not test it.
    """
    # run_kernel.check compares each error, divided by its bound, with 0
    # within 1.
    error = (output.cpu().float() - batch.expected).abs()
    bound = 1.1 * 2**-8 * (batch.weighted + batch.expected.abs())
    ok = run_kernel.check(label, error / bound, torch.zeros_like(bound), atol=1.0)
    best = batch.expected.bfloat16().float() - batch.expected
    ratio = error.pow(2).mean().sqrt() / best.pow(2).mean().sqrt()
    print(f"{label}: RMS error {ratio:.2f} times that of the exact answer in bf16")
    return ok
