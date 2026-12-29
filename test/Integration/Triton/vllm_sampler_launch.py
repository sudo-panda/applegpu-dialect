# Checks that vLLM's sampler functions give on MPS tensors what a torch
# reference gives on the CPU, with the types and table sizes of vLLM's model
# runner. The references follow the definition of each sampling option, in f64
# where the kernels round. vllm_top_k_top_p_launch.py checks top-k and top-p,
# and bincount_launch.py checks the token counts that the penalties read.
#
# REQUIRES: apple-triton-plugin, tritonite, vllm, mps
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s

import sys
from types import SimpleNamespace

import numpy as np
import torch
from vllm.v1.worker.gpu.sample.bad_words import apply_bad_words
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature, gumbel_sample
from vllm.v1.worker.gpu.sample.logit_bias import apply_logit_bias
from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
from vllm.v1.worker.gpu.sample.min_p import apply_min_p
from vllm.v1.worker.gpu.sample.penalties import apply_penalties

import run_kernel

# Not a multiple of any kernel's block, so a mask cuts the last block.
VOCAB = 20000
# Extra columns between the rows, which must not change.
GAP = 16
INF = float("inf")

torch.manual_seed(0)


def i32(values):
    return torch.tensor(values, dtype=torch.int32)


def i64(values):
    return torch.tensor(values, dtype=torch.int64)


def f32(values):
    return torch.tensor(values, dtype=torch.float32)


def table(rows, width, dtype=torch.int32):
    """Returns a tensor with one row of `width` elements per list in `rows`,
    filled up with zeros."""
    out = torch.zeros(len(rows), width, dtype=dtype)
    for i, row in enumerate(rows):
        out[i, :len(row)] = torch.tensor(row, dtype=dtype)
    return out


def random_logits(rows):
    """Returns f32 logits, a quarter of them minus infinity, as a grammar mask
    leaves them. Metal's fast math can assume that no infinity occurs."""
    logits = 3 * torch.randn(rows, VOCAB)
    return logits.masked_fill(torch.rand(rows, VOCAB) < 0.25, -INF)


def check_in_place(label, apply, logits, args, expected, atol=0.0, rtol=0.0):
    """Runs `apply` on an MPS copy of `logits` and compares it with `expected`,
    together with the gap between the rows."""
    gap = torch.full((len(logits), GAP), 7.0)
    actual = torch.cat([logits, gap], dim=1).to("mps")
    apply(actual[:, :VOCAB], *(a.to("mps") if torch.is_tensor(a) else a for a in args))
    return run_kernel.check(label, actual, torch.cat([expected.float(), gap], dim=1),
                            atol=atol, rtol=rtol)


# The requests of each batch are not in the order of their states, and one
# state is not in the batch.
BATCH = [3, 0, 4, 1]

# 0 and 1 leave the logits unchanged.
temperature = f32([0.0, 0.7, 5.0, 1.0, 1.6])
logits = random_logits(len(BATCH))
expected = logits.double()
for row, state in zip(expected, BATCH):
    if temperature[state] != 0:
        row /= temperature[state].double()
ok = check_in_place("temperature", apply_temperature, logits, (i64(BATCH), temperature),
                    expected, rtol=1e-6)
# CHECK: temperature: ok

# 0 turns the filter off, and 1 keeps only the most likely token.
min_p = f32([0.0, 0.05, 0.9, 1.0, 0.001])
expected = logits.clone()
for row, state in zip(expected, BATCH):
    if min_p[state] != 0:
        probs = row.double().softmax(0)
        row[probs < probs.max() * min_p[state].double()] = -INF
ok &= check_in_place("min-p", apply_min_p, logits, (i64(BATCH), min_p), expected)
# CHECK-NEXT: min-p: ok

# (repetition, frequency, presence) of each state. The batch holds state 5
# three times, as with two draft tokens: position p also counts the draft
# tokens 1 to p.
PENALTIES = [(1.3, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, 0.0, 0.8), (1.0, 0.0, 0.0),
             (0.8, -0.4, 0.3), (1.2, 0.6, -0.5)]
batch = [2, 5, 5, 5, 0, 3, 1, 4]
local_pos = [0, 0, 1, 2, 0, 0, 0, 0]
# Both draft tokens are the same, so position 2 counts it twice.
input_ids = [11, 12, 9000, 9000, 13, 14, 15, 16]
repetition, frequency, presence = (f32(p) for p in zip(*PENALTIES))
in_prompt = torch.rand(len(PENALTIES), VOCAB) < 0.3
bits = in_prompt.view(len(PENALTIES), -1, 32).long() << torch.arange(32)
words = bits.sum(-1)
prompt_mask = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
counts = (torch.randint(-6, 4, (len(PENALTIES), VOCAB)).clamp(min=0)).to(torch.int32)
logits = random_logits(len(batch))
expected = logits.double()
for i, state in enumerate(batch):
    row = expected[i]
    count = counts[state].double()
    for token in input_ids[i - local_pos[i] + 1:i + 1]:
        count[token] += 1
    seen = in_prompt[state] | (count > 0)
    scale = repetition[state].double()
    row[seen] = torch.where(row > 0, row / scale, row * scale)[seen]
    row -= frequency[state].double() * count + presence[state].double() * (count > 0)
ok &= check_in_place("penalties", apply_penalties, logits,
                     (i64(batch), i32(input_ids), i32(local_pos), repetition, frequency,
                      presence, prompt_mask, counts), expected, atol=1e-6, rtol=1e-6)
# CHECK-NEXT: penalties: ok

tokens = torch.randperm(VOCAB).tolist()
allowed, bias, stop = ([[] for _ in range(8)] for _ in range(3))
min_lens, restore = [0] * 8, [0] * 8
# State 0: almost as many allowed tokens as the table holds.
allowed[0] = tokens[:1000]
# State 1: a bias only.
bias[1] = [(tokens[0], 0.5), (tokens[1], -100.0), (tokens[2], 3.0)]
# State 2: below the minimum length, but the row keeps finite logits, so the
# stop tokens stay masked.
stop[2], min_lens[2], restore[2] = tokens[:3], 100, 1
# State 3: only stop tokens are allowed, so masking them would leave no token.
allowed[3], stop[3], min_lens[3], restore[3] = tokens[:3], tokens[:3], 100, 1
# State 4: the next token reaches the minimum length.
stop[4], min_lens[4] = tokens[:2], 11
# State 5: every option, without the restore.
allowed[5], bias[5] = tokens[:6], [(tokens[0], 2.0), (tokens[1], -2.0)]
stop[5], min_lens[5] = [tokens[2]], 12
# State 6 is not in the batch. State 7 has no option.
allowed[6] = tokens[:3]
batch = [3, 0, 5, 1, 7, 2, 4]
pos = 10
logits = 3 * torch.randn(len(batch), VOCAB)
for check_all in (True, False):
    expected = logits.clone()
    for row, state in zip(expected, batch):
        if allowed[state]:
            row[~torch.isin(torch.arange(VOCAB), i64(allowed[state]))] = -INF
        for token, value in bias[state]:
            row[token] += value
        if stop[state] and pos + 1 < min_lens[state]:
            saved = row.clone()
            row[stop[state]] = -INF
            if check_all and restore[state] and row.max() == -INF:
                row[:] = saved
    ok &= check_in_place(
        f"bias, restore={check_all}", apply_logit_bias, logits,
        (i64(batch), i64([pos] * len(batch)), i32([len(a) for a in allowed]),
         table(allowed, 1024), i32([len(b) for b in bias]),
         table([[t for t, _ in b] for b in bias], 1024),
         table([[v for _, v in b] for b in bias], 1024, torch.float32), i32(min_lens),
         i32([len(s) for s in stop]), i32(restore), table(stop, 128), check_all),
        expected, rtol=1e-6)
# CHECK-NEXT: bias, restore=True: ok
# CHECK-NEXT: bias, restore=False: ok

# The prompt, the output and the bad words of each state. A bad word masks its
# last token when the tokens before it end the output.
STATES = [
    ([1, 2, 3], [4, 5, 6], [[7], [5, 6, 8], [4, 6, 9], [6, 19999]]),
    # The prefix is longer than the output, and must not match the prompt.
    ([1, 2, 3], [4], [[3, 4, 10], [4, 11]]),
    ([1, 2], [3], []),
    # Position 0 ends in 4, position 1 in the draft token 5, and position 2 in
    # the draft token 6.
    ([1], [3, 4], [[4, 12], [4, 5, 13], [3, 4, 5, 6, 14], [6, 15]]),
]
batch = [1, 3, 3, 3, 0, 2]
local_pos = [0, 0, 1, 2, 0, 0]
input_ids = [4, 4, 5, 6, 6, 3]
logits = random_logits(len(batch))
# Makes the tokens that can be masked finite.
logits[:, :20] = logits[:, -1] = 1.0
expected = logits.clone()
for i, state in enumerate(batch):
    _, output, words = STATES[state]
    output = output + input_ids[i - local_pos[i] + 1:i + 1]
    for *prefix, last in words:
        if len(prefix) <= len(output) and output[len(output) - len(prefix):] == prefix:
            expected[i, last] = -INF
offsets = [np.cumsum([0] + [len(w) for w in words]).tolist() for _, _, words in STATES]
ok &= check_in_place(
    "bad words", apply_bad_words, logits,
    (i64(batch), table([sum(words, []) for _, _, words in STATES], 1024), table(offsets, 129),
     i32([len(words) for _, _, words in STATES]),
     table([prompt + output for prompt, output, _ in STATES], 4096),
     i32([len(prompt) for prompt, _, _ in STATES]),
     i32([len(prompt) + len(output) for prompt, output, _ in STATES]),
     i32(input_ids), i32(local_pos), 4), expected)
# CHECK-NEXT: bad words: ok

# The log probabilities come from the model's own logits, so also in bf16,
# where many logits are equal. State 1 names its own tokens.
NUM_LOGPROBS = 5
own_ids = [[], tokens[:7], [], [], tokens[:3]]
own = SimpleNamespace(num_token_ids=SimpleNamespace(gpu=i32([len(t) for t in own_ids]).to("mps")),
                      token_ids=SimpleNamespace(gpu=table(own_ids, 128).to("mps")))
for dtype in (torch.float32, torch.bfloat16):
    logits = random_logits(len(BATCH)).to(dtype)
    # Never a masked token, as in the sampler: the third most likely one, and
    # less likely ones.
    order = logits.float().argsort(dim=1, descending=True)
    sampled = order[torch.arange(len(BATCH)), i64([2, 500, 9000, 14000])]
    logprobs = logits.double().log_softmax(1)
    chosen = logits.gather(1, sampled[:, None])
    ranks = (logits >= chosen).sum(1)
    padded = torch.cat([logits, torch.full((len(BATCH), GAP), 50.0, dtype=dtype)], dim=1)
    for columns in (0, 7):
        out = compute_topk_scores(padded.to("mps")[:, :VOCAB], NUM_LOGPROBS, sampled.to("mps"),
                                  logprob_token_ids_state=own,
                                  expanded_idx_mapping=i64(BATCH).to("mps"),
                                  max_per_req_token_ids=columns)
        ids = out.logprob_token_ids.cpu()
        expected = torch.full(ids.shape, -INF, dtype=torch.float64)
        for i, state in enumerate(BATCH):
            row = [sampled[i].item()]
            if columns and own_ids[state]:
                row += own_ids[state]
            else:
                # torch.topk picks any of the equal logits, so their values count.
                top = ids[i, 1:1 + NUM_LOGPROBS]
                best = logits[i].float().topk(NUM_LOGPROBS).values
                if torch.equal(logits[i, top].float(), best) and len(top.unique()) == len(top):
                    row += top.tolist()
            expected[i, :len(row)] = logprobs[i, row]
            # Makes a wrong token fail: no log probability is above 0.
            if ids[i, :len(row)].tolist() != row:
                expected[i] = 1.0
        label = f"{dtype}, {'own tokens' if columns else 'top tokens'}"
        ok &= run_kernel.check(f"log probabilities, {label}", out.logprobs, expected.float(),
                               atol=1e-5, rtol=1e-6)
        ok &= run_kernel.check(f"ranks, {label}", out.selected_token_ranks, ranks)
# CHECK-NEXT: log probabilities, torch.float32, top tokens: ok
# CHECK-NEXT: ranks, torch.float32, top tokens: ok
# CHECK-NEXT: log probabilities, torch.float32, own tokens: ok
# CHECK-NEXT: ranks, torch.float32, own tokens: ok
# CHECK-NEXT: log probabilities, torch.bfloat16, top tokens: ok
# CHECK-NEXT: ranks, torch.bfloat16, top tokens: ok
# CHECK-NEXT: log probabilities, torch.bfloat16, own tokens: ok
# CHECK-NEXT: ranks, torch.bfloat16, own tokens: ok


def murmur3(words):
    """Returns the 32-bit MurmurHash3 of `words`, uint32 arrays, from seed 0."""
    def rotl(x, n):
        return (x << np.uint32(n)) | (x >> np.uint32(32 - n))

    h = np.zeros(VOCAB, dtype=np.uint32)
    for word in words:
        h ^= rotl(word * np.uint32(0xCC9E2D51), 15) * np.uint32(0x1B873593)
        h = rotl(h, 13) * np.uint32(5) + np.uint32(0xE6546B64)
    h ^= np.uint32(4 * len(words))
    h = (h ^ (h >> np.uint32(16))) * np.uint32(0x85EBCA6B)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(0xC2B2AE35)
    return h ^ (h >> np.uint32(16))


# Gumbel-max sampling: the argmax of the logits plus noise from a hash of the
# seed, the position and the token. A temperature of 0 takes no noise. Equal
# logits leave the choice to the noise alone, and random ones mix both.
ROWS = 64
seeds = i64([5, -1, 2**62 + 12345, -2**63 + 7])
temperature = f32([1.0, 0.0, 0.7, 1.6])
batch = torch.arange(ROWS) % 4
pos = torch.arange(ROWS) * 37
for label, logits in (("equal logits", torch.zeros(ROWS, VOCAB)),
                      ("random logits", random_logits(ROWS))):
    expected = logits.double()
    for i, state in enumerate(batch.tolist()):
        if temperature[state] != 0:
            seed = seeds[state].item() % 2**64
            keys = [seed % 2**32, seed >> 32, pos[i].item(), 0]
            words = [np.full(VOCAB, key, dtype=np.uint32) for key in keys]
            words[3] = np.arange(VOCAB, dtype=np.uint32)
            uniform = torch.from_numpy((murmur3(words).astype(np.float64) + 0.5) / 2**32)
            expected[i] -= (-(-uniform).log1p()).log()
    out = gumbel_sample(logits.to("mps"), batch.to("mps"), temperature.to("mps"),
                        seeds.to("mps"), pos.to("mps"), apply_temperature=False,
                        is_drafting=False)
    ok &= run_kernel.check(f"sampled tokens, {label}", out, expected.argmax(1))
# CHECK-NEXT: sampled tokens, equal logits: ok
# CHECK-NEXT: sampled tokens, random logits: ok

sys.exit(0 if ok else 1)
