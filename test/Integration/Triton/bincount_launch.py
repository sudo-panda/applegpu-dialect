# Checks that vLLM's own bincount, which launches _bincount_kernel through
# Triton with BLOCK_SIZE 1024, gives on MPS tensors the prompt_bin_mask and
# output_bin_counts that a torch reference gives, in every element.
#
# At BLOCK_SIZE 1024 the kernel moves its tensors of pointers between two
# layouts before each atomic, through threadgroup memory. For each request in
# the batch, bincount first zeroes its two rows. Then bit (token % 32) of
# word (token // 32) of its prompt_bin_mask row is set for each token of its
# prompt. Its output_bin_counts row counts each token after the prompt, up
# to the prefill length. The rows of other requests keep their values, -1
# and 99, so a write to the wrong row shows.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, vllm, mps
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s | FileCheck %s
# CHECK: prompt_bin_mask: ok
# CHECK-NEXT: output_bin_counts: ok

import sys

import torch
from vllm.v1.worker.gpu.sample.penalties import bincount

import run_kernel

torch.manual_seed(0)

# A vocabulary of 1000 tokens, so tokens repeat, many threads update one
# word or count at the same time, and bit 31 (the sign bit) is set in some
# words.
VOCAB = 1000
WORDS = (VOCAB + 31) // 32

# (prompt length, prefill length) of each request state. Each program handles
# one block of 1024 tokens of one request. The longest prefill in the batch
# gives each request 3 programs, and a program past the prefill returns.
REQUESTS = [
    (1500, 1600),  # the prompt and the prefill both end inside block 1
    (100, 1100),   # the prompt ends inside block 0, the prefill inside block 1
    (2048, 2048),  # two whole blocks of prompt, no output token
    (7, 7),        # a short prompt, in part of block 0
    (900, 950),    # not in the batch: its rows keep their values
    (3000, 3000),  # the prompt and the prefill end inside block 2
]
# The batch, in another order than the request states.
BATCH = [5, 0, 3, 1, 2]

all_token_ids = torch.randint(0, VOCAB, (len(REQUESTS), 4096), dtype=torch.int32)
prompt_len = torch.tensor([p for p, _ in REQUESTS], dtype=torch.int32)
prefill_len = torch.tensor([f for _, f in REQUESTS], dtype=torch.int32)
prompt_bin_mask = torch.full((len(REQUESTS), WORDS), -1, dtype=torch.int32)
output_bin_counts = torch.full((len(REQUESTS), VOCAB), 99, dtype=torch.int32)

expected_mask = prompt_bin_mask.clone()
expected_counts = output_bin_counts.clone()
for state in BATCH:
    prompt, prefill = REQUESTS[state]
    words = torch.zeros(WORDS, dtype=torch.int64)
    for token in all_token_ids[state, :prompt].unique().tolist():
        words[token // 32] |= 1 << (token % 32)
    expected_mask[state] = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    expected_counts[state] = torch.bincount(all_token_ids[state, prompt:prefill].long(),
                                            minlength=VOCAB).to(torch.int32)

prompt_bin_mask = prompt_bin_mask.to("mps")
output_bin_counts = output_bin_counts.to("mps")
bincount(torch.tensor(BATCH, dtype=torch.int64, device="mps"), all_token_ids.to("mps"),
         prompt_len.to("mps"), prefill_len.to("mps"), prompt_bin_mask, output_bin_counts,
         int(prefill_len[BATCH].max()))
ok = run_kernel.check("prompt_bin_mask", prompt_bin_mask, expected_mask)
ok &= run_kernel.check("output_bin_counts", output_bin_counts, expected_counts)

sys.exit(0 if ok else 1)
