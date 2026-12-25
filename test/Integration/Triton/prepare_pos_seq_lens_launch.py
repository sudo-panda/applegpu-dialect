# Checks that vLLM's own prepare_pos_seq_lens, which launches
# _prepare_pos_seq_lens_kernel through Triton, gives on MPS tensors the
# positions and sequence lengths that a torch reference gives, in every
# element.
#
# The kernel runs one program for each request and one more, which writes 0
# to every seq_lens entry past the batch. It finds the batch size from
# tl.num_programs, so a wrong grid size or a wrong early return leaves a
# stale entry. Each entry starts at 99 and each position at -7, so a missed
# store shows. Positions of padding tokens, past the last request, stay -7.
#
# The test runs under Metal's API validation (MTL_DEBUG_LAYER=1), which
# aborts the process when a buffer slot of the kernel has no buffer, or a
# buffer bound at its end. The batches with no request have an empty
# idx_mapping, which PyTorch binds in one of these two ways. So the launch
# must bind another buffer in its slot.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, vllm, mps, vllm-applegpu
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     MTL_DEBUG_LAYER=1 %triton_python %s | FileCheck %s

import sys

import torch
from vllm.v1.worker.gpu.input_batch import prepare_pos_seq_lens

MAX_NUM_REQS = 2000
NUM_STATES = 8


def run(label, idx_mapping, query_lens, num_tokens, offset=0):
    """Runs one batch, whose request i is the request state idx_mapping[i]
    with query_lens[i] new tokens, and prints "<label>: ok" or
    "<label>: FAIL". idx_mapping starts `offset` entries into its tensor."""
    computed = torch.arange(NUM_STATES, dtype=torch.int32) * 37 + 3
    starts = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    pos = torch.full((num_tokens,), -7, dtype=torch.int64)
    seq_lens = torch.full((MAX_NUM_REQS,), 99, dtype=torch.int32)

    expected_pos = pos.clone()
    expected_seq_lens = torch.zeros(MAX_NUM_REQS, dtype=torch.int32)
    for i, state in enumerate(idx_mapping):
        expected_seq_lens[i] = computed[state] + query_lens[i]
        expected_pos[starts[i]:starts[i + 1]] = computed[state] + torch.arange(query_lens[i])

    pos, seq_lens = pos.to("mps"), seq_lens.to("mps")
    idx = torch.zeros(offset + len(idx_mapping), dtype=torch.int64, device="mps")[offset:]
    idx.copy_(torch.tensor(idx_mapping, dtype=torch.int64))
    prepare_pos_seq_lens(idx, starts.to("mps"), computed.to("mps"), pos, seq_lens)
    ok = torch.equal(pos.cpu(), expected_pos) and torch.equal(seq_lens.cpu(), expected_seq_lens)
    print(f"{label}: {'ok' if ok else 'FAIL'}")
    return ok


# Three requests in a permuted order, the last one longer than the kernel's
# block of 1024 tokens, then 94 padding tokens. MAX_NUM_REQS is more than one
# block past the batch, so the padding program loops twice.
ok = run("mixed", [2, 0, 5], [5, 1, 1100], 1200)
# CHECK: mixed: ok

# No request: one program, which only writes the zeros. PyTorch gives the
# empty idx_mapping no buffer.
ok &= run("empty", [], [], 16)
# CHECK: empty: ok

# No request again, but idx_mapping is the empty end of 4096 entries. Their
# 32 KB fill the buffer of the tensor, so PyTorch binds idx_mapping at the
# end of that buffer.
ok &= run("empty view", [], [], 16, offset=4096)
# CHECK: empty view: ok

sys.exit(0 if ok else 1)
