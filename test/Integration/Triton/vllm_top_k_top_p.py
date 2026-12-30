# Checks vLLM's top-k and top-p on the platform. vLLM's Triton kernel for them
# runs only on CUDA and AMD GPUs, so vLLM uses its PyTorch code, here on MPS
# tensors. It must keep the largest logits of each row, unchanged, and as many
# as an f64 reference on the CPU keeps. In top-p, the f32 sums can move a cutoff
# between two logits, so the kept probability can differ by TOL.
#
# REQUIRES: tritonite, vllm, mps, vllm-tritonite
# RUN: env VLLM_PLUGINS=tritonite %triton_python %s | FileCheck %s

import sys

import torch
from vllm.v1.sample.ops import topk_topp_sampler, topk_topp_triton

VOCAB = 50000
INF = float("inf")
TOL = 1e-5

# CHECK: Triton kernel: False
print("Triton kernel:", topk_topp_triton.is_supported(VOCAB))


def kept_count(row, k, p):
    """Returns how many logits of `row`, sorted from large to small, top-k and
    then top-p keep."""
    count = min(k, int(torch.isfinite(row).sum()))
    if p < 1:
        before = row[:count].double().softmax(0).cumsum(0) - row[:count].double().softmax(0)
        count = min(count, int((before < p).sum()))
    return count


def check(label, logits, k=None, p=None, expected=None):
    """Filters `logits`, with one `k` and one `p` per row, and prints
    "<label>: ok" or the rows that are wrong. `expected` replaces the counts of
    kept logits that kept_count gives."""
    rows = len(logits)
    top_k = None if k is None else torch.tensor(k, dtype=torch.int32)
    top_p = None if p is None else torch.tensor(p, dtype=torch.float32)
    # A copy, because vLLM can change the logits in place.
    out = topk_topp_sampler.apply_top_k_top_p(
        logits.clone().to("mps"), None if k is None else top_k.to("mps"),
        None if p is None else top_p.to("mps")).cpu()
    wrong = []
    for i in range(rows):
        kept = out[i] != -INF
        row = logits[i].sort(descending=True).values
        count = int(kept.sum())
        largest = torch.equal(out[i][kept].sort(descending=True).values, row[:count])
        same = torch.equal(out[i][kept], logits[i][kept])
        row_k = VOCAB if k is None else k[i]
        wanted = (kept_count(row, row_k, 1.0 if p is None else float(top_p[i]))
                  if expected is None else expected[i])
        low, high = sorted((count, wanted))
        moved = row[:min(row_k, VOCAB)].double().softmax(0)[low:high].sum()
        right = count > 0 and (count == wanted if p is None else bool(moved <= TOL))
        if not (largest and same and right):
            wrong.append(i)
    print(f"{label}: {'ok' if not wrong else f'FAIL in rows {wrong}'}")
    return not wrong


torch.manual_seed(0)
logits = 3 * torch.randn(4, VOCAB)

# k = VOCAB and p = 1 turn a filter off for one row.
# CHECK-NEXT: top-k: ok
ok = check("top-k", logits, k=[20, 1, 1000, VOCAB])
# CHECK-NEXT: top-k and top-p: ok
ok &= check("top-k and top-p", logits, k=[20, 1, 1000, 50], p=[0.95, 0.5, 0.9, 1.0])
# CHECK-NEXT: top-p: ok
ok &= check("top-p", logits, p=[0.95, 0.5, 0.1, 0.99])

# A model in bf16 gives rounded logits, so many are equal. vLLM's PyTorch code
# keeps every logit that equals the k-th largest, so it can keep more than k.
rounded = (logits * 8).round() / 8
kth = [row.sort(descending=True).values[k - 1] for row, k in zip(rounded, (20, 1, 1000, 50))]
with_ties = [int((row >= cutoff).sum()) for row, cutoff in zip(rounded, kth)]
# CHECK-NEXT: more than k: True
print("more than k:", with_ties[2] > 1000)
# CHECK-NEXT: equal logits: ok
ok &= check("equal logits", rounded, k=[20, 1, 1000, 50], expected=with_ties)

# A grammar mask leaves 200 finite logits.
masked = torch.full((4, VOCAB), -INF)
masked[:, 5000:5200] = logits[:, :200]
# CHECK-NEXT: mask, top-k: ok
ok &= check("mask, top-k", masked, k=[20, 1, 199, 500])
# CHECK-NEXT: mask, top-p: ok
ok &= check("mask, top-p", masked, p=[0.95, 0.5, 0.1, 0.9])
# CHECK-NEXT: mask, both: ok
ok &= check("mask, both", masked, k=[20, 1, 199, 500], p=[0.95, 0.5, 0.9, 0.9])

# One request alone, as in a decode step.
# CHECK-NEXT: one row: ok
ok &= check("one row", logits[:1], k=[20], p=[0.95])

sys.exit(0 if ok else 1)
