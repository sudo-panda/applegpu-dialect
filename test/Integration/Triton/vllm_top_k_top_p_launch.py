# Checks vLLM's Triton top-k and top-p with the tile sizes that the platform
# gives it. The kernel must keep the largest logits of each row, unchanged, and
# as many as an f64 reference on the CPU keeps.
#
# Top-p alone over a whole vocabulary is a special case. vLLM halves the range
# of the smallest kept probability at most 18 times, so it can keep a few more
# or fewer logits. That probability must then be within the last range, the
# largest probability / 2**18, of the reference's.
#
# REQUIRES: apple-triton-plugin, tritonite, vllm, mps, vllm-tritonite
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     VLLM_PLUGINS=tritonite %triton_python %s | FileCheck %s

import sys

import torch
from vllm.v1.sample.ops import topk_topp_triton

from tritonite.vllm_plugin import top_k_top_p

# Not a multiple of the tile size, so the mask cuts the last tile.
VOCAB = 50000
INF = float("inf")

top_k_top_p.install()
# The runner installs again for each engine in a process.
top_k_top_p.install()

launch = topk_topp_triton._topk_topp.launch


def printed_launch(spec, inputs):
    """Prints the grid and the sizes of a launch."""
    grid, constants = spec
    print(f"  grid={list(grid)}", *(f"{name}={constants[name]}" for name in top_k_top_p.SIZES))
    return launch(spec, inputs)


topk_topp_triton._topk_topp.launch = printed_launch


def kept_count(row, k, p):
    """Returns how many logits of `row`, sorted from large to small, top-k and
    then top-p keep."""
    count = min(k, int(torch.isfinite(row).sum()))
    if p < 1:
        before = row[:count].double().softmax(0).cumsum(0)
        count = min(count, int((before < p).sum()) + 1)
    return count


def check(label, logits, k=None, p=None, exact=True):
    """Runs the kernel on `logits`, with one `k` and one `p` per row, and
    prints "<label>: ok" or the rows that are wrong."""
    print(f"{label}:")
    rows = len(logits)
    top_k = None if k is None else torch.tensor(k, dtype=torch.int32)
    top_p = None if p is None else torch.tensor(p, dtype=torch.float32)
    # A gap between the rows, which must not change.
    padded = torch.cat([logits, torch.full((rows, 16), 7.0)], dim=1).to("mps")
    out = topk_topp_triton.apply_top_k_top_p_triton(
        padded[:, :VOCAB], None if k is None else top_k.to("mps"),
        None if p is None else top_p.to("mps")).cpu()
    wrong = [] if bool((padded[:, VOCAB:] == 7.0).all()) else ["gap"]
    for i in range(rows):
        kept = out[i] != -INF
        row = logits[i].sort(descending=True).values
        count = int(kept.sum())
        largest = torch.equal(out[i][kept].sort(descending=True).values, row[:count])
        same = torch.equal(out[i][kept], logits[i][kept])
        row_p = 1.0 if p is None else float(top_p[i])
        expected = kept_count(row, VOCAB if k is None else k[i], row_p)
        if exact:
            right = count == expected
        else:
            probs = row.double().softmax(0)
            right = count > 0 and bool(
                (probs[count - 1] - probs[expected - 1]).abs() <= probs[0] / 2**18)
        if not (largest and same and right):
            wrong.append(i)
    print(f"{label}: {'ok' if not wrong else f'FAIL in rows {wrong}'}")
    return not wrong


torch.manual_seed(0)
logits = 3 * torch.randn(4, VOCAB)

# k = VOCAB and p = 1 turn a filter off for one row.
ok = check("top-k", logits, k=[20, 1, 1000, VOCAB])
# CHECK: top-k:
# CHECK-NEXT: grid=[4] BLOCK_SIZE=4096 BLOCK_SIZE_TRUNC=4096 num_warps=16
# CHECK-NEXT: top-k: ok
ok &= check("top-k and top-p", logits, k=[20, 1, 1000, 50], p=[0.95, 0.5, 0.9, 1.0])
# CHECK-NEXT: top-k and top-p:
# CHECK-NEXT: grid=[4]
# CHECK-NEXT: top-k and top-p: ok
ok &= check("top-p", logits, p=[0.95, 0.5, 0.1, 0.99], exact=False)
# CHECK-NEXT: top-p:
# CHECK-NEXT: grid=[4]
# CHECK-NEXT: top-p: ok

# A grammar mask leaves 200 finite logits. Metal's fast math can assume that no
# infinity occurs, and the kernel compares with minus infinity.
masked = torch.full((4, VOCAB), -INF)
masked[:, 5000:5200] = logits[:, :200]
ok &= check("mask, top-k", masked, k=[20, 1, 199, 500])
# CHECK-NEXT: mask, top-k:
# CHECK-NEXT: grid=[4]
# CHECK-NEXT: mask, top-k: ok
ok &= check("mask, top-p", masked, p=[0.95, 0.5, 0.1, 0.9])
# CHECK-NEXT: mask, top-p:
# CHECK-NEXT: grid=[4]
# CHECK-NEXT: mask, top-p: ok
ok &= check("mask, both", masked, k=[20, 1, 199, 500], p=[0.95, 0.5, 0.9, 0.9])
# CHECK-NEXT: mask, both:
# CHECK-NEXT: grid=[4]
# CHECK-NEXT: mask, both: ok

# A model in bf16 gives rounded logits, so many are equal. The kernel must
# count the equal logits at the cutoff.
rounded = (logits * 8).round() / 8
ok &= check("equal logits", rounded, k=[20, 1, 1000, 50])
# CHECK-NEXT: equal logits:
# CHECK-NEXT: grid=[4]
# CHECK-NEXT: equal logits: ok

# The kernel guesses the cutoff from the first tile. Larger logits there make
# the guess too high, so the kernel must search the whole row.
skewed = logits.clone()
skewed[:, :4096] += 20
ok &= check("wrong guess", skewed, k=[20, 100, 1000, 50], p=[0.95, 0.5, 0.9, 1.0])
# CHECK-NEXT: wrong guess:
# CHECK-NEXT: grid=[4]
# CHECK-NEXT: wrong guess: ok

sys.exit(0 if ok else 1)
