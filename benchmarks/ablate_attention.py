"""Measures attention's share of Qwen3-0.6B's time on one arm of the benchmark.

Usage: <python> -I benchmarks/ablate_attention.py <mps|applegpu> <full|skip> <out.json>
  mps        arm A, vllm-metal's MPS backend
  applegpu   arm B, our vLLM platform, with this checkout's build (arms.py)
  full       times generation with the arm's attention
  skip       times it with attention replaced by output.zero_() and no KV-cache
             write, so the outputs are wrong
  out.json   gets the arm, the mode and every time
  <python>   the repository's .venv/bin/python (utils/setup.sh --with-vllm) or
             another with vLLM and vllm-metal; a worktree has no .venv, so use
             the main checkout's
The model must be in the Hugging Face cache.
"""

import json
import os
import statistics
import sys
import time

if len(sys.argv) != 4 or sys.argv[1] not in ("mps", "applegpu") \
        or sys.argv[2] not in ("full", "skip"):
    sys.exit(__doc__)

ARM, MODE, OUT = sys.argv[1:]
REPS = 3

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arms  # noqa: E402

arms.setup(ARM)

import random  # noqa: E402

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402


def _skip(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **k):
    return output.zero_()


# Skips attention and the KV-cache write. vllm-metal's MPSAttentionImpl.forward
# also writes the cache, but vLLM calls TritonAttentionImpl.do_kv_cache_update
# separately.
if MODE == "skip" and ARM == "mps":
    from vllm_metal.pytorch_backend import attention as mps_attention

    mps_attention.MPSAttentionImpl.forward = _skip
elif MODE == "skip":
    from vllm.v1.attention.backends import triton_attn

    triton_attn.TritonAttentionImpl.forward = _skip
    triton_attn.TritonAttentionImpl.do_kv_cache_update = lambda self, *a, **k: None

llm = LLM(**arms.ENGINE_ARGS)

rng = random.Random(713)


def prompts(n, length):
    return [
        TokensPrompt(prompt_token_ids=[rng.randrange(1000, 100000) for _ in range(length)])
        for _ in range(n)
    ]


def timed(batch, max_tokens):
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True, temperature=0)
    start = time.perf_counter()
    outs = llm.generate(batch, params, use_tqdm=False)
    elapsed = time.perf_counter() - start
    assert all(len(o.outputs[0].token_ids) == max_tokens for o in outs)
    return elapsed


def measure(name, n, length, max_tokens):
    batch = prompts(n, length)
    timed(batch, max_tokens)  # warmup
    times = [timed(batch, max_tokens) for _ in range(REPS)]
    print(f"{ARM} {MODE} {name}: {[round(t, 3) for t in times]}", flush=True)
    return times


results = {"arm": ARM, "mode": MODE, "reps": REPS}
# Prefill: one 4096-token prompt, one output token.
results["prefill_4096_b1"] = measure("prefill_4096_b1", 1, 4096, 1)
# Decode: (time for 257 tokens - time for 1 token) / 256, after a 512-token prompt.
for n in (1, 8):
    one = measure(f"prompt_512_b{n}_1tok", n, 512, 1)
    many = measure(f"prompt_512_b{n}_257tok", n, 512, 257)
    results[f"prompt_512_b{n}_1tok"] = one
    results[f"prompt_512_b{n}_257tok"] = many
    results[f"decode_step_ms_b{n}"] = [
        (m - statistics.median(one)) / 256 * 1000 for m in many
    ]

with open(OUT, "w") as f:
    json.dump(results, f, indent=1)
print(json.dumps({k: v for k, v in results.items() if k.startswith("decode")}, indent=1))
