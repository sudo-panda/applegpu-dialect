"""Measures whether memory grows while vLLM serves Qwen3-0.6B on one arm of
the benchmark, over many requests in one process.

Usage: <python> -I benchmarks/serve_memory.py [--warmup N] [--requests N]
           <mps|applegpu> <out.json>
  mps          arm A, vllm-metal's MPS backend
  applegpu     arm B, our vLLM platform, with this checkout's build (arms.py)
  --warmup N   warm-up requests, at least 8 (default 100)
  --requests N steady-state requests (default 500)
  out.json     gets the arguments, the measures after each batch, and the
               growth of each measure
  <python>     the repository's .venv/bin/python (utils/setup.sh --with-vllm)
               or another with vLLM and vllm-metal; a worktree has no .venv, so
               use the main checkout's
The model must be in the Hugging Face cache.
"""

import argparse
import ctypes
import gc
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arms  # noqa: E402

MAX_PROMPT = 1500
MAX_OUTPUT = 128
MAX_BATCH = 8
PENALTIES = ({"repetition_penalty": 1.3}, {"frequency_penalty": 0.8},
             {"presence_penalty": 0.8})
# The measures after each batch, in bytes: rss, the resident memory; footprint,
# what macOS charges to the process, MPS buffers included; malloc, the bytes in
# use in all malloc zones; mps, the live MPS tensors; driver, all that Metal
# holds for MPS. blocks counts the blocks of Python's own allocator.
MEASURES = ("rss", "footprint", "malloc", "blocks", "mps", "driver")

parser = argparse.ArgumentParser(usage=__doc__)
parser.add_argument("arm", choices=arms.ARMS)
parser.add_argument("out")
parser.add_argument("--warmup", type=int, default=100)
parser.add_argument("--requests", type=int, default=500)
args = parser.parse_args()
if args.warmup < MAX_BATCH or args.requests < 1:
    parser.error(f"--warmup must be at least {MAX_BATCH}, the first batch, "
                 "and --requests at least 1")

arms.setup(args.arm)

import torch  # noqa: E402
import triton  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
RUSAGE_INFO_V0 = 0


class RUsageInfoV0(ctypes.Structure):
    """Mirrors macOS's struct rusage_info_v0, which proc_pid_rusage fills."""
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in ("user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups",
                     "pageins", "wired_size", "resident_size", "phys_footprint",
                     "proc_start_abstime", "proc_exit_abstime")]


class MallocStatistics(ctypes.Structure):
    """Mirrors macOS's malloc_statistics_t, which malloc_zone_statistics fills."""
    _fields_ = [("blocks_in_use", ctypes.c_uint), ("size_in_use", ctypes.c_size_t),
                ("max_size_in_use", ctypes.c_size_t), ("size_allocated", ctypes.c_size_t)]


LIBC.malloc_zone_statistics.argtypes = [ctypes.c_void_p, ctypes.POINTER(MallocStatistics)]
LIBC.malloc_zone_statistics.restype = None


def process_memory():
    """Returns this process's resident memory and physical footprint, from
    proc_pid_rusage, and the bytes in use in all malloc zones, from
    malloc_zone_statistics."""
    info = RUsageInfoV0()
    if LIBC.proc_pid_rusage(os.getpid(), RUSAGE_INFO_V0, ctypes.byref(info)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    heap = MallocStatistics()
    LIBC.malloc_zone_statistics(None, ctypes.byref(heap))
    return info.resident_size, info.phys_footprint, heap.size_in_use


kernels = 0


def count_kernel(**_):
    """Counts each kernel that Triton compiles or reads from its cache."""
    global kernels
    kernels += 1


triton.knobs.compilation.listener = count_kernel


def sample(requests):
    """Returns the measures after `requests` requests, once the GPU is idle
    and Python's garbage is collected."""
    torch.mps.synchronize()
    gc.collect()
    rss, footprint, heap = process_memory()
    return {"requests": requests, "rss": rss, "footprint": footprint, "malloc": heap,
            "blocks": sys.getallocatedblocks(), "mps": torch.mps.current_allocated_memory(),
            "driver": torch.mps.driver_allocated_memory(), "kernels": kernels}


def make_batch(rng, size, longest):
    """Returns `size` random requests as prompts and their SamplingParams,
    each with the longest prompt and output when `longest` is set. Half decode
    greedily, and one in four has a penalty. Arm A drops the penalties, because
    vllm-metal's MPS backend rejects them, but draws the same numbers."""
    prompts, params = [], []
    for _ in range(size):
        length = MAX_PROMPT if longest else rng.randint(1, MAX_PROMPT)
        tokens = MAX_OUTPUT if longest else rng.randint(1, MAX_OUTPUT)
        options = rng.choice(PENALTIES) if rng.random() < 0.25 else {}
        if args.arm == "mps":
            options = {}
        temperature = 0.0 if rng.random() < 0.5 else 1.0
        prompts.append(TokensPrompt(
            prompt_token_ids=[rng.randrange(1000, 100000) for _ in range(length)]))
        params.append(SamplingParams(max_tokens=tokens, ignore_eos=True,
                                     temperature=temperature, **options))
    return prompts, params


def slope(points):
    """Returns the least-squares slope of y over x for the (x, y) `points`."""
    n = len(points)
    mean_x = sum(x for x, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    sxx = sum((x - mean_x) ** 2 for x, _ in points)
    return sum((x - mean_x) * (y - mean_y) for x, y in points) / sxx


llm = LLM(**arms.ENGINE_ARGS)
rng = random.Random(713)
# Sends the warm-up requests, then the steady-state ones, in batches of 1 to
# MAX_BATCH. The first batch has the longest requests, so that the largest
# activations come first.
samples = [sample(0)]
done = 0
total = args.warmup + args.requests
while done < total:
    if done == 0:
        prompts, params = make_batch(rng, MAX_BATCH, longest=True)
    else:
        end = args.warmup if done < args.warmup else total
        prompts, params = make_batch(rng, min(rng.randint(1, MAX_BATCH), end - done),
                                     longest=False)
    outputs = llm.generate(prompts, params, use_tqdm=False)
    assert all(len(o.outputs[0].token_ids) == p.max_tokens for o, p in zip(outputs, params))
    done += len(prompts)
    samples.append(sample(done))
    print(json.dumps(samples[-1]), flush=True)

warm = next(s for s in samples if s["requests"] == args.warmup)
steady = [s for s in samples if s["requests"] >= args.warmup]
# Gives the growth of each measure over the warm-up, per 100 requests in the
# steady state (the least-squares slope over its batches), and over the whole
# steady state.
growth = {}
for measure in MEASURES:
    growth[measure] = {
        "warmup": warm[measure] - samples[0][measure],
        "per_100_requests": 100 * slope([(s["requests"], s[measure]) for s in steady]),
        "steady_net": steady[-1][measure] - warm[measure],
    }
growth["kernels"] = {"warmup": warm["kernels"],
                     "steady": steady[-1]["kernels"] - warm["kernels"]}

with open(args.out, "w") as f:
    json.dump({"arm": args.arm, "warmup": args.warmup, "requests": args.requests,
               "samples": samples, "growth": growth},
              f, indent=1)

print(f"{args.arm}: {args.warmup} warm-up requests, then {args.requests} in the steady state")
print(f"{'measure':10} {'warm-up':>12} {'per 100':>12} {'steady net':>12}  (MiB; blocks: count)")
for measure in MEASURES:
    scale = 1 if measure == "blocks" else 2**20
    g = growth[measure]
    print(f"{measure:10} {g['warmup'] / scale:12.3f} {g['per_100_requests'] / scale:12.3f} "
          f"{g['steady_net'] / scale:12.3f}")
print(f"kernels    {growth['kernels']['warmup']:12d} {'':12} {growth['kernels']['steady']:12d}")
