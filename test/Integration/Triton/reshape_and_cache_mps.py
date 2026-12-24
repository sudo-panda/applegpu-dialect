# Checks that vLLM's KV-cache write, reshape_and_cache_kernel_flash, runs on
# MPS tensors through test/runners/run_kernel.py, and copies each token's key
# and value into its slot of the paged KV cache.
#
# The constants are the ones vLLM's triton_reshape_and_cache_flash picks for
# Qwen3-0.6B with kv_cache_dtype "auto": 8 KV heads, head size 128, KV blocks
# of 16 tokens, TILE_SIZE = 1024 (the smallest power of 2 that holds 8 * 128
# values) and 16 warps. The grid is vLLM's: (tokens, 1 tile). Each program
# copies one token's 1024 keys and 1024 values. The test launches the kernel
# itself, because that wrapper asks CUDA for the GPU's compute capability.
#
# The cache is laid out as vLLM's Triton attention backend views it in vLLM's
# default layout. One tensor holds, for each block, slot and head, the 128
# keys and then the 128 values. key_cache and value_cache are its two halves,
# [blocks, 16 slots, 8 heads, 128]. key and value are views into one tensor of
# each token's query, key and value, as the model's QKV projection makes them,
# so their token stride is 4096, not 1024. Each stride is a multiple of 16,
# and the kernel is compiled for that (`divisible`), as Triton's launcher does
# for vLLM.
#
# Slot s is entry s % 16 of block s // 16. A slot of -1 marks a padding
# token, which the kernel skips. The write only copies values, so the cache
# must equal torch's copy exactly. The cache starts as NaN, so a slot that the
# kernel writes by mistake, or misses, fails the check. One more NaN block on
# each side of the cache (a margin block) is checked too. A token with slot -1
# that the kernel did not skip would write the margin block before the cache,
# since Triton's // and % round toward zero (block 0, entry -1).
#
# REQUIRES: apple-triton-plugin, mps, vllm
# RUN: %triton_python %s %apple_triton_plugin | FileCheck %s

import sys

import torch

import run_kernel
import triton_to_ttgir

# vLLM's kernels load only with a Triton backend named "cpu", as the usage
# text of triton_to_ttgir.py says, so this comes before vLLM's import.
triton_to_ttgir.keep_vllm_triton_on()
from vllm.v1.attention.ops import triton_reshape_and_cache_flash  # noqa: E402

Q_HEADS, KV_HEADS, HEAD_SIZE, BLOCK_SIZE = 16, 8, 128, 16
NUM_BLOCKS = 32  # KV blocks in the cache
TILE_SIZE = 1024

DIVISIBLE = ("key_stride", "value_stride", "block_stride", "head_stride", "page_stride")


def compile_for(element):
    """Compiles the kernel for caches of the Triton type `element`."""
    return run_kernel.Kernel(
        triton_reshape_and_cache_flash.reshape_and_cache_kernel_flash, sys.argv[1],
        {"key_ptr": f"*{element}", "value_ptr": f"*{element}",
         "key_cache_ptr": f"*{element}", "value_cache_ptr": f"*{element}",
         "slot_mapping_ptr": "*i64", "k_scale": "*fp32", "v_scale": "*fp32",
         "key_stride": "i64", "value_stride": "i64", "block_stride": "i64",
         "head_stride": "i64", "dim_stride_k": "i64", "dim_stride_v": "i64",
         "page_stride": "i64"},
        constexprs={"num_heads": KV_HEADS, "head_size": HEAD_SIZE,
                    "block_size": BLOCK_SIZE, "x": 1, "USE_HEAD_MAJOR_LAYOUT": False,
                    "INTERLEAVED_V_PACK_FACTOR": 0, "FP8_KV_CACHE": False,
                    "TILE_SIZE": TILE_SIZE},
        divisible=DIVISIBLE, num_warps=16)


kernels = {torch.bfloat16: compile_for("bf16"), torch.float16: compile_for("fp16")}


def check_write(label, slots, dtype=torch.bfloat16):
    """Writes one token for each entry of `slots` into a NaN cache, and checks
    the cache and its margin blocks against torch's copy."""
    torch.manual_seed(0)
    tokens = len(slots)
    qkv = torch.randn(tokens, (Q_HEADS + 2 * KV_HEADS) * HEAD_SIZE, dtype=dtype)
    # Holds the cache between its two margin blocks.
    padded = torch.full((NUM_BLOCKS + 2, BLOCK_SIZE, KV_HEADS, 2 * HEAD_SIZE), float("nan"),
                        dtype=dtype)
    slot_mapping = torch.tensor(slots, dtype=torch.int64)

    def split(qkv, padded):
        """Returns key, value, key_cache and value_cache, as views of `qkv`
        and of the cache inside `padded`."""
        q_size, kv_size = Q_HEADS * HEAD_SIZE, KV_HEADS * HEAD_SIZE
        key = qkv[:, q_size:q_size + kv_size].view(tokens, KV_HEADS, HEAD_SIZE)
        value = qkv[:, q_size + kv_size:].view(tokens, KV_HEADS, HEAD_SIZE)
        return key, value, *padded[1:-1].split(HEAD_SIZE, dim=-1)

    # Makes torch's copy on the CPU.
    expected = padded.clone()
    key, value, key_cache, value_cache = split(qkv, expected)
    written = slot_mapping >= 0
    blocks, offsets = slot_mapping[written] // BLOCK_SIZE, slot_mapping[written] % BLOCK_SIZE
    key_cache[blocks, offsets] = key[written]
    value_cache[blocks, offsets] = value[written]

    # Runs the same write on the GPU.
    qkv, padded, slot_mapping = (t.to("mps") for t in (qkv, padded, slot_mapping))
    key, value, key_cache, value_cache = split(qkv, padded)
    one = torch.ones(1, device="mps")  # the unused FP8 scales
    kernels[dtype](
        (tokens, 1), key_ptr=key, value_ptr=value, key_cache_ptr=key_cache,
        value_cache_ptr=value_cache, slot_mapping_ptr=slot_mapping, k_scale=one,
        v_scale=one, key_stride=key.stride(0), value_stride=value.stride(0),
        block_stride=key_cache.stride(0), head_stride=key_cache.stride(2), dim_stride_k=0,
        dim_stride_v=0, page_stride=key_cache.stride(1))
    return run_kernel.check(label, padded, expected)


passed = True

# Prefill of one prompt of 37 tokens, in consecutive slots from slot 40: the
# end of block 2, all of block 3, and the start of block 4.
passed &= check_write("prefill", list(range(40, 77)))
# CHECK: prefill: ok

# The same prefill with f16 keys and values.
passed &= check_write("prefill f16", list(range(40, 77)), torch.float16)
# CHECK-NEXT: prefill f16: ok

# Decode: one new token for each of 5 sequences, in different blocks, at
# entry 0, 1 or 15 of its block. Slot 511 is the last slot of the cache.
passed &= check_write("decode", [0, 17, 95, 255, 511])
# CHECK-NEXT: decode: ok

# Padding: tokens with slot -1, as at the end of a padded batch, are skipped.
# Their keys and values must not reach the cache or the margin blocks, which
# stay NaN.
passed &= check_write("padding", [3, -1, 200, -1, -1, 64])
# CHECK-NEXT: padding: ok

sys.exit(0 if passed else 1)
