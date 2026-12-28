# Checks that the platform's rotary embedding gives the same bits as vLLM's
# PyTorch version on the CPU. Both round each product and each sum to the
# tensor's type, so no tolerance is needed. In f32 the GPU can fuse a product
# with the sum, which skips one rounding, so f32 has a tolerance.
#
# REQUIRES: apple-triton-plugin, tritonite, vllm, mps, vllm-tritonite
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     VLLM_PLUGINS=tritonite %triton_python %s | FileCheck %s

import sys

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

from tritonite.vllm_plugin import rotary

MAX_POSITION = 4096
launches = 0
kernel = rotary.rope_kernel


class CountedKernel:
    """Counts the launches of rope_kernel, to tell it from the fallback."""

    def __getitem__(self, grid):
        global launches
        launches += 1
        return kernel[grid]


rotary.rope_kernel = CountedKernel()


def run(label, dtype, tokens, query_heads, key_heads, head_size, packed=False, tol=0.0, **changes):
    """Rotates random tensors and prints "<label>: kernel ok", "<label>:
    fallback ok" or "<label>: FAIL". With `packed`, the query and the key are
    slices of one tensor, whose other columns must not change."""
    options = dict(head_size=head_size, rotary_dim=head_size, base=1e6, is_neox_style=True,
                   max_position_embeddings=MAX_POSITION, dtype=dtype) | changes
    # vLLM's default config must leave the platform's version enabled.
    with set_current_vllm_config(VllmConfig()):
        rope = RotaryEmbedding(**options)
    torch.manual_seed(0)
    widths = [query_heads * head_size, key_heads * head_size, 64]
    source = torch.randn(tokens, sum(widths)).to(dtype)
    # The last position reads the last row of the cache.
    positions = torch.randint(0, MAX_POSITION, (tokens,))
    positions[-1:] = MAX_POSITION - 1
    query, key, rest = source.split(widths, dim=1)
    expected = rope.forward_native(positions, query, key)

    before = launches
    rope = rope.to("mps")
    on_gpu = source.to("mps")
    query, key, _ = on_gpu.split(widths, dim=1)
    if not packed:
        query, key = query.clone(), key.clone()
    actual = rope(positions.to("mps"), query, key)
    ok = all(torch.allclose(a.cpu(), e, rtol=0, atol=tol)
             for a, e in zip(actual, expected, strict=True))
    ok &= torch.equal(on_gpu[:, -widths[2]:].cpu(), rest)
    path = "kernel" if launches > before else "fallback"
    print(f"{label}: {path + ' ok' if ok else 'FAIL'}")
    return ok


# Qwen3-0.6B's shapes: a decode step of one token, and a prefill.
ok = run("decode", torch.bfloat16, 1, 16, 8, 128)
# CHECK: decode: kernel ok
ok &= run("prefill", torch.bfloat16, 300, 16, 8, 128)
# CHECK: prefill: kernel ok

# The query and the key as models without a norm on them pass them: slices of
# one projection, so a row is longer than its heads.
ok &= run("packed", torch.bfloat16, 33, 32, 8, 64, packed=True)
# CHECK: packed: kernel ok

# Head counts that are odd or not a power of two.
ok &= run("odd heads", torch.float16, 5, 9, 3, 64)
# CHECK: odd heads: kernel ok

ok &= run("f32", torch.float32, 7, 4, 4, 128, tol=1e-6)
# CHECK: f32: kernel ok

# The kernel does not rotate a part of a head, interleaved pairs, or heads
# whose halves are not a power of two.
ok &= run("partial", torch.bfloat16, 5, 4, 4, 64, rotary_dim=32)
# CHECK: partial: fallback ok
ok &= run("interleaved", torch.bfloat16, 5, 4, 4, 64, is_neox_style=False)
# CHECK: interleaved: fallback ok
ok &= run("head size 96", torch.bfloat16, 5, 4, 4, 96)
# CHECK: head size 96: fallback ok

sys.exit(0 if ok else 1)
