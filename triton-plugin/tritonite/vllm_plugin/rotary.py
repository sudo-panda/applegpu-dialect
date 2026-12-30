"""Gives vLLM a rotary position embedding (RoPE) that runs as one Triton
kernel. Importing this module registers it with vLLM."""

import torch
import triton
import triton.language as tl
from vllm.logger import init_logger
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

# vLLM prints only the messages of loggers under "vllm".
logger = init_logger("vllm.tritonite")

DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def rotate(row, cos, sin, HALF: tl.constexpr):
    """Rotates one head of one token in place: element i of its first half
    and element i of its second half are a pair, which turns by angle i."""
    first = row + tl.arange(0, HALF)
    second = first + HALF
    x = tl.load(first)
    y = tl.load(second)
    tl.store(first, x * cos - y * sin)
    tl.store(second, y * cos + x * sin)


@triton.jit
def rope_kernel(query, key, cos_sin_cache, positions, query_stride, key_stride,
                QUERY_HEADS: tl.constexpr, HALF: tl.constexpr):
    """Rotates `query` and `key` in place. Each program takes one token and
    one head, and the key's heads come after the query's."""
    head = tl.program_id(0)
    token = tl.program_id(1)
    # Row p of the cache holds the cosines of position p, then its sines.
    angles = cos_sin_cache + tl.load(positions + token) * (2 * HALF) + tl.arange(0, HALF)
    cos = tl.load(angles)
    sin = tl.load(angles + HALF)
    if head < QUERY_HEADS:
        rotate(query + token * query_stride + head * (2 * HALF), cos, sin, HALF)
    else:
        rotate(key + token * key_stride + (head - QUERY_HEADS) * (2 * HALF), cos, sin, HALF)


@RotaryEmbedding.register_oot
class AppleGPURotaryEmbedding(RotaryEmbedding):
    """vLLM's RotaryEmbedding with rope_kernel. vLLM makes this class in place
    of RotaryEmbedding itself, but not in place of its subclasses."""

    def supports_heads(self):
        """Returns whether rope_kernel can rotate this layer's heads. It
        rotates whole heads whose halves are a power of two, the size that
        tl.arange needs."""
        half = self.head_size // 2
        return (self.is_neox_style
                and self.rotary_dim == self.head_size == 2 * half
                and half & (half - 1) == 0)

    def is_on(self):
        """Returns whether vLLM sends this layer's calls to forward_oot. vLLM
        decides it once, from the custom_ops of the engine that makes the
        layer, and later engines can reuse the layer."""
        return self._forward_method == self.forward_oot

    def supports(self, positions, query, key):
        """Returns whether rope_kernel can rotate these tensors."""
        return (key is not None
                and self.supports_heads()
                and positions.ndim == 1
                and positions.dtype == torch.int64
                and positions.is_contiguous()
                and query.dtype in DTYPES
                and key.dtype == query.dtype
                and all(t.device.type == "mps" and t.ndim == 2 and t.stride(1) == 1
                        for t in (query, key)))

    def forward_oot(self, positions, query, key=None):
        """Rotates `query` and `key` in place and returns them, as vLLM's CUDA
        kernel does. Uses vLLM's PyTorch code when supports is false."""
        if not self.supports(positions, query, key):
            return self.forward_native(positions, query, key)
        query_heads = query.shape[1] // self.head_size
        key_heads = key.shape[1] // self.head_size
        rope_kernel[(query_heads + key_heads, positions.shape[0])](
            query, key, self._match_cos_sin_cache_dtype(query), positions,
            query.stride(0), key.stride(0), QUERY_HEADS=query_heads,
            HALF=self.head_size // 2, num_warps=1)
        return query, key


def check_cache_size(model, max_model_len):
    """Rejects a model whose RoPE cache has fewer than `max_model_len`
    positions. rope_kernel does not check its positions, since reading them on
    the CPU would make each launch wait for the GPU. Only warns when the kernel
    is off, since vLLM's PyTorch code raises an error past the cache. Skips
    layers that rotate a part of each head, as for images."""
    for module in model.modules():
        if isinstance(module, AppleGPURotaryEmbedding) and module.supports_heads():
            size = module.cos_sin_cache.shape[0]
            if max_model_len <= size:
                continue
            message = (f"max_model_len={max_model_len} is larger than the {size} "
                       "positions of the model's RoPE cache")
            if module.is_on():
                raise ValueError(message)
            logger.warning("%s. A longer request fails while the engine runs.", message)
