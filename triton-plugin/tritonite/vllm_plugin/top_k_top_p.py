"""Launches vLLM's Triton top-k and top-p with tiles that fit in the threadgroup
memory of Apple GPUs. The kernel is vLLM's own, unchanged."""

import functools

from vllm.v1.sample.ops.topk_topp_triton import _topk_topp

# Gives the constants to change in each launch. A scan of a tile takes 8 bytes
# of threadgroup memory per logit, so 4096 logits fill the 32 KB. BLOCK_SIZE
# tiles the vocabulary, and BLOCK_SIZE_TRUNC the logits that can still win.
SIZES = {"BLOCK_SIZE": 4096, "BLOCK_SIZE_TRUNC": 4096, "num_warps": 16}


def install():
    """Wraps the function that gives vLLM the grid and the constants of each
    launch, once."""
    dispatch = _topk_topp._dispatch_fn
    if hasattr(dispatch, "__wrapped__"):
        return

    @functools.wraps(dispatch)
    def dispatch_small_tiles(*args, **kwargs):
        grid, constants = dispatch(*args, **kwargs)
        return grid, constants | SIZES

    _topk_topp._dispatch_fn = dispatch_small_tiles
