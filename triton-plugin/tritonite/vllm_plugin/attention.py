"""Launches vLLM's Triton attention with tile sizes that suit Apple GPUs when
each sequence has one new token. The kernels are vLLM's own, unchanged."""

from vllm.v1.attention.ops import triton_unified_attention

# Gives the query rows of a program. A program holds only the query heads of
# one KV head for its one token, and masks its other rows. 8 is the fewest rows
# that a simdgroup_matrix dot takes.
ROWS = 8
# Gives the KV tokens in a tile.
TILE = 32
# Gives the most segments that split one sequence.
SEGMENTS = 4
# Gives the largest head whose tiles of 16-bit keys and values fit in 32 KB of
# threadgroup memory.
MAX_HEAD_SIZE = 128


def decode_launch(arguments):
    """Returns the constants to change in `arguments`, those of a
    kernel_unified_attention launch, or {} to keep vLLM's launch."""
    query = arguments["query_ptr"]
    heads = arguments["num_queries_per_kv"]
    if (query.shape[0] != arguments["num_seqs"]
            or heads > ROWS
            or arguments["HEAD_SIZE_PADDED"] > MAX_HEAD_SIZE
            or query.element_size() != 2
            or arguments["key_cache_ptr"].element_size() != 2
            # Tensor descriptors need tiles that fit in one KV block.
            or arguments["USE_TD"]):
        return {}
    return {"BLOCK_M": ROWS, "BLOCK_Q": ROWS // heads, "TILE_SIZE": TILE,
            "NUM_SEGMENTS_PER_SEQ": min(SEGMENTS, arguments["NUM_SEGMENTS_PER_SEQ"])}


class AttentionKernel:
    """Stands in for kernel_unified_attention, and makes the changes of
    decode_launch to each launch."""

    def __init__(self, kernel):
        self.kernel = kernel
        # Keeps the changes for the reduce_segments launch that follows.
        self.changes = {}

    def __getitem__(self, grid):
        def launch(**arguments):
            changes = decode_launch(arguments)
            # Only the 3-D mode has a reduce_segments launch.
            self.changes = changes if arguments["IS_3D"] else {}
            if not changes:
                return self.kernel[grid](**arguments)
            # vLLM's own bound on the query blocks, with the new BLOCK_Q.
            blocks = (arguments["query_ptr"].shape[0] // changes["BLOCK_Q"]
                      + arguments["num_seqs"])
            segments = (changes["NUM_SEGMENTS_PER_SEQ"],) if arguments["IS_3D"] else ()
            return self.kernel[(blocks, grid[1], *segments)](**arguments | changes)
        return launch


class ReduceKernel:
    """Stands in for reduce_segments, which must read the segments with the
    sizes that `attention`, an AttentionKernel, wrote them with."""

    def __init__(self, kernel, attention):
        self.kernel = kernel
        self.attention = attention

    def __getitem__(self, grid):
        def launch(**arguments):
            # Uses the changes once, because vLLM also reduces the segments of
            # other attention kernels.
            changes, self.attention.changes = self.attention.changes, {}
            shared = {name: value for name, value in changes.items() if name in arguments}
            return self.kernel[grid](**arguments | shared)
        return launch


def install():
    """Puts both stand-ins in the module of vLLM's unified_attention, once."""
    module = triton_unified_attention
    if isinstance(module.kernel_unified_attention, AttentionKernel):
        return
    module.kernel_unified_attention = AttentionKernel(module.kernel_unified_attention)
    module.reduce_segments = ReduceKernel(module.reduce_segments,
                                          module.kernel_unified_attention)
