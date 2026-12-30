"""Launches vLLM's Triton attention with tile sizes that suit Apple GPUs. The
kernels are vLLM's own, unchanged."""

from vllm.v1.attention.ops import triton_unified_attention

# Gives the query rows of a program when each sequence has one new token. A
# program then holds only the query heads of one KV head for that token, and
# masks its other rows. 8 is the fewest rows that a simdgroup_matrix dot takes.
DECODE_ROWS = 8
# Gives the KV tokens in a tile of such a program. vLLM's batch-invariant mode
# needs the tile of vLLM's 2-D launch here, because mixed batches get that one,
# and another tile changes the rounding.
DECODE_TILE = 32
# Gives the most segments that split one sequence.
SEGMENTS = 4
# Gives the query rows and the KV tokens of a program for long prompts.
PREFILL_ROWS = 32
PREFILL_TILE = 16
# Gives the fewest programs of PREFILL_ROWS that the new tokens must fill, as a
# mean over the sequences. With fewer, too many rows are masked.
PREFILL_PROGRAMS = 4
# Gives the largest head whose tiles of 16-bit keys and values fit in 32 KB of
# threadgroup memory.
MAX_HEAD_SIZE = 128


def launch_sizes(arguments):
    """Returns the constants to change in `arguments`, those of a
    kernel_unified_attention launch, or {} to keep vLLM's launch."""
    query = arguments["query_ptr"]
    tokens, num_seqs = query.shape[0], arguments["num_seqs"]
    heads = arguments["num_queries_per_kv"]
    if (arguments["HEAD_SIZE_PADDED"] > MAX_HEAD_SIZE
            or query.element_size() != 2
            or arguments["key_cache_ptr"].element_size() != 2
            # Tensor descriptors need tiles that fit in one KV block.
            or arguments["USE_TD"]):
        return {}
    if tokens == num_seqs and heads <= DECODE_ROWS:
        return {"BLOCK_M": DECODE_ROWS, "BLOCK_Q": DECODE_ROWS // heads,
                "TILE_SIZE": DECODE_TILE,
                "NUM_SEGMENTS_PER_SEQ": min(SEGMENTS, arguments["NUM_SEGMENTS_PER_SEQ"])}
    # The 3-D mode has at most 8 new tokens in each sequence. In vLLM's
    # batch-invariant mode, the sizes must not depend on the other sequences.
    if (not arguments["IS_3D"] and heads <= PREFILL_ROWS
            and not triton_unified_attention.is_batch_invariant):
        block_q = PREFILL_ROWS // heads
        if tokens // block_q >= PREFILL_PROGRAMS * num_seqs:
            return {"BLOCK_M": PREFILL_ROWS, "BLOCK_Q": block_q, "TILE_SIZE": PREFILL_TILE}
    return {}


class AttentionKernel:
    """Stands in for kernel_unified_attention, and makes the changes of
    launch_sizes to each launch."""

    def __init__(self, kernel):
        self.kernel = kernel
        # Keeps the changes for the reduce_segments launch that follows.
        self.changes = {}

    def __getitem__(self, grid):
        def launch(**arguments):
            changes = launch_sizes(arguments)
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
