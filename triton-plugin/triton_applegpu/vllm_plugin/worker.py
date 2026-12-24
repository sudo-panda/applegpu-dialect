"""The vLLM worker of the plugin: vLLM's GPU model runner on PyTorch's MPS
device."""

import contextlib
import time
from functools import partial

import torch
from vllm.config import set_current_vllm_config
from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.gpu import block_table, input_batch, model_runner
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from triton_applegpu.driver import max_buffer_length

PAD_SLOT_ID = -1


def token_requests(query_start_loc, num_reqs, num_tokens):
    """Gives, for each of the first num_tokens tokens, the index of its
    request in query_start_loc, and whether the token belongs to a request:
    tokens at or after query_start_loc[num_reqs] are padding."""
    tokens = torch.arange(num_tokens, device=query_start_loc.device)
    ends = query_start_loc[1:num_reqs + 1].long()
    requests = torch.searchsorted(ends, tokens, right=True)
    return tokens, requests.clamp(max=max(num_reqs - 1, 0)), requests < num_reqs


def prepare_pos_seq_lens(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens):
    """Writes each request's sequence length (computed tokens + new tokens)
    and each new token's position, as _prepare_pos_seq_lens_kernel does.
    seq_lens past the batch become 0, and positions of padding tokens stay."""
    num_reqs = idx_mapping.shape[0]
    computed = num_computed_tokens[idx_mapping.long()].long()
    starts = query_start_loc[:num_reqs].long()
    seq_lens[:num_reqs] = (computed + query_start_loc[1:num_reqs + 1].long() - starts).to(seq_lens.dtype)
    seq_lens[num_reqs:] = 0
    tokens, requests, real = token_requests(query_start_loc, num_reqs, pos.shape[0])
    if num_reqs > 0:
        positions = computed[requests] + tokens - starts[requests]
        pos.copy_(torch.where(real, positions.to(pos.dtype), pos))


def gather_block_tables(self, idx_mapping, num_reqs_padded, out=None, out_ptrs=None,
                        num_computed_tokens=None):
    """Copies the batch's block-table rows into the forward pass's tables,
    as _gather_block_tables_kernel does: each row's first num_blocks entries,
    with entries below a sliding window as block 0, and padded rows all 0.
    Entries past num_blocks stay."""
    if self.num_kv_cache_groups == 0:
        return ()
    mask_window = self.has_sliding_window_groups and num_computed_tokens is not None
    num_reqs = idx_mapping.shape[0]
    num_rows = num_reqs_padded
    if out is None:
        out = tuple(self.input_block_tables)
        num_rows = max(num_rows, self._num_dirty_rows)
        self._num_dirty_rows = num_reqs
    requests = idx_mapping.long()
    for group, (src, dst) in enumerate(zip(self.block_tables, out)):
        width = dst.shape[1]
        columns = torch.arange(width, device=dst.device)
        num_blocks = self.num_blocks.gpu[group, requests].long()[:, None]
        rows = src.gpu[requests, :width]
        reach = self._sliding_window_reach[group]
        if mask_window and reach > 0:
            first = num_computed_tokens[requests].long()
            num_null = (first - reach).clamp(min=0) // self.block_sizes[group]
            rows = torch.where(columns >= num_null[:, None], rows, 0)
        dst[:num_reqs] = torch.where(columns < num_blocks, rows, dst[:num_reqs])
        dst[num_reqs:num_rows] = 0
    return tuple(bt[:num_reqs_padded] for bt in out)


def compute_slot_mappings(self, idx_mapping, query_start_loc, positions, num_tokens_padded,
                          out=None):
    """Writes each new token's KV-cache slot (block number * block size +
    offset in the block), as _compute_slot_mappings_kernel does without
    context parallelism. Tokens of no request, of a dummy request (index
    -1) or of a group without slot mapping get PAD_SLOT_ID."""
    slot_mappings = self.slot_mappings if out is None else out
    if self.num_kv_cache_groups == 0:
        return slot_mappings[:, :num_tokens_padded]
    if self.cp_size != 1:
        raise NotImplementedError("the applegpu platform has no context parallelism")
    num_reqs = idx_mapping.shape[0]
    count = min(positions.shape[0], slot_mappings.shape[1])
    _, requests, real = token_requests(query_start_loc, num_reqs, count)
    states = idx_mapping[requests].long() if num_reqs > 0 else requests
    real &= states >= 0
    tokens = positions[:count].long()
    for group, table in enumerate(self.block_tables):
        slot_mappings[group, count:] = PAD_SLOT_ID
        if not self._slot_mapping_enabled[group]:
            slot_mappings[group, :count] = PAD_SLOT_ID
            continue
        size = self.block_sizes[group]
        index = (tokens // size).clamp(0, table.gpu.shape[1] - 1)
        blocks = table.gpu[states.clamp(min=0), index].long()
        slots = torch.where(real, blocks * size + tokens % size, PAD_SLOT_ID)
        slot_mappings[group, :count] = slots
    return slot_mappings[:, :num_tokens_padded]


def install():
    """Changes torch and vLLM so that vLLM's GPU model runner runs on MPS:
    - torch.cuda.Stream, Event, current_stream, set_stream and the context
      torch.cuda.stream(s) become PyTorch's MPS versions, since the runner
      names CUDA streams and events.
    - torch.cuda.get_device_capability returns (8, 0), since vLLM's KV-cache
      write picks its tile size from it: tiles of at most 512 elements.
    - prepare_pos_seq_lens, BlockTables.gather_block_tables and
      BlockTables.compute_slot_mappings run in torch (the functions above),
      since the backend cannot compile their kernels.
    """
    torch.cuda.Stream = torch.Stream
    torch.cuda.Event = partial(torch.Event, device="mps")
    torch.cuda.current_stream = partial(torch.accelerator.current_stream)
    torch.cuda.set_stream = partial(torch.accelerator.set_stream)
    torch.cuda.stream = lambda stream: contextlib.nullcontext() if stream is None else stream
    torch.cuda.get_device_capability = lambda device=None: (8, 0)
    input_batch.prepare_pos_seq_lens = prepare_pos_seq_lens
    model_runner.prepare_pos_seq_lens = prepare_pos_seq_lens
    block_table.BlockTables.gather_block_tables = gather_block_tables
    block_table.BlockTables.compute_slot_mappings = compute_slot_mappings


class AppleGPUModelRunner(GPUModelRunner):
    """vLLM's GPU model runner on device mps:0, after the changes that install
    makes. Its Triton kernels compile with the applegpu Triton backend."""

    def __init__(self, vllm_config):
        install()
        super().__init__(vllm_config, torch.device("mps:0"))

    def load_model(self, *args, **kwargs):
        with set_current_vllm_config(self.vllm_config):
            super().load_model(*args, **kwargs)

    def warm_up(self):
        with set_current_vllm_config(self.vllm_config):
            self._dummy_run(min(16, self.max_num_tokens))
        torch.mps.synchronize()


class AppleGPUWorker(WorkerBase):
    """Runs AppleGPUModelRunner in one process, on device mps:0."""

    def init_device(self):
        self.device = torch.device("mps:0")
        parallel = self.vllm_config.parallel_config
        init_distributed_environment(parallel.world_size, self.rank,
                                     self.distributed_init_method, self.local_rank,
                                     backend="gloo")
        ensure_model_parallel_initialized(parallel.tensor_parallel_size,
                                          parallel.pipeline_parallel_size)
        set_random_seed(self.model_config.seed)
        self.model_runner = AppleGPUModelRunner(self.vllm_config)

    def load_model(self):
        self.model_runner.load_model()

    def determine_available_memory(self):
        """Gives the KV cache's size in bytes: kv_cache_memory_bytes if the
        user set it, or else gpu_memory_utilization times Metal's recommended
        working set, less the memory that MPS holds after the weights and a
        forward pass of the largest batch. MPS keeps freed blocks, so that
        memory includes the activations.

        The size must fit in one Metal buffer, since vLLM allocates the KV
        cache as one tensor. The forward pass skips the sampler, since the
        backend cannot compile its penalty kernels, which use atomics."""
        limit = max_buffer_length()
        requested = self.cache_config.kv_cache_memory_bytes
        if requested is not None:
            if requested > limit:
                raise ValueError(f"kv_cache_memory_bytes={requested} does not fit in one "
                                 f"Metal buffer of at most {limit} bytes")
            return requested
        with set_current_vllm_config(self.vllm_config):
            self.model_runner._dummy_run(self.model_runner.max_num_tokens, skip_attn=True,
                                         is_profile=True)
        torch.mps.synchronize()
        budget = int(torch.mps.recommended_max_memory()
                     * self.cache_config.resolved_gpu_memory_utilization)
        available = budget - torch.mps.driver_allocated_memory()
        if available <= 0:
            raise ValueError("the model and its activations use the whole memory budget")
        return min(available, limit)

    def get_kv_cache_spec(self):
        return self.model_runner.get_kv_cache_spec()

    def update_max_model_len(self, max_model_len):
        """Takes the max_model_len that vLLM fits to the KV cache when the
        user gives max_model_len=-1."""
        self.model_config.max_model_len = max_model_len
        self.model_runner.update_max_model_len(max_model_len)

    def initialize_cache(self, num_gpu_blocks, num_cpu_blocks):
        self.cache_config.num_gpu_blocks = num_gpu_blocks
        self.cache_config.num_cpu_blocks = num_cpu_blocks

    def initialize_from_config(self, kv_cache_config):
        self.model_runner.initialize_kv_cache(kv_cache_config)

    def compile_or_warm_up_model(self):
        set_random_seed(self.model_config.seed)
        start = time.perf_counter()
        self.model_runner.warm_up()
        return CompilationTimes(language_model=time.perf_counter() - start, encoder=0.0)

    def execute_model(self, scheduler_output):
        return self.model_runner.execute_model(scheduler_output)

    def sample_tokens(self, grammar_output):
        return self.model_runner.sample_tokens(grammar_output)

    def take_draft_token_ids(self):
        return self.model_runner.take_draft_token_ids()

    def get_model(self):
        return self.model_runner.get_model()

    def get_cache_block_size_bytes(self):
        return sum(spec.page_size_bytes for spec in self.get_kv_cache_spec().values())

    def get_supported_tasks(self):
        return self.model_runner.get_supported_tasks()

    def reset_mm_cache(self):
        self.model_runner.reset_mm_cache()

    def reset_encoder_cache(self):
        self.model_runner.reset_encoder_cache()

    def synchronize_device(self):
        torch.mps.synchronize()

    def check_health(self):
        torch.mps.synchronize()

    def add_lora(self, lora_request):
        raise NotImplementedError("the applegpu platform has no LoRA")

    def remove_lora(self, lora_id):
        raise NotImplementedError("the applegpu platform has no LoRA")

    def pin_lora(self, lora_id):
        raise NotImplementedError("the applegpu platform has no LoRA")

    def list_loras(self):
        return set()

    def shutdown(self):
        torch.mps.synchronize()
