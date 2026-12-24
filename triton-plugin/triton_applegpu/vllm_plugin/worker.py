"""The vLLM worker of the plugin: vLLM's GPU model runner on PyTorch's MPS
device."""

import contextlib
import time
from functools import partial

import torch
from vllm.config import set_current_vllm_config
from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.gpu import block_table
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from triton_applegpu.driver import gpu_address, max_buffer_length, pointer_table


def make_ptr_tensor(self, tensors):
    """Gives vLLM's table of the GPU addresses of `tensors`, in place of
    their data_ptr() values, which are not GPU addresses on MPS. The table
    comes from the driver's pointer_table, so each launch that takes it makes
    `tensors` resident first.

    Rejects an address that is not a multiple of 16 bytes, since vLLM's
    kernels read each table entry as a pointer aligned to 16 bytes."""
    tensors = list(tensors)
    if any(gpu_address(t) % 16 for t in tensors):
        raise ValueError("a tensor in a vLLM pointer table is not aligned to 16 bytes")
    return pointer_table(tensors, self.device)


def install():
    """Changes torch and vLLM so that vLLM's GPU model runner runs on MPS:
    - torch.cuda.Stream, Event, current_stream, set_stream and the context
      torch.cuda.stream(s) become PyTorch's MPS versions, since the runner
      names CUDA streams and events.
    - torch.cuda.get_device_capability returns (8, 0), since vLLM's KV-cache
      write picks its tile size from it: tiles of at most 512 elements.
    - BlockTables._make_ptr_tensor becomes make_ptr_tensor above, so vLLM's
      pointer tables hold GPU addresses, and each launch that takes a table
      makes its tensors resident.
    """
    torch.cuda.Stream = torch.Stream
    torch.cuda.Event = partial(torch.Event, device="mps")
    torch.cuda.current_stream = partial(torch.accelerator.current_stream)
    torch.cuda.set_stream = partial(torch.accelerator.set_stream)
    torch.cuda.stream = lambda stream: contextlib.nullcontext() if stream is None else stream
    torch.cuda.get_device_capability = lambda device=None: (8, 0)
    block_table.BlockTables._make_ptr_tensor = make_ptr_tensor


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
        backend cannot compile its penalty kernel _bincount_kernel, which
        moves a tensor of pointers between layouts."""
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
