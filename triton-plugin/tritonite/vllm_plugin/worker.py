"""Defines the plugin's vLLM worker, which runs vLLM's GPU model runner on
PyTorch's MPS device."""

import contextlib
import time
from functools import partial

import psutil
import torch
from vllm.config import set_current_vllm_config
from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.gpu import block_table
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from tritonite.driver import gpu_address, max_tensor_bytes, pointer_table
from tritonite.vllm_plugin import attention, gpu_error, rotary

# vLLM prints only the messages of loggers under "vllm".
logger = init_logger("vllm.tritonite")

# Gives the share of the system's available memory that the KV cache may take.
# The rest is for what vLLM and other programs allocate later.
AVAILABLE_SHARE = 0.8
# Gives the ID of PyTorch's default MPS stream.
DEFAULT_STREAM = 0


class CheckedEvent(torch.Event):
    """An MPS event whose synchronize raises the error of a failed command
    buffer. A plain MPS event returns as if the work was done, and vLLM then
    reads tokens that no kernel wrote. Or it waits forever, when Metal also
    drops the command buffer that signals it."""

    fence = None

    def __new__(cls, device="mps", **kwargs):
        return super().__new__(cls, device, **kwargs)

    def record(self, stream=None):
        if stream is None:
            stream = torch.accelerator.current_stream()
        super().record(stream)
        # The kernels run on the default stream, and vLLM records the event on
        # the stream of its copies, which waits for them.
        if gpu_error.load() is not None:
            self.fence = gpu_error.Fence({DEFAULT_STREAM, stream.stream_id})

    def synchronize(self):
        if self.fence is not None:
            self.fence.wait()
            return
        # Waits for all streams, so also for a later step that is already
        # queued. Raises before the wait that may not end.
        torch.mps.synchronize()
        super().synchronize()


def make_ptr_tensor(self, tensors):
    """Gives vLLM the driver's pointer_table of `tensors` in place of their
    data_ptr() values, which are not GPU addresses on MPS. Rejects an address
    that is not a multiple of 16 bytes, since vLLM's kernels read each table
    entry as a pointer aligned to 16 bytes."""
    tensors = list(tensors)
    if any(gpu_address(t) % 16 for t in tensors):
        raise ValueError("a tensor in a vLLM pointer table is not aligned to 16 bytes")
    return pointer_table(tensors, self.device)


def install():
    """Changes torch and vLLM so that vLLM's GPU model runner runs on MPS."""
    if gpu_error.load() is None:
        logger.warning("The GPU error check is slow, because its library is not built for this "
                       "PyTorch. Build it: python -m tritonite.vllm_plugin.gpu_error")
    # The runner waits for its results with events that it makes from this name.
    torch.Event = CheckedEvent
    # Maps CUDA streams and events to MPS ones, since vLLM also names them.
    torch.cuda.Stream = torch.Stream
    torch.cuda.Event = CheckedEvent
    torch.cuda.current_stream = partial(torch.accelerator.current_stream)
    torch.cuda.set_stream = partial(torch.accelerator.set_stream)
    torch.cuda.stream = lambda stream: contextlib.nullcontext() if stream is None else stream
    # vLLM's KV-cache write picks its tile size from the capability: (8, 0)
    # gives tiles of at most 512 elements.
    torch.cuda.get_device_capability = lambda device=None: (8, 0)
    block_table.BlockTables._make_ptr_tensor = make_ptr_tensor
    attention.install()


def kv_cache_bytes(budget, held, available, limit):
    """Returns the KV cache's size: the GPU memory `budget` less the memory
    that MPS already holds, but at most `limit` and AVAILABLE_SHARE of the
    system's `available` memory. The CPU and other programs use the same
    memory, and a cache that makes the system swap makes GPU work time out."""
    if budget <= held:
        raise ValueError("the model and its activations use the whole memory budget")
    return min(budget - held, int(available * AVAILABLE_SHARE), limit)


class AppleGPUModelRunner(GPUModelRunner):
    """vLLM's GPU model runner on device mps:0, after the changes that install
    makes. Its Triton kernels compile with Tritonite."""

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
        """Runs vLLM's profile_run: the largest batch, and the sampler with
        every option, which compiles its kernels. Then gives the KV cache's
        size in bytes: kv_cache_memory_bytes, or else what kv_cache_bytes
        gives. MPS keeps freed blocks, so the memory that it holds includes
        the tensors of the run."""
        # vLLM allocates the KV cache as one tensor.
        limit = max_tensor_bytes()
        requested = self.cache_config.kv_cache_memory_bytes
        if requested is not None and requested > limit:
            raise ValueError(f"kv_cache_memory_bytes={requested} does not fit in one "
                             f"MPS tensor of at most {limit} bytes")
        with set_current_vllm_config(self.vllm_config):
            self.model_runner.profile_run()
        if requested is not None:
            # The requested size does not count the blocks that MPS keeps.
            torch.mps.empty_cache()
            return requested
        budget = int(torch.mps.recommended_max_memory()
                     * self.cache_config.resolved_gpu_memory_utilization)
        held = torch.mps.driver_allocated_memory()
        available = psutil.virtual_memory().available
        size = kv_cache_bytes(budget, held, available, limit)
        if size < min(budget - held, limit):
            logger.warning("The KV cache gets %.2f GiB, because the system has only %.2f GiB of "
                           "available memory. For a larger cache, close other programs or set "
                           "--kv-cache-memory-bytes. For a smaller need, set --max-model-len.",
                           size / 2**30, available / 2**30)
        return size

    def get_kv_cache_layer_configs(self):
        return self.model_runner.get_kv_cache_layer_configs()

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
        # Checks here and not when the model loads, because vLLM fits
        # max_model_len=-1 to the KV cache in between.
        rotary.check_cache_size(self.get_model(), self.model_config.max_model_len)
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

    def probe_forward(self):
        """Runs one decode step on dummy inputs, for the server's
        /health_generate. Returns None, or the error as a string, because
        vLLM needs an answer from the worker in both cases."""
        try:
            with set_current_vllm_config(self.vllm_config):
                self.model_runner._dummy_run(self.model_runner.decode_query_len,
                                             uniform_decode=True)
            torch.mps.synchronize()
        except Exception as error:
            logger.exception("The forward probe failed")
            # The dummy run turns the connector off, and the server goes on.
            self.model_runner.kv_connector.set_disabled(False)
            return repr(error)
        return None

    def add_lora(self, lora_request):
        raise NotImplementedError("the Tritonite platform has no LoRA")

    def remove_lora(self, lora_id):
        raise NotImplementedError("the Tritonite platform has no LoRA")

    def pin_lora(self, lora_id):
        raise NotImplementedError("the Tritonite platform has no LoRA")

    def list_loras(self):
        return set()

    def shutdown(self):
        torch.mps.synchronize()
