"""Defines the plugin's vLLM platform, which runs the model on PyTorch's MPS
device."""

import torch
from vllm.platforms.interface import Platform, PlatformEnum


class AppleGPUPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name = "mps"
    device_type = "mps"
    dispatch_key = "MPS"
    ray_device_key = "applegpu"
    device_control_env_var = "APPLEGPU_VISIBLE_DEVICES"

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return "Apple GPU"

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        return int(torch.mps.recommended_max_memory())

    @classmethod
    def is_available(cls) -> bool:
        return torch.backends.mps.is_available()

    @classmethod
    def get_device_count(cls) -> int:
        return 1

    @classmethod
    def num_compute_units(cls, device_id: int = 0) -> int:
        """Gives the number of GPU cores. vLLM launches at most one program of
        its top-k and top-p kernel for each, with a scratch row per program."""
        return torch.backends.mps.get_core_count()

    @classmethod
    def set_device(cls, device=None) -> None:
        pass

    @classmethod
    def current_device(cls) -> int:
        return 0

    @classmethod
    def synchronize(cls, device_id: int = 0) -> None:
        torch.mps.synchronize()

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        torch.mps.manual_seed(seed)

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        return False

    @classmethod
    def get_current_memory_usage(cls, device=None) -> float:
        return float(torch.mps.current_allocated_memory())

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config) -> None:
        """Turns off torch.compile when the user gives no mode. vLLM picks its
        custom ops after this call but before check_and_update_config, and
        disables them all, the RoPE kernel included, for torch.compile."""
        from vllm.config.compilation import CompilationMode

        if vllm_config.compilation_config.mode is None:
            vllm_config.compilation_config.mode = CompilationMode.NONE

    @classmethod
    def import_ir_kernels(cls) -> None:
        """Registers the RMSNorm kernel, in place of vLLM's CUDA kernels."""
        from tritonite.vllm_plugin import rms_norm  # noqa: F401

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config):
        """Picks the RMSNorm kernel, and vLLM's PyTorch code for what the
        kernel does not support and for every other operation."""
        from vllm.config.kernel import IrOpPriorityConfig

        from tritonite.vllm_plugin.rms_norm import PROVIDER

        return IrOpPriorityConfig.with_default(["native"], rms_norm=[PROVIDER, "native"],
                                               fused_add_rms_norm=[PROVIDER, "native"])

    @classmethod
    def check_and_update_config(cls, vllm_config) -> None:
        """Turns off torch.compile and CUDA graphs, and picks AppleGPUWorker
        in one process. Rejects tensor and pipeline parallelism, which need
        several GPUs."""
        from vllm.config.compilation import CompilationMode, CUDAGraphMode

        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size > 1 or parallel.pipeline_parallel_size > 1:
            raise NotImplementedError("the Tritonite platform runs on one GPU only")
        # vLLM fills the block tables of context parallelism with data_ptr()
        # values, which are not GPU addresses on MPS.
        if parallel.prefill_context_parallel_size > 1 or parallel.decode_context_parallel_size > 1:
            raise NotImplementedError("the Tritonite platform has no context parallelism")
        vllm_config.compilation_config.mode = CompilationMode.NONE
        vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        if vllm_config.model_config is not None:
            vllm_config.model_config.enforce_eager = True
        cache = vllm_config.cache_config
        # TRITON_ATTN needs KV-cache blocks of a multiple of 16 tokens.
        if not cache.user_specified_block_size and cache.num_gpu_blocks is None:
            cache.block_size = 16
        # Async scheduling overlaps steps on separate streams, and MPS has one
        # queue.
        if vllm_config.scheduler_config.async_scheduling is None:
            vllm_config.scheduler_config.async_scheduling = False
        if parallel.worker_cls == "auto":
            parallel.worker_cls = "tritonite.vllm_plugin.worker.AppleGPUWorker"
        if parallel.distributed_executor_backend in ("auto", None):
            parallel.distributed_executor_backend = "uni"
        parallel.disable_custom_all_reduce = True

    @classmethod
    def get_attn_backend_cls(cls, selected_backend, attn_selector_config, num_heads=None) -> str:
        """Picks vLLM's Triton attention, which Tritonite compiles. Rejects
        MLA and sparse attention, which it has no kernels for."""
        if attn_selector_config.use_mla or attn_selector_config.use_sparse:
            raise NotImplementedError("the Tritonite platform has no MLA or sparse attention")
        return "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend"
