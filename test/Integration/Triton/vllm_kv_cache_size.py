# Checks the size that the vLLM worker gives the KV cache. Each expected value
# follows from the budget, the memory that MPS holds, the system's available
# memory and the largest tensor, in the arguments' order. Also checks that a
# kv_cache_memory_bytes that fits is kept, after vLLM's profile_run, which
# compiles the sampler's kernels, and that the memory of this run is freed.
#
# REQUIRES: tritonite, vllm, mps, vllm-tritonite
# RUN: env VLLM_PLUGINS=tritonite %triton_python %s | FileCheck %s

from types import SimpleNamespace

import torch

from tritonite.driver import max_tensor_bytes
from tritonite.vllm_plugin.worker import AppleGPUWorker, kv_cache_bytes

# The budget less the held memory is the smallest.
# CHECK: budget: 600
print("budget:", kv_cache_bytes(1000, 400, 5000, 5000))

# Other programs use most of the memory: 0.8 of the available 500.
# CHECK-NEXT: available: 400
print("available:", kv_cache_bytes(1000, 0, 500, 5000))

# The cache must fit in one tensor.
# CHECK-NEXT: tensor: 300
print("tensor:", kv_cache_bytes(1000, 0, 5000, 300))

# CHECK-NEXT: held: the model and its activations use the whole memory budget
try:
    kv_cache_bytes(1000, 1000, 5000, 5000)
except ValueError as error:
    print("held:", error)

# PyTorch allocates a tensor of max_tensor_bytes, and rejects one byte more.
# Nothing writes the tensor, so it takes no physical memory.
# CHECK-NEXT: largest: True
size = max_tensor_bytes()
print("largest:", torch.empty(size, dtype=torch.int8, device="mps").numel() == size)
torch.mps.empty_cache()
# CHECK-NEXT: one more: RuntimeError
try:
    torch.empty(size + 1, dtype=torch.int8, device="mps")
except RuntimeError as error:
    print("one more:", type(error).__name__)


def profile_run():
    """Stands in for vLLM's profile_run: allocates 64 MiB and drops it."""
    print("profile_run")
    torch.empty(64 << 20, dtype=torch.int8, device="mps")


def requested_bytes(requested):
    """Calls the worker's determine_available_memory with a model runner that
    has only the profile_run above."""
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=requested),
        model_runner=SimpleNamespace(profile_run=profile_run))
    return AppleGPUWorker.determine_available_memory(worker)


# CHECK-NEXT: profile_run
# CHECK-NEXT: requested: 4096
held = torch.mps.driver_allocated_memory()
print("requested:", requested_bytes(4096))

# MPS would keep the heap that it made for the 64 MiB.
# CHECK-NEXT: kept: 0
print("kept:", torch.mps.driver_allocated_memory() - held)

# A size that does not fit fails before the profile_run.
# CHECK-NEXT: too large: kv_cache_memory_bytes={{[0-9]+}} does not fit
try:
    requested_bytes(size + 1)
except ValueError as error:
    print("too large:", error)
