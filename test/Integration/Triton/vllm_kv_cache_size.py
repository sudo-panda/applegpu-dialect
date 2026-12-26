# Checks the size that the vLLM worker gives the KV cache. Each expected value
# follows from the budget, the memory that MPS holds, the system's available
# memory and the largest tensor, in the arguments' order.
#
# REQUIRES: triton-applegpu, vllm, mps, vllm-applegpu
# RUN: env VLLM_PLUGINS=applegpu %triton_python %s | FileCheck %s

import torch

from triton_applegpu.driver import max_tensor_bytes
from triton_applegpu.vllm_plugin.worker import kv_cache_bytes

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
