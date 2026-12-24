# Checks when a kernel's write through a pointer table reaches an MPS tensor
# in a new Metal heap, and when Metal's shader validation reports it. A kernel
# writes 41, 42, ... into the middle of a 64 MB tensor through the table, and
# torch then reads the tensor.
#
# Each case runs in its own process, so its 64 MB tensor is the first large
# one, and PyTorch gives it a new heap. The script checks that the heap is
# not the one of the small table.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, mps
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s raw | FileCheck --check-prefix=RAW %s
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s later | FileCheck --check-prefix=LATER %s
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s same_encoder | FileCheck --check-prefix=SAME %s
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
# RUN:     %triton_python %s validate_later 2>&1 | FileCheck --check-prefix=VLATER %s
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
# RUN:     %triton_python %s validate_same_encoder 2>&1 \
# RUN:   | FileCheck --check-prefix=VSAME --implicit-check-not="Invalid store" %s

import sys

import torch
import triton
import triton.language as tl

from triton_applegpu.driver import gpu_address, objc_send


@triton.jit
def write_through(table_ptr, value, BLOCK: tl.constexpr):
    ptr = tl.multiple_of(tl.cast(tl.load(table_ptr), tl.pointer_type(tl.int32)), 16)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(ptr + offs, value + offs)


M, BLOCK = 1 << 16, 256
send = objc_send()
case = sys.argv[1]
table = torch.zeros(1, dtype=torch.uint64, device="mps")
fresh = torch.empty(1 << 24, dtype=torch.int32, device="mps")
buffer = fresh.untyped_storage().data_ptr()
if send(buffer, b"heap") == send(table.untyped_storage().data_ptr(), b"heap"):
    sys.exit("the 64 MB tensor shares the heap of the table")
middle = fresh[fresh.numel() // 2:]

# The table holds the address that gpu_address gives, but no GPU work has
# used the heap, so the write never reaches the tensor.
if case == "raw":
    table.fill_(send(buffer, b"gpuAddress") + middle.storage_offset() * 4)
# gpu_address copies one element of the tensor first.
else:
    table.fill_(gpu_address(middle))
# In the "later" cases, the write comes in a later command buffer, as when
# vLLM builds its tables once. In the "same_encoder" cases, torch's copy and
# the kernel share one compute encoder.
if not case.endswith("same_encoder"):
    torch.mps.synchronize()
write_through[(M // BLOCK, )](table, 41, BLOCK=BLOCK)
torch.mps.synchronize()

# In a later command buffer, the shader validation reports the write, since
# the kernel's encoder did not make the buffer resident. The validation also
# stops the write, so this case reads nothing.
if case == "validate_later":
    sys.exit(0)
# VLATER: Invalid store in 'device' or 'constant' address space
# VLATER-SAME: executing compute function: "write_through"
# VLATER: resident:No

# In the copy's compute encoder, the buffer is resident, so the validation
# reports nothing.
if case == "validate_same_encoder":
    print("validate_same_encoder: no report")
    sys.exit(0)
# VSAME: validate_same_encoder: no report

landed = torch.equal(middle[:M].cpu(), 41 + torch.arange(M, dtype=torch.int32))
print(f"{case}: the write {'lands' if landed else 'is lost'}")
# RAW: raw: the write is lost
# LATER: later: the write lands
# SAME: same_encoder: the write lands
