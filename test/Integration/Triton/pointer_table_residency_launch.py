# Checks that a kernel's write through a pointer table reaches an MPS tensor
# in a new Metal heap only when the table comes from pointer_table, and that
# Metal's shader validation then reports nothing. A kernel writes 41, 42, ...
# into the middle of a 64 MB tensor through the table, and torch then reads
# the tensor. The kernel runs in a later command buffer than the one that
# builds the table, as when vLLM builds its tables once.
#
# Each case runs in its own process, so its 64 MB tensor is the first large
# one, and PyTorch gives it a new heap. The script checks that the heap is
# not the one of the small table.
#
# The raw case turns the shader validation off, since its write is invalid on
# purpose, and lit -D applegpu_metal_validation=shader fails a test with a
# report.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, mps
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     MTL_SHADER_VALIDATION=0 %triton_python %s raw | FileCheck --check-prefix=RAW %s
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     %triton_python %s later | FileCheck --check-prefix=LATER %s
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
# RUN:     %triton_python %s validate_raw 2>&1 | FileCheck --check-prefix=VRAW %s
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
# RUN:     %triton_python %s validate_later 2>&1 \
# RUN:   | FileCheck --check-prefix=VLATER --implicit-check-not=Invalid \
# RUN:         --implicit-check-not=resident:No %s
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
# RUN:     %triton_python %s validate_many 2>&1 \
# RUN:   | FileCheck --check-prefix=VMANY --implicit-check-not=Invalid \
# RUN:         --implicit-check-not=resident:No %s

import sys

import torch
import triton
import triton.language as tl

from triton_applegpu.driver import gpu_address, objc_send, pointer_table


@triton.jit
def write_through(table_ptr, entry, value, BLOCK: tl.constexpr):
    ptr = tl.multiple_of(tl.cast(tl.load(table_ptr + entry), tl.pointer_type(tl.int32)), 16)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(ptr + offs, value + offs)


M, BLOCK = 1 << 16, 256
send = objc_send()
case = sys.argv[1]
fresh = torch.empty(1 << 24, dtype=torch.int32, device="mps")
middle = fresh[fresh.numel() // 2:]

# In the "raw" cases, the table holds the tensor's address, but pointer_table
# did not build it. So no dispatch makes the tensor resident, and the write
# never reaches it.
if case.endswith("raw"):
    table = torch.tensor([gpu_address(middle)], dtype=torch.uint64, device="mps")
# In the "later" cases, the table comes from pointer_table. So the launch
# first makes the tensor resident in the kernel's compute encoder.
elif case.endswith("later"):
    table = pointer_table([middle], "mps")
# In the "many" case, the table from pointer_table has 30 other tensors
# before the 64 MB one. One dispatch makes at most 30 tensors resident, so
# the 64 MB tensor is in a second dispatch.
else:
    small = torch.zeros(4, dtype=torch.int32, device="mps")
    table = pointer_table([small] * 30 + [middle], "mps")
heap = lambda t: send(t.untyped_storage().data_ptr(), b"heap")
if heap(fresh) == heap(table):
    sys.exit("the 64 MB tensor shares the heap of the table")
torch.mps.synchronize()
write_through[(M // BLOCK, )](table, table.numel() - 1, 41, BLOCK=BLOCK)
torch.mps.synchronize()

# The shader validation reports the write, since no dispatch made the buffer
# resident. The validation also stops the write, so this case reads nothing.
if case == "validate_raw":
    sys.exit(0)
# VRAW: Invalid store in 'device' or 'constant' address space
# VRAW-SAME: executing compute function: "write_through"
# VRAW: resident:No

# The dispatch before the kernel made the buffer resident, so the validation
# reports nothing.
if case == "validate_later":
    print("validate_later: no report")
    sys.exit(0)
# VLATER: validate_later: no report

landed = torch.equal(middle[:M].cpu(), 41 + torch.arange(M, dtype=torch.int32))
print(f"{case}: the write {'lands' if landed else 'is lost'}")
# RAW: raw: the write is lost
# LATER: later: the write lands
# VMANY: validate_many: the write lands
