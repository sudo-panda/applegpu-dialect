# Checks that vLLM's AsyncOutput, which waits for the results of a step, raises
# the error of a failed command buffer after the worker's install(), with the
# library of gpu_error.py and without it. The GPU fails for real: a wait for an
# event value that nothing signals ends in Metal's GPU timeout, after about 5
# seconds. As in vLLM, the results are copied on a second MPS stream, and the
# next step is already queued.
#
# REQUIRES: tritonite, vllm, mps, vllm-tritonite
# RUN: %triton_python -m tritonite.vllm_plugin.gpu_error
# RUN: env VLLM_PLUGINS=tritonite %triton_python %s library \
# RUN:     | FileCheck %s --check-prefix=LIBRARY
# RUN: env VLLM_PLUGINS=tritonite %triton_python %s fallback \
# RUN:     | FileCheck %s --check-prefix=FALLBACK

import ctypes
import os
import sys

import torch
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from tritonite.driver import objc_send
from tritonite.vllm_plugin import gpu_error, worker

POINTER = ctypes.c_void_p
ENCODE_WAIT = ctypes.CFUNCTYPE(None, POINTER, POINTER, POINTER, ctypes.c_uint64)


def break_waits():
    """Replaces Metal's encodeWaitForEvent:value: with one that waits for a
    value far above the given one while broken[0] is set. Returns broken and
    the callback, which must stay alive."""
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    for name, arguments in (("sel_registerName", [ctypes.c_char_p]),
                            ("object_getClass", [POINTER]),
                            ("class_getInstanceMethod", [POINTER, POINTER]),
                            ("method_getImplementation", [POINTER]),
                            ("method_setImplementation", [POINTER, POINTER])):
        getattr(objc, name).argtypes = arguments
        getattr(objc, name).restype = POINTER
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    metal.MTLCreateSystemDefaultDevice.restype = POINTER
    queue = objc_send()(metal.MTLCreateSystemDefaultDevice(), b"newCommandQueue")
    buffer_class = objc.object_getClass(objc_send()(queue, b"commandBuffer"))
    method = objc.class_getInstanceMethod(buffer_class,
                                          objc.sel_registerName(b"encodeWaitForEvent:value:"))
    original = ENCODE_WAIT(objc.method_getImplementation(method))
    broken = [False]

    @ENCODE_WAIT
    def encode_wait(command_buffer, selector, event, value):
        original(command_buffer, selector, event, value + (1 << 20 if broken[0] else 0))

    objc.method_setImplementation(method, ctypes.cast(encode_wait, POINTER))
    return broken, encode_wait


if sys.argv[1] == "fallback":
    gpu_error.load = lambda: None
worker.install()
print("library loaded:", gpu_error.load() is not None)
# LIBRARY: library loaded: True
# FALLBACK: library loaded: False

broken, keep_alive = break_waits()
main = torch.accelerator.current_stream()
copies = torch.Stream("mps")


def queue_step(fail):
    """Queues one step that samples token 1, without a wait. Its command buffer
    fails if `fail`. Returns vLLM's output of the step."""
    tokens = torch.zeros((1, 1), dtype=torch.int64, device="mps")
    sampled = torch.ones(1, dtype=torch.int32, device="mps")
    start = torch.Event("mps")
    start.record(main)
    broken[0] = fail
    start.wait(main)
    broken[0] = False
    tokens += 1
    sampler_output = SamplerOutput(tokens, None, None, sampled, torch.zeros_like(sampled))
    return AsyncOutput(ModelRunnerOutput(req_ids=["request"]), sampler_output, sampled, main,
                       copies, check_ep_fault=False, pending_aux_output=None)


# Queues a step that fails behind a step that works. With the library, the wait
# for the first step ends before the second one fails. Without it, that wait
# covers both steps, so it raises the error of the second one.
steps = [queue_step(fail=False), queue_step(fail=True)]
for number, step in enumerate(steps, 1):
    try:
        print(f"step {number}: {step.get_output().sampled_token_ids}")
    except RuntimeError as error:
        print(f"step {number} raised: {error}")
        break
# LIBRARY-NEXT: step 1: {{\[\[1\]\]}}
# LIBRARY-NEXT: step 2 raised: {{.*}}GPU Timeout Error
# FALLBACK-NEXT: step 1 raised: {{.*}}GPU Timeout Error

# Skips torch's cleanup, which can abort the process after a GPU error.
sys.stdout.flush()
os._exit(0)
