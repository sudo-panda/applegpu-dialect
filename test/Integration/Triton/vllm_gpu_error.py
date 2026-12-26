# Checks that the vLLM worker's event raises the error of a failed command
# buffer. The GPU fails for real: a wait for an event value that nothing
# signals ends in Metal's GPU timeout, after about 5 seconds. As in vLLM, the
# results are copied on a second MPS stream.
#
# REQUIRES: triton-applegpu, vllm, mps, vllm-applegpu
# RUN: env VLLM_PLUGINS=applegpu %triton_python %s | FileCheck %s

import ctypes
import os
import sys

import torch

from triton_applegpu.driver import objc_send
from triton_applegpu.vllm_plugin.worker import CheckedEvent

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


broken, keep_alive = break_waits()
main = torch.accelerator.current_stream()
copies = torch.Stream("mps")
x = torch.zeros(8, device="mps")
torch.mps.synchronize()

start = torch.Event("mps")
start.record(main)
broken[0] = True
start.wait(main)
broken[0] = False
x += 1

torch.accelerator.set_stream(copies)
copies.wait_stream(main)
result = x.to("cpu", non_blocking=True)
done = CheckedEvent(blocking=True)
done.record(copies)
torch.accelerator.set_stream(main)

# CHECK: raised: {{.*}}GPU Timeout Error
try:
    done.synchronize()
    print("no error")
except RuntimeError as error:
    print("raised:", error)

# Skips torch's cleanup, which can abort the process after a GPU error.
sys.stdout.flush()
os._exit(0)
