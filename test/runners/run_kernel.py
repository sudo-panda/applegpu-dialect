"""Run a @triton.jit kernel on PyTorch's MPS tensors, and compare its results with torch.

Usage, in a Python test:
  import run_kernel
  kernel = run_kernel.Kernel(add_kernel, PLUGIN,
                             {"x_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"},
                             constexprs={"BLOCK": 512}, divisible=(), num_warps=4)
  kernel(grid, x, out, n)            # or by name: kernel(grid, x_ptr=x, ...)
  run_kernel.check("f32", out, expected, atol=0.0, rtol=0.0)

kernel.msl holds the MSL, and kernel.metadata the kernel's entry in the JSON.

Kernel compiles the kernel in this process, with the passes and the
specialization of triton_to_ttgir.py --emit msl (see its usage text), and
the plugin at PLUGIN. It loads the MSL with torch.mps.compile_shader, which
compiles MSL with the Metal framework at run time, without Xcode.

A call binds each argument as the JSON in applegpu.metadata gives it:
- The argument in slot i binds to [[buffer(i)]]. Positional arguments
  follow the slots. Keyword arguments use the JSON names.
- A buffer takes an MPS tensor of the JSON type. It binds at the tensor's
  storage offset, which must be a multiple of 16 bytes, because Kernel
  declares each pointer divisible by 16.
- A scalar takes a Python number: an int for i32 and i64, a float for f32,
  f16 and bf16. An argument in `divisible` must be a multiple of 16.
- `grid` is the number of programs: an int, or a tuple of up to 3 ints.
  Each program is one threadgroup of the JSON's threads_per_threadgroup.
The call raises TypeError or ValueError on an argument that does not fit.

check prints "<label>: ok" when `actual` equals `expected` within
atol + rtol * |expected|, as torch.testing.assert_close checks it, with NaN
equal to NaN. Otherwise it prints "<label>: FAIL" and torch's report. It
returns True when they match.

To run a test by hand, put this folder on PYTHONPATH, as
test/Integration/Triton/lit.local.cfg does:
  PYTHONPATH=test/runners .venv/bin/python test/Integration/Triton/vector_add_mps.py \\
      build/triton-plugin/libAppleTritonPlugin.dylib
"""

import functools
import json
import math

import torch

import triton_to_ttgir

# Gives the torch dtype of a buffer of each JSON type. Other types, such as
# vectors, have no dtype here.
TENSOR_TYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16,
                "i64": torch.int64, "i32": torch.int32, "i16": torch.int16, "i8": torch.int8}
# Gives the arg_casts entry that torch needs for each scalar type. torch passes
# an int as 8 bytes and a float as 4 bytes, so i64 and f32 need none.
SCALAR_CASTS = {"i64": None, "i32": "int32", "f32": None, "f16": "fp16", "bf16": "bf16"}
INT_BITS = {"i64": 64, "i32": 32}
MISSING = object()


@functools.cache
def plugin_passes(plugin):
    """Loads each plugin once, however many kernels a test compiles, because
    load_plugin exits on a second load."""
    return triton_to_ttgir.load_plugin(plugin)


class Kernel:
    def __init__(self, kernel, plugin, signature, constexprs=None, divisible=(),
                 num_warps=4, target="apple:m1"):
        self.divisible = set(divisible)
        specialized = triton_to_ttgir.specialize(kernel, signature, constexprs or {},
                                                 self.divisible)
        module = triton_to_ttgir.compile_kernel(kernel, *specialized, num_warps, target,
                                                plugin_passes(plugin), "msl")
        op = module.get_operation()
        self.msl = op.get_str_attr("applegpu.msl")
        kernels = json.loads(op.get_str_attr("applegpu.metadata"))["kernels"]
        if len(kernels) != 1:
            raise ValueError(f"expected 1 kernel in the metadata, got {len(kernels)}")
        self.metadata = kernels[0]
        self.function = getattr(torch.mps.compile_shader(self.msl), self.metadata["name"])
        threads = self.metadata["threads_per_threadgroup"]
        if threads is None:
            raise ValueError(f"{self.metadata['name']} has no threads_per_threadgroup")
        if math.prod(threads) > self.function.max_threads_per_threadgroup:
            raise ValueError(
                f"{self.metadata['name']} needs {math.prod(threads)} threads per threadgroup; "
                f"its Metal pipeline allows {self.function.max_threads_per_threadgroup}")

    def __call__(self, grid, *args, **kwargs):
        arguments = self.metadata["arguments"]
        if len(args) > len(arguments):
            raise TypeError(f"expected {len(arguments)} arguments, got {len(args)}")
        values = list(args) + [MISSING] * (len(arguments) - len(args))
        slots = {a["name"]: a["slot"] for a in arguments if a["name"] is not None}
        for name, value in kwargs.items():
            if name not in slots or values[slots[name]] is not MISSING:
                raise TypeError(f"unexpected or repeated argument '{name}'")
            values[slots[name]] = value
        bound, casts = [], {}
        for argument in arguments:
            slot, name = argument["slot"], argument["name"]
            value = values[slot]
            if value is MISSING:
                raise TypeError(f"missing argument '{name}' (slot {slot})")
            if argument["kind"] == "buffer":
                bound.append(self.buffer(argument, value))
            else:
                value, cast = self.scalar(argument, value)
                bound.append(value)
                if cast:
                    casts[slot] = cast
        if isinstance(grid, int):
            grid = (grid,)
        if not 1 <= len(grid) <= 3:
            raise ValueError(f"grid {grid} must have 1 to 3 sizes")
        grid = (*grid, 1, 1)[:3]
        group = self.metadata["threads_per_threadgroup"]
        self.function(*bound, threads=[g * t for g, t in zip(grid, group)], group_size=group,
                      arg_casts=casts)

    @staticmethod
    def buffer(argument, tensor):
        name, element = argument["name"], argument["type"]
        dtype = TENSOR_TYPES.get(element)
        if dtype is None:
            raise TypeError(f"'{name}': run_kernel.py has no tensor type for {element} buffers")
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "mps":
            raise TypeError(f"'{name}' must be an MPS tensor")
        if tensor.dtype != dtype:
            raise TypeError(f"'{name}' must be {dtype}, got {tensor.dtype}")
        offset = tensor.storage_offset() * tensor.element_size()
        if offset % 16:
            raise ValueError(f"'{name}' starts {offset} bytes into its storage, "
                             "which is not a multiple of 16")
        return tensor

    def scalar(self, argument, value):
        name, scalar_type = argument["name"], argument["type"]
        if scalar_type not in SCALAR_CASTS:
            raise TypeError(f"'{name}': run_kernel.py cannot pass a scalar of type {scalar_type}")
        if scalar_type in INT_BITS:
            bits = INT_BITS[scalar_type]
            if not isinstance(value, int) or not -2**(bits - 1) <= value < 2**(bits - 1):
                raise ValueError(
                    f"'{name}' must be an int that fits in {scalar_type}, got {value!r}")
            if name in self.divisible and value % 16:
                raise ValueError(f"'{name}' was declared divisible by 16, got {value}")
        else:
            value = float(value)
        return value, SCALAR_CASTS[scalar_type]


def check(label, actual, expected, atol=0.0, rtol=0.0):
    try:
        torch.testing.assert_close(actual.cpu(), expected, atol=atol, rtol=rtol, equal_nan=True)
    except AssertionError as error:
        print(f"{label}: FAIL\n{error}")
        return False
    print(f"{label}: ok")
    return True
