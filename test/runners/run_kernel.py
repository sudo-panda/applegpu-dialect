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
the plugin at PLUGIN.

Kernel loads the MSL, and a call binds the arguments and launches the
kernel, as the applegpu backend's driver does (see the usage text of
triton-plugin/triton_applegpu/driver.py), with these differences:
- Positional arguments follow the JSON slots. Keyword arguments use the
  JSON names.
- A buffer's storage offset must be a multiple of 16 bytes, and so must an
  argument in `divisible`, because Kernel declares both divisible by 16.
- `grid` is the number of programs: an int, or a tuple of up to 3 ints.
The call raises TypeError or ValueError on an argument that does not fit.

check prints "<label>: ok" when `actual` equals `expected` within
atol + rtol * |expected|, as torch.testing.assert_close checks it, with NaN
equal to NaN. Otherwise it prints "<label>: FAIL" and torch's report. It
returns True when they match.

To run a test by hand, put this folder and triton-plugin/ on PYTHONPATH, as
test/lit.cfg.py does:
  PYTHONPATH=test/runners:triton-plugin .venv/bin/python \\
      test/Integration/Triton/vector_add_mps.py build/triton-plugin/libAppleTritonPlugin.dylib
"""

import json
import math
import time

import torch
from triton_applegpu import driver
from triton_applegpu.compiler import load_plugin

import triton_to_ttgir

MISSING = object()


class Kernel:
    def __init__(self, kernel, plugin, signature, constexprs=None, divisible=(),
                 num_warps=4, target="apple:m1"):
        self.divisible = set(divisible)
        specialized = triton_to_ttgir.specialize(kernel, signature, constexprs or {},
                                                 self.divisible)
        module = triton_to_ttgir.compile_kernel(kernel, *specialized, num_warps, target,
                                                load_plugin(plugin), "msl")
        op = module.get_operation()
        self.msl = op.get_str_attr("applegpu.msl")
        kernels = json.loads(op.get_str_attr("applegpu.metadata"))["kernels"]
        if len(kernels) != 1:
            raise ValueError(f"expected 1 kernel in the metadata, got {len(kernels)}")
        self.metadata = kernels[0]
        self.function = driver.load(self.msl, self.metadata["name"])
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
        for argument in arguments:
            if values[argument["slot"]] is MISSING:
                raise TypeError(f"missing argument '{argument['name']}' (slot {argument['slot']})")
        bound, casts, resident = driver.bind(arguments, values)
        # The checks of this harness's specialization: Kernel declares each
        # pointer, and each argument in `divisible`, divisible by 16.
        for argument, value in zip(arguments, values):
            name = argument["name"]
            if argument["kind"] == "buffer":
                offset = value.storage_offset() * value.element_size()
                if offset % 16:
                    raise ValueError(f"'{name}' starts {offset} bytes into its storage, "
                                     "which is not a multiple of 16")
            elif name in self.divisible and value % 16:
                raise ValueError(f"'{name}' was declared divisible by 16, got {value}")
        if isinstance(grid, int):
            grid = (grid,)
        if not 1 <= len(grid) <= 3:
            raise ValueError(f"grid {grid} must have 1 to 3 sizes")
        driver.dispatch(self.function, self.metadata["threads_per_threadgroup"],
                        (*grid, 1, 1)[:3], bound, casts, resident)


def check(label, actual, expected, atol=0.0, rtol=0.0):
    try:
        torch.testing.assert_close(actual.cpu(), expected, atol=atol, rtol=rtol, equal_nan=True)
    except AssertionError as error:
        print(f"{label}: FAIL\n{error}")
        return False
    print(f"{label}: ok")
    return True


def time_per_call(fn, seconds=0.2):
    """Returns the wall-clock seconds per call of `fn`, which adds work to
    PyTorch's MPS stream, such as a launch or torch.matmul.

    Times 5 to 1000 calls in a row, about `seconds` in all, between two
    torch.mps.synchronize() calls, after two warm-up calls. The calls do not
    wait for the GPU, so the time is about the larger of a call's GPU time
    and its CPU time (Python launch code and encoding).
    """
    for _ in range(2):
        fn()
    torch.mps.synchronize()
    start = time.perf_counter()
    fn()
    torch.mps.synchronize()
    one = time.perf_counter() - start
    calls = max(5, min(1000, round(seconds / max(one, 1e-6))))
    start = time.perf_counter()
    for _ in range(calls):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - start) / calls
