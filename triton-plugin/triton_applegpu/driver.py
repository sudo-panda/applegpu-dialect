"""Launches kernels that the applegpu backend compiled, on PyTorch's MPS tensors.

The driver is active when PyTorch's MPS backend works. It loads a kernel's
MSL with torch.mps.compile_shader, which compiles MSL with the Metal
framework at run time, without Xcode. Each launch adds the kernel to
PyTorch's current MPS stream, and does not wait for it.

A launch binds each argument as the kernel's entry in the metadata JSON
gives it (bind):
- The argument in slot i binds to [[buffer(i)]].
- A buffer takes an MPS tensor of the JSON type, bound at the tensor's
  storage offset. An i64 buffer also takes a uint64 tensor, and an i8
  buffer a bool tensor.
- A scalar takes a Python number: an int for i32 and i64, a float for f32,
  f16 and bf16.
Each program of the grid is one threadgroup of the JSON's
threads_per_threadgroup.

The driver has no benchmarker, so Triton's autotuner cannot run.
"""

import ctypes
import functools
import re

from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

from .compiler import THREADS_PER_WARP

# Gives the torch dtype names that a buffer of each JSON type accepts. An i64
# buffer also takes a uint64 tensor, the type of vLLM's pointer tables. An i8
# buffer also takes a bool tensor, because the kernel's pointer to i1 became a
# pointer to i8 (one byte for each boolean). torch is imported only when a
# kernel launches, because Triton imports this module whenever it looks for
# backends.
TENSOR_TYPES = {"f32": ("float32",), "f16": ("float16",), "bf16": ("bfloat16",),
                "i64": ("int64", "uint64"), "i32": ("int32",), "i16": ("int16",),
                "i8": ("int8", "bool")}
# Gives the arg_casts entry that torch needs for each scalar type. torch passes
# an int as 8 bytes and a float as 4 bytes, so i64 and f32 need none.
SCALAR_CASTS = {"i64": None, "i32": "int32", "f32": None, "f16": "fp16", "bf16": "bf16"}
INT_BITS = {"i64": 64, "i32": 32}


def load(msl, name):
    """Compiles `msl` and returns its kernel `name`, a torch function that
    dispatches the kernel on PyTorch's MPS stream."""
    import torch
    return getattr(torch.mps.compile_shader(msl), name)


def bind(arguments, values):
    """Checks `values`, one for each entry of `arguments` (a kernel's
    "arguments" in the metadata JSON), and returns the values to pass and
    the arg_casts that torch needs for them.

    Raises TypeError or ValueError on a value that does not fit its
    argument."""
    import torch
    bound, casts = [], {}
    for argument, value in zip(arguments, values, strict=True):
        name, element = argument["name"], argument["type"]
        if argument["kind"] == "buffer":
            dtypes = TENSOR_TYPES.get(element)
            if dtypes is None:
                raise TypeError(f"'{name}': the applegpu backend has no tensor type for "
                                f"{element} buffers")
            if not isinstance(value, torch.Tensor) or value.device.type != "mps":
                raise TypeError(f"'{name}' must be an MPS tensor")
            if value.dtype not in [getattr(torch, dtype) for dtype in dtypes]:
                accepted = " or ".join(f"torch.{dtype}" for dtype in dtypes)
                raise TypeError(f"'{name}' must be {accepted}, got {value.dtype}")
            bound.append(value)
            continue
        if element not in SCALAR_CASTS:
            raise TypeError(f"'{name}': the applegpu backend cannot pass a scalar of type {element}")
        if element in INT_BITS:
            bits = INT_BITS[element]
            if not isinstance(value, int) or not -2**(bits - 1) <= value < 2**(bits - 1):
                raise ValueError(f"'{name}' must be an int that fits in {element}, got {value!r}")
        else:
            value = float(value)
        bound.append(value)
        if SCALAR_CASTS[element]:
            casts[argument["slot"]] = SCALAR_CASTS[element]
    return bound, casts


def dispatch(function, threads_per_threadgroup, grid, bound, casts):
    """Adds `function` to PyTorch's MPS stream, with a grid of `grid`
    threadgroups (3 sizes) of `threads_per_threadgroup` threads."""
    threads = [g * t for g, t in zip(grid, threads_per_threadgroup, strict=True)]
    function(*bound, threads=threads, group_size=threads_per_threadgroup, arg_casts=casts)


class AppleGPULauncher:
    """Launches one compiled kernel with the arguments of Triton's launch code.

    Triton gives every parameter of the kernel, in order, constexprs
    included. The launcher picks each JSON argument by its name. A grid with
    no programs launches nothing.

    Rejects kernels that Triton compiled from an IR file, because they have
    no Python parameters to pick the arguments from.
    """

    def __init__(self, src, metadata):
        self.kernel = metadata.applegpu
        if not hasattr(src, "fn"):
            raise NotImplementedError(f"the applegpu backend launches only kernels compiled "
                                      f"from Python, not {self.kernel['name']} from IR")
        names = src.fn.arg_names
        self.indices = []
        for argument in self.kernel["arguments"]:
            if argument["name"] not in names:
                raise ValueError(f"{self.kernel['name']} has no parameter named "
                                 f"{argument['name']!r} (slot {argument['slot']})")
            self.indices.append(names.index(argument["name"]))

    def __call__(self, grid_x, grid_y, grid_z, stream, function, packed_metadata,
                 launch_metadata, launch_enter_hook, launch_exit_hook, *args):
        bound, casts = bind(self.kernel["arguments"], [args[i] for i in self.indices])
        if launch_enter_hook is not None:
            launch_enter_hook(launch_metadata)
        if grid_x * grid_y * grid_z > 0:
            dispatch(function, self.kernel["threads_per_threadgroup"], (grid_x, grid_y, grid_z),
                     bound, casts)
        if launch_exit_hook is not None:
            launch_exit_hook(launch_metadata)


@functools.cache
def objc_send():
    """Returns send(obj, selector), which sends the Objective-C message
    `selector` (bytes, no arguments) to the object `obj` and returns the
    result as an unsigned 64-bit int. torch gives no Metal objects, so the
    driver reaches Metal through the Objective-C runtime."""
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    msg_send = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
        ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value)
    return lambda obj, selector: msg_send(obj, objc.sel_registerName(selector))


@functools.cache
def metal_device_limit(name):
    """Returns the limit `name`, in bytes, of the system's default Metal
    device, the device that PyTorch's MPS backend uses."""
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    return objc_send()(metal.MTLCreateSystemDefaultDevice(), name)


def gpu_address(tensor):
    """Returns the Metal GPU address of the first element of `tensor`, for a
    pointer table that a kernel reads with tt.int_to_ptr.

    On MPS, the storage's data_ptr() is its id<MTLBuffer>, not an address. So
    the address is the buffer's gpuAddress plus the tensor's storage offset
    in bytes.

    Copies the first element of `tensor` on the GPU, so that GPU work has used
    the Metal heap of its buffer. A kernel reaches the tensor without binding
    the buffer, so no encoder makes it resident, and a write into a heap that
    no GPU work has used is lost without an error. The copy happens only
    here, so a kernel that runs later relies on the heap staying in use.

    Raises TypeError if `tensor` is not an MPS tensor, since only those have
    a Metal buffer."""
    import torch
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "mps":
        raise TypeError("gpu_address needs an MPS tensor")
    if tensor.numel():
        tensor.as_strided((1, ), (1, )).clone()
    buffer = tensor.untyped_storage().data_ptr()
    return objc_send()(buffer, b"gpuAddress") + tensor.storage_offset() * tensor.element_size()


def max_threadgroup_memory():
    """Returns the threadgroup memory that one threadgroup can use."""
    return metal_device_limit(b"maxThreadgroupMemoryLength")


def max_buffer_length():
    """Returns the size of the largest Metal buffer, so of the largest MPS
    tensor."""
    return metal_device_limit(b"maxBufferLength")


class AppleGPUUtils:

    @staticmethod
    def load_binary(name, kernel, shared, device):
        """Returns Triton's (module, function, registers, spills, maximum
        threads) for the MSL in `kernel`. Metal reports no registers and no
        spills, so both are 0."""
        function = load(kernel.decode("utf-8"), name)
        return function, function, 0, 0, function.max_threads_per_threadgroup

    @staticmethod
    def unload_module(module):
        pass

    @staticmethod
    def get_device_properties(device):
        return {"max_shared_mem": max_threadgroup_memory()}


class AppleGPUDriver(DriverBase):
    """Gives Triton the target GPUTarget("metal", <chip>, 32). The chip comes
    from the name of PyTorch's MPS device: "Apple M4 Pro" gives "m4"."""

    def __init__(self):
        super().__init__()
        self.utils = AppleGPUUtils()
        self.launcher_cls = AppleGPULauncher

    @classmethod
    def is_active(cls):
        try:
            import torch
        except ImportError:
            return False
        return torch.backends.mps.is_available()

    @functools.cache
    def get_current_target(self):
        import torch
        name = torch.backends.mps.get_name()
        match = re.match(r"Apple (M\d+)", name)
        if not match:
            raise RuntimeError(f"the applegpu backend does not know the GPU {name!r}")
        return GPUTarget("metal", match.group(1).lower(), THREADS_PER_WARP)

    def get_active_torch_device(self):
        import torch
        return torch.device("mps")

    def get_current_device(self):
        return 0

    def get_current_stream(self, device=None):
        """Returns 0, because each launch uses PyTorch's current MPS stream."""
        return 0

    def map_python_to_cpp_type(self, ty):
        raise NotImplementedError("the applegpu backend has no C++ launcher")

    def get_benchmarker(self):
        raise NotImplementedError("the applegpu backend has no benchmarker")
