"""Launches the kernels of the applegpu Triton backend on PyTorch's MPS tensors
and stream. Imports torch only inside functions, because Triton imports this
module whenever it looks for backends.
"""

import ctypes
import functools
import re

from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

from .compiler import THREADS_PER_WARP

# Gives the torch dtype names that a buffer of each JSON type accepts. An i64
# buffer also takes uint64, the type of vLLM's pointer tables. An i8 buffer
# also takes bool, because the kernel's pointer to i1 became a pointer to i8.
TENSOR_TYPES = {"f32": ("float32",), "f16": ("float16",), "bf16": ("bfloat16",),
                "i64": ("int64", "uint64"), "i32": ("int32",), "i16": ("int16",),
                "i8": ("int8", "bool")}
# Gives the arg_casts entry that torch needs for each scalar type. torch passes
# an int as 8 bytes and a float as 4 bytes, so i64 and f32 need none.
SCALAR_CASTS = {"i64": None, "i32": "int32", "f32": None, "f16": "fp16", "bf16": "bf16"}
INT_BITS = {"i64": 64, "i32": 32}
# Names the attribute in which a table from pointer_table keeps its tensors.
TARGETS = "applegpu_targets"
# Gives the most tensors that one dispatch of residency_kernel takes: Metal
# has 31 buffer slots, and the kernel takes its 0 in the last one.
MAX_RESIDENT = 30
# Gives the multiple, in bytes, to which PyTorch's MPS allocator rounds up a
# large allocation.
MPS_HEAP_ALIGNMENT = 2 << 20


def load(msl, name):
    """Compiles `msl` with the Metal framework, so without Xcode, and returns
    its kernel `name`: a torch function that dispatches the kernel on
    PyTorch's MPS stream."""
    import torch
    return getattr(torch.mps.compile_shader(msl), name)


def bind(arguments, values):
    """Checks `values` against `arguments`, a kernel's "arguments" in the
    metadata JSON. Returns the values to pass, with a placeholder for each
    tensor with no elements, the arg_casts that torch needs for them, and the
    tensors of each table from pointer_table among them, which must be
    resident. Raises TypeError or ValueError on a value that does not fit."""
    import torch
    bound, casts, resident = [], {}, []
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
            if element == "i64" and value.dtype == torch.uint64:
                resident += getattr(value, TARGETS, ())
            if value.numel() == 0:
                value = placeholder(value.dtype)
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
    return bound, casts, resident


@functools.cache
def placeholder(dtype):
    """Returns an MPS tensor of one element of `dtype`, which a launch binds
    in place of a tensor with no elements. PyTorch binds such a tensor with
    no MTLBuffer when it has no storage, and at the end of its MTLBuffer when
    it ends its storage. Metal's API validation rejects both."""
    import torch
    return torch.empty(1, dtype=dtype, device="mps")


def dispatch(function, threads_per_threadgroup, grid, bound, casts, resident):
    """Adds `function` to PyTorch's MPS stream, without waiting for it, with a
    grid of `grid` threadgroups (3 sizes) of `threads_per_threadgroup`
    threads. Makes the tensors in `resident` resident first (make_resident),
    if there are any."""
    if resident:
        make_resident(resident)
    threads = [g * t for g, t in zip(grid, threads_per_threadgroup, strict=True)]
    function(*bound, threads=threads, group_size=threads_per_threadgroup, arg_casts=casts)


@functools.cache
def residency_kernel(count):
    """Returns a kernel that takes `count` buffers and then the int 0, and
    changes nothing. It writes the first byte of each buffer only when the
    int is not 0, so that it uses every buffer."""
    buffers = "".join(f"device uchar* b{i} [[buffer({i})]], " for i in range(count))
    stores = "".join(f" b{i}[0] = 0;" for i in range(count))
    return load(f"kernel void resident({buffers}constant ulong& never [[buffer({count})]])\n"
                f"{{ if (never) {{{stores} }} }}\n", "resident")


def make_resident(tensors):
    """Adds to PyTorch's MPS stream one dispatch of residency_kernel, of one
    thread, for each MAX_RESIDENT of `tensors` that have elements. They are
    then resident only for the later dispatches in the same compute encoder,
    so the kernel must come next on the stream, with no blit or sync between.
    Skips empty tensors, since API validation rejects them as bindings."""
    tensors = [t for t in tensors if t.numel()]
    for start in range(0, len(tensors), MAX_RESIDENT):
        chunk = tensors[start:start + MAX_RESIDENT]
        residency_kernel(len(chunk))(*chunk, 0, threads=1, group_size=1)


class AppleGPULauncher:
    """Launches one compiled kernel with the arguments of Triton's launch code,
    which gives every parameter of the kernel, constexprs included. Picks each
    JSON argument by its name. Rejects kernels that Triton compiled from an
    IR file, because they have no parameter names to pick by."""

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
        bound, casts, resident = bind(self.kernel["arguments"], [args[i] for i in self.indices])
        if launch_enter_hook is not None:
            launch_enter_hook(launch_metadata)
        if grid_x * grid_y * grid_z > 0:
            dispatch(function, self.kernel["threads_per_threadgroup"], (grid_x, grid_y, grid_z),
                     bound, casts, resident)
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
    """Returns the Metal GPU address of the first element of `tensor`, an MPS
    tensor, from its buffer's gpuAddress, since data_ptr() on MPS gives the
    id<MTLBuffer>. Give it to kernels in a table from pointer_table, whose
    launches make the tensor resident: without that, a write through the
    address can be lost without an error."""
    import torch
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "mps":
        raise TypeError("gpu_address needs an MPS tensor")
    buffer = tensor.untyped_storage().data_ptr()
    return objc_send()(buffer, b"gpuAddress") + tensor.storage_offset() * tensor.element_size()


def pointer_table(tensors, device):
    """Returns a uint64 tensor on `device` of the GPU addresses of `tensors`,
    for a kernel that reads them with tt.int_to_ptr. The table keeps
    `tensors` alive in its attribute TARGETS, and each launch that takes it
    makes them resident first. A view or a copy of the table has no TARGETS,
    so a launch with one does not make them resident."""
    import torch
    tensors = tuple(tensors)
    table = torch.tensor([gpu_address(t) for t in tensors], dtype=torch.uint64, device=device)
    setattr(table, TARGETS, tensors)
    return table


def max_threadgroup_memory():
    """Returns the threadgroup memory that one threadgroup can use."""
    return metal_device_limit(b"maxThreadgroupMemoryLength")


def max_tensor_bytes():
    """Returns the size of the largest MPS tensor. PyTorch rounds a large
    allocation up to MPS_HEAP_ALIGNMENT, and the result must be less than the
    largest Metal buffer."""
    limit = metal_device_limit(b"maxBufferLength")
    return (limit - 1) // MPS_HEAP_ALIGNMENT * MPS_HEAP_ALIGNMENT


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
    """Gives Triton the target GPUTarget("metal", <arch>, 32). The arch is the
    letter M and the number after "Apple " in the name of PyTorch's MPS
    device, in lower case, without the rest of the name."""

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
