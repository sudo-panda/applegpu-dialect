"""Builds and loads gpu_error.mm, which waits for one point in the work of
PyTorch's MPS streams and raises the GPU error of that work. PyTorch has no
Python function for it.

Usage: python -m triton_applegpu.vllm_plugin.gpu_error
  Builds the library for the installed PyTorch, if it is not built yet. It
  needs Apple's command line tools.
"""

import ctypes
import functools
import hashlib
import pathlib
import subprocess
import weakref

import torch

SOURCE = pathlib.Path(__file__).with_suffix(".mm")
MESSAGE_BYTES = 4096


def library():
    """Returns the library's path. Its name holds a hash of the source and of
    PyTorch's commit, because the library calls C++ functions that PyTorch
    can change. So a library built for another PyTorch is never loaded."""
    key = hashlib.sha256(SOURCE.read_bytes() + torch.version.git_version.encode())
    return SOURCE.with_name(f"libgpu_error-{key.hexdigest()[:16]}.dylib")


def build():
    """Builds the library if it is missing, deletes the older ones, and
    returns its path."""
    path = library()
    if not path.exists():
        # Uses Apple's compiler, because the C++ headers of another clang on
        # PATH may not match the macOS SDK. PyTorch's process gives the symbols.
        include = pathlib.Path(torch.__file__).parent / "include"
        part = path.with_suffix(".part")
        subprocess.run(["/usr/bin/clang++", "-std=c++20", "-fobjc-arc", "-O2", "-dynamiclib",
                        "-undefined", "dynamic_lookup", "-isystem", include, SOURCE,
                        "-framework", "Foundation", "-framework", "Metal", "-o", part],
                       check=True)
        part.rename(path)
    for old in SOURCE.parent.glob("libgpu_error-*.dylib"):
        if old != path:
            old.unlink()
    return path


@functools.cache
def load():
    """Returns the library, or None if it is not built for this PyTorch or
    does not load."""
    try:
        functions = ctypes.CDLL(str(library()))
    except OSError:
        return None
    functions.applegpu_new_fence.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t]
    functions.applegpu_new_fence.restype = ctypes.c_void_p
    functions.applegpu_wait_fence.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    functions.applegpu_wait_fence.restype = ctypes.c_bool
    functions.applegpu_free_fence.argtypes = [ctypes.c_void_p]
    functions.applegpu_free_fence.restype = None
    return functions


class Fence:
    """The point that the work of the MPS streams `stream_ids` has reached.
    Commits that work. Needs the library."""

    def __init__(self, stream_ids):
        ids = (ctypes.c_int64 * len(stream_ids))(*stream_ids)
        self.handle = load().applegpu_new_fence(ids, len(ids))
        weakref.finalize(self, load().applegpu_free_fence, self.handle).atexit = False

    def wait(self):
        """Waits for the work before the fence, and raises its GPU error."""
        message = ctypes.create_string_buffer(MESSAGE_BYTES)
        if load().applegpu_wait_fence(self.handle, message, MESSAGE_BYTES):
            raise RuntimeError(message.value.decode(errors="replace"))


if __name__ == "__main__":
    print(build())
