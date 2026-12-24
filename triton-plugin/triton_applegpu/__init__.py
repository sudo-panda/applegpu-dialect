"""A Triton backend for Apple GPUs.

Triton finds it through the entry point "applegpu" in the group
"triton.backends", which pyproject.toml declares. Triton then imports two
modules:
- compiler: compiles a kernel in Triton's process, with Triton's passes,
  the plugin's passes and the MSL emitter.
- driver: loads the MSL and launches the kernel on PyTorch's MPS tensors.

The backend loads the plugin library (libAppleTritonPlugin.dylib) from the
path in the environment variable APPLEGPU_TRITON_PLUGIN.
"""

# Imports Triton before compiler and driver. Triton's import looks for
# backends and imports both modules, so neither may start loading first:
# Triton would find it half loaded, without its backend class.
import triton  # noqa: E402,F401
