"""Holds Tritonite, the Triton backend for Apple GPUs. Triton imports its
compiler and driver modules through the entry point "tritonite" in the group
"triton.backends".
"""

# Imports Triton before compiler and driver. Triton's import looks for
# backends and imports both modules, so neither may start loading first:
# Triton would find it half loaded, without its backend class.
import triton  # noqa: E402,F401
