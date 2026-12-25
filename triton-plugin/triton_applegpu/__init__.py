"""Holds the applegpu Triton backend, whose compiler and driver modules Triton
imports through the entry point "applegpu" in the group "triton.backends".
"""

# Imports Triton before compiler and driver. Triton's import looks for
# backends and imports both modules, so neither may start loading first:
# Triton would find it half loaded, without its backend class.
import triton  # noqa: E402,F401
