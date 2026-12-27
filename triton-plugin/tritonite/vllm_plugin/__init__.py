"""Gives vLLM the platform plugin "tritonite", which serves models on PyTorch's
MPS device with the Triton backend of the same name."""

import importlib.util
import os


def register():
    """Returns the platform class's name when this plugin is active, or None.
    It needs PyTorch's MPS backend. vLLM starts only with one active platform
    plugin, and vllm-metal's is active on every Mac. So with vllm-metal
    installed, this plugin is active only when VLLM_PLUGINS names it, as in
    VLLM_PLUGINS=tritonite."""
    import torch

    if not torch.backends.mps.is_available():
        return None
    named = "tritonite" in os.environ.get("VLLM_PLUGINS", "").split(",")
    if importlib.util.find_spec("vllm_metal") is not None and not named:
        return None
    return "tritonite.vllm_plugin.platform.AppleGPUPlatform"
