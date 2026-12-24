"""The vLLM platform plugin "applegpu", which serves models on PyTorch's MPS
device with the applegpu Triton backend."""

import importlib.util
import os


def register():
    """Returns the platform class's name when PyTorch's MPS backend works,
    and None when it does not.

    vLLM starts only when one platform plugin is active, and vllm-metal's
    plugin is active on every Mac. So when vllm-metal is installed, this
    plugin is active only if VLLM_PLUGINS names it: VLLM_PLUGINS=applegpu.
    """
    import torch

    if not torch.backends.mps.is_available():
        return None
    named = "applegpu" in os.environ.get("VLLM_PLUGINS", "").split(",")
    if importlib.util.find_spec("vllm_metal") is not None and not named:
        return None
    return "triton_applegpu.vllm_plugin.platform.AppleGPUPlatform"
