# Checks that the vLLM platform rejects a max_model_len above the number of
# positions in the RoPE cache, but only when a layer runs the RoPE kernel. The
# kernel does not check its positions, so a longer prompt would read past the
# cache and give wrong tokens. vLLM's PyTorch code raises an error instead, so
# the platform only warns.
#
# REQUIRES: apple-triton-plugin, tritonite, vllm, mps, vllm-tritonite, qwen3-0.6b
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     VLLM_PLUGINS=tritonite VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 \
# RUN:     %triton_python %s | FileCheck %s

import torch
from vllm import LLM
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

from tritonite.vllm_plugin.rotary import check_cache_size


def start(label, max_model_len, kv_cache_memory_bytes=1 << 26, custom_ops=()):
    """Starts vLLM on one layer of Qwen3 with dummy weights and a cache of 512
    positions. vLLM itself allows max_model_len up to model_max_length."""
    try:
        llm = LLM("Qwen/Qwen3-0.6B", dtype="bfloat16", load_format="dummy", max_num_seqs=1,
                  max_model_len=max_model_len, kv_cache_memory_bytes=kv_cache_memory_bytes,
                  compilation_config=dict(custom_ops=list(custom_ops)),
                  hf_overrides=dict(num_hidden_layers=1, max_position_embeddings=512,
                                    model_max_length=1024))
        fits = llm.llm_engine.vllm_config.model_config.max_model_len <= 512
        print(f"{label}: starts, {'fits' if fits else 'too long'}")
    except ValueError as error:
        print(f"{label}: {error}")


# The last position, 511, is the last row of the cache.
# CHECK: equal: starts, fits
start("equal", 512)

# vLLM keeps the RoPE layer of the first engine and gives it to this one, so
# the check cannot depend on a new layer.
# CHECK: longer: max_model_len=513 is larger than the 512 positions of the model's RoPE cache
start("longer", 513)

# With -1, vLLM starts from 1024 positions and fits them to the KV cache. One
# token takes 4 KB here, so 1 MB holds at most 256 tokens.
# CHECK: fitted: starts, fits
start("fitted", -1, kv_cache_memory_bytes=1 << 20)

# The layer of the first engine still launches the kernel here, although this
# engine turns the kernel off. So the check must look at the layer.
# CHECK: reused, off: max_model_len=513 is larger than the 512 positions of the model's RoPE cache
start("reused, off", 513, custom_ops=["-RotaryEmbedding"])

# A new layer uses vLLM's PyTorch code, which checks its positions.
# CHECK: WARNING {{.*}}max_model_len=513 is larger than the 512 positions of the model's RoPE cache. A longer request fails
# CHECK: new, off: starts, too long
_ROPE_DICT.clear()
start("new, off", 513, custom_ops=["-RotaryEmbedding"])

# The layer of the engine before keeps the PyTorch code, although this engine
# turns the kernel on.
# CHECK: WARNING {{.*}}max_model_len=513 is larger than the 512 positions
# CHECK: reused, on: starts, too long
start("reused, on", 513)

# Vision towers rotate a part of each head by image positions, which
# max_model_len does not limit. The kernel never runs for them.
# CHECK: partial: accepted
with set_current_vllm_config(VllmConfig()):
    vision = RotaryEmbedding(head_size=64, rotary_dim=32, max_position_embeddings=512, base=1e4,
                             is_neox_style=True, dtype=torch.bfloat16)
check_cache_size(vision, 1024)
print("partial: accepted")
