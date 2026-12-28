# Checks that the vLLM platform rejects a max_model_len above the number of
# positions in the RoPE cache. The RoPE kernel does not check its positions, so
# a longer prompt would read past the cache and give wrong tokens.
#
# REQUIRES: apple-triton-plugin, tritonite, vllm, mps, vllm-tritonite, qwen3-0.6b
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     VLLM_PLUGINS=tritonite VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 \
# RUN:     %triton_python %s | FileCheck %s

import torch
from vllm import LLM
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

from tritonite.vllm_plugin.rotary import check_cache_size


def start(label, max_model_len, kv_cache_memory_bytes=1 << 26):
    """Starts vLLM on one layer of Qwen3 with dummy weights and a cache of 512
    positions. vLLM itself allows max_model_len up to model_max_length."""
    try:
        llm = LLM("Qwen/Qwen3-0.6B", dtype="bfloat16", load_format="dummy", max_num_seqs=1,
                  max_model_len=max_model_len, kv_cache_memory_bytes=kv_cache_memory_bytes,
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

# Vision towers rotate a part of each head by image positions, which
# max_model_len does not limit. The kernel never runs for them.
# CHECK: partial: accepted
with set_current_vllm_config(VllmConfig()):
    vision = RotaryEmbedding(head_size=64, rotary_dim=32, max_position_embeddings=512, base=1e4,
                             is_neox_style=True, dtype=torch.bfloat16)
check_cache_size(vision, 1024)
print("partial: accepted")
