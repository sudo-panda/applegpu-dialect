# Checks that vLLM serves Qwen/Qwen3-0.6B on the Tritonite platform: vLLM finds
# the platform through its entry point, the model runs in bf16 on MPS, and its
# Triton kernels compile with Tritonite. Greedy decoding is checked against
# Hugging Face transformers in f32 on the CPU, fed the same tokens: each of
# vLLM's tokens must be within TOL of the best f32 logit. Random sampling with
# top_k = 1 leaves only the best token, so it must pass the same check. The probe
# of the server's /health_generate must work between requests.
#
# REQUIRES: apple-triton-plugin, tritonite, vllm, mps, vllm-tritonite, qwen3-0.6b
# RUN: rm -rf %t
# RUN: env TRITONITE_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     VLLM_PLUGINS=tritonite VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 \
# RUN:     %triton_python %s | FileCheck %s

import gc
import sys

import torch
import triton

MODEL = "Qwen/Qwen3-0.6B"
# bf16 weights and activations move the logits: near 32, bf16 alone rounds a
# logit to a multiple of 0.125. So a near-tie can pick another token, but a
# wrong kernel gives gaps of whole units.
TOL = 0.5
PROMPTS = [
    "The capital of France is",
    "Write a haiku about compilers:",
    "1, 2, 3, 4,",
    "def fibonacci(n):",
]

compiled = set()


# Records each kernel that Triton compiles. The engine runs in this process
# (VLLM_ENABLE_V1_MULTIPROCESSING=0), so the listener sees them all.
def listener(src, metadata, metadata_group, times, cache_hit):
    compiled.add(src.fn.__name__ if hasattr(src, "fn") else metadata["name"])


triton.knobs.compilation.listener = listener


def serve():
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform

    llm = LLM(MODEL, dtype="bfloat16", max_model_len=1024, max_num_seqs=4,
              gpu_memory_utilization=0.3)
    print("platform:", type(current_platform).__name__)
    results = []
    for options in (dict(temperature=0.0), dict(temperature=1.0, top_k=1, top_p=0.95)):
        outs = llm.generate(PROMPTS, SamplingParams(max_tokens=24, **options))
        results += [(list(o.prompt_token_ids), list(o.outputs[0].token_ids), o.outputs[0].text)
                    for o in outs]
        llm.llm_engine.model_executor.probe_forward()
        print("probe: ok")
    del llm
    gc.collect()
    torch.mps.empty_cache()
    return results


def check(results):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    worst = 0.0
    matches = total = 0
    for prompt, tokens, text in results:
        ids = torch.tensor([prompt + tokens[:-1]])
        with torch.no_grad():
            logits = model(ids).logits[0, len(prompt) - 1:]
        picked = logits[torch.arange(len(tokens)), torch.tensor(tokens)]
        gaps = logits.max(dim=-1).values - picked
        worst = max(worst, gaps.max().item())
        matches += int((gaps == 0).sum())
        total += len(tokens)
        print(f"{text!r}: largest gap {gaps.max().item():.3f}")
    print(f"tokens equal to the f32 argmax: {matches} of {total}; largest gap {worst:.3f}")
    return worst <= TOL


results = serve()
print("compiled by applegpu:", " ".join(sorted(compiled)))
ok = check(results)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

# The runner's and the sampler's kernels, vLLM's attention, its KV-cache write
# and the platform's RMSNorm and RoPE all compile with the backend. The requests
# above use no penalties, logit bias, bad words, min_p, logprobs or temperature
# other than 0 and 1. The kernels for those compile only if the worker warms up
# the sampler. The names print in alphabetical order.
# CHECK: platform: AppleGPUPlatform
# CHECK-COUNT-2: probe: ok
# CHECK: compiled by applegpu:
# CHECK-SAME: _apply_write_kernel
# CHECK-SAME: _bad_words_kernel
# CHECK-SAME: _bias_kernel
# CHECK-SAME: _bincount_kernel
# CHECK-SAME: _compute_slot_mappings_kernel
# CHECK-SAME: _gather_block_tables_kernel
# CHECK-SAME: _gumbel_sample_kernel
# CHECK-SAME: _min_p_kernel
# CHECK-SAME: _penalties_kernel
# CHECK-SAME: _post_update_kernel
# CHECK-SAME: _prepare_pos_seq_lens_kernel
# CHECK-SAME: _prepare_prefill_inputs_kernel
# CHECK-SAME: _temperature_kernel
# CHECK-SAME: _topk_log_softmax_kernel
# CHECK-SAME: kernel_unified_attention
# CHECK-SAME: reshape_and_cache_kernel_flash
# CHECK-SAME: rms_norm_kernel
# CHECK-SAME: rope_kernel
# CHECK: PASS
