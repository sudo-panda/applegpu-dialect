# Checks that vLLM serves Qwen/Qwen3-0.6B on the applegpu platform: vLLM finds
# the platform through its entry point, the model runs in bf16 on MPS, and its
# Triton kernels compile with the applegpu backend: vLLM's Triton attention,
# its KV-cache write and the kernels of its GPU model runner.
#
# Greedy decoding is checked against Hugging Face transformers in f32 on the
# CPU, fed the same tokens. At each step, vLLM's token must be within TOL =
# 0.5 of the best f32 logit. bf16 weights and activations move the logits:
# near 32, bf16 alone rounds a logit to a multiple of 0.125. So a near-tie
# can pick another token, but a wrong kernel gives gaps of whole units.
#
# The engine runs in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0), so
# Triton's compile listener sees each kernel that the backend compiles.
#
# REQUIRES: apple-triton-plugin, triton-applegpu, vllm, mps, vllm-applegpu, qwen3-0.6b
# RUN: rm -rf %t
# RUN: env APPLEGPU_TRITON_PLUGIN=%apple_triton_plugin TRITON_CACHE_DIR=%t \
# RUN:     VLLM_PLUGINS=applegpu VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 \
# RUN:     %triton_python %s | FileCheck %s

import gc
import sys

import torch
import triton

MODEL = "Qwen/Qwen3-0.6B"
TOL = 0.5
PROMPTS = [
    "The capital of France is",
    "Write a haiku about compilers:",
    "1, 2, 3, 4,",
    "def fibonacci(n):",
]

compiled = set()


def listener(src, metadata, metadata_group, times, cache_hit):
    compiled.add(src.fn.__name__ if hasattr(src, "fn") else metadata["name"])


triton.knobs.compilation.listener = listener


def serve():
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform

    llm = LLM(MODEL, dtype="bfloat16", max_model_len=1024, max_num_seqs=4,
              gpu_memory_utilization=0.3)
    print("platform:", type(current_platform).__name__)
    outs = llm.generate(PROMPTS, SamplingParams(temperature=0.0, max_tokens=24))
    results = [(list(o.prompt_token_ids), list(o.outputs[0].token_ids), o.outputs[0].text)
               for o in outs]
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

# The runner's kernels, vLLM's attention and its KV-cache write all compile
# with the backend. The listener prints the names in alphabetical order.
# CHECK: platform: AppleGPUPlatform
# CHECK: compiled by applegpu:
# CHECK-SAME: _apply_write_kernel
# CHECK-SAME: _compute_slot_mappings_kernel
# CHECK-SAME: _gather_block_tables_kernel
# CHECK-SAME: _gumbel_sample_kernel
# CHECK-SAME: _post_update_kernel
# CHECK-SAME: _prepare_pos_seq_lens_kernel
# CHECK-SAME: _prepare_prefill_inputs_kernel
# CHECK-SAME: kernel_unified_attention
# CHECK-SAME: reshape_and_cache_kernel_flash
# CHECK: PASS
