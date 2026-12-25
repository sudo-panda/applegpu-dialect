"""Sets up one arm of the benchmark for a script that runs vLLM's engine in
its own process, before the script imports vLLM."""

import os
import re
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ("mps", "applegpu")
# Gives the engine arguments of every arm, the same as the `vllm serve` flags
# in run_arm.sh.
ENGINE_ARGS = dict(
    model="Qwen/Qwen3-0.6B",
    dtype="bfloat16",
    max_model_len=4608,
    max_num_seqs=8,
    max_num_batched_tokens=2048,
    block_size=16,
    kv_cache_memory_bytes=2 << 30,
    enable_prefix_caching=False,
    generation_config="vllm",
)


def plugin_library():
    """Returns the path of the Triton plugin that build/test/lit.site.cfg.py
    names. Exits when the file names none or the library is missing, since
    arm B cannot compile its kernels without it.

    Also exits when `ninja -n` would still build something for the plugin,
    since the numbers would then name code that the plugin does not hold. The
    outer build always lists the plugin's own external-project steps, so only
    its other steps (the applegpu libraries) and the plugin's build count."""
    build = os.path.join(REPO, "build")
    site = os.path.join(build, "test", "lit.site.cfg.py")
    try:
        with open(site) as f:
            found = re.search(r'^config\.apple_triton_plugin = "(.*)"$', f.read(), re.M)
    except OSError:
        found = None
    if not found or not os.path.isfile(found.group(1)):
        sys.exit(f"no Triton plugin named in {site}: build this checkout with Triton")
    if not shutil.which("ninja"):
        sys.exit("no ninja on PATH to check that the Triton plugin is up to date")
    dry_runs = [
        ["ninja", "-C", build, "-n", "apple-triton-plugin"],
        ["ninja", "-C", os.path.join(build, "triton-plugin"), "-n"],
    ]
    for cmd in dry_runs:
        out = subprocess.run(cmd, capture_output=True, text=True).stdout
        if any(line.startswith("[") and "'apple-triton-plugin'" not in line
               for line in out.splitlines()):
            sys.exit("the Triton plugin is older than its sources: run "
                     f"ninja -C {build} apple-triton-plugin")
    return found.group(1)


def setup(arm):
    """Sets the environment of `arm`, one of ARMS:
      mps       arm A, vllm-metal's MPS backend (VLLM_METAL_BACKEND=mps);
      applegpu  arm B, our vLLM platform (VLLM_PLUGINS=applegpu), with the
                Triton plugin that plugin_library() gives
                (APPLEGPU_TRITON_PLUGIN), and this checkout's triton-plugin/
                first on sys.path.
    Both run vLLM's engine in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0)
    and read the model from the Hugging Face cache (HF_HUB_OFFLINE=1)."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    if arm == "mps":
        os.environ.pop("VLLM_PLUGINS", None)
        os.environ["VLLM_METAL_BACKEND"] = "mps"
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    else:
        os.environ["VLLM_PLUGINS"] = "applegpu"
        os.environ["APPLEGPU_TRITON_PLUGIN"] = plugin_library()
        sys.path.insert(0, os.path.join(REPO, "triton-plugin"))
