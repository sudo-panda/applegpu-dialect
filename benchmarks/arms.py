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
    names. Exits when there is none, since arm B cannot compile its kernels
    without it, or when `ninja -n` would still build the plugin or the applegpu
    libraries, since the numbers would then name code that the plugin lacks."""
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
        # Skips the plugin's own external-project steps, which the outer build always lists.
        if any(line.startswith("[") and "'apple-triton-plugin'" not in line
               for line in out.splitlines()):
            sys.exit("the Triton plugin is older than its sources: run "
                     f"ninja -C {build} apple-triton-plugin")
    return found.group(1)


def setup(arm):
    """Sets the environment of `arm`, one of ARMS: mps is arm A, vllm-metal's
    MPS backend, and applegpu is arm B, our vLLM platform, with the plugin of
    plugin_library() and this checkout's triton-plugin/ first on sys.path. Exits
    when arm B's GPU error check does not build. Both arms run vLLM's engine in
    this process, and read the model from the Hugging Face cache."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    if arm == "mps":
        os.environ.pop("VLLM_PLUGINS", None)
        os.environ["VLLM_METAL_BACKEND"] = "mps"
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    else:
        os.environ["VLLM_PLUGINS"] = "applegpu"
        os.environ["APPLEGPU_TRITON_PLUGIN"] = plugin_library()
        plugin = os.path.join(REPO, "triton-plugin")
        sys.path.insert(0, plugin)
        # Builds the GPU error check, because the platform runs a slower one
        # without it.
        module = "triton_applegpu.vllm_plugin.gpu_error"
        if subprocess.run([sys.executable, "-P", "-m", module], stdout=subprocess.DEVNULL,
                          env={**os.environ, "PYTHONPATH": plugin}).returncode:
            sys.exit(f"{module} did not build")
