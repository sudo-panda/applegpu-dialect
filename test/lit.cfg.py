# -*- Python -*-
# Configures lit for the applegpu tests: the tools, the substitutions, and the
# lit features that tell each test what this machine can run.

import os
import subprocess
import sys

import lit.formats

from lit.llvm import llvm_config

config.name = "APPLEGPU"
config.test_format = lit.formats.ShTest()
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.applegpu_obj_root, "test")

llvm_config.with_system_environment(["HOME", "INCLUDE", "LIB", "TMP", "TEMP"])

# Substitutes only FileCheck and not, instead of use_default_substitutions(),
# because Triton's LLVM has no count.
from lit.llvm.subst import FindTool, ToolSubst
llvm_config.add_tool_substitutions(
    [ToolSubst("FileCheck", unresolved="fatal"),
     ToolSubst(r"\| \bnot\b", command=FindTool("not"), verbatim=True, unresolved="fatal")],
    [config.llvm_tools_dir])

config.applegpu_tools_dir = os.path.join(config.applegpu_obj_root, "bin")

llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

tool_dirs = [config.applegpu_tools_dir, config.llvm_tools_dir]
tools = [
    "applegpu-opt",
    "applegpu-translate",
]

llvm_config.add_tool_substitutions(tools, tool_dirs)

# The GPU runner from test/runners/run_grid.mm, which is built only on macOS.
config.substitutions.append(
    ("%run_grid", '"%s"' % os.path.join(config.test_exec_root, "runners", "run-grid")))

# Sets the metal feature, for the tests that compile MSL, when xcrun metal runs.
try:
    subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], check=True,
                   capture_output=True, timeout=60)
    config.available_features.add("metal")
except Exception:
    pass

# Sets the gpu feature, for the tests that run kernels on the GPU, unless
# "lit -D applegpu_gpu=0" turns it off. lit cannot tell if a GPU runs kernels
# correctly, so the parameter is for a GPU that is not expected to, such as the
# virtual GPU of a virtual machine.
run_on_gpu = lit_config.params.get("applegpu_gpu", "1") not in ("0", "false", "off", "")
if "metal" in config.available_features and run_on_gpu:
    config.available_features.add("gpu")

# Runs every test under Metal's shader validation or API validation, as
# "lit -D applegpu_metal_validation=shader" or "=api" chooses. A shader
# validation report fails its test through MetalValidationTest, and an API
# validation error aborts the process. Only one layer runs, because under shader
# validation the API validation counts the threadgroup memory of a kernel twice.
metal_validation = lit_config.params.get("applegpu_metal_validation", "0")
if metal_validation == "shader":
    sys.path.append(os.path.dirname(__file__))
    from lit_metal_validation import MetalValidationTest
    config.environment.update({
        "MTL_SHADER_VALIDATION": "1",
        "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1",
    })
    # lit cuts the stderr of each command at output_limit characters, 10240 by
    # default. That would hide the reports after the cut from the test format.
    lit_config.params["output_limit"] = str(sys.maxsize)
    config.test_format = MetalValidationTest()
elif metal_validation == "api":
    config.environment["MTL_DEBUG_LAYER"] = "1"
elif metal_validation not in ("0", "false", "off", ""):
    lit_config.fatal("applegpu_metal_validation must be shader or api, not %r" % metal_validation)


# Loads the sanitizer runtime of the build (LLVM_USE_SANITIZER) into each test
# process on macOS, through DYLD_INSERT_LIBRARIES, because the plugin runs in
# Triton's tools and Python, which do not link it. strip_env=0 keeps the runtime
# in child processes such as triton-opt, and UBSan stops at its first report.
# The options in the environment override these defaults.
sanitizer = next((s for s in ("asan", "ubsan") if s in config.available_features), None)
if sanitizer and "system-darwin" in config.available_features:
    runtime = subprocess.run(
        [config.host_cxx, "-print-file-name=libclang_rt.%s_osx_dynamic.dylib" % sanitizer],
        check=True, capture_output=True, text=True).stdout.strip()
    if not os.path.isfile(runtime):
        lit_config.fatal("%s has no sanitizer runtime %s" % (config.host_cxx, runtime))
    config.environment["DYLD_INSERT_LIBRARIES"] = runtime
    for name, defaults in (("ASAN_OPTIONS", "strip_env=0"),
                           ("UBSAN_OPTIONS", "strip_env=0:halt_on_error=1:print_stacktrace=1")):
        config.environment[name] = ":".join(filter(None, [defaults, os.environ.get(name)]))


# Hides the Triton test folders (test/Triton, test/TritonPlugin and
# test/Integration/Triton) without Triton support (APPLEGPU_ENABLE_TRITON).
# "lit -D applegpu_enable_triton=0|1" overrides the setting of the build.
enable_triton = lit_config.params.get("applegpu_enable_triton")
if enable_triton is not None:
    config.applegpu_enable_triton = enable_triton not in ("0", "false", "off", "")
if not config.applegpu_enable_triton:
    config.excludes = ["Triton", "TritonPlugin"]

# lit itself and the test folder, for the tests of this configuration.
config.substitutions.append(("%lit", '"%s"' % config.lit_path))
config.substitutions.append(("%applegpu_test_dir", '"%s"' % config.test_exec_root))


# Returns True when the Triton Python imports triton and triton-opt exists.
# Without them, the Triton tests are unsupported. The import skips the backends
# that Triton finds through entry points, such as tritonite, so that an error
# in one of them fails the tests instead of hiding them.
def triton_available(python, triton_opt):
    if not (os.path.isfile(python) and os.path.isfile(triton_opt)):
        return False
    try:
        subprocess.run([python, "-c", "import triton"], check=True,
                       capture_output=True, timeout=120,
                       env=dict(os.environ, TRITON_BACKENDS_IN_TREE="1"))
        return True
    except Exception:
        return False


if config.applegpu_enable_triton and triton_available(config.triton_python, config.triton_opt):
    config.available_features.add("triton")
    config.substitutions.append(("%triton_python", '"%s"' % config.triton_python))
    config.substitutions.append(("%triton_opt", '"%s"' % config.triton_opt))
    config.substitutions.append(("%triton_tensor_layout", '"%s"' % config.triton_tensor_layout))
    config.substitutions.append(
        ("%triton_to_ttgir", '"%s" "%s" --triton-opt "%s"' % (
            config.triton_python,
            os.path.join(config.test_source_root, "runners", "triton_to_ttgir.py"),
            config.triton_opt)))

    # Puts test/runners and triton-plugin/ on PYTHONPATH, so that the .py tests
    # can import the helpers, such as run_kernel, and this checkout's
    # tritonite package, ahead of an installed copy.
    config.environment["PYTHONPATH"] = os.pathsep.join(
        [os.path.join(config.test_source_root, "runners"),
         os.path.join(os.path.dirname(config.test_source_root), "triton-plugin")])

    # The Apple Triton plugin (triton-plugin/), built with the tests.
    if config.apple_triton_plugin:
        config.available_features.add("apple-triton-plugin")
        config.substitutions.append(("%apple_triton_plugin", '"%s"' % config.apple_triton_plugin))

    # Sets the tritonite feature when the Triton Python has the entry point
    # through which Triton finds the Triton backend.
    result = subprocess.run(
        [config.triton_python, "-c",
         "from importlib.metadata import entry_points; "
         "print(any(e.name == 'tritonite' for e in entry_points(group='triton.backends')))"],
        capture_output=True, text=True)
    if result.stdout.strip() == "True":
        config.available_features.add("tritonite")

    # Sets the vllm feature and %vllm_dir, the folder of vLLM's sources, for the
    # tests of vLLM's Triton kernels.
    result = subprocess.run(
        [config.triton_python, "-c",
         "import importlib.util, os; s = importlib.util.find_spec('vllm'); "
         "print(os.path.dirname(s.origin) if s else '')"],
        capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        config.available_features.add("vllm")
        config.substitutions.append(("%vllm_dir", '"%s"' % result.stdout.strip()))

    # Sets the mps feature, for the tests that run kernels on MPS tensors, when
    # the Triton Python has PyTorch and PyTorch's MPS backend works.
    try:
        subprocess.run(
            [config.triton_python, "-c", "import torch; assert torch.backends.mps.is_available()"],
            check=True, capture_output=True, timeout=120)
        config.available_features.add("mps")
    except Exception:
        pass

    # Sets vllm-tritonite when the Triton Python has the entry point of the vLLM
    # platform plugin.
    result = subprocess.run(
        [config.triton_python, "-c",
         "from importlib.metadata import entry_points; "
         "print(any(e.name == 'tritonite' for e in entry_points(group='vllm.platform_plugins')))"],
        capture_output=True, text=True)
    if result.stdout.strip() == "True":
        config.available_features.add("vllm-tritonite")

    # Sets qwen3-0.6b when Hugging Face's cache has the weights of
    # Qwen/Qwen3-0.6B, so that no test downloads them.
    result = subprocess.run(
        [config.triton_python, "-c",
         "from huggingface_hub import try_to_load_from_cache as f; "
         "print(isinstance(f('Qwen/Qwen3-0.6B', 'model.safetensors'), str))"],
        capture_output=True, text=True)
    if result.stdout.strip() == "True":
        config.available_features.add("qwen3-0.6b")
