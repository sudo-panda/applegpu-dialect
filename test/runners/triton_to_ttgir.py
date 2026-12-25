"""Prints the IR of one @triton.jit kernel, compiled for an Apple GPU.

Other helpers, such as run_kernel.py, import its specialize and compile_kernel.

Usage:
  PYTHONPATH=triton-plugin triton_to_ttgir.py <kernel.py> <kernel-name>
      --signature x_ptr=*fp32,n=i32 [--constexpr BLOCK=128,stride=1]
      [--divisible n] [--num-warps 4] [--target apple:<chip>] [--plugin PATH]
      [--emit ttgir|applegpu|msl|metadata] [--vllm] [--triton-opt PATH]

  --signature   the runtime arguments and their Triton types
  --constexpr   the arguments that become constants: numbers, True, False or
                None (a pointer passed as None); give the integers that are 1
                at run time, as Triton's launcher does
  --divisible   the integer arguments that are multiples of 16 at run time
  --num-warps   SIMD-groups per program
  --target      the ttg.target of the module
  --plugin      a Triton plugin library to load (dialects and passes)
  --emit        the stage to print: ttgir (the default), applegpu (the
                per-thread IR that applegpu-opt and applegpu-translate read),
                msl, or metadata (the JSON of translateToMSLMetadata); all but
                ttgir need --plugin
  --vllm        the kernel is in vLLM's sources
  --triton-opt  triton-opt from the same Triton, which prints the TTGIR in the
                generic form that applegpu-opt reads with
                --allow-unregistered-dialect
"""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys

import triton
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget, Language
from triton.compiler import ASTSource
from triton_applegpu.compiler import AppleGPUBackend, load_plugin

PRINT_FLAGS = ["--mlir-print-op-generic", "--mlir-print-local-scope", "--mlir-print-debuginfo"]


def parse_pairs(text):
    pairs = {}
    if not text:
        return pairs
    for item in text.split(","):
        name, sep, value = item.partition("=")
        if not sep:
            sys.exit(f"error: expected name=value, got '{item}'")
        pairs[name.strip()] = value.strip()
    return pairs


def parse_constant(value):
    named = {"None": None, "True": True, "False": False}
    if value in named:
        return named[value]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        sys.exit(f"error: constant '{value}' is not None, True, False or a number")


class InactiveDriver:
    @staticmethod
    def is_active():
        return False


# Supports no target, since Triton asks every backend's compiler when it
# picks the backend for a launch.
class InactiveCompiler:
    @staticmethod
    def supports_target(target):
        return False


def keep_vllm_triton_on():
    """Registers an inactive Triton backend named "cpu", because vLLM's macOS
    build turns Triton off without one, and its kernels become placeholders."""
    from triton.backends import Backend, backends
    backends.setdefault("cpu", Backend(compiler=InactiveCompiler, driver=InactiveDriver))


def load_kernel(path, name):
    spec = importlib.util.spec_from_file_location("ttgir_kernel_module", path)
    if spec is None or spec.loader is None:
        sys.exit(f"error: cannot load {path} as a Python module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    kernel = getattr(module, name, None)
    while kernel is not None and not isinstance(kernel, triton.runtime.JITFunction):
        kernel = getattr(kernel, "fn", None)  # @triton.autotune, @triton.heuristics
    if kernel is None:
        sys.exit(f"error: '{name}' in {path} is not a @triton.jit kernel")
    return kernel


def specialize(kernel, given, constexprs, divisible):
    """Returns ASTSource's signature, constants and attributes for `kernel`,
    from `given` ({"n": "i32"}), `constexprs` ({"BLOCK": 128}) and `divisible`
    (names), as Triton's launcher specializes: each pointer and each name in
    `divisible` gets tt.divisibility = 16, and an omitted parameter takes its
    default when that is None or a tl.constexpr. Exits on a bad argument."""
    constexprs = dict(constexprs)
    unknown = [n for n in set(given) | set(constexprs) | divisible if n not in kernel.arg_names]
    if unknown:
        sys.exit(f"error: {kernel.__name__} has no argument {', '.join(sorted(unknown))}")
    # ASTSource wants every parameter, in order; constants are typed
    # "constexpr" and their values passed separately.
    signature = {}
    for param in kernel.params:
        name = param.name
        if (name not in constexprs and name not in given and param.has_default
                and (param.is_constexpr or param.default is None)):
            constexprs[name] = param.default  # as when a caller leaves it out
        if name in constexprs:
            signature[name] = "constexpr"
        elif name in given:
            signature[name] = given[name]
        else:
            sys.exit(f"error: argument '{name}' is in neither --signature nor --constexpr")
    for name in divisible:
        if not signature[name].startswith("i"):
            sys.exit(f"error: --divisible '{name}' is not an integer argument")
    attrs = {(i,): [["tt.divisibility", 16]] for i, name in enumerate(kernel.arg_names)
             if signature[name].startswith("*") or name in divisible}
    return signature, constexprs, attrs


def compile_kernel(kernel, signature, constexprs, attrs, num_warps, target, plugin_passes, emit):
    """Compiles `kernel` in this process up to the stage `emit`, as --emit
    names it, and returns the module. The arguments after `kernel` come from
    specialize and load_plugin, and `target` is the ttg.target apple:<chip>.
    For msl and metadata, the module holds the attributes applegpu.msl and
    applegpu.metadata."""
    chip = target.removeprefix("apple:")
    if chip == target:
        sys.exit(f"error: target '{target}' does not start with apple:")
    backend = AppleGPUBackend(GPUTarget("metal", chip, 32), plugin_passes)
    options = backend.parse_options({"num_warps": num_warps})
    source = ASTSource(kernel, signature, constexprs, attrs)

    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = source.make_ir(backend.target, options, backend.get_codegen_implementation(options),
                            backend.get_module_map(), context)

    # The backend's stages, as Triton runs them. Each one changes the module in
    # place; the msl stage stores the MSL and the metadata on it.
    stages = {}
    backend.add_stages(stages, options, Language.TRITON)
    last = "msl" if emit == "metadata" else emit
    for name, stage in stages.items():
        stage(module, {})
        if name == last:
            break
    return module


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("file")
    parser.add_argument("kernel")
    parser.add_argument("--signature", required=True,
                        help="runtime arguments, e.g. x_ptr=*fp32,n=i32")
    parser.add_argument("--constexpr", default="",
                        help="constant arguments, e.g. BLOCK=128,stride=1")
    parser.add_argument("--divisible", default="",
                        help="integer arguments that are multiples of 16, e.g. M,N,K")
    parser.add_argument("--num-warps", type=int, default=4,
                        help="SIMD-groups per program (default 4)")
    parser.add_argument("--target", default="apple:m1",
                        help="ttg.target of the module (default apple:m1)")
    parser.add_argument("--plugin", help="Triton plugin library to load")
    parser.add_argument("--emit", choices=["ttgir", "applegpu", "msl", "metadata"],
                        default="ttgir",
                        help="stage to print (default ttgir); the others need --plugin")
    parser.add_argument("--vllm", action="store_true",
                        help="the kernel is in vLLM's sources (keeps vLLM's Triton on)")
    parser.add_argument("--triton-opt", default=shutil.which("triton-opt"),
                        help="triton-opt from the same Triton (default: on PATH)")
    args = parser.parse_args()
    if not args.triton_opt:
        sys.exit("error: triton-opt not found; pass --triton-opt")
    if args.emit != "ttgir" and not args.plugin:
        sys.exit(f"error: --emit {args.emit} needs --plugin")

    plugin_passes = load_plugin(args.plugin) if args.plugin else ()
    if args.vllm:
        keep_vllm_triton_on()
    kernel = load_kernel(args.file, args.kernel)
    signature, constexprs, attrs = specialize(
        kernel, parse_pairs(args.signature),
        {k: parse_constant(v) for k, v in parse_pairs(args.constexpr).items()},
        {n.strip() for n in args.divisible.split(",") if n.strip()})
    module = compile_kernel(kernel, signature, constexprs, attrs, args.num_warps, args.target,
                            plugin_passes, args.emit)
    if args.emit == "applegpu":
        sys.stdout.write(module.str())
        return
    if args.emit in ("msl", "metadata"):  # the attribute applegpu.msl or applegpu.metadata
        sys.stdout.write(module.get_operation().get_str_attr(f"applegpu.{args.emit}"))
        return

    env = dict(os.environ)
    if args.plugin:  # so that triton-opt can parse the plugin's attributes
        env["TRITON_PLUGIN_PATHS"] = os.pathsep.join(
            p for p in (args.plugin, env.get("TRITON_PLUGIN_PATHS")) if p)
    result = subprocess.run([args.triton_opt, *PRINT_FLAGS, "-"], input=module.str(),
                            capture_output=True, text=True, env=env)
    if result.returncode != 0:
        sys.exit(f"error: {args.triton_opt} failed:\n{result.stderr}")
    sys.stdout.write(result.stdout)


if __name__ == "__main__":
    main()
