"""Compiles Triton kernels to MSL in Triton's process, as the applegpu backend.

A kernel goes through four stages, each a pass pipeline on the module:
- ttir: Triton's target-independent TTIR passes (make_ttir).
- ttgir: Triton's target-independent TTGIR passes, with the target
  apple:<chip>, 32 threads per warp and the plugin's TTGIR pass
  (make_ttgir).
- applegpu: the plugin's lowering to per-thread gpu + applegpu + standard
  IR, then MLIR's canonicalizer (make_applegpu).
- msl: the plugin's MSL emitter, which stores the MSL and the kernel's
  metadata JSON on the module as applegpu.msl and applegpu.metadata
  (make_msl).

The Triton passes are only those that AGENTS.md allows: no NVIDIA or AMD
pass, no pipelining and no prefetch.
"""

import dataclasses
import functools
import hashlib
import json
import os
import pathlib

from triton._C.libtriton import ir, passes
from triton.backends.compiler import BaseBackend, GPUTarget, Language
# Imported as a module: Triton requires exactly one backend class in this
# module's names.
from triton.backends.nvidia import compiler as nvidia

THREADS_PER_WARP = 32
PLUGIN_VARIABLE = "APPLEGPU_TRITON_PLUGIN"


@functools.cache
def load_plugin(path):
    """Loads the plugin's dialects and passes into this process, and returns
    its TTGIR passes for make_ttgir.

    Loads each path only once, since a second load registers no new passes
    and so fails the check below. The dialects reach only MLIR contexts that
    Triton creates after this call.
    """
    before = set(dir(passes.plugin))
    ir.extend_dialects_with(path)
    passes.plugin.extend_with(path)
    if "add_apple_accelerate_matmul" not in set(dir(passes.plugin)) - before:
        raise RuntimeError(f"{path} has no apple_accelerate_matmul pass")
    return (passes.plugin.add_apple_accelerate_matmul, )


def make_ttir(mod):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.common.add_inliner(pm)
    passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_combine(pm)
    passes.ttir.add_reorder_broadcast(pm)
    passes.common.add_cse(pm)
    passes.common.add_symbol_dce(pm)
    passes.ttir.add_loop_unroll(pm)
    pm.run(mod, "make_ttir")
    return mod


def make_ttgir(mod, target, num_warps, plugin_passes):
    common, ttir, ttgpuir = passes.common, passes.ttir, passes.ttgpuir
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    ttir.add_convert_to_ttgpuir(pm, target, num_warps, THREADS_PER_WARP, 1)
    ttgpuir.add_coalesce(pm)
    ttgpuir.add_f32_dot_tc(pm, False)
    ttgpuir.add_remove_layout_conversions(pm)
    ttgpuir.add_optimize_thread_locality(pm)
    for add_pass in plugin_passes:
        add_pass(pm)
    ttgpuir.add_remove_layout_conversions(pm)
    ttgpuir.add_optimize_dot_operands(pm, True)
    ttir.add_loop_aware_cse(pm)
    ttgpuir.add_fuse_nested_loops(pm)
    common.add_canonicalizer(pm)
    ttir.add_triton_licm(pm)
    common.add_canonicalizer(pm)
    ttgpuir.add_combine_tensor_select_and_if(pm)
    common.add_canonicalizer(pm)
    ttir.add_loop_aware_cse(pm)
    ttgpuir.add_optimize_dot_operands(pm, True)
    ttgpuir.add_remove_layout_conversions(pm)
    ttgpuir.add_reduce_data_duplication(pm)
    ttgpuir.add_reorder_instructions(pm)
    ttir.add_loop_aware_cse(pm)
    common.add_symbol_dce(pm)
    common.add_sccp(pm)
    common.add_cse(pm)
    common.add_canonicalizer(pm)
    pm.run(mod, "make_ttgir")
    return mod


def make_applegpu(mod):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.plugin.add_convert_triton_to_applegpu(pm)
    passes.plugin.add_applegpu_expand_subgroup_reduce(pm)
    passes.common.add_canonicalizer(pm)
    pm.run(mod, "make_applegpu")
    return mod


def make_msl(mod):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.plugin.add_apple_emit_msl(pm)
    pm.run(mod, "make_msl")
    return mod


@dataclasses.dataclass(frozen=True)
class AppleGPUOptions:
    """Holds the options of a compile: the ones that Triton's front end and
    launch code read, and the launch options that a caller can pass.

    The front-end values are those of Triton's CUDA backend for sm80, so
    that both front ends give the same TTIR. num_stages and enable_fp_fusion
    have no effect, because the backend does no pipelining and no fusion.
    """
    num_warps: int = 4
    num_ctas: int = 1
    num_stages: int = 1
    warp_size: int = THREADS_PER_WARP
    enable_fp_fusion: bool = True
    launch_cooperative_grid: bool = False
    extern_libs: tuple = ()
    supported_fp8_dtypes: tuple = ("fp8e4b15", "fp8e5")
    deprecated_fp8_dot_operand_dtypes: tuple = ()
    # tl.dot's default precision, which the front end records on tt.dot. The
    # plugin multiplies f32 operands in full f32 whatever it says.
    default_dot_input_precision: str = "tf32"
    allowed_dot_input_precisions: tuple = ("tf32", "tf32x3", "ieee", "bf16x3", "bf16x6")
    max_num_imprecise_acc_default: int = 0
    debug: bool = False
    sanitize_overflow: bool = True
    arch: str | None = None
    backend_name: str = "metal"
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False

    def hash(self):
        key = "_".join(f"{name}-{value}" for name, value in sorted(self.__dict__.items()))
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class AppleGPUBackend(BaseBackend):
    """Compiles for GPUTarget("metal", <chip>, 32), such as ("metal", "m4", 32).

    The last stage gives the MSL as bytes, and Triton's cache stores it as
    <kernel>.msl. It also puts the kernel's entry of the metadata JSON in
    Triton's metadata as "applegpu", which the driver binds arguments from.

    Rejects Gluon kernels and num_ctas other than 1, because the backend has
    no lowering for them.
    """
    binary_ext = "msl"

    @staticmethod
    def supports_target(target):
        return target.backend == "metal"

    def __init__(self, target, plugin_passes=None):
        """Loads the plugin at APPLEGPU_TRITON_PLUGIN, unless `plugin_passes`
        gives the passes of a plugin that the caller loaded. Triton creates
        the backend before the MLIR context of each compile, so the plugin's
        dialects reach that context."""
        super().__init__(target)
        if plugin_passes is None:
            path = os.environ.get(PLUGIN_VARIABLE)
            if not path:
                raise RuntimeError(f"set {PLUGIN_VARIABLE} to the path of libAppleTritonPlugin.dylib")
            self.plugin = path
            plugin_passes = load_plugin(path)
        else:
            self.plugin = None
        self.plugin_passes = plugin_passes
        # Triton's front end, with CUDA's code generation functions and module
        # map. No NVIDIA pass runs.
        self.frontend = nvidia.CUDABackend(GPUTarget("cuda", 80, THREADS_PER_WARP))

    @functools.cache
    def hash(self):
        """Hashes this package's sources and the plugin, since Triton's own
        cache key covers neither."""
        digest = hashlib.sha256()
        files = sorted(pathlib.Path(__file__).parent.glob("*.py"))
        if self.plugin:
            files.append(pathlib.Path(self.plugin))
        for path in files:
            digest.update(path.read_bytes())
        return f"{digest.hexdigest()}-{self.target.arch}"

    def parse_options(self, options):
        fields = AppleGPUOptions.__dataclass_fields__
        args = {k: v for k, v in options.items() if k in fields and v is not None}
        args["arch"] = self.target.arch
        parsed = AppleGPUOptions(**args)
        if parsed.num_ctas != 1:
            raise ValueError(f"the applegpu backend needs num_ctas=1, got {parsed.num_ctas}")
        return parsed

    def pack_metadata(self, metadata):
        return ()

    def get_codegen_implementation(self, options):
        return self.frontend.get_codegen_implementation(nvidia.CUDAOptions(arch="sm80"))

    def get_module_map(self):
        return self.frontend.get_module_map()

    def load_dialects(self, context):
        self.frontend.load_dialects(context)

    def add_stages(self, stages, options, language):
        if language != Language.TRITON:
            raise NotImplementedError(f"the applegpu backend cannot compile {language.name} kernels")
        stages["ttir"] = lambda src, metadata: make_ttir(src)
        stages["ttgir"] = lambda src, metadata: make_ttgir(src, f"apple:{self.target.arch}",
                                                           options.num_warps, self.plugin_passes)
        stages["applegpu"] = lambda src, metadata: make_applegpu(src)
        stages["msl"] = lambda src, metadata: self.emit_msl(src, metadata)

    @staticmethod
    def emit_msl(mod, metadata):
        """Runs make_msl on `mod`, which keeps the attributes on it, and
        returns the MSL as bytes. Fills in the metadata that Triton's launch
        code reads: the kernel's name and its threadgroup memory in bytes
        ("shared")."""
        op = make_msl(mod).get_operation()
        kernels = json.loads(op.get_str_attr("applegpu.metadata"))["kernels"]
        if len(kernels) != 1:
            raise RuntimeError(f"expected 1 kernel in the metadata, got {len(kernels)}")
        kernel = kernels[0]
        if kernel["threads_per_threadgroup"] is None:
            raise RuntimeError(f"{kernel['name']} has no threads_per_threadgroup")
        metadata["name"] = kernel["name"]
        metadata["shared"] = kernel["threadgroup_memory_bytes"]
        metadata["applegpu"] = kernel
        return op.get_str_attr("applegpu.msl").encode("utf-8")
