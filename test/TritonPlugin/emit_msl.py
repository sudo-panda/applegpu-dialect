# Runs the plugin's apple_emit_msl pass from Triton's Python, reads the MSL it
# stores on the module (the applegpu.msl attribute), and checks that it is the
# same as what applegpu-translate prints for the same IR.
#
# RUN: %triton_python %s %apple_triton_plugin %S/../Dialect/AppleGPU/ops.mlir > %t.plugin.metal
# RUN: applegpu-translate --mlir-to-msl %S/../Dialect/AppleGPU/ops.mlir > %t.translate.metal
# RUN: diff %t.plugin.metal %t.translate.metal
import sys

from triton._C.libtriton import ir, passes  # pyright: ignore[reportMissingImports]

plugin, source = sys.argv[1:3]
ir.extend_dialects_with(plugin)  # our dialects, for load_dialects
passes.plugin.extend_with(plugin)  # our passes, as passes.plugin.add_*

context = ir.context()
ir.load_dialects(context)
module = ir.parse_mlir_module(source, context)
pm = ir.pass_manager(context)
passes.plugin.add_apple_emit_msl(pm)
pm.run(module, "apple_emit_msl")
msl = module.get_operation().get_str_attr("applegpu.msl")
if msl is None:
    sys.exit("error: the module has no applegpu.msl attribute")
sys.stdout.write(msl)
