# Checks that the plugin's apple_emit_msl pass, run from Triton's Python,
# stores on the module the same MSL and JSON that applegpu-translate prints for
# the same IR: applegpu.msl as --mlir-to-msl prints it, and applegpu.metadata
# as --mlir-to-msl-metadata prints it.
#
# RUN: %triton_python %s %apple_triton_plugin %S/../Target/MSL/msl_emit.mlir \
# RUN:   %t.plugin.metal %t.plugin.json
# RUN: applegpu-translate --mlir-to-msl %S/../Target/MSL/msl_emit.mlir > %t.translate.metal
# RUN: diff %t.plugin.metal %t.translate.metal
# RUN: applegpu-translate --mlir-to-msl-metadata %S/../Target/MSL/msl_emit.mlir > %t.translate.json
# RUN: diff %t.plugin.json %t.translate.json
import sys

from triton._C.libtriton import ir, passes  # pyright: ignore[reportMissingImports]

plugin, source, msl_path, metadata_path = sys.argv[1:5]
ir.extend_dialects_with(plugin)  # our dialects, for load_dialects
passes.plugin.extend_with(plugin)  # our passes, as passes.plugin.add_*

context = ir.context()
ir.load_dialects(context)
module = ir.parse_mlir_module(source, context)
pm = ir.pass_manager(context)
passes.plugin.add_apple_emit_msl(pm)
pm.run(module, "apple_emit_msl")
for name, path in (("applegpu.msl", msl_path), ("applegpu.metadata", metadata_path)):
    text = module.get_operation().get_str_attr(name)
    if text is None:
        sys.exit(f"error: the module has no {name} attribute")
    with open(path, "w") as out:
        out.write(text)
