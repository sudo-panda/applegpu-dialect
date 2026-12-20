set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name AppleGPUConversion)
add_public_tablegen_target(MLIRAppleGPUConversionPassIncGen)
add_mlir_doc(Passes AppleGPUConversionPasses AppleGPU/ -gen-pass-doc)
