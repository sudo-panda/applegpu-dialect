// Checks that the plugin exports only its entry point and our classes
// (applegpu, apple_tt, with the TypeIDs that MLIR gives them), and none of
// MLIR's or LLVM's code. That code comes from the process that loads the
// plugin, so the process has a single MLIR. Names are mangled: mlir::x is
// N4mlir..., and ours contain 8applegpu or 8apple_tt.
// REQUIRES: system-darwin

// The entry point that Triton looks up (weak, as TRITON_PLUGIN_API declares
// it).
// RUN: nm -gU -m %apple_triton_plugin | FileCheck %s --check-prefix=ENTRY
// ENTRY: external _tritonGetPluginInfo

// The upstream code that the plugin links, which the process lacks, is
// hidden: SubgroupReduceLowering's patterns and the CFG-to-SCF lift
// (ControlFlowToSCF and transformCFGToSCF). The loader merges "weak" symbols,
// the template code that each user of a header gets a copy of, so the check
// leaves them out.
// RUN: nm -gU -m %apple_triton_plugin \
// RUN:   | sed -E '/weak external/d; /8applegpu|8apple_tt/d' \
// RUN:   | FileCheck %s --allow-empty
// CHECK-NOT: {{__Z[A-Z]*N[A-Z]*4(mlir|llvm)}}

// It needs no op of NVIDIA's or AMD's dialects, which a Triton built without
// that backend lacks. The object of SubgroupReduceLowering's patterns holds
// AMD patterns as well, which dead stripping drops.
// RUN: nm -u %apple_triton_plugin | FileCheck %s --check-prefix=UNDEF --allow-empty
// UNDEF-NOT: {{N4mlir(6amdgpu|5ROCDL|4NVVM|5nvgpu)}}

// The conversion driver comes from the process. transformCFGToSCF's archive,
// MLIRTransformUtils, also holds the driver, and the plugin links only
// transformCFGToSCF's object of it, so it has no hidden copy of the driver.
// RUN: nm -u %apple_triton_plugin | FileCheck %s --check-prefix=DRIVER
// DRIVER: __ZN4mlir19applyFullConversion
