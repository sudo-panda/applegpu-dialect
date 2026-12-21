// Checks that the plugin exports none of MLIR's or LLVM's code: those
// symbols come from the process that loads it, so the process has a single
// MLIR. The upstream code it links, which that process lacks, is hidden:
// SubgroupReduceLowering's patterns and the CFG-to-SCF lift
// (ControlFlowToSCF and transformCFGToSCF). Its exported symbols are its
// entry point and our classes (applegpu, apple_tt), including the TypeIDs
// MLIR gives them. Template code that every user of a header gets a copy of
// is "weak" and merged by the loader, so it is left out.
// Names are mangled: mlir::x is N4mlir..., and ours contain 8applegpu or
// 8apple_tt.
// REQUIRES: system-darwin
// RUN: nm -gU -m %apple_triton_plugin | FileCheck %s --check-prefix=ENTRY
// RUN: nm -gU -m %apple_triton_plugin \
// RUN:   | sed -E '/weak external/d; /8applegpu|8apple_tt/d' \
// RUN:   | FileCheck %s --allow-empty
// RUN: nm -u %apple_triton_plugin | FileCheck %s --check-prefix=UNDEF --allow-empty
// RUN: nm -u %apple_triton_plugin | FileCheck %s --check-prefix=DRIVER

// The entry point Triton looks up (weak, as TRITON_PLUGIN_API declares it).
// ENTRY: external _tritonGetPluginInfo
// CHECK-NOT: {{__Z[A-Z]*N[A-Z]*4(mlir|llvm)}}

// It needs no op of NVIDIA's or AMD's dialects, which a Triton built without
// that backend lacks. The object of SubgroupReduceLowering's patterns holds
// AMD patterns as well, which dead stripping drops.
// UNDEF-NOT: {{N4mlir(6amdgpu|5ROCDL|4NVVM|5nvgpu)}}

// The conversion driver comes from the process. transformCFGToSCF's archive,
// MLIRTransformUtils, also holds the driver, and the plugin links only
// transformCFGToSCF's object of it, so it has no hidden copy of the driver.
// DRIVER: __ZN4mlir19applyFullConversion
