// Checks that apple-emit-msl translates the module's gpu kernels with our MSL
// emitter, and stores two string attributes on the module: applegpu.metadata,
// the kernels' JSON, and applegpu.msl, their MSL. MLIR prints the attributes
// in the order of their names, with each quote as \22 and each newline as \0A.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   --apple-emit-msl -split-input-file -verify-diagnostics | FileCheck %s

// CHECK: module attributes {applegpu.metadata = "{
// CHECK-SAME: \22name\22: \22reduce\22,
// CHECK-SAME: applegpu.msl = "#include <metal_stdlib>
// CHECK-SAME: kernel void reduce(
// CHECK-SAME: simd_sum(v1)
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @reduce(%in: memref<32xf32>, %out: memref<32xf32>) kernel {
      %tid = gpu.thread_id x
      %v = memref.load %in[%tid] : memref<32xf32>
      %sum = gpu.subgroup_reduce add %v : (f32) -> f32
      memref.store %sum, %out[%tid] : memref<32xf32>
      gpu.return
    }
  }
}

// -----

// An operation that the emitter does not support fails the pass, with the
// emitter's error.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @add(%buf: memref<32xf32>) kernel {
      %tid = gpu.thread_id x
      %v = memref.load %buf[%tid] : memref<32xf32>
      // expected-error @+1 {{MSL emitter does not support this operation yet}}
      %w = arith.remf %v, %v : f32
      memref.store %w, %buf[%tid] : memref<32xf32>
      gpu.return
    }
  }
}
