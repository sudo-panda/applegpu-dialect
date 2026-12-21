// apple-emit-msl translates the module's gpu kernels with our MSL emitter and
// stores the MSL on the module as the string attribute applegpu.msl. What the
// emitter does not support fails the pass, with the emitter's error.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   --apple-emit-msl -split-input-file -verify-diagnostics | FileCheck %s

// CHECK: module attributes {applegpu.msl = "#include <metal_stdlib>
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
