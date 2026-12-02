// The plugin registers our applegpu dialect (with memref, which Triton's
// process contains but does not register) in Triton's tools: triton-opt
// parses, verifies and prints our per-thread IR, and runs our verifiers.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: gpu.func @reduce
// CHECK: %[[V:.*]] = memref.load
// CHECK: applegpu.simdgroup_sum %[[V]] : f32
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @reduce(%in: memref<32xf32>, %out: memref<32xf32>) kernel {
      %tid = gpu.thread_id x
      %v = memref.load %in[%tid] : memref<32xf32>
      %sum = applegpu.simdgroup_sum %v : f32
      memref.store %sum, %out[%tid] : memref<32xf32>
      gpu.return
    }
  }
}

// -----

// Our op's verifier runs too: simdgroup_sum belongs in a gpu.func, not in a
// Triton function.
tt.func @in_triton_function(%x: f32) {
  // expected-error @+1 {{must be inside a gpu.func kernel}}
  %0 = applegpu.simdgroup_sum %x : f32
  tt.return
}
