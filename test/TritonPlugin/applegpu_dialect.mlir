// Checks that the plugin registers our applegpu dialect in Triton's tools,
// with memref, which Triton's process contains but does not register:
// triton-opt parses, verifies and prints our per-thread IR, and runs our
// verifiers.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file -verify-diagnostics | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @reduce(%in: memref<32xf32>, %out: !applegpu.ptr<f32, device>) kernel {
      %tid = gpu.thread_id x
      %v = memref.load %in[%tid] : memref<32xf32>
      %sum = gpu.subgroup_reduce add %v : (f32) -> f32
      applegpu.store %sum, %out : f32, !applegpu.ptr<f32, device>
      gpu.return
    }
  }
}
// CHECK-LABEL: gpu.func @reduce
// CHECK: %[[V:.*]] = memref.load
// CHECK: %[[S:.*]] = gpu.subgroup_reduce add %[[V]] : (f32) -> f32
// CHECK: applegpu.store %[[S]], %{{.*}} : f32, !applegpu.ptr<f32, device>

// -----

// Our ops' verifiers run too: threadgroup_alloc belongs in a gpu.func kernel,
// not in a Triton function.
tt.func @in_triton_function() {
  // expected-error @+1 {{must be directly in a gpu.func kernel's body}}
  %0 = applegpu.threadgroup_alloc 4 : !applegpu.ptr<f32, threadgroup>
  tt.return
}
