// RUN: applegpu-opt %s | applegpu-opt | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // CHECK-LABEL: gpu.func @reduce
    gpu.func @reduce(%in: memref<32xf32>, %out: memref<32xf32>) kernel {
      %tid = gpu.thread_id x
      %v = memref.load %in[%tid] : memref<32xf32>
      // CHECK: applegpu.simdgroup_sum %{{.*}} : f32
      %sum = applegpu.simdgroup_sum %v : f32
      memref.store %sum, %out[%tid] : memref<32xf32>
      gpu.return
    }

    // Pointers to each pointee in both address spaces.
    // CHECK-LABEL: gpu.func @pointers
    // CHECK-SAME: !applegpu.ptr<f32, device>
    // CHECK-SAME: !applegpu.ptr<f16, threadgroup>
    // CHECK-SAME: !applegpu.ptr<bf16, device>
    // CHECK-SAME: !applegpu.ptr<i8, device>
    // CHECK-SAME: !applegpu.ptr<i16, threadgroup>
    // CHECK-SAME: !applegpu.ptr<i32, device>
    // CHECK-SAME: !applegpu.ptr<i64, threadgroup>
    gpu.func @pointers(%f32: !applegpu.ptr<f32, device>,
                       %f16: !applegpu.ptr<f16, threadgroup>,
                       %bf16: !applegpu.ptr<bf16, device>,
                       %i8: !applegpu.ptr<i8, device>,
                       %i16: !applegpu.ptr<i16, threadgroup>,
                       %i32: !applegpu.ptr<i32, device>,
                       %i64: !applegpu.ptr<i64, threadgroup>) kernel {
      gpu.return
    }

    // CHECK-LABEL: gpu.func @addptr
    // CHECK: applegpu.addptr %{{.*}}, %{{.*}} : !applegpu.ptr<f32, device>, i32
    // CHECK: applegpu.addptr %{{.*}}, %{{.*}} : !applegpu.ptr<f32, device>, i64
    gpu.func @addptr(%p: !applegpu.ptr<f32, device>, %i: i32, %j: i64) kernel {
      %q = applegpu.addptr %p, %i : !applegpu.ptr<f32, device>, i32
      %r = applegpu.addptr %q, %j : !applegpu.ptr<f32, device>, i64
      gpu.return
    }

    // CHECK-LABEL: gpu.func @load_store
    // CHECK: %[[V:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> f32
    // CHECK: applegpu.store %[[V]], %{{.*}} : f32, !applegpu.ptr<f32, device>
    // CHECK: %[[B:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<i8, threadgroup> -> i8
    // CHECK: applegpu.store %[[B]], %{{.*}} : i8, !applegpu.ptr<i8, threadgroup>
    gpu.func @load_store(%p: !applegpu.ptr<f32, device>, %q: !applegpu.ptr<i8, threadgroup>) kernel {
      %v = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
      applegpu.store %v, %p : f32, !applegpu.ptr<f32, device>
      %b = applegpu.load %q : !applegpu.ptr<i8, threadgroup> -> i8
      applegpu.store %b, %q : i8, !applegpu.ptr<i8, threadgroup>
      gpu.return
    }

    // Vectors of 2 and 4 adjacent elements.
    // CHECK-LABEL: gpu.func @vector_load_store
    // CHECK: %[[V4:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> vector<4xf32>
    // CHECK: applegpu.store %[[V4]], %{{.*}} : vector<4xf32>, !applegpu.ptr<f32, device>
    // CHECK: %[[V2:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f16, threadgroup> -> vector<2xf16>
    // CHECK: applegpu.store %[[V2]], %{{.*}} : vector<2xf16>, !applegpu.ptr<f16, threadgroup>
    gpu.func @vector_load_store(%p: !applegpu.ptr<f32, device>, %q: !applegpu.ptr<f16, threadgroup>) kernel {
      %v = applegpu.load %p : !applegpu.ptr<f32, device> -> vector<4xf32>
      applegpu.store %v, %p : vector<4xf32>, !applegpu.ptr<f32, device>
      %h = applegpu.load %q : !applegpu.ptr<f16, threadgroup> -> vector<2xf16>
      applegpu.store %h, %q : vector<2xf16>, !applegpu.ptr<f16, threadgroup>
      gpu.return
    }

    // A pointer read from a table of 64-bit addresses, and back.
    // CHECK-LABEL: gpu.func @pointer_table
    // CHECK: %[[A:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<i64, device> -> i64
    // CHECK: %[[P:.*]] = applegpu.int_to_ptr %[[A]] : i64 -> !applegpu.ptr<f16, device>
    // CHECK: applegpu.ptr_to_int %[[P]] : !applegpu.ptr<f16, device> -> i64
    gpu.func @pointer_table(%table: !applegpu.ptr<i64, device>) kernel {
      %a = applegpu.load %table : !applegpu.ptr<i64, device> -> i64
      %p = applegpu.int_to_ptr %a : i64 -> !applegpu.ptr<f16, device>
      %b = applegpu.ptr_to_int %p : !applegpu.ptr<f16, device> -> i64
      gpu.return
    }
  }
}
