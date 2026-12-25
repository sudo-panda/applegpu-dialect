// Checks vector loads and stores on the GPU: each of 16 threads loads 4
// adjacent floats as a float4 and stores them in reverse order.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib reverse4 1 16 f32:64:iota f32:64:fill=0 | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @reverse4(%in: !applegpu.ptr<f32, device>, %out: !applegpu.ptr<f32, device>) kernel {
      %tid = gpu.thread_id x
      %t = arith.index_cast %tid : index to i32
      %c4 = arith.constant 4 : i32
      %i = arith.muli %t, %c4 : i32
      %p = applegpu.addptr %in, %i : !applegpu.ptr<f32, device>, i32
      %v = applegpu.load %p : !applegpu.ptr<f32, device> -> vector<4xf32>
      %e0 = vector.extract %v[0] : f32 from vector<4xf32>
      %e1 = vector.extract %v[1] : f32 from vector<4xf32>
      %e2 = vector.extract %v[2] : f32 from vector<4xf32>
      %e3 = vector.extract %v[3] : f32 from vector<4xf32>
      %w = vector.from_elements %e3, %e2, %e1, %e0 : vector<4xf32>
      %q = applegpu.addptr %out, %i : !applegpu.ptr<f32, device>, i32
      applegpu.store %w, %q : vector<4xf32>, !applegpu.ptr<f32, device>
      gpu.return
    }
  }
}

// The input holds 0..63, so each group of 4 comes out reversed.
// CHECK: arg1[0] = 3.0
// CHECK: arg1[1] = 2.0
// CHECK: arg1[2] = 1.0
// CHECK: arg1[3] = 0.0
// CHECK: arg1[4] = 7.0
// CHECK: arg1[60] = 63.0
// CHECK: arg1[63] = 60.0
