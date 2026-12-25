// Checks masked accesses as scf.if on the GPU, as convert-triton-to-applegpu
// lowers them: 64 threads, of which the first n = 40 are in bounds. Each
// thread loads its element, or 100 when out of bounds, and stores it to
// arg1; only in-bounds threads also store it to arg2.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib masked 1 64 f32:64:iota f32:64:fill=0 f32:64:fill=-1 i32:40 | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @masked(%in: !applegpu.ptr<f32, device>, %all: !applegpu.ptr<f32, device>,
                     %masked: !applegpu.ptr<f32, device>, %n: i32) kernel {
      %tid = gpu.thread_id x
      %t = arith.index_cast %tid : index to i32
      %mask = arith.cmpi slt, %t, %n : i32
      %p = applegpu.addptr %in, %t : !applegpu.ptr<f32, device>, i32
      %other = arith.constant 100.0 : f32
      %v = scf.if %mask -> (f32) {
        %l = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
        scf.yield %l : f32
      } else {
        scf.yield %other : f32
      }
      %q = applegpu.addptr %all, %t : !applegpu.ptr<f32, device>, i32
      applegpu.store %v, %q : f32, !applegpu.ptr<f32, device>
      %r = applegpu.addptr %masked, %t : !applegpu.ptr<f32, device>, i32
      scf.if %mask {
        applegpu.store %v, %r : f32, !applegpu.ptr<f32, device>
      }
      gpu.return
    }
  }
}

// CHECK: arg1[0] = 0.0
// CHECK: arg1[39] = 39.0
// CHECK: arg1[40] = 100.0
// CHECK: arg1[63] = 100.0
// CHECK: arg2[0] = 0.0
// CHECK: arg2[39] = 39.0
// CHECK: arg2[40] = -1.0
// CHECK: arg2[63] = -1.0
