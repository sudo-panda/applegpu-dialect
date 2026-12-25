// Checks scf.for on the GPU, with 8 threads: a loop that carries a sum, and
// loops whose bounds are compared as signed and as unsigned.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib loops 1 8 f32:32:iota f32:8:fill=-1 f32:8:fill=-1 f32:8:fill=-1 | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @loops(%in: !applegpu.ptr<f32, device>, %sums: !applegpu.ptr<f32, device>,
                    %signed: !applegpu.ptr<f32, device>,
                    %unsigned: !applegpu.ptr<f32, device>) kernel {
      %tid = gpu.thread_id x
      %t = arith.index_cast %tid : index to i32
      %c1 = arith.constant 1 : i32
      %c2 = arith.constant 2 : i32
      %c4 = arith.constant 4 : i32
      %zero = arith.constant 0.0 : f32
      %one = arith.constant 1.0 : f32

      // Thread t sums in[4t] .. in[4t + 3] into arg1: 6 for t = 0, and 16 more
      // for each next thread.
      %begin = arith.muli %t, %c4 : i32
      %end = arith.addi %begin, %c4 : i32
      %sum = scf.for %i = %begin to %end step %c1
          iter_args(%acc = %zero) -> (f32) : i32 {
        %p = applegpu.addptr %in, %i : !applegpu.ptr<f32, device>, i32
        %l = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
        %next = arith.addf %acc, %l : f32
        scf.yield %next : f32
      }
      %q = applegpu.addptr %sums, %t : !applegpu.ptr<f32, device>, i32
      applegpu.store %sum, %q : f32, !applegpu.ptr<f32, device>
      // CHECK: arg1[0] = 6.0
      // CHECK: arg1[1] = 22.0
      // CHECK: arg1[7] = 118.0

      // Counts the iterations from t - 2 to t into arg2, with signed bounds: 2
      // for every thread.
      %lo = arith.subi %t, %c2 : i32
      %n = scf.for %i = %lo to %t step %c1 iter_args(%k = %zero) -> (f32) : i32 {
        %next = arith.addf %k, %one : f32
        scf.yield %next : f32
      }
      %r = applegpu.addptr %signed, %t : !applegpu.ptr<f32, device>, i32
      applegpu.store %n, %r : f32, !applegpu.ptr<f32, device>
      // CHECK: arg2[0] = 2.0
      // CHECK: arg2[1] = 2.0
      // CHECK: arg2[7] = 2.0

      // The same into arg3, with unsigned bounds: none for t < 2, where t - 2
      // wraps to a large number.
      %m = scf.for unsigned %i = %lo to %t step %c1
          iter_args(%k = %zero) -> (f32) : i32 {
        %next = arith.addf %k, %one : f32
        scf.yield %next : f32
      }
      %s = applegpu.addptr %unsigned, %t : !applegpu.ptr<f32, device>, i32
      applegpu.store %m, %s : f32, !applegpu.ptr<f32, device>
      // CHECK: arg3[0] = 0.0
      // CHECK: arg3[1] = 0.0
      // CHECK: arg3[2] = 2.0
      // CHECK: arg3[7] = 2.0
      gpu.return
    }
  }
}
