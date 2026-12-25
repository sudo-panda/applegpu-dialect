// Checks the simdgroup_matrix ops on the GPU, on f32 matrices with one
// SIMD-group. Each row of out1 and out2 holds one value, so that swapping the
// product's operands, or leaving out a stride or a transpose, fails a check.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib matrices 1 32 f32:128:iota f32:128:fill=1 \
// RUN:     f32:64:iota f32:64:fill=1000 f32:64:fill=0 f32:32:fill=-1 \
// RUN:     f32:64:fill=-1 | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @matrices(%a: !applegpu.ptr<f32, device>,
                       %ones: !applegpu.ptr<f32, device>,
                       %b: !applegpu.ptr<f32, device>,
                       %out1: !applegpu.ptr<f32, device>,
                       %out2: !applegpu.ptr<f32, device>,
                       %out3: !applegpu.ptr<f32, device>,
                       %out4: !applegpu.ptr<f32, device>) kernel {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %c2 = arith.constant 2 : i32
      %c8 = arith.constant 8 : i32
      %c64 = arith.constant 64 : i32
      %s8 = arith.constant 8 : i64
      %s16 = arith.constant 16 : i64

      // out1 += a * ones over K = 16: two 8x8 tiles, accumulated in an scf.for.
      // a is 8x16, a[m][k] = 16m + k, loaded with stride 16, so row m of out1
      // is 1000 + 256m + 120.
      %init = applegpu.simdgroup_load %out1, %s8
          : !applegpu.ptr<f32, device> -> !applegpu.simdgroup_matrix<8x8xf32>
      %sum = scf.for %k = %c0 to %c2 step %c1 iter_args(%acc = %init)
          -> (!applegpu.simdgroup_matrix<8x8xf32>) : i32 {
        %ak = arith.muli %k, %c8 : i32
        %pa = applegpu.addptr %a, %ak : !applegpu.ptr<f32, device>, i32
        %ta = applegpu.simdgroup_load %pa, %s16
            : !applegpu.ptr<f32, device> -> !applegpu.simdgroup_matrix<8x8xf32>
        %bk = arith.muli %k, %c64 : i32
        %pb = applegpu.addptr %ones, %bk : !applegpu.ptr<f32, device>, i32
        %tb = applegpu.simdgroup_load %pb, %s8
            : !applegpu.ptr<f32, device> -> !applegpu.simdgroup_matrix<8x8xf32>
        %d = applegpu.simdgroup_multiply_accumulate %ta, %tb, %acc
            : !applegpu.simdgroup_matrix<8x8xf32>,
              !applegpu.simdgroup_matrix<8x8xf32>
              -> !applegpu.simdgroup_matrix<8x8xf32>
        scf.yield %d : !applegpu.simdgroup_matrix<8x8xf32>
      }
      applegpu.simdgroup_store %sum, %out1, %s8
          : !applegpu.simdgroup_matrix<8x8xf32>, !applegpu.ptr<f32, device>
      // CHECK-COUNT-8: arg3[{{[0-9]+}}] = 1120.0
      // CHECK-COUNT-8: arg3[{{[0-9]+}}] = 1376.0
      // CHECK-COUNT-8: arg3[{{[0-9]+}}] = 1632.0
      // CHECK-COUNT-8: arg3[{{[0-9]+}}] = 1888.0
      // CHECK-COUNT-8: arg3[{{[0-9]+}}] = 2144.0
      // CHECK-COUNT-8: arg3[{{[0-9]+}}] = 2400.0
      // CHECK-COUNT-8: arg3[{{[0-9]+}}] = 2656.0
      // CHECK-COUNT-8: arg3[{{[0-9]+}}] = 2912.0

      // out2 = transpose(ones * transpose(b)): b is loaded transposed, and the
      // product is stored transposed. With b[k][n] = 8k + n, row n of out2 is
      // 64n + 28.
      %o = applegpu.simdgroup_load %ones, %s8
          : !applegpu.ptr<f32, device> -> !applegpu.simdgroup_matrix<8x8xf32>
      %bt = applegpu.simdgroup_load %b, %s8 transpose
          : !applegpu.ptr<f32, device> -> !applegpu.simdgroup_matrix<8x8xf32>
      %zero = applegpu.simdgroup_load %out2, %s8
          : !applegpu.ptr<f32, device> -> !applegpu.simdgroup_matrix<8x8xf32>
      %p = applegpu.simdgroup_multiply_accumulate %o, %bt, %zero
          : !applegpu.simdgroup_matrix<8x8xf32>,
            !applegpu.simdgroup_matrix<8x8xf32>
            -> !applegpu.simdgroup_matrix<8x8xf32>
      applegpu.simdgroup_store %p, %out2, %s8 transpose
          : !applegpu.simdgroup_matrix<8x8xf32>, !applegpu.ptr<f32, device>
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 28.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 92.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 156.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 220.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 284.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 348.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 412.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 476.0

      // thread_elements of b: each lane stores its second element minus its
      // first in out3, 1.0, since the two are adjacent in a row. Then
      // from_thread_elements rebuilds b, which out4 holds as 0, 1, 2, ...
      %m = applegpu.simdgroup_load %b, %s8
          : !applegpu.ptr<f32, device> -> !applegpu.simdgroup_matrix<8x8xf32>
      %e = applegpu.thread_elements %m
          : !applegpu.simdgroup_matrix<8x8xf32> -> vector<2xf32>
      %e0 = vector.extract %e[0] : f32 from vector<2xf32>
      %e1 = vector.extract %e[1] : f32 from vector<2xf32>
      %step = arith.subf %e1, %e0 : f32
      %tid = gpu.thread_id x
      %lane = arith.index_cast %tid : index to i32
      %p3 = applegpu.addptr %out3, %lane : !applegpu.ptr<f32, device>, i32
      applegpu.store %step, %p3 : f32, !applegpu.ptr<f32, device>
      // CHECK-COUNT-32: arg5[{{[0-9]+}}] = 1.0
      %r = applegpu.from_thread_elements %e
          : vector<2xf32> -> !applegpu.simdgroup_matrix<8x8xf32>
      applegpu.simdgroup_store %r, %out4, %s8
          : !applegpu.simdgroup_matrix<8x8xf32>, !applegpu.ptr<f32, device>
      // CHECK-COUNT-64: arg6{{\[}}[[I:[0-9]+]]{{\]}} = [[I]].0
      gpu.return
    }
  }
}
