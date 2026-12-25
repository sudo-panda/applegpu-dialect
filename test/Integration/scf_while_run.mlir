// Checks scf.while on the GPU, with 32 threads, each of which runs its own
// number of iterations.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib loops 1 32 'f32:9:iota*4' f32:32:iota f32:32:fill=-1 f32:32:fill=-1 i32:8 | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @loops(%starts: !applegpu.ptr<f32, device>, %targets: !applegpu.ptr<f32, device>,
                    %found: !applegpu.ptr<f32, device>, %bits: !applegpu.ptr<f32, device>,
                    %n: i32) kernel {
      %tid = gpu.thread_id x
      %t = arith.index_cast %tid : index to i32
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %zero = arith.constant 0.0 : f32
      %one = arith.constant 1.0 : f32

      // A binary search with the test before the first iteration, as in vLLM's
      // find_seq_idx. Of the n = 8 sequence starts 0, 4, ..., 28 (arg0), it
      // finds the last one that is at most t (read from arg1), and stores it to
      // arg2: 4 * (t / 4).
      %pt = applegpu.addptr %targets, %t : !applegpu.ptr<f32, device>, i32
      %target = applegpu.load %pt : !applegpu.ptr<f32, device> -> f32
      %r:2 = scf.while (%left = %c0, %right = %n) : (i32, i32) -> (i32, i32) {
        %more = arith.cmpi slt, %left, %right : i32
        scf.condition(%more) %left, %right : i32, i32
      } do {
      ^bb0(%l: i32, %h: i32):
        %sum = arith.addi %l, %h : i32
        %mid = arith.shrui %sum, %c1 : i32
        %p = applegpu.addptr %starts, %mid : !applegpu.ptr<f32, device>, i32
        %v = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
        %below = arith.cmpf ole, %v, %target : f32
        %nl, %nh = scf.if %below -> (i32, i32) {
          %up = arith.addi %mid, %c1 : i32
          scf.yield %up, %h : i32, i32
        } else {
          scf.yield %l, %mid : i32, i32
        }
        scf.yield %nl, %nh : i32, i32
      }
      %index = arith.subi %r#0, %c1 : i32
      %ps = applegpu.addptr %starts, %index : !applegpu.ptr<f32, device>, i32
      %start = applegpu.load %ps : !applegpu.ptr<f32, device> -> f32
      %pf = applegpu.addptr %found, %t : !applegpu.ptr<f32, device>, i32
      applegpu.store %start, %pf : f32, !applegpu.ptr<f32, device>
      // CHECK: arg2[0] = 0.0
      // CHECK: arg2[3] = 0.0
      // CHECK: arg2[4] = 4.0
      // CHECK: arg2[13] = 12.0
      // CHECK: arg2[28] = 28.0
      // CHECK: arg2[31] = 28.0

      // A do-while that halves t until it is zero, and counts the halvings into
      // arg3: the bit length of t, and 1 for t = 0, since the body runs once
      // before the first test.
      %b:2 = scf.while (%m = %t, %k = %zero) : (i32, f32) -> (i32, f32) {
        %half = arith.shrui %m, %c1 : i32
        %next = arith.addf %k, %one : f32
        %more = arith.cmpi ne, %half, %c0 : i32
        scf.condition(%more) %half, %next : i32, f32
      } do {
      ^bb0(%hm: i32, %hk: f32):
        scf.yield %hm, %hk : i32, f32
      }
      %pb = applegpu.addptr %bits, %t : !applegpu.ptr<f32, device>, i32
      applegpu.store %b#1, %pb : f32, !applegpu.ptr<f32, device>
      // CHECK: arg3[0] = 1.0
      // CHECK: arg3[1] = 1.0
      // CHECK: arg3[2] = 2.0
      // CHECK: arg3[3] = 2.0
      // CHECK: arg3[4] = 3.0
      // CHECK: arg3[8] = 4.0
      // CHECK: arg3[15] = 4.0
      // CHECK: arg3[16] = 5.0
      // CHECK: arg3[31] = 5.0
      gpu.return
    }
  }
}
