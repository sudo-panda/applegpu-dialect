// Checks applegpu pointers on the GPU: each thread of 2 threadgroups of 32
// loads one element through a pointer, adds 1, and stores it through another.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib add_one 2 32 f32:64:iota f32:64:fill=0 | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @add_one(%in: !applegpu.ptr<f32, device>, %out: !applegpu.ptr<f32, device>) kernel {
      %bid = gpu.block_id x
      %tid = gpu.thread_id x
      %b = arith.index_cast %bid : index to i32
      %t = arith.index_cast %tid : index to i32
      %c32 = arith.constant 32 : i32
      %base = arith.muli %b, %c32 : i32
      %i = arith.addi %base, %t : i32
      %p = applegpu.addptr %in, %i : !applegpu.ptr<f32, device>, i32
      %v = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
      %one = arith.constant 1.0 : f32
      %w = arith.addf %v, %one : f32
      %q = applegpu.addptr %out, %i : !applegpu.ptr<f32, device>, i32
      applegpu.store %w, %q : f32, !applegpu.ptr<f32, device>
      gpu.return
    }
  }
}

// The input holds 0..63, so element j of the output is j + 1, in both
// threadgroups.
// CHECK: arg1[0] = 1.0
// CHECK: arg1[31] = 32.0
// CHECK: arg1[32] = 33.0
// CHECK: arg1[63] = 64.0
