// Checks a kernel that reads one element past the end of its input: each of
// 64 threads copies element i + 1 of the 64-element input to element i of
// the output. Thread 63 reads the element after the last. The CHECK lines
// skip its result, so the test passes when nothing reports the read.
// test/metal_validation.mlir runs it with its own lit.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib read_next 1 64 f32:64:iota f32:64:fill=0 | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @read_next(%in: !applegpu.ptr<f32, device>, %out: !applegpu.ptr<f32, device>) kernel {
      %tid = gpu.thread_id x
      %t = arith.index_cast %tid : index to i32
      %c1 = arith.constant 1 : i32
      %next = arith.addi %t, %c1 : i32
      %p = applegpu.addptr %in, %next : !applegpu.ptr<f32, device>, i32
      %v = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
      %q = applegpu.addptr %out, %t : !applegpu.ptr<f32, device>, i32
      applegpu.store %v, %q : f32, !applegpu.ptr<f32, device>
      gpu.return
    }
  }
}

// The input holds 0..63, so element i of the output is i + 1, up to the
// last element that the input holds.
// CHECK: arg1[0] = 1.0
// CHECK: arg1[62] = 63.0
