// Threadgroup memory and gpu.barrier on the GPU, with one threadgroup of 1024
// threads: 32 SIMD-groups. The kernel allocates bytes of threadgroup memory
// and views them, 32 bytes in, as floats through applegpu.ptr_cast. Thread t
// stores in[t] = t in float slot t, waits at the barrier, then reads slot
// t ^ 512, written by a thread 16 SIMD-groups away, and stores what it read
// minus its own value: 512 for the first half of the threads, -512 for the
// second. Without the barrier, hundreds of the reads came too early on an M4
// (with 64 threads, two SIMD-groups, none did).
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib exchange 1 1024 f32:1024:iota f32:1024:fill=0 | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @exchange(%in: !applegpu.ptr<f32, device>,
                       %out: !applegpu.ptr<f32, device>) kernel {
      %tid = gpu.thread_id x
      %t = arith.index_cast %tid : index to i32
      %c32 = arith.constant 32 : i32
      %c512 = arith.constant 512 : i32
      %bytes = applegpu.threadgroup_alloc 4128 : !applegpu.ptr<i8, threadgroup>
      %b = applegpu.addptr %bytes, %c32 : !applegpu.ptr<i8, threadgroup>, i32
      %slots = applegpu.ptr_cast %b
          : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f32, threadgroup>
      %p = applegpu.addptr %in, %t : !applegpu.ptr<f32, device>, i32
      %mine = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
      %slot = applegpu.addptr %slots, %t : !applegpu.ptr<f32, threadgroup>, i32
      applegpu.store %mine, %slot : f32, !applegpu.ptr<f32, threadgroup>
      gpu.barrier memfence [#gpu.address_space<workgroup>]
      %u = arith.xori %t, %c512 : i32
      %other = applegpu.addptr %slots, %u : !applegpu.ptr<f32, threadgroup>, i32
      %theirs = applegpu.load %other : !applegpu.ptr<f32, threadgroup> -> f32
      %d = arith.subf %theirs, %mine : f32
      %r = applegpu.addptr %out, %t : !applegpu.ptr<f32, device>, i32
      applegpu.store %d, %r : f32, !applegpu.ptr<f32, device>
      gpu.return
    }
  }
}

// arg1 is printed in order, so the two counts together check every element.
// CHECK-COUNT-512: arg1[{{[0-9]+}}] = 512.0
// CHECK-COUNT-512: arg1[{{[0-9]+}}] = -512.0
