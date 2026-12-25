// Checks gpu.shuffle's four modes on the GPU, with one threadgroup of two
// SIMD-groups. Thread t loads t, so a lane gets the number of the thread that
// it reads from. A lane whose source is outside its SIMD-group gets its own
// value in MSL, where gpu.shuffle's value is poison. Each buffer prints in
// order, so the counts together check every lane of both SIMD-groups.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib shuffles 1 64 f32:64:iota f32:64:fill=-1 \
// RUN:     f32:64:fill=-1 f32:64:fill=-1 f32:64:fill=-1 | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @shuffles(%in: memref<64xf32>, %xor: memref<64xf32>,
                       %down: memref<64xf32>, %up: memref<64xf32>,
                       %idx: memref<64xf32>) kernel {
      %tid = gpu.thread_id x
      %c3 = arith.constant 3 : i32
      %c7 = arith.constant 7 : i32
      %c24 = arith.constant 24 : i32
      %c32 = arith.constant 32 : i32
      %mine = memref.load %in[%tid] : memref<64xf32>

      // xor 24 flips lane bits 3 and 4. Each lane stores what it gets minus t:
      // +24, +8, -8 and -24 for the four runs of 8 lanes.
      %x, %vx = gpu.shuffle xor %mine, %c24, %c32 : f32
      %dx = arith.subf %x, %mine : f32
      memref.store %dx, %xor[%tid] : memref<64xf32>
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 24.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 8.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = -8.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = -24.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 24.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 8.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = -8.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = -24.0

      // down 3 reads 3 lanes up: a difference of 3, and 0 for the last 3 lanes
      // of each SIMD-group, which keep their own value.
      %d, %vd = gpu.shuffle down %mine, %c3, %c32 : f32
      %dd = arith.subf %d, %mine : f32
      memref.store %dd, %down[%tid] : memref<64xf32>
      // CHECK-COUNT-29: arg2[{{[0-9]+}}] = 3.0
      // CHECK-COUNT-3: arg2[{{[0-9]+}}] = 0.0
      // CHECK-COUNT-29: arg2[{{[0-9]+}}] = 3.0
      // CHECK-COUNT-3: arg2[{{[0-9]+}}] = 0.0

      // up 3 reads 3 lanes down: a difference of -3, and 0 for the first 3
      // lanes of each SIMD-group.
      %u, %vu = gpu.shuffle up %mine, %c3, %c32 : f32
      %du = arith.subf %u, %mine : f32
      memref.store %du, %up[%tid] : memref<64xf32>
      // CHECK-COUNT-3: arg3[{{[0-9]+}}] = 0.0
      // CHECK-COUNT-29: arg3[{{[0-9]+}}] = -3.0
      // CHECK-COUNT-3: arg3[{{[0-9]+}}] = 0.0
      // CHECK-COUNT-29: arg3[{{[0-9]+}}] = -3.0

      // idx 7 stores what it gets: lane 7 of the SIMD-group, thread 7 or 39.
      %i, %vi = gpu.shuffle idx %mine, %c7, %c32 : f32
      memref.store %i, %idx[%tid] : memref<64xf32>
      // CHECK-COUNT-32: arg4[{{[0-9]+}}] = 7.0
      // CHECK-COUNT-32: arg4[{{[0-9]+}}] = 39.0
      gpu.return
    }
  }
}
