// Checks clustered gpu.subgroup_reduce on the GPU, after
// applegpu-expand-subgroup-reduce turns it into shuffles. One threadgroup has
// two SIMD-groups, and thread t loads t. Each buffer prints in order, the
// first SIMD-group's 32 lanes first, so the counts together check every lane.
// RUN: applegpu-opt %s --applegpu-expand-subgroup-reduce \
// RUN:     | applegpu-translate --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib reduce 1 64 f32:64:iota f32:64:fill=-1 \
// RUN:     f32:64:fill=-1 f32:64:fill=-1 f32:64:fill=-1 | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @reduce(%in: memref<64xf32>, %add: memref<64xf32>,
                     %add_bits_3_4: memref<64xf32>,
                     %add_bit_4: memref<64xf32>,
                     %mul: memref<64xf32>) kernel {
      %tid = gpu.thread_id x
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %one = arith.constant 1.0 : f32
      %two = arith.constant 2.0 : f32
      %four = arith.constant 4.0 : f32
      %x = memref.load %in[%tid] : memref<64xf32>

      // add over clusters of 8 lanes gives 64g + 28, for g = t / 8.
      %sum = gpu.subgroup_reduce add %x cluster(size = 8) : (f32) -> f32
      memref.store %sum, %add[%tid] : memref<64xf32>
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 28.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 92.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 156.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 220.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 284.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 348.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 412.0
      // CHECK-COUNT-8: arg1[{{[0-9]+}}] = 476.0

      // add over 4 lanes 8 apart, minus 4t, gives 48 - 4 (t & 24).
      %sum4 = gpu.subgroup_reduce add %x cluster(size = 4, stride = 8) : (f32) -> f32
      %x4 = arith.mulf %x, %four : f32
      %rest4 = arith.subf %sum4, %x4 : f32
      memref.store %rest4, %add_bits_3_4[%tid] : memref<64xf32>
      // CHECK-COUNT-8: arg2[{{[0-9]+}}] = 48.0
      // CHECK-COUNT-8: arg2[{{[0-9]+}}] = 16.0
      // CHECK-COUNT-8: arg2[{{[0-9]+}}] = -16.0
      // CHECK-COUNT-8: arg2[{{[0-9]+}}] = -48.0
      // CHECK-COUNT-8: arg2[{{[0-9]+}}] = 48.0
      // CHECK-COUNT-8: arg2[{{[0-9]+}}] = 16.0
      // CHECK-COUNT-8: arg2[{{[0-9]+}}] = -16.0
      // CHECK-COUNT-8: arg2[{{[0-9]+}}] = -48.0

      // add over 2 lanes 16 apart, minus 2t, gives 16 - 2 (t & 16).
      %sum2 = gpu.subgroup_reduce add %x cluster(size = 2, stride = 16) : (f32) -> f32
      %x2 = arith.mulf %x, %two : f32
      %rest2 = arith.subf %sum2, %x2 : f32
      memref.store %rest2, %add_bit_4[%tid] : memref<64xf32>
      // CHECK-COUNT-16: arg3[{{[0-9]+}}] = 16.0
      // CHECK-COUNT-16: arg3[{{[0-9]+}}] = -16.0
      // CHECK-COUNT-16: arg3[{{[0-9]+}}] = 16.0
      // CHECK-COUNT-16: arg3[{{[0-9]+}}] = -16.0

      // mul over clusters of 8 lanes, of lanes 1 and 5 of each, the others
      // giving 1: (8g + 1) (8g + 5), for g = t / 8.
      %low2 = arith.andi %tid, %c3 : index
      %is_factor = arith.cmpi eq, %low2, %c1 : index
      %factor = arith.select %is_factor, %x, %one : f32
      %product = gpu.subgroup_reduce mul %factor cluster(size = 8) : (f32) -> f32
      memref.store %product, %mul[%tid] : memref<64xf32>
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 5.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 117.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 357.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 725.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 1221.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 1845.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 2597.0
      // CHECK-COUNT-8: arg4[{{[0-9]+}}] = 3477.0
      gpu.return
    }

    // Only compiled, not run: clusters of f16 and of i32 values.
    gpu.func @compiled_only(%h: memref<64xf16>, %i: memref<64xi32>) kernel {
      %tid = gpu.thread_id x
      %hx = memref.load %h[%tid] : memref<64xf16>
      %hsum = gpu.subgroup_reduce add %hx cluster(size = 4, stride = 2) : (f16) -> f16
      memref.store %hsum, %h[%tid] : memref<64xf16>
      %ix = memref.load %i[%tid] : memref<64xi32>
      %isum = gpu.subgroup_reduce add %ix cluster(size = 8) : (i32) -> i32
      memref.store %isum, %i[%tid] : memref<64xi32>
      gpu.return
    }
  }
}
