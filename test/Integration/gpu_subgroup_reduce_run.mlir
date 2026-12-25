// Checks gpu.subgroup_reduce's float kinds on the GPU, with one threadgroup
// of two SIMD-groups: each lane gets the reduction of its own SIMD-group.
// Thread t loads t. Each buffer prints in order, the first SIMD-group's 32
// lanes first. The integer kinds are checked only as printed MSL, in
// test/Target/MSL/gpu_subgroup_reduce.mlir.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: xcrun -sdk macosx metal -c %t.metal -o %t.air
// RUN: xcrun -sdk macosx metallib %t.air -o %t.metallib
// RUN: %run_grid %t.metallib reduce 1 64 f32:64:iota f32:64:fill=nan \
// RUN:     f32:64:fill=-1 f32:64:fill=-1 f32:64:fill=-1 f32:64:fill=-1 \
// RUN:     f32:64:fill=-1 f32:64:fill=-1 f32:64:fill=-1 f32:64:fill=-1 \
// RUN:     | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @reduce(%in: memref<64xf32>, %nan: memref<64xf32>,
                     %add: memref<64xf32>, %mul: memref<64xf32>,
                     %min: memref<64xf32>, %max: memref<64xf32>,
                     %min_some_nan: memref<64xf32>,
                     %max_some_nan: memref<64xf32>,
                     %min_all_nan: memref<64xf32>,
                     %max_all_nan: memref<64xf32>) kernel {
      %tid = gpu.thread_id x
      %c1 = arith.constant 1 : index
      %c5 = arith.constant 5 : index
      %c7 = arith.constant 7 : index
      %c15 = arith.constant 15 : index
      %one = arith.constant 1.0 : f32
      %x = memref.load %in[%tid] : memref<64xf32>
      %n = memref.load %nan[%tid] : memref<64xf32>

      // add gives 0 + ... + 31 = 496 and 32 + ... + 63 = 1520.
      %sum = gpu.subgroup_reduce add %x : (f32) -> f32
      memref.store %sum, %add[%tid] : memref<64xf32>
      // CHECK-COUNT-32: arg2[{{[0-9]+}}] = 496.0
      // CHECK-COUNT-32: arg2[{{[0-9]+}}] = 1520.0

      // mul multiplies the values of lanes 1, 9, 17 and 25, the others giving
      // 1: 1 * 9 * 17 * 25 = 3825 and 33 * 41 * 49 * 57 = 3778929.
      %low3 = arith.andi %tid, %c7 : index
      %is_factor = arith.cmpi eq, %low3, %c1 : index
      %factor = arith.select %is_factor, %x, %one : f32
      %product = gpu.subgroup_reduce mul %factor : (f32) -> f32
      memref.store %product, %mul[%tid] : memref<64xf32>
      // CHECK-COUNT-32: arg3[{{[0-9]+}}] = 3825.0
      // CHECK-COUNT-32: arg3[{{[0-9]+}}] = 3778929.0

      // minnumf and maxnumf give the first and the last lane's value.
      %lo = gpu.subgroup_reduce minnumf %x : (f32) -> f32
      memref.store %lo, %min[%tid] : memref<64xf32>
      // CHECK-COUNT-32: arg4[{{[0-9]+}}] = 0.0
      // CHECK-COUNT-32: arg4[{{[0-9]+}}] = 32.0
      %hi = gpu.subgroup_reduce maxnumf %x : (f32) -> f32
      memref.store %hi, %max[%tid] : memref<64xf32>
      // CHECK-COUNT-32: arg5[{{[0-9]+}}] = 31.0
      // CHECK-COUNT-32: arg5[{{[0-9]+}}] = 63.0

      // NaN in every lane but 5 and 21: minnumf and maxnumf skip NaN lanes, so
      // they give the values of these two lanes.
      %low4 = arith.andi %tid, %c15 : index
      %is_number = arith.cmpi eq, %low4, %c5 : index
      %some_nan = arith.select %is_number, %x, %n : f32
      %lo_some = gpu.subgroup_reduce minnumf %some_nan : (f32) -> f32
      memref.store %lo_some, %min_some_nan[%tid] : memref<64xf32>
      // CHECK-COUNT-32: arg6[{{[0-9]+}}] = 5.0
      // CHECK-COUNT-32: arg6[{{[0-9]+}}] = 37.0
      %hi_some = gpu.subgroup_reduce maxnumf %some_nan : (f32) -> f32
      memref.store %hi_some, %max_some_nan[%tid] : memref<64xf32>
      // CHECK-COUNT-32: arg7[{{[0-9]+}}] = 21.0
      // CHECK-COUNT-32: arg7[{{[0-9]+}}] = 53.0

      // NaN in every lane gives NaN.
      %lo_all = gpu.subgroup_reduce minnumf %n : (f32) -> f32
      memref.store %lo_all, %min_all_nan[%tid] : memref<64xf32>
      // CHECK-COUNT-64: arg8[{{[0-9]+}}] = {{-?}}nan
      %hi_all = gpu.subgroup_reduce maxnumf %n : (f32) -> f32
      memref.store %hi_all, %max_all_nan[%tid] : memref<64xf32>
      // CHECK-COUNT-64: arg9[{{[0-9]+}}] = {{-?}}nan
      gpu.return
    }
  }
}
