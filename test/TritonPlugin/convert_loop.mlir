// convert-triton-to-applegpu: scf.for whose iter_args include tensors. In
// place of each tensor the loop carries one iter_arg per element the thread
// holds, in the order of its registers, and its scf.yield yields them; a
// pointer carried becomes a device pointer. Only the per-thread IR is checked.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

// The kernel of test/Integration/Triton/accumulate.py as triton_to_ttgir.py
// gives it with BLOCK = 512, 4 warps and n divisible by 16: a row of x added
// up 512 elements at a time, in an accumulator tile and a tile of pointers
// carried by the loop. Each thread holds 4 adjacent elements, so the loop
// carries 4 floats and 4 pointers, and each load in it is a vector<4xf32>
// through the first pointer.
// CHECK-LABEL: gpu.func @accumulate_kernel
// CHECK-SAME: (%[[X:.*]]: !applegpu.ptr<f32, device>, %[[OUT:.*]]: !applegpu.ptr<f32, device>, %[[N:.*]]: i32)
// CHECK: %[[C512:.*]] = arith.constant 512 : i32
// CHECK-NEXT: %[[STEP:.*]] = arith.constant 512 : i32
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[ROW:.*]] = applegpu.addptr %[[X]], %{{.*}} : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT: %[[P0:.*]] = applegpu.addptr %[[ROW]], %{{.*}} : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT: %[[P1:.*]] = applegpu.addptr %[[ROW]], %{{.*}} : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT: %[[P2:.*]] = applegpu.addptr %[[ROW]], %{{.*}} : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT: %[[P3:.*]] = applegpu.addptr %[[ROW]], %{{.*}} : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT: %[[SUM:.*]]:8 = scf.for %{{.*}} = %[[C0]] to %[[N]] step %[[STEP]]
// CHECK-SAME: iter_args(%[[A0:[^ ]+]] = %[[ZERO]], %[[A1:[^ ]+]] = %[[ZERO]], %[[A2:[^ ]+]] = %[[ZERO]], %[[A3:[^ ]+]] = %[[ZERO]],
// CHECK-SAME: %[[Q0:[^ ]+]] = %[[P0]], %[[Q1:[^ ]+]] = %[[P1]], %[[Q2:[^ ]+]] = %[[P2]], %[[Q3:[^ ]+]] = %[[P3]])
// CHECK-SAME: -> (f32, f32, f32, f32, !applegpu.ptr<f32, device>, !applegpu.ptr<f32, device>, !applegpu.ptr<f32, device>, !applegpu.ptr<f32, device>) : i32 {
// CHECK-NEXT:   %[[V:.*]] = applegpu.load %[[Q0]] : !applegpu.ptr<f32, device> -> vector<4xf32>
// CHECK-NEXT:   %[[V0:.*]] = vector.extract %[[V]][0] : f32 from vector<4xf32>
// CHECK-NEXT:   %[[V1:.*]] = vector.extract %[[V]][1] : f32 from vector<4xf32>
// CHECK-NEXT:   %[[V2:.*]] = vector.extract %[[V]][2] : f32 from vector<4xf32>
// CHECK-NEXT:   %[[V3:.*]] = vector.extract %[[V]][3] : f32 from vector<4xf32>
// CHECK-NEXT:   %[[S0:.*]] = arith.addf %[[A0]], %[[V0]] : f32
// CHECK-NEXT:   %[[S1:.*]] = arith.addf %[[A1]], %[[V1]] : f32
// CHECK-NEXT:   %[[S2:.*]] = arith.addf %[[A2]], %[[V2]] : f32
// CHECK-NEXT:   %[[S3:.*]] = arith.addf %[[A3]], %[[V3]] : f32
// CHECK-NEXT:   %[[N0:.*]] = applegpu.addptr %[[Q0]], %[[C512]] : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT:   %[[N1:.*]] = applegpu.addptr %[[Q1]], %[[C512]] : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT:   %[[N2:.*]] = applegpu.addptr %[[Q2]], %[[C512]] : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT:   %[[N3:.*]] = applegpu.addptr %[[Q3]], %[[C512]] : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT:   scf.yield %[[S0]], %[[S1]], %[[S2]], %[[S3]], %[[N0]], %[[N1]], %[[N2]], %[[N3]] : f32, f32, f32, f32, !applegpu.ptr<f32, device>, !applegpu.ptr<f32, device>, !applegpu.ptr<f32, device>, !applegpu.ptr<f32, device>
// CHECK-NEXT: }
// CHECK: %[[W:.*]] = vector.from_elements %[[SUM]]#0, %[[SUM]]#1, %[[SUM]]#2, %[[SUM]]#3 : vector<4xf32>
// CHECK-NEXT: applegpu.store %[[W]], %{{.*}} : vector<4xf32>, !applegpu.ptr<f32, device>
// CHECK-NEXT: gpu.return
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "apple:m1", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @accumulate_kernel(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32 {tt.divisibility = 16 : i32}) {
    %c512 = arith.constant dense<512> : tensor<512xi32, #blocked>
    %c512_i32 = arith.constant 512 : i32
    %c0_i32 = arith.constant 0 : i32
    %zeros = arith.constant dense<0.000000e+00> : tensor<512xf32, #blocked>
    %pid = tt.get_program_id x : i32
    %offsets = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %row = arith.muli %pid, %n : i32
    %xrow = tt.addptr %x, %row : !tt.ptr<f32>, i32
    %xs = tt.splat %xrow : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %xp = tt.addptr %xs, %offsets : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %sum:2 = scf.for %k = %c0_i32 to %n step %c512_i32 iter_args(%acc = %zeros, %ptrs = %xp) -> (tensor<512xf32, #blocked>, tensor<512x!tt.ptr<f32>, #blocked>) : i32 {
      %v = tt.load %ptrs : tensor<512x!tt.ptr<f32>, #blocked>
      %next_acc = arith.addf %acc, %v : tensor<512xf32, #blocked>
      %next_ptrs = tt.addptr %ptrs, %c512 : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
      scf.yield %next_acc, %next_ptrs : tensor<512xf32, #blocked>, tensor<512x!tt.ptr<f32>, #blocked>
    }
    %start = arith.muli %pid, %c512_i32 : i32
    %orow = tt.addptr %out, %start : !tt.ptr<f32>, i32
    %os = tt.splat %orow : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %op = tt.addptr %os, %offsets : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    tt.store %op, %sum#0 : tensor<512x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// A loop carrying a scalar pointer, moved by 256 on each iteration, beside
// the accumulator, with a masked load in its body, as triton_to_ttgir.py
// gives it with BLOCK = 256, 4 warps and n not known to be divisible: the
// loop carries the pointer and the 2 floats a thread holds, and each element
// is loaded in an scf.if on its own mask, inside the loop.
// CHECK-LABEL: gpu.func @masked_kernel
// CHECK-SAME: (%[[X:.*]]: !applegpu.ptr<f32, device>, %[[OUT:.*]]: !applegpu.ptr<f32, device>, %[[N:.*]]: i32)
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[C256:.*]] = arith.constant 256 : i32
// CHECK: %[[SUM:.*]]:3 = scf.for %[[K:[^ ]+]] = %[[C0]] to %[[N]] step %[[C256]]
// CHECK-SAME: iter_args(%[[P:[^ ]+]] = %[[X]], %[[A0:[^ ]+]] = %[[ZERO]], %[[A1:[^ ]+]] = %[[ZERO]])
// CHECK-SAME: -> (!applegpu.ptr<f32, device>, f32, f32) : i32 {
// CHECK-NEXT:   %[[I0:.*]] = arith.addi %[[K]], %{{.*}} : i32
// CHECK-NEXT:   %[[I1:.*]] = arith.addi %[[K]], %{{.*}} : i32
// CHECK-NEXT:   %[[M0:.*]] = arith.cmpi slt, %[[I0]], %[[N]] : i32
// CHECK-NEXT:   %[[M1:.*]] = arith.cmpi slt, %[[I1]], %[[N]] : i32
// CHECK-NEXT:   %[[XP0:.*]] = applegpu.addptr %[[P]], %{{.*}} : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT:   %[[XP1:.*]] = applegpu.addptr %[[P]], %{{.*}} : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT:   %[[FILL:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:   %[[X0:.*]] = scf.if %[[M0]] -> (f32) {
// CHECK-NEXT:     %[[L0:.*]] = applegpu.load %[[XP0]] : !applegpu.ptr<f32, device> -> f32
// CHECK-NEXT:     scf.yield %[[L0]] : f32
// CHECK-NEXT:   } else {
// CHECK-NEXT:     scf.yield %[[FILL]] : f32
// CHECK-NEXT:   }
// CHECK-NEXT:   %[[X1:.*]] = scf.if %[[M1]] -> (f32) {
// CHECK-NEXT:     %[[L1:.*]] = applegpu.load %[[XP1]] : !applegpu.ptr<f32, device> -> f32
// CHECK-NEXT:     scf.yield %[[L1]] : f32
// CHECK-NEXT:   } else {
// CHECK-NEXT:     scf.yield %[[FILL]] : f32
// CHECK-NEXT:   }
// CHECK-NEXT:   %[[S0:.*]] = arith.addf %[[A0]], %[[X0]] : f32
// CHECK-NEXT:   %[[S1:.*]] = arith.addf %[[A1]], %[[X1]] : f32
// CHECK-NEXT:   %[[NEXT:.*]] = applegpu.addptr %[[P]], %[[C256]] : !applegpu.ptr<f32, device>, i32
// CHECK-NEXT:   scf.yield %[[NEXT]], %[[S0]], %[[S1]] : !applegpu.ptr<f32, device>, f32, f32
// CHECK-NEXT: }
// CHECK: vector.from_elements %[[SUM]]#1, %[[SUM]]#2 : vector<2xf32>
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "apple:m1", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @masked_kernel(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %zeros = arith.constant dense<0.000000e+00> : tensor<256xf32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c256_i32 = arith.constant 256 : i32
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %ns = tt.splat %n : i32 -> tensor<256xi32, #blocked>
    %sum:2 = scf.for %k = %c0_i32 to %n step %c256_i32 iter_args(%p = %x, %acc = %zeros) -> (!tt.ptr<f32>, tensor<256xf32, #blocked>) : i32 {
      %ks = tt.splat %k : i32 -> tensor<256xi32, #blocked>
      %indices = arith.addi %ks, %offsets : tensor<256xi32, #blocked>
      %mask = arith.cmpi slt, %indices, %ns : tensor<256xi32, #blocked>
      %ps = tt.splat %p : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
      %xp = tt.addptr %ps, %offsets : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
      %v = tt.load %xp, %mask : tensor<256x!tt.ptr<f32>, #blocked>
      %next_acc = arith.addf %acc, %v : tensor<256xf32, #blocked>
      %next_p = tt.addptr %p, %c256_i32 : !tt.ptr<f32>, i32
      scf.yield %next_p, %next_acc : !tt.ptr<f32>, tensor<256xf32, #blocked>
    }
    %os = tt.splat %out : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %op = tt.addptr %os, %offsets : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    tt.store %op, %sum#1 : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
