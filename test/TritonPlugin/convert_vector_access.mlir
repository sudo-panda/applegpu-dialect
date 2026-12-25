// Checks that convert-triton-to-applegpu loads and stores several adjacent
// elements at once. Each access is as wide as Triton's AxisInfo allows and an
// MSL vector holds: at most 4 elements.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

// Vector add as triton_to_ttgir.py gives it with BLOCK = 512, 4 warps and
// n divisible by 16: the 4 elements a thread holds are adjacent and aligned,
// and the mask is the same for all 4, so each access moves a vector<4xf32>
// under the first element's mask.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "apple:m1", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @add_kernel(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %y: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32 {tt.divisibility = 16 : i32}) {
    %c512_i32 = arith.constant 512 : i32
    %pid = tt.get_program_id x : i32
    %start = arith.muli %pid, %c512_i32 : i32
    %range = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %starts = tt.splat %start : i32 -> tensor<512xi32, #blocked>
    %offsets = arith.addi %starts, %range : tensor<512xi32, #blocked>
    %ns = tt.splat %n : i32 -> tensor<512xi32, #blocked>
    %mask = arith.cmpi slt, %offsets, %ns : tensor<512xi32, #blocked>
    %xs = tt.splat %x : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %xp = tt.addptr %xs, %offsets : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %xv = tt.load %xp, %mask : tensor<512x!tt.ptr<f32>, #blocked>
    %ys = tt.splat %y : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %yp = tt.addptr %ys, %offsets : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %yv = tt.load %yp, %mask : tensor<512x!tt.ptr<f32>, #blocked>
    %os = tt.splat %out : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %op = tt.addptr %os, %offsets : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %z = arith.addf %xv, %yv : tensor<512xf32, #blocked>
    tt.store %op, %z, %mask : tensor<512x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @add_kernel
// CHECK-SAME: (%[[X:.*]]: !applegpu.ptr<f32, device>, %[[Y:.*]]: !applegpu.ptr<f32, device>, %[[OUT:.*]]: !applegpu.ptr<f32, device>, %[[N:.*]]: i32)
// CHECK: %[[M0:.*]] = arith.cmpi slt, %{{.*}}, %[[N]] : i32
// CHECK: %[[XP0:.*]] = applegpu.addptr %[[X]]
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT: %[[XV:.*]]:4 = scf.if %[[M0]] -> (f32, f32, f32, f32) {
// CHECK-NEXT:   %[[V:.*]] = applegpu.load %[[XP0]] : !applegpu.ptr<f32, device> -> vector<4xf32>
// CHECK-NEXT:   %[[V0:.*]] = vector.extract %[[V]][0] : f32 from vector<4xf32>
// CHECK-NEXT:   %[[V1:.*]] = vector.extract %[[V]][1] : f32 from vector<4xf32>
// CHECK-NEXT:   %[[V2:.*]] = vector.extract %[[V]][2] : f32 from vector<4xf32>
// CHECK-NEXT:   %[[V3:.*]] = vector.extract %[[V]][3] : f32 from vector<4xf32>
// CHECK-NEXT:   scf.yield %[[V0]], %[[V1]], %[[V2]], %[[V3]] : f32, f32, f32, f32
// CHECK-NEXT: } else {
// CHECK-NEXT:   scf.yield %[[ZERO]], %[[ZERO]], %[[ZERO]], %[[ZERO]] : f32, f32, f32, f32
// CHECK-NEXT: }
// CHECK: %[[YP0:.*]] = applegpu.addptr %[[Y]]
// CHECK: %[[YV:.*]]:4 = scf.if %[[M0]] -> (f32, f32, f32, f32) {
// CHECK-NEXT:   applegpu.load %[[YP0]] : !applegpu.ptr<f32, device> -> vector<4xf32>
// CHECK: %[[OP0:.*]] = applegpu.addptr %[[OUT]]
// CHECK: %[[Z0:.*]] = arith.addf %[[XV]]#0, %[[YV]]#0 : f32
// CHECK-NEXT: %[[Z1:.*]] = arith.addf %[[XV]]#1, %[[YV]]#1 : f32
// CHECK-NEXT: %[[Z2:.*]] = arith.addf %[[XV]]#2, %[[YV]]#2 : f32
// CHECK-NEXT: %[[Z3:.*]] = arith.addf %[[XV]]#3, %[[YV]]#3 : f32
// CHECK-NEXT: scf.if %[[M0]] {
// CHECK-NEXT:   %[[W:.*]] = vector.from_elements %[[Z0]], %[[Z1]], %[[Z2]], %[[Z3]] : vector<4xf32>
// CHECK-NEXT:   applegpu.store %[[W]], %[[OP0]] : vector<4xf32>, !applegpu.ptr<f32, device>
// CHECK-NEXT: }
// CHECK-NEXT: gpu.return

// -----

// The same load with n not known to be divisible: the mask can change
// within a thread's 4 elements, so each element is loaded alone.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @unaligned_mask(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %offsets = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %ns = tt.splat %n : i32 -> tensor<512xi32, #blocked>
    %mask = arith.cmpi slt, %offsets, %ns : tensor<512xi32, #blocked>
    %xs = tt.splat %x : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %xp = tt.addptr %xs, %offsets : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %xv = tt.load %xp, %mask : tensor<512x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @unaligned_mask
// CHECK-COUNT-4: applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> f32
// CHECK-NOT: vector
// CHECK: gpu.return

// -----

// A pointer known only to be 8-byte aligned: 2 f32 per access, so a
// thread's 4 elements take 2 loads and 2 stores.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @two_wide(%x: !tt.ptr<f32> {tt.divisibility = 8 : i32}) {
    %offsets = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %xs = tt.splat %x : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %xp = tt.addptr %xs, %offsets : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    %xv = tt.load %xp : tensor<512x!tt.ptr<f32>, #blocked>
    tt.store %xp, %xv : tensor<512x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @two_wide
// CHECK-COUNT-2: applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> vector<2xf32>
// CHECK: %[[W0:.*]] = vector.from_elements %{{.*}}, %{{.*}} : vector<2xf32>
// CHECK-NEXT: applegpu.store %[[W0]], %{{.*}} : vector<2xf32>, !applegpu.ptr<f32, device>
// CHECK-NEXT: %[[W1:.*]] = vector.from_elements %{{.*}}, %{{.*}} : vector<2xf32>
// CHECK-NEXT: applegpu.store %[[W1]], %{{.*}} : vector<2xf32>, !applegpu.ptr<f32, device>
// CHECK-NEXT: gpu.return

// -----

// 8 adjacent f16 per thread: an MSL vector holds at most 4, so each access
// is 2 vector<4xf16>, through the pointers of elements 0 and 4.
#blocked = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @eight_halves(%x: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %offsets = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %xs = tt.splat %x : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>, #blocked>
    %xp = tt.addptr %xs, %offsets : tensor<1024x!tt.ptr<f16>, #blocked>, tensor<1024xi32, #blocked>
    %xv = tt.load %xp : tensor<1024x!tt.ptr<f16>, #blocked>
    tt.store %xp, %xv : tensor<1024x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @eight_halves
// CHECK-SAME: (%[[X:.*]]: !applegpu.ptr<f16, device>)
// CHECK: %[[E0:.*]] = arith.xori %{{.*}}, %{{.*}} : i32
// CHECK: %[[C4:.*]] = arith.constant 4 : i32
// CHECK-NEXT: %[[E4:.*]] = arith.xori %[[E0]], %[[C4]] : i32
// CHECK: %[[P0:.*]] = applegpu.addptr %[[X]], %[[E0]] : !applegpu.ptr<f16, device>, i32
// CHECK: %[[P4:.*]] = applegpu.addptr %[[X]], %[[E4]] : !applegpu.ptr<f16, device>, i32
// CHECK: applegpu.load %[[P0]] : !applegpu.ptr<f16, device> -> vector<4xf16>
// CHECK: applegpu.load %[[P4]] : !applegpu.ptr<f16, device> -> vector<4xf16>
// CHECK: applegpu.store %{{.*}}, %[[P0]] : vector<4xf16>, !applegpu.ptr<f16, device>
// CHECK: applegpu.store %{{.*}}, %[[P4]] : vector<4xf16>, !applegpu.ptr<f16, device>
// CHECK-NEXT: gpu.return
