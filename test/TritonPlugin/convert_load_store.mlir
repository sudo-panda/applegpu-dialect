// convert-triton-to-applegpu: tt.load and tt.store.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir > /dev/null

// A scalar loaded through a scalar pointer, added to the 2 elements a thread
// loads, and the sums stored: one applegpu.load or applegpu.store per
// element, through that element's pointer.
// CHECK-LABEL: gpu.func @add_scalar
// CHECK-SAME: (%[[X:.*]]: !applegpu.ptr<f32, device>, %[[S:.*]]: !applegpu.ptr<f32, device>, %[[OUT:.*]]: !applegpu.ptr<f32, device>)
// CHECK: %[[SV:.*]] = applegpu.load %[[S]] : !applegpu.ptr<f32, device> -> f32
// CHECK: %[[XP0:.*]] = applegpu.addptr %[[X]]
// CHECK: %[[XP1:.*]] = applegpu.addptr %[[X]]
// CHECK: %[[OP0:.*]] = applegpu.addptr %[[OUT]]
// CHECK: %[[OP1:.*]] = applegpu.addptr %[[OUT]]
// CHECK: %[[X0:.*]] = applegpu.load %[[XP0]] : !applegpu.ptr<f32, device> -> f32
// CHECK: %[[X1:.*]] = applegpu.load %[[XP1]] : !applegpu.ptr<f32, device> -> f32
// CHECK: %[[Z0:.*]] = arith.addf %[[X0]], %[[SV]] : f32
// CHECK: %[[Z1:.*]] = arith.addf %[[X1]], %[[SV]] : f32
// CHECK: applegpu.store %[[Z0]], %[[OP0]] : f32, !applegpu.ptr<f32, device>
// CHECK: applegpu.store %[[Z1]], %[[OP1]] : f32, !applegpu.ptr<f32, device>
// CHECK-NEXT: gpu.return
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @add_scalar(%x: !tt.ptr<f32>, %s: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %sv = tt.load %s : !tt.ptr<f32>
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %xs = tt.splat %x : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %xp = tt.addptr %xs, %offsets : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    %os = tt.splat %out : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %op = tt.addptr %os, %offsets : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    %xv = tt.load %xp : tensor<256x!tt.ptr<f32>, #blocked>
    %ss = tt.splat %sv : f32 -> tensor<256xf32, #blocked>
    %z = arith.addf %xv, %ss : tensor<256xf32, #blocked>
    tt.store %op, %z : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
