// Checks how convert-triton-to-applegpu converts tt.load and tt.store,
// unmasked and masked. Each element a thread holds gets its own access,
// through its own pointer.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

// A scalar loaded through a scalar pointer, added to the 2 elements a thread
// loads, and the sums stored: one applegpu.load or applegpu.store per
// element, through that element's pointer.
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

// -----

// Vector add's masked accesses, 2 elements per thread: each element is
// loaded or stored in an scf.if on its own mask. A masked-off element of x
// is zero, and one of y is `other` (%fill).
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @masked(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>, %out: !tt.ptr<f32>, %n: i32, %fill: f32) {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %ns = tt.splat %n : i32 -> tensor<256xi32, #blocked>
    %mask = arith.cmpi slt, %offsets, %ns : tensor<256xi32, #blocked>
    %xs = tt.splat %x : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %xp = tt.addptr %xs, %offsets : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    %xv = tt.load %xp, %mask : tensor<256x!tt.ptr<f32>, #blocked>
    %ys = tt.splat %y : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %yp = tt.addptr %ys, %offsets : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    %fills = tt.splat %fill : f32 -> tensor<256xf32, #blocked>
    %yv = tt.load %yp, %mask, %fills : tensor<256x!tt.ptr<f32>, #blocked>
    %z = arith.addf %xv, %yv : tensor<256xf32, #blocked>
    %os = tt.splat %out : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %op = tt.addptr %os, %offsets : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    tt.store %op, %z, %mask : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @masked
// CHECK-SAME: (%[[X:.*]]: !applegpu.ptr<f32, device>, %[[Y:.*]]: !applegpu.ptr<f32, device>, %[[OUT:.*]]: !applegpu.ptr<f32, device>, %[[N:.*]]: i32, %[[FILL:.*]]: f32)
// CHECK: %[[M0:.*]] = arith.cmpi slt, %{{.*}}, %[[N]] : i32
// CHECK: %[[M1:.*]] = arith.cmpi slt, %{{.*}}, %[[N]] : i32
// CHECK: %[[XP0:.*]] = applegpu.addptr %[[X]]
// CHECK: %[[XP1:.*]] = applegpu.addptr %[[X]]
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[X0:.*]] = scf.if %[[M0]] -> (f32) {
// CHECK-NEXT:   %[[V:.*]] = applegpu.load %[[XP0]] : !applegpu.ptr<f32, device> -> f32
// CHECK-NEXT:   scf.yield %[[V]] : f32
// CHECK-NEXT: } else {
// CHECK-NEXT:   scf.yield %[[ZERO]] : f32
// CHECK-NEXT: }
// CHECK-NEXT: %[[X1:.*]] = scf.if %[[M1]] -> (f32) {
// CHECK-NEXT:   applegpu.load %[[XP1]] : !applegpu.ptr<f32, device> -> f32
// CHECK:      } else {
// CHECK-NEXT:   scf.yield %[[ZERO]] : f32
// CHECK-NEXT: }
// CHECK: %[[Y0:.*]] = scf.if %[[M0]] -> (f32) {
// CHECK:      } else {
// CHECK-NEXT:   scf.yield %[[FILL]] : f32
// CHECK-NEXT: }
// CHECK-NEXT: %[[Y1:.*]] = scf.if %[[M1]] -> (f32) {
// CHECK:      } else {
// CHECK-NEXT:   scf.yield %[[FILL]] : f32
// CHECK-NEXT: }
// CHECK: %[[Z0:.*]] = arith.addf %[[X0]], %[[Y0]] : f32
// CHECK: %[[Z1:.*]] = arith.addf %[[X1]], %[[Y1]] : f32
// CHECK: %[[OP0:.*]] = applegpu.addptr %[[OUT]]
// CHECK: %[[OP1:.*]] = applegpu.addptr %[[OUT]]
// CHECK-NEXT: scf.if %[[M0]] {
// CHECK-NEXT:   applegpu.store %[[Z0]], %[[OP0]] : f32, !applegpu.ptr<f32, device>
// CHECK-NEXT: }
// CHECK-NEXT: scf.if %[[M1]] {
// CHECK-NEXT:   applegpu.store %[[Z1]], %[[OP1]] : f32, !applegpu.ptr<f32, device>
// CHECK-NEXT: }
// CHECK-NEXT: gpu.return

// -----

// Triton's logical not of a bool tensor, as Triton's frontend writes it: a
// tt.bitcast from pointers to i1 to pointers to i8 before each access, an i8
// load compared with 0, and the result extended to i8 before the store. A
// pointer to i1 becomes a pointer to i8, so each tt.bitcast disappears.
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @bool_not(%x: !tt.ptr<i1>, %out: !tt.ptr<i1>, %n: i32) {
    %zeros = arith.constant dense<0> : tensor<256xi8, #blocked>
    %true = arith.constant dense<true> : tensor<256xi1, #blocked>
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %ns = tt.splat %n : i32 -> tensor<256xi32, #blocked>
    %mask = arith.cmpi slt, %offsets, %ns : tensor<256xi32, #blocked>
    %xs = tt.splat %x : !tt.ptr<i1> -> tensor<256x!tt.ptr<i1>, #blocked>
    %xp = tt.addptr %xs, %offsets : tensor<256x!tt.ptr<i1>, #blocked>, tensor<256xi32, #blocked>
    %xb = tt.bitcast %xp : tensor<256x!tt.ptr<i1>, #blocked> -> tensor<256x!tt.ptr<i8>, #blocked>
    %xv = tt.load %xb, %mask : tensor<256x!tt.ptr<i8>, #blocked>
    %xbool = arith.cmpi ne, %xv, %zeros : tensor<256xi8, #blocked>
    %not = arith.xori %xbool, %true : tensor<256xi1, #blocked>
    %os = tt.splat %out : !tt.ptr<i1> -> tensor<256x!tt.ptr<i1>, #blocked>
    %op = tt.addptr %os, %offsets : tensor<256x!tt.ptr<i1>, #blocked>, tensor<256xi32, #blocked>
    %ob = tt.bitcast %op : tensor<256x!tt.ptr<i1>, #blocked> -> tensor<256x!tt.ptr<i8>, #blocked>
    %stored = arith.extui %not : tensor<256xi1, #blocked> to tensor<256xi8, #blocked>
    tt.store %ob, %stored, %mask : tensor<256x!tt.ptr<i8>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @bool_not
// CHECK-SAME: (%[[X:.*]]: !applegpu.ptr<i8, device>, %[[OUT:.*]]: !applegpu.ptr<i8, device>, %[[N:.*]]: i32)
// CHECK: %[[M0:.*]] = arith.cmpi slt, %{{.*}}, %[[N]] : i32
// CHECK: %[[XP0:.*]] = applegpu.addptr %[[X]]
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i8
// CHECK: %[[X0:.*]] = scf.if %[[M0]] -> (i8) {
// CHECK-NEXT:   %[[V:.*]] = applegpu.load %[[XP0]] : !applegpu.ptr<i8, device> -> i8
// CHECK-NEXT:   scf.yield %[[V]] : i8
// CHECK-NEXT: } else {
// CHECK-NEXT:   scf.yield %[[ZERO]] : i8
// CHECK-NEXT: }
// CHECK: %[[B0:.*]] = arith.cmpi ne, %[[X0]], %{{.*}} : i8
// CHECK: %[[NOT0:.*]] = arith.xori %[[B0]], %{{.*}} : i1
// CHECK: %[[OP0:.*]] = applegpu.addptr %[[OUT]]
// CHECK: %[[S0:.*]] = arith.extui %[[NOT0]] : i1 to i8
// CHECK: scf.if %[[M0]] {
// CHECK-NEXT:   applegpu.store %[[S0]], %[[OP0]] : i8, !applegpu.ptr<i8, device>
// CHECK-NEXT: }
// CHECK-NOT: tt.bitcast
