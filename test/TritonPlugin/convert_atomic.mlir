// Checks how convert-triton-to-applegpu converts tt.atomic_rmw: one scalar
// applegpu.atomic_rmw for each element a thread holds, in an scf.if when a
// mask or a repeated element leaves some threads out, between the barriers
// and fences that the order needs.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir > /dev/null

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#repeated = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @atomics(%x: !tt.ptr<f32>, %c: !tt.ptr<i32>, %n: i32) {
    %offsets = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked>
    %ns = tt.splat %n : i32 -> tensor<64xi32, #blocked>
    %mask = arith.cmpi slt, %offsets, %ns : tensor<64xi32, #blocked>
    %xs = tt.splat %x : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %xp = tt.addptr %xs, %offsets : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>
    %ones = arith.constant dense<1.0> : tensor<64xf32, #blocked>
    // CHECK-LABEL: gpu.func @atomics
    // CHECK-SAME: (%[[X:.*]]: !applegpu.ptr<f32, device>, %[[C:.*]]: !applegpu.ptr<i32, device>, %[[N:.*]]: i32)
    // CHECK: %[[M0:.*]] = arith.cmpi slt, %{{.*}}, %[[N]] : i32
    // CHECK: %[[M1:.*]] = arith.cmpi slt, %{{.*}}, %[[N]] : i32
    // CHECK: %[[XP0:.*]] = applegpu.addptr %[[X]]
    // CHECK: %[[XP1:.*]] = applegpu.addptr %[[X]]

    // Triton's default order, acq_rel at gpu scope: a device fence, a
    // barrier and a device fence, both before and after the atomics.
    // Each of the 2 elements of a thread is its own atomic, in an scf.if on
    // its mask. No two threads hold one element, so the mask alone decides.
    // fadd is add, and the unused result is dropped.
    %0 = tt.atomic_rmw fadd, acq_rel, gpu, %xp, %ones, %mask : (tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xf32, #blocked>, tensor<64xi1, #blocked>) -> tensor<64xf32, #blocked>
    // CHECK: applegpu.fence device
    // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<global>]
    // CHECK-NEXT: applegpu.fence device
    // CHECK-NEXT: scf.if %[[M0]] {
    // CHECK-NEXT:   applegpu.atomic_rmw add %[[XP0]], %{{.*}} : !applegpu.ptr<f32, device>
    // CHECK-NEXT: }
    // CHECK-NEXT: scf.if %[[M1]] {
    // CHECK-NEXT:   applegpu.atomic_rmw add %[[XP1]], %{{.*}} : !applegpu.ptr<f32, device>
    // CHECK-NEXT: }
    // CHECK-NEXT: applegpu.fence device
    // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<global>]
    // CHECK-NEXT: applegpu.fence device

    // A used result, acquire at cta scope: the fences, with threadgroup
    // scope, and the barrier only after the atomics. A masked-off element's
    // old value is zero.
    %1 = tt.atomic_rmw exch, acquire, cta, %xp, %ones, %mask : (tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xf32, #blocked>, tensor<64xi1, #blocked>) -> tensor<64xf32, #blocked>
    tt.store %xp, %1 : tensor<64x!tt.ptr<f32>, #blocked>
    // CHECK-NEXT: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
    // CHECK-NEXT: %[[OLD0:.*]] = scf.if %[[M0]] -> (f32) {
    // CHECK-NEXT:   %[[A0:.*]] = applegpu.atomic_rmw exch %[[XP0]], %{{.*}} : !applegpu.ptr<f32, device>
    // CHECK-NEXT:   scf.yield %[[A0]] : f32
    // CHECK-NEXT: } else {
    // CHECK-NEXT:   scf.yield %[[ZERO]] : f32
    // CHECK-NEXT: }
    // CHECK-NEXT: %[[OLD1:.*]] = scf.if %[[M1]] -> (f32) {
    // CHECK:      applegpu.fence threadgroup
    // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<global>]
    // CHECK-NEXT: applegpu.fence threadgroup
    // CHECK: applegpu.store %[[OLD0]], %[[XP0]]
    // CHECK: applegpu.store %[[OLD1]], %[[XP1]]

    // release: the fences and the barrier only before the atomic. Every
    // thread holds the scalar, so only the thread whose lane bits (mask 31)
    // are all 0 updates it: thread 0, in this one SIMD-group.
    %c1 = arith.constant 1 : i32
    %2 = tt.atomic_rmw exch, release, gpu, %c, %c1 : (!tt.ptr<i32>, i32) -> i32
    // CHECK-NEXT: %[[ONE:.*]] = arith.constant 1 : i32
    // CHECK-NEXT: applegpu.fence device
    // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<global>]
    // CHECK-NEXT: applegpu.fence device
    // CHECK-NEXT: %[[TID:.*]] = gpu.thread_id x
    // CHECK-NEXT: %[[T:.*]] = arith.index_cast %[[TID]] : index to i32
    // CHECK-NEXT: %[[LANES:.*]] = arith.constant 31 : i32
    // CHECK-NEXT: %[[BITS:.*]] = arith.andi %[[T]], %[[LANES]] : i32
    // CHECK-NEXT: %[[I0:.*]] = arith.constant 0 : i32
    // CHECK-NEXT: %[[T0:.*]] = arith.cmpi eq, %[[BITS]], %[[I0]] : i32
    // CHECK-NEXT: scf.if %[[T0]] {
    // CHECK-NEXT:   applegpu.atomic_rmw exch %[[C]], %[[ONE]] : !applegpu.ptr<i32, device>
    // CHECK-NEXT: }

    // relaxed: no barrier or fence. In this layout, registers 2 and 3 repeat
    // the 2 elements of registers 0 and 1, and every lane holds them. So
    // only thread 0 updates them, each once, with an scf.if on its mask and
    // that condition. max and umax keep their names.
    %r = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #repeated>
    %cs = tt.splat %c : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>, #repeated>
    %cp = tt.addptr %cs, %r : tensor<2x!tt.ptr<i32>, #repeated>, tensor<2xi32, #repeated>
    %rn = tt.splat %n : i32 -> tensor<2xi32, #repeated>
    %rmask = arith.cmpi slt, %r, %rn : tensor<2xi32, #repeated>
    %3 = tt.atomic_rmw max, relaxed, gpu, %cp, %r, %rmask : (tensor<2x!tt.ptr<i32>, #repeated>, tensor<2xi32, #repeated>, tensor<2xi1, #repeated>) -> tensor<2xi32, #repeated>
    %4 = tt.atomic_rmw umax, relaxed, gpu, %cp, %r : (tensor<2x!tt.ptr<i32>, #repeated>, tensor<2xi32, #repeated>) -> tensor<2xi32, #repeated>
    // CHECK: %[[RM0:.*]] = arith.cmpi slt, %{{.*}}, %[[N]] : i32
    // CHECK-NEXT: %[[RM1:.*]] = arith.cmpi slt, %{{.*}}, %[[N]] : i32
    // CHECK-NOT: applegpu.fence
    // CHECK: %[[U:.*]] = arith.cmpi eq, %{{.*}}, %{{.*}} : i32
    // CHECK-NEXT: %[[UM0:.*]] = arith.andi %[[U]], %[[RM0]] : i1
    // CHECK-NEXT: scf.if %[[UM0]] {
    // CHECK-NEXT:   applegpu.atomic_rmw max
    // CHECK-NEXT: }
    // CHECK-NEXT: %[[UM1:.*]] = arith.andi %[[U]], %[[RM1]] : i1
    // CHECK-NEXT: scf.if %[[UM1]] {
    // CHECK-NEXT:   applegpu.atomic_rmw max
    // CHECK-NEXT: }
    // CHECK-NOT: applegpu.atomic_rmw max
    // CHECK: scf.if %{{.*}} {
    // CHECK-NEXT:   applegpu.atomic_rmw umax
    // CHECK-NEXT: }
    // CHECK-NEXT: scf.if %{{.*}} {
    // CHECK-NEXT:   applegpu.atomic_rmw umax
    // CHECK-NEXT: }
    // CHECK-NEXT: gpu.return
    tt.return
  }

  // Each of Triton's integer kinds maps to the applegpu kind of its name.
  tt.func public @kinds(%c: !tt.ptr<i64>, %v: i64) {
    %0 = tt.atomic_rmw and, relaxed, gpu, %c, %v : (!tt.ptr<i64>, i64) -> i64
    %1 = tt.atomic_rmw or, relaxed, gpu, %c, %v : (!tt.ptr<i64>, i64) -> i64
    %2 = tt.atomic_rmw xor, relaxed, gpu, %c, %v : (!tt.ptr<i64>, i64) -> i64
    %3 = tt.atomic_rmw add, relaxed, gpu, %c, %v : (!tt.ptr<i64>, i64) -> i64
    %4 = tt.atomic_rmw min, relaxed, gpu, %c, %v : (!tt.ptr<i64>, i64) -> i64
    %5 = tt.atomic_rmw umin, relaxed, gpu, %c, %v : (!tt.ptr<i64>, i64) -> i64
    tt.return
  }
  // CHECK-LABEL: gpu.func @kinds
  // CHECK: applegpu.atomic_rmw and %{{.*}} : !applegpu.ptr<i64, device>
  // CHECK: applegpu.atomic_rmw or
  // CHECK: applegpu.atomic_rmw xor
  // CHECK: applegpu.atomic_rmw add
  // CHECK: applegpu.atomic_rmw min
  // CHECK: applegpu.atomic_rmw umin
}
