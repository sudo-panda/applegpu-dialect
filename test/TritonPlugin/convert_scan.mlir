// Checks how convert-triton-to-applegpu converts tt.scan along an axis within
// each thread, within each SIMD-group, or across SIMD-groups through
// threadgroup memory. An element's sum is that of the elements before it in
// the thread's chunk, plus the totals of the lanes and the SIMD-groups before.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu --apple-emit-msl \
// RUN:   > /dev/null

// Every thread holds the whole axis, so each adds its 4 elements in order,
// without a shuffle.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @in_thread(%p: !tt.ptr<i32>) {
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %x = tt.load %ps : tensor<4x!tt.ptr<i32>, #blocked>
    %sum = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<4xi32, #blocked>) -> tensor<4xi32, #blocked>
    tt.store %ps, %sum : tensor<4x!tt.ptr<i32>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @in_thread
// CHECK: %[[X0:.*]] = applegpu.load
// CHECK-NEXT: %[[X1:.*]] = applegpu.load
// CHECK-NEXT: %[[X2:.*]] = applegpu.load
// CHECK-NEXT: %[[X3:.*]] = applegpu.load
// CHECK-NEXT: %[[S1:.*]] = arith.addi %[[X0]], %[[X1]] : i32
// CHECK-NEXT: %[[S2:.*]] = arith.addi %[[S1]], %[[X2]] : i32
// CHECK-NEXT: %[[S3:.*]] = arith.addi %[[S2]], %[[X3]] : i32
// CHECK-NEXT: applegpu.store %[[X0]],
// CHECK-NEXT: applegpu.store %[[S1]],
// CHECK-NEXT: applegpu.store %[[S2]],
// CHECK-NEXT: applegpu.store %[[S3]],

// -----

// One element per lane, repeated every 4 lanes, so only lane bits 0 and 1
// move along the axis. For each bit, a lane swaps totals with the lane across
// that bit. The upper one adds the other's total before its own prefix, and
// lane 0 of each 4 has no prefix.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @across_lanes(%p: !tt.ptr<i32>) {
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %x = tt.load %ps : tensor<4x!tt.ptr<i32>, #blocked>
    %sum = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<4xi32, #blocked>) -> tensor<4xi32, #blocked>
    tt.store %ps, %sum : tensor<4x!tt.ptr<i32>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @across_lanes
// CHECK: %[[X:.*]] = applegpu.load
// CHECK: %[[C1:.*]] = arith.constant 1 : i32
// CHECK: %[[O1:.*]], %{{.*}} = gpu.shuffle xor %[[X]], %[[C1]], %{{.*}} : i32
// CHECK: %[[UPPER1:.*]] = arith.cmpi ne
// CHECK: %[[EXISTS1:.*]] = arith.cmpi ne
// CHECK: %[[LO:.*]] = arith.select %[[UPPER1]], %[[O1]], %[[X]] : i32
// CHECK: %[[HI:.*]] = arith.select %[[UPPER1]], %[[X]], %[[O1]] : i32
// CHECK: %[[T1:.*]] = arith.addi %[[LO]], %[[HI]] : i32
// CHECK: %[[C2:.*]] = arith.constant 2 : i32
// CHECK: %[[O2:.*]], %{{.*}} = gpu.shuffle xor %[[T1]], %[[C2]], %{{.*}} : i32
// CHECK: %[[UPPER2:.*]] = arith.cmpi ne
// CHECK: %[[BOTH:.*]] = arith.addi %[[O2]], %[[O1]] : i32
// CHECK: %[[EXTENDED:.*]] = arith.select %[[EXISTS1]], %[[BOTH]], %[[O2]] : i32
// CHECK: %[[PREFIX:.*]] = arith.select %[[UPPER2]], %[[EXTENDED]], %[[O1]] : i32
// CHECK: %[[C3:.*]] = arith.constant 3 : i32
// CHECK: %[[LANE:.*]] = arith.andi %{{.*}}, %[[C3]] : i32
// CHECK: %[[EXISTS2:.*]] = arith.cmpi ne, %[[LANE]], %{{.*}} : i32
// CHECK-NOT: gpu.shuffle
// CHECK: %[[SUM:.*]] = arith.addi %[[PREFIX]], %[[X]] : i32
// CHECK: %[[RESULT:.*]] = arith.select %[[EXISTS2]], %[[SUM]], %[[X]] : i32
// CHECK-NEXT: applegpu.store %[[RESULT]],

// -----

// 128 elements in 2 SIMD-groups of 32 lanes, so each thread holds 2 elements
// that are 64 apart, and there are 4 segments of 32. Lane 0 of each
// SIMD-group writes its 2 totals to threadgroup memory. Segment 0 has nothing
// before it, and nothing needs the total of segment 3, so it is not read.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @across_simdgroups(%p: !tt.ptr<i32>) {
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>, #blocked>
    %x = tt.load %ps : tensor<128x!tt.ptr<i32>, #blocked>
    %sum = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    tt.store %ps, %sum : tensor<128x!tt.ptr<i32>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @across_simdgroups
// CHECK: applegpu.threadgroup_alloc 16
// CHECK: %[[X0:.*]] = applegpu.load
// CHECK-NEXT: %[[X1:.*]] = applegpu.load
// CHECK-COUNT-10: gpu.shuffle xor
// CHECK-NOT: gpu.shuffle
// CHECK: scf.if
// CHECK-COUNT-2: applegpu.store %{{.*}} : i32, !applegpu.ptr<i32, threadgroup>
// CHECK: }
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: %[[WARP:.*]] = arith.shrui
// CHECK: %[[T0:.*]] = applegpu.load
// CHECK: %[[T1:.*]] = applegpu.load
// CHECK: %[[T01:.*]] = arith.addi %[[T0]], %[[T1]] : i32
// CHECK: %[[NOT_FIRST:.*]] = arith.cmpi ne, %[[WARP]], %{{.*}} : i32
// CHECK: %[[T2:.*]] = applegpu.load
// CHECK: %[[T012:.*]] = arith.addi %[[T01]], %[[T2]] : i32
// CHECK: %[[IS_1:.*]] = arith.cmpi eq, %[[WARP]], %{{.*}} : i32
// CHECK: %[[BEFORE:.*]] = arith.select %[[IS_1]], %[[T012]], %[[T01]] : i32
// CHECK-NOT: applegpu.load
// CHECK: %[[LANE0:.*]] = arith.select %{{.*}}, %{{.*}}, %[[X0]] : i32
// CHECK: %[[SUM0:.*]] = arith.addi %[[T0]], %[[LANE0]] : i32
// CHECK: %[[R0:.*]] = arith.select %[[NOT_FIRST]], %[[SUM0]], %[[LANE0]] : i32
// CHECK: %[[LANE1:.*]] = arith.select %{{.*}}, %{{.*}}, %[[X1]] : i32
// CHECK: %[[R1:.*]] = arith.addi %[[BEFORE]], %[[LANE1]] : i32
// CHECK-NEXT: applegpu.store %[[R0]],
// CHECK-NEXT: applegpu.store %[[R1]],
