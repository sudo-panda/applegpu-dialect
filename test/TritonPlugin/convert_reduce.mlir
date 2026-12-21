// convert-triton-to-applegpu: tt.reduce along an axis that lies within each
// thread, within each SIMD-group, or across SIMD-groups, through the
// kernel's threadgroup memory. Lanes combine through gpu.subgroup_reduce
// when the combine region is one operation it has, otherwise through
// gpu.shuffle. The per-thread IR is checked, and that every kernel prints
// as MSL once the plugin's applegpu-expand-subgroup-reduce has expanded the
// clustered gpu.subgroup_reduce ops.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu \
// RUN:   --applegpu-expand-subgroup-reduce --apple-emit-msl > /dev/null

// One row of 8 per thread: the 8 elements are added in a pairwise tree, as
// Triton's LLVM lowering adds them, and the sum is the result's one element.
// CHECK-LABEL: gpu.func @row_sum
// CHECK: %[[L0:.*]] = applegpu.load
// CHECK: %[[L1:.*]] = applegpu.load
// CHECK: %[[L2:.*]] = applegpu.load
// CHECK: %[[L3:.*]] = applegpu.load
// CHECK: %[[L4:.*]] = applegpu.load
// CHECK: %[[L5:.*]] = applegpu.load
// CHECK: %[[L6:.*]] = applegpu.load
// CHECK: %[[L7:.*]] = applegpu.load
// CHECK: %[[S01:.*]] = arith.addf %[[L0]], %[[L1]] : f32
// CHECK: %[[S23:.*]] = arith.addf %[[L2]], %[[L3]] : f32
// CHECK: %[[S45:.*]] = arith.addf %[[L4]], %[[L5]] : f32
// CHECK: %[[S67:.*]] = arith.addf %[[L6]], %[[L7]] : f32
// CHECK: %[[S03:.*]] = arith.addf %[[S01]], %[[S23]] : f32
// CHECK: %[[S47:.*]] = arith.addf %[[S45]], %[[S67]] : f32
// CHECK: %[[SUM:.*]] = arith.addf %[[S03]], %[[S47]] : f32
// CHECK-NEXT: applegpu.store %[[SUM]], %{{.*}} : f32
// CHECK-NEXT: gpu.return
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @row_sum(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<128x8x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<128x8x!tt.ptr<f32>, #blocked>
    %sum = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<128x8xf32, #blocked>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.store %qs, %sum : tensor<128x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return
  }
}

// -----

// Two rows of 4 per thread, interleaved in registers: with order [0, 1] the
// first register bit moves along rows, so registers 0, 2, 4 and 6 hold one
// row and 1, 3, 5 and 7 the other. The two maxima are the result's two
// elements, in its registers' order.
// CHECK-LABEL: gpu.func @interleaved_rows
// CHECK: %[[L0:.*]] = applegpu.load
// CHECK: %[[L1:.*]] = applegpu.load
// CHECK: %[[L2:.*]] = applegpu.load
// CHECK: %[[L3:.*]] = applegpu.load
// CHECK: %[[L4:.*]] = applegpu.load
// CHECK: %[[L5:.*]] = applegpu.load
// CHECK: %[[L6:.*]] = applegpu.load
// CHECK: %[[L7:.*]] = applegpu.load
// CHECK: %[[A:.*]] = arith.maxnumf %[[L0]], %[[L2]] : f32
// CHECK: %[[B:.*]] = arith.maxnumf %[[L4]], %[[L6]] : f32
// CHECK: %[[ROW0:.*]] = arith.maxnumf %[[A]], %[[B]] : f32
// CHECK: %[[C:.*]] = arith.maxnumf %[[L1]], %[[L3]] : f32
// CHECK: %[[D:.*]] = arith.maxnumf %[[L5]], %[[L7]] : f32
// CHECK: %[[ROW1:.*]] = arith.maxnumf %[[C]], %[[D]] : f32
// CHECK-NEXT: applegpu.store %[[ROW0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[ROW1]], %{{.*}} : f32
#blocked = #ttg.blocked<{sizePerThread = [2, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @interleaved_rows(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<256x4x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<256x4x!tt.ptr<f32>, #blocked>
    %max = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<256x4xf32, #blocked>) -> tensor<256xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.store %qs, %max : tensor<256x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return
  }
}

// -----

// A whole tensor in every thread (its 4 elements, repeated across lanes and
// warps) reduced to scalars, with two operands: the combine region compares
// the values and selects the value and its index.
// CHECK-LABEL: gpu.func @argmax
// CHECK: %[[V0:.*]] = applegpu.load
// CHECK: %[[V1:.*]] = applegpu.load
// CHECK: %[[V2:.*]] = applegpu.load
// CHECK: %[[V3:.*]] = applegpu.load
// CHECK: %[[I0:.*]] = arith.constant 0 : i32
// CHECK: %[[I1:.*]] = arith.xori %[[I0]], %{{.*}} : i32
// CHECK: %[[I2:.*]] = arith.xori %[[I0]], %{{.*}} : i32
// CHECK: %[[I3:.*]] = arith.xori %[[I0]], %{{.*}} : i32
// CHECK: %[[GT01:.*]] = arith.cmpf ogt, %[[V1]], %[[V0]] : f32
// CHECK: %[[M01:.*]] = arith.select %[[GT01]], %[[V1]], %[[V0]] : f32
// CHECK: %[[J01:.*]] = arith.select %[[GT01]], %[[I1]], %[[I0]] : i32
// CHECK: %[[GT23:.*]] = arith.cmpf ogt, %[[V3]], %[[V2]] : f32
// CHECK: %[[M23:.*]] = arith.select %[[GT23]], %[[V3]], %[[V2]] : f32
// CHECK: %[[J23:.*]] = arith.select %[[GT23]], %[[I3]], %[[I2]] : i32
// CHECK: %[[GT:.*]] = arith.cmpf ogt, %[[M23]], %[[M01]] : f32
// CHECK: arith.select %[[GT]], %[[M23]], %[[M01]] : f32
// CHECK: %[[J:.*]] = arith.select %[[GT]], %[[J23]], %[[J01]] : i32
// CHECK-NEXT: applegpu.store %[[J]], %{{.*}} : i32
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @argmax(%p: !tt.ptr<f32>, %q: !tt.ptr<i32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<4x!tt.ptr<f32>, #blocked>
    %i = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32, #blocked>
    %max:2 = "tt.reduce"(%x, %i) <{axis = 0 : i32}> ({
    ^bb0(%v0: f32, %i0: i32, %v1: f32, %i1: i32):
      %gt = arith.cmpf ogt, %v1, %v0 : f32
      %v = arith.select %gt, %v1, %v0 : f32
      %j = arith.select %gt, %i1, %i0 : i32
      tt.reduce.return %v, %j : f32, i32
    }) : (tensor<4xf32, #blocked>, tensor<4xi32, #blocked>) -> (f32, i32)
    tt.store %q, %max#1 : !tt.ptr<i32>
    tt.return
  }
}

// -----

// A row of 32 spread over 8 lanes of 4 elements: each thread adds its 4 in a
// pairwise tree, then adds the sums of the lanes that hold the rest of its
// row. Lane bits 0 to 2 move along the row, so those lanes are one cluster
// of a gpu.subgroup_reduce: 8 consecutive lanes.
// CHECK-LABEL: gpu.func @row_sum_across_lanes
// CHECK: %[[S01:.*]] = arith.addf %{{.*}}, %{{.*}} : f32
// CHECK: %[[S23:.*]] = arith.addf %{{.*}}, %{{.*}} : f32
// CHECK: %[[S0:.*]] = arith.addf %[[S01]], %[[S23]] : f32
// CHECK-NEXT: %[[SUM:.*]] = gpu.subgroup_reduce add %[[S0]] cluster(size = 8) : (f32) -> f32
// CHECK-NEXT: applegpu.store %[[SUM]], %{{.*}} : f32
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @row_sum_across_lanes(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<16x32x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<16x32x!tt.ptr<f32>, #blocked>
    %sum = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<16x32xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.store %qs, %sum : tensor<16x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return
  }
}

// -----

// One element per lane of a single SIMD-group, reduced to scalars with two
// operands. gpu.subgroup_reduce takes one, so both go through gpu.shuffle
// xor, with the same offset before each combine, one lane bit at a time from
// the highest.
// CHECK-LABEL: gpu.func @argmax_across_lanes
// CHECK: %[[V0:.*]] = applegpu.load
// CHECK: %[[C16:.*]] = arith.constant 16 : i32
// CHECK: %[[V16:.*]], %{{.*}} = gpu.shuffle xor %[[V0]], %[[C16]], %{{.*}} : f32
// CHECK: %[[I16:.*]], %{{.*}} = gpu.shuffle xor %[[I0:.*]], %{{.*}}, %{{.*}} : i32
// CHECK: %[[GT:.*]] = arith.cmpf ogt, %[[V16]], %[[V0]] : f32
// CHECK: %[[V1:.*]] = arith.select %[[GT]], %[[V16]], %[[V0]] : f32
// CHECK: %[[I1:.*]] = arith.select %[[GT]], %[[I16]], %[[I0]] : i32
// CHECK: gpu.shuffle xor %[[V1]], %{{.*}}, %{{.*}} : f32
// CHECK: gpu.shuffle xor %[[I1]], %{{.*}}, %{{.*}} : i32
// CHECK-COUNT-3: gpu.shuffle xor %{{.*}}, %{{.*}}, %{{.*}} : f32
// CHECK: %[[I:.*]] = arith.select %{{.*}}, %{{.*}}, %{{.*}} : i32
// CHECK-NEXT: applegpu.store %[[I]], %{{.*}} : i32
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @argmax_across_lanes(%p: !tt.ptr<f32>, %q: !tt.ptr<i32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<32x!tt.ptr<f32>, #blocked>
    %i = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked>
    %max:2 = "tt.reduce"(%x, %i) <{axis = 0 : i32}> ({
    ^bb0(%v0: f32, %i0: i32, %v1: f32, %i1: i32):
      %gt = arith.cmpf ogt, %v1, %v0 : f32
      %v = arith.select %gt, %v1, %v0 : f32
      %j = arith.select %gt, %i1, %i0 : i32
      tt.reduce.return %v, %j : f32, i32
    }) : (tensor<32xf32, #blocked>, tensor<32xi32, #blocked>) -> (f32, i32)
    tt.store %q, %max#1 : !tt.ptr<i32>
    tt.return
  }
}

// -----

// Four elements in each lane of a single SIMD-group, the combine's operands
// swapped: each thread takes the max of its four, and since every lane bit
// moves along the axis, one gpu.subgroup_reduce without a cluster (the whole
// SIMD-group) takes the max of the lanes' maxima.
// CHECK-LABEL: gpu.func @max_across_simdgroup
// CHECK: %[[M01:.*]] = arith.maxsi %{{.*}}, %{{.*}} : i32
// CHECK: %[[M23:.*]] = arith.maxsi %{{.*}}, %{{.*}} : i32
// CHECK: %[[M:.*]] = arith.maxsi %[[M23]], %[[M01]] : i32
// CHECK-NEXT: %[[MAX:.*]] = gpu.subgroup_reduce maxsi %[[M]] : (i32) -> i32
// CHECK-NEXT: applegpu.store %[[MAX]], %{{.*}} : i32
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @max_across_simdgroup(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>) {
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>, #blocked>
    %x = tt.load %ps : tensor<128x!tt.ptr<i32>, #blocked>
    %max = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %m = arith.maxsi %b, %a : i32
      tt.reduce.return %m : i32
    }) : (tensor<128xi32, #blocked>) -> i32
    tt.store %q, %max : !tt.ptr<i32>
    tt.return
  }
}

// -----

// One element per lane of a single SIMD-group, in an 8x4 tensor whose rows
// take lane bits 1, 3 and 4 and whose columns take lane bits 0 and 2. A
// column's sum is one gpu.subgroup_reduce per run of consecutive lane bits
// along the rows: over clusters of 2 lanes 2 apart (bit 1), then of 4 lanes
// 8 apart (bits 3 and 4).
// CHECK-LABEL: gpu.func @column_sum_strided_lanes
// CHECK: %[[X:.*]] = applegpu.load
// CHECK-NEXT: %[[S1:.*]] = gpu.subgroup_reduce add %[[X]] cluster(size = 2, stride = 2) : (f32) -> f32
// CHECK-NEXT: %[[S2:.*]] = gpu.subgroup_reduce add %[[S1]] cluster(size = 4, stride = 8) : (f32) -> f32
// CHECK-NEXT: applegpu.store %[[S2]], %{{.*}} : f32
#linear = #ttg.linear<{register = [], lane = [[0, 1], [1, 0], [0, 2], [2, 0], [4, 0]], warp = [], block = []}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @column_sum_strided_lanes(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<8x4x!tt.ptr<f32>, #linear>
    %x = tt.load %ps : tensor<8x4x!tt.ptr<f32>, #linear>
    %sum = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<8x4xf32, #linear>) -> tensor<4xf32, #ttg.slice<{dim = 0, parent = #linear}>>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #linear}>>
    tt.store %qs, %sum : tensor<4x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #linear}>>
    tt.return
  }
}

// -----

// A row of 128 over 8 lanes and 4 SIMD-groups. After the in-thread and lane
// steps, each SIMD-group holds one partial sum per row: a 4x4 tensor of rows
// and SIMD-groups, kept in threadgroup memory flattened, the row minor
// (64 bytes). Lane bits 0 to 2 no longer move anything, so the SIMD-group
// bits move into lane bits 0 and 1 (Triton's getInterWarpReductionLayout).
// Each thread writes its sum at row + 4 * SIMD-group, row = lane >> 3, and
// after a barrier reads position (lane & 3) * 4 + row; a gpu.subgroup_reduce
// over clusters of 4 lanes adds the four. The sums are then in the result's
// layout.
// CHECK-LABEL: gpu.func @row_sum_across_warps
// CHECK: %[[BUF:.*]] = applegpu.threadgroup_alloc 64 : !applegpu.ptr<i8, threadgroup>
// CHECK: %[[SUM:.*]] = gpu.subgroup_reduce add %{{.*}} cluster(size = 8) : (f32) -> f32
// CHECK-NEXT: %[[F32:.*]] = applegpu.ptr_cast %[[BUF]] : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f32, threadgroup>
// CHECK: %[[LANE:.*]] = arith.andi %[[TID:.*]], %{{.*}} : i32
// CHECK: %[[WARP:.*]] = arith.shrui %[[TID]], %{{.*}} : i32
// CHECK: %[[C3:.*]] = arith.constant 3 : i32
// CHECK: %[[ROW:.*]] = arith.shrui %[[LANE]], %[[C3]] : i32
// CHECK: %[[C2:.*]] = arith.constant 2 : i32
// CHECK: %[[GROUP:.*]] = arith.shli %[[WARP]], %[[C2]] : i32
// CHECK: %[[W:.*]] = arith.xori %[[ROW]], %[[GROUP]] : i32
// CHECK: %[[WP:.*]] = applegpu.addptr %[[F32]], %[[W]] : !applegpu.ptr<f32, threadgroup>, i32
// CHECK: applegpu.store %[[SUM]], %[[WP]] : f32, !applegpu.ptr<f32, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: %[[LANE2:.*]] = arith.andi %{{.*}}, %{{.*}} : i32
// CHECK: %[[C3B:.*]] = arith.constant 3 : i32
// CHECK: %[[PART:.*]] = arith.andi %[[LANE2]], %[[C3B]] : i32
// CHECK: %[[C2B:.*]] = arith.constant 2 : i32
// CHECK: %[[COL:.*]] = arith.shli %[[PART]], %[[C2B]] : i32
// CHECK: %[[C3C:.*]] = arith.constant 3 : i32
// CHECK: %[[ROW2:.*]] = arith.shrui %[[LANE2]], %[[C3C]] : i32
// CHECK: %[[R:.*]] = arith.xori %[[COL]], %[[ROW2]] : i32
// CHECK: %[[RP:.*]] = applegpu.addptr %[[F32]], %[[R]] : !applegpu.ptr<f32, threadgroup>, i32
// CHECK: %[[X:.*]] = applegpu.load %[[RP]] : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK-NEXT: %[[TOTAL:.*]] = gpu.subgroup_reduce add %[[X]] cluster(size = 4) : (f32) -> f32
// CHECK-NEXT: applegpu.store %[[TOTAL]], %{{.*}} : f32, !applegpu.ptr<f32, device>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @row_sum_across_warps(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<4x128x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<4x128x!tt.ptr<f32>, #blocked>
    %sum = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<4x128xf32, #blocked>) -> tensor<4xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.store %qs, %sum : tensor<4x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return
  }
}

// -----

// An argmax over 4 SIMD-groups to scalars, with operands of two widths: each
// has its own part of the scratch buffer, the widest first (Triton's
// getScratchConfig), so the i32 indices are at byte 0 and the f16 values at
// byte 16, 24 bytes in all.
// CHECK-LABEL: gpu.func @argmax_across_warps
// CHECK: %[[BUF:.*]] = applegpu.threadgroup_alloc 24 : !applegpu.ptr<i8, threadgroup>
// CHECK-COUNT-10: gpu.shuffle xor
// CHECK: %[[C16:.*]] = arith.constant 16 : i32
// CHECK: %[[AT16:.*]] = applegpu.addptr %[[BUF]], %[[C16]] : !applegpu.ptr<i8, threadgroup>, i32
// CHECK: %[[VALUES:.*]] = applegpu.ptr_cast %[[AT16]] : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f16, threadgroup>
// CHECK: %[[INDICES:.*]] = applegpu.ptr_cast %[[BUF]] : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<i32, threadgroup>
// CHECK: %[[WV:.*]] = applegpu.addptr %[[VALUES]], %[[W:.*]] : !applegpu.ptr<f16, threadgroup>, i32
// CHECK: applegpu.store %{{.*}}, %[[WV]] : f16, !applegpu.ptr<f16, threadgroup>
// CHECK: %[[WI:.*]] = applegpu.addptr %[[INDICES]], %[[W]] : !applegpu.ptr<i32, threadgroup>, i32
// CHECK: applegpu.store %{{.*}}, %[[WI]] : i32, !applegpu.ptr<i32, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: applegpu.load %{{.*}} : !applegpu.ptr<f16, threadgroup> -> f16
// CHECK: applegpu.load %{{.*}} : !applegpu.ptr<i32, threadgroup> -> i32
// CHECK-COUNT-2: gpu.shuffle xor %{{.*}}, %{{.*}}, %{{.*}} : f16
// CHECK: %[[I:.*]] = arith.select %{{.*}}, %{{.*}}, %{{.*}} : i32
// CHECK-NEXT: applegpu.store %[[I]], %{{.*}} : i32, !applegpu.ptr<i32, device>
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @argmax_across_warps(%p: !tt.ptr<f16>, %q: !tt.ptr<i32>) {
    %ps = tt.splat %p : !tt.ptr<f16> -> tensor<128x!tt.ptr<f16>, #blocked>
    %x = tt.load %ps : tensor<128x!tt.ptr<f16>, #blocked>
    %i = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %max:2 = "tt.reduce"(%x, %i) <{axis = 0 : i32}> ({
    ^bb0(%v0: f16, %i0: i32, %v1: f16, %i1: i32):
      %gt = arith.cmpf ogt, %v1, %v0 : f16
      %v = arith.select %gt, %v1, %v0 : f16
      %j = arith.select %gt, %i1, %i0 : i32
      tt.reduce.return %v, %j : f16, i32
    }) : (tensor<128xf16, #blocked>, tensor<128xi32, #blocked>) -> (f16, i32)
    tt.store %q, %max#1 : !tt.ptr<i32>
    tt.return
  }
}

// -----

// Two reductions across SIMD-groups in a row, as in a softmax: they share
// the same 64 bytes of threadgroup memory, so the barrier Triton's
// ModuleMembarAnalysis places before the second (a ttg.barrier local)
// keeps it from writing there before every thread has read the first's
// partial maxima.
// CHECK-LABEL: gpu.func @row_max_then_sum
// CHECK: applegpu.threadgroup_alloc 64 : !applegpu.ptr<i8, threadgroup>
// CHECK: applegpu.load %{{.*}} : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK-NEXT: %[[MAX:.*]] = gpu.subgroup_reduce maxnumf %{{.*}} cluster(size = 4) : (f32) -> f32
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK-NEXT: arith.addf
// CHECK: applegpu.store %{{.*}}, %{{.*}} : f32, !applegpu.ptr<f32, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: applegpu.load %{{.*}} : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK-NEXT: %[[SUM:.*]] = gpu.subgroup_reduce add %{{.*}} cluster(size = 4) : (f32) -> f32
// CHECK-NEXT: applegpu.store %[[MAX]], %{{.*}} : f32, !applegpu.ptr<f32, device>
// CHECK-NEXT: applegpu.store %[[SUM]], %{{.*}} : f32, !applegpu.ptr<f32, device>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @row_max_then_sum(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>, %r: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<4x128x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<4x128x!tt.ptr<f32>, #blocked>
    %max = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<4x128xf32, #blocked>) -> tensor<4xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %sum = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<4x128xf32, #blocked>) -> tensor<4xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.store %qs, %max : tensor<4x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    %rs = tt.splat %r : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.store %rs, %sum : tensor<4x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return
  }
}

// -----

// One row per lane, its 16 elements over the 4 SIMD-groups. Every lane bit
// moves along the rows, so the SIMD-group bits swap places with lane bits 0
// and 1: each thread writes its sum at lane + 32 * SIMD-group in a 32x4
// tensor (512 bytes), reads position (lane & 3) * 32 + (lane & 28) +
// SIMD-group, and a gpu.subgroup_reduce over clusters of 4 lanes adds the
// row's four parts. The row's sum is then in the thread whose lane bits 2 to
// 4 and SIMD-group give the row, not in the result's layout (row = lane), so
// it moves through threadgroup memory once more, after a barrier, since this
// move writes where the first one read.
// CHECK-LABEL: gpu.func @row_sum_back_to_lanes
// CHECK: %[[BUF:.*]] = applegpu.threadgroup_alloc 512 : !applegpu.ptr<i8, threadgroup>
// CHECK: applegpu.store %{{.*}}, %{{.*}} : f32, !applegpu.ptr<f32, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: applegpu.load %{{.*}} : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK-NEXT: %[[SUM:.*]] = gpu.subgroup_reduce add %{{.*}} cluster(size = 4) : (f32) -> f32
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK-NEXT: %[[F32:.*]] = applegpu.ptr_cast %[[BUF]] : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f32, threadgroup>
// CHECK: %[[WP:.*]] = applegpu.addptr %[[F32]], %{{.*}} : !applegpu.ptr<f32, threadgroup>, i32
// CHECK-NEXT: applegpu.store %[[SUM]], %[[WP]] : f32, !applegpu.ptr<f32, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: %[[TID:.*]] = arith.index_cast %{{.*}} : index to i32
// CHECK: %[[LANE:.*]] = arith.andi %[[TID]], %{{.*}} : i32
// CHECK: %[[RP:.*]] = applegpu.addptr %[[F32]], %[[LANE]] : !applegpu.ptr<f32, threadgroup>, i32
// CHECK-NEXT: %[[ROW:.*]] = applegpu.load %[[RP]] : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK-NEXT: applegpu.store %[[ROW]], %{{.*}} : f32, !applegpu.ptr<f32, device>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @row_sum_back_to_lanes(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<32x16x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<32x16x!tt.ptr<f32>, #blocked>
    %sum = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<32x16xf32, #blocked>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.store %qs, %sum : tensor<32x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return
  }
}
