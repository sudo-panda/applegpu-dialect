// convert-triton-to-applegpu: tt.reduce along an axis that lies within each
// thread or within each SIMD-group.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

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
// row, through shuffles with offsets 4, 2 and 1 (the lane bits that move
// along the row, from the highest, as Triton's LLVM lowering goes).
// CHECK-LABEL: gpu.func @row_sum_across_lanes
// CHECK: %[[S01:.*]] = arith.addf %{{.*}}, %{{.*}} : f32
// CHECK: %[[S23:.*]] = arith.addf %{{.*}}, %{{.*}} : f32
// CHECK: %[[S0:.*]] = arith.addf %[[S01]], %[[S23]] : f32
// CHECK: %[[C4:.*]] = arith.constant 4 : i32
// CHECK: %[[W:.*]] = arith.constant 32 : i32
// CHECK: %[[X4:.*]], %{{.*}} = gpu.shuffle xor %[[S0]], %[[C4]], %[[W]] : f32
// CHECK: %[[S1:.*]] = arith.addf %[[S0]], %[[X4]] : f32
// CHECK: %[[C2:.*]] = arith.constant 2 : i32
// CHECK: %[[X2:.*]], %{{.*}} = gpu.shuffle xor %[[S1]], %[[C2]], %{{.*}} : f32
// CHECK: %[[S2:.*]] = arith.addf %[[S1]], %[[X2]] : f32
// CHECK: %[[C1:.*]] = arith.constant 1 : i32
// CHECK: %[[X1:.*]], %{{.*}} = gpu.shuffle xor %[[S2]], %[[C1]], %{{.*}} : f32
// CHECK: %[[SUM:.*]] = arith.addf %[[S2]], %[[X1]] : f32
// CHECK-NOT: gpu.shuffle
// CHECK: applegpu.store %[[SUM]], %{{.*}} : f32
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
// operands: both are shuffled with the same offset before each combine.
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
