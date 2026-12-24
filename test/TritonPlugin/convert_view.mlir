// Checks that convert-triton-to-applegpu converts tt.expand_dims,
// tt.broadcast and tt.reshape, which move no data, to registers the thread
// already holds. Each register of the result takes the source register, in
// the same thread, that holds the matching source element: at its
// coordinates without the new axis (expand_dims), at its coordinates with
// each dimension where the source has size 1 set to 0 (broadcast), or at the
// same row-major index (reshape). A reshape with allow_reorder, which permits
// any order, keeps the source's registers in their order instead. The source
// is loaded and the result stored one register at a time, so the stores show
// which loaded value each result register takes. Only the per-thread IR is
// checked.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

// The #ttg.slice source Triton's passes give tt.expand_dims: each thread
// holds rows 2t, 2t + 1, 2t + 8 and 2t + 9 of 16 (t = lane / 8) in both, in
// the same registers.
// CHECK-LABEL: gpu.func @expand_dims_slice
// CHECK: %[[L0:.*]] = applegpu.load
// CHECK-NEXT: %[[L1:.*]] = applegpu.load
// CHECK-NEXT: %[[L2:.*]] = applegpu.load
// CHECK-NEXT: %[[L3:.*]] = applegpu.load
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L1]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L2]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L3]], %{{.*}} : f32
// CHECK-NEXT: gpu.return
#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#rows = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @expand_dims_slice(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #rows>
    %x = tt.load %ps : tensor<16x!tt.ptr<f32>, #rows>
    %y = tt.expand_dims %x {axis = 1 : i32} : tensor<16xf32, #rows> -> tensor<16x1xf32, #blocked>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>, #blocked>
    tt.store %qs, %y : tensor<16x1x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// Along dim 1: each thread holds two rows of the 8x1 source, one register
// each, and two rows by two columns of the 8x16 result, in registers (row,
// column) = (0, 0), (0, 1), (1, 0), (1, 1). Both columns of a row take the
// row's one element.
// CHECK-LABEL: gpu.func @broadcast_dim1
// CHECK: %[[L0:.*]] = applegpu.load
// CHECK-NEXT: %[[L1:.*]] = applegpu.load
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L1]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L1]], %{{.*}} : f32
// CHECK-NEXT: gpu.return
#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @broadcast_dim1(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<8x1x!tt.ptr<f32>, #blocked>
    %y = tt.broadcast %x : tensor<8x1xf32, #blocked> -> tensor<8x16xf32, #blocked>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<8x16x!tt.ptr<f32>, #blocked>
    tt.store %qs, %y : tensor<8x16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// Along dim 0, in the same layout: each thread holds two columns of the 1x16
// source, and both rows of a column take the column's one element.
// CHECK-LABEL: gpu.func @broadcast_dim0
// CHECK: %[[L0:.*]] = applegpu.load
// CHECK-NEXT: %[[L1:.*]] = applegpu.load
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L1]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L1]], %{{.*}} : f32
// CHECK-NEXT: gpu.return
#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @broadcast_dim0(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<1x16x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<1x16x!tt.ptr<f32>, #blocked>
    %y = tt.broadcast %x : tensor<1x16xf32, #blocked> -> tensor<8x16xf32, #blocked>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<8x16x!tt.ptr<f32>, #blocked>
    tt.store %qs, %y : tensor<8x16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// The offsets of a 2-D tile, rows[:, None] * stride + cols[None, :], as a
// kernel with a runtime stride has them. Each thread holds rows R and R ^ 1
// and columns C and C ^ 1; its four offsets are row * stride + column for
// each pair, in the result's register order.
// CHECK-LABEL: gpu.func @offsets_2d
// CHECK-SAME: (%[[P:.*]]: !applegpu.ptr<i32, device>, %[[STRIDE:.*]]: i32)
// CHECK: %[[R1:.*]] = arith.xori %[[R0:.*]], %{{.*}} : i32
// CHECK: %[[C1:.*]] = arith.xori %[[C0:.*]], %{{.*}} : i32
// CHECK-NEXT: %[[M0:.*]] = arith.muli %[[R0]], %[[STRIDE]] : i32
// CHECK-NEXT: %[[M1:.*]] = arith.muli %[[R1]], %[[STRIDE]] : i32
// CHECK-NEXT: %[[A0:.*]] = arith.addi %[[M0]], %[[C0]] : i32
// CHECK-NEXT: %[[A1:.*]] = arith.addi %[[M0]], %[[C1]] : i32
// CHECK-NEXT: %[[A2:.*]] = arith.addi %[[M1]], %[[C0]] : i32
// CHECK-NEXT: %[[A3:.*]] = arith.addi %[[M1]], %[[C1]] : i32
// CHECK-NEXT: %[[Q0:.*]] = applegpu.addptr %[[P]], %[[A0]]
// CHECK-NEXT: %[[Q1:.*]] = applegpu.addptr %[[P]], %[[A1]]
// CHECK-NEXT: %[[Q2:.*]] = applegpu.addptr %[[P]], %[[A2]]
// CHECK-NEXT: %[[Q3:.*]] = applegpu.addptr %[[P]], %[[A3]]
// CHECK-NEXT: applegpu.store %[[A0]], %[[Q0]] : i32
// CHECK-NEXT: applegpu.store %[[A1]], %[[Q1]] : i32
// CHECK-NEXT: applegpu.store %[[A2]], %[[Q2]] : i32
// CHECK-NEXT: applegpu.store %[[A3]], %[[Q3]] : i32
// CHECK-NEXT: gpu.return
#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @offsets_2d(%p: !tt.ptr<i32>, %stride: i32) {
    %rows = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<8xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<8x1xi32, #blocked>
    %s = tt.splat %stride : i32 -> tensor<8x1xi32, #blocked>
    %rs = arith.muli %r, %s : tensor<8x1xi32, #blocked>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %rb = tt.broadcast %rs : tensor<8x1xi32, #blocked> -> tensor<8x16xi32, #blocked>
    %cb = tt.broadcast %c : tensor<1x16xi32, #blocked> -> tensor<8x16xi32, #blocked>
    %offs = arith.addi %rb, %cb : tensor<8x16xi32, #blocked>
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<8x16x!tt.ptr<i32>, #blocked>
    %ptrs = tt.addptr %ps, %offs : tensor<8x16x!tt.ptr<i32>, #blocked>, tensor<8x16xi32, #blocked>
    tt.store %ptrs, %offs : tensor<8x16x!tt.ptr<i32>, #blocked>
    tt.return
  }
}

// -----

// Registers that repeat an element: the #ttg.linear parent's first register
// bit has a zero basis, which the #ttg.slice drops, so the source has two
// registers, rows 2l and 2l + 1 (l the lane), and the result four, the first
// row twice, then the second twice: keeping the source's registers as they
// are would give the result two.
// CHECK-LABEL: gpu.func @expand_dims_linear
// CHECK: %[[L0:.*]] = applegpu.load
// CHECK-NEXT: %[[L1:.*]] = applegpu.load
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L1]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L1]], %{{.*}} : f32
// CHECK-NEXT: gpu.return
#linear = #ttg.linear<{register = [[0, 0], [1, 0]], lane = [[2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [], block = []}>
#rows = #ttg.slice<{dim = 1, parent = #linear}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @expand_dims_linear(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #rows>
    %x = tt.load %ps : tensor<64x!tt.ptr<f32>, #rows>
    %y = tt.expand_dims %x {axis = 1 : i32} : tensor<64xf32, #rows> -> tensor<64x1xf32, #linear>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<64x1x!tt.ptr<f32>, #linear>
    tt.store %qs, %y : tensor<64x1x!tt.ptr<f32>, #linear>
    tt.return
  }
}

// -----

// A reshape to the same type, with allow_reorder, as tl.max(x) makes it in
// vLLM's reduce_segments: 16 elements over 4 SIMD-groups, so each thread
// holds one element, which lanes 16 to 31 and the other SIMD-groups repeat.
// The thread's one register takes the source's.
// CHECK-LABEL: gpu.func @reshape_same_type
// CHECK: %[[L0:.*]] = applegpu.load
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: gpu.return
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @reshape_same_type(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<16x!tt.ptr<f32>, #blocked>
    %y = tt.reshape %x allow_reorder : tensor<16xf32, #blocked> -> tensor<16xf32, #blocked>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #blocked>
    tt.store %qs, %y : tensor<16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// A reshape from 128 to 32x4, without allow_reorder: thread t holds elements
// 4t to 4t + 3 of the source, and row t of the result, whose row-major
// indices are the same. Result register j (column j) takes source register j.
// CHECK-LABEL: gpu.func @reshape_1d_to_2d
// CHECK: %[[L0:.*]] = applegpu.load
// CHECK-NEXT: %[[L1:.*]] = applegpu.load
// CHECK-NEXT: %[[L2:.*]] = applegpu.load
// CHECK-NEXT: %[[L3:.*]] = applegpu.load
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L1]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L2]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L3]], %{{.*}} : f32
// CHECK-NEXT: gpu.return
#src = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#dst = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @reshape_1d_to_2d(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #src>
    %x = tt.load %ps : tensor<128x!tt.ptr<f32>, #src>
    %y = tt.reshape %x : tensor<128xf32, #src> -> tensor<32x4xf32, #dst>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<32x4x!tt.ptr<f32>, #dst>
    tt.store %qs, %y : tensor<32x4x!tt.ptr<f32>, #dst>
    tt.return
  }
}

// -----

// A reshape from 8x16 to 128 with allow_reorder, as tl.sum(x) and tl.max(x)
// make it for a 2-D x, in the 1-D layout Triton's passes give the result.
// Thread t holds row-major elements 4t to 4t + 3 of the source, but elements
// t, t + 32, t + 64 and t + 96 of the result. Result register j takes source
// register j, though their row-major indices differ.
// CHECK-LABEL: gpu.func @reshape_reorder
// CHECK: %[[L0:.*]] = applegpu.load
// CHECK-NEXT: %[[L1:.*]] = applegpu.load
// CHECK-NEXT: %[[L2:.*]] = applegpu.load
// CHECK-NEXT: %[[L3:.*]] = applegpu.load
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L1]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L2]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L3]], %{{.*}} : f32
// CHECK-NEXT: gpu.return
#src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @reshape_reorder(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<8x16x!tt.ptr<f32>, #src>
    %x = tt.load %ps : tensor<8x16x!tt.ptr<f32>, #src>
    %y = tt.reshape %x allow_reorder : tensor<8x16xf32, #src> -> tensor<128xf32, #dst>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #dst>
    tt.store %qs, %y : tensor<128x!tt.ptr<f32>, #dst>
    tt.return
  }
}
