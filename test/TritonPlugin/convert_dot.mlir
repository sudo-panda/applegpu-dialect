// Checks how convert-triton-to-applegpu converts tt.dot. The operands load in
// their #ttg.dot_op layouts, one register per load, in register order. Both
// layouts add the products to the accumulator for k from 0 up: #ttg.blocked
// with one math.fma per k, #apple_tt.simdgroup_mma with one product of 8x8
// fragments per 8 of K. A fragment holds 2 registers of each thread.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

// #ttg.blocked (FMA): each result element adds a[m][k] * b[k][n], from
// registers of the same thread. One element per thread of a 4x8 result,
// K = 4: each thread holds row m of a in 4 registers, k = 0 to 3, and column
// n of b likewise.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @one_element(%pa: !tt.ptr<f32>, %pb: !tt.ptr<f32>, %pc: !tt.ptr<f32>) {
    %as = tt.splat %pa : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>, #a>
    %a = tt.load %as : tensor<4x4x!tt.ptr<f32>, #a>
    %bs = tt.splat %pb : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>, #b>
    %b = tt.load %bs : tensor<4x8x!tt.ptr<f32>, #b>
    %cs = tt.splat %pc : !tt.ptr<f32> -> tensor<4x8x!tt.ptr<f32>, #blocked>
    %c = tt.load %cs : tensor<4x8x!tt.ptr<f32>, #blocked>
    %d = tt.dot %a, %b, %c : tensor<4x4xf32, #a> * tensor<4x8xf32, #b> -> tensor<4x8xf32, #blocked>
    tt.store %cs, %d : tensor<4x8x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @one_element
// CHECK: %[[A0:.*]] = applegpu.load
// CHECK-NEXT: %[[A1:.*]] = applegpu.load
// CHECK-NEXT: %[[A2:.*]] = applegpu.load
// CHECK-NEXT: %[[A3:.*]] = applegpu.load
// CHECK: %[[B0:.*]] = applegpu.load
// CHECK-NEXT: %[[B1:.*]] = applegpu.load
// CHECK-NEXT: %[[B2:.*]] = applegpu.load
// CHECK-NEXT: %[[B3:.*]] = applegpu.load
// CHECK: %[[C:.*]] = applegpu.load
// CHECK-NEXT: %[[D0:.*]] = math.fma %[[A0]], %[[B0]], %[[C]] : f32
// CHECK-NEXT: %[[D1:.*]] = math.fma %[[A1]], %[[B1]], %[[D0]] : f32
// CHECK-NEXT: %[[D2:.*]] = math.fma %[[A2]], %[[B2]], %[[D1]] : f32
// CHECK-NEXT: %[[D3:.*]] = math.fma %[[A3]], %[[B3]], %[[D2]] : f32
// CHECK-NEXT: applegpu.store %[[D3]], %{{.*}} : f32
// CHECK-NEXT: gpu.return

// -----

// Two rows by two columns per thread of an 8x16 result, K = 2, in the layout
// Triton gives a 16x16 dot on one SIMD-group. FMA ignores inputPrecision =
// tf32, tl.dot's default. Order [1, 0] puts the inner dimension first, so the
// registers hold (0, 0), (0, 1), (1, 0), (1, 1) of the thread's block: (m, n)
// in the result, (m, k) in a and (k, n) in b.
#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @two_by_two(%pa: !tt.ptr<f32>, %pb: !tt.ptr<f32>, %pc: !tt.ptr<f32>) {
    %as = tt.splat %pa : !tt.ptr<f32> -> tensor<8x2x!tt.ptr<f32>, #a>
    %a = tt.load %as : tensor<8x2x!tt.ptr<f32>, #a>
    %bs = tt.splat %pb : !tt.ptr<f32> -> tensor<2x16x!tt.ptr<f32>, #b>
    %b = tt.load %bs : tensor<2x16x!tt.ptr<f32>, #b>
    %cs = tt.splat %pc : !tt.ptr<f32> -> tensor<8x16x!tt.ptr<f32>, #blocked>
    %c = tt.load %cs : tensor<8x16x!tt.ptr<f32>, #blocked>
    %d = tt.dot %a, %b, %c, inputPrecision = tf32 : tensor<8x2xf32, #a> * tensor<2x16xf32, #b> -> tensor<8x16xf32, #blocked>
    tt.store %cs, %d : tensor<8x16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @two_by_two
// CHECK: %[[A0:.*]] = applegpu.load
// CHECK-NEXT: %[[A1:.*]] = applegpu.load
// CHECK-NEXT: %[[A2:.*]] = applegpu.load
// CHECK-NEXT: %[[A3:.*]] = applegpu.load
// CHECK: %[[B0:.*]] = applegpu.load
// CHECK-NEXT: %[[B1:.*]] = applegpu.load
// CHECK-NEXT: %[[B2:.*]] = applegpu.load
// CHECK-NEXT: %[[B3:.*]] = applegpu.load
// CHECK: %[[C0:.*]] = applegpu.load
// CHECK-NEXT: %[[C1:.*]] = applegpu.load
// CHECK-NEXT: %[[C2:.*]] = applegpu.load
// CHECK-NEXT: %[[C3:.*]] = applegpu.load
// CHECK-NEXT: %[[P0:.*]] = math.fma %[[A0]], %[[B0]], %[[C0]] : f32
// CHECK-NEXT: %[[D0:.*]] = math.fma %[[A1]], %[[B2]], %[[P0]] : f32
// CHECK-NEXT: %[[P1:.*]] = math.fma %[[A0]], %[[B1]], %[[C1]] : f32
// CHECK-NEXT: %[[D1:.*]] = math.fma %[[A1]], %[[B3]], %[[P1]] : f32
// CHECK-NEXT: %[[P2:.*]] = math.fma %[[A2]], %[[B0]], %[[C2]] : f32
// CHECK-NEXT: %[[D2:.*]] = math.fma %[[A3]], %[[B2]], %[[P2]] : f32
// CHECK-NEXT: %[[P3:.*]] = math.fma %[[A2]], %[[B1]], %[[C3]] : f32
// CHECK-NEXT: %[[D3:.*]] = math.fma %[[A3]], %[[B3]], %[[P3]] : f32
// CHECK-NEXT: applegpu.store %[[D0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[D1]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[D2]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[D3]], %{{.*}} : f32
// CHECK-NEXT: gpu.return

// -----

// A batched dot of f16, a 2x4x8 result with both batches in each thread's
// registers, K = 2: a's registers hold (batch, k) = (0, 0), (0, 1), (1, 0),
// (1, 1), b's likewise, and each batch of the result takes its own batch of
// a and b.
#blocked = #ttg.blocked<{sizePerThread = [2, 1, 1], threadsPerWarp = [1, 4, 8], warpsPerCTA = [1, 1, 1], order = [2, 1, 0]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @batched(%pa: !tt.ptr<f16>, %pb: !tt.ptr<f16>, %pc: !tt.ptr<f16>) {
    %as = tt.splat %pa : !tt.ptr<f16> -> tensor<2x4x2x!tt.ptr<f16>, #a>
    %a = tt.load %as : tensor<2x4x2x!tt.ptr<f16>, #a>
    %bs = tt.splat %pb : !tt.ptr<f16> -> tensor<2x2x8x!tt.ptr<f16>, #b>
    %b = tt.load %bs : tensor<2x2x8x!tt.ptr<f16>, #b>
    %cs = tt.splat %pc : !tt.ptr<f16> -> tensor<2x4x8x!tt.ptr<f16>, #blocked>
    %c = tt.load %cs : tensor<2x4x8x!tt.ptr<f16>, #blocked>
    %d = tt.dot %a, %b, %c : tensor<2x4x2xf16, #a> * tensor<2x2x8xf16, #b> -> tensor<2x4x8xf16, #blocked>
    tt.store %cs, %d : tensor<2x4x8x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @batched
// CHECK: %[[A0:.*]] = applegpu.load
// CHECK-NEXT: %[[A1:.*]] = applegpu.load
// CHECK-NEXT: %[[A2:.*]] = applegpu.load
// CHECK-NEXT: %[[A3:.*]] = applegpu.load
// CHECK: %[[B0:.*]] = applegpu.load
// CHECK-NEXT: %[[B1:.*]] = applegpu.load
// CHECK-NEXT: %[[B2:.*]] = applegpu.load
// CHECK-NEXT: %[[B3:.*]] = applegpu.load
// CHECK: %[[C0:.*]] = applegpu.load
// CHECK-NEXT: %[[C1:.*]] = applegpu.load
// CHECK-NEXT: %[[P0:.*]] = math.fma %[[A0]], %[[B0]], %[[C0]] : f16
// CHECK-NEXT: %[[D0:.*]] = math.fma %[[A1]], %[[B1]], %[[P0]] : f16
// CHECK-NEXT: %[[P1:.*]] = math.fma %[[A2]], %[[B2]], %[[C1]] : f16
// CHECK-NEXT: %[[D1:.*]] = math.fma %[[A3]], %[[B3]], %[[P1]] : f16
// CHECK-NEXT: applegpu.store %[[D0]], %{{.*}} : f16
// CHECK-NEXT: applegpu.store %[[D1]], %{{.*}} : f16
// CHECK-NEXT: gpu.return

// -----

// f16 into f32 on one SIMD-group, an 8x16 result and K = 16: 2 fragments of
// the result and 2 of K. Operands repeat their fragment along K first: a's
// registers 0-1 and 2-3 hold the fragments at (0,0) and (0,8), c's likewise,
// and b's 0-1, 2-3, 4-5 and 6-7 those at (0,0), (8,0), (0,8) and (8,8). The
// fragments are built a's, b's, then c's, each in order of their corner.
#mma = #apple_tt.simdgroup_mma<{warpsPerCTA = [1, 1]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @f16_into_f32(%pa: !tt.ptr<f16>, %pb: !tt.ptr<f16>, %pc: !tt.ptr<f32>) {
    %as = tt.splat %pa : !tt.ptr<f16> -> tensor<8x16x!tt.ptr<f16>, #a>
    %a = tt.load %as : tensor<8x16x!tt.ptr<f16>, #a>
    %bs = tt.splat %pb : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #b>
    %b = tt.load %bs : tensor<16x16x!tt.ptr<f16>, #b>
    %cs = tt.splat %pc : !tt.ptr<f32> -> tensor<8x16x!tt.ptr<f32>, #mma>
    %c = tt.load %cs : tensor<8x16x!tt.ptr<f32>, #mma>
    %d = tt.dot %a, %b, %c : tensor<8x16xf16, #a> * tensor<16x16xf16, #b> -> tensor<8x16xf32, #mma>
    tt.store %cs, %d : tensor<8x16x!tt.ptr<f32>, #mma>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @f16_into_f32
// CHECK: %[[A0:.*]] = applegpu.load
// CHECK-NEXT: %[[A1:.*]] = applegpu.load
// CHECK-NEXT: %[[A2:.*]] = applegpu.load
// CHECK-NEXT: %[[A3:.*]] = applegpu.load
// CHECK: %[[B0:.*]] = applegpu.load
// CHECK-NEXT: %[[B1:.*]] = applegpu.load
// CHECK-NEXT: %[[B2:.*]] = applegpu.load
// CHECK-NEXT: %[[B3:.*]] = applegpu.load
// CHECK-NEXT: %[[B4:.*]] = applegpu.load
// CHECK-NEXT: %[[B5:.*]] = applegpu.load
// CHECK-NEXT: %[[B6:.*]] = applegpu.load
// CHECK-NEXT: %[[B7:.*]] = applegpu.load
// CHECK: %[[C0:.*]] = applegpu.load
// CHECK-NEXT: %[[C1:.*]] = applegpu.load
// CHECK-NEXT: %[[C2:.*]] = applegpu.load
// CHECK-NEXT: %[[C3:.*]] = applegpu.load
// CHECK-NEXT: %[[V:.*]] = vector.from_elements %[[A0]], %[[A1]] : vector<2xf16>
// CHECK-NEXT: %[[A_0_0:.*]] = applegpu.from_thread_elements %[[V]] : vector<2xf16> -> !applegpu.simdgroup_matrix<8x8xf16>
// CHECK-NEXT: %[[V:.*]] = vector.from_elements %[[A2]], %[[A3]] : vector<2xf16>
// CHECK-NEXT: %[[A_0_8:.*]] = applegpu.from_thread_elements %[[V]]
// CHECK-NEXT: %[[V:.*]] = vector.from_elements %[[B0]], %[[B1]] : vector<2xf16>
// CHECK-NEXT: %[[B_0_0:.*]] = applegpu.from_thread_elements %[[V]]
// CHECK-NEXT: %[[V:.*]] = vector.from_elements %[[B4]], %[[B5]] : vector<2xf16>
// CHECK-NEXT: %[[B_0_8:.*]] = applegpu.from_thread_elements %[[V]]
// CHECK-NEXT: %[[V:.*]] = vector.from_elements %[[B2]], %[[B3]] : vector<2xf16>
// CHECK-NEXT: %[[B_8_0:.*]] = applegpu.from_thread_elements %[[V]]
// CHECK-NEXT: %[[V:.*]] = vector.from_elements %[[B6]], %[[B7]] : vector<2xf16>
// CHECK-NEXT: %[[B_8_8:.*]] = applegpu.from_thread_elements %[[V]]
// CHECK-NEXT: %[[V:.*]] = vector.from_elements %[[C0]], %[[C1]] : vector<2xf32>
// CHECK-NEXT: %[[C_0_0:.*]] = applegpu.from_thread_elements %[[V]] : vector<2xf32> -> !applegpu.simdgroup_matrix<8x8xf32>
// CHECK-NEXT: %[[V:.*]] = vector.from_elements %[[C2]], %[[C3]] : vector<2xf32>
// CHECK-NEXT: %[[C_0_8:.*]] = applegpu.from_thread_elements %[[V]]
// CHECK-NEXT: %[[P:.*]] = applegpu.simdgroup_multiply_accumulate %[[A_0_0]], %[[B_0_0]], %[[C_0_0]] : !applegpu.simdgroup_matrix<8x8xf16>, !applegpu.simdgroup_matrix<8x8xf16> -> !applegpu.simdgroup_matrix<8x8xf32>
// CHECK-NEXT: %[[D:.*]] = applegpu.simdgroup_multiply_accumulate %[[A_0_8]], %[[B_8_0]], %[[P]]
// CHECK-NEXT: %[[E:.*]] = applegpu.thread_elements %[[D]] : !applegpu.simdgroup_matrix<8x8xf32> -> vector<2xf32>
// CHECK-NEXT: %[[D0:.*]] = vector.extract %[[E]][0] : f32 from vector<2xf32>
// CHECK-NEXT: %[[D1:.*]] = vector.extract %[[E]][1] : f32 from vector<2xf32>
// CHECK-NEXT: %[[P:.*]] = applegpu.simdgroup_multiply_accumulate %[[A_0_0]], %[[B_0_8]], %[[C_0_8]]
// CHECK-NEXT: %[[D:.*]] = applegpu.simdgroup_multiply_accumulate %[[A_0_8]], %[[B_8_8]], %[[P]]
// CHECK-NEXT: %[[E:.*]] = applegpu.thread_elements %[[D]]
// CHECK-NEXT: %[[D2:.*]] = vector.extract %[[E]][0]
// CHECK-NEXT: %[[D3:.*]] = vector.extract %[[E]][1]
// CHECK-NEXT: applegpu.store %[[D0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[D1]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[D2]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[D3]], %{{.*}} : f32
// CHECK-NEXT: gpu.return

// -----

// bf16 operands into f32, one fragment each: a bf16 matrix type and a
// bf16 x bf16 -> f32 product.
#mma = #apple_tt.simdgroup_mma<{warpsPerCTA = [1, 1]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @bf16_into_f32(%pa: !tt.ptr<bf16>, %pb: !tt.ptr<bf16>, %pc: !tt.ptr<f32>) {
    %as = tt.splat %pa : !tt.ptr<bf16> -> tensor<8x8x!tt.ptr<bf16>, #a>
    %a = tt.load %as : tensor<8x8x!tt.ptr<bf16>, #a>
    %bs = tt.splat %pb : !tt.ptr<bf16> -> tensor<8x8x!tt.ptr<bf16>, #b>
    %b = tt.load %bs : tensor<8x8x!tt.ptr<bf16>, #b>
    %cs = tt.splat %pc : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>, #mma>
    %c = tt.load %cs : tensor<8x8x!tt.ptr<f32>, #mma>
    %d = tt.dot %a, %b, %c : tensor<8x8xbf16, #a> * tensor<8x8xbf16, #b> -> tensor<8x8xf32, #mma>
    tt.store %cs, %d : tensor<8x8x!tt.ptr<f32>, #mma>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @bf16_into_f32
// CHECK: vector.from_elements {{.*}} : vector<2xbf16>
// CHECK-NEXT: %[[A:.*]] = applegpu.from_thread_elements %{{.*}} : vector<2xbf16> -> !applegpu.simdgroup_matrix<8x8xbf16>
// CHECK-NEXT: vector.from_elements {{.*}} : vector<2xbf16>
// CHECK-NEXT: %[[B:.*]] = applegpu.from_thread_elements
// CHECK-NEXT: vector.from_elements {{.*}} : vector<2xf32>
// CHECK-NEXT: %[[C:.*]] = applegpu.from_thread_elements
// CHECK-NEXT: applegpu.simdgroup_multiply_accumulate %[[A]], %[[B]], %[[C]] : !applegpu.simdgroup_matrix<8x8xbf16>, !applegpu.simdgroup_matrix<8x8xbf16> -> !applegpu.simdgroup_matrix<8x8xf32>

// -----

// f32 operands on 2 SIMD-groups along M. Each SIMD-group holds its own
// fragment of a and of the result, and both hold all of b, so each thread
// multiplies exactly once. inputPrecision = tf32, tl.dot's default, is
// ignored, because simdgroup_matrix multiplies f32 in full.
#mma = #apple_tt.simdgroup_mma<{warpsPerCTA = [2, 1]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma}>
module attributes {"ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @f32_two_simdgroups(%pa: !tt.ptr<f32>, %pb: !tt.ptr<f32>, %pc: !tt.ptr<f32>) {
    %as = tt.splat %pa : !tt.ptr<f32> -> tensor<16x8x!tt.ptr<f32>, #a>
    %a = tt.load %as : tensor<16x8x!tt.ptr<f32>, #a>
    %bs = tt.splat %pb : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>, #b>
    %b = tt.load %bs : tensor<8x8x!tt.ptr<f32>, #b>
    %cs = tt.splat %pc : !tt.ptr<f32> -> tensor<16x8x!tt.ptr<f32>, #mma>
    %c = tt.load %cs : tensor<16x8x!tt.ptr<f32>, #mma>
    %d = tt.dot %a, %b, %c, inputPrecision = tf32 : tensor<16x8xf32, #a> * tensor<8x8xf32, #b> -> tensor<16x8xf32, #mma>
    tt.store %cs, %d : tensor<16x8x!tt.ptr<f32>, #mma>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @f32_two_simdgroups
// CHECK: applegpu.simdgroup_multiply_accumulate %{{.*}}, %{{.*}}, %{{.*}} : !applegpu.simdgroup_matrix<8x8xf32>, !applegpu.simdgroup_matrix<8x8xf32> -> !applegpu.simdgroup_matrix<8x8xf32>
// CHECK-NOT: simdgroup_multiply_accumulate
// CHECK: gpu.return
