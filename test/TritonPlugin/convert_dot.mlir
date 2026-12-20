// convert-triton-to-applegpu: tt.dot in a #ttg.blocked layout, whose
// operands have that layout's #ttg.dot_op layouts. Each element of the
// result a thread holds is its accumulator element followed by one math.fma
// per k, k from 0 up, on the elements of a and b the thread holds itself.
// The operands are loaded in their dot_op layouts, so that each load is one
// register of an operand, in register order. Only the per-thread IR is
// checked.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

// One element per thread of a 4x8 result, K = 4: each thread holds row m of
// a in 4 registers, k = 0 to 3, and column n of b likewise.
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

// -----

// Two rows by two columns per thread of an 8x16 result, K = 2, with the
// layout Triton gives a 16x16 dot on one SIMD-group, and inputPrecision =
// tf32, the default of tl.dot, which FMA ignores. With order [1, 0] the
// registers go along the inner dimension first: the result's registers hold
// (m, n) = (0, 0), (0, 1), (1, 0), (1, 1) of the thread's block, a's hold
// (m, k) = (0, 0), (0, 1), (1, 0), (1, 1), and b's (k, n) likewise.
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

// -----

// A batched dot of f16, a 2x4x8 result with both batches in each thread's
// registers, K = 2: a's registers hold (batch, k) = (0, 0), (0, 1), (1, 0),
// (1, 1), b's likewise, and each batch of the result takes its own batch of
// a and b.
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
