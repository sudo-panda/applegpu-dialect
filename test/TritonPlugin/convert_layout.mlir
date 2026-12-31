// Checks how convert-triton-to-applegpu converts ttg.convert_layout. When
// each thread holds the same elements in both layouts, the conversion only
// picks them from other registers and takes no code. Otherwise every element
// goes through the kernel's threadgroup memory, also within one SIMD-group.
// Only the per-thread IR is checked.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

// Each thread holds the same two rows by two columns in both layouts, in
// another order: with order [1, 0] the first register bit moves along
// columns, with [0, 1] along rows. The stores take the loaded values in the
// new order.
#a = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#b = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @registers_reordered(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<256x2x!tt.ptr<f32>, #a>
    %x = tt.load %ps : tensor<256x2x!tt.ptr<f32>, #a>
    %y = ttg.convert_layout %x : tensor<256x2xf32, #a> -> tensor<256x2xf32, #b>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<256x2x!tt.ptr<f32>, #b>
    tt.store %qs, %y : tensor<256x2x!tt.ptr<f32>, #b>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @registers_reordered
// CHECK: %[[L0:.*]] = applegpu.load
// CHECK-NEXT: %[[L1:.*]] = applegpu.load
// CHECK-NEXT: %[[L2:.*]] = applegpu.load
// CHECK-NEXT: %[[L3:.*]] = applegpu.load
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L2]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L1]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L3]], %{{.*}} : f32
// CHECK-NEXT: gpu.return

// -----

// Layouts whose registers repeat elements (a zero basis): each register of #d
// takes a register of #s that holds the same element. In #s, registers 0 and
// 1 hold the first element and 2 and 3 the second; in #d, 0 and 2 the first.
// The layouts are #ttg.linear, because toLinearLayout drops the repeated
// registers of blocked and slice layouts on small shapes.
#s = #ttg.linear<{register = [[0], [1]], lane = [[2], [4], [8], [16], [32]], warp = [], block = []}>
#d = #ttg.linear<{register = [[1], [0]], lane = [[2], [4], [8], [16], [32]], warp = [], block = []}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @broadcast_registers(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #s>
    %x = tt.load %ps : tensor<64x!tt.ptr<f32>, #s>
    %y = ttg.convert_layout %x : tensor<64xf32, #s> -> tensor<64xf32, #d>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #d>
    tt.store %qs, %y : tensor<64x!tt.ptr<f32>, #d>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @broadcast_registers
// CHECK: %[[L0:.*]] = applegpu.load
// CHECK-NEXT: %[[L1:.*]] = applegpu.load
// CHECK-NEXT: %[[L2:.*]] = applegpu.load
// CHECK-NEXT: %[[L3:.*]] = applegpu.load
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L2]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L0]], %{{.*}} : f32
// CHECK-NEXT: applegpu.store %[[L2]], %{{.*}} : f32
// CHECK-NEXT: gpu.return

// -----

// Thread t holds element t of 64 in #s; in #d each lane l of both
// SIMD-groups holds elements 2l and 2l + 1. Each thread writes its element
// to threadgroup memory at its position, lane + 32 x SIMD-group (256 bytes
// for the tensor), and after a barrier reads positions 2l and 2l + 1.
#s = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#d = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @across_simdgroups(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #s>
    %x = tt.load %ps : tensor<64x!tt.ptr<f32>, #s>
    %y = ttg.convert_layout %x : tensor<64xf32, #s> -> tensor<64xf32, #d>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #d>
    tt.store %qs, %y : tensor<64x!tt.ptr<f32>, #d>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @across_simdgroups
// CHECK: %[[BUF:.*]] = applegpu.threadgroup_alloc 256 : !applegpu.ptr<i8, threadgroup>
// CHECK: %[[X:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> f32
// CHECK-NEXT: %[[F32:.*]] = applegpu.ptr_cast %[[BUF]] : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f32, threadgroup>
// CHECK: %[[LANE:.*]] = arith.andi %[[TID:.*]], %{{.*}} : i32
// CHECK: %[[WARP:.*]] = arith.shrui %[[TID]], %{{.*}} : i32
// CHECK: %[[C5:.*]] = arith.constant 5 : i32
// CHECK: %[[GROUP:.*]] = arith.shli %[[WARP]], %[[C5]] : i32
// CHECK: %[[W:.*]] = arith.xori %[[LANE]], %[[GROUP]] : i32
// CHECK: %[[WP:.*]] = applegpu.addptr %[[F32]], %[[W]] : !applegpu.ptr<f32, threadgroup>, i32
// CHECK: applegpu.store %[[X]], %[[WP]] : f32, !applegpu.ptr<f32, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: %[[LANE2:.*]] = arith.andi %{{.*}}, %{{.*}} : i32
// CHECK: %[[C1:.*]] = arith.constant 1 : i32
// CHECK: %[[R0:.*]] = arith.shli %[[LANE2]], %[[C1]] : i32
// CHECK: %[[C1B:.*]] = arith.constant 1 : i32
// CHECK: %[[R1:.*]] = arith.xori %[[R0]], %[[C1B]] : i32
// CHECK: %[[RP0:.*]] = applegpu.addptr %[[F32]], %[[R0]] : !applegpu.ptr<f32, threadgroup>, i32
// CHECK: %[[Y0:.*]] = applegpu.load %[[RP0]] : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK: %[[RP1:.*]] = applegpu.addptr %[[F32]], %[[R1]] : !applegpu.ptr<f32, threadgroup>, i32
// CHECK: %[[Y1:.*]] = applegpu.load %[[RP1]] : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK-NEXT: applegpu.store %[[Y0]], %{{.*}} : f32, !applegpu.ptr<f32, device>
// CHECK-NEXT: applegpu.store %[[Y1]], %{{.*}} : f32, !applegpu.ptr<f32, device>

// -----

// Lanes swap elements within one SIMD-group: lane l takes the element of the
// lane with l's bits reversed. The elements go through threadgroup memory
// too, 2 bytes each.
#s = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#r = #ttg.linear<{register = [], lane = [[16], [8], [4], [2], [1]], warp = [], block = []}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @within_simdgroup(%p: !tt.ptr<i16>, %q: !tt.ptr<i16>) {
    %ps = tt.splat %p : !tt.ptr<i16> -> tensor<32x!tt.ptr<i16>, #s>
    %x = tt.load %ps : tensor<32x!tt.ptr<i16>, #s>
    %y = ttg.convert_layout %x : tensor<32xi16, #s> -> tensor<32xi16, #r>
    %qs = tt.splat %q : !tt.ptr<i16> -> tensor<32x!tt.ptr<i16>, #r>
    tt.store %qs, %y : tensor<32x!tt.ptr<i16>, #r>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @within_simdgroup
// CHECK: %[[BUF:.*]] = applegpu.threadgroup_alloc 64 : !applegpu.ptr<i8, threadgroup>
// CHECK: applegpu.store %{{.*}}, %{{.*}} : i16, !applegpu.ptr<i16, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: applegpu.load %{{.*}} : !applegpu.ptr<i16, threadgroup> -> i16
// CHECK-NEXT: applegpu.store %{{.*}}, %{{.*}} : i16, !applegpu.ptr<i16, device>

// -----

// A dot's first operand, as apple-accelerate-matmul converts it: each thread
// writes its 8 elements of the 16x16 tile, and after a barrier reads its 4
// of the simdgroup_matrix fragments.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #apple_tt.simdgroup_mma<{warpsPerCTA = [2, 2]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @to_dot_operand(%p: !tt.ptr<f16>, %q: !tt.ptr<f16>) {
    %ps = tt.splat %p : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #blocked>
    %x = tt.load %ps : tensor<16x16x!tt.ptr<f16>, #blocked>
    %y = ttg.convert_layout %x : tensor<16x16xf16, #blocked> -> tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma}>>
    %qs = tt.splat %q : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 0, parent = #mma}>>
    tt.store %qs, %y : tensor<16x16x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 0, parent = #mma}>>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @to_dot_operand
// CHECK: applegpu.threadgroup_alloc 512 : !applegpu.ptr<i8, threadgroup>
// CHECK-COUNT-8: applegpu.store %{{.*}}, %{{.*}} : f16, !applegpu.ptr<f16, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK-COUNT-4: applegpu.load %{{.*}} : !applegpu.ptr<f16, threadgroup> -> f16
// CHECK-COUNT-4: applegpu.store %{{.*}}, %{{.*}} : f16, !applegpu.ptr<f16, device>
// CHECK-NEXT: gpu.return

// -----

// Two conversions in a row use the same threadgroup memory: Triton's
// ModuleMembarAnalysis puts a barrier between the first's reads and the
// second's writes.
#s = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#d = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @round_trip(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #s>
    %x = tt.load %ps : tensor<64x!tt.ptr<f32>, #s>
    %y = ttg.convert_layout %x : tensor<64xf32, #s> -> tensor<64xf32, #d>
    %z = ttg.convert_layout %y : tensor<64xf32, #d> -> tensor<64xf32, #s>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #s>
    tt.store %qs, %z : tensor<64x!tt.ptr<f32>, #s>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @round_trip
// CHECK: applegpu.threadgroup_alloc 256 : !applegpu.ptr<i8, threadgroup>
// CHECK: applegpu.store %{{.*}}, %{{.*}} : f32, !applegpu.ptr<f32, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK-COUNT-2: applegpu.load %{{.*}} : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK-COUNT-2: applegpu.store %{{.*}}, %{{.*}} : f32, !applegpu.ptr<f32, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: applegpu.load %{{.*}} : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK-NEXT: applegpu.store %{{.*}}, %{{.*}} : f32, !applegpu.ptr<f32, device>

// -----

// A tensor of pointers, as vLLM's _bincount_kernel converts it before an
// atomic. Each pointer goes through threadgroup memory as its 64-bit GPU
// address, 8 bytes, so 512 bytes for 64 pointers. In #s lane l holds
// elements 2l and 2l + 1, and writes their addresses at those positions. In
// #d it holds elements l and l + 32, and reads them from those positions.
#s = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @pointers(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>) {
    %offsets = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #s>
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #s>
    %pa = tt.addptr %ps, %offsets : tensor<64x!tt.ptr<i32>, #s>, tensor<64xi32, #s>
    %pb = ttg.convert_layout %pa : tensor<64x!tt.ptr<i32>, #s> -> tensor<64x!tt.ptr<i32>, #d>
    %x = tt.load %pb : tensor<64x!tt.ptr<i32>, #d>
    %qs = tt.splat %q : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #d>
    tt.store %qs, %x : tensor<64x!tt.ptr<i32>, #d>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @pointers
// CHECK: %[[BUF:.*]] = applegpu.threadgroup_alloc 512 : !applegpu.ptr<i8, threadgroup>
// CHECK: %[[P0:.*]] = applegpu.addptr %{{.*}}, %{{.*}} : !applegpu.ptr<i32, device>, i32
// CHECK-NEXT: %[[P1:.*]] = applegpu.addptr %{{.*}}, %{{.*}} : !applegpu.ptr<i32, device>, i32
// CHECK-NEXT: %[[A0:.*]] = applegpu.ptr_to_int %[[P0]] : !applegpu.ptr<i32, device> -> i64
// CHECK-NEXT: %[[A1:.*]] = applegpu.ptr_to_int %[[P1]] : !applegpu.ptr<i32, device> -> i64
// CHECK-NEXT: %[[I64:.*]] = applegpu.ptr_cast %[[BUF]] : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<i64, threadgroup>
// CHECK: %[[W0:.*]] = arith.shli %{{.*}}, %{{.*}} : i32
// CHECK: %[[W1:.*]] = arith.xori %[[W0]], %{{.*}} : i32
// CHECK-NEXT: %[[WP0:.*]] = applegpu.addptr %[[I64]], %[[W0]] : !applegpu.ptr<i64, threadgroup>, i32
// CHECK-NEXT: applegpu.store %[[A0]], %[[WP0]] : i64, !applegpu.ptr<i64, threadgroup>
// CHECK-NEXT: %[[WP1:.*]] = applegpu.addptr %[[I64]], %[[W1]] : !applegpu.ptr<i64, threadgroup>, i32
// CHECK-NEXT: applegpu.store %[[A1]], %[[WP1]] : i64, !applegpu.ptr<i64, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: %[[LANE:.*]] = arith.andi %{{.*}}, %{{.*}} : i32
// CHECK: %[[C32:.*]] = arith.constant 32 : i32
// CHECK-NEXT: %[[R1:.*]] = arith.xori %[[LANE]], %[[C32]] : i32
// CHECK-NEXT: %[[RP0:.*]] = applegpu.addptr %[[I64]], %[[LANE]] : !applegpu.ptr<i64, threadgroup>, i32
// CHECK-NEXT: %[[B0:.*]] = applegpu.load %[[RP0]] : !applegpu.ptr<i64, threadgroup> -> i64
// CHECK-NEXT: %[[RP1:.*]] = applegpu.addptr %[[I64]], %[[R1]] : !applegpu.ptr<i64, threadgroup>, i32
// CHECK-NEXT: %[[B1:.*]] = applegpu.load %[[RP1]] : !applegpu.ptr<i64, threadgroup> -> i64
// CHECK-NEXT: %[[Q0:.*]] = applegpu.int_to_ptr %[[B0]] : i64 -> !applegpu.ptr<i32, device>
// CHECK-NEXT: %[[Q1:.*]] = applegpu.int_to_ptr %[[B1]] : i64 -> !applegpu.ptr<i32, device>
// CHECK-NEXT: applegpu.load %[[Q0]] : !applegpu.ptr<i32, device> -> i32
// CHECK-NEXT: applegpu.load %[[Q1]] : !applegpu.ptr<i32, device> -> i32

// -----

// A tensor of i1, as vLLM's top-k and top-p kernel converts its masks. Each
// element goes through threadgroup memory as one byte, 0 or 1, so 64 bytes
// for 64 elements. A comparison with 0 gives the i1 back.
#s = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#d = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @bools(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>, %n: i32) {
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #s>
    %x = tt.load %ps : tensor<64x!tt.ptr<i32>, #s>
    %ns = tt.splat %n : i32 -> tensor<64xi32, #s>
    %m = arith.cmpi slt, %x, %ns : tensor<64xi32, #s>
    %y = ttg.convert_layout %m : tensor<64xi1, #s> -> tensor<64xi1, #d>
    %z = arith.extui %y : tensor<64xi1, #d> to tensor<64xi32, #d>
    %qs = tt.splat %q : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #d>
    tt.store %qs, %z : tensor<64x!tt.ptr<i32>, #d>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @bools
// CHECK: %[[BUF:.*]] = applegpu.threadgroup_alloc 64 : !applegpu.ptr<i8, threadgroup>
// CHECK: %[[M:.*]] = arith.cmpi slt
// CHECK-NEXT: %[[BYTE:.*]] = arith.extui %[[M]] : i1 to i8
// CHECK: applegpu.store %[[BYTE]], %{{.*}} : i8, !applegpu.ptr<i8, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: %[[Y0:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<i8, threadgroup> -> i8
// CHECK: %[[Y1:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<i8, threadgroup> -> i8
// CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i8
// CHECK-NEXT: %[[B0:.*]] = arith.cmpi ne, %[[Y0]], %[[C0]] : i8
// CHECK-NEXT: %[[B1:.*]] = arith.cmpi ne, %[[Y1]], %[[C0]] : i8
// CHECK-NEXT: arith.extui %[[B0]] : i1 to i32
// CHECK-NEXT: arith.extui %[[B1]] : i1 to i32
