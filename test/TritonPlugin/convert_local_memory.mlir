// convert-triton-to-applegpu: ttg.local_alloc of a tensor and ttg.local_load.
// The buffer is a pointer into the kernel's threadgroup memory at the offset
// Triton's ModuleAllocation gives it; each thread stores the elements it
// holds there, each at its offset in the buffer's shared layout (swizzle
// included), once per element, and after the barrier Triton's
// ModuleMembarAnalysis puts in between, loads those of the result's layout.
// Only the per-thread IR is checked.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

// The first operand of a 16x16 f16 FMA dot on one SIMD-group, as Triton's
// reduce_data_duplication leaves it: a 512-byte buffer, row-major and not
// swizzled. Lane l of #blocked holds row l / 2, columns 8 (l % 2) to
// 8 (l % 2) + 7, so its registers go at 8 l xor 0 to 7. In the dot_op layout
// lane l holds rows 2 (l / 8) and 2 (l / 8) + 1 of each 8-row half, all 16
// columns: 64 elements, the first at 32 (l / 8), register 32 at row 8
// (xor 128).
// CHECK-LABEL: gpu.func @dot_operand
// CHECK: %[[MEM:.*]] = applegpu.threadgroup_alloc 512 : !applegpu.ptr<i8, threadgroup>
// CHECK: %[[X0:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f16, device> -> f16
// CHECK-NEXT: %[[X1:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f16, device> -> f16
// CHECK: %[[BUF:.*]] = applegpu.ptr_cast %[[MEM]] : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f16, threadgroup>
// CHECK: %[[LANE:.*]] = arith.andi %{{.*}}, %{{.*}} : i32
// CHECK: %[[C3:.*]] = arith.constant 3 : i32
// CHECK-NEXT: %[[W0:.*]] = arith.shli %[[LANE]], %[[C3]] : i32
// CHECK-NEXT: %[[C1:.*]] = arith.constant 1 : i32
// CHECK-NEXT: %[[W1:.*]] = arith.xori %[[W0]], %[[C1]] : i32
// CHECK: %[[WP0:.*]] = applegpu.addptr %[[BUF]], %[[W0]] : !applegpu.ptr<f16, threadgroup>, i32
// CHECK-NEXT: applegpu.store %[[X0]], %[[WP0]] : f16, !applegpu.ptr<f16, threadgroup>
// CHECK-NEXT: %[[WP1:.*]] = applegpu.addptr %[[BUF]], %[[W1]] : !applegpu.ptr<f16, threadgroup>, i32
// CHECK-NEXT: applegpu.store %[[X1]], %[[WP1]] : f16, !applegpu.ptr<f16, threadgroup>
// CHECK-COUNT-6: applegpu.store %{{.*}}, %{{.*}} : f16, !applegpu.ptr<f16, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: %[[LANE2:.*]] = arith.andi %{{.*}}, %{{.*}} : i32
// CHECK: %[[C3B:.*]] = arith.constant 3 : i32
// CHECK-NEXT: %[[ROWS:.*]] = arith.shrui %[[LANE2]], %[[C3B]] : i32
// CHECK-NEXT: %[[C5:.*]] = arith.constant 5 : i32
// CHECK-NEXT: %[[R0:.*]] = arith.shli %[[ROWS]], %[[C5]] : i32
// CHECK-NEXT: %[[C1B:.*]] = arith.constant 1 : i32
// CHECK-NEXT: %[[R1:.*]] = arith.xori %[[R0]], %[[C1B]] : i32
// CHECK: %[[C128:.*]] = arith.constant 128 : i32
// CHECK-NEXT: %{{.*}} = arith.xori %[[R0]], %[[C128]] : i32
// CHECK: %[[RP0:.*]] = applegpu.addptr %[[BUF]], %[[R0]] : !applegpu.ptr<f16, threadgroup>, i32
// CHECK-NEXT: applegpu.load %[[RP0]] : !applegpu.ptr<f16, threadgroup> -> f16
// CHECK-NEXT: %[[RP1:.*]] = applegpu.addptr %[[BUF]], %[[R1]] : !applegpu.ptr<f16, threadgroup>, i32
// CHECK-NEXT: applegpu.load %[[RP1]] : !applegpu.ptr<f16, threadgroup> -> f16
// CHECK-COUNT-62: applegpu.load %{{.*}} : !applegpu.ptr<f16, threadgroup> -> f16
// CHECK-COUNT-64: applegpu.store %{{.*}}, %{{.*}} : f16, !applegpu.ptr<f16, device>
// CHECK-NEXT: gpu.return
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 2], warpsPerCTA = [1, 1], order = [1, 0]}>
#parent = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #parent}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @dot_operand(%p: !tt.ptr<f16>, %q: !tt.ptr<f16>) {
    %ps = tt.splat %p : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #blocked>
    %x = tt.load %ps : tensor<16x16x!tt.ptr<f16>, #blocked>
    %m = ttg.local_alloc %x : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem>
    %y = ttg.local_load %m : !ttg.memdesc<16x16xf16, #shared, #smem> -> tensor<16x16xf16, #a>
    %qs = tt.splat %q : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #a>
    tt.store %qs, %y : tensor<16x16x!tt.ptr<f16>, #a>
    tt.return
  }
}

// -----

// A swizzled 8x8 buffer: vec = 2 and maxPhase = 4, so row r's pairs of
// columns are XORed with r % 4, and element (r, c) is at 8 r + (c xor
// 2 (r % 4)). Lane l holds row l / 4, columns 2 (l % 4) and 2 (l % 4) + 1.
// Lane bits 0 and 1 move along columns (2 and 4); bit 2 moves to row 1, at
// 8 xor 2 = 10; bit 3 to row 2, at 16 xor 4 = 20; bit 4 to row 4, at 32,
// whose phase is 0.
// CHECK-LABEL: gpu.func @swizzled
// CHECK: %[[LANE:.*]] = arith.andi %{{.*}}, %{{.*}} : i32
// CHECK: %[[COLS:.*]] = arith.shli %{{.*}}, %{{.*}} : i32
// CHECK: %[[BIT2:.*]] = arith.andi %{{.*}}, %{{.*}} : i32
// CHECK-NEXT: %[[C10:.*]] = arith.constant 10 : i32
// CHECK-NEXT: %[[ROW1:.*]] = arith.muli %[[BIT2]], %[[C10]] : i32
// CHECK-NEXT: %[[P1:.*]] = arith.xori %[[COLS]], %[[ROW1]] : i32
// CHECK: %[[BIT3:.*]] = arith.andi %{{.*}}, %{{.*}} : i32
// CHECK-NEXT: %[[C20:.*]] = arith.constant 20 : i32
// CHECK-NEXT: %[[ROW2:.*]] = arith.muli %[[BIT3]], %[[C20]] : i32
// CHECK-NEXT: %[[P2:.*]] = arith.xori %[[P1]], %[[ROW2]] : i32
// CHECK: %[[C5:.*]] = arith.constant 5 : i32
// CHECK-NEXT: %[[ROW4:.*]] = arith.shli %{{.*}}, %[[C5]] : i32
// CHECK-NEXT: %[[W0:.*]] = arith.xori %[[P2]], %[[ROW4]] : i32
// CHECK: applegpu.addptr %{{.*}}, %[[W0]] : !applegpu.ptr<f32, threadgroup>, i32
// CHECK-NEXT: applegpu.store
// CHECK-NEXT: applegpu.addptr
// CHECK-NEXT: applegpu.store
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK-COUNT-2: applegpu.load %{{.*}} : !applegpu.ptr<f32, threadgroup> -> f32
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 2, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @swizzled(%p: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<8x8x!tt.ptr<f32>, #blocked>
    %m = ttg.local_alloc %x : (tensor<8x8xf32, #blocked>) -> !ttg.memdesc<8x8xf32, #shared, #smem>
    %y = ttg.local_load %m : !ttg.memdesc<8x8xf32, #shared, #smem> -> tensor<8x8xf32, #blocked>
    tt.store %ps, %y : tensor<8x8x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// Registers whose basis is zero repeat an element. In #s registers 0 and 1
// hold element 2l of lane l and 2 and 3 element 2l + 1, so each thread
// stores registers 0 and 2 only. In #d registers 0 and 2 hold element 2l
// and 1 and 3 element 2l + 1, so each thread loads two elements and uses
// each twice.
// CHECK-LABEL: gpu.func @repeated_registers
// CHECK: %[[X0:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> f32
// CHECK-NEXT: %[[X1:.*]] = applegpu.load
// CHECK-NEXT: %[[X2:.*]] = applegpu.load
// CHECK-NEXT: %[[X3:.*]] = applegpu.load
// CHECK: applegpu.store %[[X0]], %{{.*}} : f32, !applegpu.ptr<f32, threadgroup>
// CHECK-NEXT: applegpu.addptr
// CHECK-NEXT: applegpu.store %[[X2]], %{{.*}} : f32, !applegpu.ptr<f32, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: %[[Y0:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK-NEXT: applegpu.addptr
// CHECK-NEXT: %[[Y1:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK-NEXT: applegpu.store %[[Y0]], %{{.*}} : f32, !applegpu.ptr<f32, device>
// CHECK-NEXT: applegpu.store %[[Y1]], %{{.*}} : f32, !applegpu.ptr<f32, device>
// CHECK-NEXT: applegpu.store %[[Y0]], %{{.*}} : f32, !applegpu.ptr<f32, device>
// CHECK-NEXT: applegpu.store %[[Y1]], %{{.*}} : f32, !applegpu.ptr<f32, device>
// CHECK-NEXT: gpu.return
#s = #ttg.linear<{register = [[0], [1]], lane = [[2], [4], [8], [16], [32]], warp = [], block = []}>
#d = #ttg.linear<{register = [[1], [0]], lane = [[2], [4], [8], [16], [32]], warp = [], block = []}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @repeated_registers(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #s>
    %x = tt.load %ps : tensor<64x!tt.ptr<f32>, #s>
    %m = ttg.local_alloc %x : (tensor<64xf32, #s>) -> !ttg.memdesc<64xf32, #shared, #smem>
    %y = ttg.local_load %m : !ttg.memdesc<64xf32, #shared, #smem> -> tensor<64xf32, #d>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #d>
    tt.store %qs, %y : tensor<64x!tt.ptr<f32>, #d>
    tt.return
  }
}

// -----

// Two buffers in use at once: 256 bytes of f32 at offset 0 and 128 bytes of
// i16 after them, at 256, in 384 bytes of threadgroup memory. One barrier
// orders both buffers' stores before the loads.
// CHECK-LABEL: gpu.func @two_buffers
// CHECK: %[[MEM:.*]] = applegpu.threadgroup_alloc 384 : !applegpu.ptr<i8, threadgroup>
// CHECK: %[[A:.*]] = applegpu.ptr_cast %[[MEM]] : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f32, threadgroup>
// CHECK-COUNT-2: applegpu.store %{{.*}}, %{{.*}} : f32, !applegpu.ptr<f32, threadgroup>
// CHECK-NEXT: %[[C256:.*]] = arith.constant 256 : i32
// CHECK-NEXT: %[[AT:.*]] = applegpu.addptr %[[MEM]], %[[C256]] : !applegpu.ptr<i8, threadgroup>, i32
// CHECK-NEXT: %[[B:.*]] = applegpu.ptr_cast %[[AT]] : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<i16, threadgroup>
// CHECK-COUNT-2: applegpu.store %{{.*}}, %{{.*}} : i16, !applegpu.ptr<i16, threadgroup>
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK: applegpu.addptr %[[A]], %{{.*}} : !applegpu.ptr<f32, threadgroup>, i32
// CHECK-NEXT: applegpu.load %{{.*}} : !applegpu.ptr<f32, threadgroup> -> f32
// CHECK: applegpu.addptr %[[B]], %{{.*}} : !applegpu.ptr<i16, threadgroup>, i32
// CHECK-NEXT: applegpu.load %{{.*}} : !applegpu.ptr<i16, threadgroup> -> i16
// CHECK-NOT: gpu.barrier
// CHECK: gpu.return
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @two_buffers(%p: !tt.ptr<f32>, %q: !tt.ptr<i16>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<64x!tt.ptr<f32>, #blocked>
    %qs = tt.splat %q : !tt.ptr<i16> -> tensor<64x!tt.ptr<i16>, #blocked>
    %y = tt.load %qs : tensor<64x!tt.ptr<i16>, #blocked>
    %a = ttg.local_alloc %x : (tensor<64xf32, #blocked>) -> !ttg.memdesc<64xf32, #shared, #smem>
    %b = ttg.local_alloc %y : (tensor<64xi16, #blocked>) -> !ttg.memdesc<64xi16, #shared, #smem>
    %u = ttg.local_load %a : !ttg.memdesc<64xf32, #shared, #smem> -> tensor<64xf32, #blocked>
    %v = ttg.local_load %b : !ttg.memdesc<64xi16, #shared, #smem> -> tensor<64xi16, #blocked>
    tt.store %ps, %u : tensor<64x!tt.ptr<f32>, #blocked>
    tt.store %qs, %v : tensor<64x!tt.ptr<i16>, #blocked>
    tt.return
  }
}
