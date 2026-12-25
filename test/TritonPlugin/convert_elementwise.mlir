// Checks how convert-triton-to-applegpu converts tt.splat, tensor constants
// of one value, and elementwise arith and math on tensors. Each thread gets
// one scalar op for each element it holds, in register order.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

// Vector add's offsets and mask: each of the 4 elements a thread holds is
// the program's start plus the element's index, compared with n. A splat
// is its scalar, so the start and n are used directly.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @offsets_and_mask(%n: i32) {
    %c512 = arith.constant 512 : i32
    %pid = tt.get_program_id x : i32
    %start = arith.muli %pid, %c512 : i32
    %range = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %starts = tt.splat %start : i32 -> tensor<512xi32, #blocked>
    %offsets = arith.addi %starts, %range : tensor<512xi32, #blocked>
    %ns = tt.splat %n : i32 -> tensor<512xi32, #blocked>
    %mask = arith.cmpi slt, %offsets, %ns : tensor<512xi32, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @offsets_and_mask
// CHECK-SAME: (%[[N:.*]]: i32)
// CHECK: %[[START:.*]] = arith.muli
// CHECK: %[[E0:.*]] = arith.xori %{{.*}}, %{{.*}} : i32
// CHECK: %[[E1:.*]] = arith.xori %[[E0]], %{{.*}} : i32
// CHECK: %[[E2:.*]] = arith.xori %[[E0]], %{{.*}} : i32
// CHECK: %[[E3:.*]] = arith.xori %[[E0]], %{{.*}} : i32
// CHECK: %[[O0:.*]] = arith.addi %[[START]], %[[E0]] : i32
// CHECK: %[[O1:.*]] = arith.addi %[[START]], %[[E1]] : i32
// CHECK: %[[O2:.*]] = arith.addi %[[START]], %[[E2]] : i32
// CHECK: %[[O3:.*]] = arith.addi %[[START]], %[[E3]] : i32
// CHECK: arith.cmpi slt, %[[O0]], %[[N]] : i32
// CHECK: arith.cmpi slt, %[[O1]], %[[N]] : i32
// CHECK: arith.cmpi slt, %[[O2]], %[[N]] : i32
// CHECK: arith.cmpi slt, %[[O3]], %[[N]] : i32
// CHECK-NEXT: gpu.return

// -----

// Two elements per thread. Each element's op keeps the attributes (the
// predicate, fastmath) and gets the element type (i32 -> f32 for the cast).
// The scalar condition of the last select is used for both elements.
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @attributes_and_scalars(%a: f32, %c: i1) {
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %f = arith.sitofp %range : tensor<256xi32, #blocked> to tensor<256xf32, #blocked>
    %as = tt.splat %a : f32 -> tensor<256xf32, #blocked>
    %sum = arith.addf %f, %as fastmath<fast> : tensor<256xf32, #blocked>
    %lt = arith.cmpf olt, %sum, %as : tensor<256xf32, #blocked>
    %min = arith.select %lt, %sum, %as : tensor<256xi1, #blocked>, tensor<256xf32, #blocked>
    %sel = arith.select %c, %min, %f : tensor<256xf32, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @attributes_and_scalars
// CHECK-SAME: (%[[A:.*]]: f32, %[[C:.*]]: i1)
// CHECK: %[[R0:.*]] = arith.xori
// CHECK: %[[R1:.*]] = arith.xori %[[R0]], %{{.*}} : i32
// CHECK: %[[F0:.*]] = arith.sitofp %[[R0]] : i32 to f32
// CHECK: %[[F1:.*]] = arith.sitofp %[[R1]] : i32 to f32
// CHECK: %[[S0:.*]] = arith.addf %[[F0]], %[[A]] fastmath<fast> : f32
// CHECK: %[[S1:.*]] = arith.addf %[[F1]], %[[A]] fastmath<fast> : f32
// CHECK: %[[LT0:.*]] = arith.cmpf olt, %[[S0]], %[[A]] : f32
// CHECK: %[[LT1:.*]] = arith.cmpf olt, %[[S1]], %[[A]] : f32
// CHECK: %[[M0:.*]] = arith.select %[[LT0]], %[[S0]], %[[A]] : f32
// CHECK: %[[M1:.*]] = arith.select %[[LT1]], %[[S1]], %[[A]] : f32
// CHECK: arith.select %[[C]], %[[M0]], %[[F0]] : f32
// CHECK: arith.select %[[C]], %[[M1]], %[[F1]] : f32
// CHECK-NEXT: gpu.return

// -----

// math ops are elementwise too: exp and fma on each element, with the splat
// operand used for both elements. math on a scalar stays as it is.
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @math(%a: f32) {
    %s = math.sqrt %a : f32
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %f = arith.sitofp %range : tensor<256xi32, #blocked> to tensor<256xf32, #blocked>
    %e = math.exp %f : tensor<256xf32, #blocked>
    %ss = tt.splat %s : f32 -> tensor<256xf32, #blocked>
    %fma = math.fma %e, %ss, %f : tensor<256xf32, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @math
// CHECK-SAME: (%[[A:.*]]: f32)
// CHECK: %[[S:.*]] = math.sqrt %[[A]] : f32
// CHECK: %[[F0:.*]] = arith.sitofp
// CHECK: %[[F1:.*]] = arith.sitofp
// CHECK: %[[E0:.*]] = math.exp %[[F0]] : f32
// CHECK: %[[E1:.*]] = math.exp %[[F1]] : f32
// CHECK: math.fma %[[E0]], %[[S]], %[[F0]] : f32
// CHECK: math.fma %[[E1]], %[[S]], %[[F1]] : f32
// CHECK-NEXT: gpu.return

// -----

// A tensor constant of one value is that value's scalar constant, used for
// each of the thread's 2 elements: an i32 factor, an f16 scale and an i1
// true (xori with it is a logical not).
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @splat_constants() {
    %c16 = arith.constant dense<16> : tensor<256xi32, #blocked>
    %half = arith.constant dense<1.5> : tensor<256xf16, #blocked>
    %true = arith.constant dense<true> : tensor<256xi1, #blocked>
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %m = arith.muli %range, %c16 : tensor<256xi32, #blocked>
    %f = arith.sitofp %m : tensor<256xi32, #blocked> to tensor<256xf16, #blocked>
    %scaled = arith.mulf %f, %half : tensor<256xf16, #blocked>
    %lt = arith.cmpi slt, %range, %c16 : tensor<256xi32, #blocked>
    %not = arith.xori %lt, %true : tensor<256xi1, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @splat_constants
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[HALF:.*]] = arith.constant 1.500000e+00 : f16
// CHECK-DAG: %[[TRUE:.*]] = arith.constant true
// CHECK: %[[R0:.*]] = arith.xori
// CHECK: %[[R1:.*]] = arith.xori %[[R0]], %{{.*}} : i32
// CHECK: %[[M0:.*]] = arith.muli %[[R0]], %[[C16]] : i32
// CHECK: %[[M1:.*]] = arith.muli %[[R1]], %[[C16]] : i32
// CHECK: %[[F0:.*]] = arith.sitofp %[[M0]] : i32 to f16
// CHECK: %[[F1:.*]] = arith.sitofp %[[M1]] : i32 to f16
// CHECK: arith.mulf %[[F0]], %[[HALF]] : f16
// CHECK: arith.mulf %[[F1]], %[[HALF]] : f16
// CHECK: %[[LT0:.*]] = arith.cmpi slt, %[[R0]], %[[C16]] : i32
// CHECK: %[[LT1:.*]] = arith.cmpi slt, %[[R1]], %[[C16]] : i32
// CHECK: arith.xori %[[LT0]], %[[TRUE]] : i1
// CHECK: arith.xori %[[LT1]], %[[TRUE]] : i1
// CHECK-NEXT: gpu.return
