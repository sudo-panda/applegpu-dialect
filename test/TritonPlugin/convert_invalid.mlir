// Checks that convert-triton-to-applegpu fails on each op that it does not
// convert, and names the op, instead of passing it through. Each case gives
// the reason for its rejection.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu -verify-diagnostics

// A tensor constant converts only when all its elements are one value:
// otherwise which values a thread holds depends on the thread.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_constant() {
    // expected-error @+1 {{failed to legalize operation 'arith.constant'}}
    %c = arith.constant dense<[0, 1, 2, 3]> : tensor<4xi32, #blocked>
    tt.return
  }
}

// -----

// MSL pointers move by i32 or i64 offsets only (applegpu.addptr).
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @narrow_offset(%p: !tt.ptr<f32>, %i: i16) {
    // expected-error @+1 {{failed to legalize operation 'tt.addptr'}}
    %q = tt.addptr %p, %i : !tt.ptr<f32>, i16
    tt.return
  }
}

// -----

// Volatile loads have no conversion: MSL's compiler may remove or reorder a
// plain load.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @volatile_load(%p: !tt.ptr<f32>) {
    // expected-error @+1 {{failed to legalize operation 'tt.load'}}
    %v = tt.load %p {isVolatile = true} : !tt.ptr<f32>
    tt.return
  }
}

// -----

// Only public functions are kernels; helper functions have no conversion.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // expected-error @+1 {{failed to legalize operation 'tt.func'}}
  tt.func private @helper() {
    tt.return
  }
}

// -----

// Only Triton's global pointers have a counterpart (MSL device pointers).
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // expected-error @+1 {{failed to legalize operation 'tt.func'}}
  tt.func public @constant_pointer(%p: !tt.ptr<f32, "constant">) {
    tt.return
  }
}

// -----

// A reduction across the SIMD-groups of a program whose operand MSL cannot
// keep in threadgroup memory: i1.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reduce_i1_across_warps(%x: tensor<128xi1, #blocked>) {
    // expected-error @+1 {{failed to legalize operation 'tt.reduce'}}
    %any = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i1, %b: i1):
      %o = arith.ori %a, %b : i1
      tt.reduce.return %o : i1
    }) : (tensor<128xi1, #blocked>) -> i1
    tt.return
  }
}

// -----

// A layout conversion that moves elements between threads, which go through
// threadgroup memory, where MSL cannot keep f64.
#s = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#d = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @convert_f64_across_threads(%x: tensor<128xf64, #s>) {
    // expected-error @+1 {{failed to legalize operation 'ttg.convert_layout'}}
    %y = ttg.convert_layout %x : tensor<128xf64, #s> -> tensor<128xf64, #d>
    tt.return
  }
}

// -----

// A reduction on a tensor without a layout (TTIR): Triton's analyses that
// run before the conversion leave it alone, and the conversion fails at the
// first op on such a tensor, here the kernel's argument.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // expected-error @+1 {{failed to legalize operation 'tt.func'}}
  tt.func public @reduce_without_layout(%x: tensor<128xf32>) {
    %sum = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<128xf32>) -> f32
    tt.return
  }
}

// -----

// An FMA dot of f16 operands into f32: the conversion needs a, b and c of
// one float type, f32 or f16. In the pipeline, apple-accelerate-matmul
// extends such operands to f32 first.
#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @dot_f16_into_f32(%a: tensor<8x8xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>, %b: tensor<8x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>, %c: tensor<8x16xf32, #blocked>) {
    // expected-error @+1 {{failed to legalize operation 'tt.dot'}}
    %d = tt.dot %a, %b, %c : tensor<8x8xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<8x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<8x16xf32, #blocked>
    tt.return
  }
}

// -----

// Nor do integers: i8 operands into i32.
#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @dot_i8(%a: tensor<8x8xi8, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>, %b: tensor<8x16xi8, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>, %c: tensor<8x16xi32, #blocked>) {
    // expected-error @+1 {{failed to legalize operation 'tt.dot'}}
    %d = tt.dot %a, %b, %c : tensor<8x8xi8, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<8x16xi8, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<8x16xi32, #blocked>
    tt.return
  }
}

// -----

// maxNumImpreciseAcc, which only fp8 dots use, must be 0.
#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @dot_max_num_imprecise_acc(%a: tensor<8x8xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>, %b: tensor<8x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>, %c: tensor<8x16xf32, #blocked>) {
    // expected-error @+1 {{failed to legalize operation 'tt.dot'}}
    %d = tt.dot %a, %b, %c {maxNumImpreciseAcc = 4 : i32} : tensor<8x8xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<8x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<8x16xf32, #blocked>
    tt.return
  }
}

// -----

// A simdgroup_mma dot of f16 times bf16 does not convert:
// simdgroup_multiply_accumulate needs a and b of one type (f16, bf16 or
// f32), and c of f32.
#mma = #apple_tt.simdgroup_mma<{warpsPerCTA = [1, 1]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @simdgroup_dot_f16_bf16(%a: tensor<8x8xf16, #ttg.dot_op<{opIdx = 0, parent = #mma}>>, %b: tensor<8x8xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma}>>, %c: tensor<8x8xf32, #mma>) {
    // expected-error @+1 {{failed to legalize operation 'tt.dot'}}
    %d = tt.dot %a, %b, %c : tensor<8x8xf16, #ttg.dot_op<{opIdx = 0, parent = #mma}>> * tensor<8x8xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma}>> -> tensor<8x8xf32, #mma>
    tt.return
  }
}

// -----

// Nor one with K = 4: M, N and K must be multiples of 8. With K = 4, a
// fragment of a would hold columns 0-3 twice and one of b rows 0-3 twice, so
// each product would be counted twice.
#mma = #apple_tt.simdgroup_mma<{warpsPerCTA = [1, 1]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @simdgroup_dot_k4(%a: tensor<8x4xf32, #ttg.dot_op<{opIdx = 0, parent = #mma}>>, %b: tensor<4x8xf32, #ttg.dot_op<{opIdx = 1, parent = #mma}>>, %c: tensor<8x8xf32, #mma>) {
    // expected-error @+1 {{failed to legalize operation 'tt.dot'}}
    %d = tt.dot %a, %b, %c : tensor<8x4xf32, #ttg.dot_op<{opIdx = 0, parent = #mma}>> * tensor<4x8xf32, #ttg.dot_op<{opIdx = 1, parent = #mma}>> -> tensor<8x8xf32, #mma>
    tt.return
  }
}

// -----

// Nor one with a nonzero maxNumImpreciseAcc, as on the FMA path (only fp8
// dots set it).
#mma = #apple_tt.simdgroup_mma<{warpsPerCTA = [1, 1]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @simdgroup_dot_max_num_imprecise_acc(%a: tensor<8x8xf32, #ttg.dot_op<{opIdx = 0, parent = #mma}>>, %b: tensor<8x8xf32, #ttg.dot_op<{opIdx = 1, parent = #mma}>>, %c: tensor<8x8xf32, #mma>) {
    // expected-error @+1 {{failed to legalize operation 'tt.dot'}}
    %d = tt.dot %a, %b, %c {maxNumImpreciseAcc = 4 : i32} : tensor<8x8xf32, #ttg.dot_op<{opIdx = 0, parent = #mma}>> * tensor<8x8xf32, #ttg.dot_op<{opIdx = 1, parent = #mma}>> -> tensor<8x8xf32, #mma>
    tt.return
  }
}

// -----

// A local_alloc without a tensor makes a buffer that other ops write
// (ttg.local_store), which have no conversion.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @alloc_without_tensor() {
    // expected-error @+1 {{failed to legalize operation 'ttg.local_alloc'}}
    %m = ttg.local_alloc : () -> !ttg.memdesc<64xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// MSL cannot keep f64 in threadgroup memory.
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @f64_buffer(%x: tensor<64xf64, #blocked>) {
    // expected-error @+1 {{failed to legalize operation 'ttg.local_alloc'}}
    %m = ttg.local_alloc %x : (tensor<64xf64, #blocked>) -> !ttg.memdesc<64xf64, #shared, #smem>
    %y = ttg.local_load %m : !ttg.memdesc<64xf64, #shared, #smem> -> tensor<64xf64, #blocked>
    tt.return
  }
}

// -----

// The conversion computes buffer offsets as a LinearLayout, and a padded
// shared layout's offsets are not one.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 2], warpsPerCTA = [1, 1], order = [1, 0]}>
#padded = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [16, 16]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @padded_buffer(%x: tensor<16x16xf16, #blocked>) {
    // expected-error @+1 {{failed to legalize operation 'ttg.local_alloc'}}
    %m = ttg.local_alloc %x : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #padded, #smem>
    %y = ttg.local_load %m : !ttg.memdesc<16x16xf16, #padded, #smem> -> tensor<16x16xf16, #blocked>
    tt.return
  }
}

// -----

// A buffer split across two CTAs (threadgroups): each threadgroup has its own
// threadgroup memory, so one buffer cannot span two.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0], CGALayout = [[1, 0]]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 2 : i32} {
  tt.func public @two_ctas(%x: tensor<2x32xf32, #blocked>) {
    // expected-error @+1 {{failed to legalize operation 'ttg.local_alloc'}}
    %m = ttg.local_alloc %x : (tensor<2x32xf32, #blocked>) -> !ttg.memdesc<2x32xf32, #shared, #smem>
    %y = ttg.local_load %m : !ttg.memdesc<2x32xf32, #shared, #smem> -> tensor<2x32xf32, #blocked>
    tt.return
  }
}

// -----

// A kernel's buffers are in its own threadgroup memory: a buffer is never
// an argument.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  // expected-error @+1 {{failed to legalize operation 'tt.func'}}
  tt.func public @buffer_argument(%m: !ttg.memdesc<64xf32, #shared, #smem>) {
    tt.return
  }
}

// -----

// An early return inside an if whose other path goes on. The lift to scf
// gives the tensor that this path carries to ^end a ub.poison on the
// returning path, which has no conversion.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  // expected-error @+1 {{failed to legalize operation 'ub.poison'}}
  tt.func public @nested_return(%x: tensor<32xf32, #blocked>, %a: i1, %b: i1) {
    %ones = arith.constant dense<1.000000e+00> : tensor<32xf32, #blocked>
    cf.cond_br %a, ^inner, ^end(%x : tensor<32xf32, #blocked>)
  ^inner:
    cf.cond_br %b, ^return, ^add
  ^return:
    tt.return
  ^add:
    %y = arith.addf %x, %ones : tensor<32xf32, #blocked>
    cf.br ^end(%y : tensor<32xf32, #blocked>)
  ^end(%z: tensor<32xf32, #blocked>):
    %w = arith.addf %z, %ones : tensor<32xf32, #blocked>
    tt.return
  }
}

// -----

// A loop of blocks with no exit. The lift ends the body after such a loop
// with a func.return, which it builds only in a func.func.
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @endless_loop() {
    cf.br ^loop
  ^loop:
    // expected-error @+1 {{Cannot create unreachable terminator for 'tt.func'}}
    cf.br ^loop
  }
}

// -----

// A pointer to f64 has no counterpart, because MSL has no double.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // expected-error @+1 {{failed to legalize operation 'tt.func'}}
  tt.func public @double_pointer(%p: !tt.ptr<f64>) {
    tt.return
  }
}

// -----

// A pointer to i1 becomes a pointer to bytes, so a load or a store of i1
// through it has no conversion. Triton's frontend accesses a bool tensor as
// i8, after a tt.bitcast of its pointers (convert_load_store.mlir).
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @bool_load(%p: !tt.ptr<i1>) {
    // expected-error @+1 {{failed to legalize operation 'tt.load'}}
    %v = tt.load %p : !tt.ptr<i1>
    tt.return
  }
}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @bool_store(%p: !tt.ptr<i1>, %v: i1) {
    // expected-error @+1 {{failed to legalize operation 'tt.store'}}
    tt.store %p, %v : !tt.ptr<i1>
    tt.return
  }
}

// -----

// MSL's fences reach at most the device, not the system.
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @atomic_sys_scope(%p: !tt.ptr<i32>, %v: i32) {
    // expected-error @+1 {{failed to legalize operation 'tt.atomic_rmw'}}
    %old = tt.atomic_rmw add, relaxed, sys, %p, %v : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }
}

// -----

// MSL has no atomics on half.
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @atomic_half(%p: !tt.ptr<f16>, %v: f16) {
    // expected-error @+1 {{failed to legalize operation 'tt.atomic_rmw'}}
    %old = tt.atomic_rmw fadd, relaxed, gpu, %p, %v : (!tt.ptr<f16>, f16) -> f16
    tt.return
  }
}

// -----

// Every thread holds a scalar, and only thread 0 updates it, so the other
// threads have no old value to use.
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @atomic_result_in_several_threads(%p: !tt.ptr<i32>, %v: i32) {
    // expected-error @+1 {{failed to legalize operation 'tt.atomic_rmw'}}
    %old = tt.atomic_rmw add, relaxed, gpu, %p, %v : (!tt.ptr<i32>, i32) -> i32
    tt.store %p, %old : !tt.ptr<i32>
    tt.return
  }
}

// -----

// The lowering scans only from the first element to the last.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reverse_scan(%v: i32) {
    %x = tt.splat %v : i32 -> tensor<32xi32, #blocked>
    // expected-error @+1 {{failed to legalize operation 'tt.scan'}}
    %sum = "tt.scan"(%x) <{axis = 0 : i32, reverse = true}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked>
    tt.return
  }
}

// -----

// The lowering keeps one value for each element, not one for each operand.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scan_of_two_operands(%v: i32) {
    %x = tt.splat %v : i32 -> tensor<32xi32, #blocked>
    // expected-error @+1 {{failed to legalize operation 'tt.scan'}}
    %sum:2 = "tt.scan"(%x, %x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a0: i32, %a1: i32, %b0: i32, %b1: i32):
      %s0 = arith.addi %a0, %b0 : i32
      %s1 = arith.addi %a1, %b1 : i32
      tt.scan.return %s0, %s1 : i32, i32
    }) : (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) -> (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>)
    tt.return
  }
}
