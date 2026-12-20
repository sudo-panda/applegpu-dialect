// convert-triton-to-applegpu fails, naming the op, on anything it does not
// convert, rather than passing it through.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu -verify-diagnostics

// An op without a conversion: of arith on tensors, only elementwise ops
// convert, so a tensor constant does not.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_constant() {
    // expected-error @+1 {{failed to legalize operation 'arith.constant'}}
    %c = arith.constant dense<0> : tensor<128xi32, #blocked>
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
// threadgroup memory, where MSL cannot keep i1.
#s = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#d = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @convert_i1_across_threads(%x: tensor<128xi1, #s>) {
    // expected-error @+1 {{failed to legalize operation 'ttg.convert_layout'}}
    %y = ttg.convert_layout %x : tensor<128xi1, #s> -> tensor<128xi1, #d>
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

// Apple GPUs have no tensor memory, so a barrier fencing it has no
// counterpart.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_memory_barrier() {
    // expected-error @+1 {{failed to legalize operation 'ttg.barrier'}}
    ttg.barrier tensor_read
    tt.return
  }
}
