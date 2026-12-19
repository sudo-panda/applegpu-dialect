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

// A reduction across the lanes of a SIMD-group: each thread holds one element
// along the axis.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reduce_across_lanes(%p: !tt.ptr<f32>) {
    %ps = tt.splat %p : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %x = tt.load %ps : tensor<128x!tt.ptr<f32>, #blocked>
    // expected-error @+1 {{failed to legalize operation 'tt.reduce'}}
    %sum = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<128xf32, #blocked>) -> f32
    tt.return
  }
}
