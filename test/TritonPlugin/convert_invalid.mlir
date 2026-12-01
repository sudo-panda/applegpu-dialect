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

// Masked loads and stores have no conversion, so the pass fails rather than
// dropping the mask.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @masked_load(%p: !tt.ptr<f32>, %m: i1) {
    // expected-error @+1 {{failed to legalize operation 'tt.load'}}
    %v = tt.load %p, %m : !tt.ptr<f32>
    tt.return
  }
}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @masked_store(%p: !tt.ptr<f32>, %v: f32, %m: i1) {
    // expected-error @+1 {{failed to legalize operation 'tt.store'}}
    tt.store %p, %v, %m : !tt.ptr<f32>
    tt.return
  }
}

// -----

// Nor do volatile loads: MSL's compiler may remove or reorder a plain load.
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
