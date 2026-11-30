// convert-triton-to-applegpu fails, naming the op, on anything it does not
// convert, rather than passing it through.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu -verify-diagnostics

// An op without a conversion.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @program_id() {
    // expected-error @+1 {{failed to legalize operation 'tt.get_program_id'}}
    %pid = tt.get_program_id x : i32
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
