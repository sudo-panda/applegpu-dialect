// convert-triton-to-applegpu fails, naming the op, on IR that Triton's
// verifiers reject, read here without them: tt.expand_dims and tt.broadcast
// whose result elements are held by other threads than their source
// elements. The conversion checks that each thread holds the same elements
// itself rather than relying on the verifiers. In both cases each result
// register's element has a source register, in some thread.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --mlir-very-unsafe-disable-verifier-on-parsing \
// RUN:   --convert-triton-to-applegpu -verify-diagnostics

// Lanes that disagree: in the source, lane l holds row l; in the result,
// lanes 1 and 2 swap rows.
#a = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [0, 1]}>
#b = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[2, 0], [1, 0], [4, 0], [8, 0], [16, 0]], warp = [], block = []}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @broadcast_lanes_differ(%x: tensor<32x1xf32, #a>) {
    // expected-error @+1 {{failed to legalize operation 'tt.broadcast'}}
    %y = tt.broadcast %x : tensor<32x1xf32, #a> -> tensor<32x32xf32, #b>
    tt.return
  }
}

// -----

// SIMD-groups that disagree, the result not being the source's #ttg.slice
// parent: in the source, SIMD-group w holds rows 32w to 32w + 31; in the
// result, SIMD-groups 1 and 2 swap rows.
#p = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#q = #ttg.linear<{register = [], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[64, 0], [32, 0]], block = []}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @expand_dims_warps_differ(%x: tensor<128xf32, #ttg.slice<{dim = 1, parent = #p}>>) {
    // expected-error @+1 {{failed to legalize operation 'tt.expand_dims'}}
    %y = tt.expand_dims %x {axis = 1 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #p}>> -> tensor<128x1xf32, #q>
    tt.return
  }
}
