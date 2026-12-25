// Checks that convert-triton-to-applegpu converts the program's index, the
// number of programs and the thread's indices to gpu ops, cast to i32. The
// index of each element that a thread holds follows the layout: each register,
// lane and warp bit adds its own offset, joined with xor.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   -split-input-file --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir -split-input-file > /dev/null

// Vector add's layout: 4 adjacent elements per thread, 32 lanes, 4 warps.
// Element r of a thread is (lane << 2) ^ (warp << 7) ^ r.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @vector_add_indices() {
    %pid = tt.get_program_id x : i32
    %r = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @vector_add_indices
// CHECK: %[[BLOCK:.*]] = gpu.block_id x
// CHECK: arith.index_cast %[[BLOCK]] : index to i32
// CHECK: %[[TID:.*]] = gpu.thread_id x
// CHECK: %[[THREAD:.*]] = arith.index_cast %[[TID]] : index to i32
// CHECK: %[[LANE:.*]] = arith.andi %[[THREAD]], %{{.*}} : i32
// CHECK: %[[WARP:.*]] = arith.shrui %[[THREAD]], %{{.*}} : i32
// CHECK: %[[C2:.*]] = arith.constant 2 : i32
// CHECK: %[[LANE_PART:.*]] = arith.shli %[[LANE]], %[[C2]] : i32
// CHECK: %[[C7:.*]] = arith.constant 7 : i32
// CHECK: %[[WARP_PART:.*]] = arith.shli %[[WARP]], %[[C7]] : i32
// CHECK: %[[E0:.*]] = arith.xori %[[LANE_PART]], %[[WARP_PART]] : i32
// CHECK: arith.xori %[[E0]], %{{.*}} : i32
// CHECK: arith.xori %[[E0]], %{{.*}} : i32
// CHECK: arith.xori %[[E0]], %{{.*}} : i32
// CHECK-NEXT: gpu.return

// -----

// One element per thread, and a range that does not start at 0: the index
// is lane ^ (warp << 5), plus the start.
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @offset_range() {
    %r = tt.make_range {end = 144 : i32, start = 16 : i32} : tensor<128xi32, #blocked1>
    tt.return
  }
}
// CHECK-LABEL: gpu.func @offset_range
// CHECK: %[[LANE:.*]] = arith.andi
// CHECK: %[[WARP:.*]] = arith.shrui
// CHECK: %[[C5:.*]] = arith.constant 5 : i32
// CHECK: %[[WARP_PART:.*]] = arith.shli %[[WARP]], %[[C5]] : i32
// CHECK: %[[INDEX:.*]] = arith.xori %[[LANE]], %[[WARP_PART]] : i32
// CHECK: %[[C16:.*]] = arith.constant 16 : i32
// CHECK: arith.addi %[[INDEX]], %[[C16]] : i32
// CHECK-NEXT: gpu.return

// -----

// The program id along y and z.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @program_ids() {
    %y = tt.get_program_id y : i32
    %z = tt.get_program_id z : i32
    tt.return
  }
}
// CHECK-LABEL: gpu.func @program_ids
// CHECK: gpu.block_id y
// CHECK: gpu.block_id z

// -----

// The number of programs along each axis is the grid's size in threadgroups
// along that axis.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @num_programs() {
    %x = tt.get_num_programs x : i32
    %y = tt.get_num_programs y : i32
    %z = tt.get_num_programs z : i32
    tt.return
  }
}
// CHECK-LABEL: gpu.func @num_programs
// CHECK: %[[X:.*]] = gpu.grid_dim x
// CHECK: arith.index_cast %[[X]] : index to i32
// CHECK: %[[Y:.*]] = gpu.grid_dim y
// CHECK: arith.index_cast %[[Y]] : index to i32
// CHECK: %[[Z:.*]] = gpu.grid_dim z
// CHECK: arith.index_cast %[[Z]] : index to i32
