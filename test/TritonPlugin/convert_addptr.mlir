// Checks how convert-triton-to-applegpu converts tt.addptr and tt.bitcast on
// scalar pointers and pointer tensors.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir > /dev/null

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  // A scalar pointer moved by an i64 offset, then splat and moved by each of
  // the 4 offsets a thread holds in vector add's layout: one applegpu.addptr
  // per element, from the moved scalar pointer.
  tt.func public @pointers(%p: !tt.ptr<f32>, %row: i64) {
    %base = tt.addptr %p, %row : !tt.ptr<f32>, i64
    %offsets = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %bases = tt.splat %base : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>, #blocked>
    %ptrs = tt.addptr %bases, %offsets : tensor<512x!tt.ptr<f32>, #blocked>, tensor<512xi32, #blocked>
    tt.return
  }
  // CHECK-LABEL: gpu.func @pointers
  // CHECK-SAME: (%[[P:.*]]: !applegpu.ptr<f32, device>, %[[ROW:.*]]: i64)
  // CHECK: %[[BASE:.*]] = applegpu.addptr %[[P]], %[[ROW]] : !applegpu.ptr<f32, device>, i64
  // CHECK: %[[E0:.*]] = arith.xori %{{.*}}, %{{.*}} : i32
  // CHECK: %[[E1:.*]] = arith.xori %[[E0]], %{{.*}} : i32
  // CHECK: %[[E2:.*]] = arith.xori %[[E0]], %{{.*}} : i32
  // CHECK: %[[E3:.*]] = arith.xori %[[E0]], %{{.*}} : i32
  // CHECK: applegpu.addptr %[[BASE]], %[[E0]] : !applegpu.ptr<f32, device>, i32
  // CHECK: applegpu.addptr %[[BASE]], %[[E1]] : !applegpu.ptr<f32, device>, i32
  // CHECK: applegpu.addptr %[[BASE]], %[[E2]] : !applegpu.ptr<f32, device>, i32
  // CHECK: applegpu.addptr %[[BASE]], %[[E3]] : !applegpu.ptr<f32, device>, i32
  // CHECK-NEXT: gpu.return

  // A bitcast to a pointer of another element type reinterprets each
  // pointer with applegpu.ptr_cast. A bitcast between a pointer to i1 and a
  // pointer to i8 leaves the pointer as it is, since both convert to a
  // pointer to i8. The 4 adjacent bytes a thread holds still load as one
  // vector, since Triton's AxisInfo keeps the contiguity through it.
  tt.func public @bitcasts(%p: !tt.ptr<f32>, %b: !tt.ptr<i1> {tt.divisibility = 16 : i32}) {
    %q = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
    %vq = tt.load %q : !tt.ptr<i32>
    %offsets = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %bs = tt.splat %b : !tt.ptr<i1> -> tensor<512x!tt.ptr<i1>, #blocked>
    %bp = tt.addptr %bs, %offsets : tensor<512x!tt.ptr<i1>, #blocked>, tensor<512xi32, #blocked>
    %bytes = tt.bitcast %bp : tensor<512x!tt.ptr<i1>, #blocked> -> tensor<512x!tt.ptr<i8>, #blocked>
    %vb = tt.load %bytes : tensor<512x!tt.ptr<i8>, #blocked>
    tt.return
  }
  // CHECK-LABEL: gpu.func @bitcasts
  // CHECK-SAME: (%[[P:.*]]: !applegpu.ptr<f32, device>, %[[B:.*]]: !applegpu.ptr<i8, device>)
  // CHECK: %[[Q:.*]] = applegpu.ptr_cast %[[P]] : !applegpu.ptr<f32, device> -> !applegpu.ptr<i32, device>
  // CHECK: applegpu.load %[[Q]] : !applegpu.ptr<i32, device> -> i32
  // CHECK: %[[BP:.*]] = applegpu.addptr %[[B]], %{{.*}} : !applegpu.ptr<i8, device>, i32
  // CHECK-NOT: applegpu.ptr_cast
  // CHECK: applegpu.load %[[BP]] : !applegpu.ptr<i8, device> -> vector<4xi8>
}
