// Checks how convert-triton-to-applegpu converts tt.int_to_ptr and
// tt.ptr_to_int, the casts between a pointer and its 64-bit GPU address that
// pointer tables use.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir > /dev/null

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  // A scalar address loaded from a table becomes a device pointer, as in
  // vLLM's _load_ptr. tl.multiple_of's tt.divisibility is dropped, since
  // AxisInfo has already read it.
  tt.func public @scalar(%table: !tt.ptr<i64>, %out: !tt.ptr<i64>) {
    %a = tt.load %table : !tt.ptr<i64>
    %p = tt.int_to_ptr %a {tt.divisibility = 16 : i32} : i64 -> !tt.ptr<i32>
    %v = tt.load %p : !tt.ptr<i32>
    tt.store %p, %v : !tt.ptr<i32>
    // CHECK-LABEL: gpu.func @scalar
    // CHECK-SAME: (%[[TABLE:.*]]: !applegpu.ptr<i64, device>, %[[OUT:.*]]: !applegpu.ptr<i64, device>)
    // CHECK: %[[A:.*]] = applegpu.load %[[TABLE]] : !applegpu.ptr<i64, device> -> i64
    // CHECK-NEXT: %[[P:.*]] = applegpu.int_to_ptr %[[A]] : i64 -> !applegpu.ptr<i32, device>
    // CHECK-NEXT: %[[V:.*]] = applegpu.load %[[P]] : !applegpu.ptr<i32, device> -> i32
    // CHECK-NEXT: applegpu.store %[[V]], %[[P]] : i32, !applegpu.ptr<i32, device>

    // A pointer back to its address: one applegpu.ptr_to_int.
    %b = tt.ptr_to_int %p : !tt.ptr<i32> -> i64
    tt.store %out, %b : !tt.ptr<i64>
    // CHECK-NEXT: %[[B:.*]] = applegpu.ptr_to_int %[[P]] : !applegpu.ptr<i32, device> -> i64
    // CHECK-NEXT: applegpu.store %[[B]], %[[OUT]] : i64, !applegpu.ptr<i64, device>
    tt.return
  }

  // A tensor of addresses becomes one device pointer per element this thread
  // holds, 2 in this layout, each from its own address.
  tt.func public @tensor(%table: !tt.ptr<i64> {tt.divisibility = 16 : i32}) {
    %offsets = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked>
    %bases = tt.splat %table : !tt.ptr<i64> -> tensor<64x!tt.ptr<i64>, #blocked>
    %slots = tt.addptr %bases, %offsets : tensor<64x!tt.ptr<i64>, #blocked>, tensor<64xi32, #blocked>
    %as = tt.load %slots : tensor<64x!tt.ptr<i64>, #blocked>
    %ps = tt.int_to_ptr %as : tensor<64xi64, #blocked> -> tensor<64x!tt.ptr<f32>, #blocked>
    %bs = tt.ptr_to_int %ps : tensor<64x!tt.ptr<f32>, #blocked> -> tensor<64xi64, #blocked>
    tt.return
  }
  // CHECK-LABEL: gpu.func @tensor
  // CHECK: %[[AS:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<i64, device> -> vector<2xi64>
  // CHECK-NEXT: %[[A0:.*]] = vector.extract %[[AS]][0]
  // CHECK-NEXT: %[[A1:.*]] = vector.extract %[[AS]][1]
  // CHECK-NEXT: %[[P0:.*]] = applegpu.int_to_ptr %[[A0]] : i64 -> !applegpu.ptr<f32, device>
  // CHECK-NEXT: %[[P1:.*]] = applegpu.int_to_ptr %[[A1]] : i64 -> !applegpu.ptr<f32, device>
  // CHECK-NEXT: applegpu.ptr_to_int %[[P0]] : !applegpu.ptr<f32, device> -> i64
  // CHECK-NEXT: applegpu.ptr_to_int %[[P1]] : !applegpu.ptr<f32, device> -> i64
}
