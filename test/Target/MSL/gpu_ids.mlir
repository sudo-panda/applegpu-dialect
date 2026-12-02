// gpu.thread_id and gpu.block_id read the kernel's built-in positions: the
// thread's in its threadgroup and the threadgroup's in the grid.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

// CHECK-LABEL: kernel void ids(
// CHECK-NEXT: uint3 tid {{\[\[}}thread_position_in_threadgroup]],
// CHECK-NEXT: uint3 bid {{\[\[}}threadgroup_position_in_grid]]) {
// CHECK-NEXT: uint v0 = tid.x;
// CHECK-NEXT: uint v1 = tid.y;
// CHECK-NEXT: uint v2 = bid.x;
// CHECK-NEXT: uint v3 = bid.y;
// CHECK-NEXT: uint v4 = bid.z;
// CHECK-NEXT: return;
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @ids() kernel {
      %tx = gpu.thread_id x
      %ty = gpu.thread_id y
      %bx = gpu.block_id x
      %by = gpu.block_id y
      %bz = gpu.block_id z
      gpu.return
    }
  }
}
