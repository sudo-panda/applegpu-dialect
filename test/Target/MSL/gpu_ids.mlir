// Checks that gpu.thread_id, gpu.block_id and gpu.grid_dim read the kernel's
// built-in inputs tid, bid and grid, and that only a kernel that reads
// gpu.grid_dim declares grid.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // No gpu.grid_dim, so no grid.
    gpu.func @ids() kernel {
      %tx = gpu.thread_id x
      %ty = gpu.thread_id y
      %bx = gpu.block_id x
      %by = gpu.block_id y
      %bz = gpu.block_id z
      gpu.return
    }
    // CHECK-LABEL: kernel void ids(
    // CHECK-NEXT: uint3 tid {{\[\[}}thread_position_in_threadgroup]],
    // CHECK-NEXT: uint3 bid {{\[\[}}threadgroup_position_in_grid]]) {
    // CHECK-NEXT: uint v0 = tid.x;
    // CHECK-NEXT: uint v1 = tid.y;
    // CHECK-NEXT: uint v2 = bid.x;
    // CHECK-NEXT: uint v3 = bid.y;
    // CHECK-NEXT: uint v4 = bid.z;
    // CHECK-NEXT: return;

    // gpu.grid_dim only inside an scf.if still declares grid, since the
    // emitter looks for it in every region of the kernel.
    gpu.func @grid_dims(%c: i1) kernel {
      scf.if %c {
        %gx = gpu.grid_dim x
        %gy = gpu.grid_dim y
        %gz = gpu.grid_dim z
      }
      gpu.return
    }
    // CHECK-LABEL: kernel void grid_dims(
    // CHECK-NEXT: constant bool& arg0 {{\[\[}}buffer(0)]],
    // CHECK-NEXT: uint3 tid {{\[\[}}thread_position_in_threadgroup]],
    // CHECK-NEXT: uint3 bid {{\[\[}}threadgroup_position_in_grid]],
    // CHECK-NEXT: uint3 grid {{\[\[}}threadgroups_per_grid]]) {
    // CHECK-NEXT: if (arg0) {
    // CHECK-NEXT: uint v0 = grid.x;
    // CHECK-NEXT: uint v1 = grid.y;
    // CHECK-NEXT: uint v2 = grid.z;
    // CHECK-NEXT: }
    // CHECK-NEXT: return;
  }
}
