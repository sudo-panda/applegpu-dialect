// Checks that convert-triton-to-applegpu turns ttg.barrier into a gpu.barrier
// that fences the same memory. Triton's local memory is threadgroup memory
// (workgroup), and its global memory, read or written, is device memory
// (global). Apple GPUs have no tensor memory, so the conversion drops
// tensor_read and tensor_write and fences the rest. A barrier for no memory
// only synchronizes the threads.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir > /dev/null

module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  // Local and global memory, alone and together, and no memory.
  tt.func public @barriers() {
    ttg.barrier local
    ttg.barrier global_read
    ttg.barrier local|global_read|global_write
    ttg.barrier none
    tt.return
  }
  // CHECK-LABEL: gpu.func @barriers
  // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
  // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<global>]
  // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>, #gpu.address_space<global>]
  // CHECK-NEXT: gpu.barrier memfence []
  // CHECK-NEXT: gpu.return

  // Tensor memory alone leaves a barrier for no memory. With other memory, the
  // barrier fences that memory only. tl.debug_barrier gives `all`, which
  // fences threadgroup and device memory.
  tt.func public @tensor_barriers() {
    ttg.barrier tensor_read
    ttg.barrier tensor_read|tensor_write
    ttg.barrier local|tensor_write
    ttg.barrier global_write|tensor_read
    ttg.barrier all
    tt.return
  }
  // CHECK-LABEL: gpu.func @tensor_barriers
  // CHECK-NEXT: gpu.barrier memfence []
  // CHECK-NEXT: gpu.barrier memfence []
  // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
  // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<global>]
  // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>, #gpu.address_space<global>]
  // CHECK-NEXT: gpu.return
}
