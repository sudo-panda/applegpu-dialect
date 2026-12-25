// Checks that convert-triton-to-applegpu turns ttg.barrier into a gpu.barrier
// that fences the same memory. Triton's local memory is threadgroup memory
// (workgroup), and its global memory, read or written, is device memory
// (global). A barrier for no memory only synchronizes the threads.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir > /dev/null

module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @barriers() {
    ttg.barrier local
    ttg.barrier global_read
    ttg.barrier local|global_read|global_write
    ttg.barrier none
    tt.return
  }
}
// CHECK-LABEL: gpu.func @barriers
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<global>]
// CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>, #gpu.address_space<global>]
// CHECK-NEXT: gpu.barrier memfence []
// CHECK-NEXT: gpu.return
