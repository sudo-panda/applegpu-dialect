// Checks that convert-triton-to-applegpu turns a Triton kernel into a
// gpu.func kernel. Triton's global pointers become device pointers and scalars
// stay. known_block_size is 128 because the kernel has 4 warps of 32 threads.
// RUN: env TRITON_PLUGIN_PATHS=%apple_triton_plugin %triton_opt %s \
// RUN:   --convert-triton-to-applegpu > %t.mlir
// RUN: FileCheck %s < %t.mlir
// RUN: applegpu-opt %t.mlir > /dev/null

module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @add_kernel(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %y: !tt.ptr<f16>, %n: i32) {
    tt.return
  }
}
// CHECK: module attributes {gpu.container_module
// CHECK: gpu.module @kernels {
// CHECK-NEXT: gpu.func @add_kernel(%{{.*}}: !applegpu.ptr<f32, device>, %{{.*}}: !applegpu.ptr<f16, device>, %{{.*}}: i32) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
// CHECK-NEXT: gpu.return
// CHECK-NOT: tt.
