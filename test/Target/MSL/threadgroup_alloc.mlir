// Checks that applegpu.threadgroup_alloc declares an array in threadgroup
// memory and a pointer to its first element. Each array is aligned to 32
// bytes, whatever its type.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @alloc(%x: f32, %c: i8) kernel {
      %bytes = applegpu.threadgroup_alloc 64 : !applegpu.ptr<i8, threadgroup>
      %floats = applegpu.threadgroup_alloc 1024 : !applegpu.ptr<f32, threadgroup>
      applegpu.store %c, %bytes : i8, !applegpu.ptr<i8, threadgroup>
      applegpu.store %x, %floats : f32, !applegpu.ptr<f32, threadgroup>
      gpu.return
    }
    // CHECK-LABEL: kernel void alloc(
    // CHECK: uint3 bid
    // CHECK-NEXT: alignas(32) threadgroup uchar v0[64];
    // CHECK-NEXT: threadgroup uchar* v1 = v0;
    // CHECK-NEXT: alignas(32) threadgroup float v2[1024];
    // CHECK-NEXT: threadgroup float* v3 = v2;
    // CHECK-NEXT: *v1 = arg1;
    // CHECK-NEXT: *v3 = arg0;
    // CHECK-NEXT: return;
  }
}
