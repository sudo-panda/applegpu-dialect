// Checks that applegpu.ptr_cast prints as a reinterpret_cast to a pointer
// to another pointee type, in the same address space.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @casts(%out: !applegpu.ptr<f32, device>, %offset: i32) kernel {
      // A float pointer at a byte offset into threadgroup memory.
      %buf = applegpu.threadgroup_alloc 64 : !applegpu.ptr<i8, threadgroup>
      %b = applegpu.addptr %buf, %offset : !applegpu.ptr<i8, threadgroup>, i32
      %p = applegpu.ptr_cast %b
          : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f32, threadgroup>
      %v = applegpu.load %p : !applegpu.ptr<f32, threadgroup> -> f32
      applegpu.store %v, %out : f32, !applegpu.ptr<f32, device>
      // CHECK-LABEL: kernel void casts(
      // CHECK: uint3 bid
      // CHECK-NEXT: alignas(32) threadgroup uchar v0[64];
      // CHECK-NEXT: threadgroup uchar* v1 = v0;
      // CHECK-NEXT: threadgroup uchar* v2 = v1 + as_type<int>(arg1);
      // CHECK-NEXT: threadgroup float* v3 = reinterpret_cast<threadgroup float*>(v2);
      // CHECK-NEXT: float v4 = *v3;
      // CHECK-NEXT: *buf0 = v4;

      // A device buffer of floats read as integers.
      %q = applegpu.ptr_cast %out
          : !applegpu.ptr<f32, device> -> !applegpu.ptr<i32, device>
      %w = applegpu.load %q : !applegpu.ptr<i32, device> -> i32
      applegpu.store %w, %q : i32, !applegpu.ptr<i32, device>
      gpu.return
      // CHECK-NEXT: device uint* v5 = reinterpret_cast<device uint*>(buf0);
      // CHECK-NEXT: uint v6 = *v5;
      // CHECK-NEXT: *v5 = v6;
      // CHECK-NEXT: return;
    }
  }
}
