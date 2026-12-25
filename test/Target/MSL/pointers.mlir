// Checks that applegpu.addptr prints as pointer arithmetic in elements, and
// that applegpu.load and applegpu.store dereference the pointer. The offset
// is read as signed through as_type, since integers are MSL's unsigned types.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @pointers(%x: !applegpu.ptr<f32, device>, %y: !applegpu.ptr<f32, device>,
                       %i: i32, %j: i64, %bytes: !applegpu.ptr<i8, device>) kernel {
      %p = applegpu.addptr %x, %i : !applegpu.ptr<f32, device>, i32
      %q = applegpu.addptr %p, %j : !applegpu.ptr<f32, device>, i64
      %v = applegpu.load %q : !applegpu.ptr<f32, device> -> f32
      %r = applegpu.addptr %y, %i : !applegpu.ptr<f32, device>, i32
      applegpu.store %v, %r : f32, !applegpu.ptr<f32, device>
      %b = applegpu.addptr %bytes, %i : !applegpu.ptr<i8, device>, i32
      %c = applegpu.load %b : !applegpu.ptr<i8, device> -> i8
      applegpu.store %c, %b : i8, !applegpu.ptr<i8, device>
      gpu.return
    }
    // CHECK-LABEL: kernel void pointers(
    // CHECK: uint3 bid
    // CHECK-NEXT: device float* v0 = buf0 + as_type<int>(arg2);
    // CHECK-NEXT: device float* v1 = v0 + as_type<long>(arg3);
    // CHECK-NEXT: float v2 = *v1;
    // CHECK-NEXT: device float* v3 = buf1 + as_type<int>(arg2);
    // CHECK-NEXT: *v3 = v2;
    // CHECK-NEXT: device uchar* v4 = buf4 + as_type<int>(arg2);
    // CHECK-NEXT: uchar v5 = *v4;
    // CHECK-NEXT: *v4 = v5;
    // CHECK-NEXT: return;
  }
}
