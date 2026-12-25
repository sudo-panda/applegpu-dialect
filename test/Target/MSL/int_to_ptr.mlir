// Checks that applegpu.int_to_ptr and applegpu.ptr_to_int print as a
// reinterpret_cast between a device pointer and its 64-bit GPU address,
// which is a ulong in MSL.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // Copies one element through an address from a pointer table, then
    // writes the address of `out` to the table.
    gpu.func @pointer_table(%table: !applegpu.ptr<i64, device>,
                            %out: !applegpu.ptr<i32, device>) kernel {
      %a = applegpu.load %table : !applegpu.ptr<i64, device> -> i64
      %p = applegpu.int_to_ptr %a : i64 -> !applegpu.ptr<i32, device>
      %v = applegpu.load %p : !applegpu.ptr<i32, device> -> i32
      applegpu.store %v, %out : i32, !applegpu.ptr<i32, device>
      %b = applegpu.ptr_to_int %out : !applegpu.ptr<i32, device> -> i64
      applegpu.store %b, %table : i64, !applegpu.ptr<i64, device>
      gpu.return
    }
    // CHECK-LABEL: kernel void pointer_table(
    // CHECK: uint3 bid
    // CHECK-NEXT: ulong v0 = *buf0;
    // CHECK-NEXT: device uint* v1 = reinterpret_cast<device uint*>(v0);
    // CHECK-NEXT: uint v2 = *v1;
    // CHECK-NEXT: *buf1 = v2;
    // CHECK-NEXT: ulong v3 = reinterpret_cast<ulong>(buf1);
    // CHECK-NEXT: *buf0 = v3;
    // CHECK-NEXT: return;
  }
}
