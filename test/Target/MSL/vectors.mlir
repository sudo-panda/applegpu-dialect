// Vector loads and stores read and write MSL's vector types through the
// pointer cast to them; vector.extract and vector.from_elements take a
// vector apart and build one.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

// CHECK-LABEL: kernel void vectors(
// CHECK: uint3 bid
// CHECK-NEXT: float4 v0 = *(device float4*)buf0;
// CHECK-NEXT: float v1 = v0[0];
// CHECK-NEXT: float v2 = v0[3];
// CHECK-NEXT: float4 v3 = float4(v2, v1, arg2, arg2);
// CHECK-NEXT: *(device float4*)buf0 = v3;
// CHECK-NEXT: half2 v4 = *(device half2*)buf1;
// CHECK-NEXT: *(device half2*)buf1 = v4;
// CHECK-NEXT: uint2 v5 = uint2(arg3, arg3);
// CHECK-NEXT: return;
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @vectors(%x: !applegpu.ptr<f32, device>, %h: !applegpu.ptr<f16, device>,
                      %a: f32, %i: i32) kernel {
      %v = applegpu.load %x : !applegpu.ptr<f32, device> -> vector<4xf32>
      %e0 = vector.extract %v[0] : f32 from vector<4xf32>
      %e3 = vector.extract %v[3] : f32 from vector<4xf32>
      %w = vector.from_elements %e3, %e0, %a, %a : vector<4xf32>
      applegpu.store %w, %x : vector<4xf32>, !applegpu.ptr<f32, device>
      %hv = applegpu.load %h : !applegpu.ptr<f16, device> -> vector<2xf16>
      applegpu.store %hv, %h : vector<2xf16>, !applegpu.ptr<f16, device>
      %iv = vector.from_elements %i, %i : vector<2xi32>
      gpu.return
    }
  }
}
