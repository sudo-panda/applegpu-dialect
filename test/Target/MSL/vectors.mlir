// Checks how vector values print: as MSL's vector types, built with MSL's
// vector constructors. A one-argument constructor copies its scalar into
// every element, so a splat needs only one value.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @vectors(%x: !applegpu.ptr<f32, device>, %h: !applegpu.ptr<f16, device>,
                      %a: f32, %i: i32, %s: f16, %g: bf16) kernel {
      // Loads and stores cast the pointer to MSL's vector type. vector.extract
      // takes one element out, and vector.from_elements calls the
      // constructor with each element.
      %v = applegpu.load %x : !applegpu.ptr<f32, device> -> vector<4xf32>
      %e0 = vector.extract %v[0] : f32 from vector<4xf32>
      %e3 = vector.extract %v[3] : f32 from vector<4xf32>
      %w = vector.from_elements %e3, %e0, %a, %a : vector<4xf32>
      applegpu.store %w, %x : vector<4xf32>, !applegpu.ptr<f32, device>
      %hv = applegpu.load %h : !applegpu.ptr<f16, device> -> vector<2xf16>
      applegpu.store %hv, %h : vector<2xf16>, !applegpu.ptr<f16, device>
      %iv = vector.from_elements %i, %i : vector<2xi32>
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

      // A vector constant with all elements equal gets one literal. Other
      // vector constants get one literal per element.
      %zeros = arith.constant dense<0.0> : vector<2xf32>
      %ints = arith.constant dense<[1, 2, 3, 4]> : vector<4xi32>
      %tenths = arith.constant dense<0.1> : vector<2xbf16>
      // CHECK-NEXT: float2 v6 = float2(0.0f);
      // CHECK-NEXT: uint4 v7 = uint4(1u, 2u, 3u, 4u);
      // CHECK-NEXT: bfloat2 v8 = bfloat2(bfloat(0.100097656f));

      // vector.broadcast of a scalar passes only that scalar. The broadcasts
      // cover float, half, bfloat and uint, so that xcrun metal compiles the
      // one-argument constructor of each.
      %fb = vector.broadcast %e0 : f32 to vector<4xf32>
      %hb = vector.broadcast %s : f16 to vector<2xf16>
      %gb = vector.broadcast %g : bf16 to vector<3xbf16>
      %ib = vector.broadcast %i : i32 to vector<2xi32>
      gpu.return
      // CHECK-NEXT: float4 v9 = float4(v1);
      // CHECK-NEXT: half2 v10 = half2(arg4);
      // CHECK-NEXT: bfloat3 v11 = bfloat3(arg5);
      // CHECK-NEXT: uint2 v12 = uint2(arg3);
      // CHECK-NEXT: return;
    }
  }
}
